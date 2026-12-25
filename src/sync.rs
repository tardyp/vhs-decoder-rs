use crate::demod::FS_MHZ;

// PAL / SECAM VHS constants at 40 MHz
pub const IN_LINE_LEN: f64 = 2560.0; // 64 us * 40 MHz
pub const HSYNC_PULSE_US: f64 = 4.7;
pub const EQ_PULSE_US: f64 = 2.35;
pub const VSYNC_PULSE_US: f64 = 27.3;
pub const ACTIVE_VIDEO_START_US: f64 = 10.5;
pub const EQ_PULSE_TOLERANCE: f64 = 0.9;
pub const NUM_PULSES: i32 = 5;
pub const FIELD_LINES: [i32; 2] = [312, 313];
pub const PROCLINES: usize = 323;
pub const IRE0: f64 = 4_100_000.0;
pub const HZ_IRE: f64 = 7000.0;
pub const VSYNC_IRE: f64 = -42.857_142_857_142_854;

#[inline]
pub fn ire_to_hz(ire: f64) -> f64 {
    IRE0 + HZ_IRE * ire
}

#[inline]
fn usec_to_inpx(usec: f64) -> f64 {
    usec * FS_MHZ
}

#[inline]
fn inrange(a: f64, lo: f64, hi: f64) -> bool {
    a >= lo && a <= hi
}

#[derive(Clone, Copy, Debug)]
pub struct Pulse {
    pub start: f64,
    pub len: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct ValidPulse {
    pub ptype: i32, // 0=HSYNC, 1=EQPL1, 2=VSYNC, 3=EQPL2
    pub pulse: Pulse,
    pub good: bool,
}

const HSYNC: i32 = 0;
const EQPL1: i32 = 1;
const VSYNC: i32 = 2;
const EQPL2: i32 = 3;

/// Cross-field sync state carried sequentially from field to field.
pub struct SyncState {
    pub prev_first_hsync_readloc: i64,
    pub prev_first_hsync_loc: f64,
    pub prev_first_hsync_diff: f64,
    pub prev_first_field: i32, // -1 unknown, 0 false, 1 true
}

impl SyncState {
    pub fn new() -> Self {
        Self {
            prev_first_hsync_readloc: -1,
            prev_first_hsync_loc: -1.0,
            prev_first_hsync_diff: -1.0,
            prev_first_field: -1,
        }
    }
}

pub enum FieldSyncOutcome {
    Valid(FieldSync),
    Skip(usize),
}

pub struct FieldSync {
    pub readloc: usize,
    pub is_first_field: bool,
    pub linecount: usize,
    pub lineoffset: usize,
    pub linelocs: Vec<f64>,
    pub nextfieldoffset: usize,
}

#[inline]
fn round_nearest_half(line_number: f64) -> f64 {
    (0.5 * (line_number / 0.5).round() * 10.0).round() / 10.0
}

fn pulse_qualitycheck(prev_type: i32, prev_start: f64, cur_type: i32, cur_start: f64) -> bool {
    let (lo, hi) = if prev_type > 0 && cur_type > 0 {
        (0.4, 0.6)
    } else if prev_type == 0 && cur_type == 0 {
        (0.9, 1.1)
    } else {
        (0.4, 1.1)
    };
    let linelen = (cur_start - prev_start) / IN_LINE_LEN;
    inrange(linelen, lo, hi)
}

/// Vectorizable 9-tap boxcar smoothing (mode='same') directly into f32 with zero running-sum drift.
fn boxcar_smooth_9(input: &[f32], out: &mut Vec<f32>) {
    let n = input.len();
    out.resize(n, 0.0);
    if n < 9 {
        out.fill(0.0);
        return;
    }
    let inv_9 = 1.0_f32 / 9.0;
    for i in 0..4 {
        let mut s = 0.0_f32;
        for j in 0..=(i + 4) {
            s += input[j];
        }
        out[i] = s * inv_9;
    }
    let mid_out = &mut out[4..n - 4];
    for i in 0..mid_out.len() {
        let s = ((input[i] + input[i + 1]) + (input[i + 2] + input[i + 3]))
            + ((input[i + 4] + input[i + 5]) + (input[i + 6] + input[i + 7]) + input[i + 8]);
        mid_out[i] = s * inv_9;
    }
    for i in (n - 4)..n {
        let mut s = 0.0_f32;
        for j in (i - 4)..n {
            s += input[j];
        }
        out[i] = s * inv_9;
    }
}

/// Median of up to 5 f32 samples (small fixed stack sort).
#[inline]
fn median_small_f32(slice: &[f32]) -> f64 {
    let mut buf = [0.0_f32; 5];
    let n = slice.len().min(5);
    buf[..n].copy_from_slice(&slice[..n]);
    buf[..n].sort_unstable_by(|a, b| a.total_cmp(b));
    buf[n / 2] as f64
}

fn median_vec(v: &mut [f64]) -> f64 {
    let n = v.len();
    let mid = n / 2;
    let (_, med, _) = v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *med
}

/// Exact port of `FieldShared::get_pulses` + `_get_pulses` (`field.py:1247-1514`),
/// using exact integer grid period (2560 * 1.15 = 2944, tol = 256) for O(N) density lock
/// and O(1) phase table lookup + 8-sample fast-skip edge scanning.
fn get_pulses(demod_05: &[f32], do_level_detect: bool, filtered_buf: &mut Vec<f32>) -> Vec<Pulse> {
    const EFF_PERIOD: usize = 2944; // exact: 2560 * 1.15
    const JITTER_TOL: usize = 256; // exact: 2560 * 0.1

    let n_samples = demod_05.len();
    if n_samples < 32 {
        return Vec::new();
    }

    let hsync_len = usec_to_inpx(HSYNC_PULSE_US); // 188.0
    let back_porch_len = usec_to_inpx(ACTIVE_VIDEO_START_US - HSYNC_PULSE_US - 2.0); // 152.0

    boxcar_smooth_9(demod_05, filtered_buf);
    let fd = filtered_buf.as_slice();

    let (sync_tip_est, blanking_est) = if do_level_detect {
        let mut copy = fd.to_vec();
        let idx_5 = (n_samples as f64 * 0.05) as usize;
        let idx_25 = (n_samples as f64 * 0.25) as usize;
        let (_, v5, _) = copy.select_nth_unstable_by(idx_5, |a, b| a.total_cmp(b));
        let s5 = *v5 as f64;
        let (_, v25, _) = copy[idx_5..].select_nth_unstable_by(idx_25 - idx_5, |a, b| a.total_cmp(b));
        (s5, *v25 as f64)
    } else {
        (IRE0, IRE0 + HZ_IRE * VSYNC_IRE)
    };

    let slicer_f32 = (0.5 * (sync_tip_est + blanking_est)) as f32;

    // 2. Candidate extraction with 8-sample uniform block skip
    let w_min = (hsync_len * 0.6) as usize;
    let w_max = (hsync_len * 1.4).ceil() as usize;
    let mut hsync_falls: Vec<usize> = Vec::with_capacity(512);
    let mut hsync_rises: Vec<usize> = Vec::with_capacity(512);

    let mut f_idx: isize = -1;
    let mut prev_above = fd[0] >= slicer_f32;
    let mut i = 0usize;
    let limit8 = n_samples.saturating_sub(9);
    while i < limit8 {
        let b0 = fd[i + 1] >= slicer_f32;
        let b1 = fd[i + 2] >= slicer_f32;
        let b2 = fd[i + 3] >= slicer_f32;
        let b3 = fd[i + 4] >= slicer_f32;
        let b4 = fd[i + 5] >= slicer_f32;
        let b5 = fd[i + 6] >= slicer_f32;
        let b6 = fd[i + 7] >= slicer_f32;
        let b7 = fd[i + 8] >= slicer_f32;
        let all_same = (b0 == prev_above)
            & (b1 == prev_above)
            & (b2 == prev_above)
            & (b3 == prev_above)
            & (b4 == prev_above)
            & (b5 == prev_above)
            & (b6 == prev_above)
            & (b7 == prev_above);
        if all_same {
            i += 8;
            continue;
        }
        for k in 0..8 {
            let idx = i + k;
            let cur_above = fd[idx + 1] >= slicer_f32;
            if prev_above != cur_above {
                if prev_above {
                    f_idx = idx as isize;
                } else if f_idx != -1 {
                    let width = idx - f_idx as usize;
                    if width > w_min && width < w_max {
                        hsync_falls.push(f_idx as usize);
                        hsync_rises.push(idx);
                    }
                    f_idx = -1;
                }
                prev_above = cur_above;
            }
        }
        i += 8;
    }
    while i + 1 < n_samples {
        let cur_above = fd[i + 1] >= slicer_f32;
        if prev_above != cur_above {
            if prev_above {
                f_idx = i as isize;
            } else if f_idx != -1 {
                let width = i - f_idx as usize;
                if width > w_min && width < w_max {
                    hsync_falls.push(f_idx as usize);
                    hsync_rises.push(i);
                }
                f_idx = -1;
            }
            prev_above = cur_above;
        }
        i += 1;
    }

    let cand_count = hsync_falls.len();
    if cand_count == 0 {
        return Vec::new();
    }

    // 3. Local level measurement & MAD outlier rejection
    let mut cand_sync = Vec::with_capacity(cand_count);
    let mut cand_porch = Vec::with_capacity(cand_count);
    for idx in 0..cand_count {
        let mid = (hsync_falls[idx] + hsync_rises[idx]) / 2;
        let s0 = mid.saturating_sub(2);
        let s1 = (mid + 3).min(n_samples);
        cand_sync.push(if s0 < s1 {
            median_small_f32(&fd[s0..s1])
        } else {
            sync_tip_est
        });

        let p_ctr = (hsync_rises[idx] as f64 + back_porch_len * 0.5) as usize;
        let p0 = p_ctr.saturating_sub(2);
        let p1 = (p_ctr + 3).min(n_samples);
        cand_porch.push(if p0 < p1 {
            median_small_f32(&fd[p0..p1])
        } else {
            blanking_est
        });
    }

    let mut sync_sort = cand_sync.clone();
    let median_sync = median_vec(&mut sync_sort);
    let mut mad_arr: Vec<f64> = cand_sync.iter().map(|&v| (v - median_sync).abs()).collect();
    let mut mad_sync = median_vec(&mut mad_arr);
    if mad_sync <= 0.0 {
        mad_sync = 1.0;
    }

    let mut amp_count = 0;
    for i in 0..cand_count {
        if (cand_sync[i] - median_sync).abs() <= 2.5 * mad_sync {
            hsync_falls[amp_count] = hsync_falls[i];
            hsync_rises[amp_count] = hsync_rises[i];
            cand_sync[amp_count] = cand_sync[i];
            cand_porch[amp_count] = cand_porch[i];
            amp_count += 1;
        }
    }
    if amp_count == 0 {
        return Vec::new();
    }

    // 4. O(N) Multi-grid density lock via exact circular phase histogram (period = 2944, tol = 256)
    let mut hist = [0u16; EFF_PERIOD];
    for &fi in &hsync_falls[..amp_count] {
        hist[fi % EFF_PERIOD] += 1;
    }
    // Tripled prefix sum for O(1) circular range queries [p + EFF_PERIOD - rad ..= p + EFF_PERIOD + rad]
    let mut prefix = [0u32; 3 * EFF_PERIOD + 1];
    let mut run = 0u32;
    for k in 0..(3 * EFF_PERIOD) {
        prefix[k] = run;
        run += hist[k % EFF_PERIOD] as u32;
    }
    prefix[3 * EFF_PERIOD] = run;

    // Build O(1) valid phase lookup table via difference array
    let mut valid_diff = [0i32; EFF_PERIOD + 1];
    let mut sync_sum = 0.0;
    let mut porch_sum = 0.0;
    let mut fit_count = 0usize;
    let rad = JITTER_TOL - 1; // strict `< 256` -> `<= 255`

    for i in 0..amp_count {
        let p = hsync_falls[i] % EFF_PERIOD;
        let p_off = p + EFF_PERIOD;
        let connections = prefix[p_off + rad + 1] - prefix[p_off - rad];
        if connections >= 8 {
            fit_count += 1;
            sync_sum += cand_sync[i];
            porch_sum += cand_porch[i];
            // Mark circular interval [p - rad ..= p + rad] mod EFF_PERIOD
            if p >= rad && p + rad < EFF_PERIOD {
                valid_diff[p - rad] += 1;
                valid_diff[p + rad + 1] -= 1;
            } else if p < rad {
                valid_diff[0] += 1;
                valid_diff[p + rad + 1] -= 1;
                valid_diff[EFF_PERIOD + p - rad] += 1;
                valid_diff[EFF_PERIOD] -= 1;
            } else {
                valid_diff[p - rad] += 1;
                valid_diff[EFF_PERIOD] -= 1;
                valid_diff[0] += 1;
                valid_diff[p + rad + 1 - EFF_PERIOD] -= 1;
            }
        }
    }

    let mut valid_phase = [false; EFF_PERIOD];
    let mut active = 0i32;
    for k in 0..EFF_PERIOD {
        active += valid_diff[k];
        valid_phase[k] = active > 0;
    }

    // 5. Refined threshold calibration
    let (sync_tip_level, back_porch_level) = if fit_count > 0 {
        let c = fit_count as f64;
        (sync_sum / c, porch_sum / c)
    } else {
        (sync_tip_est, blanking_est)
    };

    // 6. Subpixel edge extraction with O(1) phase LUT + 8-sample fast-skip
    let precise_midpoint = 0.5 * (sync_tip_level + back_porch_level);
    let mid_f32 = precise_midpoint as f32;
    let mut pulses = Vec::with_capacity(400);
    let mut f_idx: isize = -1;
    let mut prev_above = fd[0] >= mid_f32;

    let mut emit_pulse = |fe: usize, re: usize| {
        if valid_phase[fe % EFF_PERIOD] {
            let yf0 = fd[fe] as f64 - precise_midpoint;
            let yf1 = fd[fe + 1] as f64 - precise_midpoint;
            let subpixel_f =
                fe as f64 + if (yf0 - yf1) != 0.0 { yf0 / (yf0 - yf1) } else { 0.0 };

            let yr0 = fd[re] as f64 - precise_midpoint;
            let yr1 = fd[re + 1] as f64 - precise_midpoint;
            let subpixel_r =
                re as f64 + if (yr1 - yr0) != 0.0 { yr0.abs() / (yr1 - yr0) } else { 0.0 };

            let calc_len = subpixel_r - subpixel_f;
            if calc_len > 0.0 {
                pulses.push(Pulse {
                    start: subpixel_f.round(),
                    len: calc_len.round(),
                });
            }
        }
    };

    let mut i = 0usize;
    while i < limit8 {
        let b0 = fd[i + 1] >= mid_f32;
        let b1 = fd[i + 2] >= mid_f32;
        let b2 = fd[i + 3] >= mid_f32;
        let b3 = fd[i + 4] >= mid_f32;
        let b4 = fd[i + 5] >= mid_f32;
        let b5 = fd[i + 6] >= mid_f32;
        let b6 = fd[i + 7] >= mid_f32;
        let b7 = fd[i + 8] >= mid_f32;
        let all_same = (b0 == prev_above)
            & (b1 == prev_above)
            & (b2 == prev_above)
            & (b3 == prev_above)
            & (b4 == prev_above)
            & (b5 == prev_above)
            & (b6 == prev_above)
            & (b7 == prev_above);
        if all_same {
            i += 8;
            continue;
        }
        for k in 0..8 {
            let idx = i + k;
            let cur_above = fd[idx + 1] >= mid_f32;
            if prev_above != cur_above {
                if prev_above {
                    f_idx = idx as isize;
                } else if f_idx != -1 {
                    emit_pulse(f_idx as usize, idx);
                    f_idx = -1;
                }
                prev_above = cur_above;
            }
        }
        i += 8;
    }
    while i + 1 < n_samples {
        let cur_above = fd[i + 1] >= mid_f32;
        if prev_above != cur_above {
            if prev_above {
                f_idx = i as isize;
            } else if f_idx != -1 {
                emit_pulse(f_idx as usize, i);
                f_idx = -1;
            }
            prev_above = cur_above;
        }
        i += 1;
    }

    pulses
}

struct LineTimings {
    hsync: (f64, f64),
    eq: (f64, f64),
    vsync: (f64, f64),
}

fn get_timings(rawpulses: &[Pulse]) -> LineTimings {
    let hsync_min_base = usec_to_inpx(HSYNC_PULSE_US - 1.75);
    let hsync_max_base = usec_to_inpx(HSYNC_PULSE_US + 2.0);
    let mut hsync_lens: Vec<f64> = rawpulses
        .iter()
        .filter(|p| inrange(p.len, hsync_min_base, hsync_max_base))
        .map(|p| p.len)
        .collect();

    let hsync_median = if !hsync_lens.is_empty() {
        let n = hsync_lens.len();
        hsync_lens.sort_unstable_by(|a, b| a.total_cmp(b));
        let med = if n % 2 == 1 {
            hsync_lens[n / 2]
        } else {
            0.5 * (hsync_lens[n / 2 - 1] + hsync_lens[n / 2])
        };
        if inrange(med, hsync_min_base, hsync_max_base) {
            med
        } else {
            HSYNC_PULSE_US
        }
    } else {
        HSYNC_PULSE_US
    };

    let hsync_offset = hsync_median - usec_to_inpx(HSYNC_PULSE_US);
    let hsync = (
        hsync_median + usec_to_inpx(-0.7),
        hsync_median + usec_to_inpx(0.7),
    );
    let eq = (
        usec_to_inpx(EQ_PULSE_US - EQ_PULSE_TOLERANCE) + hsync_offset,
        usec_to_inpx(EQ_PULSE_US + EQ_PULSE_TOLERANCE) + hsync_offset,
    );
    let vsync = (
        usec_to_inpx(VSYNC_PULSE_US / 2.0) + hsync_offset,
        usec_to_inpx(VSYNC_PULSE_US + 1.0) + hsync_offset,
    );
    LineTimings { hsync, eq, vsync }
}

fn run_vblank_state_machine(raw_pulses: &[Pulse], lt: &LineTimings) -> (bool, Vec<ValidPulse>) {
    let mut done = false;
    let num_pulses_half = NUM_PULSES as f64 / 2.0;
    let mut validpulses: Vec<ValidPulse> = Vec::with_capacity(raw_pulses.len());
    let mut state_end = 0.0_f64;
    let mut state_length: Option<f64> = None;

    for &p in raw_pulses {
        let state = validpulses.last().map(|vp| vp.ptype).unwrap_or(-1);
        let mut spulse: Option<(i32, Pulse)> = None;

        match state {
            -1 => {
                if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((HSYNC, p));
                }
            }
            HSYNC => {
                if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((HSYNC, p));
                } else if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((EQPL1, p));
                    state_length = Some(num_pulses_half);
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((VSYNC, p));
                }
            }
            EQPL1 => {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((EQPL1, p));
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((VSYNC, p));
                    state_length = Some(num_pulses_half);
                } else if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((HSYNC, p));
                }
            }
            VSYNC => {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((EQPL2, p));
                    state_length = Some(num_pulses_half);
                } else if inrange(p.len, lt.vsync.0, lt.vsync.1) {
                    spulse = Some((VSYNC, p));
                } else if p.start > state_end && inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((HSYNC, p));
                }
            }
            EQPL2 => {
                if inrange(p.len, lt.eq.0, lt.eq.1) {
                    spulse = Some((EQPL2, p));
                } else if inrange(p.len, lt.hsync.0, lt.hsync.1) {
                    spulse = Some((HSYNC, p));
                    done = true;
                }
            }
            _ => {}
        }

        if let Some((st, sp)) = spulse {
            if st != state {
                if sp.start < state_end {
                    spulse = None;
                } else if let Some(sl) = state_length {
                    state_end = sp.start + (sl - 0.1) * IN_LINE_LEN;
                    state_length = None;
                }
            }
        }

        if let Some((st, sp)) = spulse {
            let good = if let Some(prev) = validpulses.last() {
                pulse_qualitycheck(prev.ptype, prev.pulse.start, st, sp.start)
            } else {
                false
            };
            validpulses.push(ValidPulse {
                ptype: st,
                pulse: sp,
                good,
            });
        }

        if done {
            return (true, validpulses);
        }
    }

    (done, validpulses)
}

fn refinepulses(rawpulses: &[Pulse]) -> Vec<ValidPulse> {
    let lt = get_timings(rawpulses);
    let mut valid_pulses: Vec<ValidPulse> = Vec::with_capacity(rawpulses.len());
    let mut i = 0;

    while i < rawpulses.len() {
        let cur = rawpulses[i];
        if inrange(cur.len, lt.hsync.0, lt.hsync.1) {
            let good = if let Some(prev) = valid_pulses.last() {
                pulse_qualitycheck(prev.ptype, prev.pulse.start, HSYNC, cur.start)
            } else {
                false
            };
            valid_pulses.push(ValidPulse {
                ptype: HSYNC,
                pulse: cur,
                good,
            });
            i += 1;
        } else if i > 2
            && inrange(cur.len, lt.eq.0, lt.eq.1)
            && valid_pulses.last().is_some_and(|vp| vp.ptype == HSYNC)
        {
            let slice_end = (i + 24).min(rawpulses.len());
            let (done, vblank_pulses) = run_vblank_state_machine(&rawpulses[i - 2..slice_end], &lt);
            if done && vblank_pulses.len() >= 2 {
                valid_pulses.extend_from_slice(&vblank_pulses[2..]);
                i += vblank_pulses.len() - 2;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }

    valid_pulses
}

/// Exact port of `Field::computeLineLen` (`core.py:2242`).
fn compute_line_len(validpulses: &[ValidPulse]) -> f64 {
    let mut best_start = 0;
    let mut best_len = 0;
    let mut cur_start = 0;
    let mut cur_len = 0;

    for (idx, vp) in validpulses.iter().enumerate() {
        if vp.ptype == HSYNC {
            if cur_len == 0 {
                cur_start = idx;
            }
            cur_len += 1;
            if cur_len > best_len {
                best_len = cur_len;
                best_start = cur_start;
            }
        } else {
            cur_len = 0;
        }
    }

    if best_len < 2 {
        return IN_LINE_LEN;
    }

    let lo = IN_LINE_LEN * 0.95;
    let hi = IN_LINE_LEN * 1.05;
    let mut sum = 0.0;
    let mut count = 0usize;
    for k in best_start..(best_start + best_len - 1) {
        let d = validpulses[k + 1].pulse.start - validpulses[k].pulse.start;
        if d >= lo && d <= hi {
            sum += d;
            count += 1;
        }
    }
    if count > 0 {
        sum / count as f64
    } else {
        IN_LINE_LEN
    }
}

struct FirstHsyncResult {
    line0loc: Option<f64>,
    first_hsync_loc: Option<f64>,
    hsync_start_line: f64,
    next_field: Option<f64>,
    first_field: bool,
    prev_hsync_diff: f64,
}

#[inline]
fn calc_sync_from_known_distances(
    meanlinelen: f64,
    hsync_start_line: f64,
    first_pulse: i64,
    second_pulse: i64,
    first_line: f64,
    second_line: f64,
) -> (f64, f64, i32) {
    const VSYNC_TOLERANCE_LINES: f64 = 0.5;
    if first_pulse != -1 && second_pulse != -1 && meanlinelen != 0.0 {
        let actual_lines = (first_pulse - second_pulse) as f64 / meanlinelen;
        let expected_lines = first_line - second_line;
        if actual_lines < expected_lines + VSYNC_TOLERANCE_LINES
            && actual_lines > expected_lines - VSYNC_TOLERANCE_LINES
        {
            let distance_offset = actual_lines - expected_lines;
            let hsync_loc = second_pulse as f64 + meanlinelen * (hsync_start_line - second_line);
            return (distance_offset, hsync_loc, 1);
        }
    }
    (0.0, 0.0, 0)
}

/// Exact port of `sync.pyx::get_first_hsync_loc` for PAL/SECAM (is_ntsc = false, fallback off).
fn get_first_hsync_loc(
    validpulses: &[ValidPulse],
    meanlinelen: f64,
    prev_first_field: i32,
    last_field_offset_lines: f64,
    prev_first_hsync_loc: f64,
    mut prev_hsync_diff: f64,
) -> FirstHsyncResult {
    const VSYNC_TOLERANCE_LINES: f64 = 0.5;
    let mut field_order_lengths = [-1.0_f64; 4];
    let mut vblank_pulses = [-1_i64; 8];
    let mut vblank_lines = [-1.0_f64; 8];

    let mut last_pulse: isize = -1;
    let mut group = 0usize;
    let mut field_group = 0usize;

    for (i, vp) in validpulses.iter().enumerate() {
        if last_pulse != -1 && vp.good {
            let lp = &validpulses[last_pulse as usize];
            if group == 0
                && vp.pulse.start
                    > validpulses[0].pulse.start + FIELD_LINES[0] as f64 * meanlinelen
            {
                group = 4;
                field_group = 2;
            }

            if lp.ptype == 0 && vp.ptype > 0 {
                vblank_pulses[group] = vp.pulse.start as i64;
                field_order_lengths[field_group] =
                    round_nearest_half((vp.pulse.start - lp.pulse.start) / meanlinelen);
            } else if lp.ptype == 1 && vp.ptype == 2 {
                vblank_pulses[1 + group] = vp.pulse.start as i64;
            } else if lp.ptype == 2 && vp.ptype == 3 {
                vblank_pulses[2 + group] = vp.pulse.start as i64;
            } else if lp.ptype > 0 && vp.ptype == 0 {
                vblank_pulses[3 + group] = lp.pulse.start as i64;
                field_order_lengths[1 + field_group] =
                    round_nearest_half((vp.pulse.start - lp.pulse.start) / meanlinelen);
            }
        }
        last_pulse = i as isize;
    }

    // PAL/SECAM expected pulse spacings
    let first_field_lengths = [0.5, 0.5, 1.0, 1.0];
    let second_field_lengths = [1.0, 1.0, 0.5, 0.5];

    let mut consensus = 0.0_f64;
    let mut detected = 0.0_f64;
    for i in 0..4 {
        if field_order_lengths[i] == first_field_lengths[i] {
            consensus += 1.0;
            detected += 1.0;
        }
        if field_order_lengths[i] == second_field_lengths[i] {
            detected += 1.0;
        }
    }

    let mut first_field = if prev_first_field == -1 {
        detected == 0.0 || (consensus / detected).round() == 1.0
    } else {
        prev_first_field == 0
    };

    let mut field_order_confidence = 100;
    if detected > 0.0 {
        if prev_first_hsync_loc < 0.0 {
            field_order_confidence = 50;
        }
        let weighting = detected / 4.0;
        let c1 = ((consensus / detected) * weighting * 100.0).round() as i32;
        let c2 = (((detected - consensus) / detected) * weighting * 100.0).round() as i32;
        if c1 >= field_order_confidence && c1 > c2 {
            first_field = true;
        } else if c2 >= field_order_confidence && c1 < c2 {
            first_field = false;
        }
    }

    let vsync_section_lines = NUM_PULSES as f64 / 2.0; // 2.5
    let (cur_lengths, current_field_lines) = if first_field {
        (first_field_lengths, FIELD_LINES[0] as f64)
    } else {
        (second_field_lengths, FIELD_LINES[1] as f64)
    };

    vblank_lines[0] = cur_lengths[0];
    vblank_lines[1] = vblank_lines[0] + vsync_section_lines;
    vblank_lines[2] = vblank_lines[1] + vsync_section_lines;
    vblank_lines[3] = vblank_lines[2] + vsync_section_lines - 0.5;
    let hsync_start_line = vblank_lines[3] + cur_lengths[1];

    vblank_lines[4] = current_field_lines + cur_lengths[2];
    vblank_lines[5] = vblank_lines[4] + vsync_section_lines;
    vblank_lines[6] = vblank_lines[5] + vsync_section_lines;
    vblank_lines[7] = vblank_lines[6] + vsync_section_lines - 0.5;

    let mut first_vblank_hsync = 0.0;
    let mut first_vblank_cnt = 0;
    let mut first_vblank_off = 0.0;
    for a in 0..4 {
        for b in (a + 1)..4 {
            let (d, loc, cnt) = calc_sync_from_known_distances(
                meanlinelen,
                hsync_start_line,
                vblank_pulses[a],
                vblank_pulses[b],
                vblank_lines[a],
                vblank_lines[b],
            );
            first_vblank_off += d;
            first_vblank_hsync += loc;
            first_vblank_cnt += cnt;
        }
    }

    let mut last_vblank_hsync = 0.0;
    let mut last_vblank_cnt = 0;
    let mut last_vblank_off = 0.0;
    for a in 4..8 {
        for b in (a + 1)..8 {
            let (d, loc, cnt) = calc_sync_from_known_distances(
                meanlinelen,
                hsync_start_line,
                vblank_pulses[a],
                vblank_pulses[b],
                vblank_lines[a],
                vblank_lines[b],
            );
            last_vblank_off += d;
            last_vblank_hsync += loc;
            last_vblank_cnt += cnt;
        }
    }

    let first_est = if first_vblank_cnt != 0 {
        first_vblank_hsync / first_vblank_cnt as f64
    } else {
        0.0
    };
    let last_est = if last_vblank_cnt != 0 {
        last_vblank_hsync / last_vblank_cnt as f64
    } else {
        0.0
    };

    let mut first_hsync_loc = 0.0;
    let mut valid_location_count = 0;
    let mut offset = 0.0;

    if first_vblank_cnt != 0
        && last_vblank_cnt != 0
        && first_est < last_est + VSYNC_TOLERANCE_LINES * meanlinelen
        && first_est > last_est - VSYNC_TOLERANCE_LINES * meanlinelen
    {
        first_hsync_loc = first_vblank_hsync + last_vblank_hsync;
        valid_location_count = first_vblank_cnt + last_vblank_cnt;
        offset = first_vblank_off + last_vblank_off;
        for a in 0..4 {
            for b in 4..8 {
                let (d, loc, cnt) = calc_sync_from_known_distances(
                    meanlinelen,
                    hsync_start_line,
                    vblank_pulses[a],
                    vblank_pulses[b],
                    vblank_lines[a],
                    vblank_lines[b],
                );
                offset += d;
                first_hsync_loc += loc;
                valid_location_count += cnt;
            }
        }
    } else if first_vblank_cnt == 6
        || (prev_first_hsync_loc <= 0.0
            && first_vblank_cnt != 0
            && first_vblank_cnt > last_vblank_cnt)
    {
        first_hsync_loc = first_vblank_hsync;
        valid_location_count = first_vblank_cnt;
        offset = first_vblank_off;
    } else if last_vblank_cnt == 6
        || (prev_first_hsync_loc <= 0.0
            && last_vblank_cnt != 0
            && last_vblank_cnt > first_vblank_cnt)
    {
        first_hsync_loc = last_vblank_hsync;
        valid_location_count = last_vblank_cnt;
        offset = last_vblank_off;
    }

    let estimated_hsync_loc = ((last_field_offset_lines
        + current_field_lines
        + prev_first_hsync_loc / meanlinelen)
        * meanlinelen)
        .round();

    let mut used_estimated_hsync = false;
    if valid_location_count == 0 && prev_first_hsync_loc > 0.0 {
        let mut est = if (-0.5..=0.5).contains(&prev_hsync_diff) {
            estimated_hsync_loc + meanlinelen * prev_hsync_diff
        } else {
            estimated_hsync_loc
        };
        if est <= 0.0 {
            est = validpulses.first().map(|vp| vp.pulse.start).unwrap_or(0.0);
        }
        first_hsync_loc += est;
        valid_location_count += 1;
        used_estimated_hsync = true;
    }

    if valid_location_count > 0 {
        offset /= valid_location_count as f64;
        first_hsync_loc = ((first_hsync_loc + offset) / valid_location_count as f64).round();
        if !used_estimated_hsync {
            prev_hsync_diff = (first_hsync_loc - estimated_hsync_loc) / meanlinelen;
        }

        let mut hsync_offset = 0.0;
        let mut hsync_count = 0;
        for vp in validpulses {
            if vp.ptype != 0 || !vp.good {
                continue;
            }
            let lineloc = (vp.pulse.start - first_hsync_loc) / meanlinelen + hsync_start_line;
            let rlineloc = lineloc.round();
            if rlineloc > current_field_lines {
                break;
            }
            if rlineloc >= hsync_start_line {
                hsync_offset +=
                    first_hsync_loc + meanlinelen * (rlineloc - hsync_start_line) - vp.pulse.start;
                hsync_count += 1;
            }
        }
        if hsync_count > 0 {
            first_hsync_loc -= hsync_offset / hsync_count as f64;
        }

        let line0loc = first_hsync_loc - meanlinelen * hsync_start_line;
        let next_field = first_hsync_loc + meanlinelen * (vblank_lines[4] - hsync_start_line);

        FirstHsyncResult {
            line0loc: Some(line0loc),
            first_hsync_loc: Some(first_hsync_loc),
            hsync_start_line,
            next_field: Some(next_field),
            first_field,
            prev_hsync_diff,
        }
    } else {
        FirstHsyncResult {
            line0loc: None,
            first_hsync_loc: None,
            hsync_start_line,
            next_field: None,
            first_field,
            prev_hsync_diff,
        }
    }
}

/// Exact port of `sync.pyx::valid_pulses_to_linelocs`.
fn valid_pulses_to_linelocs(
    validpulses_in: &[ValidPulse],
    reference_pulse: f64,
    reference_line: i32,
    meanlinelen: f64,
    proclines: usize,
) -> Vec<f64> {
    let mut validpulses: Vec<f64> = validpulses_in.iter().map(|vp| vp.pulse.start).collect();
    validpulses.sort_unstable_by(|a, b| a.total_cmp(b));

    let mut line_locations = vec![0.0_f64; proclines];
    let mut current_pulse_index = 0usize;
    let validpulses_len = validpulses.len();
    let max_dist = meanlinelen / 1.5;

    for line_index in 0..proclines {
        let expected = reference_pulse + meanlinelen * (line_index as i32 - reference_line) as f64;
        line_locations[line_index] = expected;

        if current_pulse_index < validpulses_len {
            let mut cur_dist = (validpulses[current_pulse_index] - expected).abs();
            let mut smallest_dist = max_dist;
            let mut chosen = -1.0_f64;
            let mut search_idx = current_pulse_index;

            while search_idx + 1 < validpulses_len {
                if cur_dist <= smallest_dist {
                    smallest_dist = cur_dist;
                    current_pulse_index = search_idx;
                    chosen = validpulses[search_idx];
                }
                let next_dist = (validpulses[search_idx + 1] - expected).abs();
                if next_dist > cur_dist {
                    break;
                } else {
                    cur_dist = next_dist;
                    search_idx += 1;
                }
            }

            if chosen != -1.0 {
                line_locations[line_index] = chosen;
                current_pulse_index += 1;
            }
        }
    }

    line_locations
}

#[inline]
fn calczc_do(data: &[f32], start_offset_in: isize, target: f64, count: usize, mut edge: i32) -> f64 {
    let n = data.len() as isize;
    if start_offset_in < 0 || start_offset_in >= n {
        return f64::NAN;
    }
    let start_offset = start_offset_in.max(1) as usize;
    if start_offset >= data.len() {
        return f64::NAN;
    }

    if edge == 0 {
        edge = if (data[start_offset] as f64) < target {
            1
        } else {
            -1
        };
    }

    let s0 = data[start_offset_in as usize] as f64;
    if edge == 1 && s0 > target {
        return f64::NAN;
    }
    if edge == -1 && s0 < target {
        return f64::NAN;
    }

    let end = (start_offset + count + 1).min(data.len());
    let mut loc = None;
    if edge == 1 {
        for i in start_offset..end {
            if (data[i] as f64) >= target {
                loc = Some(i);
                break;
            }
        }
    } else {
        for i in start_offset..end {
            if (data[i] as f64) <= target {
                loc = Some(i);
                break;
            }
        }
    }

    let x = match loc {
        Some(idx) if idx > 0 => idx,
        _ => return f64::NAN,
    };

    let a = data[x - 1] as f64 - target;
    let b = data[x] as f64 - target;
    let y = if b - a != 0.0 { -a / (b - a) } else { 0.0 };
    (x - 1) as f64 + y
}

#[inline]
fn slice_mean_f32(data: &[f32], lo: isize, hi: isize) -> f64 {
    let a = lo.max(0) as usize;
    let b = (hi.max(0) as usize).min(data.len());
    if a >= b {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for &v in &data[a..b] {
        sum += v as f64;
    }
    sum / (b - a) as f64
}

#[inline]
fn is_out_of_range_f32(data: &[f32], lo: isize, hi: isize, min_v: f64, max_v: f64) -> bool {
    let a = lo.max(0) as usize;
    let b = (hi.max(0) as usize).min(data.len());
    if a >= b {
        return true;
    }
    for &v in &data[a..b] {
        let fv = v as f64;
        if fv < min_v || fv > max_v {
            return true;
        }
    }
    false
}

/// Exact port of `sync.pyx::refine_linelocs_hsync` (PAL/SECAM, 40 MHz).
fn refine_linelocs_hsync(linelocs1: &[f64], demod_05: &[f32]) -> Vec<f64> {
    let mut refined = linelocs1.to_vec();
    let mut linebad = vec![false; linelocs1.len()];

    let normal_hsync_length = usec_to_inpx(HSYNC_PULSE_US) as isize; // 188
    let one_usec = FS_MHZ as isize; // 40
    let zc_threshold = ire_to_hz(VSYNC_IRE / 2.0);
    let ire_30 = ire_to_hz(30.0);
    let ire_n_65 = ire_to_hz(-65.0);
    let ire_110 = ire_to_hz(110.0);

    let mut prev_porch_level = -1.0_f64;

    for i in 0..linelocs1.len() {
        // PAL/SECAM skips lines 1..=6
        if (1..=6).contains(&i) {
            linebad[i] = true;
            continue;
        }

        let ll1 = linelocs1[i].round() as isize - one_usec;
        let zc = calczc_do(demod_05, ll1, zc_threshold, (one_usec * 2) as usize, 0);
        let mut right_cross = calczc_do(
            demod_05,
            ll1 + normal_hsync_length - one_usec,
            zc_threshold,
            (normal_hsync_length * 2) as usize,
            1,
        );
        let mut right_cross_refined = false;
        let mut refined_from_right_lineloc = -1.0_f64;

        if !zc.is_nan() && !linebad[i] {
            refined[i] = zc;
            let a = (zc - FS_MHZ * 0.75).round() as isize;
            let b = (zc + FS_MHZ * 3.5).round() as isize;
            if is_out_of_range_f32(demod_05, a, b, ire_n_65, ire_110) {
                linebad[i] = true;
                refined[i] = linelocs1[i];
            } else {
                // Note: in sync.pyx c_max starts from NaN so `c_max(hsync_area) < ire_30` is always false
                let porch_level = if prev_porch_level > 0.0 {
                    prev_porch_level
                } else {
                    slice_mean_f32(
                        demod_05,
                        (zc - FS_MHZ * 1.0).round() as isize,
                        (zc - FS_MHZ * 0.5).round() as isize,
                    )
                };
                let sync_level = slice_mean_f32(
                    demod_05,
                    (zc + FS_MHZ * 1.0).round() as isize,
                    (zc + FS_MHZ * 2.5).round() as isize,
                );
                let zc2 = calczc_do(demod_05, ll1, 0.5 * (porch_level + sync_level), 400, 0);
                if !zc2.is_nan() && (zc2 - zc).abs() < FS_MHZ / 2.0 {
                    refined[i] = zc2;
                    prev_porch_level = porch_level;
                } else if prev_porch_level > 0.0 {
                    let zc2 = calczc_do(
                        demod_05,
                        ll1,
                        0.5 * (prev_porch_level + sync_level),
                        400,
                        0,
                    );
                    if !zc2.is_nan() && (zc2 - zc).abs() < FS_MHZ / 2.0 {
                        refined[i] = zc2;
                    } else {
                        linebad[i] = true;
                    }
                } else {
                    linebad[i] = true;
                }
            }
        } else {
            linebad[i] = true;
        }

        if !right_cross.is_nan() {
            let zc_fr = right_cross - normal_hsync_length as f64;
            let a = (zc_fr - FS_MHZ * 0.75).round() as isize;
            let b = (zc_fr + FS_MHZ * 8.0).round() as isize;
            if !is_out_of_range_f32(demod_05, a, b, ire_n_65, ire_30) {
                let porch_level = slice_mean_f32(
                    demod_05,
                    (zc_fr + normal_hsync_length as f64 + FS_MHZ * 1.0).round() as isize,
                    (zc_fr + normal_hsync_length as f64 + FS_MHZ * 2.0).round() as isize,
                );
                let sync_level = slice_mean_f32(
                    demod_05,
                    (zc_fr + FS_MHZ * 1.0).round() as isize,
                    (zc_fr + FS_MHZ * 2.5).round() as isize,
                );
                let zc2 = calczc_do(
                    demod_05,
                    ll1 + normal_hsync_length - one_usec,
                    0.5 * (porch_level + sync_level),
                    400,
                    0,
                );
                if !zc2.is_nan() && (zc2 - right_cross).abs() < FS_MHZ / 2.0 {
                    refined_from_right_lineloc = right_cross - normal_hsync_length as f64 + 2.25;
                    if (refined_from_right_lineloc - refined[i]).abs() < FS_MHZ * 2.0 {
                        right_cross = zc2;
                        right_cross_refined = true;
                        prev_porch_level = porch_level;
                    }
                }
            }
        }

        if linebad[i] {
            refined[i] = linelocs1[i];
        }
        if !right_cross.is_nan() && right_cross_refined {
            refined[i] = refined_from_right_lineloc;
        }
    }

    refined
}

/// Process one field window of `demod_05` to locate sync, determine parity, and refine line locations.
pub fn analyze_field_sync(
    demod_05: &[f32],
    readloc: usize,
    state: &mut SyncState,
    filtered_buf: &mut Vec<f32>,
) -> FieldSyncOutcome {
    let try_once = |do_level_detect: bool, state: &mut SyncState, filtered_buf: &mut Vec<f32>| {
        let rawpulses = get_pulses(demod_05, do_level_detect, filtered_buf);
        if rawpulses.is_empty() && state.prev_first_hsync_loc < 0.0 {
            return None;
        }
        let validpulses = refinepulses(&rawpulses);
        let meanlinelen = compute_line_len(&validpulses);

        let prev_offset_lines = if state.prev_first_hsync_readloc != -1 {
            (state.prev_first_hsync_readloc - readloc as i64) as f64 / meanlinelen
        } else {
            0.0
        };

        let res = get_first_hsync_loc(
            &validpulses,
            meanlinelen,
            state.prev_first_field,
            prev_offset_lines,
            state.prev_first_hsync_loc,
            state.prev_first_hsync_diff,
        );
        Some((validpulses, meanlinelen, res))
    };

    let attempt = try_once(false, state, filtered_buf);
    let need_retry = match &attempt {
        None => true,
        Some((_, _, res)) => res.line0loc.is_none(),
    };

    let (validpulses, meanlinelen, res) = if need_retry {
        match try_once(true, state, filtered_buf) {
            Some(v) => v,
            None => return FieldSyncOutcome::Skip((40_000_000 / 10) as usize),
        }
    } else {
        attempt.unwrap()
    };

    if let Some(fhl) = res.first_hsync_loc {
        state.prev_first_hsync_readloc = readloc as i64;
        state.prev_first_hsync_loc = fhl;
        state.prev_first_hsync_diff = res.prev_hsync_diff;
    }
    state.prev_first_field = if res.first_field { 1 } else { 0 };

    let line0loc = match res.line0loc {
        Some(l0) => l0,
        None => return FieldSyncOutcome::Skip((IN_LINE_LEN * 100.0) as usize),
    };
    let first_hsync_loc = match res.first_hsync_loc {
        Some(f) => f,
        None => return FieldSyncOutcome::Skip((IN_LINE_LEN * 100.0) as usize),
    };

    let numlines = ((demod_05.len() as f64 - line0loc) / meanlinelen) as isize;
    if numlines < PROCLINES as isize {
        let skip = (line0loc - 20.0 * meanlinelen).max(IN_LINE_LEN) as usize;
        return FieldSyncOutcome::Skip(skip);
    }

    let linelocs1 = valid_pulses_to_linelocs(
        &validpulses,
        first_hsync_loc,
        res.hsync_start_line as i32,
        meanlinelen,
        PROCLINES,
    );

    let linelocs = refine_linelocs_hsync(&linelocs1, demod_05);

    let is_first_field = res.first_field;
    let linecount = if is_first_field { 312 } else { 313 };
    let lineoffset = if is_first_field { 2 } else { 3 };

    let nextfield = if let Some(vn) = res.next_field {
        vn - IN_LINE_LEN * 8.0
    } else {
        linelocs[313 - 7]
    };
    let nextfieldoffset = nextfield.max(IN_LINE_LEN) as usize;

    FieldSyncOutcome::Valid(FieldSync {
        readloc,
        is_first_field,
        linecount,
        lineoffset,
        linelocs,
        nextfieldoffset,
    })
}
