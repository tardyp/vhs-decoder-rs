use crate::filters::SINC_LUT_PHASES;
use crate::sync::{HZ_IRE, IN_LINE_LEN, IRE0, VSYNC_IRE};

pub const FIELD_WIDTH: usize = 1135;
pub const FIELD_HEIGHT: usize = 313;
pub const FIELD_SAMPLES: usize = FIELD_WIDTH * FIELD_HEIGHT; // 355_255
pub const OUTPUT_ZERO: f64 = 256.0;
pub const OUT_SCALE: f64 = (0xD300 as f64 - OUTPUT_ZERO) / (100.0 + (-VSYNC_IRE)); // 376.32

// Dropout detection constants (formats.py / doc.py)
const DOD_THRESHOLD_P: f32 = 0.18;
const DOD_HYSTERESIS: f32 = 1.25;
const DOD_MERGE_THRESHOLD: usize = 30;
const DOD_MIN_LENGTH: usize = 10;
/// `--dod_local`: lines in the rolling envelope baseline.
const DOD_BASELINE_LINES: usize = 16;
/// Dips this deep count when the FM left its legal range at most `DOD_FM_REACH` samples earlier.
const DOD_JOINT_THRESHOLD_P: f32 = 0.4;
const DOD_FM_REACH: usize = 20;

pub struct Dropouts {
    pub field_line: Vec<usize>,
    pub startx: Vec<usize>,
    pub endx: Vec<usize>,
}

pub struct VitsMetrics {
    pub b_psnr: Option<f64>,
    pub w_snr: Option<f64>,
}

/// Scratch buffers reused per worker thread for TBC resampling.
pub struct TbcScratch {
    pub line_wow: Vec<f32>,
    pub line_wow_sorted: Vec<f32>,
    pub loc: Vec<f32>,
    pub wow: Vec<f32>,
}

impl TbcScratch {
    pub fn new() -> Self {
        let cap = (FIELD_HEIGHT + 5) * FIELD_WIDTH;
        Self {
            line_wow: Vec::with_capacity(FIELD_HEIGHT + 8),
            line_wow_sorted: Vec::with_capacity(FIELD_HEIGHT + 8),
            loc: Vec::with_capacity(cap),
            wow: Vec::with_capacity(cap),
        }
    }
}

/// Compute piecewise-linear TBC sample coordinates and smoothed wow factor
/// matching `core.py:2742-2777` + `utils.py:232-298`.
/// Since `wow` is constant across all 1135 samples of a line, median & MAD are computed
/// over the ~317 line values (1,135x faster than sorting 360k samples!).
///
/// `line_len` (from the RTS smoother) is already a clean, lag-free speed estimate: when present it
/// is interpolated between line starts and the median/MAD + IIR chain is bypassed.
pub fn compute_tbc_coords_and_wow(
    linelocs: &[f64],
    line_len: Option<&[f64]>,
    lineoffset: usize,
    s: &mut TbcScratch,
) {
    let start_line = lineoffset + 1;
    let total_lines = start_line + FIELD_HEIGHT;
    let inv_w = 1.0 / FIELD_WIDTH as f64;
    let inv_in_line = 1.0 / IN_LINE_LEN;
    let max_idx = linelocs.len() - 1;

    if let Some(len) = line_len {
        s.loc.resize(FIELD_SAMPLES, 0.0);
        s.wow.resize(FIELD_SAMPLES, 1.0);
        let rows = s.loc.chunks_exact_mut(FIELD_WIDTH).zip(s.wow.chunks_exact_mut(FIELD_WIDTH));
        for (out_line, (loc_row, wow_row)) in rows.enumerate() {
            let i0 = (start_line + out_line).min(max_idx - 1);
            let (l0, step) = (linelocs[i0], (linelocs[i0 + 1] - linelocs[i0]) * inv_w);
            let w0 = len[i0] * inv_in_line;
            let wow_step = (len[i0 + 1] * inv_in_line - w0) * inv_w;
            for (px, (l, w)) in loc_row.iter_mut().zip(wow_row.iter_mut()).enumerate() {
                *l = (l0 + step * px as f64) as f32;
                *w = (w0 + wow_step * px as f64) as f32;
            }
        }
        return;
    }

    // 1. Compute per-line wow values and median/MAD over ~317 lines
    s.line_wow.clear();
    for line in 0..total_lines {
        let i0 = line.min(max_idx - 1);
        let dl = linelocs[i0 + 1] - linelocs[i0];
        s.line_wow.push((dl * inv_in_line) as f32);
    }

    s.line_wow_sorted.clear();
    s.line_wow_sorted.extend_from_slice(&s.line_wow);
    let mid = s.line_wow_sorted.len() / 2;
    let (_, med_ref, _) = s
        .line_wow_sorted
        .select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let med = *med_ref;

    for v in &mut s.line_wow_sorted {
        *v = (*v - med).abs();
    }
    let (_, mad_ref, _) = s
        .line_wow_sorted
        .select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let mad = *mad_ref;
    let thr = if mad > 0.0 { 15.0 * mad } else { 0.001 };

    // 2. Advance IIR through prefix lines `0..start_line`, then fill `loc` & `wow` ONLY for output lines
    let alpha = 1.0_f64 / (312.5 * FIELD_WIDTH as f64);
    let one_minus_alpha = 1.0 - alpha;
    // Closed-form advance across a constant line of length L:
    // y_L = x + (y_0 - x) * (1 - alpha)^L
    let decay_line = one_minus_alpha.powi(FIELD_WIDTH as i32);

    let clean_wow = |w: f32| -> f64 {
        if (w - med).abs() > thr {
            med as f64
        } else {
            w as f64
        }
    };

    let mut y = clean_wow(s.line_wow[0]);
    // Advance remaining FIELD_WIDTH - 1 samples of line 0, then lines 1..start_line
    y = y + (y - y) * decay_line; // line 0 stays at y since x == y_0!
    for line in 1..start_line {
        let x = clean_wow(s.line_wow[line]);
        y = x + (y - x) * decay_line;
    }

    s.loc.resize(FIELD_SAMPLES, 0.0);
    s.wow.resize(FIELD_SAMPLES, 1.0);

    // Precompute (1 - alpha)^k table? Even simpler: linear ramp across 1135 samples is accurate to 1e-8
    // because alpha * 1135 = 1/312.5 = 0.0032 (exp(-0.0032) is linear to 5e-6)!
    // Using exact per-sample multiplicative recurrence over 355k samples takes < 0.15 ms!
    for out_line in 0..FIELD_HEIGHT {
        let line = start_line + out_line;
        let i0 = line.min(max_idx - 1);
        let l0 = linelocs[i0];
        let dl = linelocs[i0 + 1] - l0;
        let step = dl * inv_w;
        let x_wow = clean_wow(s.line_wow[line]);

        let base = out_line * FIELD_WIDTH;
        let loc_row = &mut s.loc[base..base + FIELD_WIDTH];
        let wow_row = &mut s.wow[base..base + FIELD_WIDTH];

        let y_end = x_wow + (y - x_wow) * decay_line;
        let wow_step = (y_end - y) * inv_w;
        for px in 0..FIELD_WIDTH {
            let fpx = px as f64;
            loc_row[px] = (l0 + step * fpx) as f32;
            wow_row[px] = (y + wow_step * fpx) as f32;
        }
        y = y_end;
    }
}

/// Dual 16-tap Kaiser-windowed sinc dot product for luma and chroma simultaneously,
/// sharing the 4 weight vectors in aarch64 NEON registers.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot16_dual(luma: &[f32], chroma: &[f32], w: &[f32; 16]) -> (f32, f32) {
    use std::arch::aarch64::*;
    unsafe {
        let lp = luma.as_ptr();
        let cp = chroma.as_ptr();
        let wp = w.as_ptr();

        let w0 = vld1q_f32(wp);
        let w1 = vld1q_f32(wp.add(4));
        let w2 = vld1q_f32(wp.add(8));
        let w3 = vld1q_f32(wp.add(12));

        let mut sl0 = vmulq_f32(vld1q_f32(lp), w0);
        let mut sc0 = vmulq_f32(vld1q_f32(cp), w0);
        let mut sl1 = vmulq_f32(vld1q_f32(lp.add(4)), w1);
        let mut sc1 = vmulq_f32(vld1q_f32(cp.add(4)), w1);
        sl0 = vfmaq_f32(sl0, vld1q_f32(lp.add(8)), w2);
        sc0 = vfmaq_f32(sc0, vld1q_f32(cp.add(8)), w2);
        sl1 = vfmaq_f32(sl1, vld1q_f32(lp.add(12)), w3);
        sc1 = vfmaq_f32(sc1, vld1q_f32(cp.add(12)), w3);

        (
            vaddvq_f32(vaddq_f32(sl0, sl1)),
            vaddvq_f32(vaddq_f32(sc0, sc1)),
        )
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot16_dual(luma: &[f32], chroma: &[f32], w: &[f32; 16]) -> (f32, f32) {
    let mut sl = 0.0_f32;
    let mut sc = 0.0_f32;
    for k in 0..16 {
        sl += luma[k] * w[k];
        sc += chroma[k] * w[k];
    }
    (sl, sc)
}

/// Resample both luma (`demod`) and chroma (`demod_burst`) in one L1-cache-friendly pass.
pub fn resample_luma_and_chroma(
    demod: &[f32],
    demod_burst: &[f32],
    _lineoffset: usize,
    sinc_lut: &[[f32; 16]],
    s: &TbcScratch,
    luma_u16_out: &mut [u16],
    chroma_f32_out: &mut [f32],
) {
    debug_assert_eq!(luma_u16_out.len(), FIELD_SAMPLES);
    debug_assert_eq!(chroma_f32_out.len(), FIELD_SAMPLES);

    let locs = &s.loc[..FIELD_SAMPLES];
    let wows = &s.wow[..FIELD_SAMPLES];

    let max_valid_ci = demod.len().saturating_sub(9);
    let phase_scale = SINC_LUT_PHASES as f32;
    let k_hz = (OUT_SCALE / HZ_IRE) as f32;
    let b_hz = ((-IRE0 / HZ_IRE - VSYNC_IRE) * OUT_SCALE + OUTPUT_ZERO + 0.5) as f32;

    for i in 0..FIELD_SAMPLES {
        let coord = locs[i];
        let wow = wows[i];
        if coord >= 7.0 && (coord as usize) < max_valid_ci {
            let ci = coord as usize;
            let frac = coord - ci as f32;
            let phase = (frac * phase_scale + 0.5) as usize;
            let w = unsafe { sinc_lut.get_unchecked(phase.min(SINC_LUT_PHASES)) };
            let base = ci - 7;

            let (l_val, c_val) = dot16_dual(
                unsafe { demod.get_unchecked(base..base + 16) },
                unsafe { demod_burst.get_unchecked(base..base + 16) },
                w,
            );

            let hz = l_val * wow;
            let scaled = (hz * k_hz + b_hz).clamp(0.0, 65535.0);
            luma_u16_out[i] = scaled as u16;
            chroma_f32_out[i] = c_val * wow;
        } else {
            luma_u16_out[i] = 0;
            chroma_f32_out[i] = 0.0;
        }
    }
}

/// Exact port of `doc.py::detect_dropouts_rf`.
pub fn detect_dropouts(
    envelope: &[f32],
    linelocs: &[f64],
    lineoffset: usize,
    linecount: usize,
) -> Dropouts {
    let mut out = Dropouts {
        field_line: Vec::new(),
        startx: Vec::new(),
        endx: Vec::new(),
    };
    if envelope.is_empty() {
        return out;
    }

    let mut acc = [0.0_f32; 4];
    for ch in envelope.chunks_exact(4) {
        acc[0] += ch[0];
        acc[1] += ch[1];
        acc[2] += ch[2];
        acc[3] += ch[3];
    }
    let sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    let mean_env = sum / envelope.len() as f32;
    let thr = mean_env * DOD_THRESHOLD_P;
    let thr_up = thr * DOD_HYSTERESIS;

    let start_line = lineoffset + 1;
    let end_line = (linelocs.len() - 1).min(linecount + start_line + 1);
    let start_rf = (linelocs[start_line].floor().max(0.0) as usize).min(envelope.len());
    let end_rf = (linelocs[end_line].ceil().max(0.0) as usize).min(envelope.len());
    if start_rf >= end_rf {
        return out;
    }

    let mut raw_starts: Vec<usize> = Vec::new();
    let mut raw_ends: Vec<usize> = Vec::new();
    let mut in_dod = false;

    for i in start_rf..end_rf {
        let v = envelope[i];
        if !in_dod {
            if v <= thr {
                let can_open = match raw_ends.last() {
                    None => true,
                    Some(&last_end) => i.saturating_sub(last_end) > DOD_MERGE_THRESHOLD,
                };
                if can_open {
                    raw_starts.push(i);
                    in_dod = true;
                }
            }
        } else if v >= thr_up {
            raw_ends.push(i);
            in_dod = false;
        }
    }
    if in_dod {
        raw_ends.push(end_rf);
    }

    map_dropouts_to_lines(&raw_starts, &raw_ends, linelocs, start_line, end_line, lineoffset, &mut out);
    out
}

/// Dropouts against a rolling baseline: each line is compared with the median envelope of the
/// ~16 lines around it, and shallower dips count too when the discriminator left the legal FM
/// range there. `envelope` carries that flag in its sign bit (`demod.rs`).
pub fn detect_dropouts_local(
    envelope: &[f32],
    linelocs: &[f64],
    lineoffset: usize,
    linecount: usize,
) -> Dropouts {
    let mut out = Dropouts {
        field_line: Vec::new(),
        startx: Vec::new(),
        endx: Vec::new(),
    };
    let start_line = lineoffset + 1;
    let end_line = (linelocs.len() - 1).min(linecount + start_line + 1);
    let bound = |l: usize| (linelocs[l].max(0.0) as usize).min(envelope.len());

    // Per-line level: median of every 32nd sample, so a dropout does not lower it.
    let mut buf: Vec<f32> = Vec::with_capacity(128);
    let mut median = |values: &mut dyn Iterator<Item = f32>| -> f32 {
        buf.clear();
        buf.extend(values);
        if buf.is_empty() {
            return 0.0;
        }
        let mid = buf.len() / 2;
        *buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
    };
    let levels: Vec<f32> = (start_line..end_line)
        .map(|l| median(&mut envelope[bound(l)..bound(l + 1).max(bound(l))].iter().step_by(32).map(|v| v.abs())))
        .collect();
    // The healthy level of this field: a high percentile survives the loss of most lines.
    let mut sorted = levels.clone();
    sorted.sort_unstable_by(|a, b| a.total_cmp(b));
    let field_level = sorted.get(sorted.len() * 9 / 10).copied().unwrap_or(0.0);

    let mut raw_starts: Vec<usize> = Vec::new();
    let mut raw_ends: Vec<usize> = Vec::new();
    let mut open: Option<usize> = None;
    let mut last_bad = usize::MAX; // last sample with an out-of-range frequency
    let mut dip = usize::MAX; // start of the current moderate dip
    for (n, l) in (start_line..end_line).enumerate() {
        let window = &levels[n.saturating_sub(DOD_BASELINE_LINES / 2)..(n + DOD_BASELINE_LINES / 2 + 1).min(levels.len())];
        // A long loss of RF must not become its own reference.
        let base = median(&mut window.iter().copied()).max(0.5 * field_level);
        let (deep, joint) = (DOD_THRESHOLD_P * base, DOD_JOINT_THRESHOLD_P * base);
        let close = joint.min(deep * DOD_HYSTERESIS);
        let (lo, hi) = (bound(l), bound(l + 1));
        for (i, &raw) in envelope.iter().enumerate().take(hi).skip(lo) {
            let v = raw.abs();
            if raw.is_sign_negative() {
                last_bad = i;
            }
            if v > joint {
                if let Some(s) = open.take() {
                    raw_starts.push(s);
                    raw_ends.push(i);
                }
                dip = usize::MAX;
                continue;
            }
            if dip == usize::MAX {
                dip = i;
            }
            let fm_bad = last_bad != usize::MAX && i - last_bad <= DOD_FM_REACH;
            match open {
                None if v <= deep => open = Some(i),
                None if fm_bad => open = Some(dip),
                Some(s) if v >= close && !fm_bad => {
                    raw_starts.push(s);
                    raw_ends.push(i);
                    open = None;
                    dip = i;
                }
                _ => {}
            }
        }
    }
    if let Some(s) = open {
        raw_starts.push(s);
        raw_ends.push(bound(end_line));
    }

    // Join neighbours, as the noise between two dips is not picture either.
    let mut n = 0;
    for k in 0..raw_starts.len() {
        if n > 0 && raw_starts[k].saturating_sub(raw_ends[n - 1]) <= DOD_MERGE_THRESHOLD {
            raw_ends[n - 1] = raw_ends[k].max(raw_ends[n - 1]);
        } else {
            raw_starts[n] = raw_starts[k];
            raw_ends[n] = raw_ends[k];
            n += 1;
        }
    }
    map_dropouts_to_lines(&raw_starts[..n], &raw_ends[..n], linelocs, start_line, end_line, lineoffset, &mut out);
    out
}

/// Split RF sample ranges into per-line TBC pixel ranges.
fn map_dropouts_to_lines(
    raw_starts: &[usize],
    raw_ends: &[usize],
    linelocs: &[f64],
    start_line: usize,
    end_line: usize,
    lineoffset: usize,
    out: &mut Dropouts,
) {
    let mut line_idx = start_line;
    for (&s, &e) in raw_starts.iter().zip(raw_ends.iter()) {
        if e.saturating_sub(s) <= DOD_MIN_LENGTH {
            continue;
        }
        let mut cur_s = s as f64;
        let end_f = e as f64;
        while line_idx < end_line && linelocs[line_idx + 1] <= cur_s {
            line_idx += 1;
        }
        let mut li = line_idx;
        while li < end_line && cur_s < end_f {
            let l0 = linelocs[li];
            let l1 = linelocs[li + 1];
            let llen = (l1 - l0).max(1.0);
            let seg_end = end_f.min(l1);
            let sx = (((cur_s - l0) / llen) * FIELD_WIDTH as f64).floor().max(0.0) as usize;
            let ex = (((seg_end - l0) / llen) * FIELD_WIDTH as f64)
                .ceil()
                .min(FIELD_WIDTH as f64) as usize;
            if ex > sx {
                out.field_line.push(li - lineoffset);
                out.startx.push(sx);
                out.endx.push(ex);
            }
            cur_s = seg_end;
            li += 1;
        }
    }
}

/// Exact port of `core.py:2944` `syncConf`.
pub fn compute_sync_conf(linelocs: &[f64], lineoffset: usize, linecount: usize) -> i32 {
    let end = (lineoffset + linecount).min(linelocs.len());
    if end <= lineoffset + 2 {
        return 45;
    }
    let mut prev_d = linelocs[lineoffset + 1] - linelocs[lineoffset];
    for i in (lineoffset + 1)..(end - 1) {
        let d = linelocs[i + 1] - linelocs[i];
        if (d - prev_d).abs() > 4.0 {
            return 45;
        }
        prev_d = d;
    }
    100
}

/// Compute bPSNR on line 22 (12..62 us in TBC coordinates) for `.tbc.json` `vitsMetrics`.
pub fn compute_vits_metrics(luma_u16: &[u16]) -> VitsMetrics {
    const LINE: usize = 22;
    let x0 = (12.0 * 17.734_475) as usize;
    let x1 = (62.0 * 17.734_475) as usize;
    let row = &luma_u16[LINE * FIELD_WIDTH..LINE * FIELD_WIDTH + FIELD_WIDTH];
    let slice = &row[x0..x1.min(FIELD_WIDTH)];
    let n = slice.len() as f64;
    let mean = slice.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = slice
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std = var.sqrt();
    let b_psnr = if std > 0.0 {
        let full_ire100 = 100.0 * OUT_SCALE;
        let psnr = 20.0 * (full_ire100 / std).log10();
        if psnr.is_finite() {
            Some((psnr * 10.0).round() / 10.0)
        } else {
            None
        }
    } else {
        None
    };

    VitsMetrics { b_psnr, w_snr: None }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Strong first half, weak second half, one real dropout in each.
    #[test]
    fn local_baseline_follows_a_weak_head() {
        let linelocs: Vec<f64> = (0..323).map(|i| i as f64 * IN_LINE_LEN).collect();
        let mut env: Vec<f32> = (0..323 * 2560).map(|k| if k < 160 * 2560 { 1000.0 } else { 300.0 }).collect();
        env[50 * 2560 + 500..50 * 2560 + 700].fill(150.0);
        env[250 * 2560 + 500..250 * 2560 + 700].fill(100.0);
        // Moderate dips count only where the FM went out of range (sign bit).
        env[50 * 2560 + 520] = -150.0;
        env[250 * 2560 + 520] = -100.0;
        env[100 * 2560 + 500..100 * 2560 + 700].fill(350.0);

        let d = detect_dropouts_local(&env, &linelocs, 2, 312);
        assert_eq!(d.field_line, vec![48, 248]);
        assert!(d.startx.iter().all(|&x| (220..=222).contains(&x)));
        assert!(d.endx.iter().all(|&x| (309..=312).contains(&x)));
    }

    #[test]
    fn losing_most_of_the_field_is_still_a_dropout() {
        let linelocs: Vec<f64> = (0..323).map(|i| i as f64 * IN_LINE_LEN).collect();
        for good_lines in [0, 120] {
            let env: Vec<f32> = (0..323 * 2560).map(|k| if k < good_lines * 2560 { 1000.0 } else { 0.0 }).collect();
            let d = detect_dropouts_local(&env, &linelocs, 2, 312);
            let whole = d.startx.iter().zip(&d.endx).filter(|&(&a, &b)| a == 0 && b == FIELD_WIDTH).count();
            assert!(whole >= 312 - good_lines, "{good_lines}: {whole}");
        }
    }
}
