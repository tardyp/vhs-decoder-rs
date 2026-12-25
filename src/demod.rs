use crate::enhance::EnhanceOpts;
use crate::fft::FftPlan;
use crate::filters::{
    biquad_peaking_mag_half, butter_bandpass_sos, butter_highpass_sos, butter_lowpass_sos,
    gen_firwin_hamming_half, gen_ramp_filter_half, gen_video_deemp_half, sos_freqz_mag_half,
};
use crate::fm_enhance::{excise_clicks, local_power, CarrierTracker, Nlde, TrackScratch};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

pub const FS_HZ: f64 = 40_000_000.0;
pub const FS_MHZ: f64 = 40.0;
pub const NYQUIST_HZ: f64 = 20_000_000.0;

pub const BLOCK_LOG2: usize = 15;
pub const BLOCK_LEN: usize = 1 << BLOCK_LOG2; // 32768
pub const BLOCK_HALF: usize = BLOCK_LEN / 2; // 16384
pub const BLOCK_CUT: usize = 1024;
pub const BLOCK_STRIDE: usize = BLOCK_LEN - 2 * BLOCK_CUT; // 30720

const DIFF_DEMOD_CHECK_VALUE: f32 = 9_600_000.0;
const FM_MIN_HZ: f32 = 2_500_000.0;
const FM_MAX_HZ: f32 = 6_500_000.0;
const CHROMA_OFFSET: usize = 5;
const F05_OFFSET: usize = 32;

pub struct DemodFilters {
    /// RFVideo[k] * hilbert_scale[k] / (2 * BLOCK_LEN) for k = 0..=16384
    pub rf_video_hilbert: Vec<f32>,
    /// FVideo[k] / (2 * BLOCK_LEN)
    pub f_video_re: Vec<f32>,
    pub f_video_im: Vec<f32>,
    pub f_video_nyq: f32,
    /// FVideo05[k] / (2 * BLOCK_LEN)
    pub f_video05_re: Vec<f32>,
    pub f_video05_im: Vec<f32>,
    pub f_video05_nyq: f32,
    /// |FVideoBurst[k]|^2 / (2 * BLOCK_LEN)
    pub f_chroma: Vec<f32>,
    pub f_chroma_nyq: f32,
    /// |FEnvPost[k]|^2 / (2 * BLOCK_LEN) — frequency-domain zero-phase 700 kHz LPF (5x faster than serial IIR!)
    pub f_env_gain: Vec<f32>,
    pub f_env_nyq: f32,

    pub fft: FftPlan,

    fm_declick: bool,
    dod_local: bool,
    tracker: Option<CarrierTracker>,
    nlde: Option<Nlde>,
}

impl DemodFilters {
    pub fn new_secam_vhs_40mhz(opts: EnhanceOpts) -> Self {
        let inv_2n = 1.0 / (2.0 * BLOCK_LEN as f64);

        // 1. RFVideo = |butter(20, 5.91M lp)| * |butter(12, 1.32M hp)| * |peaking(4.3M, 4dB, 10M)| * ramp
        let lpf_extra = butter_lowpass_sos(20, 5_910_000.0 / NYQUIST_HZ);
        let hpf_extra = butter_highpass_sos(12, 1_320_000.0 / NYQUIST_HZ);
        let lpf_mag = sos_freqz_mag_half(&lpf_extra, BLOCK_LEN);
        let hpf_mag = sos_freqz_mag_half(&hpf_extra, BLOCK_LEN);
        let peak_mag = biquad_peaking_mag_half(
            4_300_000.0 / NYQUIST_HZ,
            4.0,
            10_000_000.0 / NYQUIST_HZ,
            BLOCK_LEN,
        );
        let ramp = gen_ramp_filter_half(626_953.0, NYQUIST_HZ, BLOCK_LEN);

        let mut rf_video_hilbert = Vec::with_capacity(BLOCK_HALF + 1);
        for k in 0..=BLOCK_HALF {
            let rf = lpf_mag[k] * hpf_mag[k] * peak_mag[k] * ramp[k];
            let h_scale = if k == 0 || k == BLOCK_HALF { 1.0 } else { 2.0 };
            rf_video_hilbert.push((rf * h_scale * inv_2n) as f32);
        }

        // 2. Main de-emphasis + post-demod LPF (order 6 @ 3.4 MHz) + F05 (65-tap Hamming 0.5 MHz)
        let deemp = gen_video_deemp_half(273_755.82, 13.9794, 0.462088186, FS_HZ, BLOCK_LEN);
        let lpf_video = butter_lowpass_sos(6, 3_400_000.0 / NYQUIST_HZ);
        let lpf_video_mag = sos_freqz_mag_half(&lpf_video, BLOCK_LEN);
        let f05 = gen_firwin_hamming_half(65, 0.5 / 20.0, BLOCK_LEN);

        let mut f_video_re = Vec::with_capacity(BLOCK_HALF);
        let mut f_video_im = Vec::with_capacity(BLOCK_HALF);
        let mut f_video05_re = Vec::with_capacity(BLOCK_HALF);
        let mut f_video05_im = Vec::with_capacity(BLOCK_HALF);
        for k in 0..BLOCK_HALF {
            let fv = deemp[k] * lpf_video_mag[k] * inv_2n;
            let fv05 = fv * f05[k];
            f_video_re.push(fv.re as f32);
            f_video_im.push(fv.im as f32);
            f_video05_re.push(fv05.re as f32);
            f_video05_im.push(fv05.im as f32);
        }
        let f_video_nyq = (deemp[BLOCK_HALF].re * lpf_video_mag[BLOCK_HALF] * inv_2n) as f32;
        let f_video05_nyq =
            (deemp[BLOCK_HALF].re * lpf_video_mag[BLOCK_HALF] * f05[BLOCK_HALF].re * inv_2n) as f32;

        // 3. Chroma RF BPF: |butter(4, [350k, 1.3M] / 20M, bp)|^2 / (2*N)
        let chroma_sos = butter_bandpass_sos(4, 350_000.0 / NYQUIST_HZ, 1_300_000.0 / NYQUIST_HZ);
        let chroma_mag = sos_freqz_mag_half(&chroma_sos, BLOCK_LEN);
        let mut f_chroma = Vec::with_capacity(BLOCK_HALF);
        for k in 0..BLOCK_HALF {
            f_chroma.push((chroma_mag[k] * chroma_mag[k] * inv_2n) as f32);
        }
        let f_chroma_nyq = (chroma_mag[BLOCK_HALF] * chroma_mag[BLOCK_HALF] * inv_2n) as f32;

        // 4. Envelope post-LPF: |butter(1, 700k / 20M, lp)|^2 / (2*N)
        let env_sos = butter_lowpass_sos(1, 700_000.0 / NYQUIST_HZ);
        let env_mag = sos_freqz_mag_half(&env_sos, BLOCK_LEN);
        let mut f_env_gain = Vec::with_capacity(BLOCK_HALF);
        for k in 0..BLOCK_HALF {
            f_env_gain.push((env_mag[k] * env_mag[k] * inv_2n) as f32);
        }
        let f_env_nyq = (env_mag[BLOCK_HALF] * env_mag[BLOCK_HALF] * inv_2n) as f32;

        Self {
            rf_video_hilbert,
            f_video_re,
            f_video_im,
            f_video_nyq,
            f_video05_re,
            f_video05_im,
            f_video05_nyq,
            f_chroma,
            f_chroma_nyq,
            f_env_gain,
            f_env_nyq,
            fft: FftPlan::new_pow2(BLOCK_LOG2),
            fm_declick: opts.fm_declick,
            dod_local: opts.dod_local,
            tracker: opts.fm_track.then(CarrierTracker::new),
            nlde: opts.nlde.then(Nlde::new),
        }
    }
}

pub struct DemodScratch {
    rf_re: Vec<f32>,
    rf_im: Vec<f32>,
    tmp_re: Vec<f32>,
    tmp_im: Vec<f32>,
    z_re: Vec<f32>,
    z_im: Vec<f32>,
    demod: Vec<f32>,
    demod_diff: Vec<f32>,
    demod_re: Vec<f32>,
    demod_im: Vec<f32>,
    time_buf: Vec<f32>,
    power: Vec<f32>,
    track: Option<TrackScratch>,
    nl_re: Vec<f32>,
    nl_im: Vec<f32>,
}

impl DemodScratch {
    pub fn new(filters: &DemodFilters) -> Self {
        Self {
            rf_re: vec![0.0; BLOCK_HALF],
            rf_im: vec![0.0; BLOCK_HALF],
            tmp_re: vec![0.0; BLOCK_HALF],
            tmp_im: vec![0.0; BLOCK_HALF],
            z_re: vec![0.0; BLOCK_LEN],
            z_im: vec![0.0; BLOCK_LEN],
            demod: vec![0.0; BLOCK_LEN],
            demod_diff: vec![0.0; BLOCK_LEN],
            demod_re: vec![0.0; BLOCK_HALF],
            demod_im: vec![0.0; BLOCK_HALF],
            time_buf: vec![0.0; BLOCK_LEN],
            power: Vec::new(),
            track: filters.tracker.as_ref().map(|_| TrackScratch::new()),
            nl_re: vec![0.0; if filters.nlde.is_some() { BLOCK_HALF } else { 0 }],
            nl_im: vec![0.0; if filters.nlde.is_some() { BLOCK_HALF } else { 0 }],
        }
    }
}

/// Fast vectorized atan2 approximation matching `vhs-decode/src/lib.rs:14-49`.
#[inline(always)]
fn atan2f_fast(y: f32, x: f32) -> f32 {
    const A1: f32 = 0.99997726;
    const A3: f32 = -0.33262347;
    const A5: f32 = 0.19354346;
    const A7: f32 = -0.11643287;
    const A9: f32 = 0.05265332;
    const A11: f32 = -0.01172120;

    let x = x + f32::MIN_POSITIVE.copysign(x);
    let swap = x.abs() < y.abs();
    let t = if swap { x / y } else { y / x };
    let t2 = t * t;
    let mut r = t * (A1 + t2 * (A3 + t2 * (A5 + t2 * (A7 + t2 * (A9 + t2 * A11)))));
    if swap {
        r = FRAC_PI_2.copysign(t) - r;
    }
    if x < 0.0 {
        r += PI.copysign(y);
    }
    r
}

/// Explicit aarch64 NEON 4-wide SIMD phase-difference FM demodulator (`arg(z[i]*conj(z[i-1])) mod 2pi`).
#[cfg(target_arch = "aarch64")]
pub fn unwrap_hilbert_split_f32(z_re: &[f32], z_im: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    let scale = (FS_HZ as f32) / TAU;
    let n = z_re.len();
    out[0] = 0.0;
    unsafe {
        let v_a1 = vdupq_n_f32(0.99997726);
        let v_a3 = vdupq_n_f32(-0.33262347);
        let v_a5 = vdupq_n_f32(0.19354346);
        let v_a7 = vdupq_n_f32(-0.11643287);
        let v_a9 = vdupq_n_f32(0.05265332);
        let v_a11 = vdupq_n_f32(-0.01172120);
        let v_min_pos = vdupq_n_f32(f32::MIN_POSITIVE);
        let v_half_pi = vdupq_n_f32(FRAC_PI_2);
        let v_pi = vdupq_n_f32(PI);
        let v_tau = vdupq_n_f32(TAU);
        let v_scale = vdupq_n_f32(scale);
        let v_zero = vdupq_n_f32(0.0);
        let v_sign_mask = vdupq_n_u32(0x8000_0000);

        let rp = z_re.as_ptr();
        let ip = z_im.as_ptr();
        let op = out.as_mut_ptr();

        let mut i = 1usize;
        while i + 4 <= n {
            let ar = vld1q_f32(rp.add(i));
            let ai = vld1q_f32(ip.add(i));
            let br = vld1q_f32(rp.add(i - 1));
            let bi = vld1q_f32(ip.add(i - 1));

            let x0 = vfmaq_f32(vmulq_f32(ar, br), ai, bi);
            let y = vfmsq_f32(vmulq_f32(ai, br), ar, bi);

            let x_sign = vandq_u32(vreinterpretq_u32_f32(x0), v_sign_mask);
            let x = vaddq_f32(
                x0,
                vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v_min_pos), x_sign)),
            );

            let swap = vcltq_f32(vabsq_f32(x), vabsq_f32(y));
            let num = vbslq_f32(swap, x, y);
            let den = vbslq_f32(swap, y, x);
            let t = vdivq_f32(num, den);
            let t2 = vmulq_f32(t, t);

            let mut p = vfmaq_f32(v_a9, t2, v_a11);
            p = vfmaq_f32(v_a7, t2, p);
            p = vfmaq_f32(v_a5, t2, p);
            p = vfmaq_f32(v_a3, t2, p);
            p = vfmaq_f32(v_a1, t2, p);
            let mut r = vmulq_f32(t, p);

            let t_sign = vandq_u32(vreinterpretq_u32_f32(t), v_sign_mask);
            let signed_hpi =
                vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v_half_pi), t_sign));
            r = vbslq_f32(swap, vsubq_f32(signed_hpi, r), r);

            let x_neg = vcltq_f32(x, v_zero);
            let y_sign = vandq_u32(vreinterpretq_u32_f32(y), v_sign_mask);
            let signed_pi = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(v_pi), y_sign));
            r = vbslq_f32(x_neg, vaddq_f32(r, signed_pi), r);

            let r_neg = vcltq_f32(r, v_zero);
            r = vbslq_f32(r_neg, vaddq_f32(r, v_tau), r);

            vst1q_f32(op.add(i), vmulq_f32(r, v_scale));
            i += 4;
        }
        while i < n {
            let ar = z_re[i];
            let ai = z_im[i];
            let br = z_re[i - 1];
            let bi = z_im[i - 1];
            let re = ar * br + ai * bi;
            let im = ai * br - ar * bi;
            let mut d = atan2f_fast(im, re);
            if d < 0.0 {
                d += TAU;
            }
            out[i] = d * scale;
            i += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub fn unwrap_hilbert_split_f32(z_re: &[f32], z_im: &[f32], out: &mut [f32]) {
    let scale = (FS_HZ as f32) / TAU;
    let n = z_re.len();
    out[0] = 0.0;
    for i in 1..n {
        let ar = z_re[i];
        let ai = z_im[i];
        let br = z_re[i - 1];
        let bi = z_im[i - 1];
        let re = ar * br + ai * bi;
        let im = ai * br - ar * bi;
        let mut d = atan2f_fast(im, re);
        if d < 0.0 {
            d += TAU;
        }
        out[i] = d * scale;
    }
}

/// Spike-repair FM demodulator on `ediff1d(z, to_begin=0)` (rare cold path).
fn unwrap_hilbert_diff_split_f32(z_re: &[f32], z_im: &[f32], out: &mut [f32]) {
    let scale = (FS_HZ as f32) / TAU;
    let inv_tau = 1.0_f32 / TAU;
    out[0] = 0.0;
    let mut prev_phi = atan2f_fast(0.0, 0.0);
    for i in 1..z_re.len() {
        let dr = z_re[i] - z_re[i - 1];
        let di = z_im[i] - z_im[i - 1];
        let phi = atan2f_fast(di, dr);
        let d = phi - prev_phi;
        prev_phi = phi;
        let wrapped = d - (d * inv_tau).floor() * TAU;
        out[i] = wrapped * scale;
    }
}

/// Spike repair matching `vhsdecode/demod.py:replace_spikes`.
fn replace_spikes(demod: &mut [f32], diffed: &[f32], max_value: f32) {
    let len = demod.len();
    let mut to_fix = Vec::new();
    for (i, &v) in demod.iter().enumerate() {
        if v > max_value {
            to_fix.push(i);
        }
    }
    for i in to_fix {
        let start = i.saturating_sub(8);
        let end = (i + 30).min(len - 1);
        if start >= end {
            continue;
        }
        let max_orig = demod[start..end]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let max_diff = diffed[start..end]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if max_diff < max_orig {
            demod[start..end].copy_from_slice(&diffed[start..end]);
        }
    }
}

/// `--dod_local` needs to know where the raw discriminator left the legal FM range, which
/// de-emphasis hides later on. The envelope is non-negative, so its sign bit carries that flag.
fn flag_fm_out_of_range(demod: &[f32], out_env: &mut [f32]) {
    // The envelope path is delayed by 4 samples.
    let src = &demod[BLOCK_CUT - 4..BLOCK_LEN - BLOCK_CUT - 4];
    for (e, &f) in out_env.iter_mut().zip(src) {
        let bad = !(FM_MIN_HZ..=FM_MAX_HZ).contains(&f);
        let mag = e.max(0.0);
        *e = if bad { -mag } else { mag };
    }
}

/// Demodulate one 32768-sample RF block using Apple Accelerate vDSP split-complex FFTs
/// (including frequency-domain zero-phase `FEnvPost` — 5x faster than serial IIR!).
pub fn demod_block(
    raw: &[i16],
    filters: &DemodFilters,
    s: &mut DemodScratch,
    enable_dod: bool,
    out_demod: &mut [f32],
    out_demod05: &mut [f32],
    out_chroma: &mut [f32],
    out_env: &mut [f32],
) {
    debug_assert_eq!(raw.len(), BLOCK_LEN);
    debug_assert_eq!(out_demod.len(), BLOCK_STRIDE);

    // 1. Pack i16 -> split-complex (even/odd) directly & run single shared forward real FFT
    for k in 0..BLOCK_HALF {
        s.rf_re[k] = raw[2 * k] as f32;
        s.rf_im[k] = raw[2 * k + 1] as f32;
    }
    filters.fft.rfft_forward_packed(&mut s.rf_re, &mut s.rf_im);

    // 2. Chroma RF BPF (real gain -> inverse real FFT -> roll +5 -> remove DC)
    s.tmp_re[0] = s.rf_re[0] * filters.f_chroma[0];
    s.tmp_im[0] = s.rf_im[0] * filters.f_chroma_nyq;
    for k in 1..BLOCK_HALF {
        let g = filters.f_chroma[k];
        s.tmp_re[k] = s.rf_re[k] * g;
        s.tmp_im[k] = s.rf_im[k] * g;
    }
    filters
        .fft
        .rfft_inverse(&mut s.tmp_re, &mut s.tmp_im, &mut s.time_buf);

    let mut acc = [0.0_f32; 4];
    for ch in s.time_buf.chunks_exact(4) {
        acc[0] += ch[0];
        acc[1] += ch[1];
        acc[2] += ch[2];
        acc[3] += ch[3];
    }
    let mean_chroma = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * (1.0 / BLOCK_LEN as f32);
    let chroma_src = &s.time_buf[BLOCK_CUT - CHROMA_OFFSET..BLOCK_LEN - BLOCK_CUT - CHROMA_OFFSET];
    for (d, &v) in out_chroma.iter_mut().zip(chroma_src.iter()) {
        *d = v - mean_chroma;
    }

    // 3. Luma RF filter + Hilbert analytic signal via single split-complex C2C inverse FFT
    s.z_re[0] = s.rf_re[0] * filters.rf_video_hilbert[0];
    s.z_im[0] = 0.0;
    for k in 1..BLOCK_HALF {
        let g = filters.rf_video_hilbert[k];
        s.z_re[k] = s.rf_re[k] * g;
        s.z_im[k] = s.rf_im[k] * g;
    }
    s.z_re[BLOCK_HALF] = s.rf_im[0] * filters.rf_video_hilbert[BLOCK_HALF];
    s.z_im[BLOCK_HALF] = 0.0;
    s.z_re[BLOCK_HALF + 1..BLOCK_LEN].fill(0.0);
    s.z_im[BLOCK_HALF + 1..BLOCK_LEN].fill(0.0);
    filters.fft.cfft_inverse_inplace(&mut s.z_re, &mut s.z_im);

    // 4. RF Envelope via vDSP frequency-domain zero-phase FEnvPost (~45 us vs 300 us serial IIR!)
    if enable_dod {
        // Pack |z_re| rolled by +4 directly into split-complex (even/odd)
        s.tmp_re[0] = s.z_re[BLOCK_LEN - 4].abs();
        s.tmp_im[0] = s.z_re[BLOCK_LEN - 3].abs();
        s.tmp_re[1] = s.z_re[BLOCK_LEN - 2].abs();
        s.tmp_im[1] = s.z_re[BLOCK_LEN - 1].abs();
        for k in 2..BLOCK_HALF {
            let base = 2 * k - 4;
            s.tmp_re[k] = s.z_re[base].abs();
            s.tmp_im[k] = s.z_re[base + 1].abs();
        }
        filters.fft.rfft_forward_packed(&mut s.tmp_re, &mut s.tmp_im);
        s.tmp_re[0] *= filters.f_env_gain[0];
        s.tmp_im[0] *= filters.f_env_nyq;
        for k in 1..BLOCK_HALF {
            let g = filters.f_env_gain[k];
            s.tmp_re[k] *= g;
            s.tmp_im[k] *= g;
        }
        filters.fft.rfft_inverse_packed(&mut s.tmp_re, &mut s.tmp_im);
        // Unpack [BLOCK_CUT..BLOCK_LEN-BLOCK_CUT] directly into out_env (BLOCK_CUT is even!)
        let k0 = BLOCK_CUT / 2;
        let k1 = (BLOCK_LEN - BLOCK_CUT) / 2;
        for (idx, k) in (k0..k1).enumerate() {
            out_env[2 * idx] = s.tmp_re[k];
            out_env[2 * idx + 1] = s.tmp_im[k];
        }
    }

    // 5. NEON FM Demodulation + conditional spike repair
    unwrap_hilbert_split_f32(&s.z_re, &s.z_im, &mut s.demod);
    if enable_dod && filters.dod_local {
        flag_fm_out_of_range(&s.demod, out_env);
    }
    if filters.fm_declick || filters.tracker.is_some() {
        local_power(&s.z_re, &s.z_im, &mut s.power);
    }
    if filters.fm_declick {
        excise_clicks(&s.z_re, &s.z_im, &s.power, &mut s.demod);
    }
    if let (Some(tracker), Some(track)) = (&filters.tracker, &mut s.track) {
        tracker.apply(&filters.fft, &s.z_re, &s.z_im, &s.power, &mut s.demod, track);
        if filters.fm_declick {
            excise_clicks(&s.z_re, &s.z_im, &s.power, &mut s.demod);
        }
    }
    let max_demod = s.demod[20..BLOCK_LEN - 20]
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    if max_demod > DIFF_DEMOD_CHECK_VALUE {
        unwrap_hilbert_diff_split_f32(&s.z_re, &s.z_im, &mut s.demod_diff);
        replace_spikes(&mut s.demod, &s.demod_diff, DIFF_DEMOD_CHECK_VALUE);
    }

    // 6. Post-demod forward real FFT -> FVideo & FVideo05
    filters
        .fft
        .rfft_forward(&s.demod, &mut s.demod_re, &mut s.demod_im);

    // 6a. Video (deemp * LPF) -> unpack directly into out_demod!
    s.tmp_re[0] = s.demod_re[0] * filters.f_video_re[0];
    s.tmp_im[0] = s.demod_im[0] * filters.f_video_nyq;
    for k in 1..BLOCK_HALF {
        let xr = s.demod_re[k];
        let xi = s.demod_im[k];
        let hr = filters.f_video_re[k];
        let hi = filters.f_video_im[k];
        s.tmp_re[k] = xr * hr - xi * hi;
        s.tmp_im[k] = xr * hi + xi * hr;
    }
    if let Some(nlde) = &filters.nlde {
        nlde.correction(
            &filters.fft,
            &s.tmp_re,
            &s.tmp_im,
            &filters.f_env_gain,
            &mut s.z_re,
            &mut s.z_im,
            &mut s.nl_re,
            &mut s.nl_im,
        );
    }
    filters.fft.rfft_inverse_packed(&mut s.tmp_re, &mut s.tmp_im);
    if filters.nlde.is_some() {
        for k in 0..BLOCK_HALF {
            s.tmp_re[k] -= s.nl_re[k];
            s.tmp_im[k] -= s.nl_im[k];
        }
    }
    let k0 = BLOCK_CUT / 2;
    let k1 = (BLOCK_LEN - BLOCK_CUT) / 2;
    for (idx, k) in (k0..k1).enumerate() {
        out_demod[2 * idx] = s.tmp_re[k];
        out_demod[2 * idx + 1] = s.tmp_im[k];
    }

    // 6b. Video05 (deemp * LPF * F05, roll -32) -> unpack directly into out_demod05!
    s.tmp_re[0] = s.demod_re[0] * filters.f_video05_re[0];
    s.tmp_im[0] = s.demod_im[0] * filters.f_video05_nyq;
    for k in 1..BLOCK_HALF {
        let xr = s.demod_re[k];
        let xi = s.demod_im[k];
        let hr = filters.f_video05_re[k];
        let hi = filters.f_video05_im[k];
        s.tmp_re[k] = xr * hr - xi * hi;
        s.tmp_im[k] = xr * hi + xi * hr;
    }
    filters.fft.rfft_inverse_packed(&mut s.tmp_re, &mut s.tmp_im);
    let k0_05 = (BLOCK_CUT + F05_OFFSET) / 2;
    let k1_05 = (BLOCK_LEN - BLOCK_CUT + F05_OFFSET) / 2;
    for (idx, k) in (k0_05..k1_05).enumerate() {
        out_demod05[2 * idx] = s.tmp_re[k];
        out_demod05[2 * idx + 1] = s.tmp_im[k];
    }
}
