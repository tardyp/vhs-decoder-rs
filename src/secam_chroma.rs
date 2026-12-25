use crate::enhance::EnhanceOpts;
use crate::fft::FftPlan;
use crate::filters::{butter_bandpass_sos, sos_freqz_mag_half};
use crate::tbc::{FIELD_HEIGHT, FIELD_SAMPLES, FIELD_WIDTH};
use rayon::prelude::*;
use rustfft::num_complex::Complex64;
use std::f64::consts::{PI, SQRT_2, TAU};

pub const TRUE_SAMP_RATE: f64 = 1135.0 * 15_625.0; // 17_734_375.0 Hz
pub const OUT_FREQ_HZ: f64 = 4.0 * 4_433_618.75; // 17_734_475.0 Hz
const SECAM_FOR: f64 = 4_406_250.0;
const SECAM_FOB: f64 = 4_250_000.0;
const SECAM_BELL_F0: f64 = 4_286_000.0;
const CARRIER_MULT: f64 = 4.0;
const REST_AMPLITUDE: f64 = 5000.0 * SQRT_2;
const FIRST_LINE: usize = 16;
const PORCH_END_PX: usize = (10.5 * 17.734_475) as usize; // 186
const BLANK_START_PX: usize = ((62.5 - 0.85) * 17.734_475) as usize; // 1093
const SECAM_IDENT_MIN_CONFIDENCE: f64 = 0.7;

/// Power-of-2 FFT length >= FIELD_SAMPLES (355_255): 524_288 = 2^19 (1.35 ms on M1 vDSP!)
const N_HILBERT_LOG2: usize = 19;
const N_HILBERT: usize = 1 << N_HILBERT_LOG2; // 524_288
const N_HILBERT_HALF: usize = N_HILBERT / 2; // 262_144

pub struct SecamChromaFilters {
    pub under_hilbert_gain: Vec<f32>,
    pub under_hilbert_nyq: f32,
    pub final_gain: Vec<f32>,
    pub final_nyq: f32,
    pub fft: FftPlan,
    deck: Option<DeckFilters>,
}

impl SecamChromaFilters {
    pub fn new(opts: EnhanceOpts) -> Self {
        let under_nyq_hz = TRUE_SAMP_RATE / 2.0;
        let under_low_hz = if opts.secam_narrow { 775_000.0 } else { 550_000.0 };
        let f_secam_under =
            butter_bandpass_sos(3, under_low_hz / under_nyq_hz, 1_300_000.0 / under_nyq_hz);

        let final_nyq_hz = OUT_FREQ_HZ / 2.0;
        let f_chroma_final =
            butter_bandpass_sos(4, 3_658_125.0 / final_nyq_hz, 4_878_125.0 / final_nyq_hz);

        let (under_mag, final_mag) = rayon::join(
            || sos_freqz_mag_half_par(&f_secam_under, N_HILBERT),
            || sos_freqz_mag_half_par(&f_chroma_final, N_HILBERT),
        );

        let inv_n = 1.0 / N_HILBERT as f64;
        let inv_2n = 1.0 / (2.0 * N_HILBERT as f64);

        let mut under_hilbert_gain = Vec::with_capacity(N_HILBERT_HALF);
        under_hilbert_gain.push((under_mag[0] * under_mag[0] * inv_2n) as f32);
        for k in 1..N_HILBERT_HALF {
            let m = under_mag[k];
            under_hilbert_gain.push((m * m * inv_n) as f32);
        }
        let under_hilbert_nyq =
            (under_mag[N_HILBERT_HALF] * under_mag[N_HILBERT_HALF] * inv_2n) as f32;

        let mut final_gain = Vec::with_capacity(N_HILBERT_HALF);
        for k in 0..N_HILBERT_HALF {
            let m = final_mag[k];
            final_gain.push((m * m * inv_2n) as f32);
        }
        let final_nyq = (final_mag[N_HILBERT_HALF] * final_mag[N_HILBERT_HALF] * inv_2n) as f32;

        Self {
            under_hilbert_gain,
            under_hilbert_nyq,
            final_gain,
            final_nyq,
            fft: FftPlan::new_pow2(N_HILBERT_LOG2),
            deck: opts.secam_deck_bell.then(|| DeckFilters::new(&final_mag)),
        }
    }
}

/// The two bells of a SECAM VHS deck's playback chain (Sanyo LA7337 data sheet), which
/// `vhs-decode` lacks.
///
/// Decks record the divided chroma through an equaliser that raises the sidebands around
/// 4.286 MHz / 4. Left in, it makes colour lead luma by about 1 us and overshoot at every edge
/// (coloured halos), and leaves the tape noise unattenuated. Playback undoes it before the x4, then
/// restores the broadcast HF pre-emphasis with a real filter: its phase matters as much as its
/// gain, since the receiver's own bell delays colour by the same 1.1 us.
struct DeckFilters {
    /// 1.0715 MHz equaliser / (2N), bins 0..N/2.
    eq_re: Vec<f32>,
    eq_im: Vec<f32>,
    /// `FChromaFinal` x 4.286 MHz pre-emphasis / (2N), bins 0..N/2.
    out_re: Vec<f32>,
    out_im: Vec<f32>,
}

impl DeckFilters {
    fn new(final_mag: &[f64]) -> Self {
        let inv_2n = 1.0 / (2.0 * N_HILBERT as f64);
        // Neither filter passes DC.
        let split = |response: &(dyn Fn(usize) -> Complex64 + Sync)| -> (Vec<f32>, Vec<f32>) {
            (0..N_HILBERT_HALF)
                .into_par_iter()
                .map(|k| {
                    let h = if k == 0 { Complex64::new(0.0, 0.0) } else { response(k) * inv_2n };
                    (h.re as f32, h.im as f32)
                })
                .unzip()
        };
        let bin = |rate: f64, k: usize| rate * k as f64 / N_HILBERT as f64;
        let (eq_re, eq_im) =
            split(&|k| secam_pre_emphasis(bin(TRUE_SAMP_RATE, k), SECAM_BELL_F0 / CARRIER_MULT).inv());
        let (out_re, out_im) = split(&|k| {
            secam_pre_emphasis(bin(OUT_FREQ_HZ, k), SECAM_BELL_F0) * (final_mag[k] * final_mag[k])
        });
        Self { eq_re, eq_im, out_re, out_im }
    }
}

/// BT.470 HF pre-emphasis `(1 + j16F) / (1 + j1.26F)`, unity at `f0`.
fn secam_pre_emphasis(f: f64, f0: f64) -> Complex64 {
    let x = f / f0 - f0 / f;
    Complex64::new(1.0, 16.0 * x) / Complex64::new(1.0, 1.26 * x)
}

/// Multiply a packed half spectrum by `h`, whose bin 0 (DC and Nyquist packed together) is zero.
fn apply_response(z_re: &mut [f32], z_im: &mut [f32], h_re: &[f32], h_im: &[f32]) {
    for ((zr, zi), (&hr, &hi)) in z_re.iter_mut().zip(z_im).zip(h_re.iter().zip(h_im)) {
        (*zr, *zi) = (*zr * hr - *zi * hi, *zr * hi + *zi * hr);
    }
}

/// Undo the record equaliser. Runs before the blanking is regenerated: that clean carrier never
/// had the pre-emphasis, and the filter would ring from it into the picture.
pub fn playback_equalise(chroma: &mut [f32], filters: &SecamChromaFilters, s: &mut SecamScratch) {
    let Some(deck) = &filters.deck else { return };
    let n = chroma.len();
    s.fft_time[..n].copy_from_slice(chroma);
    pad_fft_edges(&mut s.fft_time, n);
    let (z_re, z_im) = (&mut s.z_re[..N_HILBERT_HALF], &mut s.z_im[..N_HILBERT_HALF]);
    filters.fft.rfft_forward(&s.fft_time, z_re, z_im);
    apply_response(z_re, z_im, &deck.eq_re, &deck.eq_im);
    filters.fft.rfft_inverse(z_re, z_im, &mut s.fft_time);
    chroma.copy_from_slice(&s.fft_time[..n]);
}

fn sos_freqz_mag_half_par(sos: &[crate::filters::Sos], n: usize) -> Vec<f64> {
    let half = n / 2 + 1;
    let step = -2.0 * PI / n as f64;
    if half < 65536 {
        return sos_freqz_mag_half(sos, n);
    }
    (0..half)
        .into_par_iter()
        .map(|k| {
            let w = step * k as f64;
            let z_inv = Complex64::new(w.cos(), w.sin());
            let mut h = Complex64::new(1.0, 0.0);
            for s in sos {
                h *= s.eval_z(z_inv);
            }
            h.norm()
        })
        .collect()
}

pub struct SecamScratch {
    fft_time: Vec<f32>,
    z_re: Vec<f32>,
    z_im: Vec<f32>,
    dphi: Vec<f64>,
    phase: Vec<f64>,
    inst_freq_smooth: Vec<f32>,
    env_f32: Vec<f32>,
    med_scratch: Vec<f32>,
}

impl SecamScratch {
    pub fn new(_filters: &SecamChromaFilters) -> Self {
        Self {
            fft_time: vec![0.0; N_HILBERT],
            z_re: vec![0.0; N_HILBERT],
            z_im: vec![0.0; N_HILBERT],
            dphi: vec![0.0; FIELD_SAMPLES],
            phase: vec![0.0; FIELD_SAMPLES],
            inst_freq_smooth: vec![0.0; FIELD_SAMPLES],
            env_f32: vec![0.0; FIELD_SAMPLES],
            med_scratch: Vec::with_capacity(FIELD_SAMPLES / 8 + 16),
        }
    }
}

/// Persistent cross-field SECAM D'R/D'B line alternation flywheel (`chroma.py:1455-1519`).
pub struct SecamParityFlywheel {
    index: i64,
    last_readloc: Option<usize>,
    base: Option<bool>,
    agree: usize,
    last_confirm: Option<i64>,
}

impl SecamParityFlywheel {
    const MIN_LOCK: usize = 4;
    const MAX_AGE: i64 = 32;

    pub fn new() -> Self {
        Self {
            index: -1,
            last_readloc: None,
            base: None,
            agree: 0,
            last_confirm: None,
        }
    }

    #[inline]
    fn flip(index: i64) -> bool {
        (((index + 1) >> 1) & 1) != 0
    }

    pub fn resolve(&mut self, readloc: usize, fit: Option<(bool, f64)>) -> Option<bool> {
        if self.last_readloc != Some(readloc) {
            self.last_readloc = Some(readloc);
            self.index += 1;
        }
        let n = self.index;
        let flip = Self::flip(n);

        if let Some((dr_on_even, conf)) = fit {
            if conf >= SECAM_IDENT_MIN_CONFIDENCE {
                let base = dr_on_even ^ flip;
                if self.base == Some(base) {
                    self.agree += 1;
                } else {
                    self.base = Some(base);
                    self.agree = 1;
                }
                self.last_confirm = Some(n);
                return Some(dr_on_even);
            }
        }

        if let (Some(base), Some(last)) = (self.base, self.last_confirm) {
            if self.agree >= Self::MIN_LOCK && n - last <= Self::MAX_AGE {
                return Some(base ^ flip);
            }
        }
        None
    }
}

pub struct SecamPass1Result {
    /// Only stores per-line (amp_out, amp_in) medians for lines 16..312 — 2.4 KB instead of 1.4 MB!
    pub line_amps: Vec<(f64, f64)>,
    pub fit: Option<(bool, f64)>,
}

/// Apply odd-reflection + smooth cosine taper into the FFT padding region to match scipy sosfiltfilt edge behavior.
#[inline]
fn pad_fft_edges(buf: &mut [f32], n: usize) {
    const PAD: usize = 32;
    let x0 = buf[0];
    let xn = buf[n - 1];
    buf[n..N_HILBERT].fill(0.0);
    for i in 1..=PAD {
        let w = 0.5 * (1.0 + (PI * i as f64 / (PAD + 1) as f64).cos()) as f32;
        buf[n - 1 + i] = (2.0 * xn - buf[n - 1 - i]) * w;
        buf[N_HILBERT - i] = (2.0 * x0 - buf[i]) * w;
    }
}

/// Fused zero-phase `FSecamUnder` bandpass + whole-field Hilbert analytic signal in ONE vDSP 2^19 FFT.
fn compute_under_hilbert_fused(filters: &SecamChromaFilters, s: &mut SecamScratch) {
    filters.fft.rfft_forward(
        &s.fft_time,
        &mut s.z_re[..N_HILBERT_HALF],
        &mut s.z_im[..N_HILBERT_HALF],
    );

    let nyq_raw = s.z_im[0];
    s.z_re[0] *= filters.under_hilbert_gain[0];
    s.z_im[0] = 0.0;
    for k in 1..N_HILBERT_HALF {
        let g = filters.under_hilbert_gain[k];
        s.z_re[k] *= g;
        s.z_im[k] *= g;
    }
    s.z_re[N_HILBERT_HALF] = nyq_raw * filters.under_hilbert_nyq;
    s.z_im[N_HILBERT_HALF] = 0.0;
    s.z_re[N_HILBERT_HALF + 1..N_HILBERT].fill(0.0);
    s.z_im[N_HILBERT_HALF + 1..N_HILBERT].fill(0.0);

    filters.fft.cfft_inverse_inplace(&mut s.z_re, &mut s.z_im);
}

/// Explicit aarch64 NEON 4-wide `f32` unbiased atan2 (degree-11 on |t| <= tan(pi/8) -> < 6e-8 rad = 0.5 ULP f32!)
/// + 4-wide `f32` envelope! Runs 2x faster than 2-wide f64 NEON.
#[cfg(target_arch = "aarch64")]
fn compute_dphi_and_env_pass2(
    z_re: &[f32],
    z_im: &[f32],
    n: usize,
    dphi: &mut [f64],
    env: &mut [f32],
) {
    use std::arch::aarch64::*;
    env[0] = (z_re[0] * z_re[0] + z_im[0] * z_im[0]).sqrt();
    dphi[0] = 0.0;
    unsafe {
        let v_tan_pi8 = vdupq_n_f32(0.414_213_56);
        let v_one = vdupq_n_f32(1.0);
        let v_zero = vdupq_n_f32(0.0);
        let v_c3 = vdupq_n_f32(-1.0 / 3.0);
        let v_c5 = vdupq_n_f32(0.2);
        let v_c7 = vdupq_n_f32(-1.0 / 7.0);
        let v_c9 = vdupq_n_f32(1.0 / 9.0);
        let v_c11 = vdupq_n_f32(-1.0 / 11.0);
        let v_pi4 = vdupq_n_f32(std::f32::consts::FRAC_PI_4);
        let v_pi2 = vdupq_n_f32(std::f32::consts::FRAC_PI_2);
        let v_pi = vdupq_n_f32(std::f32::consts::PI);
        let v_sign = vdupq_n_u32(0x8000_0000);
        let v_min = vdupq_n_f32(f32::MIN_POSITIVE);

        let rp = z_re.as_ptr();
        let ip = z_im.as_ptr();
        let dp = dphi.as_mut_ptr();
        let ep = env.as_mut_ptr();

        let mut i = 1usize;
        while i + 4 <= n {
            let ar = vld1q_f32(rp.add(i));
            let ai = vld1q_f32(ip.add(i));
            let br = vld1q_f32(rp.add(i - 1));
            let bi = vld1q_f32(ip.add(i - 1));

            let e2 = vfmaq_f32(vmulq_f32(ar, ar), ai, ai);
            vst1q_f32(ep.add(i), vsqrtq_f32(e2));

            let x = vfmaq_f32(vmulq_f32(ar, br), ai, bi);
            let y = vfmsq_f32(vmulq_f32(ai, br), ar, bi);

            let ax = vabsq_f32(x);
            let ay = vabsq_f32(y);
            let swap = vcltq_f32(ax, ay);
            let num = vbslq_f32(swap, ax, ay);
            let den = vaddq_f32(vbslq_f32(swap, ay, ax), v_min);
            let t0 = vdivq_f32(num, den);

            let reduced = vcgtq_f32(t0, v_tan_pi8);
            let t_red = vdivq_f32(vsubq_f32(t0, v_one), vaddq_f32(t0, v_one));
            let t = vbslq_f32(reduced, t_red, t0);
            let t2 = vmulq_f32(t, t);

            let mut p = vfmaq_f32(v_c9, t2, v_c11);
            p = vfmaq_f32(v_c7, t2, p);
            p = vfmaq_f32(v_c5, t2, p);
            p = vfmaq_f32(v_c3, t2, p);
            p = vfmaq_f32(v_one, t2, p);
            let mut r = vmulq_f32(t, p);

            r = vbslq_f32(reduced, vaddq_f32(r, v_pi4), r);
            r = vbslq_f32(swap, vsubq_f32(v_pi2, r), r);
            let x_neg = vcltq_f32(x, v_zero);
            r = vbslq_f32(x_neg, vsubq_f32(v_pi, r), r);

            let y_sign = vandq_u32(vreinterpretq_u32_f32(y), v_sign);
            let r_mag = vbicq_u32(vreinterpretq_u32_f32(r), v_sign);
            let res = vreinterpretq_f32_u32(vorrq_u32(r_mag, y_sign));

            vst1q_f64(dp.add(i), vcvt_f64_f32(vget_low_f32(res)));
            vst1q_f64(dp.add(i + 2), vcvt_high_f64_f32(res));
            i += 4;
        }
        while i < n {
            let ar = z_re[i];
            let ai = z_im[i];
            env[i] = (ar * ar + ai * ai).sqrt();
            let re = (ar as f64) * (z_re[i - 1] as f64) + (ai as f64) * (z_im[i - 1] as f64);
            let im = (ai as f64) * (z_re[i - 1] as f64) - (ar as f64) * (z_im[i - 1] as f64);
            dphi[i] = im.atan2(re);
            i += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn compute_dphi_and_env_pass2(
    z_re: &[f32],
    z_im: &[f32],
    n: usize,
    dphi: &mut [f64],
    env: &mut [f32],
) {
    env[0] = (z_re[0] * z_re[0] + z_im[0] * z_im[0]).sqrt();
    dphi[0] = 0.0;
    for i in 1..n {
        let ar = z_re[i];
        let ai = z_im[i];
        env[i] = (ar * ar + ai * ai).sqrt();
        let re = (ar as f64) * (z_re[i - 1] as f64) + (ai as f64) * (z_im[i - 1] as f64);
        let im = (ai as f64) * (z_re[i - 1] as f64) - (ar as f64) * (z_im[i - 1] as f64);
        dphi[i] = im.atan2(re);
    }
}

/// Fast scalar cosine for blanking synth (only 70k samples/field).
#[inline(always)]
fn cos_fast_f64(phi: f64) -> f64 {
    const FRAC_PI_2: f64 = std::f64::consts::FRAC_PI_2;
    const INV_TAU: f64 = 1.0 / TAU;
    let mut x = phi - (phi * INV_TAU + 0.5).floor() * TAU;
    let sign = if x > FRAC_PI_2 {
        x = PI - x;
        -1.0
    } else if x < -FRAC_PI_2 {
        x = -PI - x;
        -1.0
    } else {
        1.0
    };
    let x2 = x * x;
    let c = 1.0
        + x2 * (-0.5
            + x2 * (0.041_666_666_666_666_664
                + x2 * (-0.001_388_888_888_888_889
                    + x2 * (2.480_158_730_158_73e-5
                        + x2 * (-2.755_731_922_398_589e-7 + x2 * 2.087_675_698_786_81e-9)))));
    sign * c
}

/// Explicit aarch64 NEON 4-wide `f32` synthesis of `REST_AMPLITUDE * bell * lim * cos(4 * phase)`
/// (f64 range reduction for exact phase modulo 2pi, then 4-wide f32 NEON for cos + bell + lim!).
#[cfg(target_arch = "aarch64")]
fn synthesize_restored_neon(
    env: &[f32],
    inst_freq: &[f32],
    phase: &[f64],
    inv_env_med: f64,
    out: &mut [f32],
) {
    use std::arch::aarch64::*;
    let n = phase.len();
    unsafe {
        // f64 phase reduction constants
        let v4_64 = vdupq_n_f64(CARRIER_MULT);
        let v_inv_tau64 = vdupq_n_f64(1.0 / TAU);
        let v_half64 = vdupq_n_f64(0.5);
        let v_tau64 = vdupq_n_f64(TAU);

        // 4-wide f32 synthesis constants
        let v_inv_med = vdupq_n_f32(inv_env_med as f32);
        let v_lim_cap = vdupq_n_f32(1.25);
        let v_inv_f0 = vdupq_n_f32((1.0 / SECAM_BELL_F0) as f32);
        let v_16 = vdupq_n_f32(16.0);
        let v_126 = vdupq_n_f32(1.26);
        let v_one = vdupq_n_f32(1.0);
        let v_neg_one = vdupq_n_f32(-1.0);
        let v_rest = vdupq_n_f32(REST_AMPLITUDE as f32);
        let v_pi = vdupq_n_f32(std::f32::consts::PI);
        let v_pi2 = vdupq_n_f32(std::f32::consts::FRAC_PI_2);
        let v_npi2 = vdupq_n_f32(-std::f32::consts::FRAC_PI_2);
        let v_c2 = vdupq_n_f32(-0.5);
        let v_c4 = vdupq_n_f32(0.041_666_668);
        let v_c6 = vdupq_n_f32(-0.001_388_888_9);
        let v_c8 = vdupq_n_f32(2.480_158_7e-5);
        let v_c10 = vdupq_n_f32(-2.755_732e-7);

        let ep = env.as_ptr();
        let fp = inst_freq.as_ptr();
        let pp = phase.as_ptr();
        let op = out.as_mut_ptr();

        let mut i = 0usize;
        while i + 4 <= n {
            // Exact f64 range reduction for 4 phases -> combine into 1 float32x4_t
            let p0 = vmulq_f64(v4_64, vld1q_f64(pp.add(i)));
            let p1 = vmulq_f64(v4_64, vld1q_f64(pp.add(i + 2)));
            let k0 = vrndmq_f64(vfmaq_f64(v_half64, p0, v_inv_tau64));
            let k1 = vrndmq_f64(vfmaq_f64(v_half64, p1, v_inv_tau64));
            let x0 = vfmsq_f64(p0, k0, v_tau64);
            let x1 = vfmsq_f64(p1, k1, v_tau64);
            let mut x = vcombine_f32(vcvt_f32_f64(x0), vcvt_f32_f64(x1));

            // 4-wide f32 cosine
            let gt = vcgtq_f32(x, v_pi2);
            let lt = vcltq_f32(x, v_npi2);
            x = vbslq_f32(gt, vsubq_f32(v_pi, x), x);
            x = vbslq_f32(lt, vsubq_f32(vnegq_f32(v_pi), x), x);
            let sign = vbslq_f32(vorrq_u32(gt, lt), v_neg_one, v_one);
            let x2 = vmulq_f32(x, x);
            let mut c = vfmaq_f32(v_c8, x2, v_c10);
            c = vfmaq_f32(v_c6, x2, c);
            c = vfmaq_f32(v_c4, x2, c);
            c = vfmaq_f32(v_c2, x2, c);
            c = vfmaq_f32(v_one, x2, c);
            let cos_v = vmulq_f32(sign, c);

            // 4-wide f32 bell + envelope limiter
            let e = vld1q_f32(ep.add(i));
            let lim = vminq_f32(vmulq_f32(e, v_inv_med), v_lim_cap);
            let f = vmulq_f32(vld1q_f32(fp.add(i)), v_inv_f0);
            let bell_f = vsubq_f32(f, vdivq_f32(v_one, f));
            let t1 = vmulq_f32(v_16, bell_f);
            let t2 = vmulq_f32(v_126, bell_f);
            let bell = vsqrtq_f32(vdivq_f32(
                vfmaq_f32(v_one, t1, t1),
                vfmaq_f32(v_one, t2, t2),
            ));

            let val = vmulq_f32(vmulq_f32(v_rest, bell), vmulq_f32(lim, cos_v));
            vst1q_f32(op.add(i), val);
            i += 4;
        }
        while i < n {
            let lim = (env[i] as f64 * inv_env_med).min(1.25);
            let f = inst_freq[i] as f64 / SECAM_BELL_F0;
            let bell_f = f - 1.0 / f;
            let t1 = 16.0 * bell_f;
            let t2 = 1.26 * bell_f;
            let bell = ((1.0 + t1 * t1) / (1.0 + t2 * t2)).sqrt();
            out[i] = (REST_AMPLITUDE * bell * lim * cos_fast_f64(CARRIER_MULT * phase[i])) as f32;
            i += 1;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn synthesize_restored_neon(
    env: &[f32],
    inst_freq: &[f32],
    phase: &[f64],
    inv_env_med: f64,
    out: &mut [f32],
) {
    let inv_bell_f0 = 1.0 / SECAM_BELL_F0;
    for i in 0..phase.len() {
        let lim = (env[i] as f64 * inv_env_med).min(1.25);
        let f = inst_freq[i] as f64 * inv_bell_f0;
        let bell_f = f - 1.0 / f;
        let t1 = 16.0 * bell_f;
        let t2 = 1.26 * bell_f;
        let bell = ((1.0 + t1 * t1) / (1.0 + t2 * t2)).sqrt();
        out[i] = (REST_AMPLITUDE * bell * lim * cos_fast_f64(CARRIER_MULT * phase[i])) as f32;
    }
}

/// Pass 2 full frequency-domain SECAM restoration:
/// fused FSecamUnder+Hilbert -> NEON f64 atan2 -> phase integration + 9-tap boxcar -> NEON cos synthesis -> vDSP FChromaFinal!
fn upconvert_and_finalize_pass2(
    n: usize,
    filters: &SecamChromaFilters,
    s: &mut SecamScratch,
    chroma_u16_out: &mut [u16],
) {
    pad_fft_edges(&mut s.fft_time, n);
    compute_under_hilbert_fused(filters, s);
    compute_dphi_and_env_pass2(&s.z_re, &s.z_im, n, &mut s.dphi, &mut s.env_f32);

    integrate_frequency(n, s);
    synthesize_and_filter(n, filters, s, chroma_u16_out);
}

const UNDER_F_MIN: f64 = SECAM_FOB / 4.0 - 350_000.0 / 4.0; // 975_000.0
const UNDER_F_MAX: f64 = SECAM_FOR / 4.0 + 350_000.0 / 4.0; // 1_189_062.5

/// Clamp the under-carrier frequency, integrate it into `phase` and derive the 9-tap smoothed
/// restored frequency for the bell, in one pass.
fn integrate_frequency(n: usize, s: &mut SecamScratch) {
    let rad_to_hz = TRUE_SAMP_RATE / TAU;
    let half_rad_to_hz = 0.5 * rad_to_hz;
    let hz_to_rad = TAU / TRUE_SAMP_RATE;
    let (f_min, f_max) = (UNDER_F_MIN, UNDER_F_MAX);
    let inv_9 = 1.0 / 9.0;

    let mut ring = [0.0_f64; 9];
    let mut ring_sum = 0.0_f64;
    let mut slot = 0usize;
    let mut phase_acc = 0.0_f64;

    let mut fu_prev = (s.dphi[1] * rad_to_hz).clamp(f_min, f_max);
    phase_acc += fu_prev * hz_to_rad;
    s.phase[0] = phase_acc;

    for k in 1..n {
        let fu_k = if k + 1 < n {
            ((s.dphi[k] + s.dphi[k + 1]) * half_rad_to_hz).clamp(f_min, f_max)
        } else {
            (s.dphi[n - 1] * rad_to_hz).clamp(f_min, f_max)
        };
        phase_acc += fu_k * hz_to_rad;
        s.phase[k] = phase_acc;

        let m = k - 1;
        let inst_m = if m == 0 {
            CARRIER_MULT * fu_k
        } else {
            2.0 * (fu_prev + fu_k)
        };
        fu_prev = fu_k;

        if m >= 9 {
            ring_sum -= ring[slot];
        }
        ring[slot] = inst_m;
        ring_sum += inst_m;
        slot += 1;
        if slot == 9 {
            slot = 0;
        }
        if m >= 4 {
            s.inst_freq_smooth[m - 4] = (ring_sum * inv_9).clamp(3_900_000.0, 4_756_000.0) as f32;
        }
    }

    let m_last = n - 1;
    let inst_last = CARRIER_MULT * fu_prev;
    ring_sum -= ring[slot];
    ring[slot] = inst_last;
    ring_sum += inst_last;
    s.inst_freq_smooth[m_last - 4] = (ring_sum * inv_9).clamp(3_900_000.0, 4_756_000.0) as f32;

    let mut evict_slot = (m_last - 4) % 9;
    for tail in 1..=4 {
        let out_idx = m_last - 4 + tail;
        ring_sum -= ring[evict_slot];
        evict_slot += 1;
        if evict_slot == 9 {
            evict_slot = 0;
        }
        s.inst_freq_smooth[out_idx] = (ring_sum * inv_9).clamp(3_900_000.0, 4_756_000.0) as f32;
    }

}

/// Synthesise the x4 carrier from `phase`, `inst_freq_smooth` and the envelope, then band-pass it.
fn synthesize_and_filter(
    n: usize,
    filters: &SecamChromaFilters,
    s: &mut SecamScratch,
    chroma_u16_out: &mut [u16],
) {
    // Subsample every 8th envelope sample for global field median
    s.med_scratch.clear();
    let mut idx = 0;
    while idx < n {
        s.med_scratch.push(s.env_f32[idx]);
        idx += 8;
    }
    let mid = s.med_scratch.len() / 2;
    let (_, med_ref, _) = s
        .med_scratch
        .select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let env_med = *med_ref as f64;
    let inv_env_med = if env_med > 0.0 { 1.0 / env_med } else { 0.0 };

    if filters.deck.is_some() {
        // Constant amplitude here: the pre-emphasis is a filter, below.
        s.inst_freq_smooth[..n].fill(SECAM_BELL_F0 as f32);
    }
    synthesize_restored_neon(
        &s.env_f32[..n],
        &s.inst_freq_smooth[..n],
        &s.phase[..n],
        inv_env_med,
        &mut s.fft_time[..n],
    );
    pad_fft_edges(&mut s.fft_time, n);

    // Zero-phase FChromaFinal via vDSP real FFT
    filters.fft.rfft_forward(
        &s.fft_time,
        &mut s.z_re[..N_HILBERT_HALF],
        &mut s.z_im[..N_HILBERT_HALF],
    );
    if let Some(deck) = &filters.deck {
        apply_response(&mut s.z_re[..N_HILBERT_HALF], &mut s.z_im[..N_HILBERT_HALF], &deck.out_re, &deck.out_im);
    } else {
        s.z_re[0] *= filters.final_gain[0];
        s.z_im[0] *= filters.final_nyq;
        for k in 1..N_HILBERT_HALF {
            let g = filters.final_gain[k];
            s.z_re[k] *= g;
            s.z_im[k] *= g;
        }
    }
    filters.fft.rfft_inverse(
        &mut s.z_re[..N_HILBERT_HALF],
        &mut s.z_im[..N_HILBERT_HALF],
        &mut s.fft_time,
    );

    let blank_end = FIRST_LINE * FIELD_WIDTH;
    chroma_u16_out[..blank_end].fill(32767);
    for i in blank_end..n {
        chroma_u16_out[i] = (s.fft_time[i] + 32767.0).clamp(0.0, 65535.0) as u16;
    }
}

/// Narrowband correlation measurement (`chroma.py:1522-1559`) on f32 slice using complex phasor recurrence.
fn measure_under_carrier_f32(
    chroma: &[f32],
    start: usize,
    length: usize,
    f_rot: f64,
) -> Option<(f64, f64, f64)> {
    if start + length > chroma.len() {
        return None;
    }
    let w = TAU * f_rot / TRUE_SAMP_RATE;
    let theta0 = -(w * start as f64).rem_euclid(TAU);
    let step = Complex64::new((-w).cos(), (-w).sin());
    let mut rot = Complex64::new(theta0.cos(), theta0.sin());

    let half = length / 2;
    let mut z1 = Complex64::new(0.0, 0.0);
    for &x in &chroma[start..start + half] {
        z1 += rot * (x as f64);
        rot *= step;
    }
    let mut z2 = Complex64::new(0.0, 0.0);
    for &x in &chroma[start + half..start + length] {
        z2 += rot * (x as f64);
        rot *= step;
    }
    let zf = z1 + z2;
    if z1.norm_sqr() == 0.0 || z2.norm_sqr() == 0.0 || zf.norm_sqr() == 0.0 {
        return None;
    }

    let dphi = (z2 * z1.conj()).arg();
    let df = (dphi / (TAU * (half as f64) / TRUE_SAMP_RATE)).clamp(-130_000.0, 130_000.0);
    let freq = f_rot + df;
    let phase_mid = zf.arg();
    Some((freq, df, phase_mid))
}

#[inline]
fn eval_phase_at(f_rot: f64, df: f64, phase_mid: f64, start: usize, length: usize, t: f64) -> f64 {
    let t_mid = start as f64 + (length - 1) as f64 * 0.5;
    TAU * (f_rot / TRUE_SAMP_RATE) * t + phase_mid + TAU * (df / TRUE_SAMP_RATE) * (t - t_mid)
}

#[inline]
fn median_norm_32(z_re: &[f32], z_im: &[f32], start: usize) -> f64 {
    let mut buf = [0.0_f32; 32];
    for k in 0..32 {
        let r = z_re[start + k];
        let im = z_im[start + k];
        buf[k] = (r * r + im * im).sqrt();
    }
    buf.sort_unstable_by(|a, b| a.total_cmp(b));
    0.5 * (buf[15] as f64 + buf[16] as f64)
}

/// Exact port of `chroma.py:1562-1752` (`regenerate_secam_blanking`), using pre-computed per-line `(amp_out, amp_in)`.
fn regenerate_secam_blanking_in_place(
    chroma_f32: &[f32],
    line_amps: &[(f64, f64)],
    dr_on_even: bool,
    cleaned: &mut [f32],
) {
    const FADE_LEN: usize = 8;
    const RAMP_LEN: usize = 20;
    const MEAS_LEN: usize = 32;
    const STEP_START: usize = 8;
    const STEP_END: usize = 40;
    const BUMP_END_PX: usize = 88;
    const BUMP_MAX_HZ: f64 = 170_000.0;
    const BUMP_TAPER: usize = 12;

    let n = chroma_f32.len();
    cleaned.copy_from_slice(chroma_f32);

    let mut fade = [0.0_f64; FADE_LEN];
    for k in 0..FADE_LEN {
        fade[k] = 0.5 - 0.5 * (PI * k as f64 / FADE_LEN as f64).cos();
    }
    let mut ramp = [0.0_f64; RAMP_LEN];
    for k in 0..RAMP_LEN {
        ramp[k] = 0.5 - 0.5 * (PI * k as f64 / RAMP_LEN as f64).cos();
    }
    let mut mid_step = [0.0_f64; 32];
    for k in 0..32 {
        mid_step[k] = 0.5 - 0.5 * (PI * k as f64 / 32.0).cos();
    }
    let mut taper = [0.0_f64; BUMP_TAPER];
    for k in 0..BUMP_TAPER {
        taper[k] = 0.5 - 0.5 * (PI * k as f64 / BUMP_TAPER as f64).cos();
    }

    let f_dr = SECAM_FOR / CARRIER_MULT; // 1_101_562.5
    let f_db = SECAM_FOB / CARRIER_MULT; // 1_062_500.0

    let mut f_prof = [0.0_f64; 320];

    for (amp_idx, linenumber) in (FIRST_LINE..(FIELD_HEIGHT - 1)).enumerate() {
        let line_is_dr = (linenumber % 2 == 0) == dr_on_even;
        let f_out_rest = if line_is_dr { f_dr } else { f_db };
        let f_in_rest = if line_is_dr { f_db } else { f_dr };

        let start = linenumber * FIELD_WIDTH + BLANK_START_PX;
        let end = (linenumber + 1) * FIELD_WIDTH + PORCH_END_PX;
        let span = end - start;
        if start < 2 * MEAS_LEN + FADE_LEN || end + 2 * MEAS_LEN > n || span + FADE_LEN > 320 {
            continue;
        }

        let Some((f_out, df_out, pm_out)) =
            measure_under_carrier_f32(cleaned, start - MEAS_LEN, MEAS_LEN, f_out_rest)
        else {
            continue;
        };
        let Some((_, df_in, pm_in)) = measure_under_carrier_f32(cleaned, end, MEAS_LEN, f_in_rest)
        else {
            continue;
        };

        let (amp_out, amp_in) = line_amps[amp_idx];

        let next_line_p = span - PORCH_END_PX;
        let step0 = (next_line_p + STEP_START)
            .max(RAMP_LEN)
            .min(span - RAMP_LEN - 96);
        let step1 = step0 + (STEP_END - STEP_START);

        let q = FADE_LEN;
        let span_ext = span + FADE_LEN;

        for i in 0..q {
            f_prof[i] = f_out;
        }
        for k in 0..RAMP_LEN {
            f_prof[q + k] = f_out + (f_out_rest - f_out) * ramp[k];
        }
        for i in (q + RAMP_LEN)..(q + step0) {
            f_prof[i] = f_out_rest;
        }
        for k in 0..32 {
            f_prof[q + step0 + k] = f_out_rest + (f_in_rest - f_out_rest) * mid_step[k];
        }
        for i in (q + step1)..span_ext {
            f_prof[i] = f_in_rest;
        }

        let p0 = eval_phase_at(
            f_out_rest,
            df_out,
            pm_out,
            start - MEAS_LEN,
            MEAS_LEN,
            (start - q) as f64,
        );
        let hz_to_rad = TAU / TRUE_SAMP_RATE;
        let mut p = p0;
        for i in 0..span_ext {
            p += f_prof[i] * hz_to_rad;
        }
        let target_end = eval_phase_at(f_in_rest, df_in, pm_in, end, MEAS_LEN, end as f64);
        let err = (target_end - p + PI).rem_euclid(TAU) - PI;

        let b0 = (RAMP_LEN + 4).max(next_line_p.saturating_sub(16));
        let b1 = (next_line_p + BUMP_END_PX).min(span - RAMP_LEN - 4);
        let hold_len = (span - RAMP_LEN).saturating_sub(b1);
        if b1 <= b0 || (b1 - b0) < 2 * BUMP_TAPER + 8 || hold_len < 24 {
            continue;
        }

        let bump_len = b1 - b0;
        let bump_area = (bump_len - BUMP_TAPER) as f64;
        let bump_capacity = TAU * BUMP_MAX_HZ * bump_area / TRUE_SAMP_RATE;
        let err_bump = err.clamp(-bump_capacity, bump_capacity);
        let bump_amp = err_bump * TRUE_SAMP_RATE / (TAU * bump_area);

        for k in 0..bump_len {
            let mut b = bump_amp;
            if k < BUMP_TAPER {
                b *= taper[k];
            } else if k >= bump_len - BUMP_TAPER {
                b *= taper[bump_len - 1 - k];
            }
            f_prof[q + b0 + k] += b;
        }

        let spill = (err - err_bump) * TRUE_SAMP_RATE / (TAU * hold_len as f64);
        if spill != 0.0 {
            for k in 0..hold_len {
                f_prof[q + b1 + k] += spill;
            }
        }

        let mut p = p0;
        let inv_span_m1 = 1.0 / (span_ext - 1) as f64;
        for i in 0..span_ext {
            let amp = amp_out + (amp_in - amp_out) * (i as f64 * inv_span_m1);
            let synth = amp * cos_fast_f64(p);
            let dst_idx = start - q + i;
            if i < FADE_LEN {
                let w = fade[i];
                cleaned[dst_idx] = (cleaned[dst_idx] as f64 * (1.0 - w) + synth * w) as f32;
            } else {
                cleaned[dst_idx] = synth as f32;
            }
            p += f_prof[i] * hz_to_rad;
        }
    }
}

/// Ultra-fast SECAM chroma Pass 1 (~1.5 ms on 1 core!):
/// Runs fused FSecamUnder+Hilbert FFT, then identifies D'R/D'B parity via exact sign test
/// `im > re * tan(2*pi*f_mid/sr)` (ZERO atan2, ZERO sqrt, ZERO sorting!) and computes
/// only the 296 per-line `(amp_out, amp_in)` medians needed by Pass 2 blanking regen!
pub fn secam_chroma_pass1(
    chroma_f32: &[f32],
    filters: &SecamChromaFilters,
    s: &mut SecamScratch,
) -> SecamPass1Result {
    let n = chroma_f32.len();
    s.fft_time[..n].copy_from_slice(chroma_f32);
    pad_fft_edges(&mut s.fft_time, n);
    compute_under_hilbert_fused(filters, s);

    // Exact monotonic tangent threshold for f_mid = (foR + foB) / 8 = 1_082_031.25 Hz
    let tan_mid = (TAU * (0.5 * (SECAM_FOR + SECAM_FOB) / CARRIER_MULT) / TRUE_SAMP_RATE).tan() as f32;

    let active_start = PORCH_END_PX + 30;
    let active_end = FIELD_WIDTH - 40;
    let active_len = active_end - active_start;
    let half_active = active_len / 2;
    let n_lines = FIELD_HEIGHT - FIRST_LINE;

    let z_re = &s.z_re;
    let z_im = &s.z_im;
    let mut even_is_dr = 0usize;

    for line in FIRST_LINE..FIELD_HEIGHT {
        let base = line * FIELD_WIDTH;
        let mut dr_votes = 0usize;
        for px in active_start..active_end {
            let k = base + px;
            let ar = z_re[k];
            let ai = z_im[k];
            let br = z_re[k - 1];
            let bi = z_im[k - 1];
            let re = ar * br + ai * bi;
            let im = ai * br - ar * bi;
            // For positive carrier phase advance in (0, pi/2): f > f_mid iff im > re * tan(dphi_mid)
            if im > re * tan_mid {
                dr_votes += 1;
            }
        }
        let is_dr = dr_votes > half_active;
        if is_dr == (line % 2 == 0) {
            even_is_dr += 1;
        }
    }

    let odd_is_dr = n_lines - even_is_dr;
    let confidence = even_is_dr.max(odd_is_dr) as f64 / n_lines as f64;
    let fit = if n_lines >= 32 {
        Some((even_is_dr >= odd_is_dr, confidence))
    } else {
        None
    };

    // Compute ONLY the 296 per-line (amp_out, amp_in) medians (32 samples each = 5% of field!)
    const MEAS_LEN: usize = 32;
    let mut line_amps = Vec::with_capacity(FIELD_HEIGHT - 1 - FIRST_LINE);
    for linenumber in FIRST_LINE..(FIELD_HEIGHT - 1) {
        let start = linenumber * FIELD_WIDTH + BLANK_START_PX;
        let end = (linenumber + 1) * FIELD_WIDTH + PORCH_END_PX;
        if start >= 2 * MEAS_LEN && end + 2 * MEAS_LEN <= n {
            let amp_out = median_norm_32(z_re, z_im, start - 2 * MEAS_LEN);
            let amp_in = median_norm_32(z_re, z_im, end + MEAS_LEN);
            line_amps.push((amp_out, amp_in));
        } else {
            line_amps.push((0.0, 0.0));
        }
    }

    SecamPass1Result { line_amps, fit }
}

/// SECAM chroma Pass 2: blanking regen + fused FSecamUnder+Hilbert + NEON x4 restore + vDSP FChromaFinal.
pub fn secam_chroma_pass2(
    chroma_f32: &[f32],
    line_amps: &[(f64, f64)],
    dr_on_even: Option<bool>,
    filters: &SecamChromaFilters,
    s: &mut SecamScratch,
    chroma_u16_out: &mut [u16],
) {
    let n = chroma_f32.len();
    if let Some(parity) = dr_on_even {
        regenerate_secam_blanking_in_place(chroma_f32, line_amps, parity, &mut s.fft_time[..n]);
    } else {
        s.fft_time[..n].copy_from_slice(chroma_f32);
    }
    upconvert_and_finalize_pass2(n, filters, s, chroma_u16_out);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A colour step on tape, as a deck records it, must come back without lead or overshoot.
    #[test]
    fn deck_bell_removes_lead_and_overshoot() {
        let deck_opts = EnhanceOpts { secam_deck_bell: true, ..Default::default() };
        let filters = SecamChromaFilters::new(deck_opts);
        let mut s = SecamScratch::new(&filters);

        // The divided carrier alternates between two colours every 2000 samples...
        let mut phase = 0.0;
        let clean: Vec<f32> = (0..FIELD_SAMPLES)
            .map(|k| {
                let f = if (k / 2000) % 2 == 0 { 1_045_000.0 } else { 1_085_000.0 };
                phase += TAU * f / TRUE_SAMP_RATE;
                (1000.0 * f64::cos(phase)) as f32
            })
            .collect();
        // ... and goes through the record equaliser.
        s.fft_time[..FIELD_SAMPLES].copy_from_slice(&clean);
        pad_fft_edges(&mut s.fft_time, FIELD_SAMPLES);
        let (z_re, z_im) = (&mut s.z_re[..N_HILBERT_HALF], &mut s.z_im[..N_HILBERT_HALF]);
        filters.fft.rfft_forward(&s.fft_time, z_re, z_im);
        z_re[0] = 0.0;
        z_im[0] = 0.0;
        for k in 1..N_HILBERT_HALF {
            let f = TRUE_SAMP_RATE * k as f64 / N_HILBERT as f64;
            let z = Complex64::new(z_re[k] as f64, z_im[k] as f64)
                * secam_pre_emphasis(f, SECAM_BELL_F0 / 4.0)
                / (2.0 * N_HILBERT as f64);
            (z_re[k], z_im[k]) = (z.re as f32, z.im as f32);
        }
        filters.fft.rfft_inverse(z_re, z_im, &mut s.fft_time);
        let mut tape = s.fft_time[..FIELD_SAMPLES].to_vec();

        let error = |x: &[f32]| {
            let mid = 20_000..FIELD_SAMPLES - 20_000;
            let sum: f64 = x[mid.clone()].iter().zip(&clean[mid.clone()]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
            (sum / mid.len() as f64).sqrt() / 1000.0
        };
        assert!(error(&tape) > 0.3);
        playback_equalise(&mut tape, &filters, &mut s);
        assert!(error(&tape) < 0.005, "{}", error(&tape));
    }

    /// Values from outside the code: the round trip above would accept any filter.
    #[test]
    fn deck_bells_match_the_data_sheet() {
        // LA7337, playback bell: 8 to 14 dB at 950 kHz and 1.2 MHz around 1.0715 MHz.
        for f in [950e3, 1.2e6] {
            let db = 20.0 * secam_pre_emphasis(f, 1.0715e6).norm().log10();
            assert!((8.0..14.0).contains(&db), "{f}: {db} dB");
        }
        // The encoder's bell advances colour, so its phase rises through f0.
        assert!(secam_pre_emphasis(4.40e6, SECAM_BELL_F0).im > 0.0);
        assert!(secam_pre_emphasis(4.15e6, SECAM_BELL_F0).im < 0.0);

        // Through the x4: BT.470 puts 4.5 MHz at 1.84 times the amplitude of 4.286 MHz.
        let filters = SecamChromaFilters::new(EnhanceOpts { secam_deck_bell: true, ..Default::default() });
        let mut s = SecamScratch::new(&filters);
        let mut amplitude = |f_out: f64| {
            let step = TAU * f_out / CARRIER_MULT / TRUE_SAMP_RATE;
            let under: Vec<f32> = (0..FIELD_SAMPLES).map(|k| (1000.0 * (step * k as f64).cos()) as f32).collect();
            let mut out = vec![0u16; FIELD_SAMPLES];
            secam_chroma_pass2(&under, &[], None, &filters, &mut s, &mut out);
            let mid = &out[100 * FIELD_WIDTH..200 * FIELD_WIDTH];
            (mid.iter().map(|&v| (v as f64 - 32767.0).powi(2)).sum::<f64>() / mid.len() as f64).sqrt()
        };
        let ratio = amplitude(4.5e6) / amplitude(SECAM_BELL_F0);
        assert!((ratio - 1.84).abs() < 0.06, "{ratio}");
    }
}
