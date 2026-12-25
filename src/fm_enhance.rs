//! RF-domain luma upgrades: envelope-gated click excision, carrier-tracked narrowband FM
//! demodulation and level-dependent (non-linear) de-emphasis.

use crate::demod::{unwrap_hilbert_split_f32, BLOCK_HALF, BLOCK_LEN, FS_HZ, NYQUIST_HZ};
use crate::fft::FftPlan;
use crate::filters::{butter_highpass_sos, butter_lowpass_sos, sos_freqz_mag_half};
use rustfft::num_complex::Complex64;
use std::f32::consts::TAU;
use std::f64::consts::PI;

/// Envelope statistics granularity (samples).
const CHUNK: usize = 32;
const CHUNKS: usize = BLOCK_LEN / CHUNK;
/// Local RF power = mean over +-this many chunks.
const POWER_RADIUS: usize = 4;

#[inline]
fn signed_freq(f: f32) -> f32 {
    // `unwrap_hilbert_split_f32` wraps into [0, FS): negative slips show up above Nyquist.
    if f > NYQUIST_HZ as f32 { f - FS_HZ as f32 } else { f }
}

/// Mean |z|^2 around each chunk.
pub fn local_power(z_re: &[f32], z_im: &[f32], out: &mut Vec<f32>) {
    let mut raw = [0.0_f32; CHUNKS];
    for (c, p) in raw.iter_mut().enumerate() {
        let r = &z_re[c * CHUNK..(c + 1) * CHUNK];
        let i = &z_im[c * CHUNK..(c + 1) * CHUNK];
        *p = r.iter().zip(i).map(|(a, b)| a * a + b * b).sum::<f32>() * (1.0 / CHUNK as f32);
    }
    out.clear();
    out.extend((0..CHUNKS).map(|c| {
        let w = &raw[c.saturating_sub(POWER_RADIUS)..(c + POWER_RADIUS + 1).min(CHUNKS)];
        w.iter().sum::<f32>() / w.len() as f32
    }));
}

/// Remove FM clicks of either sign from the raw discriminator output, before de-emphasis can
/// smear them. A click is a run where the envelope collapses *and* the instantaneous frequency
/// leaves the local carrier; it is replaced by a line between its healthy neighbours.
pub fn excise_clicks(z_re: &[f32], z_im: &[f32], power: &[f32], f: &mut [f32]) {
    // Squared envelope ratios that open and extend a click.
    const GATE: f32 = 0.25 * 0.25;
    const GROW: f32 = 0.4 * 0.4;
    // Frequency errors that confirm a click and bound its skirts.
    const DF_OPEN: f32 = 1.2e6;
    const DF_EDGE: f32 = 0.5e6;
    /// Longer collapses are dropouts: nothing to interpolate from.
    const MAX_RUN: usize = 48;
    const REF: usize = 24;
    let scale = FS_HZ as f32 / TAU;
    let e2 = |i: usize| z_re[i] * z_re[i] + z_im[i] * z_im[i];

    let mut next = REF + 8;
    for (c, &p) in power.iter().enumerate() {
        let lo = c * CHUNK;
        let (r, im) = (&z_re[lo..lo + CHUNK], &z_im[lo..lo + CHUNK]);
        let min = r.iter().zip(im).map(|(a, b)| a * a + b * b).fold(f32::INFINITY, f32::min);
        if min >= GATE * p {
            continue;
        }
        let mut i = lo.max(next);
        while i < lo + CHUNK {
            if e2(i) >= GATE * p {
                i += 1;
                continue;
            }
            let (mut a, mut b) = (i, i);
            while a > REF + 8 && i - a < MAX_RUN && e2(a - 1) < GROW * p {
                a -= 1;
            }
            while b + REF + 9 < BLOCK_LEN && b - i < MAX_RUN && e2(b + 1) < GROW * p {
                b += 1;
            }
            next = b + 1;
            i = b + 1;
            if b + REF + 9 >= BLOCK_LEN || b - a >= MAX_RUN {
                continue;
            }
            // Envelope-weighted mean carrier on both sides of the run.
            let (mut re, mut q) = (0.0_f32, 0.0_f32);
            for k in (a - REF..a).chain(b + 1..b + 1 + REF) {
                re += z_re[k] * z_re[k - 1] + z_im[k] * z_im[k - 1];
                q += z_im[k] * z_re[k - 1] - z_re[k] * z_im[k - 1];
            }
            let f_ref = q.atan2(re) * scale;
            let dev = |v: f32| (signed_freq(v) - f_ref).abs();
            if !f[a..=b + 1].iter().any(|&v| dev(v) > DF_OPEN) {
                continue;
            }
            // Shrink to the disturbed samples, then grow over the click's skirts.
            while a < b && dev(f[a]) < DF_EDGE {
                a += 1;
            }
            b += 1; // f[k] spans z[k-1]..z[k]
            while b > a && dev(f[b]) < DF_EDGE {
                b -= 1;
            }
            for _ in 0..8 {
                if dev(f[a - 1]) > DF_EDGE {
                    a -= 1;
                }
                if dev(f[b + 1]) > DF_EDGE {
                    b += 1;
                }
            }
            let clamp = |v: f32| f_ref + (signed_freq(v) - f_ref).clamp(-DF_EDGE, DF_EDGE);
            let left = 0.5 * (clamp(f[a - 1]) + clamp(f[a - 2]));
            let right = 0.5 * (clamp(f[b + 1]) + clamp(f[b + 2]));
            let step = (right - left) / (b - a + 2) as f32;
            for (n, v) in f[a..=b].iter_mut().enumerate() {
                *v = left + step * (n + 1) as f32;
            }
            next = next.max(b + 1);
            i = i.max(b + 1);
        }
    }
}

/// Bandwidth of the carrier estimate and of the passband that follows it (each side).
const LOOP_HZ: f64 = 700_000.0;
const BAND_HZ: f64 = 800_000.0;

/// Second-look demodulator whose passband follows the instantaneous carrier.
pub struct CarrierTracker {
    /// Zero-phase loop filter for the carrier estimate, / (2N).
    loop_gain: Vec<f32>,
    /// Two-sided lowpass around the tracked carrier, / N, bins 0..=N/2.
    band_gain: Vec<f32>,
}

pub struct TrackScratch {
    carrier: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    f: Vec<f32>,
}

impl TrackScratch {
    pub fn new() -> Self {
        Self {
            carrier: vec![0.0; BLOCK_LEN],
            re: vec![0.0; BLOCK_LEN],
            im: vec![0.0; BLOCK_LEN],
            f: vec![0.0; BLOCK_LEN],
        }
    }
}

impl CarrierTracker {
    pub fn new() -> Self {
        let lp = |order, hz: f64, scale: f64| -> Vec<f32> {
            sos_freqz_mag_half(&butter_lowpass_sos(order, hz / NYQUIST_HZ), BLOCK_LEN)
                .iter()
                .map(|m| (m * m * scale) as f32)
                .collect()
        };
        Self {
            loop_gain: lp(2, LOOP_HZ, 1.0 / (2.0 * BLOCK_LEN as f64)),
            band_gain: lp(3, BAND_HZ, 1.0 / BLOCK_LEN as f64),
        }
    }

    /// Replace `f` by the narrowband estimate where the wideband envelope dips, i.e. where the
    /// wideband discriminator is at or below its FM threshold. Healthy samples keep full bandwidth.
    pub fn apply(
        &self,
        fft: &FftPlan,
        z_re: &[f32],
        z_im: &[f32],
        power: &[f32],
        f: &mut [f32],
        s: &mut TrackScratch,
    ) {
        for (d, &v) in s.f.iter_mut().zip(f.iter()) {
            *d = signed_freq(v).clamp(2.5e6, 6.5e6);
        }
        let (h_re, h_im) = (&mut s.re[..BLOCK_HALF], &mut s.im[..BLOCK_HALF]);
        fft.rfft_forward(&s.f, h_re, h_im);
        for k in 0..BLOCK_HALF {
            h_re[k] *= self.loop_gain[k];
            h_im[k] *= self.loop_gain[k];
        }
        h_im[0] = 0.0;
        fft.rfft_inverse(h_re, h_im, &mut s.carrier);

        // Mix the analytic signal down by the tracked carrier phase.
        let to_cycles = 1.0 / FS_HZ;
        let mut phase = 0.0_f64;
        for k in 0..BLOCK_LEN {
            phase += s.carrier[k] as f64 * to_cycles;
            phase -= phase.floor();
            let (sn, cs) = (phase as f32 * TAU).sin_cos();
            s.re[k] = z_re[k] * cs + z_im[k] * sn;
            s.im[k] = z_im[k] * cs - z_re[k] * sn;
        }
        // Inverse transform with swapped parts is the forward transform.
        fft.cfft_inverse_inplace(&mut s.im, &mut s.re);
        for k in 0..BLOCK_LEN {
            let g = self.band_gain[k.min(BLOCK_LEN - k)];
            s.re[k] *= g;
            s.im[k] *= g;
        }
        fft.cfft_inverse_inplace(&mut s.re, &mut s.im);
        unwrap_hilbert_split_f32(&s.re, &s.im, &mut s.f);
        for (v, &c) in s.f.iter_mut().zip(&s.carrier) {
            *v = signed_freq(*v) + c;
        }

        // Full narrowband below 0.2x the local envelope, none above 0.4x: sharp transitions also
        // dip the envelope, less deeply, and must keep the full bandwidth.
        const HI: f32 = 0.4 * 0.4;
        const LO: f32 = 0.2 * 0.2;
        let slope = 1.0 / (HI - LO);
        for (c, &p) in power.iter().enumerate() {
            let inv_p = 1.0 / p.max(f32::MIN_POSITIVE);
            for k in c * CHUNK..(c + 1) * CHUNK {
                let r = (z_re[k] * z_re[k] + z_im[k] * z_im[k]) * inv_p;
                let w = ((HI - r) * slope).clamp(0.0, 1.0);
                let wide = signed_freq(f[k]);
                f[k] = wide + (s.f[k] - wide) * w;
            }
        }
    }
}

/// Level-dependent de-emphasis: `vhs-decode`'s `sub_deemphasis` with its VHS SP parameters.
/// The high-frequency part is attenuated more the weaker it is.
pub struct Nlde {
    /// Analytic (one-sided) high-pass response, x2, no scaling (input is already / 2N).
    hp_re: Vec<f32>,
    hp_im: Vec<f32>,
    /// amplitude -> 1 - (0.5 * amplitude)^0.06, indexed by the top bits of the f32.
    keep_out: Vec<f32>,
}

const NLDE_HIGHPASS_HZ: f64 = 820_000.0;
const NLDE_SCALE: f32 = 0.5;
const NLDE_EXPONENT: f32 = 0.06;
/// Half the FM deviation from sync tip to white.
const NLDE_REFERENCE_HZ: f32 = 500_000.0;
/// 5 mantissa bits: < 0.1 % error on a 0.06 power law.
const NLDE_SHIFT: u32 = 18;

impl Nlde {
    pub fn new() -> Self {
        let hp = butter_highpass_sos(1, NLDE_HIGHPASS_HZ / NYQUIST_HZ);
        let (mut hp_re, mut hp_im) = (Vec::with_capacity(BLOCK_HALF), Vec::with_capacity(BLOCK_HALF));
        for k in 0..BLOCK_HALF {
            let w = -2.0 * PI * k as f64 / BLOCK_LEN as f64;
            let h = hp.iter().fold(Complex64::new(2.0, 0.0), |h, s| h * s.eval_z(Complex64::new(w.cos(), w.sin())));
            hp_re.push(h.re as f32);
            hp_im.push(h.im as f32);
        }
        let keep_out = (0..(0x7F80_0000_u32 >> NLDE_SHIFT))
            .map(|i| {
                let mid = f32::from_bits((i << NLDE_SHIFT) + (1 << (NLDE_SHIFT - 1)));
                1.0 - (NLDE_SCALE * mid).powf(NLDE_EXPONENT)
            })
            .collect();
        Self { hp_re, hp_im, keep_out }
    }

    /// `video_re/im`: packed spectrum of the de-emphasised video. Leaves the correction to
    /// subtract from the video, packed even/odd, in `(env_re, env_im)`.
    pub fn correction(
        &self,
        fft: &FftPlan,
        video_re: &[f32],
        video_im: &[f32],
        env_gain: &[f32],
        a_re: &mut [f32],
        a_im: &mut [f32],
        env_re: &mut [f32],
        env_im: &mut [f32],
    ) {
        // DC is removed by the high-pass and Nyquist by the video low-pass.
        a_re[0] = 0.0;
        a_im[0] = 0.0;
        for k in 1..BLOCK_HALF {
            a_re[k] = video_re[k] * self.hp_re[k] - video_im[k] * self.hp_im[k];
            a_im[k] = video_re[k] * self.hp_im[k] + video_im[k] * self.hp_re[k];
        }
        a_re[BLOCK_HALF..].fill(0.0);
        a_im[BLOCK_HALF..].fill(0.0);
        fft.cfft_inverse_inplace(a_re, a_im);

        let inv = 1.0 / NLDE_REFERENCE_HZ;
        let mag = |k: usize| (a_re[k] * a_re[k] + a_im[k] * a_im[k]).sqrt() * inv;
        for k in 0..BLOCK_HALF {
            env_re[k] = mag(2 * k);
            env_im[k] = mag(2 * k + 1);
        }
        fft.rfft_forward_packed(env_re, env_im);
        env_im[0] = 0.0;
        for k in 0..BLOCK_HALF {
            env_re[k] *= env_gain[k];
            env_im[k] *= env_gain[k];
        }
        fft.rfft_inverse_packed(env_re, env_im);
        let last = self.keep_out.len() - 1;
        let keep_out = |a: f32| self.keep_out[((a.max(0.0).to_bits() >> NLDE_SHIFT) as usize).min(last)];
        for k in 0..BLOCK_HALF {
            env_re[k] = a_re[2 * k] * keep_out(env_re[k]);
            env_im[k] = a_re[2 * k + 1] * keep_out(env_im[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4.2 MHz carrier whose vector crosses the origin near sample 16000, slipping one cycle.
    fn slipped(direction: f32) -> (Vec<f32>, Vec<f32>) {
        (0..BLOCK_LEN)
            .map(|k| {
                let carrier = TAU * ((k as f64 * 4.2e6 / FS_HZ).fract() as f32);
                let t = (k as f32 - 16000.0) / 4.0;
                // 1 + a pulse turning once around the origin.
                let turn = direction * PI as f32 * t.tanh();
                let depth = 1.0 - 0.95 * (-t * t).exp();
                let (s, c) = (carrier + turn).sin_cos();
                (depth * c, depth * s)
            })
            .unzip()
    }

    #[test]
    fn clicks_of_both_signs_are_removed() {
        for direction in [1.0, -1.0] {
            let (re, im) = slipped(direction);
            let mut f = vec![0.0; BLOCK_LEN];
            unwrap_hilbert_split_f32(&re, &im, &mut f);
            let worst = |f: &[f32]| {
                f[15_996..16_005].iter().map(|v| (signed_freq(*v) - 4.2e6).abs()).fold(0.0, f32::max)
            };
            assert!(worst(&f) > 2.0e6);
            let mut power = Vec::new();
            local_power(&re, &im, &mut power);
            excise_clicks(&re, &im, &power, &mut f);
            assert!(worst(&f) < 0.5e6, "direction {direction}: {}", worst(&f));
        }
    }
}
