use rustfft::num_complex::Complex64;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Sos {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl Sos {
    #[inline]
    pub fn eval_z(&self, z_inv: Complex64) -> Complex64 {
        let z_inv2 = z_inv * z_inv;
        let num = Complex64::new(self.b0, 0.0) + z_inv * self.b1 + z_inv2 * self.b2;
        let den = Complex64::new(1.0, 0.0) + z_inv * self.a1 + z_inv2 * self.a2;
        num / den
    }
}

/// Analog Butterworth prototype poles (left half plane, unit circle).
fn butter_prototype_poles(order: usize) -> Vec<Complex64> {
    (0..order)
        .map(|k| {
            let angle = PI * (2 * k + order + 1) as f64 / (2 * order) as f64;
            Complex64::new(angle.cos(), angle.sin())
        })
        .collect()
}

/// Pair conjugate / real poles & zeros into stable second-order sections.
/// Distributes digital gain across sections as |k|^(1/M) for numerical stability.
fn zpk_to_sos(mut zeros: Vec<Complex64>, mut poles: Vec<Complex64>, gain: f64) -> Vec<Sos> {
    // Separate conjugate pairs (keep im > 0) and real roots
    fn split_roots(roots: &mut Vec<Complex64>) -> (Vec<Complex64>, Vec<f64>) {
        let mut pairs = Vec::new();
        let mut reals = Vec::new();
        // Sort by real part then imag part for deterministic pairing
        roots.sort_by(|a, b| {
            a.re.partial_cmp(&b.re)
                .unwrap()
                .then_with(|| a.im.partial_cmp(&b.im).unwrap())
        });
        let mut used = vec![false; roots.len()];
        for i in 0..roots.len() {
            if used[i] {
                continue;
            }
            if roots[i].im.abs() < 1e-11 {
                reals.push(roots[i].re);
                used[i] = true;
            } else {
                // Find conjugate partner
                let mut best = None;
                let mut best_dist = f64::INFINITY;
                for j in (i + 1)..roots.len() {
                    if !used[j] {
                        let d = (roots[i].conj() - roots[j]).norm();
                        if d < best_dist {
                            best_dist = d;
                            best = Some(j);
                        }
                    }
                }
                if let Some(j) = best {
                    used[i] = true;
                    used[j] = true;
                    pairs.push(if roots[i].im >= 0.0 {
                        roots[i]
                    } else {
                        roots[j]
                    });
                } else {
                    reals.push(roots[i].re);
                    used[i] = true;
                }
            }
        }
        (pairs, reals)
    }

    let (mut p_pairs, mut p_reals) = split_roots(&mut poles);
    let (mut z_pairs, mut z_reals) = split_roots(&mut zeros);

    // Order pole pairs by increasing |pole| (least resonant first, scipy convention)
    p_pairs.sort_by(|a, b| a.norm().partial_cmp(&b.norm()).unwrap());
    p_reals.sort_by(|a, b| a.abs().partial_cmp(&b.abs()).unwrap());
    z_reals.sort_by(|a, b| a.partial_cmp(b).unwrap());

    let n_sections = (poles.len() + 1) / 2;
    let mut sections = Vec::with_capacity(n_sections);

    // Build denominator quadratic factors: (a1, a2)
    let mut dens = Vec::with_capacity(n_sections);
    for p in p_pairs.drain(..) {
        dens.push((-2.0 * p.re, p.norm_sqr()));
    }
    while p_reals.len() >= 2 {
        let p1 = p_reals.pop().unwrap();
        let p2 = p_reals.pop().unwrap();
        dens.push((-(p1 + p2), p1 * p2));
    }
    if let Some(p1) = p_reals.pop() {
        dens.push((-p1, 0.0));
    }

    // Build numerator quadratic factors: (b0, b1, b2)
    let mut nums = Vec::with_capacity(n_sections);
    for z in z_pairs.drain(..) {
        nums.push((1.0, -2.0 * z.re, z.norm_sqr()));
    }
    // Pair +1 and -1 zeros cleanly for bandpass filters (one +1, one -1 per section -> 1 - z^-2)
    let mut z_pos = Vec::new();
    let mut z_neg = Vec::new();
    let mut z_other = Vec::new();
    for z in z_reals.drain(..) {
        if (z - 1.0).abs() < 1e-9 {
            z_pos.push(z);
        } else if (z + 1.0).abs() < 1e-9 {
            z_neg.push(z);
        } else {
            z_other.push(z);
        }
    }
    while !z_pos.is_empty() && !z_neg.is_empty() {
        let z1 = z_pos.pop().unwrap();
        let z2 = z_neg.pop().unwrap();
        nums.push((1.0, -(z1 + z2), z1 * z2));
    }
    z_other.extend(z_pos);
    z_other.extend(z_neg);
    while z_other.len() >= 2 {
        let z1 = z_other.pop().unwrap();
        let z2 = z_other.pop().unwrap();
        nums.push((1.0, -(z1 + z2), z1 * z2));
    }
    if let Some(z1) = z_other.pop() {
        nums.push((1.0, -z1, 0.0));
    }
    while nums.len() < dens.len() {
        nums.push((1.0, 0.0, 0.0));
    }

    // Apply gain to the first section (matching scipy zpk2sos)
    for (idx, ((b0, b1, b2), (a1, a2))) in nums.into_iter().zip(dens.into_iter()).enumerate() {
        let g = if idx == 0 { gain } else { 1.0 };
        sections.push(Sos {
            b0: b0 * g,
            b1: b1 * g,
            b2: b2 * g,
            a1,
            a2,
        });
    }

    sections
}

fn bilinear_zpk(z: &[Complex64], p: &[Complex64], k: f64) -> (Vec<Complex64>, Vec<Complex64>, f64) {
    let fs2 = 4.0; // fs = 2.0 -> 2*fs = 4.0
    let deg = p.len() - z.len();

    let mut z_d = Vec::with_capacity(p.len());
    let mut num_prod = Complex64::new(1.0, 0.0);
    for &zi in z {
        z_d.push((Complex64::new(fs2, 0.0) + zi) / (Complex64::new(fs2, 0.0) - zi));
        num_prod *= Complex64::new(fs2, 0.0) - zi;
    }
    for _ in 0..deg {
        z_d.push(Complex64::new(-1.0, 0.0));
    }

    let mut p_d = Vec::with_capacity(p.len());
    let mut den_prod = Complex64::new(1.0, 0.0);
    for &pi in p {
        p_d.push((Complex64::new(fs2, 0.0) + pi) / (Complex64::new(fs2, 0.0) - pi));
        den_prod *= Complex64::new(fs2, 0.0) - pi;
    }

    let k_d = k * (num_prod / den_prod).re;
    (z_d, p_d, k_d)
}

/// Digital Butterworth lowpass filter as SOS (wn in (0, 1), fraction of Nyquist).
pub fn butter_lowpass_sos(order: usize, wn: f64) -> Vec<Sos> {
    let warped = 4.0 * (PI * wn / 2.0).tan();
    let proto = butter_prototype_poles(order);
    let p_a: Vec<Complex64> = proto.into_iter().map(|p| p * warped).collect();
    let k_a = warped.powi(order as i32);
    let (z_d, p_d, k_d) = bilinear_zpk(&[], &p_a, k_a);
    zpk_to_sos(z_d, p_d, k_d)
}

/// Digital Butterworth highpass filter as SOS (wn in (0, 1), fraction of Nyquist).
pub fn butter_highpass_sos(order: usize, wn: f64) -> Vec<Sos> {
    let warped = 4.0 * (PI * wn / 2.0).tan();
    let proto = butter_prototype_poles(order);
    let p_a: Vec<Complex64> = proto.into_iter().map(|p| Complex64::new(warped, 0.0) / p).collect();
    let z_a = vec![Complex64::new(0.0, 0.0); order];
    // For Butterworth prototype, product(-p_k) == 1.0
    let (z_d, p_d, k_d) = bilinear_zpk(&z_a, &p_a, 1.0);
    zpk_to_sos(z_d, p_d, k_d)
}

/// Digital Butterworth bandpass filter as SOS (wn_low, wn_high in (0, 1), fraction of Nyquist).
pub fn butter_bandpass_sos(order: usize, wn_low: f64, wn_high: f64) -> Vec<Sos> {
    let w1 = 4.0 * (PI * wn_low / 2.0).tan();
    let w2 = 4.0 * (PI * wn_high / 2.0).tan();
    let bw = w2 - w1;
    let w0_sq = w1 * w2;
    let proto = butter_prototype_poles(order);
    let mut p_a = Vec::with_capacity(2 * order);
    for p in proto {
        let half_bp = p * (bw / 2.0);
        let disc = (half_bp * half_bp - Complex64::new(w0_sq, 0.0)).sqrt();
        p_a.push(half_bp + disc);
        p_a.push(half_bp - disc);
    }
    let z_a = vec![Complex64::new(0.0, 0.0); order];
    let k_a = bw.powi(order as i32);
    let (z_d, p_d, k_d) = bilinear_zpk(&z_a, &p_a, k_a);
    zpk_to_sos(z_d, p_d, k_d)
}

/// Evaluate |H(e^{j 2π k / N})| for k = 0..=N/2.
pub fn sos_freqz_mag_half(sos: &[Sos], n: usize) -> Vec<f64> {
    let half = n / 2 + 1;
    let step = -2.0 * PI / n as f64;
    (0..half)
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

/// Constant-Q peaking biquad |H(e^{j 2π k / N})| for k = 0..=N/2
/// matching `vhsdecode/addons/biquad.py:peaking(wn, db_gain, BW=bw, type="constantq")`.
pub fn biquad_peaking_mag_half(wn: f64, db_gain: f64, bw: f64, n: usize) -> Vec<f64> {
    let q = 1.0 / (2.0 * (2.0_f64.ln() / 2.0 * bw).sinh());
    let a_lin = 10.0_f64.powf(db_gain / 20.0);
    let (az, ap) = if db_gain > 0.0 {
        (a_lin, 1.0)
    } else {
        (1.0, a_lin)
    };
    // Analog prototype H(s) = (s^2 + (az/q)s + 1) / (s^2 + (1/(ap*q))s + 1)
    // lp2lp with wo = 4*tan(pi*wn/2), then bilinear with fs=2 -> s_proto = (4/wo)*(1-z^-1)/(1+z^-1)
    let wo = 4.0 * (PI * wn / 2.0).tan();
    let k = 4.0 / wo;
    let k2 = k * k;
    let b_z = az / q;
    let a_p = 1.0 / (ap * q);

    let b0 = k2 + b_z * k + 1.0;
    let b1 = 2.0 * (1.0 - k2);
    let b2 = k2 - b_z * k + 1.0;

    let a0 = k2 + a_p * k + 1.0;
    let a1 = 2.0 * (1.0 - k2);
    let a2 = k2 - a_p * k + 1.0;

    let sos = Sos {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    };
    sos_freqz_mag_half(&[sos], n)
}

/// Linear RF ramp filter for k = 0..=N/2 matching `compute_video_filters.py:gen_ramp_filter`.
pub fn gen_ramp_filter_half(start_hz: f64, nyquist_hz: f64, n: usize) -> Vec<f64> {
    let half = n / 2;
    let start_bin = ((start_hz / nyquist_hz) * half as f64) as usize;
    let len = half - start_bin;
    let mut out = vec![0.0_f64; half + 1];
    for i in 0..len {
        out[start_bin + i] = i as f64 / (len - 1) as f64;
    }
    // Mirror puts r[half-1] == 1.0 at bin `half`
    out[half] = 1.0;
    out
}

/// Main video de-emphasis complex frequency response for k = 0..=N/2
/// matching `compute_video_filters.py:gen_video_main_deemp_fft` (inverse RBJ high shelf).
pub fn gen_video_deemp_half(
    mid_hz: f64,
    db_gain: f64,
    q: f64,
    fs_hz: f64,
    n: usize,
) -> Vec<Complex64> {
    let a = 10.0_f64.powf(db_gain / 40.0);
    let w0 = 2.0 * PI * (mid_hz / fs_hz);
    let alpha = w0.sin() / (2.0 * q);
    let cosw0 = w0.cos();
    let sqrt_a = a.sqrt();

    // High-shelf coefficients (b, a), then inverted: H = a_shelf(z) / b_shelf(z)
    let sb0 = a * ((a + 1.0) + (a - 1.0) * cosw0 + 2.0 * sqrt_a * alpha);
    let sb1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw0);
    let sb2 = a * ((a + 1.0) + (a - 1.0) * cosw0 - 2.0 * sqrt_a * alpha);
    let sa0 = (a + 1.0) - (a - 1.0) * cosw0 + 2.0 * sqrt_a * alpha;
    let sa1 = 2.0 * ((a - 1.0) - (a + 1.0) * cosw0);
    let sa2 = (a + 1.0) - (a - 1.0) * cosw0 - 2.0 * sqrt_a * alpha;

    // De-emphasis = a_shelf / b_shelf
    let sos = Sos {
        b0: sa0 / sb0,
        b1: sa1 / sb0,
        b2: sa2 / sb0,
        a1: sb1 / sb0,
        a2: sb2 / sb0,
    };

    let half = n / 2 + 1;
    let step = -2.0 * PI / n as f64;
    (0..half)
        .map(|k| {
            let w = step * k as f64;
            sos.eval_z(Complex64::new(w.cos(), w.sin()))
        })
        .collect()
}

/// Complex frequency response of `scipy.signal.firwin(numtaps, cutoff_wn)` (Hamming window)
/// for k = 0..=N/2.
pub fn gen_firwin_hamming_half(numtaps: usize, cutoff_wn: f64, n: usize) -> Vec<Complex64> {
    let alpha = 0.5 * (numtaps - 1) as f64;
    let mut h = vec![0.0_f64; numtaps];
    let mut sum = 0.0;
    for i in 0..numtaps {
        let m = i as f64 - alpha;
        let sinc = if m == 0.0 {
            cutoff_wn
        } else {
            (PI * cutoff_wn * m).sin() / (PI * m)
        };
        let win = 0.54 - 0.46 * (2.0 * PI * i as f64 / (numtaps - 1) as f64).cos();
        h[i] = sinc * win;
        sum += h[i];
    }
    for v in &mut h {
        *v /= sum;
    }

    let half = n / 2 + 1;
    let step = -2.0 * PI / n as f64;
    (0..half)
        .map(|k| {
            let w = step * k as f64;
            let mut acc = Complex64::new(0.0, 0.0);
            for (i, &coeff) in h.iter().enumerate() {
                let ang = w * i as f64;
                acc += Complex64::new(coeff * ang.cos(), coeff * ang.sin());
            }
            acc
        })
        .collect()
}


/// Modified Bessel function of the first kind I0(x) via power series (exact to f64 precision).
fn bessel_i0(x: f64) -> f64 {
    let half_x_sq = 0.25 * x * x;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..40 {
        term *= half_x_sq / (k * k) as f64;
        sum += term;
        if term < 1e-16 * sum {
            break;
        }
    }
    sum
}

/// Number of fractional phases in the L1-cache-resident sinc LUT (1024 x 16 x 4B = 64 KB).
pub const SINC_LUT_PHASES: usize = 1024;

/// Generate a 1025 x 16 Kaiser-windowed (beta = 5.0) sinc LUT (64 KB — fits in M1 128 KB L1D cache!).
pub fn build_sinc_lut() -> Vec<[f32; 16]> {
    const PHASES: usize = SINC_LUT_PHASES;
    const BETA: f64 = 5.0;
    let i0_beta = bessel_i0(BETA);
    let mut lut = vec![[0.0_f32; 16]; PHASES + 1];
    for p in 0..PHASES {
        let frac = p as f64 / PHASES as f64;
        let mut row = [0.0_f64; 16];
        let mut sum = 0.0;
        for t in 0..16 {
            let x = (7 - t as isize) as f64 + frac;
            let sinc = if x == 0.0 {
                1.0
            } else {
                let px = PI * x;
                px.sin() / px
            };
            let u = (1.0 - (x / 8.0) * (x / 8.0)).max(0.0);
            let w = sinc * bessel_i0(BETA * u.sqrt()) / i0_beta;
            row[t] = w;
            sum += w;
        }
        let inv_sum = 1.0 / sum;
        for t in 0..16 {
            lut[p][t] = (row[t] * inv_sum) as f32;
        }
    }
    lut[PHASES] = lut[PHASES - 1];
    lut
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn butterworth_responses_match_spec() {
        let wn = 3_400_000.0 / 20_000_000.0;
        let sos = butter_lowpass_sos(6, wn);
        let mag = sos_freqz_mag_half(&sos, 32768);
        assert!((mag[0] - 1.0).abs() < 1e-12);
        let corner_bin = (wn * 16384.0).round() as usize;
        assert!((mag[corner_bin] - std::f64::consts::FRAC_1_SQRT_2).abs() < 5e-3);
        assert!(mag[16384] < 1e-8);

        let hpf = butter_highpass_sos(12, 1_320_000.0 / 20_000_000.0);
        let hmag = sos_freqz_mag_half(&hpf, 32768);
        assert!(hmag[0] < 1e-12);
        assert!((hmag[16384] - 1.0).abs() < 1e-8);

        let bpf = butter_bandpass_sos(4, 350_000.0 / 20_000_000.0, 1_300_000.0 / 20_000_000.0);
        let bmag = sos_freqz_mag_half(&bpf, 32768);
        assert!(bmag[0] < 1e-12);
        assert!(bmag[16384] < 1e-12);
        let mid_bin = ((800_000.0 / 20_000_000.0) * 16384.0) as usize;
        assert!((bmag[mid_bin] - 1.0).abs() < 1e-2);
    }

    #[test]
    fn deemp_and_sinc_lut_invariants() {
        let de = gen_video_deemp_half(273_755.82, 13.9794, 0.462088186, 40_000_000.0, 32768);
        assert!((de[0].norm() - 1.0).abs() < 1e-9);
        assert!((de[16384].norm() - 0.2).abs() < 5e-3);

        let lut = build_sinc_lut();
        assert_eq!(lut.len(), SINC_LUT_PHASES + 1);
        for row in [0, 1, SINC_LUT_PHASES / 2, SINC_LUT_PHASES] {
            let s: f32 = lut[row].iter().sum();
            assert!((s - 1.0).abs() < 1e-6, "row {} sum {}", row, s);
        }
        assert!((lut[0][7] - 1.0).abs() < 1e-6);
    }
}
