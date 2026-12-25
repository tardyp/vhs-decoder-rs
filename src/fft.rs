/// High-performance split-complex FFT abstraction:
/// - On macOS: Apple Accelerate `vDSP` (M1/M2/M3/M4 AMX + hand-tuned NEON, ~7x faster than rustfft)
/// - Elsewhere: portable `realfft` / `rustfft` fallback.

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;

    #[repr(C)]
    struct DSPSplitComplex {
        realp: *mut f32,
        imagp: *mut f32,
    }

    const FFT_RADIX2: i32 = 0;
    const FFT_FORWARD: i32 = 1;
    const FFT_INVERSE: i32 = -1;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn vDSP_create_fftsetup(log2n: usize, radix: i32) -> *mut c_void;
        fn vDSP_destroy_fftsetup(setup: *mut c_void);
        fn vDSP_fft_zrip(
            setup: *const c_void,
            io: *mut DSPSplitComplex,
            stride: isize,
            log2n: usize,
            direction: i32,
        );
        fn vDSP_fft_zip(
            setup: *const c_void,
            io: *mut DSPSplitComplex,
            stride: isize,
            log2n: usize,
            direction: i32,
        );
    }

    pub struct FftPlan {
        setup: *mut c_void,
        log2n: usize,
        n: usize,
    }

    // Apple Accelerate documentation guarantees FFTSetup is immutable after creation
    // and safe for concurrent read access from multiple threads.
    unsafe impl Send for FftPlan {}
    unsafe impl Sync for FftPlan {}

    impl FftPlan {
        pub fn new_pow2(log2n: usize) -> Self {
            let setup = unsafe { vDSP_create_fftsetup(log2n, FFT_RADIX2) };
            assert!(!setup.is_null(), "vDSP_create_fftsetup failed");
            Self {
                setup,
                log2n,
                n: 1usize << log2n,
            }
        }

        /// Forward real FFT: packs `input[0..N]` into split-complex `(re[0..N/2], im[0..N/2])`
        /// In-place forward real FFT on already-packed split-complex `(re[0..N/2], im[0..N/2])`.
        #[inline]
        pub fn rfft_forward_packed(&self, re: &mut [f32], im: &mut [f32]) {
            debug_assert_eq!(re.len(), self.n / 2);
            debug_assert_eq!(im.len(), self.n / 2);
            let mut sc = DSPSplitComplex {
                realp: re.as_mut_ptr(),
                imagp: im.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft_zrip(self.setup, &mut sc, 1, self.log2n, FFT_FORWARD);
            }
        }

        /// In-place inverse real FFT leaving result packed in `(re[0..N/2], im[0..N/2])`.
        #[inline]
        pub fn rfft_inverse_packed(&self, re: &mut [f32], im: &mut [f32]) {
            debug_assert_eq!(re.len(), self.n / 2);
            debug_assert_eq!(im.len(), self.n / 2);
            let mut sc = DSPSplitComplex {
                realp: re.as_mut_ptr(),
                imagp: im.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft_zrip(self.setup, &mut sc, 1, self.log2n, FFT_INVERSE);
            }
        }

        /// Forward real FFT: packs `input[0..N]` into split-complex `(re[0..N/2], im[0..N/2])`
        /// and computes `2 * DFT(input)`.
        #[inline]
        pub fn rfft_forward(&self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
            let half = self.n / 2;
            debug_assert_eq!(input.len(), self.n);
            for k in 0..half {
                re[k] = input[2 * k];
                im[k] = input[2 * k + 1];
            }
            self.rfft_forward_packed(re, im);
        }

        /// Inverse real FFT from vDSP packed `(re[0..N/2], im[0..N/2])` into `output[0..N]`.
        #[inline]
        pub fn rfft_inverse(&self, re: &mut [f32], im: &mut [f32], output: &mut [f32]) {
            let half = self.n / 2;
            debug_assert_eq!(output.len(), self.n);
            self.rfft_inverse_packed(re, im);
            for k in 0..half {
                output[2 * k] = re[k];
                output[2 * k + 1] = im[k];
            }
        }
        #[inline]
        pub fn cfft_inverse_inplace(&self, re: &mut [f32], im: &mut [f32]) {
            debug_assert_eq!(re.len(), self.n);
            debug_assert_eq!(im.len(), self.n);
            let mut sc = DSPSplitComplex {
                realp: re.as_mut_ptr(),
                imagp: im.as_mut_ptr(),
            };
            unsafe {
                vDSP_fft_zip(self.setup, &mut sc, 1, self.log2n, FFT_INVERSE);
            }
        }
    }

    impl Drop for FftPlan {
        fn drop(&mut self) {
            unsafe {
                vDSP_destroy_fftsetup(self.setup);
            }
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
    use rustfft::num_complex::Complex32;
    use rustfft::{Fft, FftPlanner};
    use std::sync::Arc;

    pub struct FftPlan {
        n: usize,
        r2c: Arc<dyn RealToComplex<f32>>,
        c2r: Arc<dyn ComplexToReal<f32>>,
        c2c_inv: Arc<dyn Fft<f32>>,
    }

    impl FftPlan {
        pub fn new_pow2(log2n: usize) -> Self {
            let n = 1usize << log2n;
            let mut rp = RealFftPlanner::<f32>::new();
            let r2c = rp.plan_fft_forward(n);
            let c2r = rp.plan_fft_inverse(n);
            let mut cp = FftPlanner::<f32>::new();
            let c2c_inv = cp.plan_fft_inverse(n);
            Self { n, r2c, c2r, c2c_inv }
        }

        pub fn rfft_forward_packed(&self, re: &mut [f32], im: &mut [f32]) {
            let mut inp = vec![0.0_f32; self.n];
            for k in 0..(self.n / 2) {
                inp[2 * k] = re[k];
                inp[2 * k + 1] = im[k];
            }
            self.rfft_forward(&inp, re, im);
        }

        pub fn rfft_inverse_packed(&self, re: &mut [f32], im: &mut [f32]) {
            let mut out = vec![0.0_f32; self.n];
            self.rfft_inverse(re, im, &mut out);
            for k in 0..(self.n / 2) {
                re[k] = out[2 * k];
                im[k] = out[2 * k + 1];
            }
        }

        pub fn rfft_forward(&self, input: &[f32], re: &mut [f32], im: &mut [f32]) {
            let mut inp = input.to_vec();
            let mut spec = vec![Complex32::default(); self.n / 2 + 1];
            self.r2c.process(&mut inp, &mut spec).unwrap();
            re[0] = 2.0 * spec[0].re;
            im[0] = 2.0 * spec[self.n / 2].re;
            for k in 1..(self.n / 2) {
                re[k] = 2.0 * spec[k].re;
                im[k] = 2.0 * spec[k].im;
            }
        }

        pub fn rfft_inverse(&self, re: &mut [f32], im: &mut [f32], output: &mut [f32]) {
            let mut spec = vec![Complex32::default(); self.n / 2 + 1];
            spec[0] = Complex32::new(re[0], 0.0);
            spec[self.n / 2] = Complex32::new(im[0], 0.0);
            for k in 1..(self.n / 2) {
                spec[k] = Complex32::new(re[k], im[k]);
            }
            self.c2r.process(&mut spec, output).unwrap();
        }

        pub fn cfft_inverse_inplace(&self, re: &mut [f32], im: &mut [f32]) {
            let mut buf: Vec<Complex32> = re
                .iter()
                .zip(im.iter())
                .map(|(&r, &i)| Complex32::new(r, i))
                .collect();
            self.c2c_inv.process(&mut buf);
            for k in 0..self.n {
                re[k] = buf[k].re;
                im[k] = buf[k].im;
            }
        }
    }
}

pub use imp::FftPlan;
