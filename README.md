# `vhs-decoder-rs`

High-throughput, standalone Rust VHS SECAM RF decoder modeled on [`vhs-decode`](https://github.com/oyvindln/vhs-decode) for 40 MSPS SECAM VHS captures (`.flac` 8-bit/16-bit mono or raw `.u8`/`.s8`/`.s16`/`.u16`), producing `.tbc`, `_chroma.tbc`, and `.tbc.json` outputs directly compatible with `ld-decode` / `secam_recorder`.

No Python, NumPy, SciPy, or FFmpeg runtime dependencies (~909 KB native release binary).

---

## Before / after

Default decode on the left, `--enhance` on the right; the bottom half is a 3× zoom of the yellow box.

**▶ [Watch all the videos side by side](https://tardyp.github.io/vhs-decoder-rs/)**

Each picture below also links to its video file (Git LFS).

### Bear on blue: the halo
`bnlp_chansons_vol6-c02`

[![Bear on blue: the halo](docs/compare/bnlp_chansons_vol6-c02.jpg)](docs/compare/bnlp_chansons_vol6-c02.mp4?raw=true)

### Puppet on night sky
`bnlp_chansons_vol6-c04`

[![Puppet on night sky](docs/compare/bnlp_chansons_vol6-c04.jpg)](docs/compare/bnlp_chansons_vol6-c04.mp4?raw=true)

### Bright wall and curtains
`bnlp_chansons_vol6-c08`

[![Bright wall and curtains](docs/compare/bnlp_chansons_vol6-c08.jpg)](docs/compare/bnlp_chansons_vol6-c08.mp4?raw=true)

### Minitel logo: sharp edges
`tf1_1986-c06`

[![Minitel logo: sharp edges](docs/compare/tf1_1986-c06.jpg)](docs/compare/tf1_1986-c06.mp4?raw=true)

### Red backdrop: colour noise
`tf1_1986-c17`

[![Red backdrop: colour noise](docs/compare/tf1_1986-c17.jpg)](docs/compare/tf1_1986-c17.mp4?raw=true)

### Film scene
`tf1_1986-c08`

[![Film scene](docs/compare/tf1_1986-c08.jpg)](docs/compare/tf1_1986-c08.mp4?raw=true)

### Racing suits: saturated detail
`les_guignols_de_linfo_4-c17`

[![Racing suits: saturated detail](docs/compare/les_guignols_de_linfo_4-c17.jpg)](docs/compare/les_guignols_de_linfo_4-c17.mp4?raw=true)

### White wall against black screen
`les_guignols_de_linfo_4-c12`

[![White wall against black screen](docs/compare/les_guignols_de_linfo_4-c12.jpg)](docs/compare/les_guignols_de_linfo_4-c12.mp4?raw=true)

---

## Performance & Accuracy

Measured on Apple M1 (4 P-cores + 4 E-cores, 128 KB L1D) decoding full 20-second chunks (820M RF samples, ~512 frames / 1,024 fields, 1.45 GB TBC output):

| Sample | Reference `vhs-decode` | `vhs-decoder-rs` (`-t 6`, DOD on) | Speedup |
|---|---:|---:|---:|
| `tf1_1986-c00` (512 frames) | 132.44 s (3.90 FPS) | **11.06 s (46.5 FPS)** | **12.0×** |
| `bnlp_chansons_vol6-c00` (511.5 frames) | ~138 s (3.65 FPS) | **11.33 s (45.3 FPS)** | **12.2×** |
| `les_guignols_de_linfo_4-c01` (512 frames) | ~140 s (3.58 FPS) | **11.14 s (46.1 FPS)** | **12.6×** |

### Accuracy vs Reference `vhs-decode`

| Sample | `fileLoc` Match | Parity Match | Active Luma PSNR | Luma Corr | Chroma FM Median Err | Chroma FM Corr |
|---|---:|---|---:|---:|---:|---:|
| `tf1_1986-c00` | 40 / 40 | Exact | 67.65 dB | 0.999971 | 145.4 Hz | 0.999958 |
| `bnlp_chansons_vol6-c00` | 20 / 20 | Exact | 89.19 dB | 1.000000 | 145.3 Hz | 0.999857 |
| `les_guignols_de_linfo_4-c01` | 20 / 20 | Exact | 93.86 dB | 1.000000 | 386.1 Hz | 0.995364 |

### Optimization Progression (`tf1_1986-c00`, 512 frames)

| Iteration | Wall Time | FPS | Dominant Change |
|---|---:|---:|---|
| Reference `vhs-decode` (Python/NumPy/Cython) | 132.44 s | 3.9 | Baseline |
| Initial Rust port (`rustfft`, scalar `sosfiltfilt`, `f64` boxcar) | 32.03 s | 16.0 | Compiled Rust + Rayon parallelism |
| Thread-local scratchpads + O(N) sync + fused `sosfiltfilt` | 16.09 s | 32.2 | Eliminated 15 GB page-faults & O(N²) `fmod` |
| Apple Accelerate `vDSP` FFT + frequency-domain `FEnvPost`/`FSecamUnder`/`FChromaFinal` + NEON TBC & FM demod + tangent-test Pass 1 | 11.73 s | 44.2 | Replaced serial IIRs & `rustfft` |
| `BATCH_BLOCKS=1024`, `.with_max_len(1)` work-stealing, 2-thread FLAC, `rayon::join(sync(N), chroma_p2(N-1))` | **11.06 s** | **46.5** | Eliminated E-core stragglers & hid `sync` |

Final wall-clock stage breakdown on `tf1_1986-c00` (11.06 s total):
`read 0.28s | demod 3.97s | tbc+p1 2.71s | sync||p2 4.01s | write 0.03s`

---

## Pipeline Architecture

```mermaid
flowchart LR
    subgraph IO_In["Background Reader Thread"]
        FLAC["2-Thread Frame-Aligned<br/>FLAC / Raw Reader"]
    end

    subgraph Main["Main Rayon Pool (Persistent thread_local! Scratchpads)"]
        DEMOD["Parallel Block Demod<br/>1024 × 32k vDSP + NEON"]
        JOIN["rayon::join"]
        SYNC["Sequential Sync (N)<br/>O(N) Phase Histogram + LUT"]
        P2["Parallel SECAM Pass 2 (N-1)<br/>2^19 vDSP + 4-wide NEON"]
        TBCP1["Parallel TBC + DOD + Pass 1 (N)<br/>64 KB L1 LUT + Tangent Test"]
        FLY["SecamParityFlywheel"]
    end

    subgraph IO_Out["Background Writer Thread"]
        WR["Sequencer + 1 MB BufWriter<br/>.tbc / _chroma.tbc / .tbc.json"]
    end

    FLAC -->|"4M-sample slabs<br/>sync_channel(6)"| DEMOD
    DEMOD --> JOIN
    JOIN --> SYNC
    JOIN --> P2
    SYNC --> TBCP1
    TBCP1 --> FLY
    FLY -->|"queued for batch N+1"| P2
    P2 -->|"sync_channel(8)"| WR
```

---

## Detailed Optimizations

### 1. Parallel Frame-Aligned FLAC Input (`src/input.rs`)
- **Problem:** Even native C `libFLAC` 1.5.0 with arm64 NEON assembly takes **9.81 s on 1 core** to decode 820M 16-bit samples (`tf1_1986-c00/rf.flac`). Any single-threaded FLAC reader creates a ~10 s hard floor.
- **Solution:**
  - Parses the FLAC metadata header once and synthesizes a minimal 42-byte `fLaC` + `STREAMINFO` header (zeroed sample count and MD5) valid for any frame-aligned byte slice.
  - Reads 6 MB compressed chunks (~17M samples), locates exact frame boundaries near split points via fast `0xFF 0xF8/0xF9` scanning + header validation + CRC-8 check + **2-frame CRC-16 confirmation** with `claxon`, guaranteeing zero false syncs.
  - Decodes segments concurrently (`N_SEGMENTS = 2`, tuned for Apple Silicon 4P+4E so FLAC workers do not starve Rayon P-cores) and streams 4M-sample `i16` slabs over a bounded `sync_channel(6)`.
  - Supports both **8-bit** (`bits_per_sample == 8`, shifted left by 8) and **16-bit** mono FLAC, plus raw `.u8`/`.s8`/`.s16`/`.u16`.
- **Result:** Reader wait drops to **0.26–0.29 s** wall-clock (97% overlapped with DSP).

### 2. Apple Accelerate `vDSP` Split-Complex FFT (`src/fft.rs`)
- **Problem:** Pure-Rust `rustfft`/`realfft` consumed the majority of both block demodulation (32,768-pt FFTs) and whole-field SECAM Hilbert transforms (360,000-pt FFTs with slow radix-5 butterflies from $360000 = 2^5 \cdot 3^2 \cdot 5^4$).
- **Solution:**
  - Directly links Apple's `Accelerate.framework` (`vDSP_fft_zrip` / `vDSP_fft_zip`) on macOS (`#[cfg(target_os = "macos")]`), using immutable thread-safe `FFTSetup` handles shared across all Rayon workers.
  - Benchmark on M1: **19.9 µs** for 32k real FFT, **31.7 µs** for 32k complex FFT, **1.35 ms** for $2^{19}$ (524,288) complex Hilbert FFT — ~5–7× faster than `rustfft`.
  - Exposes `rfft_forward_packed` and `rfft_inverse_packed` so callers pack `i16` input directly into split-complex `(re, im)` buffers and unpack only the uncropped `[BLOCK_CUT .. BLOCK_LEN - BLOCK_CUT]` slice directly into the output window, eliminating intermediate copies.
  - Keeps a portable `realfft`/`rustfft` fallback for Linux/Windows builds.

### 3. Overlap-Save RF FM Demodulator (`src/demod.rs`)
- **Single Shared RF FFT:** Computes one 32,768-point forward real FFT per block (stride 30,720, `BLOCK_CUT = 1024`) and reuses its spectrum for both chroma extraction (`FChroma`) and analytic RF luma (`RFVideo`).
- **4-Wide `aarch64` NEON FM Demodulation (`unwrap_hilbert_split_f32`):**
  - Instead of scalar `atan2(z[i]) - atan2(z[i-1])` (which carries a serial `prev_phi` dependency), computes conjugate phase differences `dphi[i] = arg(z[i] * conj(z[i-1]))` in explicit 4-wide NEON intrinsics (`vfmaq_f32`, `vfmsq_f32`, `vdivq_f32`, `vbslq_f32`) with a degree-11 minimax `atan` polynomial. Zero loop-carried dependencies, zero branches.
- **Frequency-Domain Zero-Phase Envelope Filter (`FEnvPost`):**
  - Micro-profiling revealed that serial 1st-order `sosfiltfilt_f32_order1` on 32,768 envelope samples cost **425 µs/block** — more than all 6 FFTs + FM demod + chroma combined (**330 µs/block**)!
  - Replaced with a single 32k `vDSP` real FFT round-trip multiplying by precomputed $|H_{\text{FEnvPost}}(k)|^2 / (2N)$ (exact zero-phase LTI equivalent).
  - Total `demod_block` dropped from **755 µs -> 420 µs/block** with DOD enabled (**270 µs/block** with `--noDOD`).
- **Fast Spike-Repair Gate:** Computes block `max(demod)` during the demod loop and only runs differential-demod spike repair (`DIFF_DEMOD_CHECK_VALUE = 9.6 MHz`) on blocks that actually contain a phase-reversal spike.

### 4. O(N) Line-Grid Sync & VBlank Detection (`src/sync.rs`)
- **Problem:** Faithful port of `vhs-decode`'s `get_pulses` took **6.62 s** (6.46 ms/field, single-threaded) due to an `f64` 9-tap boxcar over 1.08M samples, scalar edge scanning, and O(N²) nested loops calling libc `fmod` (`delta % 2944.0`) ~100k times per field.
- **Solution:**
  - Switched the sliding 9-tap boxcar filter to **`f32`** (halving memory write bandwidth from 8.6 MB to 4.3 MB per field).
  - Added an **8-sample fast-skip hysteresis scan**: when all 8 samples are above the falling threshold (or below the rising threshold), jumps ahead by 8 samples without branch mispredictions.
  - Replaced O(N²) Step 4 grid voting with a **2,944-bin circular phase histogram + tripled prefix sum**, computing each candidate's circular neighborhood support in O(1) — reducing Step 4 from O(N²) `fmod` to **O(N)**.
  - Replaced O(N²) Step 6 edge filtering with a **2,944-byte boolean phase LUT** (`grid_phase_ok`), turning each falling edge check into a single array lookup.
- **Result:** Single-threaded sync dropped from **6.46 ms/field -> 1.25 ms/field** (**5.2× speedup**) with 100% identical `fileLoc` and field parity.

### 5. L1-Cache-Resident NEON TBC Resampler (`src/tbc.rs`)
- **Per-Line Wow Median & MAD:** In `vhs-decode`, `wow` is constant across all 1,135 samples of each line, yet median/MAD spike rejection runs over ~360,000 samples. Computing median/MAD over the ~317 line values is mathematically identical and **1,135× faster**, with closed-form exponential advance `y_end = x + (y - x) * (1 - alpha)^1135` across prefix lines.
- **64 KB L1-Resident Sinc LUT (`src/filters.rs`):** Reduced the Kaiser $\beta=5$ 16-tap sinc LUT from 65,536 phases (4.19 MB, thrashing L2/RAM on every pixel) to **1,024 phases** (`1025 × 16 × 4 B = 64 KB`), fitting entirely inside Apple M1's 128 KB L1D cache (phase quantization error < 0.0005 samples, >90 dB PSNR).
- **Dual Luma + Chroma `aarch64` NEON Dot Product (`dot16_dual`):** Resamples luma and chroma simultaneously per pixel, loading the 4 NEON weight vectors (`w0..w3`) once and executing interleaved `vfmaq_f32` accumulators for both signals.
- **Result:** Full-field TBC resampling (355,255 luma + 355,255 chroma pixels) runs in **1.90 ms/field** on 1 core.

### 6. Two-Pass SECAM ×4 Chroma Upconversion (`src/secam_chroma.rs`)
- **Fused Frequency-Domain `FSecamUnder` + Hilbert (`compute_under_hilbert_fused`):**
  - Replaced `sosfiltfilt_f64(FSecamUnder)` + 360k `rustfft` Hilbert with a single $2^{19}$ (524,288) `vDSP` FFT that multiplies the real spectrum by $|H_{\text{FSecamUnder}}(k)|^2 \cdot H_{\text{Hilbert}}(k)$ before the complex inverse FFT. Zero serial IIR passes.
- **Zero-`atan2` Tangent-Test Pass 1 (`secam_chroma_pass1`):**
  - Pass 1 only needs two outputs: line-alternation polarity (`dr_on_even`: whether even lines are $D'_R = 4.406\text{ MHz}$ or $D'_B = 4.250\text{ MHz}$) and 296 pairs of 32-sample blanking envelope medians (`line_amps: Vec<(f64, f64)>`).
  - Rather than computing 355,255 `atan2` calls + `cumsum` + boxcar in Pass 1, tests `Im(z[i]*conj(z[i-1])) > Re(z[i]*conj(z[i-1])) * tan(theta_mid)` (one multiply + compare per sample!) directly inside the active region `[186..1093]` to classify each line as $D'_R$ or $D'_B$, and extracts only the 64 boundary envelope samples per line instead of cloning a 1.4 MB envelope buffer.
  - Pass 1 dropped from **5.71 ms/field -> 2.28 ms/field** (**2.5× faster**).
- **4-Wide `f32` NEON Pass 2 (`compute_dphi_and_env_pass2` + `synthesize_restored_neon`):**
  - Unbiased range-reduced degree-11 `atan2` on $|t| \le \tan(\pi/8)$ in 4-wide `f32` NEON (max error $< 6 \times 10^{-8}$ rad $\approx 0.5\text{ ULP}$, zero systematic phase drift over 355k samples).
  - Exact `f64` phase accumulation and $2\pi$ range reduction (`vrndmq_f64` + `vfmsq_f64`) followed by 4-wide `f32` NEON cosine, SECAM bell pre-emphasis, and envelope limiting.
  - 8× subsampled quickselect for field median envelope (`env_med`), followed by a $2^{19}$ `vDSP` real FFT applying $|H_{\text{FChromaFinal}}(k)|^2$ (replacing 4-section `sosfiltfilt_f64`).

### 7. Concurrency, Memory & Compiler Tuning (`src/main.rs`, `src/output.rs`, `Cargo.toml`)
- **Persistent `thread_local!` Worker Scratchpads:** Eliminated `map_init` re-allocations across batches (previously ~832 × 18 MB = ~15 GB of OS zero-page faults per 20 s chunk). Each Rayon worker allocates `DemodScratch`, `TbcScratch`, and `SecamScratch` once.
- **Heterogeneous Core Load Balancing (Apple Silicon 4P+4E):** Increased batch size to `BATCH_BLOCKS = 1024` (~40 fields/batch) and attached `.with_max_len(1)` fine-grained work-stealing to parallel field stages so fast P-cores dynamically steal fields from slower E-cores, eliminating barrier tail latency.
- **Overlapping Sequential `sync` with Parallel `chroma_p2`:** Because Pass 2 consumes owned `Pass1FieldData` independent of the sliding demod window, `rayon::join` runs single-threaded `sync` of Batch $N$ concurrently with parallel `chroma_p2` of Batch $N-1$, completely hiding ~1.3 s of sequential sync work.
- **Dedicated Async Writer Thread (`src/output.rs`):** Field parity sequencing (`isFirstField` duplicate/drop handling), 1 MB `BufWriter` `.tbc` / `_chroma.tbc` writes, and `.tbc.json` metadata serialization run on a background thread (`sync_channel(8)`), reducing main-thread write stall from 1.26 s to **0.03 s**.
- **Compiler Flags:** `opt-level = 3`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, and `-C target-cpu=native` (`.cargo/config.toml`).

---

## Source Layout

```
.cargo/config.toml    Native CPU codegen (-C target-cpu=native)
Cargo.toml            Dependencies + fat-LTO release profile
src/
  fft.rs              Apple Accelerate vDSP split-complex FFT + portable rustfft fallback
  filters.rs          Butterworth LP/HP/BP SOS, RBJ de-emphasis, peaking, ramp, Hamming FIR, 64 KB Kaiser sinc LUT
  input.rs            2-thread frame-aligned FLAC (8/16-bit) & raw streaming reader
  demod.rs            32k overlap-save RF demodulator (NEON FM demod, FFT FEnvPost, spike repair)
  sync.rs             O(N) circular histogram + O(1) LUT sync detector, PAL vblank FSM, hsync refinement
  enhance.rs          Opt-in quality flags
  fm_enhance.rs       Click excision, carrier-tracked demod, non-linear de-emphasis
  timebase.rs         Local-level HSync timing, RTS line smoother, head-switch handling
  tbc.rs              Per-line wow filter, L1-resident NEON dual sinc resampler, DOD, bPSNR
  secam_chroma.rs     Fused FFT FSecamUnder+Hilbert, tangent-test Pass 1, parity flywheel, NEON Pass 2, blanking regen
  output.rs           Field parity sequencer + async buffered .tbc / _chroma.tbc / .tbc.json writer
  main.rs             CLI, sliding demod window, thread-local pools, pipelined rayon::join execution
```

---

## Build & Usage

```sh
cargo build --release
```

Run with `vhs-decode`-compatible CLI flags:

```sh
./target/release/vhs-decoder-rs \
  --tape_format VHS --system SECAM --frequency 40 --threads 6 \
  ../secam_recorder/test_data/chunks/tf1_1986-c00/rf.flac /tmp/decoded
```

### Supported CLI Flags
- `--tape_format VHS`, `--system SECAM`, `--frequency 40` (or `40000000`)
- `-t`, `--threads <N>` — Rayon worker thread count (default: logical cores; `-t 6` is optimal on 8-core M1)
- `-s`, `--start <frames>` — Skip initial frames (25 fps = 1,600,000 samples/frame)
- `--start_fileloc <samples>` — Skip initial RF samples directly
- `-l`, `--length <frames>` — Stop after decoding `<frames>` frames
- `--noDOD` — Disable RF envelope dropout detection (faster demod)
- `--overwrite` — Accepted for `vhs-decode` CLI compatibility

### Quality Upgrades Beyond `vhs-decode`

All off by default; without them the output is unchanged. `--enhance` turns on every one except `--nlde`.

| Flag | Effect |
|---|---|
| `--hsync_local` | Times both HSync edges at the midpoint of each line's own porch and tip levels. Also handles tapes with copy-protection pulses on the back porch |
| `--tbc_smooth` | Kalman/RTS smoothing of line positions; speed (`wow`) comes from the same state, without lag. Does not bridge the head switch |
| `--secam_deck_bell` | Undoes the colour equaliser SECAM VCRs apply when recording (1.0715 MHz bell), then restores the broadcast pre-emphasis with its phase. Removes the coloured halos around objects and most colour noise |
| `--secam_narrow` | Colour-under band starts at 775 kHz instead of 550 kHz: about 40 % less of the remaining colour noise |
| `--fm_declick` | Removes luma FM clicks of either sign before de-emphasis smears them |
| `--fm_track` | Narrowband demodulation that follows the carrier, used only where the RF fades. The slowest of these flags |
| `--dod_local` | Dropout threshold follows the local RF level; shallower dips count when the FM leaves 2.5–6.5 MHz |
| `--nlde` | Level-dependent de-emphasis (`vhs-decode`'s `--sub_deemphasis` with its VHS SP values): less grain, but softer edges |

`--enhance` decodes about 28 % slower, and about 33 % slower with `--nlde` added (M1, `-t 6`).

### Tests

```sh
cargo test --release
# Optional per-stage 1-core microbenchmark (requires tf1_1986-c00/rf.flac):
cargo test --release profile_hotspots -- --ignored --nocapture
```

## License

[GPL-3.0-or-later](LICENSE), as `vhs-decode`, which this decoder is modeled on. The footage in `docs/compare/` comes from commercial tapes and TV broadcasts; it is quoted in short excerpts to illustrate decoding quality and is not covered by this license.
