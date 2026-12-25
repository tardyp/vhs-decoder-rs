The current Rust decoder reproduces `vhs-decode`'s DSP pipeline. To actually **improve picture and colour quality beyond `vhs-decode`** on real SECAM VHS tapes, there are four places where `vhs-decode`'s algorithms leave significant SNR and stability on the table:

---

### 1. SECAM Colour-Under Upconversion (`src/secam_chroma.rs`) — *Highest impact for SECAM VHS*

**What happens today:**
- `FSecamUnder` passes **550–1,300 kHz** (750 kHz wide), even though the ÷4 SECAM FM carrier only sweeps **[975, 1,189] kHz** (214 kHz span; ~450 kHz with sidebands). The extra 550–800 kHz band admits tape noise and baseband luma crosstalk.
- Multiplying instantaneous frequency by **4×** (`CARRIER_MULT = 4.0`) multiplies any 1-cycle noise phase slip in the weak 1.07 MHz colour-under signal into a **4-cycle FM glitch** at 4.3 MHz → bright magenta/green horizontal streaks (SECAM *"fire"* / *drapeaux*).
- Smoothing `inst_freq` with a **9-tap boxcar** leaves high-frequency FM noise sidelobes in the resynthesized carrier.
- Our FFT version zero-pads field boundaries (`0` and `355,254`), causing a minor phase offset at line 0.

**Algorithmic upgrades:**
1. **Mirror-pad 256 samples before the $2^{19}$ FFT:** Eliminates the zero-pad boundary transient at ~0.05 ms/field cost (recovers ~80 Hz FM error / >0.999 waveform agreement).
2. **Pre-×4 click ("fire") suppression on `f_under`:** Detect low colour-under envelope (`env_under < 0.25 * local_median`) coinciding with steep `|Δf_under|` spikes and linearly/AR-interpolate `f_under` *before* multiplying by 4 and integrating phase. Stops colour streaks at the source without blurring real chroma edges.
3. **Tighter colour-under bandpass + Kaiser LPF:** Raise `FSecamUnder` lower edge to ~750–800 kHz (or adaptively narrow when SNR is low) and replace the 9-tap boxcar on `inst_freq` with a linear-phase Kaiser LPF (~1.3 MHz) to reject FM noise above SECAM's chroma video bandwidth.

---

### 2. RF FM Demodulation & Spike Suppression (`src/demod.rs`) — *Biggest luma SNR & comet fix*

**What happens today:**
- `replace_spikes` only fires on **positive** frequency excursions `> 9.6 MHz` and substitutes `diff_demod` ($\frac{\text{Re}(z)\dot{\text{Im}}(z) - \text{Im}(z)\dot{\text{Re}}(z)}{|z|^2}$).
- Real VHS FM clicks happen when the analytic envelope $|z|$ crosses near zero (noise vector flips phase by $\pm 2\pi$):
  - **Negative-going slips** (black comets) are never caught by `> 9.6 MHz`.
  - When $|z|^2 \to 0$, `diff_demod` divides noise by near-zero.
  - Because de-emphasis (`FDeemp`) runs *after* demodulation, a single 1-sample FM click gets convolved with the de-emphasis impulse response and smeared into a long horizontal white/black streak.
- `RFVideo` is a static **1.32–6.5 MHz** filter (~5.2 MHz noise bandwidth) even though the instantaneous carrier sits near 3.8 MHz (black) or 4.8 MHz (white).

**Algorithmic upgrades:**
1. **Bidirectional envelope-gated click excision (pre-de-emphasis):** Flag samples where both $|z[i]| < \tau \cdot \text{local\_env}$ and $|f[i] - \text{median}_5(f)| > \Delta f$, then interpolate `f[i]` across the 2–5 sample click *before* `FVideo` + `FDeemp` — prevents comets from being smeared across 20+ pixels.
2. **Non-linear de-emphasis (VHS NLDE):** `vhs-decode` only applies linear de-emphasis (`FDeemp`); VHS recorders also apply level-dependent non-linear pre-emphasis on high-frequency transients. Implementing VHS NLDE reduces edge overshoot/ringing and high-frequency luma grain without losing sharpness.
3. **Tracked/PLL RF filtering (FM threshold extension):** Tracking the instantaneous carrier with a 2nd-order digital PLL or adaptive narrow bandpass cuts effective noise bandwidth on worn/low-RF tapes, lowering FM click rate by ~3–6 dB.

---

### 3. Time-Base Correction & HSync Tracking (`src/sync.rs`, `src/tbc.rs`) — *Cuts horizontal jitter & top-of-frame flagging*

**What happens today:**
- `refine_linelocs_hsync` measures each line's HSync edge independently using a fixed threshold on heavily smoothed **0.5 MHz** luma (`demod_05`).
- Any baseline wander / hum / head-switch DC tilt shifts the threshold crossing horizontally → line-to-line wiggle and top-of-frame flagging.
- `wow` comes from noisy single-line differences `linelocs[i+1] - linelocs[i]` smoothed by a **causal** 1st-order IIR (`alpha = 1/(312.5*1135)`), which lags actual tape speed changes.

**Algorithmic upgrades:**
1. **Local-normalized matched-filter HSync timing:** Measure HSync on wider-band luma (~1.5–2 MHz) using **local 50% midpoint** (`0.5 * (local_backporch + local_synctip)`) or cross-correlation against a field-averaged clean HSync template. Eliminates DC-tilt bias and improves sub-sample timing precision by ~2–3×.
2. **Forward-backward RTS Kalman smoother on `linelocs`:** Mechanical tape speed / drum eccentricity varies smoothly (< 200 Hz, correlated across 50+ lines), while HSync measurement noise is white line-to-line. Running a 3-state `[pos, line_len, accel]` Rauch–Tung–Striebel smoother weighted by each line's HSync correlation confidence (weight 0 on dropouts/head-switch lines) produces:
   - Sub-sample horizontal stability (no jitter on noisy lines),
   - A **zero-lag** `wow` curve directly from the smoothed `line_len` state (replacing the lagging causal IIR).

---

### 4. Dropout Detection (`src/tbc.rs`) — *Better head-switch & drift robustness*

**What happens today:**
- `detect_dropouts` compares `envelope` against `0.18 * mean(entire_field)`. On 2-head VHS decks with head-to-head gain mismatch or tracking drift across the field, a global mean either misses real dropouts on the stronger half or false-triggers on the weaker half.

**Algorithmic upgrade:**
- Replace the field-wide mean with a **rolling local-median envelope baseline** (e.g., 16-line window), and combine moderate envelope dips with FM out-of-range spikes (`< 2.5 MHz` or `> 6.5 MHz`) so micro-dropouts and head-switch noise are caught accurately.

---

### Priority ranking (quality gain vs complexity/speed cost)

| Upgrade | Visible Quality Gain | Runtime Cost |
|---|---|---|
| 1. Mirror-pad SECAM FFT + pre-×4 click suppression + tighter `FSecamUnder` / Kaiser LPF | High (fewer SECAM colour streaks & cleaner chroma) | ~0% (same FFT size) |
| 2. Local-normalized HSync + RTS Kalman smoother for `linelocs` & `wow` | High (rock-solid vertical edges, less flagging/jitter) | < 0.1 ms/field |
| 3. Bidirectional pre-de-emphasis FM click excision | Medium–High (eliminates white & black luma comets) | ~2–5% demod cost |
| 4. Rolling-baseline + joint FM/envelope DOD | Medium (cleaner dropout masks for downstream concealers) | < 0.2 ms/field |
| 5. VHS NLDE + tracked PLL FM demod | Medium (best on heavily worn/low-SNR tapes) | ~15–25% demod cost |
