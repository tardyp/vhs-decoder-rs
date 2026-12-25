//! Horizontal timing upgrades, applied to the line grid found by `sync.rs`: HSync edges measured
//! against each line's own levels, and a Rauch-Tung-Striebel smoother for position and speed.

use crate::enhance::EnhanceOpts;
use crate::sync::{HSYNC_PULSE_US, IN_LINE_LEN};

const FS: f64 = crate::demod::FS_MHZ; // samples per microsecond
/// `refine_linelocs_hsync` skips these: equalising and broad pulses.
const FIRST_HSYNC_LINE: usize = 7;
/// Later lines belong to the next vertical interval, whose pulses may sit half a line off.
const LAST_HSYNC_LINE: usize = crate::sync::FIELD_LINES[0] as usize;
const PULSE: f64 = HSYNC_PULSE_US * FS; // 188
/// Constant applied by `refine_linelocs_hsync` between the rising edge and the line start.
const RISE_TO_LINE: f64 = 2.25 - PULSE;
const LUMA_BW_MHZ: f64 = 1.5;
const FIR_TAPS: usize = 41;
/// With fewer usable lines than this, the grid from `sync.rs` is the better guess.
const MIN_MEASURED: usize = 32;
/// Longer runs of unusable lines are bridged with the `sync.rs` positions, at low weight.
const LONG_GAP: usize = 8;
const BRIDGE_VAR: f64 = 25.0;
/// Samples examined either side of the expected pulse.
const MARGIN: usize = 120;
const WINDOW: usize = 2 * MARGIN + PULSE as usize;
/// Sync depth (Hz) accepted as a pulse: nominal is 300 kHz.
const MIN_DEPTH: f64 = 150_000.0;
const MAX_DEPTH: f64 = 480_000.0;

/// Line start measurement and its variance (samples^2). Infinite variance = no usable pulse.
#[derive(Clone, Copy, Debug)]
pub struct LineMeasure {
    pub pos: f64,
    pub var: f64,
}

pub struct SmoothedLines {
    pub pos: Vec<f64>,
    /// Local line length at each line start: a zero-lag speed estimate.
    pub len: Vec<f64>,
}

fn lowpass_taps() -> [f32; FIR_TAPS] {
    let fc = LUMA_BW_MHZ / FS;
    let mut h = [0.0_f64; FIR_TAPS];
    let mid = (FIR_TAPS / 2) as f64;
    for (i, v) in h.iter_mut().enumerate() {
        let x = i as f64 - mid;
        let sinc = if x == 0.0 { 2.0 * fc } else { (std::f64::consts::TAU * fc * x).sin() / (std::f64::consts::PI * x) };
        *v = sinc * (0.54 + 0.46 * (std::f64::consts::PI * x / mid).cos());
    }
    let sum: f64 = h.iter().sum();
    h.map(|v| (v / sum) as f32)
}

fn mean_var(x: &[f32]) -> (f64, f64) {
    let n = x.len() as f64;
    let m = x.iter().map(|&v| v as f64).sum::<f64>() / n;
    let v = x.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / n;
    (m, v)
}

/// Sub-sample crossing of `level` nearest to `near`, and the slope there.
fn crossing(x: &[f32], level: f64, near: usize, rising: bool) -> Option<(f64, f64)> {
    let level = level as f32;
    let hit = |k: usize| if rising { x[k] < level && x[k + 1] >= level } else { x[k] >= level && x[k + 1] < level };
    let k = (0..MARGIN / 2)
        .flat_map(|d| [near + d, near - d])
        .find(|&k| k + 1 < x.len() && hit(k))?;
    let frac = (level - x[k]) / (x[k + 1] - x[k]);
    let slope = (x[k + 3] - x[k - 2]) as f64 / 5.0;
    Some((k as f64 + frac as f64, slope.abs()))
}

fn median(v: &mut [f64]) -> f64 {
    let mid = v.len() / 2;
    *v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

/// Time both edges of every HSync at the midpoint of that line's own porch and tip levels, on
/// `luma` limited to 1.5 MHz instead of 0.5 MHz.
pub fn measure_hsync(linelocs: &[f64], luma: &[f32]) -> Vec<LineMeasure> {
    /// Crossing time and its variance.
    type Edge = Option<(f64, f64)>;
    let taps = lowpass_taps();
    let half = FIR_TAPS / 2;
    let mut buf = [0.0_f32; WINDOW];
    let edges: Vec<(Edge, Edge)> = linelocs
        .iter()
        .enumerate()
        .map(|(i, &loc)| {
            let base = loc.round() as isize - MARGIN as isize;
            if !(FIRST_HSYNC_LINE..=LAST_HSYNC_LINE).contains(&i)
                || base < half as isize || base as usize + WINDOW + half > luma.len() {
                return (None, None);
            }
            let src = &luma[base as usize - half..base as usize + WINDOW + half];
            for (o, w) in buf.iter_mut().zip(src.windows(FIR_TAPS)) {
                *o = w.iter().zip(&taps).map(|(a, b)| a * b).sum();
            }
            let (f0, r0) = (MARGIN, MARGIN + PULSE as usize);
            let (tip, tip_var) = mean_var(&buf[f0 + 45..r0 - 45]);
            let (front, _) = mean_var(&buf[f0 - 55..f0 - 25]);
            let (back, back_var) = mean_var(&buf[r0 + 30..r0 + 90]);
            // Each edge needs a sane porch on its own side only: copy-protected tapes carry white
            // pulses on the back porch near the end of the field.
            let edge = |porch: f64, porch_var: f64, near: usize, rising: bool| -> Edge {
                if !(MIN_DEPTH..MAX_DEPTH).contains(&(porch - tip)) {
                    return None;
                }
                let (at, slope) = crossing(&buf, 0.5 * (porch + tip), near, rising)?;
                Some((base as f64 + at, 0.5 * (tip_var + porch_var) / (slope * slope)))
            };
            (edge(front, tip_var, f0, false), edge(back, back_var, r0, true))
        })
        .collect();

    let mut widths: Vec<f64> = edges.iter().filter_map(|(f, r)| Some(r.as_ref()?.0 - f.as_ref()?.0)).collect();
    if widths.len() < MIN_MEASURED {
        return linelocs.iter().map(|&pos| LineMeasure { pos, var: f64::INFINITY }).collect();
    }
    let width = median(&mut widths);
    let mut dev: Vec<f64> = widths.iter().map(|w| (w - width).abs()).collect();
    let limit = (5.0 * 1.4826 * median(&mut dev)).max(2.0);

    // Averaging both edges cancels half of their noise; the median width turns a falling edge into
    // a rising one, the reference used by `sync.rs`.
    edges
        .iter()
        .zip(linelocs)
        .map(|(e, &loc)| match *e {
            (Some((fall, v1)), Some((rise, v2))) if (rise - fall - width).abs() <= limit => {
                LineMeasure { pos: 0.5 * (fall + rise + width) + RISE_TO_LINE, var: 0.25 * (v1 + v2) }
            }
            (Some((fall, var)), None) => LineMeasure { pos: fall + width + RISE_TO_LINE, var },
            (None, Some((rise, var))) => LineMeasure { pos: rise + RISE_TO_LINE, var },
            _ => LineMeasure { pos: loc, var: f64::INFINITY },
        })
        .map(|m| LineMeasure { var: m.var.max(0.01), ..m })
        .collect()
}

/// Typical line-to-line scatter of the finite measurements, with a floor.
fn scatter(y: &[Option<f64>]) -> f64 {
    let mut d: Vec<f64> = y.windows(2).filter_map(|w| Some((w[1]? - w[0]?).abs())).collect();
    if d.is_empty() { 1.0 } else { (1.4826 * median(&mut d)).max(0.7) }
}

fn on_grid(meas: &[LineMeasure]) -> Vec<Option<f64>> {
    meas.iter()
        .enumerate()
        .map(|(i, m)| m.var.is_finite().then_some(m.pos - i as f64 * IN_LINE_LEN))
        .collect()
}

/// Drop measurements that fewer than two nearby lines agree with, e.g. a sync lost in a dropout.
/// The two or three lines left after the head switch do support each other.
fn reject_outliers(meas: &mut [LineMeasure]) {
    const RADIUS: usize = 3;
    /// Fastest credible drift, samples per line.
    const MAX_SLOPE: f64 = 5.0;
    let y = on_grid(meas);
    let limit = 4.0 * scatter(&y);
    for (i, m) in meas.iter_mut().enumerate() {
        let Some(v) = y[i] else { continue };
        let near = i.saturating_sub(RADIUS)..(i + RADIUS + 1).min(y.len());
        let agree = near
            .filter(|&k| k != i)
            .filter(|&k| y[k].is_some_and(|o| (o - v).abs() <= limit + MAX_SLOPE * k.abs_diff(i) as f64))
            .count();
        // The head switch can be as late as two lines before the last HSync.
        let needed = if i + 1 >= LAST_HSYNC_LINE { 1 } else { 2 };
        if agree < needed {
            m.var = f64::INFINITY;
        }
    }
}

/// Over a few lines the smoother predicts better than the sync detector; over many it drifts.
fn bridge_long_gaps(meas: &mut [LineMeasure], linelocs: &[f64]) {
    let mut start = FIRST_HSYNC_LINE;
    for i in FIRST_HSYNC_LINE..=LAST_HSYNC_LINE + 1 {
        if i <= LAST_HSYNC_LINE && !meas[i].var.is_finite() {
            continue;
        }
        if i - start >= LONG_GAP {
            for k in start..i {
                meas[k] = LineMeasure { pos: linelocs[k], var: BRIDGE_VAR };
            }
        }
        start = i + 1;
    }
}

/// Line starts without the smoother: unusable lines are interpolated between their neighbours.
fn fill_gaps(linelocs: &mut [f64], meas: &[LineMeasure]) {
    let mut last: Option<usize> = None;
    for (i, m) in meas.iter().enumerate().filter(|(_, m)| m.var.is_finite()) {
        linelocs[i] = m.pos;
        if let Some(p) = last {
            let step = (m.pos - meas[p].pos) / (i - p) as f64;
            for k in p + 1..i {
                linelocs[k] = meas[p].pos + step * (k - p) as f64;
            }
        }
        last = Some(i);
    }
}

/// Process noise from one line to the next (samples^2): tape speed drifts slowly.
const LINE_NOISE: V3 = [0.0, 1e-4, 1e-4];
/// Process noise across a head switch: any position, nearly the same speed.
const STEP_NOISE: V3 = [1e6, 1.0, 1e-3];

type V3 = [f64; 3];
type M3 = [[f64; 3]; 3];

/// Position, line length and its change per line; all relative to the nominal grid.
/// `steps[k]`: the head switch lies between lines k-1 and k, so position restarts there.
fn rts_pass(y: &[f64], var: &[f64], steps: &[bool]) -> Vec<V3> {
    let n = y.len();
    let mut xs: Vec<V3> = Vec::with_capacity(n);
    let mut ps: Vec<M3> = Vec::with_capacity(n);
    let mut xp: Vec<V3> = Vec::with_capacity(n);
    let mut pp: Vec<M3> = Vec::with_capacity(n);
    let first = (0..n).find(|&k| var[k].is_finite()).unwrap_or(0);
    let mut x = [y[first], 0.0, 0.0];
    let mut p: M3 = [[1e4, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, 0.0, 1.0]];
    for k in 0..n {
        if k > 0 {
            // x' = F x, P' = F P F^T + Q with F = [[1,1,.5],[0,1,1],[0,0,1]]
            x = apply_f(&x);
            p = predict_cov(&p, if steps[k] { &STEP_NOISE } else { &LINE_NOISE });
        }
        xp.push(x);
        pp.push(p);
        if var[k].is_finite() {
            let s = p[0][0] + var[k];
            let g = [p[0][0] / s, p[1][0] / s, p[2][0] / s];
            let r = y[k] - x[0];
            for i in 0..3 {
                x[i] += g[i] * r;
            }
            let row = p[0];
            for i in 0..3 {
                for j in 0..3 {
                    p[i][j] -= g[i] * row[j];
                }
            }
        }
        xs.push(x);
        ps.push(p);
    }
    for k in (0..n - 1).rev() {
        // C = P F^T P'^-1
        let pf = mul_ft(&ps[k]);
        let c = mul(&pf, &inverse(&pp[k + 1]));
        let d: V3 = std::array::from_fn(|i| xs[k + 1][i] - xp[k + 1][i]);
        for i in 0..3 {
            xs[k][i] += c[i][0] * d[0] + c[i][1] * d[1] + c[i][2] * d[2];
        }
    }
    xs
}

fn apply_f(x: &V3) -> V3 {
    [x[0] + x[1] + 0.5 * x[2], x[1] + x[2], x[2]]
}

/// P F^T
fn mul_ft(p: &M3) -> M3 {
    std::array::from_fn(|i| apply_f(&p[i]))
}

fn predict_cov(p: &M3, q: &V3) -> M3 {
    let pf = mul_ft(p);
    let cols: M3 = std::array::from_fn(|j| apply_f(&[pf[0][j], pf[1][j], pf[2][j]]));
    std::array::from_fn(|i| std::array::from_fn(|j| cols[j][i] + if i == j { q[i] } else { 0.0 }))
}

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn inverse(m: &M3) -> M3 {
    let c = |a: usize, b: usize, c: usize, d: usize| m[a][b] * m[c][d] - m[a][d] * m[c][b];
    let (c0, c1, c2) = (c(1, 1, 2, 2), -c(1, 0, 2, 2), c(1, 0, 2, 1));
    let inv = 1.0 / (m[0][0] * c0 + m[0][1] * c1 + m[0][2] * c2);
    [
        [c0 * inv, -c(0, 1, 2, 2) * inv, c(0, 1, 1, 2) * inv],
        [c1 * inv, c(0, 0, 2, 2) * inv, -c(0, 0, 1, 2) * inv],
        [c2 * inv, -c(0, 0, 2, 1) * inv, c(0, 0, 1, 1) * inv],
    ]
}

/// Smooth the line grid of one field, down-weighting lines that disagree with it.
fn smooth_lines(meas: &[LineMeasure]) -> SmoothedLines {
    let y: Vec<f64> = meas.iter().enumerate().map(|(i, m)| m.pos - i as f64 * IN_LINE_LEN).collect();
    let base_var: Vec<f64> = meas.iter().map(|m| m.var).collect();
    let steps = head_switches(&on_grid(meas));
    let mut var = base_var.clone();
    let mut x = rts_pass(&y, &var, &steps);
    for _ in 0..3 {
        let mut res: Vec<f64> = (0..y.len())
            .filter(|&k| base_var[k].is_finite())
            .map(|k| (y[k] - x[k][0]).abs())
            .collect();
        if res.len() < 32 {
            break;
        }
        let sigma = (1.4826 * median(&mut res)).max(0.15);
        for k in 0..y.len() {
            let r = (y[k] - x[k][0]).abs() / sigma;
            // Huber weights, then outright rejection.
            var[k] = if r > 5.0 { f64::INFINITY } else { base_var[k].max(sigma * sigma) * (r / 1.5).max(1.0) };
        }
        x = rts_pass(&y, &var, &steps);
    }
    SmoothedLines {
        pos: x.iter().enumerate().map(|(i, v)| v[0] + i as f64 * IN_LINE_LEN).collect(),
        len: x.iter().map(|v| v[1] + IN_LINE_LEN).collect(),
    }
}

/// The other head takes over a few lines before the next VSync, with a timing step the smoother
/// must not bridge. Flags the first line after each step near the end of the field.
fn head_switches(y: &[Option<f64>]) -> Vec<bool> {
    const SEARCH: usize = 30;
    const SIDE: usize = 4;
    let mut steps = vec![false; y.len()];
    let lines: Vec<(usize, f64)> = y.iter().enumerate().filter_map(|(k, v)| Some((k, (*v)?))).collect();
    if lines.len() < SEARCH + SIDE {
        return steps;
    }
    let limit = (6.0 * scatter(y)).max(6.0);
    let level = |l: &[(usize, f64)]| median(&mut l.iter().map(|v| v.1).collect::<Vec<_>>());
    for n in lines.len() - SEARCH..=lines.len() - 2 {
        let step = level(&lines[n..(n + SIDE).min(lines.len())]) - level(&lines[n - SIDE..n]);
        // A slope moves the levels too, but not two successive lines.
        let jump = lines[n].1 - lines[n - 1].1;
        steps[lines[n].0] = jump.abs() > limit && step * jump > 0.0 && step.abs() > 0.5 * jump.abs();
    }
    steps
}

/// Refine the line grid of one field in place. Returns the per-line speed when smoothing is on.
pub fn refine_field(linelocs: &mut Vec<f64>, luma: &[f32], opts: &EnhanceOpts) -> Option<Vec<f64>> {
    if !opts.hsync_local && !opts.tbc_smooth {
        return None;
    }
    let mut meas = if opts.hsync_local {
        measure_hsync(linelocs, luma)
    } else {
        let measured = FIRST_HSYNC_LINE..=LAST_HSYNC_LINE;
        linelocs
            .iter()
            .enumerate()
            .map(|(i, &pos)| LineMeasure { pos, var: if measured.contains(&i) { 1.0 } else { f64::INFINITY } })
            .collect()
    };
    reject_outliers(&mut meas);
    if meas.iter().filter(|m| m.var.is_finite()).count() < MIN_MEASURED {
        return None;
    }
    if !opts.tbc_smooth {
        fill_gaps(linelocs, &meas);
        return None;
    }
    bridge_long_gaps(&mut meas, linelocs);
    let s = smooth_lines(&meas);
    *linelocs = s.pos;
    Some(s.len)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 323 lines drifting slowly, with deterministic +-0.5 sample measurement noise.
    fn truth(i: usize) -> f64 {
        1000.0 + i as f64 * IN_LINE_LEN + 20.0 * (i as f64 / 60.0).sin()
    }

    fn measured() -> Vec<LineMeasure> {
        (0..323)
            .map(|i| {
                let noise = ((i * 7919 % 101) as f64 / 100.0) - 0.5;
                let var = if (FIRST_HSYNC_LINE..=LAST_HSYNC_LINE).contains(&i) { 0.1 } else { f64::INFINITY };
                LineMeasure { pos: truth(i) + noise, var }
            })
            .collect()
    }

    #[test]
    fn sync_lost_in_a_dropout_does_not_move_its_line() {
        let mut m = measured();
        m[100].pos += 60.0;
        m[101].pos -= 35.0;
        reject_outliers(&mut m);
        let s = smooth_lines(&m);
        for i in 20..300 {
            assert!((s.pos[i] - truth(i)).abs() < 0.5, "line {i}: {}", s.pos[i] - truth(i));
        }
    }

    #[test]
    fn unmeasurable_sync_keeps_the_detected_grid() {
        // 2565-sample lines without any sync pulse, then with the lower two thirds missing.
        let grid: Vec<f64> = (0..323).map(|i| 5000.0 + i as f64 * 2565.0).collect();
        let opts = EnhanceOpts { hsync_local: true, tbc_smooth: true, ..Default::default() };
        let mut lines = grid.clone();
        assert!(refine_field(&mut lines, &vec![4.1e6; 900_000], &opts).is_none());
        assert_eq!(lines, grid);

        let mut m: Vec<LineMeasure> = grid
            .iter()
            .enumerate()
            .map(|(i, &pos)| LineMeasure { pos, var: if (7..=100).contains(&i) { 0.1 } else { f64::INFINITY } })
            .collect();
        bridge_long_gaps(&mut m, &grid);
        let s = smooth_lines(&m);
        assert!((7..=312).all(|i| (s.pos[i] - grid[i]).abs() < 1.0));
    }

    #[test]
    fn head_switch_two_lines_before_the_end_is_kept() {
        let mut m = measured();
        for l in &mut m[311..] {
            l.pos += 200.0;
        }
        reject_outliers(&mut m);
        let s = smooth_lines(&m);
        assert!((s.pos[310] - truth(310)).abs() < 1.0);
        assert!((s.pos[311] - truth(311) - 200.0).abs() < 1.5);
        assert!((s.pos[312] - truth(312) - 200.0).abs() < 1.5);
    }
}
