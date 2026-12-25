mod fft;
mod demod;
mod enhance;
mod filters;
mod fm_enhance;
mod input;
mod output;
mod secam_chroma;
mod sync;
mod tbc;
mod timebase;

use crate::demod::{demod_block, DemodFilters, DemodScratch, BLOCK_CUT, BLOCK_LEN, BLOCK_STRIDE};
use crate::enhance::EnhanceOpts;
use crate::filters::build_sinc_lut;
use crate::input::StreamingRfReader;
use crate::output::{DecodedField, TbcWriter};
use crate::secam_chroma::{
    playback_equalise, secam_chroma_pass1, secam_chroma_pass2, SecamChromaFilters, SecamParityFlywheel, SecamScratch,
};
use crate::sync::{analyze_field_sync, FieldSync, FieldSyncOutcome, SyncState};
use crate::tbc::{
    compute_sync_conf, compute_tbc_coords_and_wow, compute_vits_metrics, detect_dropouts,
    detect_dropouts_local, resample_luma_and_chroma, Dropouts, TbcScratch, FIELD_SAMPLES,
};
use crate::timebase::refine_field;
use rayon::prelude::*;
use std::cell::RefCell;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

thread_local! {
    static DEMOD_SCRATCH: RefCell<Option<DemodScratch>> = const { RefCell::new(None) };
    static TBC_SCRATCH: RefCell<Option<TbcScratch>> = const { RefCell::new(None) };
    static SECAM_SCRATCH: RefCell<Option<SecamScratch>> = const { RefCell::new(None) };
}
const FIELD_WINDOW_LEN: usize = 33 * 32768; // 1_081_344 samples (matches lddecode)
const FIELD_WINDOW_BLOCKS: usize = (FIELD_WINDOW_LEN + BLOCK_STRIDE - 1) / BLOCK_STRIDE; // 36 blocks
const BATCH_BLOCKS: usize = 1024; // ~31.5M samples (~40 fields / 20 frames per parallel batch)
const SAMPLES_PER_FRAME_APPROX: u64 = 1_600_000; // 40 MHz / 25 fps

struct CliArgs {
    infile: PathBuf,
    outfile: PathBuf,
    threads: usize,
    start_fileloc: u64,
    max_frames: Option<usize>,
    enable_dod: bool,
    enhance: EnhanceOpts,
}

fn parse_args() -> Result<CliArgs, (i32, String)> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let mut start_frame: u64 = 0;
    let mut start_fileloc: Option<u64> = None;
    let mut max_frames: Option<usize> = None;
    let mut enable_dod = true;
    let mut enhance = EnhanceOpts::default();
    let mut positional: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-h" | "--help" => {
                return Err((
                    0,
                    "Usage: vhs-decoder-rs [OPTIONS] <infile> <outfile>\n\
                     Optimized Rust VHS SECAM 40 MSPS decoder.\n\n\
                     Options:\n\
                       --tape_format, --tf <FMT>     Tape format (VHS)\n\
                       --system <SYS>                Video system (SECAM)\n\
                       -f, --frequency <MHZ>         RF sample rate in MHz (40)\n\
                       -t, --threads <N>             Worker threads (default: all cores)\n\
                       -s, --start <FRAME>           Start frame offset\n\
                       --start_fileloc <SAMPLE>      Start sample offset\n\
                       -l, --length <FRAMES>         Max frames to decode\n\
                       --noDOD                       Disable dropout detection\n\
                       --overwrite                   Overwrite existing outputs\n\n\
                     Quality upgrades beyond vhs-decode (all off by default):\n\
                       --enhance                     All of the following except --nlde\n\
                       --fm_declick                  Remove luma FM clicks before de-emphasis\n\
                       --fm_track                    Carrier-tracking narrowband FM demod in RF fades\n\
                       --nlde                        Non-linear de-emphasis (less grain, softer)\n\
                       --hsync_local                 Time HSync against each line's own levels\n\
                       --tbc_smooth                  Kalman/RTS smoothing of line timing and wow\n\
                       --dod_local                   Rolling-baseline + FM dropout detection\n\
                       --secam_deck_bell             Undo the VCR's colour record equaliser (halos, noise)\n\
                       --secam_narrow                Colour-under band from 775 kHz instead of 550 kHz\n"
                        .to_string(),
                ));
            }
            "--tape_format" | "--tf" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--tape_format requires a value".to_string()))?;
                if !v.eq_ignore_ascii_case("VHS") {
                    return Err((2, format!("unsupported tape_format '{}' (only VHS)", v)));
                }
            }
            "--system" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--system requires a value".to_string()))?;
                if !v.eq_ignore_ascii_case("SECAM") {
                    return Err((2, format!("unsupported system '{}' (only SECAM)", v)));
                }
            }
            "-f" | "--frequency" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--frequency requires a value".to_string()))?;
                let freq: f64 = v
                    .parse()
                    .map_err(|_| (2, format!("invalid frequency '{}'", v)))?;
                if (freq - 40.0).abs() > 1e-3 {
                    return Err((2, format!("unsupported frequency {} MHz (only 40)", freq)));
                }
            }
            "-t" | "--threads" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--threads requires a value".to_string()))?;
                threads = v
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or((2, format!("invalid threads '{}'", v)))?;
            }
            "-s" | "--start" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--start requires a value".to_string()))?;
                start_frame = v
                    .parse()
                    .map_err(|_| (2, format!("invalid start frame '{}'", v)))?;
            }
            "--start_fileloc" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--start_fileloc requires a value".to_string()))?;
                start_fileloc = Some(
                    v.parse()
                        .map_err(|_| (2, format!("invalid start_fileloc '{}'", v)))?,
                );
            }
            "-l" | "--length" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or((2, "--length requires a value".to_string()))?;
                max_frames = Some(
                    v.parse()
                        .map_err(|_| (2, format!("invalid length '{}'", v)))?,
                );
            }
            "--noDOD" => {
                enable_dod = false;
            }
            "--overwrite" => {}
            flag if enhance.set(flag) => {}
            other if other.starts_with('-') => {
                return Err((2, format!("unrecognized argument '{}'", other)));
            }
            _ => positional.push(a.clone()),
        }
        i += 1;
    }

    if positional.len() != 2 {
        return Err((
            2,
            "expected positional arguments: <infile> <outfile>".to_string(),
        ));
    }

    Ok(CliArgs {
        infile: PathBuf::from(&positional[0]),
        outfile: PathBuf::from(&positional[1]),
        threads,
        start_fileloc: start_fileloc.unwrap_or(start_frame * SAMPLES_PER_FRAME_APPROX),
        max_frames,
        enable_dod,
        enhance,
    })
}

struct DemodWindow {
    /// Block index corresponding to index 0 in the 4 slabs.
    first_block: usize,
    /// Number of valid blocks currently stored in the 4 slabs.
    num_blocks: usize,
    demod: Vec<f32>,
    demod_05: Vec<f32>,
    chroma: Vec<f32>,
    envelope: Vec<f32>,
}

impl DemodWindow {
    fn new(max_blocks: usize) -> Self {
        let cap = max_blocks * BLOCK_STRIDE;
        Self {
            first_block: 0,
            num_blocks: 0,
            demod: Vec::with_capacity(cap),
            demod_05: Vec::with_capacity(cap),
            chroma: Vec::with_capacity(cap),
            envelope: Vec::with_capacity(cap),
        }
    }

    fn shift_to_block(&mut self, keep_from_block: usize) {
        if keep_from_block <= self.first_block {
            return;
        }
        let drop_blocks = (keep_from_block - self.first_block).min(self.num_blocks);
        if drop_blocks == 0 {
            return;
        }
        let drop_samples = drop_blocks * BLOCK_STRIDE;
        let remain_samples = (self.num_blocks - drop_blocks) * BLOCK_STRIDE;
        if remain_samples > 0 {
            self.demod.copy_within(drop_samples..drop_samples + remain_samples, 0);
            self.demod_05
                .copy_within(drop_samples..drop_samples + remain_samples, 0);
            self.chroma
                .copy_within(drop_samples..drop_samples + remain_samples, 0);
            self.envelope
                .copy_within(drop_samples..drop_samples + remain_samples, 0);
        }
        self.demod.truncate(remain_samples);
        self.demod_05.truncate(remain_samples);
        self.chroma.truncate(remain_samples);
        self.envelope.truncate(remain_samples);
        self.first_block += drop_blocks;
        self.num_blocks -= drop_blocks;
    }

    fn append_blocks(
        &mut self,
        raw_buf: &[i16],
        n_new_blocks: usize,
        filters: &DemodFilters,
        enable_dod: bool,
    ) {
        if n_new_blocks == 0 {
            return;
        }
        let old_len = self.num_blocks * BLOCK_STRIDE;
        let add_len = n_new_blocks * BLOCK_STRIDE;
        let new_len = old_len + add_len;

        self.demod.resize(new_len, 0.0);
        self.demod_05.resize(new_len, 0.0);
        self.chroma.resize(new_len, 0.0);
        self.envelope.resize(new_len, 0.0);

        let d_dst = &mut self.demod[old_len..new_len];
        let d05_dst = &mut self.demod_05[old_len..new_len];
        let c_dst = &mut self.chroma[old_len..new_len];
        let e_dst = &mut self.envelope[old_len..new_len];

        // Parallel block demodulation reusing persistent thread-local DemodScratch
        d_dst
            .par_chunks_exact_mut(BLOCK_STRIDE)
            .zip(d05_dst.par_chunks_exact_mut(BLOCK_STRIDE))
            .zip(c_dst.par_chunks_exact_mut(BLOCK_STRIDE))
            .zip(e_dst.par_chunks_exact_mut(BLOCK_STRIDE))
            .enumerate()
            .for_each(|(b, (((od, od05), oc), oe))| {
                DEMOD_SCRATCH.with(|cell| {
                    let mut opt = cell.borrow_mut();
                    let scratch = opt.get_or_insert_with(|| DemodScratch::new(filters));
                    let raw_off = b * BLOCK_STRIDE;
                    demod_block(
                        &raw_buf[raw_off..raw_off + BLOCK_LEN],
                        filters,
                        scratch,
                        enable_dod,
                        od,
                        od05,
                        oc,
                        oe,
                    );
                });
            });

        self.num_blocks += n_new_blocks;
    }

    #[inline]
    fn block_slice_range(&self, start_block: usize, len: usize) -> Option<(usize, usize)> {
        if start_block < self.first_block {
            return None;
        }
        let off = (start_block - self.first_block) * BLOCK_STRIDE;
        let total = self.num_blocks * BLOCK_STRIDE;
        if off + len <= total {
            Some((off, off + len))
        } else {
            None
        }
    }
}

struct PendingField {
    sync: FieldSync,
    win_start: usize,
    win_end: usize,
}

struct Pass1FieldData {
    sync: FieldSync,
    luma_u16: Vec<u16>,
    chroma_f32: Vec<f32>,
    line_amps: Vec<(f64, f64)>,
    fit: Option<(bool, f64)>,
    dropouts: Dropouts,
    sync_conf: i32,
    vits: crate::tbc::VitsMetrics,
}

fn run(cli: CliArgs) -> Result<(), String> {
    let t_total = Instant::now();

    rayon::ThreadPoolBuilder::new()
        .num_threads(cli.threads)
        .build_global()
        .map_err(|e| format!("failed to build rayon threadpool: {}", e))?;

    // Initialize filters and sinc LUT in parallel
    let t_init = Instant::now();
    let ((demod_filters, secam_filters), sinc_lut) = rayon::join(
        || {
            rayon::join(
                || DemodFilters::new_secam_vhs_40mhz(cli.enhance),
                || SecamChromaFilters::new(cli.enhance),
            )
        },
        build_sinc_lut,
    );
    let init_ms = t_init.elapsed().as_secs_f64() * 1000.0;

    let mut reader = StreamingRfReader::open(&cli.infile, cli.start_fileloc)?;
    let writer = TbcWriter::create(&cli.outfile)?;
    let max_fields = cli.max_frames.map(|f| f * 2);

    // Background writer thread so disk I/O overlaps 100% with DSP
    let (write_tx, write_rx) = mpsc::sync_channel::<Vec<DecodedField>>(4);
    let writer_handle = thread::Builder::new()
        .name("tbc-writer".to_string())
        .spawn(move || -> Result<usize, String> {
            let mut w = writer;
            for batch in write_rx {
                for df in batch {
                    if let Some(limit) = max_fields {
                        if w.fields_written() >= limit {
                            return w.finish();
                        }
                    }
                    w.push_field(df)?;
                }
            }
            w.finish()
        })
        .map_err(|e| format!("failed to spawn writer thread: {}", e))?;

    let mut win = DemodWindow::new(BATCH_BLOCKS + FIELD_WINDOW_BLOCKS + 8);
    let mut sync_state = SyncState::new();
    let mut sync_filter_buf: Vec<f32> = Vec::with_capacity(FIELD_WINDOW_LEN);
    let mut flywheel = SecamParityFlywheel::new();

    let raw_overlap = BLOCK_LEN - BLOCK_STRIDE; // 2048
    let mut raw_buf: Vec<i16> = vec![0; raw_overlap + BATCH_BLOCKS * BLOCK_STRIDE];
    let mut raw_valid: usize = 0;
    let mut eof = false;

    let mut start: usize = 0;
    let mut fields_dispatched: usize = 0;
    let mut first_field_seen = false;
    let mut prev_p2: Option<(Vec<Pass1FieldData>, Vec<Option<bool>>)> = None;
    let mut t_read_s = 0.0_f64;
    let mut t_demod_s = 0.0_f64;
    let mut t_sync_p2_s = 0.0_f64;
    let mut t_tbc_p1_s = 0.0_f64;
    let mut t_write_s = 0.0_f64;
    let t_decode = Instant::now();

    let run_chroma_p2 = |pass1: Vec<Pass1FieldData>, parities: Vec<Option<bool>>| -> Vec<DecodedField> {
        pass1
            .into_par_iter()
            .zip(parities.into_par_iter())
            .with_max_len(1)
            .map(|(p1, dr_on_even)| {
                SECAM_SCRATCH.with(|secam_cell| {
                    let mut secam_opt = secam_cell.borrow_mut();
                    let secam_s =
                        secam_opt.get_or_insert_with(|| SecamScratch::new(&secam_filters));
                    let mut chroma_u16 = vec![0u16; FIELD_SAMPLES];
                    secam_chroma_pass2(
                        &p1.chroma_f32,
                        &p1.line_amps,
                        dr_on_even,
                        &secam_filters,
                        secam_s,
                        &mut chroma_u16,
                    );
                    DecodedField {
                        readloc: p1.sync.readloc,
                        detected_first_field: p1.sync.is_first_field,
                        sync_conf: p1.sync_conf,
                        luma_u16: p1.luma_u16,
                        chroma_u16,
                        dropouts: p1.dropouts,
                        vits: p1.vits,
                    }
                })
            })
            .collect()
    };
    loop {
        if let Some(limit) = max_fields {
            if fields_dispatched >= limit {
                break;
            }
        }

        // 1. Read & demodulate next batch of blocks if not at EOF
        if !eof {
            // Read enough raw samples to fill BATCH_BLOCKS new blocks
            let want = raw_buf.len() - raw_valid;
            let t_r = Instant::now();
            let got = reader.read_samples(&mut raw_buf[raw_valid..raw_valid + want])?;
            t_read_s += t_r.elapsed().as_secs_f64();
            raw_valid += got;
            if got < want {
                eof = true;
            }

            let n_new_blocks = if raw_valid >= BLOCK_LEN {
                (raw_valid - raw_overlap) / BLOCK_STRIDE
            } else {
                0
            };

            if n_new_blocks > 0 {
                let t0 = Instant::now();
                win.append_blocks(&raw_buf, n_new_blocks, &demod_filters, cli.enable_dod);
                t_demod_s += t0.elapsed().as_secs_f64();

                // Retain trailing samples for next batch's overlap
                let consumed = n_new_blocks * BLOCK_STRIDE;
                let leftover = raw_valid - consumed;
                raw_buf.copy_within(consumed..raw_valid, 0);
                raw_valid = leftover;
            }
        }

        // 2. Overlap sequential sync of Batch N with parallel chroma_p2 of Batch N-1!
        let t0 = Instant::now();
        let remaining_field_budget = max_fields
            .map(|limit| limit.saturating_sub(fields_dispatched) + 4)
            .unwrap_or(usize::MAX);
        let start_fileloc_usize = cli.start_fileloc as usize;
        let prev_job = prev_p2.take();

        let (pending, prev_decoded) = rayon::join(
            || {
                let mut pending: Vec<PendingField> = Vec::with_capacity(48);
                while pending.len() < remaining_field_budget {
                    let readloc = start.saturating_sub(BLOCK_CUT);
                    let block_align = (readloc / BLOCK_LEN) * BLOCK_LEN;
                    let start_block = block_align / BLOCK_STRIDE;
                    let startloc = start_block * BLOCK_STRIDE;

            // If sync skipped ahead past our buffered window, break and let reader catch up
            if start_block >= win.first_block + win.num_blocks {
                break;
            }
            // If start_block somehow jumped behind window, clamp
            let Some((w0, w1)) = win.block_slice_range(start_block, FIELD_WINDOW_LEN) else {
                // Not enough samples left in buffer for a full 33*32768 field window
                if eof {
                    // Check if enough for at least one field (~850k samples) at tail of file
                    let off = (start_block.saturating_sub(win.first_block)) * BLOCK_STRIDE;
                    let avail = (win.num_blocks * BLOCK_STRIDE).saturating_sub(off);
                    if avail >= 860_000 {
                        let w0 = off;
                        let w1 = off + avail;
                        let file_readloc = start_fileloc_usize + startloc;
                        match analyze_field_sync(
                            &win.demod_05[w0..w1],
                            file_readloc,
                            &mut sync_state,
                            &mut sync_filter_buf,
                        ) {
                            FieldSyncOutcome::Valid(fs) => {
                                let next_off = fs.nextfieldoffset;
                                pending.push(PendingField {
                                    sync: fs,
                                    win_start: w0,
                                    win_end: w1,
                                });
                                start = (start + next_off).saturating_sub(readloc - startloc);
                                continue;
                            }
                            FieldSyncOutcome::Skip(sk) => {
                                start += sk;
                                continue;
                            }
                        }
                    }
                }
                break;
            };

            let file_readloc = start_fileloc_usize + startloc;
            match analyze_field_sync(
                &win.demod_05[w0..w1],
                file_readloc,
                &mut sync_state,
                &mut sync_filter_buf,
            ) {
                FieldSyncOutcome::Valid(fs) => {
                    let next_off = fs.nextfieldoffset;
                    pending.push(PendingField {
                        sync: fs,
                        win_start: w0,
                        win_end: w1,
                    });
                    start = (start + next_off).saturating_sub(readloc - startloc);
                }
                FieldSyncOutcome::Skip(sk) => {
                    start += sk;
                }
            }
                }
                pending
            },
            || prev_job.map(|(p1, par)| run_chroma_p2(p1, par)),
        );
        t_sync_p2_s += t0.elapsed().as_secs_f64();

        if let Some(decoded_fields) = prev_decoded {
            let t_w = Instant::now();
            let _ = write_tx.send(decoded_fields);
            t_write_s += t_w.elapsed().as_secs_f64();
        }
        if pending.is_empty() {
            if eof {
                break;
            }
            // Advance window if `start` skipped ahead of current window
            let next_readloc = start.saturating_sub(BLOCK_CUT);
            let next_start_block = ((next_readloc / BLOCK_LEN) * BLOCK_LEN) / BLOCK_STRIDE;
            if next_start_block > win.first_block {
                win.shift_to_block(next_start_block);
            }
            continue;
        }

        // 3. Parallel TBC resampling + DOD + vitsMetrics + SECAM Chroma Pass 1
        let t0 = Instant::now();
        let enable_dod = cli.enable_dod;
        let pass1_results: Vec<Pass1FieldData> = pending
            .into_par_iter()
            .with_max_len(1)
            .map(|mut pf| {
                TBC_SCRATCH.with(|tbc_cell| {
                    SECAM_SCRATCH.with(|secam_cell| {
                        let mut tbc_opt = tbc_cell.borrow_mut();
                        let tbc_s = tbc_opt.get_or_insert_with(TbcScratch::new);
                        let mut secam_opt = secam_cell.borrow_mut();
                        let secam_s =
                            secam_opt.get_or_insert_with(|| SecamScratch::new(&secam_filters));

                        let w0 = pf.win_start;
                        let w1 = pf.win_end;
                        let demod_slice = &win.demod[w0..w1];
                        let chroma_slice = &win.chroma[w0..w1];
                        let env_slice = &win.envelope[w0..w1];

                        // Judged on the measured grid: smoothing hides the evidence.
                        let sync_conf = compute_sync_conf(
                            &pf.sync.linelocs,
                            pf.sync.lineoffset,
                            pf.sync.linecount,
                        );

                        let line_len =
                            refine_field(&mut pf.sync.linelocs, demod_slice, &cli.enhance);
                        compute_tbc_coords_and_wow(
                            &pf.sync.linelocs,
                            line_len.as_deref(),
                            pf.sync.lineoffset,
                            tbc_s,
                        );

                        let mut luma_u16 = vec![0u16; FIELD_SAMPLES];
                        let mut chroma_f32 = vec![0.0_f32; FIELD_SAMPLES];
                        resample_luma_and_chroma(
                            demod_slice,
                            chroma_slice,
                            pf.sync.lineoffset,
                            &sinc_lut,
                            tbc_s,
                            &mut luma_u16,
                            &mut chroma_f32,
                        );

                        let dropouts = if enable_dod {
                            let detect = if cli.enhance.dod_local {
                                detect_dropouts_local
                            } else {
                                detect_dropouts
                            };
                            detect(
                                env_slice,
                                &pf.sync.linelocs,
                                pf.sync.lineoffset,
                                pf.sync.linecount,
                            )
                        } else {
                            Dropouts {
                                field_line: Vec::new(),
                                startx: Vec::new(),
                                endx: Vec::new(),
                            }
                        };

                        let vits = compute_vits_metrics(&luma_u16);
                        playback_equalise(&mut chroma_f32, &secam_filters, secam_s);
                        let p1 = secam_chroma_pass1(&chroma_f32, &secam_filters, secam_s);

                        Pass1FieldData {
                            sync: pf.sync,
                            luma_u16,
                            chroma_f32,
                            line_amps: p1.line_amps,
                            fit: p1.fit,
                            dropouts,
                            sync_conf,
                            vits,
                        }
                    })
                })
            })
            .collect();
        t_tbc_p1_s += t0.elapsed().as_secs_f64();

        // 4. Sequential SECAM parity flywheel update (<1 us)
        let parities: Vec<Option<bool>> = pass1_results
            .iter()
            .map(|p| flywheel.resolve(p.sync.readloc, p.fit))
            .collect();

        // Track approximate written count for `-l` early exit
        for p in &pass1_results {
            if !first_field_seen {
                if p.sync.is_first_field {
                    first_field_seen = true;
                    fields_dispatched += 1;
                }
            } else {
                fields_dispatched += 1;
            }
        }

        // Queue Pass 2 to run overlapped with next batch's sync!
        prev_p2 = Some((pass1_results, parities));

        // 6. Evict consumed demod blocks, keeping overlap needed for next `start`
        let next_readloc = start.saturating_sub(BLOCK_CUT);
        let next_start_block = ((next_readloc / BLOCK_LEN) * BLOCK_LEN) / BLOCK_STRIDE;
        win.shift_to_block(next_start_block);
    }

    // Flush final queued Pass 2 batch
    if let Some((p1, par)) = prev_p2.take() {
        let t0 = Instant::now();
        let decoded_fields = run_chroma_p2(p1, par);
        t_sync_p2_s += t0.elapsed().as_secs_f64();
        let t_w = Instant::now();
        let _ = write_tx.send(decoded_fields);
        t_write_s += t_w.elapsed().as_secs_f64();
    }

    drop(write_tx);
    let t0 = Instant::now();
    let fields_written = writer_handle
        .join()
        .map_err(|_| "writer thread panicked".to_string())??;
    t_write_s += t0.elapsed().as_secs_f64();
    if fields_written == 0 {
        return Err("no decodable video fields found".to_string());
    }

    let decode_s = t_decode.elapsed().as_secs_f64();
    let total_s = t_total.elapsed().as_secs_f64();
    let frames = fields_written as f64 / 2.0;
    let fps = frames / decode_s.max(1e-6);

    eprintln!(
        "Decoded {} fields ({:.1} frames) in {:.2}s ({:.1} FPS, init {:.0}ms) \
         [read {:.2}s | demod {:.2}s | tbc+p1 {:.2}s | sync||p2 {:.2}s | write {:.2}s]",
        fields_written,
        frames,
        total_s,
        fps,
        init_ms,
        t_read_s,
        t_demod_s,
        t_tbc_p1_s,
        t_sync_p2_s,
        t_write_s,
    );

    Ok(())
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err((code, msg)) => {
            if code == 0 {
                print!("{}", msg);
                return ExitCode::SUCCESS;
            }
            eprintln!("error: {}", msg);
            return ExitCode::from(code as u8);
        }
    };

    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("decode error: {}", e);
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod bench_tests {
    use super::*;

    #[test]
    #[ignore]
    fn profile_hotspots() {
        let path = PathBuf::from("../secam_recorder/test_data/chunks/tf1_1986-c00/rf.flac");
        if !path.exists() {
            return;
        }
        let mut reader = StreamingRfReader::open(&path, 0).unwrap();
        let n_blocks = 200;
        let mut raw = vec![0i16; (BLOCK_LEN - BLOCK_STRIDE) + n_blocks * BLOCK_STRIDE];
        let got = reader.read_samples(&mut raw).unwrap();
        assert!(got == raw.len());

        let df = DemodFilters::new_secam_vhs_40mhz(EnhanceOpts::default());
        let sf = SecamChromaFilters::new(EnhanceOpts::default());
        let lut = build_sinc_lut();

        let mut ds = DemodScratch::new(&df);
        let mut od = vec![0.0_f32; n_blocks * BLOCK_STRIDE];
        let mut od05 = vec![0.0_f32; n_blocks * BLOCK_STRIDE];
        let mut oc = vec![0.0_f32; n_blocks * BLOCK_STRIDE];
        let mut oe = vec![0.0_f32; n_blocks * BLOCK_STRIDE];

        let t0 = Instant::now();
        for b in 0..n_blocks {
            let ro = b * BLOCK_STRIDE;
            let oo = b * BLOCK_STRIDE;
            demod_block(
                &raw[ro..ro + BLOCK_LEN],
                &df,
                &mut ds,
                true,
                &mut od[oo..oo + BLOCK_STRIDE],
                &mut od05[oo..oo + BLOCK_STRIDE],
                &mut oc[oo..oo + BLOCK_STRIDE],
                &mut oe[oo..oo + BLOCK_STRIDE],
            );
        }
        let dt_dod = t0.elapsed().as_secs_f64() * 1e6 / n_blocks as f64;

        let t0 = Instant::now();
        for b in 0..n_blocks {
            let ro = b * BLOCK_STRIDE;
            let oo = b * BLOCK_STRIDE;
            demod_block(
                &raw[ro..ro + BLOCK_LEN],
                &df,
                &mut ds,
                false,
                &mut od[oo..oo + BLOCK_STRIDE],
                &mut od05[oo..oo + BLOCK_STRIDE],
                &mut oc[oo..oo + BLOCK_STRIDE],
                &mut oe[oo..oo + BLOCK_STRIDE],
            );
        }
        let dt_nodod = t0.elapsed().as_secs_f64() * 1e6 / n_blocks as f64;
        eprintln!("demod_block: with DOD = {:.1} us/blk, no DOD = {:.1} us/blk (DOD env cost = {:.1} us/blk)", dt_dod, dt_nodod, dt_dod - dt_nodod);

        // Sync + TBC + Chroma timing on 1 real field
        let mut ss = SyncState::new();
        let mut sfb = Vec::new();
        let off0 = 368_640;
        let fs = match analyze_field_sync(&od05[off0..off0 + FIELD_WINDOW_LEN], off0, &mut ss, &mut sfb) {
            FieldSyncOutcome::Valid(v) => v,
            _ => panic!("no sync"),
        };
        let mut ts = TbcScratch::new();
        let mut scs = SecamScratch::new(&sf);
        let mut luma = vec![0u16; FIELD_SAMPLES];
        let mut chroma = vec![0.0_f32; FIELD_SAMPLES];
        let mut chroma_u16 = vec![0u16; FIELD_SAMPLES];

        let iters = 10;
        let t0 = Instant::now();
        for _ in 0..iters {
            compute_tbc_coords_and_wow(&fs.linelocs, None, fs.lineoffset, &mut ts);
            resample_luma_and_chroma(&od[off0..off0 + FIELD_WINDOW_LEN], &oc[off0..off0 + FIELD_WINDOW_LEN], fs.lineoffset, &lut, &ts, &mut luma, &mut chroma);
        }
        let dt_tbc = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t0 = Instant::now();
        for _ in 0..iters {
            let _ = detect_dropouts(&oe[off0..off0 + FIELD_WINDOW_LEN], &fs.linelocs, fs.lineoffset, fs.linecount);
        }
        let dt_dod_field = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        let t0 = Instant::now();
        let mut p1 = None;
        for _ in 0..iters {
            p1 = Some(secam_chroma_pass1(&chroma, &sf, &mut scs));
        }
        let dt_p1 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let p1 = p1.unwrap();

        let t0 = Instant::now();
        for _ in 0..iters {
            secam_chroma_pass2(&chroma, &p1.line_amps, Some(true), &sf, &mut scs, &mut chroma_u16);
        }
        let dt_p2 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        eprintln!("1-core per field: TBC={:.2}ms | DOD={:.2}ms | Pass1={:.2}ms | Pass2={:.2}ms", dt_tbc, dt_dod_field, dt_p1, dt_p2);
    }
}
