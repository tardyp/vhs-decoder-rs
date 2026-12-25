use std::fs::File;
use std::io::{BufReader, Cursor, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

pub enum RawFormat {
    S16Le,
    U16Le,
    U8,
    S8,
}

enum InputKind {
    Flac,
    Raw(RawFormat),
}

fn detect_input_kind(path: &Path) -> InputKind {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "flac" | "ldf" => InputKind::Flac,
        "u8" | "r8" => InputKind::Raw(RawFormat::U8),
        "s8" => InputKind::Raw(RawFormat::S8),
        "u16" | "r16" => InputKind::Raw(RawFormat::U16Le),
        "s16" | "raw" | "lds" => InputKind::Raw(RawFormat::S16Le),
        _ => {
            if let Ok(mut f) = File::open(path) {
                let mut magic = [0u8; 4];
                if f.read_exact(&mut magic).is_ok() && &magic == b"fLaC" {
                    return InputKind::Flac;
                }
            }
            InputKind::Raw(RawFormat::S16Le)
        }
    }
}

/// Overlapped streaming RF reader that decodes FLAC (8-bit or 16-bit, parallel multi-threaded!)
/// or raw RF files on background threads into large `i16` slabs.
pub struct StreamingRfReader {
    rx: Option<Receiver<Result<Vec<i16>, String>>>,
    handle: Option<JoinHandle<()>>,
    current: Vec<i16>,
    pos: usize,
    eof: bool,
}

impl StreamingRfReader {
    pub fn open(path: &Path, skip_samples: u64) -> Result<Self, String> {
        File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
        let path_buf = PathBuf::from(path);
        let (tx, rx) = mpsc::sync_channel::<Result<Vec<i16>, String>>(6);

        let handle = thread::Builder::new()
            .name("rf-reader".to_string())
            .spawn(move || {
                let res = match detect_input_kind(&path_buf) {
                    InputKind::Flac => produce_flac(&path_buf, skip_samples, &tx),
                    InputKind::Raw(fmt) => produce_raw(&path_buf, fmt, skip_samples, &tx),
                };
                if let Err(e) = res {
                    let _ = tx.send(Err(e));
                }
            })
            .map_err(|e| format!("failed to spawn reader thread: {}", e))?;

        Ok(Self {
            rx: Some(rx),
            handle: Some(handle),
            current: Vec::new(),
            pos: 0,
            eof: false,
        })
    }

    /// Fill `dst` with up to `dst.len()` samples. Returns number of samples read (0 on EOF).
    pub fn read_samples(&mut self, dst: &mut [i16]) -> Result<usize, String> {
        let mut written = 0;
        while written < dst.len() {
            if self.pos < self.current.len() {
                let avail = self.current.len() - self.pos;
                let take = avail.min(dst.len() - written);
                dst[written..written + take]
                    .copy_from_slice(&self.current[self.pos..self.pos + take]);
                self.pos += take;
                written += take;
            } else if self.eof {
                break;
            } else {
                match self.rx.as_ref().unwrap().recv() {
                    Ok(Ok(buf)) => {
                        if buf.is_empty() {
                            self.eof = true;
                            break;
                        }
                        self.current = buf;
                        self.pos = 0;
                    }
                    Ok(Err(e)) => return Err(e),
                    Err(_) => {
                        self.eof = true;
                        break;
                    }
                }
            }
        }
        Ok(written)
    }
}

impl Drop for StreamingRfReader {
    fn drop(&mut self) {
        // Drop receiver FIRST so the producer unblocks immediately on early exit (-l)
        drop(self.rx.take());
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

const SLAB_SAMPLES: usize = 4 * 1024 * 1024; // 4M samples = 8 MB per slab

/// FLAC CRC-8 (polynomial 0x07) for frame header synchronization.
#[inline]
fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

struct FlacMeta {
    header42: [u8; 42],
    audio_start: u64,
    file_size: u64,
    bits_per_sample: u32,
    channels: u32,
}

fn parse_flac_meta(path: &Path) -> Result<FlacMeta, String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let file_size = file
        .metadata()
        .map_err(|e| format!("stat {}: {}", path.display(), e))?
        .len();

    let mut magic = [0u8; 4];
    file.read_exact(&mut magic)
        .map_err(|e| format!("read magic: {}", e))?;
    if &magic != b"fLaC" {
        return Err("not a FLAC file".to_string());
    }

    let mut info_opt: Option<[u8; 34]> = None;
    let mut pos = 4u64;
    loop {
        let mut bh = [0u8; 4];
        file.read_exact(&mut bh)
            .map_err(|e| format!("read metadata block header: {}", e))?;
        let is_last = (bh[0] & 0x80) != 0;
        let kind = bh[0] & 0x7F;
        let len = ((bh[1] as usize) << 16) | ((bh[2] as usize) << 8) | (bh[3] as usize);
        pos += 4 + len as u64;
        if kind == 0 && len == 34 {
            let mut info = [0u8; 34];
            file.read_exact(&mut info)
                .map_err(|e| format!("read STREAMINFO: {}", e))?;
            info_opt = Some(info);
        } else {
            file.seek(SeekFrom::Current(len as i64))
                .map_err(|e| format!("seek metadata: {}", e))?;
        }
        if is_last {
            break;
        }
    }

    let mut info = info_opt.ok_or_else(|| "missing FLAC STREAMINFO".to_string())?;
    let channels = (((info[12] >> 1) & 0x07) as u32) + 1;
    let bits_per_sample = ((((info[12] & 0x01) << 4) | (info[13] >> 4)) as u32) + 1;

    // Clear total samples and MD5 so the 42-byte header works on any frame-aligned slice
    info[13] &= 0xF0;
    info[14..34].fill(0);

    let mut header42 = [0u8; 42];
    header42[0..4].copy_from_slice(b"fLaC");
    header42[4] = 0x80; // last metadata block, type 0 (STREAMINFO)
    header42[5] = 0;
    header42[6] = 0;
    header42[7] = 34;
    header42[8..42].copy_from_slice(&info);

    Ok(FlacMeta {
        header42,
        audio_start: pos,
        file_size,
        bits_per_sample,
        channels,
    })
}

/// Find the first CRC-16-verified FLAC frame boundary at or after `from` inside `buf`.
fn find_verified_frame_start(header42: &[u8; 42], buf: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    let limit = buf.len().saturating_sub(16);
    while i < limit {
        // Fast scan for 0xFF
        if buf[i] != 0xFF {
            i += 1;
            continue;
        }
        if buf[i + 1] != 0xF8 && buf[i + 1] != 0xF9 {
            i += 1;
            continue;
        }
        let b2 = buf[i + 2];
        let b3 = buf[i + 3];
        let block = b2 >> 4;
        let rate = b2 & 0x0F;
        // Mono channel assignment must be 0, reserved LSB must be 0
        if block == 0 || rate == 15 || (b3 >> 4) != 0 || (b3 & 1) != 0 {
            i += 1;
            continue;
        }
        let lead = buf[i + 4];
        let ones = lead.leading_ones() as usize;
        if ones == 1 || ones >= 8 {
            i += 1;
            continue;
        }
        let mut end = i + 4 + ones.max(1);
        end += match block {
            6 => 1,
            7 => 2,
            _ => 0,
        };
        end += match rate {
            12 => 1,
            13 | 14 => 2,
            _ => 0,
        };
        if end >= buf.len() {
            return None;
        }
        if flac_crc8(&buf[i..end]) != buf[end] {
            i += 1;
            continue;
        }

        // Verify with claxon that 2 consecutive frames decode cleanly with valid CRC-16!
        let probe_len = (buf.len() - i).min(32768);
        let mut probe = Vec::with_capacity(42 + probe_len);
        probe.extend_from_slice(header42);
        probe.extend_from_slice(&buf[i..i + probe_len]);
        if let Ok(mut r) = claxon::FlacReader::new(Cursor::new(probe)) {
            let mut blocks = r.blocks();
            let bbuf = Vec::new();
            if let Ok(Some(blk1)) = blocks.read_next_or_eof(bbuf) {
                let bbuf = blk1.into_buffer();
                if let Ok(Some(_)) = blocks.read_next_or_eof(bbuf) {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

/// Decode a frame-aligned slice of FLAC frames into `i16` samples.
fn decode_flac_slice(header42: &[u8; 42], slice: &[u8], shift: u32) -> Result<Vec<i16>, String> {
    let chained = Cursor::new(&header42[..]).chain(Cursor::new(slice));
    let mut reader =
        claxon::FlacReader::new(chained).map_err(|e| format!("FLAC slice init error: {}", e))?;
    let mut blocks = reader.blocks();
    let mut block_buf = Vec::with_capacity(8192);
    // Compressed mono RF FLAC is ~0.35 bytes/sample -> preallocate ~3x slice length
    let mut out = Vec::with_capacity(slice.len() * 3);

    loop {
        match blocks.read_next_or_eof(block_buf) {
            Ok(Some(block)) => {
                let ch = block.channel(0);
                if shift == 0 {
                    out.extend(ch.iter().map(|&v| v as i16));
                } else {
                    out.extend(ch.iter().map(|&v| (v << shift) as i16));
                }
                block_buf = block.into_buffer();
            }
            Ok(None) => break,
            Err(e) => {
                if !out.is_empty() {
                    break;
                }
                return Err(format!("FLAC slice decode error: {}", e));
            }
        }
    }
    Ok(out)
}

fn produce_flac(
    path: &Path,
    skip: u64,
    tx: &mpsc::SyncSender<Result<Vec<i16>, String>>,
) -> Result<(), String> {
    let meta = parse_flac_meta(path)?;
    if meta.channels != 1 {
        return Err(format!("expected mono FLAC, got {} channels", meta.channels));
    }
    let shift: u32 = match meta.bits_per_sample {
        8 => 8,
        16 => 0,
        other => {
            return Err(format!(
                "unsupported FLAC bit depth {} (expected 8 or 16)",
                other
            ));
        }
    };

    // For tiny files or non-zero sample skip, use simple sequential decoding
    if skip > 0 || meta.file_size.saturating_sub(meta.audio_start) < 2 * 1024 * 1024 {
        return produce_flac_sequential(path, skip, shift, tx);
    }

    // Parallel multi-threaded chunked FLAC decoding!
    // Read 8 MB compressed windows (~22M samples each), split into 4 exact frame-aligned segments,
    // and decode all 4 segments concurrently on dedicated helper threads so FLAC never bottlenecks DSP.
    const READ_CHUNK: usize = 6 * 1024 * 1024;
    const N_SEGMENTS: usize = 2;

    let mut file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    file.seek(SeekFrom::Start(meta.audio_start))
        .map_err(|e| format!("seek audio_start: {}", e))?;

    let mut buf: Vec<u8> = Vec::with_capacity(READ_CHUNK + 65536);
    let mut eof = false;

    loop {
        if !eof {
            let old_len = buf.len();
            let want = READ_CHUNK.saturating_sub(old_len);
            if want > 0 {
                buf.resize(old_len + want, 0);
                let mut filled = 0;
                while filled < want {
                    match file.read(&mut buf[old_len + filled..old_len + want]) {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(n) => filled += n,
                        Err(e) => return Err(format!("read FLAC error: {}", e)),
                    }
                }
                buf.truncate(old_len + filled);
            }
        }

        if buf.is_empty() {
            break;
        }

        // Determine exact frame-aligned end of this batch (keep tail for next batch unless EOF)
        let batch_end = if eof {
            buf.len()
        } else {
            let search_from = buf.len().saturating_sub(65536);
            match find_verified_frame_start(&meta.header42, &buf, search_from) {
                Some(pos) if pos > 0 => pos,
                _ => {
                    // Couldn't find tail split; decode whole buffer sequentially at EOF fallback
                    buf.len()
                }
            }
        };

        let batch = &buf[..batch_end];

        // Find internal frame-aligned split points for parallel decoding
        let mut splits = Vec::with_capacity(N_SEGMENTS + 1);
        splits.push(0usize);
        if batch.len() >= 1024 * 1024 {
            for s in 1..N_SEGMENTS {
                let target = (batch.len() * s) / N_SEGMENTS;
                let prev = *splits.last().unwrap();
                if target > prev + 65536 {
                    if let Some(pos) = find_verified_frame_start(&meta.header42, batch, target) {
                        if pos > prev && pos < batch.len() {
                            splits.push(pos);
                        }
                    }
                }
            }
        }
        splits.push(batch.len());

        let header42 = meta.header42;
        let decoded_parts: Vec<Result<Vec<i16>, String>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(splits.len() - 1);
            for w in splits.windows(2) {
                let seg = &batch[w[0]..w[1]];
                handles.push(scope.spawn(move || decode_flac_slice(&header42, seg, shift)));
            }
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|_| Err("FLAC worker panicked".to_string())))
                .collect()
        });

        for part in decoded_parts {
            let samples = part?;
            if !samples.is_empty() && tx.send(Ok(samples)).is_err() {
                return Ok(());
            }
        }

        // Keep remaining unconsumed tail bytes (exact frame start!) for next iteration
        let remain = buf.len() - batch_end;
        if remain > 0 {
            buf.copy_within(batch_end.., 0);
        }
        buf.truncate(remain);

        if eof && buf.is_empty() {
            break;
        }
    }

    Ok(())
}

fn produce_flac_sequential(
    path: &Path,
    mut skip: u64,
    shift: u32,
    tx: &mpsc::SyncSender<Result<Vec<i16>, String>>,
) -> Result<(), String> {
    let file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let buffered = BufReader::with_capacity(1 << 20, file);
    let mut reader = claxon::FlacReader::new(buffered)
        .map_err(|e| format!("FLAC init error for {}: {}", path.display(), e))?;
    let info = reader.streaminfo();
    let mut blocks = reader.blocks();
    let mut block_buf: Vec<i32> = Vec::with_capacity(info.max_block_size as usize);
    let mut slab: Vec<i16> = Vec::with_capacity(SLAB_SAMPLES);

    loop {
        match blocks.read_next_or_eof(block_buf) {
            Ok(Some(block)) => {
                let ch = block.channel(0);
                let len = ch.len() as u64;
                let start = if skip > 0 {
                    if skip >= len {
                        skip -= len;
                        block_buf = block.into_buffer();
                        continue;
                    } else {
                        let s = skip as usize;
                        skip = 0;
                        s
                    }
                } else {
                    0
                };

                if shift == 0 {
                    slab.extend(ch[start..].iter().map(|&v| v as i16));
                } else {
                    slab.extend(ch[start..].iter().map(|&v| (v << shift) as i16));
                }

                block_buf = block.into_buffer();

                if slab.len() >= SLAB_SAMPLES {
                    let out = std::mem::replace(&mut slab, Vec::with_capacity(SLAB_SAMPLES));
                    if tx.send(Ok(out)).is_err() {
                        return Ok(());
                    }
                }
            }
            Ok(None) => break,
            Err(e) => {
                if !slab.is_empty() {
                    let _ = tx.send(Ok(slab));
                    return Ok(());
                }
                return Err(format!("FLAC decode error: {}", e));
            }
        }
    }

    if !slab.is_empty() {
        let _ = tx.send(Ok(slab));
    }
    Ok(())
}

fn produce_raw(
    path: &Path,
    fmt: RawFormat,
    skip: u64,
    tx: &mpsc::SyncSender<Result<Vec<i16>, String>>,
) -> Result<(), String> {
    let mut file = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let bytes_per_sample: u64 = match fmt {
        RawFormat::S16Le | RawFormat::U16Le => 2,
        RawFormat::U8 | RawFormat::S8 => 1,
    };
    if skip > 0 {
        file.seek(SeekFrom::Start(skip * bytes_per_sample))
            .map_err(|e| format!("seek error: {}", e))?;
    }

    let mut raw_buf = vec![0u8; SLAB_SAMPLES * bytes_per_sample as usize];
    loop {
        let mut total = 0;
        while total < raw_buf.len() {
            match file.read(&mut raw_buf[total..]) {
                Ok(0) => break,
                Ok(n) => total += n,
                Err(e) => return Err(format!("read error: {}", e)),
            }
        }
        let n_samples = total / bytes_per_sample as usize;
        if n_samples == 0 {
            break;
        }
        let mut slab = Vec::with_capacity(n_samples);
        match fmt {
            RawFormat::S16Le => {
                for chunk in raw_buf[..n_samples * 2].chunks_exact(2) {
                    slab.push(i16::from_le_bytes([chunk[0], chunk[1]]));
                }
            }
            RawFormat::U16Le => {
                for chunk in raw_buf[..n_samples * 2].chunks_exact(2) {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    slab.push((u as i32 - 32768) as i16);
                }
            }
            RawFormat::U8 => {
                for &b in &raw_buf[..n_samples] {
                    slab.push(((b as i32 - 128) << 8) as i16);
                }
            }
            RawFormat::S8 => {
                for &b in &raw_buf[..n_samples] {
                    slab.push(((b as i8 as i32) << 8) as i16);
                }
            }
        }
        if tx.send(Ok(slab)).is_err() {
            return Ok(());
        }
        if total < raw_buf.len() {
            break;
        }
    }
    Ok(())
}
