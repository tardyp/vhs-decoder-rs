use crate::secam_chroma::OUT_FREQ_HZ;
use crate::tbc::{Dropouts, VitsMetrics, FIELD_HEIGHT, FIELD_SAMPLES, FIELD_WIDTH};
use serde::Serialize;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const BYTES_PER_FIELD: f64 = 800_001.0;

#[derive(Clone, Serialize)]
struct JsonDropouts {
    #[serde(rename = "fieldLine")]
    field_line: Vec<usize>,
    startx: Vec<usize>,
    endx: Vec<usize>,
}

#[derive(Clone, Serialize)]
struct JsonVitsMetrics {
    #[serde(rename = "bPSNR", skip_serializing_if = "Option::is_none")]
    b_psnr: Option<f64>,
    #[serde(rename = "wSNR", skip_serializing_if = "Option::is_none")]
    w_snr: Option<f64>,
}

#[derive(Clone, Serialize)]
pub struct JsonField {
    #[serde(rename = "isFirstField")]
    is_first_field: bool,
    #[serde(rename = "detectedFirstField")]
    detected_first_field: bool,
    #[serde(rename = "isDuplicateField")]
    is_duplicate_field: bool,
    #[serde(rename = "burstStartLine")]
    burst_start_line: usize,
    #[serde(rename = "syncConf")]
    sync_conf: i32,
    #[serde(rename = "seqNo")]
    seq_no: usize,
    #[serde(rename = "diskLoc")]
    disk_loc: f64,
    #[serde(rename = "fileLoc")]
    file_loc: usize,
    #[serde(rename = "fieldPhaseID")]
    field_phase_id: usize,
    #[serde(rename = "dropOuts", skip_serializing_if = "Option::is_none")]
    drop_outs: Option<JsonDropouts>,
    #[serde(rename = "vitsMetrics", skip_serializing_if = "Option::is_none")]
    vits_metrics: Option<JsonVitsMetrics>,
    #[serde(rename = "decodeFaults", skip_serializing_if = "Option::is_none")]
    decode_faults: Option<i32>,
}

#[derive(Serialize)]
struct PcmAudioParams {
    bits: u32,
    #[serde(rename = "isLittleEndian")]
    is_little_endian: bool,
    #[serde(rename = "isSigned")]
    is_signed: bool,
    #[serde(rename = "sampleRate")]
    sample_rate: u32,
}

#[derive(Serialize)]
struct VideoParams {
    #[serde(rename = "numberOfSequentialFields")]
    number_of_sequential_fields: usize,
    version: &'static str,
    system: &'static str,
    #[serde(rename = "fieldWidth")]
    field_width: usize,
    #[serde(rename = "sampleRate")]
    sample_rate: f64,
    #[serde(rename = "black16bIre")]
    black_16b_ire: f64,
    #[serde(rename = "white16bIre")]
    white_16b_ire: f64,
    #[serde(rename = "blanking16bIre")]
    blanking_16b_ire: f64,
    #[serde(rename = "fieldHeight")]
    field_height: usize,
    #[serde(rename = "colourBurstStart")]
    colour_burst_start: usize,
    #[serde(rename = "colourBurstEnd")]
    colour_burst_end: usize,
    #[serde(rename = "activeVideoStart")]
    active_video_start: usize,
    #[serde(rename = "activeVideoEnd")]
    active_video_end: usize,
    #[serde(rename = "tapeFormat")]
    tape_format: &'static str,
}

#[derive(Serialize)]
struct TbcJson {
    #[serde(rename = "pcmAudioParameters")]
    pcm_audio_parameters: PcmAudioParams,
    #[serde(rename = "videoParameters")]
    video_parameters: VideoParams,
    fields: Vec<JsonField>,
}

pub struct DecodedField {
    pub readloc: usize,
    pub detected_first_field: bool,
    pub sync_conf: i32,
    pub luma_u16: Vec<u16>,
    pub chroma_u16: Vec<u16>,
    pub dropouts: Dropouts,
    pub vits: VitsMetrics,
}

struct LastWritten {
    luma_u16: Vec<u16>,
    chroma_u16: Vec<u16>,
    meta: JsonField,
}

pub struct TbcWriter {
    base_path: PathBuf,
    luma_writer: BufWriter<File>,
    chroma_writer: BufWriter<File>,
    fields: Vec<JsonField>,

    // Field ordering state machine matching vhs-decode process.py:276-393
    started: bool,
    field_number: usize,
    prev_is_first: Option<bool>,
    prev_detected: Option<bool>,
    prev_prev_detected: Option<bool>,
    prev_readloc: usize,
    drop_toggle: bool,
    last_first: Option<LastWritten>,
    last_second: Option<LastWritten>,
}

impl TbcWriter {
    pub fn create(base_path: &Path) -> Result<Self, String> {
        let base_str = base_path.to_string_lossy();
        let luma_path = PathBuf::from(format!("{}.tbc", base_str));
        let chroma_path = PathBuf::from(format!("{}_chroma.tbc", base_str));

        let luma_file = File::create(&luma_path)
            .map_err(|e| format!("failed to create {}: {}", luma_path.display(), e))?;
        let chroma_file = File::create(&chroma_path)
            .map_err(|e| format!("failed to create {}: {}", chroma_path.display(), e))?;

        Ok(Self {
            base_path: base_path.to_path_buf(),
            luma_writer: BufWriter::with_capacity(4 << 20, luma_file),
            chroma_writer: BufWriter::with_capacity(4 << 20, chroma_file),
            fields: Vec::with_capacity(1024),
            started: false,
            field_number: 0,
            prev_is_first: None,
            prev_detected: None,
            prev_prev_detected: None,
            prev_readloc: 0,
            drop_toggle: true,
            last_first: None,
            last_second: None,
        })
    }

    pub fn fields_written(&self) -> usize {
        self.fields.len()
    }

    fn write_u16_slice(writer: &mut BufWriter<File>, data: &[u16]) -> Result<(), String> {
        debug_assert_eq!(data.len(), FIELD_SAMPLES);
        #[cfg(target_endian = "little")]
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 2)
            };
            writer
                .write_all(bytes)
                .map_err(|e| format!("TBC write error: {}", e))
        }
        #[cfg(target_endian = "big")]
        {
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            writer
                .write_all(&bytes)
                .map_err(|e| format!("TBC write error: {}", e))
        }
    }

    pub fn push_field(&mut self, f: DecodedField) -> Result<(), String> {
        if !self.started {
            if !f.detected_first_field {
                return Ok(());
            }
            self.started = true;
        }

        let mut is_first = f.detected_first_field;
        let mut sync_conf = f.sync_conf;
        let mut decode_faults: Option<i32> = None;
        let mut do_duplicate = false;
        let mut do_drop = false;

        if let Some(prev_first) = self.prev_is_first {
            if is_first == prev_first {
                let dist = (f.readloc.saturating_sub(self.prev_readloc)) as f64 / BYTES_PER_FIELD;
                if self.prev_detected == Some(f.detected_first_field)
                    && self.prev_prev_detected == Some(f.detected_first_field)
                    && (0.9..=1.1).contains(&dist)
                {
                    is_first = !is_first;
                    decode_faults = Some(1);
                    sync_conf = 10;
                } else {
                    decode_faults = Some(4);
                    sync_conf = 0;
                    if dist > 1.1 {
                        do_duplicate = true;
                    } else if dist < 0.9 {
                        do_drop = true;
                    } else {
                        if self.drop_toggle {
                            do_drop = true;
                        } else {
                            do_duplicate = true;
                        }
                        self.drop_toggle = !self.drop_toggle;
                    }
                }
            }
        }

        self.prev_prev_detected = self.prev_detected;
        self.prev_detected = Some(f.detected_first_field);

        if do_drop {
            return Ok(());
        }

        if do_duplicate {
            // Insert opposite-parity duplicate field first
            let dup_source = if is_first {
                self.last_second.as_ref()
            } else {
                self.last_first.as_ref()
            };
            if let Some(dup) = dup_source {
                Self::write_u16_slice(&mut self.luma_writer, &dup.luma_u16)?;
                Self::write_u16_slice(&mut self.chroma_writer, &dup.chroma_u16)?;
                let mut meta = dup.meta.clone();
                meta.is_duplicate_field = true;
                meta.seq_no = self.fields.len() + 1;
                self.fields.push(meta);
                self.field_number += 1;
            }
        }

        let disk_loc = ((f.readloc as f64 / BYTES_PER_FIELD) * 10.0).round() / 10.0;
        let field_phase_id = 1 + (self.field_number % 8);
        let drop_outs = if f.dropouts.field_line.is_empty() {
            None
        } else {
            Some(JsonDropouts {
                field_line: f.dropouts.field_line,
                startx: f.dropouts.startx,
                endx: f.dropouts.endx,
            })
        };
        let vits_metrics = if f.vits.b_psnr.is_some() || f.vits.w_snr.is_some() {
            Some(JsonVitsMetrics {
                b_psnr: f.vits.b_psnr,
                w_snr: f.vits.w_snr,
            })
        } else {
            None
        };

        let meta = JsonField {
            is_first_field: is_first,
            detected_first_field: f.detected_first_field,
            is_duplicate_field: false,
            burst_start_line: 0,
            sync_conf,
            seq_no: self.fields.len() + 1,
            disk_loc,
            file_loc: f.readloc,
            field_phase_id,
            drop_outs,
            vits_metrics,
            decode_faults,
        };

        Self::write_u16_slice(&mut self.luma_writer, &f.luma_u16)?;
        Self::write_u16_slice(&mut self.chroma_writer, &f.chroma_u16)?;
        self.fields.push(meta.clone());
        self.field_number += 1;
        self.prev_is_first = Some(is_first);
        self.prev_readloc = f.readloc;

        let saved = LastWritten {
            luma_u16: f.luma_u16,
            chroma_u16: f.chroma_u16,
            meta,
        };
        if is_first {
            self.last_first = Some(saved);
        } else {
            self.last_second = Some(saved);
        }

        Ok(())
    }

    pub fn finish(mut self) -> Result<usize, String> {
        self.luma_writer
            .flush()
            .map_err(|e| format!("luma flush error: {}", e))?;
        self.chroma_writer
            .flush()
            .map_err(|e| format!("chroma flush error: {}", e))?;

        let count = self.fields.len();
        if count == 0 {
            return Ok(0);
        }

        let base_str = self.base_path.to_string_lossy();
        let json_path = PathBuf::from(format!("{}.tbc.json", base_str));
        let tmp_path = PathBuf::from(format!("{}.tbc.json.tmp", base_str));

        // level_adjust = 0.1 default: black = 16384 * 0.9, white = 54016 * 1.1
        let doc = TbcJson {
            pcm_audio_parameters: PcmAudioParams {
                bits: 16,
                is_little_endian: true,
                is_signed: true,
                sample_rate: 0,
            },
            video_parameters: VideoParams {
                number_of_sequential_fields: count,
                version: "vhs-decoder-rs-0.1.0",
                system: "SECAM",
                field_width: FIELD_WIDTH,
                sample_rate: OUT_FREQ_HZ,
                black_16b_ire: 16384.0 * 0.9,
                white_16b_ire: 54016.0 * 1.1,
                blanking_16b_ire: 16384.0,
                field_height: FIELD_HEIGHT,
                colour_burst_start: 98,
                colour_burst_end: 138,
                active_video_start: 185,
                active_video_end: 1107,
                tape_format: "VHS",
            },
            fields: self.fields,
        };

        let mut json_file = BufWriter::new(
            File::create(&tmp_path)
                .map_err(|e| format!("failed to create {}: {}", tmp_path.display(), e))?,
        );
        serde_json::to_writer(&mut json_file, &doc)
            .map_err(|e| format!("JSON serialize error: {}", e))?;
        json_file
            .write_all(b"\n")
            .map_err(|e| format!("JSON write error: {}", e))?;
        json_file
            .flush()
            .map_err(|e| format!("JSON flush error: {}", e))?;
        drop(json_file);

        std::fs::rename(&tmp_path, &json_path)
            .map_err(|e| format!("failed to rename JSON to {}: {}", json_path.display(), e))?;

        Ok(count)
    }
}
