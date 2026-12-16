//! OMRI (`Open LLM MRI`) — Zero-Dependency Model Header & Continuation-State Byte-Ledger Inspector.
//! Supports `.safetensors` (8-byte little-endian JSON header) and `ARKQ1418` (`.arkhal` zero-float integer slabs).

use std::fs::File;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelHeaderSummary {
    pub format: &'static str,
    pub file_bytes: u64,
    pub header_bytes: u64,
    pub tensor_entries_detected: usize,
}

/// Inspects a `.safetensors` or `ARKQ1418` (`.arkhal`) binary buffer without loading multi-GB weights into RAM.
pub fn inspect_header_prefix(prefix: &[u8], total_file_bytes: u64) -> Result<ModelHeaderSummary, String> {
    if prefix.len() < 16 {
        return Err("file shorter than 16-byte minimum header".to_string());
    }
    if &prefix[0..8] == b"ARKQ1418" {
        let version = u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]);
        let n_layers = u32::from_le_bytes([prefix[12], prefix[13], prefix[14], prefix[15]]) as usize;
        if version == 0 || n_layers > 512 {
            return Err(format!("invalid ARKQ1418 header (v={}, layers={})", version, n_layers));
        }
        return Ok(ModelHeaderSummary {
            format: "ARKQ1418",
            file_bytes: total_file_bytes,
            header_bytes: (64 + n_layers * 64) as u64,
            tensor_entries_detected: n_layers,
        });
    }
    let hdr_len = u64::from_le_bytes([
        prefix[0], prefix[1], prefix[2], prefix[3],
        prefix[4], prefix[5], prefix[6], prefix[7],
    ]);
    if hdr_len == 0 || hdr_len > 128 * 1024 * 1024 {
        return Err(format!("unrecognized header or invalid safetensors JSON length: {}", hdr_len));
    }
    let avail_end = std::cmp::min(prefix.len(), (8 + hdr_len) as usize);
    let json_slice = std::str::from_utf8(&prefix[8..avail_end])
        .map_err(|_| "safetensors header prefix is not valid UTF-8".to_string())?;
    let tensor_count = json_slice.matches("\"data_offsets\"").count();
    Ok(ModelHeaderSummary {
        format: "safetensors",
        file_bytes: total_file_bytes,
        header_bytes: hdr_len,
        tensor_entries_detected: tensor_count,
    })
}

/// Inspects a file on disk by reading only its header bytes (`O(1)` RAM).
pub fn inspect_model_file(path: &Path) -> Result<ModelHeaderSummary, String> {
    let mut f = File::open(path).map_err(|e| format!("open failed: {}", e))?;
    let total = f.metadata().map_err(|e| format!("stat failed: {}", e))?.len();
    let mut head8 = [0u8; 16];
    let n0 = f.read(&mut head8).map_err(|e| format!("read failed: {}", e))?;
    if n0 < 16 {
        return Err("file shorter than 16 bytes".to_string());
    }
    if &head8[0..8] == b"ARKQ1418" {
        return inspect_header_prefix(&head8, total);
    }
    let hdr_len = u64::from_le_bytes([
        head8[0], head8[1], head8[2], head8[3],
        head8[4], head8[5], head8[6], head8[7],
    ]);
    if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 {
        return Err(format!("invalid safetensors header size: {}", hdr_len));
    }
    let read_cap = std::cmp::min(total as usize, 8 + (hdr_len as usize));
    let mut full_hdr = vec![0u8; read_cap];
    full_hdr[0..16].copy_from_slice(&head8);
    if read_cap > 16 {
        f.read_exact(&mut full_hdr[16..read_cap]).map_err(|e| format!("header read failed: {}", e))?;
    }
    inspect_header_prefix(&full_hdr, total)
}

/// Exact cross-step sufficient continuation-state byte calculator (`RWKV-7` DPLR + `Token-Shift`).
pub fn rwkv7_sufficient_state_bytes(n_layers: usize, d_model: usize, bytes_per_wkv_scalar: usize, bytes_per_shift_scalar: usize) -> usize {
    let n_heads = d_model / 64;
    let wkv_scalars = n_layers * n_heads * 64 * 64;
    let shift_scalars = n_layers * 2 * d_model;
    wkv_scalars * bytes_per_wkv_scalar + shift_scalars * bytes_per_shift_scalar
}

pub fn run_self_test() -> Result<(), String> {
    // 1. Verify RWKV7-7.2B exact sufficient state = 16.50 MiB in BF16 (17,301,504 B) and 34.00 MiB in C11 Q14.18
    let bf16_b = rwkv7_sufficient_state_bytes(32, 4096, 2, 2);
    if bf16_b != 17_301_504 {
        return Err(format!("expected 17301504 B (16.50 MiB), got {}", bf16_b));
    }
    let q14_b = rwkv7_sufficient_state_bytes(32, 4096, 4, 8);
    if q14_b != 35_651_584 {
        return Err(format!("expected 35651584 B (34.00 MiB), got {}", q14_b));
    }
    // 2. Verify synthetic safetensors header parser
    let js = br#"{"emb.weight":{"dtype":"BF16","shape":[65536,256],"data_offsets":[0,33554432]}}"#;
    let mut buf = Vec::with_capacity(8 + js.len());
    buf.extend_from_slice(&(js.len() as u64).to_le_bytes());
    buf.extend_from_slice(js);
    let s = inspect_header_prefix(&buf, 33_554_520)?;
    if s.format != "safetensors" || s.tensor_entries_detected != 1 {
        return Err("safetensors self-test mismatch".to_string());
    }
    // 3. Verify ARKQ1418 header parser
    let mut ark = [0u8; 64];
    ark[0..8].copy_from_slice(b"ARKQ1418");
    ark[8..12].copy_from_slice(&1u32.to_le_bytes());
    ark[12..16].copy_from_slice(&32u32.to_le_bytes());
    let s2 = inspect_header_prefix(&ark, 6_710_886_400)?;
    if s2.format != "ARKQ1418" || s2.tensor_entries_detected != 32 {
        return Err("ARKQ1418 self-test mismatch".to_string());
    }
    Ok(())
}
