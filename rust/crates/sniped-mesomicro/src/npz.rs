//! Pure-safe-Rust NumPy `.npz` (ZIP of `.npy` v1.0/v2.0) reader & atomic writer.
//!
//! Zero C dependencies: uses `flate2` + `crc32fast` to parse and write compressed `.npz`
//! archives directly compatible with `shadow_v2_models_frozen.npz`,
//! `meso_1m_seed_omd72_500.npz`, and `meso_1m_tail_omd72/<SYM>.npz`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use sha2::{Digest, Sha256};

#[derive(Debug, thiserror::Error)]
pub enum NpzError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Invalid ZIP archive: {0}")]
    Zip(String),
    #[error("Invalid NPY header for '{name}': {reason}")]
    Npy { name: String, reason: String },
    #[error("Missing array '{0}' in NPZ archive")]
    MissingArray(String),
    #[error("Type mismatch for '{name}': expected {expected}, got {actual}")]
    TypeMismatch {
        name: String,
        expected: &'static str,
        actual: &'static str,
    },
}

#[derive(Debug, Clone)]
pub enum NpyData {
    F32(Vec<f32>),
    F64(Vec<f64>),
    I64(Vec<i64>),
    U8(Vec<u8>),
    Str(String),
}

#[derive(Debug, Clone)]
pub struct NpyArray {
    pub shape: Vec<usize>,
    pub data: NpyData,
}

impl NpyArray {
    pub fn kind(&self) -> &'static str {
        match &self.data {
            NpyData::F32(_) => "float32",
            NpyData::F64(_) => "float64",
            NpyData::I64(_) => "int64",
            NpyData::U8(_) => "uint8",
            NpyData::Str(_) => "unicode_str",
        }
    }
}

#[derive(Debug, Default)]
pub struct NpzArchive {
    arrays: HashMap<String, NpyArray>,
    sha256_hex: String,
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

pub fn sha256_file(path: &Path) -> Result<String, std::io::Error> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    Ok(out)
}

impl NpzArchive {
    pub fn load(path: &Path) -> Result<Self, NpzError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, NpzError> {
        let sha256_hex = sha256_bytes(bytes);
        let entries = read_zip_entries(bytes)?;
        let mut arrays = HashMap::with_capacity(entries.len());
        for (raw_name, raw_npy) in entries {
            let key = raw_name
                .strip_suffix(".npy")
                .unwrap_or(raw_name.as_str())
                .to_string();
            let parsed = parse_npy(&key, &raw_npy)?;
            arrays.insert(key, parsed);
        }
        Ok(Self {
            arrays,
            sha256_hex,
        })
    }

    pub fn sha256_hex(&self) -> &str {
        &self.sha256_hex
    }

    pub fn contains(&self, key: &str) -> bool {
        self.arrays.contains_key(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.arrays.keys().map(String::as_str)
    }

    pub fn get(&self, key: &str) -> Result<&NpyArray, NpzError> {
        self.arrays
            .get(key)
            .ok_or_else(|| NpzError::MissingArray(key.to_string()))
    }

    pub fn get_f32(&self, key: &str) -> Result<(&[usize], &[f32]), NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::F32(v) => Ok((&arr.shape, v.as_slice())),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "float32",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_f32_as_vec(&self, key: &str) -> Result<(Vec<usize>, Vec<f32>), NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::F32(v) => Ok((arr.shape.clone(), v.clone())),
            NpyData::F64(v) => Ok((
                arr.shape.clone(),
                v.iter().map(|&x| x as f32).collect(),
            )),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "float32",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_f64(&self, key: &str) -> Result<(&[usize], &[f64]), NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::F64(v) => Ok((&arr.shape, v.as_slice())),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "float64",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_scalar_f64(&self, key: &str) -> Result<f64, NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::F64(v) if !v.is_empty() => Ok(v[0]),
            NpyData::F32(v) if !v.is_empty() => Ok(f64::from(v[0])),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "float64_scalar",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_i64(&self, key: &str) -> Result<(&[usize], &[i64]), NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::I64(v) => Ok((&arr.shape, v.as_slice())),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "int64",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_scalar_i64(&self, key: &str) -> Result<i64, NpzError> {
        let (_, slice) = self.get_i64(key)?;
        slice.first().copied().ok_or_else(|| NpzError::Npy {
            name: key.to_string(),
            reason: "empty int64 scalar".to_string(),
        })
    }

    pub fn get_u8(&self, key: &str) -> Result<(&[usize], &[u8]), NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::U8(v) => Ok((&arr.shape, v.as_slice())),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "uint8",
                actual: arr.kind(),
            }),
        }
    }

    pub fn get_str(&self, key: &str) -> Result<&str, NpzError> {
        let arr = self.get(key)?;
        match &arr.data {
            NpyData::Str(s) => Ok(s.as_str()),
            _ => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "unicode_str",
                actual: arr.kind(),
            }),
        }
    }
}

/// Transpose a 2D row-major `(rows, cols)` matrix into contiguous `(cols, rows)` row-major.
pub fn transpose_2d_f32(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(src.len(), rows * cols, "transpose_2d_f32 shape mismatch");
    let mut dst = vec![0.0f32; cols * rows];
    for r in 0..rows {
        let src_row = &src[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c * rows + r] = src_row[c];
        }
    }
    dst
}

// ---------------------------------------------------------------------------
// Minimal Central-Directory ZIP Reader (supports Stored=0 & Deflate=8 + ZIP64-free <=4GB)
// ---------------------------------------------------------------------------

fn read_u16_le(buf: &[u8], off: usize) -> Result<u16, NpzError> {
    let bytes = buf
        .get(off..off + 2)
        .ok_or_else(|| NpzError::Zip("truncated u16".to_string()))?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, NpzError> {
    let bytes = buf
        .get(off..off + 4)
        .ok_or_else(|| NpzError::Zip("truncated u32".to_string()))?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn read_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, NpzError> {
    if bytes.len() < 22 {
        return Err(NpzError::Zip("archive shorter than EOCD".to_string()));
    }
    let min_eocd = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_off = None;
    for pos in (min_eocd..=bytes.len() - 22).rev() {
        if &bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = read_u16_le(bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == bytes.len() {
                eocd_off = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_off.ok_or_else(|| NpzError::Zip("EOCD signature not found".to_string()))?;
    let total_entries = read_u16_le(bytes, eocd + 10)? as usize;
    let cd_size = read_u32_le(bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(bytes, eocd + 16)? as usize;
    if cd_offset.saturating_add(cd_size) > bytes.len() {
        return Err(NpzError::Zip("central directory out of bounds".to_string()));
    }

    let mut out = Vec::with_capacity(total_entries);
    let mut cursor = cd_offset;
    for _ in 0..total_entries {
        if cursor + 46 > bytes.len() || &bytes[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(NpzError::Zip(
                "invalid central directory header signature".to_string(),
            ));
        }
        let method = read_u16_le(bytes, cursor + 10)?;
        let expected_crc = read_u32_le(bytes, cursor + 16)?;
        let comp_size = read_u32_le(bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(bytes, cursor + 24)? as usize;
        let name_len = read_u16_le(bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(bytes, cursor + 32)? as usize;
        let local_off = read_u32_le(bytes, cursor + 42)? as usize;

        let name_bytes = bytes
            .get(cursor + 46..cursor + 46 + name_len)
            .ok_or_else(|| NpzError::Zip("truncated entry name".to_string()))?;
        let name = String::from_utf8_lossy(name_bytes).into_owned();
        cursor += 46 + name_len + extra_len + comment_len;

        if local_off + 30 > bytes.len() || &bytes[local_off..local_off + 4] != b"PK\x03\x04" {
            return Err(NpzError::Zip(format!(
                "invalid local file header for '{name}'"
            )));
        }
        let lf_name_len = read_u16_le(bytes, local_off + 26)? as usize;
        let lf_extra_len = read_u16_le(bytes, local_off + 28)? as usize;
        let data_start = local_off + 30 + lf_name_len + lf_extra_len;
        let comp_slice = bytes
            .get(data_start..data_start + comp_size)
            .ok_or_else(|| NpzError::Zip(format!("truncated compressed payload for '{name}'")))?;

        let raw = match method {
            0 => comp_slice.to_vec(),
            8 => {
                let mut decoder = DeflateDecoder::new(comp_slice);
                let mut decompressed = Vec::with_capacity(uncomp_size);
                decoder.read_to_end(&mut decompressed)?;
                decompressed
            }
            other => {
                return Err(NpzError::Zip(format!(
                    "unsupported compression method {other} for '{name}'"
                )));
            }
        };
        if raw.len() != uncomp_size {
            return Err(NpzError::Zip(format!(
                "uncompressed size mismatch for '{name}': {} != {uncomp_size}",
                raw.len()
            )));
        }
        let crc = crc32fast::hash(&raw);
        if crc != expected_crc {
            return Err(NpzError::Zip(format!(
                "CRC32 mismatch for '{name}': {crc:#010x} != {expected_crc:#010x}"
            )));
        }
        out.push((name, raw));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// NumPy `.npy` v1.0 / v2.0 Parser
// ---------------------------------------------------------------------------

fn parse_npy(name: &str, bytes: &[u8]) -> Result<NpyArray, NpzError> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err(NpzError::Npy {
            name: name.to_string(),
            reason: "missing \\x93NUMPY magic".to_string(),
        });
    }
    let major = bytes[6];
    let (header_len, header_start) = match major {
        1 => {
            let hl = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
            (hl, 10usize)
        }
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(NpzError::Npy {
                    name: name.to_string(),
                    reason: "truncated v2 header length".to_string(),
                });
            }
            let hl = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
            (hl, 12usize)
        }
        other => {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("unsupported NPY major version {other}"),
            });
        }
    };
    let data_offset = header_start + header_len;
    if data_offset > bytes.len() {
        return Err(NpzError::Npy {
            name: name.to_string(),
            reason: "header exceeds buffer".to_string(),
        });
    }
    let header_str = std::str::from_utf8(&bytes[header_start..data_offset]).map_err(|_| {
        NpzError::Npy {
            name: name.to_string(),
            reason: "non-utf8 NPY header".to_string(),
        }
    })?;

    let descr = extract_dict_str_field(header_str, "descr").ok_or_else(|| NpzError::Npy {
        name: name.to_string(),
        reason: format!("missing 'descr' in header: {header_str}"),
    })?;
    if header_str.contains("'fortran_order': True")
        || header_str.contains("\"fortran_order\": True")
    {
        return Err(NpzError::Npy {
            name: name.to_string(),
            reason: "Fortran-order NPY arrays are not supported".to_string(),
        });
    }
    let shape = extract_shape_tuple(header_str).ok_or_else(|| NpzError::Npy {
        name: name.to_string(),
        reason: format!("invalid 'shape' in header: {header_str}"),
    })?;
    let elem_count: usize = shape.iter().copied().product::<usize>().max(1);
    let actual_count = if shape.contains(&0) { 0 } else { elem_count };
    let payload = &bytes[data_offset..];

    let data = if descr == "<f4" || descr == "=f4" {
        if payload.len() != actual_count * 4 {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("f32 byte length {} != {}", payload.len(), actual_count * 4),
            });
        }
        let mut out = Vec::with_capacity(actual_count);
        for &chunk in payload.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(chunk));
        }
        NpyData::F32(out)
    } else if descr == "<f8" || descr == "=f8" {
        if payload.len() != actual_count * 8 {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("f64 byte length {} != {}", payload.len(), actual_count * 8),
            });
        }
        let mut out = Vec::with_capacity(actual_count);
        for &chunk in payload.as_chunks::<8>().0 {
            out.push(f64::from_le_bytes(chunk));
        }
        NpyData::F64(out)
    } else if descr == "<i8" || descr == "=i8" {
        if payload.len() != actual_count * 8 {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("i64 byte length {} != {}", payload.len(), actual_count * 8),
            });
        }
        let mut out = Vec::with_capacity(actual_count);
        for &chunk in payload.as_chunks::<8>().0 {
            out.push(i64::from_le_bytes(chunk));
        }
        NpyData::I64(out)
    } else if descr == "<i4" || descr == "=i4" {
        if payload.len() != actual_count * 4 {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("i32 byte length {} != {}", payload.len(), actual_count * 4),
            });
        }
        let mut out = Vec::with_capacity(actual_count);
        for &chunk in payload.as_chunks::<4>().0 {
            out.push(i64::from(i32::from_le_bytes(chunk)));
        }
        NpyData::I64(out)
    } else if descr == "|u1" || descr == "<u1" || descr == "=u1" || descr == "|b1" {
        if payload.len() != actual_count {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!("u8/bool byte length {} != {}", payload.len(), actual_count),
            });
        }
        NpyData::U8(payload.to_vec())
    } else if let Some(rest) = descr.strip_prefix("<U").or_else(|| descr.strip_prefix("=U")) {
        let char_len: usize = rest.parse().map_err(|_| NpzError::Npy {
            name: name.to_string(),
            reason: format!("invalid unicode length in descr '{descr}'"),
        })?;
        let total_chars = actual_count * char_len;
        if payload.len() != total_chars * 4 {
            return Err(NpzError::Npy {
                name: name.to_string(),
                reason: format!(
                    "unicode byte length {} != {}",
                    payload.len(),
                    total_chars * 4
                ),
            });
        }
        let mut s = String::with_capacity(total_chars);
        for &chunk in payload.as_chunks::<4>().0 {
            let code = u32::from_le_bytes(chunk);
            if code != 0 {
                if let Some(ch) = char::from_u32(code) {
                    s.push(ch);
                }
            }
        }
        NpyData::Str(s)
    } else {
        return Err(NpzError::Npy {
            name: name.to_string(),
            reason: format!("unsupported NPY descr '{descr}'"),
        });
    };

    Ok(NpyArray { shape, data })
}

fn extract_dict_str_field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    for quote in ['\'', '"'] {
        let pat = format!("{quote}{key}{quote}:");
        if let Some(idx) = header.find(&pat) {
            let tail = header[idx + pat.len()..].trim_start();
            let val_quote = tail.chars().next()?;
            if val_quote == '\'' || val_quote == '"' {
                let inner = &tail[1..];
                let end = inner.find(val_quote)?;
                return Some(&inner[..end]);
            }
        }
    }
    None
}

fn extract_shape_tuple(header: &str) -> Option<Vec<usize>> {
    let idx = header.find("'shape':").or_else(|| header.find("\"shape\":"))?;
    let tail = &header[idx + 8..];
    let open = tail.find('(')?;
    let close = tail[open + 1..].find(')')? + open + 1;
    let inside = tail[open + 1..close].trim();
    if inside.is_empty() {
        return Some(Vec::new());
    }
    let mut dims = Vec::new();
    for part in inside.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        dims.push(trimmed.parse::<usize>().ok()?);
    }
    Some(dims)
}

// ---------------------------------------------------------------------------
// Compressed `.npz` Writer for 1m Incremental Tail Cache (`np.savez_compressed` compatible)
// ---------------------------------------------------------------------------

pub enum NpyWriteSlice<'a> {
    I64(&'a [i64]),
    F64(&'a [f64]),
}

fn encode_npy_1d(slice: NpyWriteSlice<'_>) -> Vec<u8> {
    let (descr, len, payload_bytes) = match slice {
        NpyWriteSlice::I64(v) => ("<i8", v.len(), v.len() * 8),
        NpyWriteSlice::F64(v) => ("<f8", v.len(), v.len() * 8),
    };
    let mut dict = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({len},), }}");
    let base_len = 10 + dict.len() + 1;
    let pad = (64 - (base_len % 64)) % 64;
    for _ in 0..pad {
        dict.push(' ');
    }
    dict.push('\n');
    let header_len = dict.len() as u16;
    let mut out = Vec::with_capacity(10 + dict.len() + payload_bytes);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    match slice {
        NpyWriteSlice::I64(v) => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        NpyWriteSlice::F64(v) => {
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    out
}

pub fn write_compressed_npz_1d_atomic(
    path: &Path,
    items: &[(&str, NpyWriteSlice<'_>)],
) -> Result<(), NpzError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let archive_bytes = encode_compressed_npz_1d(items)?;
    let tmp_name = format!(
        "{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("tail.npz"),
        std::process::id()
    );
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut fh = File::create(&tmp_path)?;
        fh.write_all(&archive_bytes)?;
        fh.sync_all()?;
    }
    fs::rename(&tmp_path, path)?;
    Ok(())
}

pub fn encode_compressed_npz_1d(items: &[(&str, NpyWriteSlice<'_>)]) -> Result<Vec<u8>, NpzError> {
    struct CdRecord {
        name: String,
        crc: u32,
        comp_size: u32,
        uncomp_size: u32,
        local_offset: u32,
    }

    let mut out = Vec::new();
    let mut cd_records = Vec::with_capacity(items.len());

    for (key, slice) in items {
        let name = if key.ends_with(".npy") {
            (*key).to_string()
        } else {
            format!("{key}.npy")
        };
        let raw = encode_npy_1d(match slice {
            NpyWriteSlice::I64(v) => NpyWriteSlice::I64(v),
            NpyWriteSlice::F64(v) => NpyWriteSlice::F64(v),
        });
        let crc = crc32fast::hash(&raw);
        let mut encoder = DeflateEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(&raw)?;
        let comp = encoder.finish()?;

        let local_offset = out.len() as u32;
        let name_bytes = name.as_bytes();
        let comp_size = comp.len() as u32;
        let uncomp_size = raw.len() as u32;

        // Local file header (PK\x03\x04)
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed (2.0)
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&8u16.to_le_bytes()); // method = Deflate
        out.extend_from_slice(&0u16.to_le_bytes()); // mtime
        out.extend_from_slice(&0u16.to_le_bytes()); // mdate
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&comp_size.to_le_bytes());
        out.extend_from_slice(&uncomp_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra len
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&comp);

        cd_records.push(CdRecord {
            name,
            crc,
            comp_size,
            uncomp_size,
            local_offset,
        });
    }

    let cd_offset = out.len() as u32;
    for rec in &cd_records {
        let name_bytes = rec.name.as_bytes();
        out.extend_from_slice(b"PK\x01\x02");
        out.extend_from_slice(&20u16.to_le_bytes()); // version made by
        out.extend_from_slice(&20u16.to_le_bytes()); // version needed
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&8u16.to_le_bytes()); // method = Deflate
        out.extend_from_slice(&0u16.to_le_bytes()); // mtime
        out.extend_from_slice(&0u16.to_le_bytes()); // mdate
        out.extend_from_slice(&rec.crc.to_le_bytes());
        out.extend_from_slice(&rec.comp_size.to_le_bytes());
        out.extend_from_slice(&rec.uncomp_size.to_le_bytes());
        out.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra
        out.extend_from_slice(&0u16.to_le_bytes()); // comment
        out.extend_from_slice(&0u16.to_le_bytes()); // disk start
        out.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        out.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        out.extend_from_slice(&rec.local_offset.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }
    let cd_size = (out.len() as u32) - cd_offset;
    let count = cd_records.len() as u16;

    // EOCD (PK\x05\x06)
    out.extend_from_slice(b"PK\x05\x06");
    out.extend_from_slice(&0u16.to_le_bytes()); // disk
    out.extend_from_slice(&0u16.to_le_bytes()); // cd disk
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&count.to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment len

    Ok(out)
}

// ---------------------------------------------------------------------------
// Low-Memory On-Demand Streaming `.npz` Reader (reads 1 array at a time from File)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct ZipEntryMeta {
    method: u16,
    expected_crc: u32,
    comp_size: usize,
    uncomp_size: usize,
    local_off: u64,
}

/// Streaming `.npz` reader that parses only the compact ZIP central directory into memory
/// (~45 KB for 648 entries) and inflates individual `.npy` arrays on demand from disk,
/// avoiding a multi-tens-of-MB heap spike when warming up 72 symbols × 10,800 bars.
pub struct NpzStreamReader {
    file: File,
    file_len: u64,
    entries: HashMap<String, ZipEntryMeta>,
}

impl NpzStreamReader {
    pub fn open(path: &Path) -> Result<Self, NpzError> {
        let mut file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 22 {
            return Err(NpzError::Zip("archive shorter than EOCD".to_string()));
        }
        let tail_len = file_len.min(22 + 65_535) as usize;
        let tail_start = file_len - (tail_len as u64);
        file.seek(SeekFrom::Start(tail_start))?;
        let mut tail = vec![0u8; tail_len];
        file.read_exact(&mut tail)?;

        let mut eocd_rel = None;
        for pos in (0..=tail_len - 22).rev() {
            if &tail[pos..pos + 4] == b"PK\x05\x06" {
                let comment_len = read_u16_le(&tail, pos + 20)? as usize;
                if pos + 22 + comment_len == tail_len {
                    eocd_rel = Some(pos);
                    break;
                }
            }
        }
        let eocd = eocd_rel.ok_or_else(|| NpzError::Zip("EOCD signature not found".to_string()))?;
        let total_entries = read_u16_le(&tail, eocd + 10)? as usize;
        let cd_size = read_u32_le(&tail, eocd + 12)? as usize;
        let cd_offset = u64::from(read_u32_le(&tail, eocd + 16)?);
        if cd_offset.saturating_add(cd_size as u64) > file_len {
            return Err(NpzError::Zip("central directory out of bounds".to_string()));
        }
        drop(tail);

        file.seek(SeekFrom::Start(cd_offset))?;
        let mut cd = vec![0u8; cd_size];
        file.read_exact(&mut cd)?;

        let mut entries = HashMap::with_capacity(total_entries);
        let mut cursor = 0usize;
        for _ in 0..total_entries {
            if cursor + 46 > cd.len() || &cd[cursor..cursor + 4] != b"PK\x01\x02" {
                return Err(NpzError::Zip(
                    "invalid central directory header signature".to_string(),
                ));
            }
            let method = read_u16_le(&cd, cursor + 10)?;
            let expected_crc = read_u32_le(&cd, cursor + 16)?;
            let comp_size = read_u32_le(&cd, cursor + 20)? as usize;
            let uncomp_size = read_u32_le(&cd, cursor + 24)? as usize;
            let name_len = read_u16_le(&cd, cursor + 28)? as usize;
            let extra_len = read_u16_le(&cd, cursor + 30)? as usize;
            let comment_len = read_u16_le(&cd, cursor + 32)? as usize;
            let local_off = u64::from(read_u32_le(&cd, cursor + 42)?);

            let name_bytes = cd
                .get(cursor + 46..cursor + 46 + name_len)
                .ok_or_else(|| NpzError::Zip("truncated entry name".to_string()))?;
            let raw_name = String::from_utf8_lossy(name_bytes);
            let key = raw_name
                .strip_suffix(".npy")
                .unwrap_or(raw_name.as_ref())
                .to_string();
            cursor += 46 + name_len + extra_len + comment_len;

            entries.insert(
                key,
                ZipEntryMeta {
                    method,
                    expected_crc,
                    comp_size,
                    uncomp_size,
                    local_off,
                },
            );
        }

        Ok(Self {
            file,
            file_len,
            entries,
        })
    }

    pub fn contains(&self, key: &str) -> bool {
        self.entries.contains_key(key)
    }

    pub fn read_array(&mut self, key: &str) -> Result<NpyArray, NpzError> {
        let meta = *self
            .entries
            .get(key)
            .ok_or_else(|| NpzError::MissingArray(key.to_string()))?;
        if meta.local_off + 30 > self.file_len {
            return Err(NpzError::Zip(format!(
                "local header out of bounds for '{key}'"
            )));
        }
        self.file.seek(SeekFrom::Start(meta.local_off))?;
        let mut lfh = [0u8; 30];
        self.file.read_exact(&mut lfh)?;
        if &lfh[0..4] != b"PK\x03\x04" {
            return Err(NpzError::Zip(format!(
                "invalid local file header for '{key}'"
            )));
        }
        let lf_name_len = read_u16_le(&lfh, 26)? as u64;
        let lf_extra_len = read_u16_le(&lfh, 28)? as u64;
        let data_start = meta.local_off + 30 + lf_name_len + lf_extra_len;
        if data_start.saturating_add(meta.comp_size as u64) > self.file_len {
            return Err(NpzError::Zip(format!(
                "truncated compressed payload for '{key}'"
            )));
        }
        self.file.seek(SeekFrom::Start(data_start))?;
        let mut comp = vec![0u8; meta.comp_size];
        self.file.read_exact(&mut comp)?;

        let raw = match meta.method {
            0 => comp,
            8 => {
                let mut decoder = DeflateDecoder::new(comp.as_slice());
                let mut decompressed = Vec::with_capacity(meta.uncomp_size);
                decoder.read_to_end(&mut decompressed)?;
                decompressed
            }
            other => {
                return Err(NpzError::Zip(format!(
                    "unsupported compression method {other} for '{key}'"
                )));
            }
        };
        if raw.len() != meta.uncomp_size {
            return Err(NpzError::Zip(format!(
                "uncompressed size mismatch for '{key}': {} != {}",
                raw.len(),
                meta.uncomp_size
            )));
        }
        let crc = crc32fast::hash(&raw);
        if crc != meta.expected_crc {
            return Err(NpzError::Zip(format!(
                "CRC32 mismatch for '{key}': {crc:#010x} != {:#010x}",
                meta.expected_crc
            )));
        }
        parse_npy(key, &raw)
    }

    pub fn read_f64_vec(&mut self, key: &str) -> Result<Vec<f64>, NpzError> {
        match self.read_array(key)?.data {
            NpyData::F64(v) => Ok(v),
            other => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "float64",
                actual: match other {
                    NpyData::F32(_) => "float32",
                    NpyData::F64(_) => "float64",
                    NpyData::I64(_) => "int64",
                    NpyData::U8(_) => "uint8",
                    NpyData::Str(_) => "unicode_str",
                },
            }),
        }
    }

    pub fn read_i64_vec(&mut self, key: &str) -> Result<Vec<i64>, NpzError> {
        match self.read_array(key)?.data {
            NpyData::I64(v) => Ok(v),
            other => Err(NpzError::TypeMismatch {
                name: key.to_string(),
                expected: "int64",
                actual: match other {
                    NpyData::F32(_) => "float32",
                    NpyData::F64(_) => "float64",
                    NpyData::I64(_) => "int64",
                    NpyData::U8(_) => "uint8",
                    NpyData::Str(_) => "unicode_str",
                },
            }),
        }
    }
}
