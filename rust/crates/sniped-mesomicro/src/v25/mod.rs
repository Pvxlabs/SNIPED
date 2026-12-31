//! Pure-Rust Route B Stage 4 implementation of `MesoFM v2.5` + `Arm_S3_Exit` (`policy_version = 5`).
//!
//! Zero Python, zero PyTorch, zero external `.so` dependencies. Enforces all five Opus 5.5
//! production red lines:
//!   1. Local virtual 60s shot-clock (`arena_rem_sec`) + proactive `max_hold_sec = 1800`.
//!   2. Verbatim 12-step state-machine priority, explicit `.is_finite()` NaN/Inf guards,
//!      strict `enum Side { Long, Short }`, and separated `FEAT_ENV_FLOOR_*` vs `GATE_ENV_FLOOR_*`.
//!   3. Synchronized 72-symbol `t_barrier_ms` LOO `xsec10` + bit-exact `rwa_gap8` (EDT/EST, no NYSE holiday calendar).
//!   4. Pure `f32` forward pass, `LayerNorm(eps = 1e-5)` biased variance, `lc16[10:13] = 0`,
//!      FiLM `[gamma|beta]` split with `0.25 * tanh(beta)`, immutable `non_close_mask = [1, 0, 1, 1, 0]`,
//!      frozen `action_prior`, compile-time `P_WHIPSAW_ENTRY_MAX = 0.124354`, and hard `Result::Err`
//!      startup verification across all 4 frozen artifacts.

pub mod features;
pub mod models;
pub mod stepper;

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::kernels::regime::TS_VAL_END_MS;
use crate::npz::{NpzArchive, NpzError};

pub use features::{
    america_new_york_utcoffset_sec_v25, augment_xsec10, build_entry_film_cond_24,
    build_lifecycle_lc_clean_16, build_meso_v25_envelope_12, build_micro_prob_features_3,
    compute_loo_cross_sectional_features_10, compute_rwa_session_gap_features_8,
    compute_symbol_xsec_causal_inputs, directional_meso_v25_envelopes_and_risk,
    sanitize_lc16_zero_group_id_v25, DirectionalMesoV25Risk, SymXsecCausalSeries,
};
pub use models::{
    CausalTCNV25, EntryFiLMOutput, MesoFMV25, MesoFMV25Output, MesoV25EntryFiLMSocket,
    MesoV25LifecycleQSocket,
};
pub use stepper::{
    check_base_entry_permitted_v2, check_s3_exit_entry_permitted, check_v25_entry_permitted,
    compute_aligned_z_v25, compute_physical_sl_cap_bps, is_valid_meso_v25_entry_packet,
    is_valid_meso_v25_step_packet, simulate_unified_v25_qsocket_trade, BaseEntryCheckDiag,
    MesoV25Packet, S3ExitEntryDiag, UnifiedV25PositionStepper, V25ActionCounts, V25EntryCheckDiag,
    V25StepSettlement,
};

// ---------------------------------------------------------------------------
// Locked Compile-Time Constants & Frozen Artifact Hashes
// ---------------------------------------------------------------------------

pub const POLICY_VERSION_V4: u32 = 4;
pub const POLICY_VERSION_V5: u32 = 5;

/// Compile-time locked Sep-2026 Val (`584,305` rows, `<= 2026-10-01T00:00:00Z`)
/// empirical prevalence-matched quantile `Q_{1 - pi_val}`.
/// Entry rejection comparison is strictly `p_whipsaw > P_WHIPSAW_ENTRY_MAX`.
pub const P_WHIPSAW_ENTRY_MAX: f64 = 0.124354;

pub const EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256: &str =
    "e5e3622c10e78ef6403cd31d4d991b5f7418d0a3d08c3c1e5204f63a1cd21c79";
pub const EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256: &str =
    "0738fb1b0b11ee8737191cd0a5e29139d96f11a97c197561b88fe031311f0c60";
pub const EXPECTED_NON_CLOSE_MASK_V25: [f32; 5] = [1.0, 0.0, 1.0, 1.0, 0.0];

pub const EXPECTED_SEP2026_CAL_N_ROWS: u64 = 584_305;
pub const EXPECTED_SEP2026_CAL_N_POS: u64 = 9_706;

// Dimensions & Action Indices
pub const ACTION_HOLD_V25: usize = 0;
pub const ACTION_CLOSE_V25: usize = 1;
pub const ACTION_EXTEND_V25: usize = 2;
pub const ACTION_LOCK_V25: usize = 3;
pub const ACTION_FLIP_V25: usize = 4;
pub const NUM_ACTIONS_V25: usize = 5;

pub const H2_DIM_V25: usize = 64;
pub const Z_MESO_DIM_V25: usize = 64;
pub const Z_REGIME_DIM_V25: usize = 16;
pub const N_TF_FEAT_V25: usize = 34;
pub const N_CTX_FEAT_V25: usize = 32;
pub const N_REGIME_BASE_V25: usize = 20;
pub const N_RWA_GAP_V25: usize = 8;
pub const N_REGIME_FEAT_V25: usize = N_REGIME_BASE_V25 + N_RWA_GAP_V25; // 28
pub const N_XSEC_FEAT_V25: usize = 10;
pub const N_XSEC_AUG_V25: usize = 16;
pub const ENTRY_COND_SCALAR_DIM_V25: usize = 24;
pub const MICRO_PROB_FEAT_DIM_V25: usize = 3;
pub const LC_CLEAN_DIM_V25: usize = 16;
pub const MESO_ENV_DIM_V25: usize = 12;
pub const LIFECYCLE_STATE_DIM_V25: usize = H2_DIM_V25 + LC_CLEAN_DIM_V25 + MESO_ENV_DIM_V25; // 92

// 50x Isolated Margin & SNIPED Arena $1,000 Base Notional Physics
pub const ISOLATED_50X_MARGIN_USDT: f64 = 20.0;
pub const ISOLATED_50X_LEVERAGE: f64 = 50.0;
pub const BASE_NOTIONAL_USDT: f64 = ISOLATED_50X_MARGIN_USDT * ISOLATED_50X_LEVERAGE; // 1000.0
pub const BITGET_50X_MMR_RATE: f64 = 0.004; // 0.40% MMR ($4.00 on $1,000 notional)
pub const DISPLAY_CLIP_MARGIN_100X_USDT: f64 = 10.0;
pub const SL_HARD_CAP_MAX_BPS: f64 = 145.0;
pub const ARENA_SHOT_CLOCK_SEC: i64 = 60;
pub const MAX_WS_HEARTBEAT_GAP_SEC: i64 = 8;
pub const MAX_QUOTE_GAP_SEC: i64 = 180;
pub const MAX_MESO_PACKET_AGE_SEC: f64 = 600.0;
pub const BARRIER_FETCH_TIMEOUT_SEC: u64 = 15;

// Separate Named Envelope Floor Sets (P2-2):
// 1) Feature normalization floors for 12D `build_meso_v25_envelope_12` (4 / 6 / 4 / 6 bps)
pub const FEAT_ENV_FLOOR_MFE_Q50_15M_BPS: f64 = 4.0;
pub const FEAT_ENV_FLOOR_MFE_Q80_15M_BPS: f64 = 6.0;
pub const FEAT_ENV_FLOOR_MAE_Q80_5M_BPS: f64 = 4.0;
pub const FEAT_ENV_FLOOR_MAE_Q80_15M_BPS: f64 = 6.0;

// 2) Policy gate floors for `UnifiedV25PositionStepper` exit/lock/stall rules (4 / 6 / 10 / 6 bps)
pub const GATE_ENV_FLOOR_MFE_Q50_5M_BPS: f64 = 4.0;
pub const GATE_ENV_FLOOR_MFE_Q50_15M_BPS: f64 = 6.0;
pub const GATE_ENV_FLOOR_MFE_Q80_15M_BPS: f64 = 10.0;
pub const GATE_ENV_FLOOR_MAE_Q80_5M_BPS: f64 = 6.0;

// ---------------------------------------------------------------------------
// Strict Side Enum (P2-3: Zero `0` Representation Possible)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Side {
    #[serde(rename = "LONG")]
    Long,
    #[serde(rename = "SHORT")]
    Short,
}

impl Side {
    #[inline]
    pub const fn sign_i32(self) -> i32 {
        match self {
            Self::Long => 1,
            Self::Short => -1,
        }
    }

    #[inline]
    pub const fn sign_f32(self) -> f32 {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }

    #[inline]
    pub const fn sign_f64(self) -> f64 {
        match self {
            Self::Long => 1.0,
            Self::Short => -1.0,
        }
    }

    #[inline]
    pub const fn is_long(self) -> bool {
        matches!(self, Self::Long)
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Long => "LONG",
            Self::Short => "SHORT",
        }
    }

    #[inline]
    pub fn try_from_i32(val: i32) -> Result<Self, V25Error> {
        match val {
            1 => Ok(Self::Long),
            -1 => Ok(Self::Short),
            other => Err(V25Error::InvalidSide(format!(
                "expected strictly +1 or -1, got {other}"
            ))),
        }
    }

    #[inline]
    pub fn try_from_f32(val: f32) -> Result<Self, V25Error> {
        if !val.is_finite() {
            return Err(V25Error::InvalidSide(format!(
                "non-finite side value {val}"
            )));
        }
        if val == 1.0 {
            Ok(Self::Long)
        } else if val == -1.0 {
            Ok(Self::Short)
        } else {
            Err(V25Error::InvalidSide(format!(
                "expected strictly +1.0 or -1.0, got {val}"
            )))
        }
    }

    #[inline]
    pub fn try_from_str(s: &str) -> Result<Self, V25Error> {
        match s.trim().to_ascii_uppercase().as_str() {
            "LONG" => Ok(Self::Long),
            "SHORT" => Ok(Self::Short),
            other => Err(V25Error::InvalidSide(format!(
                "expected LONG or SHORT, got '{other}'"
            ))),
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Error Type
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum V25Error {
    #[error("Invalid side: {0}")]
    InvalidSide(String),
    #[error("Non-finite or invalid numeric input: {0}")]
    NonFiniteInput(String),
    #[error("Non-monotonic timestamp: got t_sec={t_sec} <= prev_sec={prev_sec}")]
    NonMonotonicTimestamp { t_sec: i64, prev_sec: i64 },
    #[error("Invalid quote: {0}")]
    InvalidQuote(String),
    #[error("Invalid policy configuration: {0}")]
    InvalidConfig(String),
    #[error("Frozen v2.5 component is immutable: {0}")]
    FrozenImmutable(String),
    #[error("Causal boundary violation: {0}")]
    CausalViolation(String),
    #[error("Artifact SHA-256 mismatch for {artifact}: got {actual}, expected {expected}")]
    ArtifactHashMismatch {
        artifact: String,
        actual: String,
        expected: String,
    },
    #[error("Manifest verification failed: {0}")]
    ManifestMismatch(String),
    #[error("Sep-2026 calibration verification failed: {0}")]
    CalibrationMismatch(String),
    #[error("NPZ error: {0}")]
    Npz(#[from] NpzError),
    #[error("I/O error ({path}): {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error ({context}): {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },
}

// ---------------------------------------------------------------------------
// Locked Immutable Policy Config
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CouplingV25PolicyConfig {
    pub tau_entry_usdt: f64,
    pub tau_liq50_1h: f64,
    pub tau_tox: f64,
    pub tau_whipsaw: f64,
    #[serde(default = "default_p_whipsaw_entry_max")]
    pub p_whipsaw_entry_max: f64,
    pub min_aligned_z_v25: f64,
    pub max_isolated_chase_hazard: f64,
    pub min_hold_q_eval_sec: i64,
    pub stall_eval_sec: i64,
    pub max_hold_sec: i64,
    pub k_mfe_q50_profit_gate: f64,
    pub k_mfe_q80_auto_lock: f64,
    pub k_mae_q80_5m_adverse_gate: f64,
    pub k_mae_q80_hard_sl: f64,
    pub min_sl_floor_bp: f64,
    pub lock_min_net_bp: f64,
    pub lock_retain_frac: f64,
    pub q_close_margin_usdt: f64,
    pub extend_window_sec: i64,
}

fn default_p_whipsaw_entry_max() -> f64 {
    P_WHIPSAW_ENTRY_MAX
}

impl CouplingV25PolicyConfig {
    pub fn validate(&self) -> Result<(), V25Error> {
        let min_ext = MAX_WS_HEARTBEAT_GAP_SEC + 2;
        if !(min_ext <= self.extend_window_sec && self.extend_window_sec < ARENA_SHOT_CLOCK_SEC) {
            return Err(V25Error::InvalidConfig(format!(
                "extend_window_sec={} must satisfy {} <= extend_window_sec < {}",
                self.extend_window_sec, min_ext, ARENA_SHOT_CLOCK_SEC
            )));
        }
        if !self.p_whipsaw_entry_max.is_finite()
            || !(0.0 < self.p_whipsaw_entry_max && self.p_whipsaw_entry_max < 1.0)
        {
            return Err(V25Error::InvalidConfig(format!(
                "p_whipsaw_entry_max={} must be finite in (0, 1)",
                self.p_whipsaw_entry_max
            )));
        }
        if self.max_hold_sec <= 0 || self.min_hold_q_eval_sec < 0 || self.stall_eval_sec < 0 {
            return Err(V25Error::InvalidConfig(format!(
                "invalid hold parameters: max_hold_sec={} min_hold_q_eval_sec={} stall_eval_sec={}",
                self.max_hold_sec, self.min_hold_q_eval_sec, self.stall_eval_sec
            )));
        }
        let floats = [
            ("tau_entry_usdt", self.tau_entry_usdt),
            ("tau_liq50_1h", self.tau_liq50_1h),
            ("tau_tox", self.tau_tox),
            ("tau_whipsaw", self.tau_whipsaw),
            ("min_aligned_z_v25", self.min_aligned_z_v25),
            ("max_isolated_chase_hazard", self.max_isolated_chase_hazard),
            ("k_mfe_q50_profit_gate", self.k_mfe_q50_profit_gate),
            ("k_mfe_q80_auto_lock", self.k_mfe_q80_auto_lock),
            ("k_mae_q80_5m_adverse_gate", self.k_mae_q80_5m_adverse_gate),
            ("k_mae_q80_hard_sl", self.k_mae_q80_hard_sl),
            ("min_sl_floor_bp", self.min_sl_floor_bp),
            ("lock_min_net_bp", self.lock_min_net_bp),
            ("lock_retain_frac", self.lock_retain_frac),
            ("q_close_margin_usdt", self.q_close_margin_usdt),
        ];
        for (name, val) in floats {
            if !val.is_finite() {
                return Err(V25Error::InvalidConfig(format!(
                    "non-finite policy config field '{name}': {val}"
                )));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Hard-Verified Frozen V2.5 Bundle Loader (Zero `debug_assert!`, Hard `Err`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct V25Bundle {
    pub meso_v25_npz_path: PathBuf,
    pub meso_v25_npz_sha256: String,
    pub coupling_v25_npz_path: PathBuf,
    pub coupling_v25_npz_sha256: String,
    pub manifest_path: PathBuf,
    pub calibration_path: PathBuf,
    pub meso_v25_model: MesoFMV25,
    pub entry_film_socket: MesoV25EntryFiLMSocket,
    pub lifecycle_q_socket: MesoV25LifecycleQSocket,
    pub policy_cfg: CouplingV25PolicyConfig,
}

fn read_json_file(path: &Path) -> Result<Value, V25Error> {
    let text = fs::read_to_string(path).map_err(|source| V25Error::Io {
        path: path.display().to_string(),
        source,
    })?;
    serde_json::from_str(&text).map_err(|source| V25Error::Json {
        context: path.display().to_string(),
        source,
    })
}

fn json_values_match(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => match (na.as_i64(), nb.as_i64()) {
            (Some(ia), Some(ib)) => ia == ib,
            _ => match (na.as_f64(), nb.as_f64()) {
                (Some(fa), Some(fb)) => (fa - fb).abs() <= 1e-12,
                _ => false,
            },
        },
        _ => a == b,
    }
}

fn sha256_file_hex(path: &Path) -> Result<String, V25Error> {
    let bytes = fs::read(path).map_err(|source| V25Error::Io {
        path: path.display().to_string(),
        source,
    })?;
    let digest = Sha256::digest(&bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    Ok(out)
}

/// Hard-verified startup loader for all 4 frozen Route B Stage 4 artifacts.
/// Every hash, manifest, calibration, mask, and policy check returns `Err` on mismatch
/// (NEVER `debug_assert!`, guaranteed active in `--release` builds).
pub fn load_v25_bundle(
    meso_v25_npz_path: &Path,
    coupling_v25_npz_path: &Path,
    manifest_path: &Path,
    calibration_path: &Path,
) -> Result<V25Bundle, V25Error> {
    // 1. Verify raw file SHA-256 BEFORE parsing ZIP so even EOCD/header tampering yields ArtifactHashMismatch
    let raw_meso_sha = sha256_file_hex(meso_v25_npz_path)?;
    if raw_meso_sha != EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256 {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: meso_v25_npz_path.display().to_string(),
            actual: raw_meso_sha,
            expected: EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256.to_string(),
        });
    }
    let z_meso = NpzArchive::load(meso_v25_npz_path)?;
    let meso_sha = z_meso.sha256_hex().to_string();
    if meso_sha != EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256 {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: meso_v25_npz_path.display().to_string(),
            actual: meso_sha,
            expected: EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256.to_string(),
        });
    }

    // 2. Verify raw file SHA-256 & load `coupling_v2_5_frozen.npz`
    let raw_coup_sha = sha256_file_hex(coupling_v25_npz_path)?;
    if raw_coup_sha != EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256 {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: coupling_v25_npz_path.display().to_string(),
            actual: raw_coup_sha,
            expected: EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256.to_string(),
        });
    }
    let z_coup = NpzArchive::load(coupling_v25_npz_path)?;
    let coup_sha = z_coup.sha256_hex().to_string();
    if coup_sha != EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256 {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: coupling_v25_npz_path.display().to_string(),
            actual: coup_sha,
            expected: EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256.to_string(),
        });
    }

    // 3. Parse & cross-verify `coupling_v2_5_manifest.json`
    let manifest = read_json_file(manifest_path)?;
    let man_coup_sha = manifest
        .pointer("/frozen_artifacts/coupling_v2_5_frozen.npz/sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            V25Error::ManifestMismatch(
                "missing /frozen_artifacts/coupling_v2_5_frozen.npz/sha256".to_string(),
            )
        })?;
    if man_coup_sha != coup_sha {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: "manifest.frozen_artifacts.coupling_v2_5_frozen.npz".to_string(),
            actual: man_coup_sha.to_string(),
            expected: coup_sha,
        });
    }

    let man_meso_sha = manifest
        .pointer("/upstream_frozen_backbones/mesofm_v2_5_frozen.npz")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            V25Error::ManifestMismatch(
                "missing /upstream_frozen_backbones/mesofm_v2_5_frozen.npz".to_string(),
            )
        })?;
    if man_meso_sha != meso_sha {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: "manifest.upstream_frozen_backbones.mesofm_v2_5_frozen.npz".to_string(),
            actual: man_meso_sha.to_string(),
            expected: meso_sha,
        });
    }

    // Cross-verify embedded `meta__bundle_info_json` inside `coupling_v2_5_frozen.npz`
    let bundle_info: Value = serde_json::from_str(z_coup.get_str("meta__bundle_info_json")?)
        .map_err(|source| V25Error::Json {
            context: "coupling_v2_5_frozen.npz::meta__bundle_info_json".to_string(),
            source,
        })?;
    let info_meso_sha = bundle_info
        .get("mesofm_v2_5_frozen_npz_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            V25Error::ManifestMismatch(
                "missing mesofm_v2_5_frozen_npz_sha256 in meta__bundle_info_json".to_string(),
            )
        })?;
    if info_meso_sha != meso_sha {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: "coupling_v2_5_frozen.npz::meta__bundle_info_json.mesofm_v2_5_frozen_npz_sha256"
                .to_string(),
            actual: info_meso_sha.to_string(),
            expected: meso_sha,
        });
    }

    // Cross-verify `meta__policy_config_json` in NPZ vs `locked_policy_config` in manifest
    let npz_pol_val: Value = serde_json::from_str(z_coup.get_str("meta__policy_config_json")?)
        .map_err(|source| V25Error::Json {
            context: "coupling_v2_5_frozen.npz::meta__policy_config_json".to_string(),
            source,
        })?;
    let npz_pol_obj = npz_pol_val.as_object().ok_or_else(|| {
        V25Error::ManifestMismatch("meta__policy_config_json is not a JSON object".to_string())
    })?;
    let man_pol_val = manifest.get("locked_policy_config").ok_or_else(|| {
        V25Error::ManifestMismatch("missing locked_policy_config in manifest".to_string())
    })?;
    let man_pol_obj = man_pol_val.as_object().ok_or_else(|| {
        V25Error::ManifestMismatch("locked_policy_config is not a JSON object".to_string())
    })?;
    for (k, v_npz) in npz_pol_obj {
        let Some(v_man) = man_pol_obj.get(k) else {
            return Err(V25Error::ManifestMismatch(format!(
                "manifest locked_policy_config missing NPZ key '{k}'"
            )));
        };
        if !json_values_match(v_npz, v_man) {
            return Err(V25Error::ManifestMismatch(format!(
                "policy config mismatch on key '{k}': manifest={v_man} vs npz={v_npz}"
            )));
        }
    }

    let man_pw_max = man_pol_obj
        .get("p_whipsaw_entry_max")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            V25Error::ManifestMismatch(
                "manifest locked_policy_config missing numeric p_whipsaw_entry_max".to_string(),
            )
        })?;
    if (man_pw_max - P_WHIPSAW_ENTRY_MAX).abs() > 1e-12 {
        return Err(V25Error::ManifestMismatch(format!(
            "manifest locked_policy_config.p_whipsaw_entry_max={man_pw_max} != compile-time P_WHIPSAW_ENTRY_MAX={P_WHIPSAW_ENTRY_MAX}"
        )));
    }

    let man_cal_pw = manifest
        .pointer("/sep2026_val_p_whipsaw_calibration/locked_p_whipsaw_entry_max")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            V25Error::ManifestMismatch(
                "manifest missing sep2026_val_p_whipsaw_calibration.locked_p_whipsaw_entry_max"
                    .to_string(),
            )
        })?;
    if (man_cal_pw - P_WHIPSAW_ENTRY_MAX).abs() > 1e-12 {
        return Err(V25Error::ManifestMismatch(format!(
            "manifest sep2026_val_p_whipsaw_calibration.locked_p_whipsaw_entry_max={man_cal_pw} != {P_WHIPSAW_ENTRY_MAX}"
        )));
    }
    if manifest
        .pointer("/sep2026_val_p_whipsaw_calibration/december_data_touched")
        .and_then(Value::as_bool)
        != Some(false)
    {
        return Err(V25Error::ManifestMismatch(
            "manifest sep2026_val_p_whipsaw_calibration.december_data_touched must be false"
                .to_string(),
        ));
    }

    let policy_cfg: CouplingV25PolicyConfig =
        serde_json::from_value(man_pol_val.clone()).map_err(|source| V25Error::Json {
            context: "manifest.locked_policy_config".to_string(),
            source,
        })?;
    policy_cfg.validate()?;

    // 4. Parse & cross-verify `sep2026_p_whipsaw_calibration.json`
    let cal = read_json_file(calibration_path)?;
    let cal_meso_sha = cal
        .get("mesofm_v2_5_frozen_npz_sha256")
        .and_then(Value::as_str)
        .ok_or_else(|| {
            V25Error::CalibrationMismatch(
                "missing mesofm_v2_5_frozen_npz_sha256 in sep2026_p_whipsaw_calibration.json"
                    .to_string(),
            )
        })?;
    if cal_meso_sha != meso_sha {
        return Err(V25Error::ArtifactHashMismatch {
            artifact: "sep2026_p_whipsaw_calibration.json::mesofm_v2_5_frozen_npz_sha256"
                .to_string(),
            actual: cal_meso_sha.to_string(),
            expected: meso_sha,
        });
    }
    let cal_pw = cal
        .get("locked_p_whipsaw_entry_max")
        .and_then(Value::as_f64)
        .ok_or_else(|| {
            V25Error::CalibrationMismatch(
                "missing locked_p_whipsaw_entry_max in sep2026_p_whipsaw_calibration.json"
                    .to_string(),
            )
        })?;
    if (cal_pw - P_WHIPSAW_ENTRY_MAX).abs() > 1e-12 {
        return Err(V25Error::CalibrationMismatch(format!(
            "sep2026_p_whipsaw_calibration.json locked_p_whipsaw_entry_max={cal_pw} != {P_WHIPSAW_ENTRY_MAX}"
        )));
    }
    if cal.get("december_data_touched").and_then(Value::as_bool) != Some(false) {
        return Err(V25Error::CalibrationMismatch(
            "sep2026_p_whipsaw_calibration.json december_data_touched must be false".to_string(),
        ));
    }
    let cal_n_rows = cal.get("n_rows").and_then(Value::as_u64).unwrap_or(0);
    let cal_n_pos = cal
        .get("n_positive_whipsaw_15m")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cal_max_label = cal
        .get("max_label_end_ms")
        .and_then(Value::as_i64)
        .unwrap_or(i64::MAX);
    if cal_n_rows != EXPECTED_SEP2026_CAL_N_ROWS
        || cal_n_pos != EXPECTED_SEP2026_CAL_N_POS
        || cal_max_label > TS_VAL_END_MS
    {
        return Err(V25Error::CalibrationMismatch(format!(
            "calibration provenance mismatch: n_rows={cal_n_rows} n_pos={cal_n_pos} max_label_end_ms={cal_max_label}"
        )));
    }

    // 5. Load models & verify Q-Socket mask & locked action prior
    let meso_v25_model = MesoFMV25::from_npz(&z_meso)?;
    let entry_film_socket = MesoV25EntryFiLMSocket::from_npz(&z_coup)?;
    let lifecycle_q_socket = MesoV25LifecycleQSocket::from_npz(&z_coup)?;

    if lifecycle_q_socket.non_close_mask() != EXPECTED_NON_CLOSE_MASK_V25 {
        return Err(V25Error::ManifestMismatch(format!(
            "q_sock_v25 non_close_mask {:?} != expected {:?}",
            lifecycle_q_socket.non_close_mask(),
            EXPECTED_NON_CLOSE_MASK_V25
        )));
    }
    if let Some(man_prior_arr) = manifest
        .pointer("/socket_architectures/MesoV25LifecycleQSocket/locked_action_prior")
        .and_then(Value::as_array)
    {
        if man_prior_arr.len() != NUM_ACTIONS_V25 {
            return Err(V25Error::ManifestMismatch(format!(
                "manifest locked_action_prior len {} != {}",
                man_prior_arr.len(),
                NUM_ACTIONS_V25
            )));
        }
        let prior = lifecycle_q_socket.action_prior();
        for (idx, val) in man_prior_arr.iter().enumerate() {
            let exp_p = val.as_f64().ok_or_else(|| {
                V25Error::ManifestMismatch("non-numeric entry in locked_action_prior".to_string())
            })?;
            if (f64::from(prior[idx]) - exp_p).abs() > 1e-6 {
                return Err(V25Error::ManifestMismatch(format!(
                    "action_prior[{idx}]={} != manifest {exp_p}",
                    prior[idx]
                )));
            }
        }
    }

    Ok(V25Bundle {
        meso_v25_npz_path: meso_v25_npz_path.to_path_buf(),
        meso_v25_npz_sha256: meso_sha,
        coupling_v25_npz_path: coupling_v25_npz_path.to_path_buf(),
        coupling_v25_npz_sha256: coup_sha,
        manifest_path: manifest_path.to_path_buf(),
        calibration_path: calibration_path.to_path_buf(),
        meso_v25_model,
        entry_film_socket,
        lifecycle_q_socket,
        policy_cfg,
    })
}
