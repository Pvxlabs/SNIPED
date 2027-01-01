//! Compile-time embedded frozen MesoFM v2.5 + Coupling v2.5 + MicroFM v0.4-R2 weights
//! with mandatory SHA-256 startup verification and optional `[model].bundle_dir` hot override.

use std::fs;
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use uuid::Uuid;

use crate::models::{load_shadow_bundle, ShadowBundle};
use crate::npz::{sha256_bytes, sha256_file};
use crate::plugin_abi::config::DEFAULT_CONFIG_TOML;
use crate::plugin_abi::protocol::{
    ABI_VERSION_V1, EmbeddedModelInfo, FeedProviderKind, PLUGIN_NAME, PLUGIN_VERSION,
    PluginCapabilities, PluginManifestV1, PluginRuntimeKind,
};
use crate::v25::{
    load_v25_bundle, V25Bundle, EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256,
    EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256,
};

pub const EXPECTED_MESOFM_V25_NPZ_SHA256: &str = EXPECTED_MESOFM_V25_FROZEN_NPZ_SHA256;
pub const EXPECTED_COUPLING_V25_NPZ_SHA256: &str = EXPECTED_COUPLING_V25_FROZEN_NPZ_SHA256;
pub const EXPECTED_COUPLING_V25_MANIFEST_SHA256: &str =
    "36df0d148e507f8b0df68e98411827fb753ad702c3f640475ac3e042301b656c";
pub const EXPECTED_SEP2026_CALIBRATION_SHA256: &str =
    "177f5a1902524671bb51a967828f7390fdc0fff70d00e985a7d79c4ee08a4f91";
pub const EXPECTED_MICROFM_V04_R2_SHADOW_NPZ_SHA256: &str =
    "6d1349caeddf93b4a3749ee7b3fdb02d7e661550d6c8b4acccc8f139e2379a83";

pub const FILE_MESOFM_V25_NPZ: &str = "mesofm_v2_5_frozen.npz";
pub const FILE_COUPLING_V25_NPZ: &str = "coupling_v2_5_frozen.npz";
pub const FILE_COUPLING_V25_MANIFEST: &str = "coupling_v2_5_manifest.json";
pub const FILE_SEP2026_CALIBRATION: &str = "sep2026_p_whipsaw_calibration.json";
pub const FILE_MICROFM_V04_R2_SHADOW_NPZ: &str = "shadow_v2_models_frozen.npz";

static EMBEDDED_MESOFM_V25_NPZ: &[u8] =
    include_bytes!("../../assets/frozen_v25/mesofm_v2_5_frozen.npz");
static EMBEDDED_COUPLING_V25_NPZ: &[u8] =
    include_bytes!("../../assets/frozen_v25/coupling_v2_5_frozen.npz");
static EMBEDDED_COUPLING_V25_MANIFEST: &[u8] =
    include_bytes!("../../assets/frozen_v25/coupling_v2_5_manifest.json");
static EMBEDDED_SEP2026_CALIBRATION: &[u8] =
    include_bytes!("../../assets/frozen_v25/sep2026_p_whipsaw_calibration.json");
static EMBEDDED_MICROFM_V04_R2_SHADOW_NPZ: &[u8] =
    include_bytes!("../../assets/frozen_v25/shadow_v2_models_frozen.npz");

struct EmbeddedAssetSpec {
    filename: &'static str,
    version: &'static str,
    expected_sha256: &'static str,
    bytes: &'static [u8],
}

const EMBEDDED_ASSETS: [EmbeddedAssetSpec; 5] = [
    EmbeddedAssetSpec {
        filename: FILE_MESOFM_V25_NPZ,
        version: "2.5.0",
        expected_sha256: EXPECTED_MESOFM_V25_NPZ_SHA256,
        bytes: EMBEDDED_MESOFM_V25_NPZ,
    },
    EmbeddedAssetSpec {
        filename: FILE_COUPLING_V25_NPZ,
        version: "2.5.0",
        expected_sha256: EXPECTED_COUPLING_V25_NPZ_SHA256,
        bytes: EMBEDDED_COUPLING_V25_NPZ,
    },
    EmbeddedAssetSpec {
        filename: FILE_COUPLING_V25_MANIFEST,
        version: "2.5.0",
        expected_sha256: EXPECTED_COUPLING_V25_MANIFEST_SHA256,
        bytes: EMBEDDED_COUPLING_V25_MANIFEST,
    },
    EmbeddedAssetSpec {
        filename: FILE_SEP2026_CALIBRATION,
        version: "2.5.0",
        expected_sha256: EXPECTED_SEP2026_CALIBRATION_SHA256,
        bytes: EMBEDDED_SEP2026_CALIBRATION,
    },
    EmbeddedAssetSpec {
        filename: FILE_MICROFM_V04_R2_SHADOW_NPZ,
        version: "0.4-r2",
        expected_sha256: EXPECTED_MICROFM_V04_R2_SHADOW_NPZ_SHA256,
        bytes: EMBEDDED_MICROFM_V04_R2_SHADOW_NPZ,
    },
];

/// Verifies all 5 compile-time `include_bytes!` frozen assets against their locked SHA-256 digests.
pub fn verify_embedded_assets() -> Result<Vec<EmbeddedModelInfo>, String> {
    let mut infos = Vec::with_capacity(EMBEDDED_ASSETS.len());
    for spec in &EMBEDDED_ASSETS {
        if spec.bytes.is_empty() {
            return Err(format!(
                "EMBEDDED_MODEL_EMPTY: `{}` has zero bytes",
                spec.filename
            ));
        }
        let actual_sha = sha256_bytes(spec.bytes);
        if actual_sha != spec.expected_sha256 {
            return Err(format!(
                "EMBEDDED_MODEL_SHA256_MISMATCH: `{}` actual={} expected={}",
                spec.filename, actual_sha, spec.expected_sha256
            ));
        }
        infos.push(EmbeddedModelInfo {
            name: spec.filename.to_string(),
            version: spec.version.to_string(),
            sha256: actual_sha,
            size_bytes: spec.bytes.len() as u64,
        });
    }
    Ok(infos)
}

/// Builds the `--describe` [`PluginManifestV1`] after performing full SHA-256 verification
/// across all 5 embedded frozen model files.
pub fn build_plugin_manifest() -> Result<PluginManifestV1, String> {
    let embedded_models = verify_embedded_assets()?;
    Ok(PluginManifestV1 {
        abi_version: ABI_VERSION_V1.to_string(),
        name: PLUGIN_NAME.to_string(),
        version: PLUGIN_VERSION.to_string(),
        runtime: PluginRuntimeKind::NativeBinary,
        feed_provider: FeedProviderKind::PluginInternal,
        embedded_models,
        capabilities: PluginCapabilities {
            hot_reload_config: true,
            graceful_drain: true,
            state_handoff: true,
        },
        default_config_toml: Some(DEFAULT_CONFIG_TOML.to_string()),
    })
}

/// Verifies all 5 frozen model files inside an external `[model].bundle_dir` against their
/// locked SHA-256 digests. Fails closed on missing files, non-files, or any hash mismatch.
pub fn verify_external_bundle_dir(bundle_dir: &Path) -> Result<Vec<EmbeddedModelInfo>, String> {
    if !bundle_dir.is_dir() {
        return Err(format!(
            "EXTERNAL_BUNDLE_DIR_NOT_FOUND: `{}` is missing or not a directory",
            bundle_dir.display()
        ));
    }
    let mut infos = Vec::with_capacity(EMBEDDED_ASSETS.len());
    for spec in &EMBEDDED_ASSETS {
        let path = bundle_dir.join(spec.filename);
        let meta = fs::metadata(&path).map_err(|e| {
            format!(
                "EXTERNAL_BUNDLE_FILE_MISSING: `{}` is not accessible ({e})",
                path.display()
            )
        })?;
        if !meta.is_file() {
            return Err(format!(
                "EXTERNAL_BUNDLE_INVALID_FILE: `{}` is not a regular file",
                path.display()
            ));
        }
        let actual_sha = sha256_file(&path).map_err(|e| {
            format!(
                "EXTERNAL_BUNDLE_READ_FAILED: failed hashing `{}` ({e})",
                path.display()
            )
        })?;
        if actual_sha != spec.expected_sha256 {
            return Err(format!(
                "EXTERNAL_BUNDLE_SHA256_MISMATCH: `{}` actual={} expected={}",
                path.display(),
                actual_sha,
                spec.expected_sha256
            ));
        }
        infos.push(EmbeddedModelInfo {
            name: spec.filename.to_string(),
            version: spec.version.to_string(),
            sha256: actual_sha,
            size_bytes: meta.len(),
        });
    }
    Ok(infos)
}

struct EphemeralBundleDir(PathBuf);

impl Drop for EphemeralBundleDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Clone)]
pub struct LoadedPluginBundles {
    pub shadow_bundle: Arc<ShadowBundle>,
    pub v25_bundle: Arc<V25Bundle>,
    pub source_label: String,
    pub active_bundle_sha256: String,
    pub verified_models: Vec<EmbeddedModelInfo>,
}

/// Performs mandatory embedded SHA-256 self-check, then loads `ShadowBundle` (`MicroFM v0.4-R2` +
/// companion `MesoFM v2` + `RidgeScorer`) and `V25Bundle` (`MesoFM v2.5` + `Coupling v2.5` +
/// `Sep-2026 p_whipsaw calibration`) either from `bundle_dir` (if provided) or from the embedded
/// compile-time bytes.
pub fn load_verified_bundles(bundle_dir: Option<&Path>) -> Result<LoadedPluginBundles, String> {
    let embedded_infos = verify_embedded_assets()?;

    if let Some(dir) = bundle_dir {
        let external_infos = verify_external_bundle_dir(dir)?;
        let shadow = load_shadow_bundle(
            &dir.join(FILE_MICROFM_V04_R2_SHADOW_NPZ),
            None,
            Some(&dir.join("meso_universe_omd72.json")),
        )?;
        let v25 = load_v25_bundle(
            &dir.join(FILE_MESOFM_V25_NPZ),
            &dir.join(FILE_COUPLING_V25_NPZ),
            &dir.join(FILE_COUPLING_V25_MANIFEST),
            &dir.join(FILE_SEP2026_CALIBRATION),
        )
        .map_err(|e| format!("EXTERNAL_V25_BUNDLE_VERIFY_FAILED: {e}"))?;
        let active_sha = v25.meso_v25_npz_sha256.clone();
        return Ok(LoadedPluginBundles {
            shadow_bundle: Arc::new(shadow),
            v25_bundle: Arc::new(v25),
            source_label: format!("external_bundle_dir:{}", dir.display()),
            active_bundle_sha256: active_sha,
            verified_models: external_infos,
        });
    }

    let staging_dir = std::env::temp_dir().join(format!(
        "orion-mesomicro-embedded-{}-{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("EMBEDDED_STAGE_MKDIR_FAILED: {e}"))?;
    #[cfg(unix)]
    {
        let _ = fs::set_permissions(&staging_dir, fs::Permissions::from_mode(0o700));
    }
    let _cleanup_guard = EphemeralBundleDir(staging_dir.clone());

    for spec in &EMBEDDED_ASSETS {
        let dst = staging_dir.join(spec.filename);
        fs::write(&dst, spec.bytes)
            .map_err(|e| format!("EMBEDDED_STAGE_WRITE_FAILED ({}): {e}", dst.display()))?;
    }

    let shadow = load_shadow_bundle(
        &staging_dir.join(FILE_MICROFM_V04_R2_SHADOW_NPZ),
        None,
        None,
    )?;
    let v25 = load_v25_bundle(
        &staging_dir.join(FILE_MESOFM_V25_NPZ),
        &staging_dir.join(FILE_COUPLING_V25_NPZ),
        &staging_dir.join(FILE_COUPLING_V25_MANIFEST),
        &staging_dir.join(FILE_SEP2026_CALIBRATION),
    )
    .map_err(|e| format!("EMBEDDED_V25_BUNDLE_VERIFY_FAILED: {e}"))?;

    let active_sha = v25.meso_v25_npz_sha256.clone();
    Ok(LoadedPluginBundles {
        shadow_bundle: Arc::new(shadow),
        v25_bundle: Arc::new(v25),
        source_label: "embedded".to_string(),
        active_bundle_sha256: active_sha,
        verified_models: embedded_infos,
    })
}
