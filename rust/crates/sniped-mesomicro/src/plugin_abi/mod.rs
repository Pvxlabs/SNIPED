//! Terminal V2 "Orion Strategy Plugin ABI v1" (`orion.plugin.v1`) pure-Rust single-binary
//! hot-swappable plugin wrapper for `MesoFM v2.5 + MicroFM v0.4-R2 + Arm_S3_Exit` (`policy_version = 5`).
//!
//! Reuses the untouched `sniped-mesomicro` v2.5 neural backbones, 72-symbol synchronized
//! `t_barrier_ms` LOO `xsec10` barrier, and 12-step `UnifiedV25PositionStepper`, paired with
//! `sniped-market`'s 6-shard Bitget V2 public WebSocket/REST feed and strict risk guardrails.

pub mod bundle;
pub mod config;
pub mod engine;
pub mod protocol;
pub mod risk;

pub use bundle::{
    build_plugin_manifest, load_verified_bundles, verify_embedded_assets, verify_external_bundle_dir,
    LoadedPluginBundles, EXPECTED_COUPLING_V25_MANIFEST_SHA256, EXPECTED_COUPLING_V25_NPZ_SHA256,
    EXPECTED_MESOFM_V25_NPZ_SHA256, EXPECTED_MICROFM_V04_R2_SHADOW_NPZ_SHA256,
    EXPECTED_SEP2026_CALIBRATION_SHA256,
};
pub use config::{
    FeedSection, ModelSection, PluginConfig, RiskSection, StrategySection, DEFAULT_CONFIG_TOML,
};
pub use engine::{run_plugin_stdio_loop, PluginCliMode, parse_plugin_cli_args};
pub use protocol::{
    ABI_VERSION_V1, EmbeddedModelInfo, FeedProviderKind, HostToPluginMessage, PLUGIN_NAME,
    PLUGIN_VERSION, PluginCapabilities, PluginManifestV1, PluginPositionSnapshot,
    PluginRuntimeKind, PluginToHostMessage, canonical_bitget_perp_symbol, encode_ndjson_line,
    resolve_omd72_symbol, symbols_match_cross_venue,
};
pub use risk::{EntryRiskVerdict, PortfolioRiskManager, TrackedPosition};
