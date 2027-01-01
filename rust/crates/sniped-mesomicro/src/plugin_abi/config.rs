//! Canonical 4-section (`[strategy]`, `[model]`, `[feed]`, `[risk]`) `config.toml` parser,
//! strict fail-closed validator, and hot-reload compatibility guard.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use sniped_core::{FeeGroup, Symbol};

use crate::plugin_abi::protocol::{
    FeedProviderKind, canonical_bitget_perp_symbol, resolve_omd72_symbol,
};
use crate::universe::{CLIENT_POLICY_VERSION_V5, TRACK_ARM_S3_EXIT_V25};
use crate::v25::P_WHIPSAW_ENTRY_MAX;

pub const DEFAULT_CONFIG_TOML: &str = include_str!("../../config/mesofm-v2.5.config.toml");

pub const REQUIRED_MESO_WARMUP_1M_BARS: usize = 10_800;
pub const MIN_MICRO_WARMUP_1S_BARS: usize = 65;
pub const MAX_MICRO_WARMUP_1S_BARS: usize = 360;
pub const STRATEGY_MAX_SPREAD_CAP_BPS: f64 = 4.5;
pub const STRATEGY_MAX_VOL_15S_CAP_BPS: f64 = 60.0;

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawConfigDocument {
    #[serde(default)]
    strategy: StrategySection,
    #[serde(default)]
    model: ModelSection,
    #[serde(default)]
    feed: FeedSection,
    #[serde(default)]
    risk: RiskSection,
    // Tolerate optional Terminal V2 host envelope sections when injected by runnerd:
    #[serde(default)]
    meta: Option<toml::Value>,
    #[serde(default)]
    plugin: Option<toml::Value>,
    #[serde(default)]
    feeds: Option<toml::Value>,
    #[serde(default)]
    execution: Option<toml::Value>,
    #[serde(default)]
    params: Option<toml::Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StrategySection {
    #[serde(default = "default_strategy_name")]
    pub name: String,
    #[serde(default = "default_strategy_version")]
    pub version: String,
    #[serde(default = "default_policy_version")]
    pub policy_version: u32,
    #[serde(default = "default_track")]
    pub track: String,
    #[serde(default = "default_directional_bias")]
    pub directional_bias: String,
    #[serde(default = "default_eval_interval_ms")]
    pub eval_interval_ms: u64,
    #[serde(default = "default_heartbeat_interval_ms")]
    pub heartbeat_interval_ms: u64,
    #[serde(default = "default_cooldown_after_exit_sec")]
    pub cooldown_after_exit_sec: f64,
    #[serde(default = "default_max_vol_15s_bps")]
    pub max_vol_15s_bps: f64,
    #[serde(default = "default_close_retry_cooldown_ms")]
    pub close_retry_cooldown_ms: u64,
    #[serde(default = "default_pending_fill_timeout_ms")]
    pub pending_fill_timeout_ms: u64,
}

fn default_strategy_name() -> String {
    "orion-mesomicro-v2.5".to_string()
}
fn default_strategy_version() -> String {
    "2.5.0".to_string()
}
const fn default_policy_version() -> u32 {
    CLIENT_POLICY_VERSION_V5
}
fn default_track() -> String {
    TRACK_ARM_S3_EXIT_V25.to_string()
}
fn default_directional_bias() -> String {
    "BOTH".to_string()
}
const fn default_eval_interval_ms() -> u64 {
    1_000
}
const fn default_heartbeat_interval_ms() -> u64 {
    5_000
}
const fn default_cooldown_after_exit_sec() -> f64 {
    10.0
}
const fn default_max_vol_15s_bps() -> f64 {
    55.0
}
const fn default_close_retry_cooldown_ms() -> u64 {
    5_000
}
const fn default_pending_fill_timeout_ms() -> u64 {
    15_000
}

impl Default for StrategySection {
    fn default() -> Self {
        Self {
            name: default_strategy_name(),
            version: default_strategy_version(),
            policy_version: default_policy_version(),
            track: default_track(),
            directional_bias: default_directional_bias(),
            eval_interval_ms: default_eval_interval_ms(),
            heartbeat_interval_ms: default_heartbeat_interval_ms(),
            cooldown_after_exit_sec: default_cooldown_after_exit_sec(),
            max_vol_15s_bps: default_max_vol_15s_bps(),
            close_retry_cooldown_ms: default_close_retry_cooldown_ms(),
            pending_fill_timeout_ms: default_pending_fill_timeout_ms(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSection {
    #[serde(default)]
    pub bundle_dir: Option<PathBuf>,
    #[serde(default = "default_true")]
    pub verify_sha256: bool,
    #[serde(default = "default_p_whipsaw_max")]
    pub expected_p_whipsaw_entry_max: f64,
}

const fn default_true() -> bool {
    true
}
const fn default_p_whipsaw_max() -> f64 {
    P_WHIPSAW_ENTRY_MAX
}

impl Default for ModelSection {
    fn default() -> Self {
        Self {
            bundle_dir: None,
            verify_sha256: true,
            expected_p_whipsaw_entry_max: P_WHIPSAW_ENTRY_MAX,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeedSection {
    #[serde(default = "default_feed_provider")]
    pub provider: String,
    #[serde(default = "default_venue")]
    pub venue: String,
    #[serde(default = "default_market")]
    pub market: String,
    #[serde(default)]
    pub product_type: Option<String>,
    #[serde(default = "default_observe_universe")]
    pub observe_universe: String,
    #[serde(default = "default_timeframes")]
    pub timeframes: Vec<String>,
    #[serde(default = "default_trade_symbols")]
    pub trade_symbols: Vec<String>,
    #[serde(default)]
    pub symbols: Option<Vec<String>>,
    #[serde(default = "default_bitget_ws_url")]
    pub ws_url: String,
    #[serde(default = "default_bitget_rest_url")]
    pub rest_base_url: String,
    #[serde(default = "default_true")]
    pub ws_enabled: bool,
    #[serde(default = "default_true")]
    pub meso_fetch_network: bool,
    #[serde(default = "default_warmup_1m_bars")]
    pub warmup_1m_bars: usize,
    #[serde(default = "default_min_meso_active_symbols")]
    pub min_meso_active_symbols: usize,
    #[serde(default = "default_min_micro_warmup_bars")]
    pub min_micro_warmup_bars: usize,
    #[serde(default)]
    pub seed_1m_npz: Option<PathBuf>,
    #[serde(default)]
    pub tail_dir: Option<PathBuf>,
}

fn default_feed_provider() -> String {
    "plugin_internal".to_string()
}
fn default_venue() -> String {
    "BITGET".to_string()
}
fn default_market() -> String {
    "PERP".to_string()
}
fn default_observe_universe() -> String {
    "OMD-72".to_string()
}
fn default_timeframes() -> Vec<String> {
    vec!["1m".to_string(), "5m".to_string()]
}
fn default_trade_symbols() -> Vec<String> {
    vec![
        "BTCUSDT.P".to_string(),
        "ETHUSDT.P".to_string(),
        "SOLUSDT.P".to_string(),
        "NVDAUSDT.P".to_string(),
        "TSLAUSDT.P".to_string(),
        "XAUUSDT.P".to_string(),
    ]
}
fn default_bitget_ws_url() -> String {
    "wss://ws.bitget.com/v2/ws/public".to_string()
}
fn default_bitget_rest_url() -> String {
    "https://api.bitget.com".to_string()
}
const fn default_warmup_1m_bars() -> usize {
    REQUIRED_MESO_WARMUP_1M_BARS
}
const fn default_min_meso_active_symbols() -> usize {
    48
}
const fn default_min_micro_warmup_bars() -> usize {
    MIN_MICRO_WARMUP_1S_BARS
}

impl Default for FeedSection {
    fn default() -> Self {
        Self {
            provider: default_feed_provider(),
            venue: default_venue(),
            market: default_market(),
            product_type: None,
            observe_universe: default_observe_universe(),
            timeframes: default_timeframes(),
            trade_symbols: default_trade_symbols(),
            symbols: None,
            ws_url: default_bitget_ws_url(),
            rest_base_url: default_bitget_rest_url(),
            ws_enabled: true,
            meso_fetch_network: true,
            warmup_1m_bars: default_warmup_1m_bars(),
            min_meso_active_symbols: default_min_meso_active_symbols(),
            min_micro_warmup_bars: default_min_micro_warmup_bars(),
            seed_1m_npz: None,
            tail_dir: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RiskSection {
    #[serde(default = "default_order_notional_usdt")]
    pub default_order_notional_usdt: f64,
    #[serde(default = "default_max_position_notional_usdt")]
    pub max_position_notional_usdt: f64,
    #[serde(default = "default_max_total_notional_usdt")]
    pub max_total_notional_usdt: f64,
    #[serde(default = "default_max_open_positions")]
    pub max_open_positions: usize,
    #[serde(default = "default_max_daily_drawdown_usdt")]
    pub max_daily_drawdown_usdt: f64,
    #[serde(default = "default_stale_feed_ms")]
    pub stale_feed_ms: u64,
    #[serde(default = "default_max_spread_bps")]
    pub max_spread_bps: f64,
    #[serde(default = "default_bitget_fee_tier")]
    pub bitget_fee_tier: String,
    #[serde(default = "default_max_fee_group_a")]
    pub max_taker_fee_bps_group_a: f64,
    #[serde(default = "default_max_fee_group_b")]
    pub max_taker_fee_bps_group_b: f64,
    #[serde(default = "default_max_fee_group_c")]
    pub max_taker_fee_bps_group_c: f64,
    #[serde(default = "default_max_roundtrip_cost_bps")]
    pub max_roundtrip_cost_bps: f64,
    #[serde(default = "default_min_edge_over_cost_bps")]
    pub min_edge_over_cost_bps: f64,
    #[serde(default)]
    pub kill_switch: bool,
}

const fn default_order_notional_usdt() -> f64 {
    100.0
}
const fn default_max_position_notional_usdt() -> f64 {
    250.0
}
const fn default_max_total_notional_usdt() -> f64 {
    500.0
}
const fn default_max_open_positions() -> usize {
    2
}
const fn default_max_daily_drawdown_usdt() -> f64 {
    25.0
}
const fn default_stale_feed_ms() -> u64 {
    5_000
}
const fn default_max_spread_bps() -> f64 {
    4.0
}
fn default_bitget_fee_tier() -> String {
    "VIP0_TAKER".to_string()
}
const fn default_max_fee_group_a() -> f64 {
    1.50
}
const fn default_max_fee_group_b() -> f64 {
    2.00
}
const fn default_max_fee_group_c() -> f64 {
    0.65
}
const fn default_max_roundtrip_cost_bps() -> f64 {
    7.50
}
const fn default_min_edge_over_cost_bps() -> f64 {
    1.00
}

impl Default for RiskSection {
    fn default() -> Self {
        Self {
            default_order_notional_usdt: default_order_notional_usdt(),
            max_position_notional_usdt: default_max_position_notional_usdt(),
            max_total_notional_usdt: default_max_total_notional_usdt(),
            max_open_positions: default_max_open_positions(),
            max_daily_drawdown_usdt: default_max_daily_drawdown_usdt(),
            stale_feed_ms: default_stale_feed_ms(),
            max_spread_bps: default_max_spread_bps(),
            bitget_fee_tier: default_bitget_fee_tier(),
            max_taker_fee_bps_group_a: default_max_fee_group_a(),
            max_taker_fee_bps_group_b: default_max_fee_group_b(),
            max_taker_fee_bps_group_c: default_max_fee_group_c(),
            max_roundtrip_cost_bps: default_max_roundtrip_cost_bps(),
            min_edge_over_cost_bps: default_min_edge_over_cost_bps(),
            kill_switch: false,
        }
    }
}

impl RiskSection {
    pub fn max_fee_bps_for_group(&self, group: FeeGroup) -> f64 {
        match group {
            FeeGroup::A => self.max_taker_fee_bps_group_a,
            FeeGroup::B => self.max_taker_fee_bps_group_b,
            FeeGroup::C => self.max_taker_fee_bps_group_c,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PluginConfig {
    pub strategy: StrategySection,
    pub model: ModelSection,
    pub feed: FeedSection,
    pub risk: RiskSection,
    pub feed_provider: FeedProviderKind,
    /// Ordered deduplicated list of whitelisted trade symbols (`[feed].trade_symbols`).
    pub trade_whitelist: Vec<Symbol>,
    /// Preserves the caller's configured wire symbol per OMD-72 `Symbol` (defaults to `<BASE>USDT.P`).
    pub wire_symbols: HashMap<Symbol, String>,
}

impl PluginConfig {
    pub fn parse_toml(raw: &str) -> Result<Self, String> {
        if raw.trim().is_empty() {
            return Self::parse_toml(DEFAULT_CONFIG_TOML);
        }
        let doc: RawConfigDocument =
            toml::from_str(raw).map_err(|e| format!("INVALID_PLUGIN_CONFIG_TOML: {e}"))?;
        let _ = (
            &doc.meta,
            &doc.plugin,
            &doc.feeds,
            &doc.execution,
            &doc.params,
        );

        let mut cfg = Self {
            strategy: doc.strategy,
            model: doc.model,
            feed: doc.feed,
            risk: doc.risk,
            feed_provider: FeedProviderKind::PluginInternal,
            trade_whitelist: Vec::new(),
            wire_symbols: HashMap::new(),
        };
        cfg.validate_and_normalize()?;
        Ok(cfg)
    }

    pub fn is_trade_symbol_allowed(&self, sym: Symbol) -> bool {
        self.trade_whitelist.contains(&sym)
    }

    pub fn wire_symbol_for(&self, sym: Symbol) -> String {
        self.wire_symbols
            .get(&sym)
            .cloned()
            .unwrap_or_else(|| canonical_bitget_perp_symbol(sym))
    }

    fn validate_and_normalize(&mut self) -> Result<(), String> {
        // 1. [strategy]
        if self.strategy.name.trim().is_empty() {
            return Err("INVALID_STRATEGY_CONFIG: [strategy].name cannot be empty".to_string());
        }
        if self.strategy.policy_version != CLIENT_POLICY_VERSION_V5 {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].policy_version must be {CLIENT_POLICY_VERSION_V5} (got {})",
                self.strategy.policy_version
            ));
        }
        if self.strategy.track.trim() != TRACK_ARM_S3_EXIT_V25 {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].track must be `{TRACK_ARM_S3_EXIT_V25}` (got `{}`)",
                self.strategy.track
            ));
        }
        let bias = self.strategy.directional_bias.trim().to_ascii_uppercase();
        if !matches!(bias.as_str(), "BOTH" | "LONG_ONLY" | "SHORT_ONLY") {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].directional_bias `{bias}` must be BOTH, LONG_ONLY, or SHORT_ONLY"
            ));
        }
        self.strategy.directional_bias = bias;

        if !(50..=10_000).contains(&self.strategy.eval_interval_ms) {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].eval_interval_ms={} must be in 50..=10000",
                self.strategy.eval_interval_ms
            ));
        }
        if !(100..=60_000).contains(&self.strategy.heartbeat_interval_ms) {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].heartbeat_interval_ms={} must be in 100..=60000",
                self.strategy.heartbeat_interval_ms
            ));
        }
        if !self.strategy.cooldown_after_exit_sec.is_finite()
            || !(0.0..=3_600.0).contains(&self.strategy.cooldown_after_exit_sec)
        {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].cooldown_after_exit_sec={} must be finite in 0..=3600",
                self.strategy.cooldown_after_exit_sec
            ));
        }
        if !self.strategy.max_vol_15s_bps.is_finite()
            || self.strategy.max_vol_15s_bps <= 0.0
            || self.strategy.max_vol_15s_bps > STRATEGY_MAX_VOL_15S_CAP_BPS
        {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].max_vol_15s_bps={} must be in (0, {STRATEGY_MAX_VOL_15S_CAP_BPS}]",
                self.strategy.max_vol_15s_bps
            ));
        }
        if !(250..=60_000).contains(&self.strategy.close_retry_cooldown_ms) {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].close_retry_cooldown_ms={} must be in 250..=60000",
                self.strategy.close_retry_cooldown_ms
            ));
        }
        if !(1_000..=120_000).contains(&self.strategy.pending_fill_timeout_ms) {
            return Err(format!(
                "INVALID_STRATEGY_CONFIG: [strategy].pending_fill_timeout_ms={} must be in 1000..=120000",
                self.strategy.pending_fill_timeout_ms
            ));
        }

        // 2. [model]
        if !self.model.verify_sha256 {
            return Err(
                "INVALID_MODEL_CONFIG: [model].verify_sha256 cannot be disabled (must be true)"
                    .to_string(),
            );
        }
        if !self.model.expected_p_whipsaw_entry_max.is_finite()
            || (self.model.expected_p_whipsaw_entry_max - P_WHIPSAW_ENTRY_MAX).abs() > 1e-12
        {
            return Err(format!(
                "INVALID_MODEL_CONFIG: [model].expected_p_whipsaw_entry_max={} must equal locked {P_WHIPSAW_ENTRY_MAX}",
                self.model.expected_p_whipsaw_entry_max
            ));
        }
        if let Some(ref dir) = self.model.bundle_dir {
            if dir.as_os_str().is_empty() {
                return Err("INVALID_MODEL_CONFIG: [model].bundle_dir cannot be empty".to_string());
            }
        }

        // 3. [feed]
        self.feed_provider = FeedProviderKind::parse_canonical(&self.feed.provider).ok_or_else(
            || {
                format!(
                    "INVALID_FEED_CONFIG: [feed].provider `{}` must be plugin_internal or terminal_host",
                    self.feed.provider
                )
            },
        )?;
        if !self.feed.venue.trim().eq_ignore_ascii_case("BITGET") {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].venue `{}` must be BITGET for OMD-72 MesoFM v2.5",
                self.feed.venue
            ));
        }
        let market_eff = self
            .feed
            .product_type
            .as_deref()
            .unwrap_or(&self.feed.market)
            .trim()
            .to_ascii_uppercase();
        if !matches!(
            market_eff.as_str(),
            "PERP" | "PERPETUAL" | "SWAP" | "FUTURES"
        ) {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].market `{market_eff}` must be PERP"
            ));
        }
        if !self
            .feed
            .observe_universe
            .trim()
            .eq_ignore_ascii_case("OMD-72")
        {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].observe_universe `{}` must be `OMD-72` (72-symbol LOO xsec10 required)",
                self.feed.observe_universe
            ));
        }
        if self.feed.warmup_1m_bars != REQUIRED_MESO_WARMUP_1M_BARS {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].warmup_1m_bars={} must equal {REQUIRED_MESO_WARMUP_1M_BARS}",
                self.feed.warmup_1m_bars
            ));
        }
        if !(1..=Symbol::ALL.len()).contains(&self.feed.min_meso_active_symbols) {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].min_meso_active_symbols={} must be in 1..={}",
                self.feed.min_meso_active_symbols,
                Symbol::ALL.len()
            ));
        }
        if !(MIN_MICRO_WARMUP_1S_BARS..=MAX_MICRO_WARMUP_1S_BARS)
            .contains(&self.feed.min_micro_warmup_bars)
        {
            return Err(format!(
                "INVALID_FEED_CONFIG: [feed].min_micro_warmup_bars={} must be in {MIN_MICRO_WARMUP_1S_BARS}..={MAX_MICRO_WARMUP_1S_BARS}",
                self.feed.min_micro_warmup_bars
            ));
        }

        // 4. [risk]
        let r = &self.risk;
        for (name, val) in [
            ("default_order_notional_usdt", r.default_order_notional_usdt),
            ("max_position_notional_usdt", r.max_position_notional_usdt),
            ("max_total_notional_usdt", r.max_total_notional_usdt),
            ("max_daily_drawdown_usdt", r.max_daily_drawdown_usdt),
            ("max_spread_bps", r.max_spread_bps),
            ("max_taker_fee_bps_group_a", r.max_taker_fee_bps_group_a),
            ("max_taker_fee_bps_group_b", r.max_taker_fee_bps_group_b),
            ("max_taker_fee_bps_group_c", r.max_taker_fee_bps_group_c),
            ("max_roundtrip_cost_bps", r.max_roundtrip_cost_bps),
            ("min_edge_over_cost_bps", r.min_edge_over_cost_bps),
        ] {
            if !val.is_finite() {
                return Err(format!(
                    "INVALID_RISK_CONFIG: [risk].{name} must be finite (got {val})"
                ));
            }
        }
        if r.default_order_notional_usdt <= 0.0
            || r.max_position_notional_usdt < r.default_order_notional_usdt
            || r.max_total_notional_usdt < r.max_position_notional_usdt
        {
            return Err(format!(
                "INVALID_RISK_CONFIG: notional hierarchy violated (0 < default_order_notional_usdt ({}) <= max_position_notional_usdt ({}) <= max_total_notional_usdt ({}))",
                r.default_order_notional_usdt,
                r.max_position_notional_usdt,
                r.max_total_notional_usdt
            ));
        }
        if !(1..=Symbol::ALL.len()).contains(&r.max_open_positions) {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].max_open_positions={} must be in 1..={}",
                r.max_open_positions,
                Symbol::ALL.len()
            ));
        }
        if r.max_daily_drawdown_usdt <= 0.0 {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].max_daily_drawdown_usdt={} must be > 0",
                r.max_daily_drawdown_usdt
            ));
        }
        if !(250..=120_000).contains(&r.stale_feed_ms) {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].stale_feed_ms={} must be in 250..=120000",
                r.stale_feed_ms
            ));
        }
        if r.max_spread_bps <= 0.0 || r.max_spread_bps > STRATEGY_MAX_SPREAD_CAP_BPS {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].max_spread_bps={} must be in (0, {STRATEGY_MAX_SPREAD_CAP_BPS}]",
                r.max_spread_bps
            ));
        }
        if r.bitget_fee_tier.trim().is_empty() {
            return Err("INVALID_RISK_CONFIG: [risk].bitget_fee_tier cannot be empty".to_string());
        }
        for (grp_label, cap) in [
            ("A", r.max_taker_fee_bps_group_a),
            ("B", r.max_taker_fee_bps_group_b),
            ("C", r.max_taker_fee_bps_group_c),
        ] {
            if !(0.0 < cap && cap <= 20.0) {
                return Err(format!(
                    "INVALID_RISK_CONFIG: [risk].max_taker_fee_bps_group_{}={} must be in (0, 20]",
                    grp_label.to_ascii_lowercase(),
                    cap
                ));
            }
        }
        if !(0.0 < r.max_roundtrip_cost_bps && r.max_roundtrip_cost_bps <= 50.0) {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].max_roundtrip_cost_bps={} must be in (0, 50]",
                r.max_roundtrip_cost_bps
            ));
        }
        if !(0.0..=50.0).contains(&r.min_edge_over_cost_bps) {
            return Err(format!(
                "INVALID_RISK_CONFIG: [risk].min_edge_over_cost_bps={} must be in 0..=50",
                r.min_edge_over_cost_bps
            ));
        }

        // 5. Resolve `[feed].trade_symbols` whitelist & verify Bitget fee-tier / cost guardrails
        let raw_list = if !self.feed.trade_symbols.is_empty() {
            &self.feed.trade_symbols
        } else if let Some(ref alt) = self.feed.symbols {
            alt
        } else {
            &self.feed.trade_symbols
        };

        let mut whitelist = Vec::with_capacity(raw_list.len());
        let mut seen = HashSet::with_capacity(raw_list.len());
        let mut wire_map = HashMap::with_capacity(raw_list.len());

        for raw_sym in raw_list {
            let trimmed = raw_sym.trim();
            let sym = resolve_omd72_symbol(trimmed)
                .map_err(|e| format!("INVALID_FEED_CONFIG: [feed].trade_symbols: {e}"))?;
            let fee_grp = sym.fee_group();
            let sym_fee_bp = fee_grp.taker_fee_bps();
            let grp_cap_bp = self.risk.max_fee_bps_for_group(fee_grp);
            if sym_fee_bp > grp_cap_bp + 1e-9 {
                return Err(format!(
                    "FEE_TIER_GUARDRAIL_VIOLATION: symbol `{trimmed}` (group {fee_grp}, Bitget taker fee {sym_fee_bp:.2} bps/side) exceeds [risk] group cap {grp_cap_bp:.2} bps/side"
                ));
            }
            let rt_fee_bp = fee_grp.round_trip_fee_bps();
            if rt_fee_bp > self.risk.max_roundtrip_cost_bps + 1e-9 {
                return Err(format!(
                    "COST_GUARDRAIL_VIOLATION: symbol `{trimmed}` round-trip fee {rt_fee_bp:.2} bps exceeds [risk].max_roundtrip_cost_bps {:.2} bps",
                    self.risk.max_roundtrip_cost_bps
                ));
            }
            if seen.insert(sym) {
                whitelist.push(sym);
                wire_map.insert(sym, trimmed.to_string());
            }
        }
        self.trade_whitelist = whitelist;
        self.wire_symbols = wire_map;
        Ok(())
    }

    /// Validates that `next` can be hot-reloaded in-place via `ReloadConfig` without requiring
    /// a standby binary/bundle cutover.
    pub fn validate_hot_reload(&self, next: &Self) -> Result<(), String> {
        if self.model.bundle_dir != next.model.bundle_dir {
            return Err(
                "HOT_RELOAD_REJECTED: changing [model].bundle_dir requires standby hot-swap"
                    .to_string(),
            );
        }
        if self.feed_provider != next.feed_provider {
            return Err(
                "HOT_RELOAD_REJECTED: changing [feed].provider requires standby hot-swap"
                    .to_string(),
            );
        }
        Ok(())
    }
}
