//! Wire-exact Orion Strategy Plugin ABI v1 (`orion.plugin.v1`) manifest & NDJSON message types.
//!
//! Matches `/work/dev/terminal/rust/crates/terminal-plugin-sdk/src/lib.rs` 1-to-1.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sniped_core::Symbol;

use crate::v25::Side;

pub const ABI_VERSION_V1: &str = "orion.plugin.v1";
pub const PLUGIN_NAME: &str = "orion-mesomicro-plugin";
pub const PLUGIN_VERSION: &str = "2.5.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum PluginRuntimeKind {
    #[default]
    NativeBinary,
    Python,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum FeedProviderKind {
    #[default]
    PluginInternal,
    TerminalHost,
}

impl FeedProviderKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PluginInternal => "plugin_internal",
            Self::TerminalHost => "terminal_host",
        }
    }

    pub fn parse_canonical(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "plugin_internal" => Some(Self::PluginInternal),
            "terminal_host" => Some(Self::TerminalHost),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddedModelInfo {
    pub name: String,
    pub version: String,
    pub sha256: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PluginCapabilities {
    #[serde(default)]
    pub hot_reload_config: bool,
    #[serde(default)]
    pub graceful_drain: bool,
    #[serde(default)]
    pub state_handoff: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PluginManifestV1 {
    pub abi_version: String,
    pub name: String,
    pub version: String,
    pub runtime: PluginRuntimeKind,
    #[serde(default)]
    pub feed_provider: FeedProviderKind,
    #[serde(default)]
    pub embedded_models: Vec<EmbeddedModelInfo>,
    #[serde(default)]
    pub capabilities: PluginCapabilities,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_config_toml: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PluginPositionSnapshot {
    pub symbol: String,
    pub side: String,
    pub qty: f64,
    pub entry_price: f64,
    pub opened_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HostToPluginMessage {
    Init {
        strategy_id: String,
        workspace_id: String,
        config_toml: String,
        #[serde(default)]
        open_positions: Vec<PluginPositionSnapshot>,
    },
    Fill {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent_id: Option<String>,
        order_id: String,
        symbol: String,
        side: String,
        entry_price: f64,
        filled_qty: f64,
        ts_ms: i64,
    },
    PositionClosed {
        symbol: String,
        reason: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        exit_price: Option<f64>,
        ts_ms: i64,
    },
    MarketBar {
        venue: String,
        symbol: String,
        timeframe: String,
        open_time_ms: i64,
        close_time_ms: i64,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        volume: f64,
        is_closed: bool,
    },
    MarketTick {
        venue: String,
        symbol: String,
        ts_ms: i64,
        last: f64,
        bid: f64,
        ask: f64,
    },
    ReloadConfig {
        config_toml: String,
    },
    Drain {
        reason: String,
    },
    Shutdown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum PluginToHostMessage {
    Ready {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_version: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_bundle_sha256: Option<String>,
    },
    Intent {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        intent_id: Option<String>,
        symbol: String,
        action: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reference_price: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        sl_bps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tp_bps: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
    },
    Heartbeat {
        ts_ms: i64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        policy_version: Option<u32>,
        warmup_ready: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ws_status: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        rss_mb: Option<f64>,
        #[serde(default)]
        metrics: BTreeMap<String, Value>,
    },
    Drained,
    Log {
        level: String,
        message: String,
    },
}

/// Encodes any ABI v1 message into a single `\n`-terminated NDJSON line.
pub fn encode_ndjson_line<T: Serialize>(msg: &T) -> Result<String, serde_json::Error> {
    let mut line = serde_json::to_string(msg)?;
    line.push('\n');
    Ok(line)
}

/// Parses an inbound position or fill `side` (`"LONG"`, `"BUY"` -> `Side::Long`;
/// `"SHORT"`, `"SELL"` -> `Side::Short`).
pub fn parse_order_or_position_side(raw: &str) -> Result<Side, String> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "LONG" | "BUY" => Ok(Side::Long),
        "SHORT" | "SELL" => Ok(Side::Short),
        other => Err(format!(
            "unsupported side `{other}` (expected LONG/BUY or SHORT/SELL)"
        )),
    }
}

/// Extracts `(base, quote, quote_explicit)` using Terminal V2's cross-venue normalization rules.
pub fn extract_base_quote(raw: &str) -> Option<(String, String, bool)> {
    let mut s = raw.trim().to_ascii_uppercase();
    if s.is_empty() {
        return None;
    }
    while let Some((_prefix, rest)) = s.split_once(':') {
        s = rest.trim().to_string();
    }
    for suffix in [".P", "-SWAP", "_SWAP", "-PERP", "_PERP", "_UMCBL"] {
        if let Some(stripped) = s.strip_suffix(suffix) {
            if !stripped.is_empty() {
                s = stripped.to_string();
                break;
            }
        }
    }
    if s.contains(['-', '/', '_']) {
        let parts: Vec<&str> = s.split(['-', '/', '_']).filter(|p| !p.is_empty()).collect();
        if parts.len() >= 2 {
            return Some((parts[0].to_string(), parts[1].to_string(), true));
        }
        if parts.len() == 1 {
            return Some((parts[0].to_string(), "USDT".to_string(), false));
        }
        return None;
    }
    if let Some(without_perp) = s.strip_suffix("PERP") {
        for quote in ["USDT", "USDC", "USD", "BTC", "ETH"] {
            if let Some(base) = without_perp.strip_suffix(quote) {
                if !base.is_empty() {
                    return Some((base.to_string(), quote.to_string(), true));
                }
            }
        }
    }
    for quote in ["USDT", "USDC", "USD", "BTC", "ETH"] {
        if let Some(base) = s.strip_suffix(quote) {
            if !base.is_empty() {
                return Some((base.to_string(), quote.to_string(), true));
            }
        }
    }
    if s.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()) {
        return Some((s, "USDT".to_string(), false));
    }
    None
}

/// Cross-venue symbol matcher matching `terminal_domain::symbols_match_cross_venue`.
pub fn symbols_match_cross_venue(a: &str, b: &str) -> bool {
    if a.trim().eq_ignore_ascii_case(b.trim()) {
        return true;
    }
    let (Some((ba, qa, ea)), Some((bb, qb, eb))) = (extract_base_quote(a), extract_base_quote(b))
    else {
        return false;
    };
    fn norm_base(x: &str) -> &str {
        if x == "1000PEPE" { "PEPE" } else { x }
    }
    if norm_base(&ba) != norm_base(&bb) {
        return false;
    }
    let usd_q = |q: &str| matches!(q, "USDT" | "USDC" | "USD");
    qa == qb || !ea || !eb || (usd_q(&qa) && usd_q(&qb))
}

/// Resolves any cross-venue symbol string (`"BTCUSDT.P"`, `"BTC-USDT-SWAP"`, `"BTCUSDT"`,
/// `"BITGET:NVDAUSDT.P"`, `"XAU"`, etc.) to a strongly typed OMD-72 [`Symbol`].
pub fn resolve_omd72_symbol(raw: &str) -> Result<Symbol, String> {
    let Some((base_raw, quote, quote_explicit)) = extract_base_quote(raw) else {
        return Err(format!("invalid symbol syntax `{raw}`"));
    };
    if quote_explicit && !matches!(quote.as_str(), "USDT" | "USDC" | "USD") {
        return Err(format!(
            "unsupported quote asset `{quote}` in `{raw}` (expected USD/USDT/USDC perpetual)"
        ));
    }
    let base = if base_raw == "1000PEPE" {
        "PEPE"
    } else {
        base_raw.as_str()
    };
    Symbol::parse_symbol(&format!("{base}-USDT"))
        .map_err(|_| format!("symbol `{raw}` (base `{base}`) is not in the OMD-72 universe"))
}

/// Canonical Terminal V2 Bitget perpetual symbol (`"<BASE>USDT.P"`).
pub fn canonical_bitget_perp_symbol(symbol: Symbol) -> String {
    let base = symbol
        .as_str()
        .split('-')
        .next()
        .unwrap_or(symbol.as_str());
    format!("{base}USDT.P")
}
