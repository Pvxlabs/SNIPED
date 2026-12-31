//! OMD-72 universe truth table, fee groups, and dual-track routing.

use serde::{Deserialize, Serialize};

pub const ACTOR_PREFIX: &str = "MESOMICRO-V2";
pub const CLIENT_POLICY_VERSION: u32 = 4;
pub const CLIENT_POLICY_VERSION_V5: u32 = 5;
pub const RUNTIME_ENGINE_NAME: &str = "pure_rust_native";
pub const GROUP_A_MAX_CONCURRENT: usize = 3;
pub const SYMBOL_SESSION_SHARD_SIZE: usize = 12;

pub const TRACK_ARM5_HIGH_RR: &str = "arm5_high_rr_trailing";
pub const TRACK_ARM2_HARD_MODE2: &str = "arm2_hard_mode2_180s";
pub const TRACK_ARM_S3_EXIT_V25: &str = "arm_s3_exit_v25";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StrategyTrack {
    #[serde(rename = "arm5_high_rr_trailing")]
    Arm5HighRr,
    #[serde(rename = "arm2_hard_mode2_180s")]
    Arm2HardMode2,
    #[serde(rename = "arm_s3_exit_v25")]
    ArmS3ExitV25,
}

impl StrategyTrack {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm5HighRr => TRACK_ARM5_HIGH_RR,
            Self::Arm2HardMode2 => TRACK_ARM2_HARD_MODE2,
            Self::ArmS3ExitV25 => TRACK_ARM_S3_EXIT_V25,
        }
    }

    pub const fn hud_code(self) -> f64 {
        match self {
            Self::Arm5HighRr => 5.0,
            Self::Arm2HardMode2 => 2.0,
            Self::ArmS3ExitV25 => 25.0,
        }
    }
}

pub const SNIPED_72: [&str; 72] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "PEPE", "SUI", "HYPE",
    "TAO", "ADA", "ONDO", "LTC", "ZEC", "NEAR", "STRK", "ENA",
    "WLD", "UNI", "ALGO", "ARB", "BNB", "LINK", "AVAX", "XPL",
    "NVDA", "MU", "TSLA", "MSTR", "AMD", "QQQ", "SOXS", "ANT",
    "SKHY", "SKHYNIX", "XAU", "TQQQ", "NVDL", "MSTU", "KORU", "CRCL",
    "SAMSUNG", "SPY", "BMNR", "GOOGL", "INTC", "HOOD", "COIN", "PLTR",
    "SQQQ", "AAPL", "CL", "XAG", "SNXX", "SPCX", "SNDK", "SOXL",
    "NBIS", "OPENAI", "SOXX", "MUU", "IBIT", "UVXY", "COPPER", "BZ",
    "EWY", "META", "MSFT", "AVGO", "TSM", "AMZN", "ORCL", "XPT",
];

pub const GROUP_A_SYMS: [&str; 12] = [
    "BTC", "ETH", "SOL", "XRP", "DOGE", "PEPE",
    "SUI", "HYPE", "TAO", "ADA", "ONDO", "LTC",
];

pub const GROUP_B_SYMS: [&str; 12] = [
    "ZEC", "NEAR", "STRK", "ENA", "WLD", "UNI",
    "ALGO", "ARB", "BNB", "LINK", "AVAX", "XPL",
];

pub const GROUP_C_SYMS: [&str; 48] = [
    "NVDA", "MU", "TSLA", "MSTR", "AMD", "QQQ",
    "SOXS", "ANT", "SKHY", "SKHYNIX", "XAU", "TQQQ",
    "NVDL", "MSTU", "KORU", "CRCL", "SAMSUNG", "SPY",
    "BMNR", "GOOGL", "INTC", "HOOD", "COIN", "PLTR",
    "SQQQ", "AAPL", "CL", "XAG", "SNXX", "SPCX",
    "SNDK", "SOXL", "NBIS", "OPENAI", "SOXX", "MUU",
    "IBIT", "UVXY", "COPPER", "BZ", "EWY", "META",
    "MSFT", "AVGO", "TSM", "AMZN", "ORCL", "XPT",
];

pub fn base_sym_from_pair(symbol: &str) -> String {
    symbol
        .trim()
        .to_ascii_uppercase()
        .split('-')
        .next()
        .unwrap_or("")
        .to_string()
}

pub fn is_group_a(base_sym: &str) -> bool {
    GROUP_A_SYMS.iter().any(|&s| s.eq_ignore_ascii_case(base_sym))
}

pub fn is_group_b(base_sym: &str) -> bool {
    GROUP_B_SYMS.iter().any(|&s| s.eq_ignore_ascii_case(base_sym))
}

pub fn is_group_c(base_sym: &str) -> bool {
    GROUP_C_SYMS.iter().any(|&s| s.eq_ignore_ascii_case(base_sym))
}

pub fn is_supported_base(base_sym: &str) -> bool {
    SNIPED_72.iter().any(|&s| s.eq_ignore_ascii_case(base_sym))
}

pub fn normalize_sniped_pair(raw: &str) -> String {
    let base = base_sym_from_pair(raw);
    if let Some(&canonical) = SNIPED_72.iter().find(|&&s| s == base) {
        format!("{canonical}-USDT")
    } else {
        raw.trim().to_ascii_uppercase()
    }
}

/// Returns `(fee_group, per_side_fee_bp)` where A=1.50bp (3.0bp RT), B=2.00bp (4.0bp RT), C=0.65bp (1.3bp RT).
pub fn resolve_fee_group_and_bp(symbol: &str) -> (&'static str, f64) {
    let base = base_sym_from_pair(symbol);
    if is_group_a(&base) {
        ("A", 1.50)
    } else if is_group_c(&base) {
        ("C", 0.65)
    } else {
        ("B", 2.00)
    }
}

pub fn resolve_symbol_track(symbol: &str) -> Result<StrategyTrack, String> {
    let base = base_sym_from_pair(symbol);
    if is_group_a(&base) || is_group_b(&base) {
        Ok(StrategyTrack::Arm5HighRr)
    } else if is_group_c(&base) {
        Ok(StrategyTrack::Arm2HardMode2)
    } else {
        Err(format!("Unsupported symbol for dual-track routing: {symbol:?}"))
    }
}

pub fn parse_symbols_arg(raw: &str) -> Result<Vec<String>, String> {
    let text = raw.trim();
    if text.is_empty() || text.eq_ignore_ascii_case("ALL") {
        return Ok(SNIPED_72.iter().map(|s| format!("{s}-USDT")).collect());
    }
    let mut selected = Vec::new();
    let mut invalid = Vec::new();
    for chunk in text.split(',') {
        let tok = chunk.trim().to_ascii_uppercase();
        if tok.is_empty() {
            continue;
        }
        if tok == "ALL" {
            return Ok(SNIPED_72.iter().map(|s| format!("{s}-USDT")).collect());
        }
        let base = base_sym_from_pair(&tok);
        if !is_supported_base(&base) {
            invalid.push(tok);
            continue;
        }
        let pair = format!("{base}-USDT");
        if !selected.contains(&pair) {
            selected.push(pair);
        }
    }
    if !invalid.is_empty() {
        return Err(format!("Unsupported symbol(s): {}", invalid.join(", ")));
    }
    if selected.is_empty() {
        return Err("No symbols selected.".to_string());
    }
    Ok(selected)
}

pub fn partition_symbol_shards(symbols: &[String], shard_size: usize) -> Vec<Vec<String>> {
    let size = shard_size.max(1);
    symbols.chunks(size).map(|c| c.to_vec()).collect()
}
