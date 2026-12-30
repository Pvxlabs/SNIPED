//! Shared domain types, configuration and error definitions for SNIPED V2.

use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Shared error type used across all SNIPED V2 crates.
#[derive(Debug, Error)]
pub enum SnipedError {
    #[error("invalid symbol: {0}")]
    InvalidSymbol(String),
    #[error("unsupported timeframe: {0}")]
    UnsupportedTimeframe(String),
    #[error("invalid limit: {0}")]
    InvalidLimit(i64),
    #[error("configuration error: {0}")]
    Config(String),
    #[error("parse error: {0}")]
    Parse(String),
    #[error("websocket error: {0}")]
    WebSocket(String),
    #[error("rest error: {0}")]
    Rest(String),
    #[error("http error: {0}")]
    Http(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type SnipedResult<T> = Result<T, SnipedError>;

/// The 72 OMD-72 SNIPED perpetual symbols tracked by the market engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Symbol {
    BtcUsdt,
    EthUsdt,
    SolUsdt,
    XrpUsdt,
    DogeUsdt,
    PepeUsdt,
    SuiUsdt,
    HypeUsdt,
    TaoUsdt,
    AdaUsdt,
    OndoUsdt,
    LtcUsdt,
    ZecUsdt,
    NearUsdt,
    StrkUsdt,
    EnaUsdt,
    WldUsdt,
    UniUsdt,
    AlgoUsdt,
    ArbUsdt,
    BnbUsdt,
    LinkUsdt,
    AvaxUsdt,
    XplUsdt,
    NvdaUsdt,
    MuUsdt,
    TslaUsdt,
    MstrUsdt,
    AmdUsdt,
    QqqUsdt,
    SoxsUsdt,
    AntUsdt,
    SkhyUsdt,
    SkhynixUsdt,
    XauUsdt,
    TqqqUsdt,
    NvdlUsdt,
    MstuUsdt,
    KoruUsdt,
    CrclUsdt,
    SamsungUsdt,
    SpyUsdt,
    BmnrUsdt,
    GooglUsdt,
    IntcUsdt,
    HoodUsdt,
    CoinUsdt,
    PltrUsdt,
    SqqqUsdt,
    AaplUsdt,
    ClUsdt,
    XagUsdt,
    SnxxUsdt,
    SpcxUsdt,
    SndkUsdt,
    SoxlUsdt,
    NbisUsdt,
    OpenaiUsdt,
    SoxxUsdt,
    MuuUsdt,
    IbitUsdt,
    UvxyUsdt,
    CopperUsdt,
    BzUsdt,
    EwyUsdt,
    MetaUsdt,
    MsftUsdt,
    AvgoUsdt,
    TsmUsdt,
    AmznUsdt,
    OrclUsdt,
    XptUsdt,
}

impl Symbol {
    /// All 72 symbols subscribed on the Bitget public WebSocket.
    pub const ALL: [Symbol; 72] = [
        Symbol::BtcUsdt,
        Symbol::EthUsdt,
        Symbol::SolUsdt,
        Symbol::XrpUsdt,
        Symbol::DogeUsdt,
        Symbol::PepeUsdt,
        Symbol::SuiUsdt,
        Symbol::HypeUsdt,
        Symbol::TaoUsdt,
        Symbol::AdaUsdt,
        Symbol::OndoUsdt,
        Symbol::LtcUsdt,
        Symbol::ZecUsdt,
        Symbol::NearUsdt,
        Symbol::StrkUsdt,
        Symbol::EnaUsdt,
        Symbol::WldUsdt,
        Symbol::UniUsdt,
        Symbol::AlgoUsdt,
        Symbol::ArbUsdt,
        Symbol::BnbUsdt,
        Symbol::LinkUsdt,
        Symbol::AvaxUsdt,
        Symbol::XplUsdt,
        Symbol::NvdaUsdt,
        Symbol::MuUsdt,
        Symbol::TslaUsdt,
        Symbol::MstrUsdt,
        Symbol::AmdUsdt,
        Symbol::QqqUsdt,
        Symbol::SoxsUsdt,
        Symbol::AntUsdt,
        Symbol::SkhyUsdt,
        Symbol::SkhynixUsdt,
        Symbol::XauUsdt,
        Symbol::TqqqUsdt,
        Symbol::NvdlUsdt,
        Symbol::MstuUsdt,
        Symbol::KoruUsdt,
        Symbol::CrclUsdt,
        Symbol::SamsungUsdt,
        Symbol::SpyUsdt,
        Symbol::BmnrUsdt,
        Symbol::GooglUsdt,
        Symbol::IntcUsdt,
        Symbol::HoodUsdt,
        Symbol::CoinUsdt,
        Symbol::PltrUsdt,
        Symbol::SqqqUsdt,
        Symbol::AaplUsdt,
        Symbol::ClUsdt,
        Symbol::XagUsdt,
        Symbol::SnxxUsdt,
        Symbol::SpcxUsdt,
        Symbol::SndkUsdt,
        Symbol::SoxlUsdt,
        Symbol::NbisUsdt,
        Symbol::OpenaiUsdt,
        Symbol::SoxxUsdt,
        Symbol::MuuUsdt,
        Symbol::IbitUsdt,
        Symbol::UvxyUsdt,
        Symbol::CopperUsdt,
        Symbol::BzUsdt,
        Symbol::EwyUsdt,
        Symbol::MetaUsdt,
        Symbol::MsftUsdt,
        Symbol::AvgoUsdt,
        Symbol::TsmUsdt,
        Symbol::AmznUsdt,
        Symbol::OrclUsdt,
        Symbol::XptUsdt,
    ];

    /// Arena markets exposed by `GET /api/v1/arena/markets`.
    ///
    /// Mirrors the unique truth source `orion-mesofm/data_manifest.json` (OMD-72),
    /// with BTC-USDT first in Group A (CRYPTO) and all 48 Group C RWA symbols.
    pub const ARENA_MARKETS: [Symbol; 72] = [
        Symbol::BtcUsdt,
        Symbol::EthUsdt,
        Symbol::SolUsdt,
        Symbol::XrpUsdt,
        Symbol::DogeUsdt,
        Symbol::PepeUsdt,
        Symbol::SuiUsdt,
        Symbol::HypeUsdt,
        Symbol::TaoUsdt,
        Symbol::AdaUsdt,
        Symbol::OndoUsdt,
        Symbol::LtcUsdt,
        Symbol::ZecUsdt,
        Symbol::NearUsdt,
        Symbol::StrkUsdt,
        Symbol::EnaUsdt,
        Symbol::WldUsdt,
        Symbol::UniUsdt,
        Symbol::AlgoUsdt,
        Symbol::ArbUsdt,
        Symbol::BnbUsdt,
        Symbol::LinkUsdt,
        Symbol::AvaxUsdt,
        Symbol::XplUsdt,
        Symbol::NvdaUsdt,
        Symbol::MuUsdt,
        Symbol::TslaUsdt,
        Symbol::MstrUsdt,
        Symbol::AmdUsdt,
        Symbol::QqqUsdt,
        Symbol::SoxsUsdt,
        Symbol::AntUsdt,
        Symbol::SkhyUsdt,
        Symbol::SkhynixUsdt,
        Symbol::XauUsdt,
        Symbol::TqqqUsdt,
        Symbol::NvdlUsdt,
        Symbol::MstuUsdt,
        Symbol::KoruUsdt,
        Symbol::CrclUsdt,
        Symbol::SamsungUsdt,
        Symbol::SpyUsdt,
        Symbol::BmnrUsdt,
        Symbol::GooglUsdt,
        Symbol::IntcUsdt,
        Symbol::HoodUsdt,
        Symbol::CoinUsdt,
        Symbol::PltrUsdt,
        Symbol::SqqqUsdt,
        Symbol::AaplUsdt,
        Symbol::ClUsdt,
        Symbol::XagUsdt,
        Symbol::SnxxUsdt,
        Symbol::SpcxUsdt,
        Symbol::SndkUsdt,
        Symbol::SoxlUsdt,
        Symbol::NbisUsdt,
        Symbol::OpenaiUsdt,
        Symbol::SoxxUsdt,
        Symbol::MuuUsdt,
        Symbol::IbitUsdt,
        Symbol::UvxyUsdt,
        Symbol::CopperUsdt,
        Symbol::BzUsdt,
        Symbol::EwyUsdt,
        Symbol::MetaUsdt,
        Symbol::MsftUsdt,
        Symbol::AvgoUsdt,
        Symbol::TsmUsdt,
        Symbol::AmznUsdt,
        Symbol::OrclUsdt,
        Symbol::XptUsdt,
    ];

    /// Normalized SNIPED symbol, e.g. `BTC-USDT`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Symbol::BtcUsdt => "BTC-USDT",
            Symbol::EthUsdt => "ETH-USDT",
            Symbol::SolUsdt => "SOL-USDT",
            Symbol::XrpUsdt => "XRP-USDT",
            Symbol::DogeUsdt => "DOGE-USDT",
            Symbol::PepeUsdt => "PEPE-USDT",
            Symbol::SuiUsdt => "SUI-USDT",
            Symbol::HypeUsdt => "HYPE-USDT",
            Symbol::TaoUsdt => "TAO-USDT",
            Symbol::AdaUsdt => "ADA-USDT",
            Symbol::OndoUsdt => "ONDO-USDT",
            Symbol::LtcUsdt => "LTC-USDT",
            Symbol::ZecUsdt => "ZEC-USDT",
            Symbol::NearUsdt => "NEAR-USDT",
            Symbol::StrkUsdt => "STRK-USDT",
            Symbol::EnaUsdt => "ENA-USDT",
            Symbol::WldUsdt => "WLD-USDT",
            Symbol::UniUsdt => "UNI-USDT",
            Symbol::AlgoUsdt => "ALGO-USDT",
            Symbol::ArbUsdt => "ARB-USDT",
            Symbol::BnbUsdt => "BNB-USDT",
            Symbol::LinkUsdt => "LINK-USDT",
            Symbol::AvaxUsdt => "AVAX-USDT",
            Symbol::XplUsdt => "XPL-USDT",
            Symbol::NvdaUsdt => "NVDA-USDT",
            Symbol::MuUsdt => "MU-USDT",
            Symbol::TslaUsdt => "TSLA-USDT",
            Symbol::MstrUsdt => "MSTR-USDT",
            Symbol::AmdUsdt => "AMD-USDT",
            Symbol::QqqUsdt => "QQQ-USDT",
            Symbol::SoxsUsdt => "SOXS-USDT",
            Symbol::AntUsdt => "ANT-USDT",
            Symbol::SkhyUsdt => "SKHY-USDT",
            Symbol::SkhynixUsdt => "SKHYNIX-USDT",
            Symbol::XauUsdt => "XAU-USDT",
            Symbol::TqqqUsdt => "TQQQ-USDT",
            Symbol::NvdlUsdt => "NVDL-USDT",
            Symbol::MstuUsdt => "MSTU-USDT",
            Symbol::KoruUsdt => "KORU-USDT",
            Symbol::CrclUsdt => "CRCL-USDT",
            Symbol::SamsungUsdt => "SAMSUNG-USDT",
            Symbol::SpyUsdt => "SPY-USDT",
            Symbol::BmnrUsdt => "BMNR-USDT",
            Symbol::GooglUsdt => "GOOGL-USDT",
            Symbol::IntcUsdt => "INTC-USDT",
            Symbol::HoodUsdt => "HOOD-USDT",
            Symbol::CoinUsdt => "COIN-USDT",
            Symbol::PltrUsdt => "PLTR-USDT",
            Symbol::SqqqUsdt => "SQQQ-USDT",
            Symbol::AaplUsdt => "AAPL-USDT",
            Symbol::ClUsdt => "CL-USDT",
            Symbol::XagUsdt => "XAG-USDT",
            Symbol::SnxxUsdt => "SNXX-USDT",
            Symbol::SpcxUsdt => "SPCX-USDT",
            Symbol::SndkUsdt => "SNDK-USDT",
            Symbol::SoxlUsdt => "SOXL-USDT",
            Symbol::NbisUsdt => "NBIS-USDT",
            Symbol::OpenaiUsdt => "OPENAI-USDT",
            Symbol::SoxxUsdt => "SOXX-USDT",
            Symbol::MuuUsdt => "MUU-USDT",
            Symbol::IbitUsdt => "IBIT-USDT",
            Symbol::UvxyUsdt => "UVXY-USDT",
            Symbol::CopperUsdt => "COPPER-USDT",
            Symbol::BzUsdt => "BZ-USDT",
            Symbol::EwyUsdt => "EWY-USDT",
            Symbol::MetaUsdt => "META-USDT",
            Symbol::MsftUsdt => "MSFT-USDT",
            Symbol::AvgoUsdt => "AVGO-USDT",
            Symbol::TsmUsdt => "TSM-USDT",
            Symbol::AmznUsdt => "AMZN-USDT",
            Symbol::OrclUsdt => "ORCL-USDT",
            Symbol::XptUsdt => "XPT-USDT",
        }
    }

    /// Bitget V2 perpetual product symbol, e.g. `BTCUSDT`.
    pub const fn bitget_id(self) -> &'static str {
        match self {
            Symbol::BtcUsdt => "BTCUSDT",
            Symbol::EthUsdt => "ETHUSDT",
            Symbol::SolUsdt => "SOLUSDT",
            Symbol::XrpUsdt => "XRPUSDT",
            Symbol::DogeUsdt => "DOGEUSDT",
            Symbol::PepeUsdt => "PEPEUSDT",
            Symbol::SuiUsdt => "SUIUSDT",
            Symbol::HypeUsdt => "HYPEUSDT",
            Symbol::TaoUsdt => "TAOUSDT",
            Symbol::AdaUsdt => "ADAUSDT",
            Symbol::OndoUsdt => "ONDOUSDT",
            Symbol::LtcUsdt => "LTCUSDT",
            Symbol::ZecUsdt => "ZECUSDT",
            Symbol::NearUsdt => "NEARUSDT",
            Symbol::StrkUsdt => "STRKUSDT",
            Symbol::EnaUsdt => "ENAUSDT",
            Symbol::WldUsdt => "WLDUSDT",
            Symbol::UniUsdt => "UNIUSDT",
            Symbol::AlgoUsdt => "ALGOUSDT",
            Symbol::ArbUsdt => "ARBUSDT",
            Symbol::BnbUsdt => "BNBUSDT",
            Symbol::LinkUsdt => "LINKUSDT",
            Symbol::AvaxUsdt => "AVAXUSDT",
            Symbol::XplUsdt => "XPLUSDT",
            Symbol::NvdaUsdt => "NVDAUSDT",
            Symbol::MuUsdt => "MUUSDT",
            Symbol::TslaUsdt => "TSLAUSDT",
            Symbol::MstrUsdt => "MSTRUSDT",
            Symbol::AmdUsdt => "AMDUSDT",
            Symbol::QqqUsdt => "QQQUSDT",
            Symbol::SoxsUsdt => "SOXSUSDT",
            Symbol::AntUsdt => "ANTUSDT",
            Symbol::SkhyUsdt => "SKHYUSDT",
            Symbol::SkhynixUsdt => "SKHYNIXUSDT",
            Symbol::XauUsdt => "XAUUSDT",
            Symbol::TqqqUsdt => "TQQQUSDT",
            Symbol::NvdlUsdt => "NVDLUSDT",
            Symbol::MstuUsdt => "MSTUUSDT",
            Symbol::KoruUsdt => "KORUUSDT",
            Symbol::CrclUsdt => "CRCLUSDT",
            Symbol::SamsungUsdt => "SAMSUNGUSDT",
            Symbol::SpyUsdt => "SPYUSDT",
            Symbol::BmnrUsdt => "BMNRUSDT",
            Symbol::GooglUsdt => "GOOGLUSDT",
            Symbol::IntcUsdt => "INTCUSDT",
            Symbol::HoodUsdt => "HOODUSDT",
            Symbol::CoinUsdt => "COINUSDT",
            Symbol::PltrUsdt => "PLTRUSDT",
            Symbol::SqqqUsdt => "SQQQUSDT",
            Symbol::AaplUsdt => "AAPLUSDT",
            Symbol::ClUsdt => "CLUSDT",
            Symbol::XagUsdt => "XAGUSDT",
            Symbol::SnxxUsdt => "SNXXUSDT",
            Symbol::SpcxUsdt => "SPCXUSDT",
            Symbol::SndkUsdt => "SNDKUSDT",
            Symbol::SoxlUsdt => "SOXLUSDT",
            Symbol::NbisUsdt => "NBISUSDT",
            Symbol::OpenaiUsdt => "OPENAIUSDT",
            Symbol::SoxxUsdt => "SOXXUSDT",
            Symbol::MuuUsdt => "MUUUSDT",
            Symbol::IbitUsdt => "IBITUSDT",
            Symbol::UvxyUsdt => "UVXYUSDT",
            Symbol::CopperUsdt => "COPPERUSDT",
            Symbol::BzUsdt => "BZUSDT",
            Symbol::EwyUsdt => "EWYUSDT",
            Symbol::MetaUsdt => "METAUSDT",
            Symbol::MsftUsdt => "MSFTUSDT",
            Symbol::AvgoUsdt => "AVGOUSDT",
            Symbol::TsmUsdt => "TSMUSDT",
            Symbol::AmznUsdt => "AMZNUSDT",
            Symbol::OrclUsdt => "ORCLUSDT",
            Symbol::XptUsdt => "XPTUSDT",
        }
    }

    /// Parse a Bitget product id such as `BTCUSDT`.
    pub fn from_bitget_id(bitget_id: &str) -> Option<Symbol> {
        let normalized: String = bitget_id
            .trim()
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_ascii_uppercase();
        Symbol::ALL
            .into_iter()
            .find(|symbol| symbol.bitget_id() == normalized)
    }

    /// Parse a normalized symbol such as `btc-usdt` / `BTCUSDT`.
    pub fn parse_symbol(input: &str) -> SnipedResult<Symbol> {
        let trimmed = input.trim();
        if trimmed.is_empty() {
            return Err(SnipedError::InvalidSymbol(input.to_string()));
        }
        if let Some(symbol) = Symbol::from_bitget_id(trimmed) {
            return Ok(symbol);
        }
        let upper = trimmed.to_ascii_uppercase();
        Symbol::ALL
            .into_iter()
            .find(|symbol| symbol.as_str() == upper)
            .ok_or_else(|| SnipedError::InvalidSymbol(input.to_string()))
    }

    pub const fn fee_group(self) -> FeeGroup {
        FeeGroup::resolve(self)
    }

    pub const fn category(self) -> MarketCategory {
        match self {
            Symbol::NvdaUsdt
            | Symbol::MuUsdt
            | Symbol::TslaUsdt
            | Symbol::MstrUsdt
            | Symbol::AmdUsdt
            | Symbol::QqqUsdt
            | Symbol::SoxsUsdt
            | Symbol::AntUsdt
            | Symbol::SkhyUsdt
            | Symbol::SkhynixUsdt
            | Symbol::XauUsdt
            | Symbol::TqqqUsdt
            | Symbol::NvdlUsdt
            | Symbol::MstuUsdt
            | Symbol::KoruUsdt
            | Symbol::CrclUsdt
            | Symbol::SamsungUsdt
            | Symbol::SpyUsdt
            | Symbol::BmnrUsdt
            | Symbol::GooglUsdt
            | Symbol::IntcUsdt
            | Symbol::HoodUsdt
            | Symbol::CoinUsdt
            | Symbol::PltrUsdt
            | Symbol::SqqqUsdt
            | Symbol::AaplUsdt
            | Symbol::ClUsdt
            | Symbol::XagUsdt
            | Symbol::SnxxUsdt
            | Symbol::SpcxUsdt
            | Symbol::SndkUsdt
            | Symbol::SoxlUsdt
            | Symbol::NbisUsdt
            | Symbol::OpenaiUsdt
            | Symbol::SoxxUsdt
            | Symbol::MuuUsdt
            | Symbol::IbitUsdt
            | Symbol::UvxyUsdt
            | Symbol::CopperUsdt
            | Symbol::BzUsdt
            | Symbol::EwyUsdt
            | Symbol::MetaUsdt
            | Symbol::MsftUsdt
            | Symbol::AvgoUsdt
            | Symbol::TsmUsdt
            | Symbol::AmznUsdt
            | Symbol::OrclUsdt
            | Symbol::XptUsdt => MarketCategory::Rwa,
            _ => MarketCategory::Crypto,
        }
    }
}

impl fmt::Display for Symbol {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Symbol {
    type Err = SnipedError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Symbol::parse_symbol(s)
    }
}

/// Market category exposed by the arena API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum MarketCategory {
    #[serde(rename = "CRYPTO")]
    Crypto,
    #[serde(rename = "RWA")]
    Rwa,
}

impl MarketCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            MarketCategory::Crypto => "CRYPTO",
            MarketCategory::Rwa => "RWA",
        }
    }
}

impl fmt::Display for MarketCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Bitget taker fee groups matching the Python arena engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FeeGroup {
    #[serde(rename = "A")]
    A,
    #[serde(rename = "B")]
    B,
    #[serde(rename = "C")]
    C,
}

impl FeeGroup {
    pub const fn as_str(self) -> &'static str {
        match self {
            FeeGroup::A => "A",
            FeeGroup::B => "B",
            FeeGroup::C => "C",
        }
    }

    /// Per-side taker fee rate.
    pub const fn taker_fee_rate(self) -> f64 {
        match self {
            FeeGroup::A => 0.00015,
            FeeGroup::B => 0.00020,
            FeeGroup::C => 0.000065,
        }
    }

    /// Per-side fee in basis points (rounded to 2 decimals like Python).
    pub fn taker_fee_bps(self) -> f64 {
        round_to(self.taker_fee_rate() * 10_000.0, 2)
    }

    /// Round-trip fee in basis points (two sides, rounded to 2 decimals).
    pub fn round_trip_fee_bps(self) -> f64 {
        round_to(self.taker_fee_rate() * 20_000.0, 2)
    }

    /// Resolve the fee group for a symbol (OMD-72 manifest truth source).
    pub const fn resolve(symbol: Symbol) -> FeeGroup {
        match symbol {
            Symbol::BtcUsdt => FeeGroup::A,
            Symbol::EthUsdt => FeeGroup::A,
            Symbol::SolUsdt => FeeGroup::A,
            Symbol::XrpUsdt => FeeGroup::A,
            Symbol::DogeUsdt => FeeGroup::A,
            Symbol::PepeUsdt => FeeGroup::A,
            Symbol::SuiUsdt => FeeGroup::A,
            Symbol::HypeUsdt => FeeGroup::A,
            Symbol::TaoUsdt => FeeGroup::A,
            Symbol::AdaUsdt => FeeGroup::A,
            Symbol::OndoUsdt => FeeGroup::A,
            Symbol::LtcUsdt => FeeGroup::A,
            Symbol::ZecUsdt => FeeGroup::B,
            Symbol::NearUsdt => FeeGroup::B,
            Symbol::StrkUsdt => FeeGroup::B,
            Symbol::EnaUsdt => FeeGroup::B,
            Symbol::WldUsdt => FeeGroup::B,
            Symbol::UniUsdt => FeeGroup::B,
            Symbol::AlgoUsdt => FeeGroup::B,
            Symbol::ArbUsdt => FeeGroup::B,
            Symbol::BnbUsdt => FeeGroup::B,
            Symbol::LinkUsdt => FeeGroup::B,
            Symbol::AvaxUsdt => FeeGroup::B,
            Symbol::XplUsdt => FeeGroup::B,
            Symbol::NvdaUsdt => FeeGroup::C,
            Symbol::MuUsdt => FeeGroup::C,
            Symbol::TslaUsdt => FeeGroup::C,
            Symbol::MstrUsdt => FeeGroup::C,
            Symbol::AmdUsdt => FeeGroup::C,
            Symbol::QqqUsdt => FeeGroup::C,
            Symbol::SoxsUsdt => FeeGroup::C,
            Symbol::AntUsdt => FeeGroup::C,
            Symbol::SkhyUsdt => FeeGroup::C,
            Symbol::SkhynixUsdt => FeeGroup::C,
            Symbol::XauUsdt => FeeGroup::C,
            Symbol::TqqqUsdt => FeeGroup::C,
            Symbol::NvdlUsdt => FeeGroup::C,
            Symbol::MstuUsdt => FeeGroup::C,
            Symbol::KoruUsdt => FeeGroup::C,
            Symbol::CrclUsdt => FeeGroup::C,
            Symbol::SamsungUsdt => FeeGroup::C,
            Symbol::SpyUsdt => FeeGroup::C,
            Symbol::BmnrUsdt => FeeGroup::C,
            Symbol::GooglUsdt => FeeGroup::C,
            Symbol::IntcUsdt => FeeGroup::C,
            Symbol::HoodUsdt => FeeGroup::C,
            Symbol::CoinUsdt => FeeGroup::C,
            Symbol::PltrUsdt => FeeGroup::C,
            Symbol::SqqqUsdt => FeeGroup::C,
            Symbol::AaplUsdt => FeeGroup::C,
            Symbol::ClUsdt => FeeGroup::C,
            Symbol::XagUsdt => FeeGroup::C,
            Symbol::SnxxUsdt => FeeGroup::C,
            Symbol::SpcxUsdt => FeeGroup::C,
            Symbol::SndkUsdt => FeeGroup::C,
            Symbol::SoxlUsdt => FeeGroup::C,
            Symbol::NbisUsdt => FeeGroup::C,
            Symbol::OpenaiUsdt => FeeGroup::C,
            Symbol::SoxxUsdt => FeeGroup::C,
            Symbol::MuuUsdt => FeeGroup::C,
            Symbol::IbitUsdt => FeeGroup::C,
            Symbol::UvxyUsdt => FeeGroup::C,
            Symbol::CopperUsdt => FeeGroup::C,
            Symbol::BzUsdt => FeeGroup::C,
            Symbol::EwyUsdt => FeeGroup::C,
            Symbol::MetaUsdt => FeeGroup::C,
            Symbol::MsftUsdt => FeeGroup::C,
            Symbol::AvgoUsdt => FeeGroup::C,
            Symbol::TsmUsdt => FeeGroup::C,
            Symbol::AmznUsdt => FeeGroup::C,
            Symbol::OrclUsdt => FeeGroup::C,
            Symbol::XptUsdt => FeeGroup::C,
        }
    }
}

impl fmt::Display for FeeGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Round a floating point value to `decimals` decimal places.
pub fn round_to(value: f64, decimals: i32) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let factor = 10f64.powi(decimals);
    let rounded = (value * factor).round() / factor;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

/// A 1s or aggregated candle bar matching the arena JSON schema.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandleBar {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
    pub flow: f64,
    pub timestamp: String,
    pub ts_ns: Option<i64>,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub bid_qty: Option<f64>,
    pub ask_qty: Option<f64>,
}

/// Latest best bid/offer snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BboSnapshot {
    pub bid: f64,
    pub ask: f64,
    pub bid_qty: f64,
    pub ask_qty: f64,
    pub ts_ms: i64,
}

/// Market metadata and 60s / 5m rolling statistics for `GET /api/v1/arena/markets`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketMeta {
    pub symbol: String,
    pub category: MarketCategory,
    pub fee_group: FeeGroup,
    pub taker_fee_rate: f64,
    pub taker_fee_bps: f64,
    pub round_trip_fee_bps: f64,
    pub mark_price: Option<f64>,
    pub change_60s_pct: Option<f64>,
    pub vol_60s_bps: Option<f64>,
    #[serde(default)]
    pub vol_5m_bps: Option<f64>,
    pub volume_60s_usdt: Option<f64>,
    pub available: bool,
    /// Whether the latest live Bitget BBO for this symbol is fresh.
    #[serde(default)]
    pub bbo_fresh: bool,
    /// Age in milliseconds of the latest received live BBO, if any.
    #[serde(default)]
    pub bbo_age_ms: Option<i64>,
}

impl MarketMeta {
    /// Build the metadata frame for one symbol before live stats are attached.
    pub fn for_symbol(symbol: Symbol) -> MarketMeta {
        let fee_group = symbol.fee_group();
        let taker_fee_rate = fee_group.taker_fee_rate();
        MarketMeta {
            symbol: symbol.as_str().to_string(),
            category: symbol.category(),
            fee_group,
            taker_fee_rate,
            taker_fee_bps: fee_group.taker_fee_bps(),
            round_trip_fee_bps: fee_group.round_trip_fee_bps(),
            mark_price: None,
            change_60s_pct: None,
            vol_60s_bps: None,
            vol_5m_bps: None,
            volume_60s_usdt: None,
            available: false,
            bbo_fresh: false,
            bbo_age_ms: None,
        }
    }
}

/// `GET /api/v1/arena/markets` response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaMarketsResponse {
    pub markets: Vec<MarketMeta>,
    /// Number of Bitget public WS shard connections configured (<=12 symbols each).
    #[serde(default)]
    pub ws_shards_total: usize,
    /// Number of Bitget public WS shard connections currently online.
    #[serde(default)]
    pub ws_shards_connected: usize,
    /// Cumulative reconnect attempts across all WS shards.
    #[serde(default)]
    pub ws_reconnect_attempts: u64,
    /// Number of symbols with a fresh live BBO right now.
    #[serde(default)]
    pub live_bbo_symbols: usize,
}

/// `GET /api/v1/arena/candles` response envelope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArenaCandlesResponse {
    pub symbol: String,
    pub tf: String,
    pub candles: Vec<CandleBar>,
}

/// `GET /health` response body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub engine: String,
}

impl HealthResponse {
    pub fn ok() -> Self {
        HealthResponse {
            status: "ok".to_string(),
            engine: "rust".to_string(),
        }
    }
}

/// Market engine configuration (WS/REST endpoints, timeouts, TTLs).
#[derive(Debug, Clone)]
pub struct MarketConfig {
    pub ws_url: String,
    pub rest_base_url: Option<String>,
    pub timeout: Duration,
    pub stale_after: Duration,
    pub ping_interval: Duration,
    pub ws_backoff_initial: Duration,
    pub ws_backoff_max: Duration,
    pub fills_seed_interval: Duration,
    pub rest_cache_ttl: Duration,
    pub rest_cooldown: Duration,
}

impl Default for MarketConfig {
    fn default() -> Self {
        let ws_url = std::env::var("BITGET_PUBLIC_WS_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "wss://ws.bitget.com/v2/ws/public".to_string());
        let rest_base_url = std::env::var("BITGET_PUBLIC_REST_URL")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .or_else(|| Some("https://api.bitget.com".to_string()));
        MarketConfig {
            ws_url,
            rest_base_url,
            timeout: Duration::from_secs(3),
            stale_after: Duration::from_secs(10),
            ping_interval: Duration::from_secs(20),
            ws_backoff_initial: Duration::from_millis(500),
            ws_backoff_max: Duration::from_secs(10),
            fills_seed_interval: Duration::from_secs(20),
            rest_cache_ttl: Duration::from_secs(15),
            rest_cooldown: Duration::from_secs(15),
        }
    }
}

impl MarketConfig {
    /// Configuration for offline deterministic tests (no external REST calls).
    pub fn offline_for_tests() -> Self {
        MarketConfig {
            ws_url: "ws://127.0.0.1:0/unused".to_string(),
            rest_base_url: None,
            timeout: Duration::from_millis(500),
            stale_after: Duration::from_secs(10),
            ping_interval: Duration::from_secs(20),
            ws_backoff_initial: Duration::from_millis(50),
            ws_backoff_max: Duration::from_millis(200),
            fills_seed_interval: Duration::from_secs(20),
            rest_cache_ttl: Duration::from_secs(15),
            rest_cooldown: Duration::from_secs(15),
        }
    }
}

/// HTTP server configuration.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub bind_addr: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        let bind_addr = std::env::var("SNIPED_BIND_ADDR")
            .ok()
            .filter(|value| !value.trim().is_empty())
            .unwrap_or_else(|| "127.0.0.1:8080".to_string());
        ServerConfig { bind_addr }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fee_group_mapping_matches_python_contract() {
        // Group A (1.5 bps / 3.0 bps round-trip)
        for symbol in [
            Symbol::BtcUsdt,
            Symbol::EthUsdt,
            Symbol::SolUsdt,
            Symbol::XrpUsdt,
            Symbol::DogeUsdt,
            Symbol::PepeUsdt,
            Symbol::SuiUsdt,
            Symbol::HypeUsdt,
            Symbol::TaoUsdt,
            Symbol::AdaUsdt,
            Symbol::OndoUsdt,
            Symbol::LtcUsdt,
        ] {
            assert_eq!(symbol.fee_group(), FeeGroup::A);
            assert_eq!(symbol.fee_group().taker_fee_rate(), 0.00015);
            assert_eq!(symbol.fee_group().taker_fee_bps(), 1.5);
            assert_eq!(symbol.fee_group().round_trip_fee_bps(), 3.0);
        }
        // Group B (2.0 bps / 4.0 bps round-trip)
        for symbol in [
            Symbol::ZecUsdt,
            Symbol::NearUsdt,
            Symbol::StrkUsdt,
            Symbol::EnaUsdt,
            Symbol::WldUsdt,
            Symbol::UniUsdt,
            Symbol::AlgoUsdt,
            Symbol::ArbUsdt,
            Symbol::BnbUsdt,
            Symbol::LinkUsdt,
            Symbol::AvaxUsdt,
            Symbol::XplUsdt,
        ] {
            assert_eq!(symbol.fee_group(), FeeGroup::B);
            assert_eq!(symbol.fee_group().taker_fee_rate(), 0.00020);
            assert_eq!(symbol.fee_group().taker_fee_bps(), 2.0);
            assert_eq!(symbol.fee_group().round_trip_fee_bps(), 4.0);
        }
        // Group C RWA (0.65 bps / 1.3 bps round-trip)
        let group_c = Symbol::ARENA_MARKETS
            .iter()
            .filter(|symbol| symbol.fee_group() == FeeGroup::C)
            .count();
        assert_eq!(group_c, 48);
        for symbol in Symbol::ARENA_MARKETS {
            if symbol.fee_group() == FeeGroup::C {
                assert_eq!(symbol.category(), MarketCategory::Rwa);
                assert_eq!(symbol.fee_group().taker_fee_rate(), 0.000065);
                assert_eq!(symbol.fee_group().taker_fee_bps(), 0.65);
                assert_eq!(symbol.fee_group().round_trip_fee_bps(), 1.3);
            }
        }
    }

    #[test]
    fn crypto_categories_and_arena_market_list() {
        assert_eq!(Symbol::BtcUsdt.category(), MarketCategory::Crypto);
        assert_eq!(Symbol::EthUsdt.category(), MarketCategory::Crypto);
        assert_eq!(Symbol::SuiUsdt.category(), MarketCategory::Crypto);
        assert_eq!(Symbol::HypeUsdt.category(), MarketCategory::Crypto);
        assert_eq!(Symbol::ZecUsdt.category(), MarketCategory::Crypto);
        assert_eq!(Symbol::ALL.len(), 72);
        assert_eq!(Symbol::ARENA_MARKETS.len(), 72);
        assert_eq!(Symbol::ARENA_MARKETS[0], Symbol::BtcUsdt);
        assert!(Symbol::ARENA_MARKETS.contains(&Symbol::BtcUsdt));
        assert!(Symbol::ARENA_MARKETS.contains(&Symbol::ZecUsdt));
        assert!(Symbol::ARENA_MARKETS.contains(&Symbol::XptUsdt));
    }

    #[test]
    fn symbol_parsing_accepts_normalized_and_bitget_ids() {
        assert_eq!(Symbol::parse_symbol("eth-usdt").unwrap(), Symbol::EthUsdt);
        assert_eq!(Symbol::parse_symbol(" BTCUSDT ").unwrap(), Symbol::BtcUsdt);
        assert_eq!(Symbol::parse_symbol("zec-usdt").unwrap(), Symbol::ZecUsdt);
        assert_eq!(Symbol::parse_symbol("doge-usdt").unwrap(), Symbol::DogeUsdt);
        assert_eq!(Symbol::from_bitget_id("ZECUSDT"), Some(Symbol::ZecUsdt));
        assert_eq!(Symbol::from_bitget_id("MSTRUSDT"), Some(Symbol::MstrUsdt));
        assert_eq!(
            Symbol::from_bitget_id("SKHYNIXUSDT"),
            Some(Symbol::SkhynixUsdt)
        );
        assert!(Symbol::parse_symbol("NOTREAL-USDT").is_err());
    }

    #[test]
    fn candle_bar_serializes_all_nullable_fields() {
        let bar = CandleBar {
            open: 1.0,
            high: 1.1,
            low: 0.9,
            close: 1.05,
            volume: 12.0,
            flow: 0.25,
            timestamp: "2026-12-26T00:00:00Z".to_string(),
            ts_ns: Some(1_798_243_200_000_000_000),
            bid: None,
            ask: None,
            bid_qty: None,
            ask_qty: None,
        };
        let value = serde_json::to_value(&bar).unwrap();
        assert!(value.as_object().unwrap().contains_key("bid"));
        assert!(value.get("bid").unwrap().is_null());
        assert_eq!(
            value.get("ts_ns").unwrap().as_i64(),
            Some(1_798_243_200_000_000_000)
        );
    }

    #[test]
    fn market_meta_defaults_vol_5m_bps_for_backward_compat() {
        let meta = MarketMeta::for_symbol(Symbol::EthUsdt);
        assert_eq!(meta.vol_60s_bps, None);
        assert_eq!(meta.vol_5m_bps, None);

        let legacy_json = serde_json::json!({
            "symbol": "ETH-USDT",
            "category": "CRYPTO",
            "fee_group": "A",
            "taker_fee_rate": 0.00015,
            "taker_fee_bps": 1.5,
            "round_trip_fee_bps": 3.0,
            "mark_price": 2500.0,
            "change_60s_pct": 0.12,
            "vol_60s_bps": 8.1,
            "volume_60s_usdt": 12500.0,
            "available": true
        });
        let parsed: MarketMeta = serde_json::from_value(legacy_json).unwrap();
        assert_eq!(parsed.vol_60s_bps, Some(8.1));
        assert_eq!(parsed.vol_5m_bps, None);
    }
}
