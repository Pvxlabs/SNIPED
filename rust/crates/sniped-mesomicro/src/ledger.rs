//! WAL SQLite Live Trade Persistence (`live_trades.sqlite`) & Round Settlement Recorder.
//!
//! 100% backward-compatible with existing `policy_version=2/3/4` records via non-destructive
//! `ALTER TABLE` column migration, while eliminating intra-round `LOCK` PnL/fee double-counting
//! and persisting full-precision Real-BBO execution prices (`entry_bid`, `entry_ask`,
//! `exit_bid`, `exit_ask`, `exec_entry_price`, `exec_exit_price`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use chrono::{DateTime, SecondsFormat, Utc};
use parking_lot::Mutex;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::meso_updater::assert_safe_player_path;
use crate::strategy::{parse_iso_to_epoch, EntryGateDiag, LiveBar1s, MesoMicroV2Strategy};
use crate::universe::{
    resolve_fee_group_and_bp, CLIENT_POLICY_VERSION, TRACK_ARM2_HARD_MODE2, TRACK_ARM5_HIGH_RR,
    TRACK_ARM_S3_EXIT_V25,
};

pub const LIVE_TRADES_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS trades (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL DEFAULT 'sniped_arena_mesomicro_v2',
    actor TEXT NOT NULL,
    track TEXT NOT NULL,
    symbol TEXT NOT NULL,
    round_id TEXT,
    round_number INTEGER,
    fee_group TEXT,
    side TEXT NOT NULL,
    entry_ts REAL NOT NULL,
    entry_ts_iso TEXT NOT NULL,
    exit_ts REAL NOT NULL,
    exit_ts_iso TEXT NOT NULL,
    entry_price REAL NOT NULL,
    exit_price REAL NOT NULL,
    entry_bid REAL,
    entry_ask REAL,
    exit_bid REAL,
    exit_ask REAL,
    bbo_spread_bps REAL,
    exit_spread_bps REAL,
    fee_bps REAL,
    fee_usdt REAL,
    gross_pnl_usdt REAL,
    gross_roe_pct REAL,
    net_pnl_usdt REAL NOT NULL,
    net_roe_pct REAL NOT NULL,
    hold_seconds REAL,
    close_reason TEXT,
    exit_reason TEXT,
    trail_armed INTEGER DEFAULT 0,
    stacks INTEGER DEFAULT 1,
    max_stacks INTEGER DEFAULT 1,
    initial_margin REAL,
    base_leverage INTEGER,
    effective_leverage INTEGER,
    taker_fee_rate REAL,
    mae_roe_pct REAL,
    peak_roe_pct REAL,
    z_meso_blend REAL,
    z_edge_60m REAL,
    z_edge_180m REAL,
    p_liq50_1h_dir REAL,
    p_tox_dir REAL,
    atr15_bps REAL,
    ridge_v_usdt REAL,
    policy_version INTEGER,
    features_json TEXT,
    logits_json TEXT,
    exit_features_json TEXT,
    events_json TEXT,
    created_at TEXT NOT NULL,
    exec_entry_price REAL,
    exec_exit_price REAL
);
CREATE INDEX IF NOT EXISTS idx_v2_trades_symbol_entry_ts ON trades(symbol, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_track_entry_ts ON trades(track, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_entry_ts ON trades(entry_ts);
";

const BBO_MIGRATION_COLUMNS: [(&str, &str); 6] = [
    ("entry_bid", "REAL"),
    ("entry_ask", "REAL"),
    ("exit_bid", "REAL"),
    ("exit_ask", "REAL"),
    ("exec_entry_price", "REAL"),
    ("exec_exit_price", "REAL"),
];

fn migrate_trades_schema(conn: &Connection) -> Result<Vec<String>, String> {
    let mut stmt = conn
        .prepare("PRAGMA table_info(trades)")
        .map_err(|e| format!("PRAGMA table_info(trades) error: {e}"))?;
    let existing: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(|e| format!("table_info query error: {e}"))?
        .flatten()
        .collect();
    drop(stmt);

    let mut added = Vec::new();
    for (col, ty) in BBO_MIGRATION_COLUMNS {
        if !existing.contains(col) {
            let ddl = format!("ALTER TABLE trades ADD COLUMN {col} {ty};");
            conn.execute_batch(&ddl)
                .map_err(|e| format!("SQLite ALTER TABLE add {col} error: {e}"))?;
            tracing::info!("[MESOMICRO-V2 DB] Migrated trades schema: added column {col} {ty}");
            added.push(col.to_string());
        }
    }
    Ok(added)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackTradeSummary {
    pub trades: u64,
    pub wins: u64,
    pub win_rate_pct: f64,
    pub net_pnl_usdt: f64,
    pub fees_usdt: f64,
}

#[derive(Debug, Clone)]
pub struct TradeRowInsert {
    pub source: String,
    pub actor: String,
    pub track: String,
    pub symbol: String,
    pub round_id: String,
    pub round_number: Option<i64>,
    pub fee_group: String,
    pub side: String,
    pub entry_ts: f64,
    pub entry_ts_iso: String,
    pub exit_ts: f64,
    pub exit_ts_iso: String,
    pub entry_price: f64,
    pub exit_price: f64,
    pub entry_bid: Option<f64>,
    pub entry_ask: Option<f64>,
    pub exit_bid: Option<f64>,
    pub exit_ask: Option<f64>,
    pub bbo_spread_bps: Option<f64>,
    pub exit_spread_bps: Option<f64>,
    pub fee_bps: f64,
    pub fee_usdt: f64,
    pub gross_pnl_usdt: f64,
    pub gross_roe_pct: f64,
    pub net_pnl_usdt: f64,
    pub net_roe_pct: f64,
    pub hold_seconds: f64,
    pub close_reason: String,
    pub exit_reason: String,
    pub trail_armed: i64,
    pub stacks: i64,
    pub max_stacks: i64,
    pub initial_margin: f64,
    pub base_leverage: i64,
    pub effective_leverage: i64,
    pub taker_fee_rate: f64,
    pub mae_roe_pct: f64,
    pub peak_roe_pct: f64,
    pub z_meso_blend: Option<f64>,
    pub z_edge_60m: Option<f64>,
    pub z_edge_180m: Option<f64>,
    pub p_liq50_1h_dir: Option<f64>,
    pub p_tox_dir: Option<f64>,
    pub atr15_bps: Option<f64>,
    pub ridge_v_usdt: Option<f64>,
    pub policy_version: i64,
    pub features_json: String,
    pub logits_json: String,
    pub exit_features_json: String,
    pub events_json: String,
    pub created_at: String,
    pub exec_entry_price: Option<f64>,
    pub exec_exit_price: Option<f64>,
}

enum TradeWriteCmd {
    Insert {
        row: Box<TradeRowInsert>,
        ack: Option<mpsc::SyncSender<Result<i64, String>>>,
    },
    Flush(mpsc::SyncSender<()>),
    Shutdown,
}

struct LiveDbShared {
    path: PathBuf,
    conn: Mutex<Connection>,
    writer_tx: Mutex<Option<Sender<TradeWriteCmd>>>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

impl Drop for LiveDbShared {
    fn drop(&mut self) {
        let tx = self.writer_tx.get_mut().take();
        if let Some(tx) = tx {
            let (ack_tx, ack_rx) = mpsc::sync_channel(1);
            if tx.send(TradeWriteCmd::Flush(ack_tx)).is_ok() {
                let _ = ack_rx.recv();
            }
            let _ = tx.send(TradeWriteCmd::Shutdown);
        }
        if let Some(handle) = self.writer_handle.get_mut().take() {
            let _ = handle.join();
        }
    }
}

#[derive(Clone)]
pub struct LiveTradeDB {
    inner: Arc<LiveDbShared>,
}

fn insert_trade_row(conn: &Connection, r: &TradeRowInsert) -> Result<i64, String> {
    conn.execute(
        "INSERT INTO trades (
            source, actor, track, symbol, round_id, round_number, fee_group, side,
            entry_ts, entry_ts_iso, exit_ts, exit_ts_iso,
            entry_price, exit_price, entry_bid, entry_ask, exit_bid, exit_ask,
            bbo_spread_bps, exit_spread_bps, fee_bps, fee_usdt,
            gross_pnl_usdt, gross_roe_pct, net_pnl_usdt, net_roe_pct,
            hold_seconds, close_reason, exit_reason, trail_armed,
            stacks, max_stacks, initial_margin, base_leverage, effective_leverage,
            taker_fee_rate, mae_roe_pct, peak_roe_pct,
            z_meso_blend, z_edge_60m, z_edge_180m, p_liq50_1h_dir, p_tox_dir,
            atr15_bps, ridge_v_usdt, policy_version,
            features_json, logits_json, exit_features_json, events_json, created_at,
            exec_entry_price, exec_exit_price
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
            ?9, ?10, ?11, ?12,
            ?13, ?14, ?15, ?16, ?17, ?18,
            ?19, ?20, ?21, ?22,
            ?23, ?24, ?25, ?26,
            ?27, ?28, ?29, ?30,
            ?31, ?32, ?33, ?34, ?35,
            ?36, ?37, ?38,
            ?39, ?40, ?41, ?42, ?43,
            ?44, ?45, ?46,
            ?47, ?48, ?49, ?50, ?51,
            ?52, ?53
        )",
        params![
            r.source,
            r.actor,
            r.track,
            r.symbol,
            r.round_id,
            r.round_number,
            r.fee_group,
            r.side,
            r.entry_ts,
            r.entry_ts_iso,
            r.exit_ts,
            r.exit_ts_iso,
            r.entry_price,
            r.exit_price,
            r.entry_bid,
            r.entry_ask,
            r.exit_bid,
            r.exit_ask,
            r.bbo_spread_bps,
            r.exit_spread_bps,
            r.fee_bps,
            r.fee_usdt,
            r.gross_pnl_usdt,
            r.gross_roe_pct,
            r.net_pnl_usdt,
            r.net_roe_pct,
            r.hold_seconds,
            r.close_reason,
            r.exit_reason,
            r.trail_armed,
            r.stacks,
            r.max_stacks,
            r.initial_margin,
            r.base_leverage,
            r.effective_leverage,
            r.taker_fee_rate,
            r.mae_roe_pct,
            r.peak_roe_pct,
            r.z_meso_blend,
            r.z_edge_60m,
            r.z_edge_180m,
            r.p_liq50_1h_dir,
            r.p_tox_dir,
            r.atr15_bps,
            r.ridge_v_usdt,
            r.policy_version,
            r.features_json,
            r.logits_json,
            r.exit_features_json,
            r.events_json,
            r.created_at,
            r.exec_entry_price,
            r.exec_exit_price,
        ],
    )
    .map_err(|e| format!("SQLite insert error: {e}"))?;
    Ok(conn.last_insert_rowid())
}

fn trade_writer_loop(conn: Connection, rx: Receiver<TradeWriteCmd>) {
    while let Ok(cmd) = rx.recv() {
        match cmd {
            TradeWriteCmd::Insert { row, ack } => {
                let res = insert_trade_row(&conn, &row);
                if let Some(ack_tx) = ack {
                    let _ = ack_tx.send(res);
                } else {
                    match res {
                        Ok(row_id) => tracing::info!(
                            "[{} DB] SETTLED id={row_id} track={} side={} reason={} net={:+.4}U ({:+.2}%) fee={:.4}U hold={:.1}s stacks={} exec={:.6}->{:.6}",
                            row.actor,
                            row.track,
                            row.side,
                            row.exit_reason,
                            row.net_pnl_usdt,
                            row.net_roe_pct,
                            row.fee_usdt,
                            row.hold_seconds,
                            row.max_stacks.max(1),
                            row.exec_entry_price.unwrap_or(row.entry_price),
                            row.exec_exit_price.unwrap_or(row.exit_price),
                        ),
                        Err(err) => tracing::error!(
                            "[{} DB] insert error: {err}",
                            row.actor
                        ),
                    }
                }
            }
            TradeWriteCmd::Flush(ack) => {
                let _ = ack.send(());
            }
            TradeWriteCmd::Shutdown => break,
        }
    }
}

impl LiveTradeDB {
    pub fn open(path: &Path) -> Result<Self, String> {
        assert_safe_player_path(path)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let conn = Connection::open(path).map_err(|e| format!("SQLite open error: {e}"))?;
        conn.execute_batch(
            "PRAGMA busy_timeout=5000;
             PRAGMA journal_mode=WAL;
             PRAGMA synchronous=NORMAL;",
        )
        .map_err(|e| format!("SQLite PRAGMA error: {e}"))?;
        conn.execute_batch(LIVE_TRADES_SCHEMA)
            .map_err(|e| format!("SQLite schema error: {e}"))?;
        migrate_trades_schema(&conn)?;

        // Dedicated writer connection/thread: frame callbacks only enqueue in memory;
        // SQLite disk IO never runs on the Tokio worker threads.
        let writer_conn =
            Connection::open(path).map_err(|e| format!("SQLite writer open error: {e}"))?;
        writer_conn
            .execute_batch("PRAGMA busy_timeout=5000; PRAGMA synchronous=NORMAL;")
            .map_err(|e| format!("SQLite writer PRAGMA error: {e}"))?;
        let (tx, rx) = mpsc::channel::<TradeWriteCmd>();
        let writer_handle = thread::Builder::new()
            .name("sniped-ledger-writer".to_string())
            .spawn(move || trade_writer_loop(writer_conn, rx))
            .map_err(|e| format!("SQLite writer thread spawn error: {e}"))?;

        Ok(Self {
            inner: Arc::new(LiveDbShared {
                path: path.to_path_buf(),
                conn: Mutex::new(conn),
                writer_tx: Mutex::new(Some(tx)),
                writer_handle: Mutex::new(Some(writer_handle)),
            }),
        })
    }

    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    pub fn journal_mode(&self) -> String {
        let guard = self.inner.conn.lock();
        guard
            .query_row("PRAGMA journal_mode;", [], |row| row.get::<_, String>(0))
            .unwrap_or_default()
    }

    /// Non-blocking enqueue used by hot frame callbacks. Returns immediately after handing
    /// the fully-built row to the dedicated SQLite writer thread.
    pub fn enqueue_trade(&self, r: &TradeRowInsert) -> Result<(), String> {
        let tx = self
            .inner
            .writer_tx
            .lock()
            .clone()
            .ok_or_else(|| "SQLite writer channel closed".to_string())?;
        tx.send(TradeWriteCmd::Insert {
            row: Box::new(r.clone()),
            ack: None,
        })
        .map_err(|_| "SQLite writer thread unavailable".to_string())
    }

    /// Wait until every previously enqueued write has been applied by the writer thread.
    pub fn flush(&self) -> Result<(), String> {
        let tx = self
            .inner
            .writer_tx
            .lock()
            .clone()
            .ok_or_else(|| "SQLite writer channel closed".to_string())?;
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(TradeWriteCmd::Flush(ack_tx))
            .map_err(|_| "SQLite writer thread unavailable".to_string())?;
        ack_rx
            .recv()
            .map_err(|_| "SQLite writer thread terminated".to_string())
    }

    /// Synchronous ordered insert (kept for boot/tests); still serialized on the writer thread.
    pub fn insert_trade(&self, r: &TradeRowInsert) -> Result<i64, String> {
        let tx = self
            .inner
            .writer_tx
            .lock()
            .clone()
            .ok_or_else(|| "SQLite writer channel closed".to_string())?;
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(TradeWriteCmd::Insert {
            row: Box::new(r.clone()),
            ack: Some(ack_tx),
        })
        .map_err(|_| "SQLite writer thread unavailable".to_string())?;
        ack_rx
            .recv()
            .map_err(|_| "SQLite writer thread terminated".to_string())?
    }

    pub fn count_trades(&self) -> u64 {
        let _ = self.flush();
        let guard = self.inner.conn.lock();
        guard
            .query_row("SELECT COUNT(*) FROM trades", [], |row| row.get::<_, i64>(0))
            .unwrap_or(0)
            .max(0) as u64
    }

    /// Recover already-persisted intra-round booked `(net_pnl_usdt, fee_usdt)` for an active
    /// unsettled round across process hot-restarts (e.g., an open round that executed an
    /// intra-round `LOCK` prior to restart).
    pub fn booked_totals_for_round(
        &self,
        symbol: &str,
        round_id: &str,
        round_number: Option<i64>,
    ) -> Option<(f64, f64)> {
        let _ = self.flush();
        let guard = self.inner.conn.lock();
        let sym_up = symbol.to_ascii_uppercase();
        if !round_id.is_empty() {
            if let Ok((cnt, pnl, fee)) = guard.query_row(
                "SELECT COUNT(*), COALESCE(SUM(net_pnl_usdt), 0.0), COALESCE(SUM(fee_usdt), 0.0)
                 FROM trades WHERE UPPER(symbol) = ?1 AND round_id = ?2",
                params![sym_up, round_id],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)),
            ) {
                if cnt > 0 {
                    return Some((pnl, fee));
                }
            }
        }
        if let Some(rn) = round_number {
            if let Ok((cnt, pnl, fee)) = guard.query_row(
                "SELECT COUNT(*), COALESCE(SUM(net_pnl_usdt), 0.0), COALESCE(SUM(fee_usdt), 0.0)
                 FROM trades WHERE UPPER(symbol) = ?1 AND round_number = ?2",
                params![sym_up, rn],
                |r| Ok((r.get::<_, i64>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)),
            ) {
                if cnt > 0 {
                    return Some((pnl, fee));
                }
            }
        }
        None
    }

    pub fn summary_by_track(&self) -> serde_json::Map<String, Value> {
        let _ = self.flush();
        let guard = self.inner.conn.lock();
        let mut out = serde_json::Map::new();
        for trk in [
            TRACK_ARM5_HIGH_RR,
            TRACK_ARM2_HARD_MODE2,
            TRACK_ARM_S3_EXIT_V25,
        ] {
            let mut n = 0u64;
            let mut wins = 0u64;
            let mut net_sum = 0.0f64;
            let mut fee_sum = 0.0f64;
            if let Ok(mut stmt) = guard.prepare(
                "SELECT net_pnl_usdt, COALESCE(fee_usdt, 0.0) FROM trades WHERE track = ?1",
            ) {
                if let Ok(rows) = stmt.query_map(params![trk], |r| {
                    Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?))
                }) {
                    for item in rows.flatten() {
                        n += 1;
                        if item.0 > 0.0 {
                            wins += 1;
                        }
                        net_sum += item.0;
                        fee_sum += item.1;
                    }
                }
            }
            let summary = TrackTradeSummary {
                trades: n,
                wins,
                win_rate_pct: if n > 0 {
                    ((wins as f64 / n as f64) * 10_000.0).round() / 100.0
                } else {
                    0.0
                },
                net_pnl_usdt: (net_sum * 10_000.0).round() / 10_000.0,
                fees_usdt: (fee_sum * 10_000.0).round() / 10_000.0,
            };
            out.insert(trk.to_string(), serde_json::to_value(summary).unwrap());
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Exact Real-BBO Fill Price & Zero-Truncation ROE Helpers
// ---------------------------------------------------------------------------

/// Resolve exact Real-BBO taker entry fill price (`ask` for LONG, `bid` for SHORT).
pub fn resolve_exact_entry_bbo_price(
    side: &str,
    entry_bid: Option<f64>,
    entry_ask: Option<f64>,
    fallback_price: Option<f64>,
) -> Option<f64> {
    let primary = if side.eq_ignore_ascii_case("LONG") {
        entry_ask.filter(|&p| p > 0.0)
    } else if side.eq_ignore_ascii_case("SHORT") {
        entry_bid.filter(|&p| p > 0.0)
    } else {
        None
    };
    primary
        .or(match (entry_bid, entry_ask) {
            (Some(b), Some(a)) if b > 0.0 && a >= b => Some(0.5 * (b + a)),
            _ => None,
        })
        .or_else(|| fallback_price.filter(|&p| p > 0.0))
}

/// Resolve exact Real-BBO taker exit fill price (`bid` for LONG, `ask` for SHORT).
/// Never parses 2-decimal `@ $XX.XX` toast strings.
pub fn resolve_exact_exit_bbo_price(
    side: &str,
    exit_bid: Option<f64>,
    exit_ask: Option<f64>,
    fallback_mark_price: Option<f64>,
    fallback_entry_price: f64,
) -> f64 {
    let primary = if side.eq_ignore_ascii_case("LONG") {
        exit_bid.filter(|&p| p > 0.0)
    } else if side.eq_ignore_ascii_case("SHORT") {
        exit_ask.filter(|&p| p > 0.0)
    } else {
        None
    };
    primary
        .or(match (exit_bid, exit_ask) {
            (Some(b), Some(a)) if b > 0.0 && a >= b => Some(0.5 * (b + a)),
            _ => None,
        })
        .or_else(|| fallback_mark_price.filter(|&p| p > 0.0))
        .unwrap_or(fallback_entry_price)
}

/// Compute exact Real-BBO fill PnL and ROE (`(gross_pnl, fee_usdt, net_pnl, gross_roe_pct, net_roe_pct)`),
/// eliminating 2-decimal / 4-decimal rounding distortion on sub-$2 symbols (`XRP`, `DOGE`, `ONDO`, etc.).
pub fn compute_exact_bbo_fill_metrics(
    side: &str,
    exec_entry_price: f64,
    exec_exit_price: f64,
    open_notional_usdt: f64,
    initial_margin_usdt: f64,
    taker_fee_rate: f64,
) -> (f64, f64, f64, f64, f64) {
    if exec_entry_price <= 0.0 || exec_exit_price <= 0.0 || open_notional_usdt <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let dir = if side.eq_ignore_ascii_case("LONG") {
        1.0
    } else {
        -1.0
    };
    let fee_rate = taker_fee_rate.max(0.0);
    let gross_pnl =
        open_notional_usdt * dir * ((exec_exit_price - exec_entry_price) / exec_entry_price);
    let open_fee = open_notional_usdt * fee_rate;
    let exit_notional = open_notional_usdt * (exec_exit_price / exec_entry_price);
    let close_fee = exit_notional * fee_rate;
    let fee_usdt = open_fee + close_fee;
    let net_pnl = gross_pnl - fee_usdt;
    let gross_roe_pct = if initial_margin_usdt > 0.0 {
        (gross_pnl / initial_margin_usdt) * 100.0
    } else {
        0.0
    };
    let net_roe_pct = if initial_margin_usdt > 0.0 {
        (net_pnl / initial_margin_usdt) * 100.0
    } else {
        0.0
    };
    (gross_pnl, fee_usdt, net_pnl, gross_roe_pct, net_roe_pct)
}

fn same_round_key(
    a_id: &str,
    a_num: Option<i64>,
    b_id: &str,
    b_num: Option<i64>,
) -> bool {
    if !a_id.is_empty() && !b_id.is_empty() {
        a_id == b_id && (a_num == b_num || a_num.is_none() || b_num.is_none())
    } else {
        a_num.is_some() && a_num == b_num
    }
}

// ---------------------------------------------------------------------------
// Event Text Parsers (`_event_fee`, `_event_locked`, `_classify_close_event`)
// Note: `parse_event_price` is retired from trade execution price recording.
// ---------------------------------------------------------------------------

fn parse_money_token(s: &str) -> Option<f64> {
    let mut cleaned = String::new();
    for ch in s.trim_start().chars() {
        if ch.is_ascii_digit() || ch == '.' {
            cleaned.push(ch);
        } else if ch == ',' {
            continue;
        } else {
            break;
        }
    }
    if cleaned.is_empty() || cleaned == "." {
        None
    } else {
        cleaned.parse::<f64>().ok()
    }
}

#[deprecated(note = "2-decimal @ $XX.XX toast parsing distorts low-price assets; use exact BBO resolve_exact_exit_bbo_price instead")]
pub fn parse_event_price(message: &str) -> Option<f64> {
    let idx = message.find('@')?;
    let after_at = message[idx + 1..].trim_start();
    let after_dollar = after_at.strip_prefix('$')?;
    parse_money_token(after_dollar)
}

pub fn parse_event_fee(message: &str) -> Option<f64> {
    let idx = message.find("FEE")?;
    let after_fee = message[idx + 3..].trim_start();
    let after_sign = after_fee.strip_prefix("-$")?;
    parse_money_token(after_sign)
}

pub fn parse_event_locked(message: &str) -> Option<f64> {
    let idx = message.find("LOCKED")?;
    let after_locked = message[idx + 6..].trim_start();
    let (sign, rest) = if let Some(r) = after_locked.strip_prefix("+$") {
        (1.0, r)
    } else if let Some(r) = after_locked.strip_prefix("$-") {
        (-1.0, r)
    } else {
        let r = after_locked.strip_prefix("-$")?;
        (-1.0, r)
    };
    parse_money_token(rest).map(|v| sign * v)
}

pub fn classify_close_event(message: &str) -> Option<&'static str> {
    let up = message.to_ascii_uppercase();
    if up.contains("TRAIL LOCK") || up.contains("RATCHET LOCK") {
        Some("LOCK")
    } else if up.contains("TARGET HIT") {
        Some("TARGET_HIT")
    } else if up.contains("MAX HOLD 60S") || up.contains("MAX HOLD 3600S") {
        Some("TIME_UP")
    } else if up.contains("REVERSE") || up.contains("FLIP CLOSE") {
        Some("REVERSE")
    } else if up.contains("LIQUIDAT") {
        Some("LIQUIDATED")
    } else if up.contains("CLOSE") && (up.contains("LONG @") || up.contains("SHORT @")) {
        Some("CLOSE")
    } else {
        None
    }
}

pub fn extract_entry_event_epoch(events: &[Value]) -> Option<f64> {
    let mut fallback = None;
    for ev in events {
        let msg = ev.get("message").and_then(Value::as_str).unwrap_or("");
        if msg.contains("(FEE -$") && (msg.contains("SNIPED ") || msg.contains("COMBO x")) {
            let ts = ev
                .get("timestamp")
                .and_then(Value::as_str)
                .and_then(parse_iso_to_epoch);
            if msg.contains("SNIPED ") {
                return ts;
            }
            if fallback.is_none() {
                fallback = ts;
            }
        }
    }
    fallback
}

fn epoch_to_iso(epoch: f64) -> String {
    let secs = epoch.floor() as i64;
    let nanos = ((epoch - (secs as f64)).clamp(0.0, 0.999_999_999) * 1_000_000_000.0) as u32;
    DateTime::<Utc>::from_timestamp(secs, nanos)
        .unwrap_or_else(Utc::now)
        .to_rfc3339_opts(SecondsFormat::Micros, false)
}

#[derive(Debug, Clone)]
struct TrackedPosition {
    symbol: String,
    round_id: String,
    round_number: Option<i64>,
    side: String,
    entry_ts: f64,
    entry_ts_iso: String,
    entry_price: f64,
    exec_entry_price: f64,
    entry_bid: Option<f64>,
    entry_ask: Option<f64>,
    entry_spread_bps: Option<f64>,
    initial_margin: f64,
    base_leverage: i64,
    effective_leverage: i64,
    fee_group: String,
    taker_fee_rate: f64,
    stacks: i64,
    max_stacks: i64,
    fees_paid: f64,
    booked_pnl_at_entry: f64,
    booked_fees_at_entry: f64,
    trail_armed: i64,
    entry_diag: EntryGateDiag,
    entry_snapshot: Value,
    entry_logits: Value,
    combo_snapshots: Vec<Value>,
    peak_roe_pct: f64,
    mae_roe_pct: f64,
    seen_event_ids: HashSet<String>,
    policy_version: i64,
}

pub struct LiveTradeRecorderV2 {
    symbol: String,
    db: LiveTradeDB,
    position: Option<TrackedPosition>,
    /// Raw `stats.cumulative_pnl` last reported by Arena (only updates on round finalization).
    server_cum_pnl: Option<f64>,
    /// Effective cumulative PnL anchor (`server_cum_pnl + round_booked_pnl`), advancing immediately
    /// on intra-round `LOCK` / `REVERSE` closures so subsequent fills in the same round are never double-counted.
    last_cum_pnl: Option<f64>,
    active_round_id: String,
    active_round_number: Option<i64>,
    round_booked_pnl: f64,
    round_booked_fees: f64,
    round_initialized: bool,
}

impl LiveTradeRecorderV2 {
    pub fn new(symbol: &str, db: LiveTradeDB) -> Self {
        Self {
            symbol: symbol.to_string(),
            db,
            position: None,
            server_cum_pnl: None,
            last_cum_pnl: None,
            active_round_id: String::new(),
            active_round_number: None,
            round_booked_pnl: 0.0,
            round_booked_fees: 0.0,
            round_initialized: false,
        }
    }

    pub fn last_cum_pnl_anchor(&self) -> Option<f64> {
        self.last_cum_pnl
    }

    pub fn round_booked_pnl(&self) -> f64 {
        self.round_booked_pnl
    }

    fn current_bbo(bars: &[LiveBar1s]) -> (Option<f64>, Option<f64>, Option<f64>) {
        for bar in bars.iter().rev().take(5) {
            if let (Some(b), Some(a)) = (bar.bid, bar.ask) {
                if b > 0.0 && a >= b {
                    let mid = 0.5 * (b + a);
                    let spread = (mid > 0.0).then_some((a - b) / mid * 1e4);
                    return (Some(b), Some(a), spread);
                }
            }
        }
        let Some(last) = bars.last() else {
            return (None, None, None);
        };
        (last.bid, last.ask, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn observe_frame(
        &mut self,
        mtype: &str,
        msg_ok: Option<bool>,
        rnd: &Value,
        unrealized_roe_pct: f64,
        policy_version_wire: u32,
        bars: &[LiveBar1s],
        strategy: &mut MesoMicroV2Strategy,
        now_wall: f64,
        now_mono: f64,
    ) {
        if mtype == "policy_updated" || (mtype == "act_result" && msg_ok == Some(false)) {
            return;
        }
        if !rnd.is_object() {
            return;
        }

        let symbol = rnd
            .get("symbol")
            .and_then(Value::as_str)
            .unwrap_or(&self.symbol)
            .to_ascii_uppercase();
        let round_id = rnd
            .get("round_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let round_number = rnd.get("round_number").and_then(Value::as_i64);
        let side = rnd
            .get("position_side")
            .and_then(Value::as_str)
            .unwrap_or("FLAT")
            .to_ascii_uppercase();
        let status = rnd
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("RUNNING")
            .to_ascii_uppercase();
        let stacks = rnd
            .get("position_stacks")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let trade_count = rnd
            .get("trade_count")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let events: &[Value] = rnd
            .get("events")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let cum_now = rnd.pointer("/stats/cumulative_pnl").and_then(Value::as_f64);

        if !self.round_initialized {
            self.round_initialized = true;
            self.active_round_id = round_id.clone();
            self.active_round_number = round_number;
            if status == "RUNNING" && trade_count > 0 {
                if let Some((db_pnl, db_fees)) =
                    self.db.booked_totals_for_round(&symbol, &round_id, round_number)
                {
                    self.round_booked_pnl = db_pnl;
                    self.round_booked_fees = db_fees;
                } else if side == "FLAT" {
                    self.round_booked_pnl =
                        rnd.get("net_pnl").and_then(Value::as_f64).unwrap_or(0.0);
                    self.round_booked_fees =
                        rnd.get("fees_paid").and_then(Value::as_f64).unwrap_or(0.0);
                }
            }
            self.server_cum_pnl = cum_now;
            self.last_cum_pnl = cum_now.map(|c| c + self.round_booked_pnl);
        } else if self.server_cum_pnl.is_none() && cum_now.is_some() {
            self.server_cum_pnl = cum_now;
            self.last_cum_pnl = cum_now.map(|c| c + self.round_booked_pnl);
        }

        let prev_server_cum = self.server_cum_pnl;
        let prev_anchor_cum = self.last_cum_pnl;

        if let Some(pos) = self.position.take() {
            let is_same_round =
                same_round_key(&round_id, round_number, &pos.round_id, pos.round_number);
            let same_open_round = is_same_round && side == pos.side && status == "RUNNING";
            if same_open_round {
                // Position remains open in this round; absorb any cross-symbol cumulative_pnl updates
                // while preserving our intra-round `round_booked_pnl` offset.
                if let Some(cur) = cum_now {
                    self.server_cum_pnl = Some(cur);
                    self.last_cum_pnl = Some(cur + self.round_booked_pnl);
                }
                self.position = Some(pos);
            } else {
                let is_intra_round_close = is_same_round && status == "RUNNING";
                let close_events: Vec<Value> = events
                    .iter()
                    .filter(|ev| {
                        let id = ev.get("id").and_then(Value::as_str).unwrap_or("");
                        !pos.seen_event_ids.contains(id)
                    })
                    .cloned()
                    .collect();
                self.finalize_position(
                    pos,
                    rnd,
                    &round_id,
                    round_number,
                    &side,
                    &status,
                    is_intra_round_close,
                    events,
                    &close_events,
                    cum_now,
                    prev_server_cum,
                    prev_anchor_cum,
                    now_wall,
                    now_mono,
                    bars,
                    strategy,
                );
            }
        } else {
            let is_same_active = same_round_key(
                &round_id,
                round_number,
                &self.active_round_id,
                self.active_round_number,
            );
            if !is_same_active || status != "RUNNING" {
                self.round_booked_pnl = 0.0;
                self.round_booked_fees = 0.0;
                self.active_round_id = round_id.clone();
                self.active_round_number = round_number;
            }
            if let Some(cur) = cum_now {
                self.server_cum_pnl = Some(cur);
                self.last_cum_pnl = Some(cur + self.round_booked_pnl);
            }
        }

        if self.position.is_none() && status == "RUNNING" && (side == "LONG" || side == "SHORT") {
            if !same_round_key(
                &round_id,
                round_number,
                &self.active_round_id,
                self.active_round_number,
            ) {
                self.round_booked_pnl = 0.0;
                self.round_booked_fees = 0.0;
                self.active_round_id = round_id.clone();
                self.active_round_number = round_number;
                if let Some(cur) = cum_now {
                    self.server_cum_pnl = Some(cur);
                    self.last_cum_pnl = Some(cur);
                }
            }

            let (bid, ask, spread) = Self::current_bbo(bars);
            let seen_event_ids: HashSet<String> = events
                .iter()
                .filter_map(|ev| ev.get("id").and_then(Value::as_str).map(ToString::to_string))
                .collect();
            let entry_ts = extract_entry_event_epoch(events).unwrap_or(now_wall);
            let wire_entry_fallback = rnd
                .get("entry_price")
                .and_then(Value::as_f64)
                .filter(|&p| p > 0.0)
                .or_else(|| bars.last().map(|b| b.close).filter(|&p| p > 0.0))
                .or_else(|| rnd.get("mark_price").and_then(Value::as_f64).filter(|&p| p > 0.0));
            let exec_entry_price =
                resolve_exact_entry_bbo_price(&side, bid, ask, wire_entry_fallback).unwrap_or(0.0);
            let (default_grp, default_bp) = resolve_fee_group_and_bp(&symbol);
            let taker_fee_rate = rnd
                .get("taker_fee_rate")
                .and_then(Value::as_f64)
                .unwrap_or(default_bp * 1e-4);
            let st_pos = strategy.position_state.as_ref();
            let entry_diag = st_pos.map(|s| s.entry_diag.clone()).unwrap_or_default();
            let trail_armed = i64::from(st_pos.is_some_and(|s| s.trail_armed));
            let pv = i64::from(
                CLIENT_POLICY_VERSION
                    .max(strategy.policy_version)
                    .max(policy_version_wire),
            );
            let fees_paid_init = rnd
                .get("fees_paid")
                .and_then(Value::as_f64)
                .unwrap_or(self.round_booked_fees)
                .max(self.round_booked_fees);

            tracing::info!(
                "[{} DB] OPEN round={} #{:?} track={} side={} exec_entry={exec_entry_price:.6} (bid={:?} ask={:?})",
                strategy.actor_name,
                &round_id[..round_id.len().min(8)],
                round_number,
                strategy.track.as_str(),
                side,
                bid,
                ask,
            );

            self.position = Some(TrackedPosition {
                symbol,
                round_id,
                round_number,
                side,
                entry_ts,
                entry_ts_iso: epoch_to_iso(entry_ts),
                entry_price: exec_entry_price,
                exec_entry_price,
                entry_bid: bid,
                entry_ask: ask,
                entry_spread_bps: spread,
                initial_margin: rnd
                    .get("initial_margin")
                    .and_then(Value::as_f64)
                    .unwrap_or(10.0),
                base_leverage: rnd
                    .get("base_leverage")
                    .and_then(Value::as_i64)
                    .unwrap_or(100),
                effective_leverage: rnd
                    .get("effective_leverage")
                    .or_else(|| rnd.get("base_leverage"))
                    .and_then(Value::as_i64)
                    .unwrap_or(100),
                fee_group: rnd
                    .get("fee_group")
                    .and_then(Value::as_str)
                    .unwrap_or(default_grp)
                    .to_string(),
                taker_fee_rate,
                stacks: stacks.max(1),
                max_stacks: stacks.max(1),
                fees_paid: fees_paid_init,
                booked_pnl_at_entry: self.round_booked_pnl,
                booked_fees_at_entry: self.round_booked_fees,
                trail_armed,
                entry_diag,
                entry_snapshot: strategy.feature_snapshot_json(),
                entry_logits: strategy.logits_snapshot_json(),
                combo_snapshots: Vec::new(),
                peak_roe_pct: unrealized_roe_pct,
                mae_roe_pct: unrealized_roe_pct,
                seen_event_ids,
                policy_version: pv,
            });
        } else if let Some(pos) = &mut self.position {
            pos.peak_roe_pct = pos.peak_roe_pct.max(unrealized_roe_pct);
            pos.mae_roe_pct = pos.mae_roe_pct.min(unrealized_roe_pct);
            if strategy.position_state.as_ref().is_some_and(|s| s.trail_armed) {
                pos.trail_armed = 1;
            }
            for ev in events.iter().rev() {
                let id = ev.get("id").and_then(Value::as_str).unwrap_or("");
                if !id.is_empty() && !pos.seen_event_ids.contains(id) {
                    let msg_txt = ev.get("message").and_then(Value::as_str).unwrap_or("");
                    if msg_txt.contains("COMBO x") || msg_txt.contains("EXTEND · HOLD TIMER RESET")
                    {
                        let ts = ev
                            .get("timestamp")
                            .and_then(Value::as_str)
                            .and_then(parse_iso_to_epoch)
                            .unwrap_or(now_wall);
                        pos.combo_snapshots.push(json!({
                            "ts": ts,
                            "message": msg_txt,
                            "stacks": stacks,
                            "entry_price": rnd.get("entry_price"),
                        }));
                    }
                    pos.seen_event_ids.insert(id.to_string());
                }
            }
            // Only update exact BBO VWAP entry price when an actual stack/combo add occurred;
            // never clobber unrounded BBO `exec_entry_price` with 4-decimal `rnd.entry_price`.
            if stacks > pos.stacks {
                let (cur_bid, cur_ask, _) = Self::current_bbo(bars);
                let add_fill = resolve_exact_entry_bbo_price(
                    &pos.side,
                    cur_bid,
                    cur_ask,
                    rnd.get("entry_price").and_then(Value::as_f64),
                );
                if let Some(fill) = add_fill.filter(|&p| p > 0.0) {
                    if pos.exec_entry_price > 0.0 {
                        let old_w = pos.stacks.max(1) as f64;
                        let add_w = (stacks - pos.stacks.max(1)).max(1) as f64;
                        let total_qty = (old_w / pos.exec_entry_price) + (add_w / fill);
                        if total_qty > 0.0 {
                            let new_vwap = (old_w + add_w) / total_qty;
                            pos.exec_entry_price = new_vwap;
                            pos.entry_price = new_vwap;
                        }
                    } else {
                        pos.exec_entry_price = fill;
                        pos.entry_price = fill;
                    }
                }
            }
            if let Some(im) = rnd.get("initial_margin").and_then(Value::as_f64) {
                pos.initial_margin = im;
            }
            if let Some(fp) = rnd.get("fees_paid").and_then(Value::as_f64) {
                pos.fees_paid = pos.fees_paid.max(fp);
            }
            pos.stacks = pos.stacks.max(stacks);
            pos.max_stacks = pos.max_stacks.max(stacks);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_position(
        &mut self,
        pos: TrackedPosition,
        rnd: &Value,
        cur_round_id: &str,
        cur_round_number: Option<i64>,
        cur_side: &str,
        status: &str,
        is_intra_round_close: bool,
        all_events: &[Value],
        close_events: &[Value],
        cum_now: Option<f64>,
        prev_server_cum: Option<f64>,
        prev_anchor_cum: Option<f64>,
        now_wall: f64,
        now_mono: f64,
        bars: &[LiveBar1s],
        strategy: &mut MesoMicroV2Strategy,
    ) {
        let initial_margin = if pos.initial_margin > 0.0 {
            pos.initial_margin
        } else {
            rnd.get("initial_margin")
                .and_then(Value::as_f64)
                .unwrap_or(10.0)
        };

        let (exit_bid, exit_ask, exit_spread) = Self::current_bbo(bars);
        let fallback_mark = bars
            .last()
            .map(|b| b.close)
            .filter(|&p| p > 0.0)
            .or_else(|| rnd.get("mark_price").and_then(Value::as_f64).filter(|&p| p > 0.0));
        let exec_entry_price = pos.exec_entry_price;
        let exec_exit_price = resolve_exact_exit_bbo_price(
            &pos.side,
            exit_bid,
            exit_ask,
            fallback_mark,
            exec_entry_price,
        );
        let entry_price = exec_entry_price;
        let exit_price = exec_exit_price;

        let mut close_reason: Option<String> = None;
        let mut close_fee = 0.0f64;
        let mut locked_net: Option<f64> = None;

        for ev in close_events {
            let msg_txt = ev.get("message").and_then(Value::as_str).unwrap_or("");
            if let Some(reason) = classify_close_event(msg_txt) {
                close_reason = Some(reason.to_string());
                if let Some(cf) = parse_event_fee(msg_txt) {
                    close_fee = cf;
                }
                locked_net = parse_event_locked(msg_txt);
                break;
            }
        }
        let close_reason = close_reason.unwrap_or_else(|| {
            let end_reason = rnd
                .get("end_reason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_uppercase();
            if status == "WIN" || status == "LOSS" {
                if end_reason.is_empty() {
                    status.to_string()
                } else {
                    end_reason
                }
            } else {
                "ARENA_CLOSED".to_string()
            }
        });

        let trade_margin_basis = (initial_margin + pos.booked_pnl_at_entry).max(0.01);
        let open_notional = trade_margin_basis * (pos.base_leverage.max(1) as f64);
        let (_bbo_gross_pnl, bbo_fee_usdt, bbo_net_pnl, _bbo_gross_roe, _bbo_net_roe) =
            compute_exact_bbo_fill_metrics(
                &pos.side,
                exec_entry_price,
                exec_exit_price,
                open_notional,
                initial_margin,
                pos.taker_fee_rate,
            );
        let has_exact_bbo = (pos.entry_bid.is_some() || pos.entry_ask.is_some())
            && (exit_bid.is_some() || exit_ask.is_some())
            && exec_entry_price > 0.0
            && exec_exit_price > 0.0;

        let entry_open_fee = (pos.fees_paid - pos.booked_fees_at_entry).max(0.0);
        let eff_entry_open_fee = if entry_open_fee > 1e-9 {
            entry_open_fee
        } else {
            open_notional * pos.taker_fee_rate.max(0.0)
        };
        let fees_paid_snapshot = rnd.get("fees_paid").and_then(Value::as_f64).unwrap_or(0.0);

        let (net_pnl, fee_usdt) = if is_intra_round_close {
            // Round is still RUNNING after an intra-round close (`LOCK` -> FLAT, or `FLIP`/`REVERSE`).
            // `stats.cumulative_pnl` has NOT booked this round yet (any change in `cum_now` is from other symbols).
            if let Some(cur_cum) = cum_now {
                self.server_cum_pnl = Some(cur_cum);
            }
            if cur_side == "FLAT" && rnd.get("net_pnl").and_then(Value::as_f64).is_some() {
                let resolved_net =
                    rnd.get("net_pnl").and_then(Value::as_f64).unwrap() - pos.booked_pnl_at_entry;
                let resolved_fee = if fees_paid_snapshot > pos.booked_fees_at_entry + 1e-9 {
                    fees_paid_snapshot - pos.booked_fees_at_entry
                } else if close_fee > 1e-9 {
                    eff_entry_open_fee + close_fee
                } else {
                    bbo_fee_usdt
                };
                self.active_round_id = pos.round_id.clone();
                self.active_round_number = pos.round_number;
                self.round_booked_pnl = pos.booked_pnl_at_entry + resolved_net;
                self.round_booked_fees = pos.booked_fees_at_entry + resolved_fee;
                self.last_cum_pnl = self.server_cum_pnl.map(|c| c + self.round_booked_pnl);
                (resolved_net, resolved_fee)
            } else if let Some(locked) = locked_net {
                let resolved_net = locked - eff_entry_open_fee;
                let resolved_fee = if close_fee > 1e-9 {
                    eff_entry_open_fee + close_fee
                } else {
                    bbo_fee_usdt
                };
                self.active_round_id = pos.round_id.clone();
                self.active_round_number = pos.round_number;
                self.round_booked_pnl = pos.booked_pnl_at_entry + resolved_net;
                self.round_booked_fees = pos.booked_fees_at_entry + resolved_fee;
                self.last_cum_pnl = self.server_cum_pnl.map(|c| c + self.round_booked_pnl);
                (resolved_net, resolved_fee)
            } else {
                let resolved_net = bbo_net_pnl;
                let resolved_fee = bbo_fee_usdt;
                self.active_round_id = pos.round_id.clone();
                self.active_round_number = pos.round_number;
                self.round_booked_pnl = pos.booked_pnl_at_entry + resolved_net;
                self.round_booked_fees = pos.booked_fees_at_entry + resolved_fee;
                self.last_cum_pnl = self.server_cum_pnl.map(|c| c + self.round_booked_pnl);
                (resolved_net, resolved_fee)
            }
        } else {
            // Round SETTLED (either `status == WIN|LOSS` on same round, or `CLOSE` immediately bumped `round_number + 1`).
            let same_settled_round = same_round_key(
                cur_round_id,
                cur_round_number,
                &pos.round_id,
                pos.round_number,
            ) && (status == "WIN" || status == "LOSS");

            let (resolved_net, resolved_fee) = if same_settled_round
                && rnd.get("net_pnl").and_then(Value::as_f64).is_some()
            {
                let rn =
                    rnd.get("net_pnl").and_then(Value::as_f64).unwrap() - pos.booked_pnl_at_entry;
                let rf = if fees_paid_snapshot > pos.booked_fees_at_entry + 1e-9 {
                    fees_paid_snapshot - pos.booked_fees_at_entry
                } else if close_fee > 1e-9 {
                    eff_entry_open_fee + close_fee
                } else {
                    bbo_fee_usdt
                };
                (rn, rf)
            } else if let (Some(prev_anchor), Some(cur_cum)) = (prev_anchor_cum, cum_now) {
                let server_moved =
                    prev_server_cum.is_some_and(|ps| (cur_cum - ps).abs() > 1e-9);
                if server_moved
                    || pos.booked_pnl_at_entry.abs() > 1e-9
                    || !has_exact_bbo
                    || bbo_net_pnl.abs() <= 0.02
                {
                    let rf = if entry_open_fee + close_fee > 1e-9 {
                        eff_entry_open_fee + close_fee
                    } else {
                        bbo_fee_usdt
                    };
                    (cur_cum - prev_anchor, rf)
                } else {
                    (bbo_net_pnl, bbo_fee_usdt)
                }
            } else if has_exact_bbo {
                (bbo_net_pnl, bbo_fee_usdt)
            } else if let Some(locked) = locked_net {
                let rf = if close_fee > 1e-9 {
                    eff_entry_open_fee + close_fee
                } else {
                    bbo_fee_usdt
                };
                (locked - eff_entry_open_fee, rf)
            } else {
                (0.0, 0.0)
            };

            // Round is finalized: clear intra-round booked accumulators and sync `last_cum_pnl` to `cum_now`.
            self.round_booked_pnl = 0.0;
            self.round_booked_fees = 0.0;
            self.active_round_id = cur_round_id.to_string();
            self.active_round_number = cur_round_number;
            if let Some(cur_cum) = cum_now {
                self.server_cum_pnl = Some(cur_cum);
                self.last_cum_pnl = Some(cur_cum);
            }

            (resolved_net, resolved_fee)
        };

        let gross_pnl = net_pnl + fee_usdt;
        let net_roe = if initial_margin > 0.0 {
            net_pnl / initial_margin * 100.0
        } else {
            0.0
        };
        let gross_roe = if initial_margin > 0.0 {
            gross_pnl / initial_margin * 100.0
        } else {
            0.0
        };
        let notional = open_notional.max(1e-9);
        let fee_bps = fee_usdt / notional * 1e4;
        let hold_seconds = (now_wall - pos.entry_ts).max(0.0);

        let (strategy_tag, strategy_act, strategy_reason) =
            strategy.consume_exit_tag(&pos.round_id, &pos.side, now_mono, 30.0);
        let exit_reason = strategy_tag
            .clone()
            .unwrap_or_else(|| close_reason.clone());

        let close_ev_slice: Vec<&Value> = close_events.iter().take(8).collect();
        let round_ev_slice: Vec<Value> = all_events
            .iter()
            .take(12)
            .map(|ev| {
                json!({
                    "ts": ev.get("timestamp"),
                    "message": ev.get("message"),
                })
            })
            .collect();

        let events_json = serde_json::to_string(&json!({
            "close_events": close_ev_slice,
            "combo_snapshots": pos.combo_snapshots,
            "strategy_exit": {
                "tag": strategy_tag,
                "action": strategy_act,
                "reason": strategy_reason,
            },
            "round_events": round_ev_slice,
        }))
        .unwrap_or_else(|_| "{}".to_string());

        let row = TradeRowInsert {
            source: "sniped_arena_mesomicro_v2".to_string(),
            actor: strategy.actor_name.clone(),
            track: strategy.track.as_str().to_string(),
            symbol: pos.symbol,
            round_id: pos.round_id,
            round_number: pos.round_number,
            fee_group: pos.fee_group,
            side: pos.side.clone(),
            entry_ts: pos.entry_ts,
            entry_ts_iso: pos.entry_ts_iso,
            exit_ts: now_wall,
            exit_ts_iso: epoch_to_iso(now_wall),
            entry_price,
            exit_price,
            entry_bid: pos.entry_bid,
            entry_ask: pos.entry_ask,
            exit_bid,
            exit_ask,
            bbo_spread_bps: pos.entry_spread_bps,
            exit_spread_bps: exit_spread,
            fee_bps,
            fee_usdt,
            gross_pnl_usdt: gross_pnl,
            gross_roe_pct: gross_roe,
            net_pnl_usdt: net_pnl,
            net_roe_pct: net_roe,
            hold_seconds,
            close_reason,
            exit_reason: exit_reason.clone(),
            trail_armed: pos.trail_armed,
            stacks: pos.stacks.max(1),
            max_stacks: pos.max_stacks.max(1),
            initial_margin,
            base_leverage: pos.base_leverage,
            effective_leverage: pos.effective_leverage,
            taker_fee_rate: pos.taker_fee_rate,
            mae_roe_pct: pos.mae_roe_pct,
            peak_roe_pct: pos.peak_roe_pct,
            z_meso_blend: pos.entry_diag.z_edge_blend,
            z_edge_60m: pos.entry_diag.z_edge_60m,
            z_edge_180m: pos.entry_diag.z_edge_180m,
            p_liq50_1h_dir: pos.entry_diag.p_liq50_1h_dir,
            p_tox_dir: pos.entry_diag.p_tox_dir,
            atr15_bps: pos.entry_diag.atr15_bps,
            ridge_v_usdt: pos.entry_diag.ridge_v_usdt,
            policy_version: pos.policy_version.max(i64::from(CLIENT_POLICY_VERSION)),
            features_json: serde_json::to_string(&pos.entry_snapshot)
                .unwrap_or_else(|_| "{}".to_string()),
            logits_json: serde_json::to_string(&pos.entry_logits)
                .unwrap_or_else(|_| "{}".to_string()),
            exit_features_json: serde_json::to_string(&strategy.feature_snapshot_json())
                .unwrap_or_else(|_| "{}".to_string()),
            events_json,
            created_at: Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false),
            exec_entry_price: (exec_entry_price > 0.0).then_some(exec_entry_price),
            exec_exit_price: (exec_exit_price > 0.0).then_some(exec_exit_price),
        };

        if let Err(err) = self.db.enqueue_trade(&row) {
            tracing::error!("[{} DB] enqueue error: {err}", strategy.actor_name);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};

    fn sample_row(prefix: &str, i: usize) -> TradeRowInsert {
        let ep = 140.0 + i as f64 * 0.01;
        let xp = 140.5 + i as f64 * 0.01;
        TradeRowInsert {
            source: "sniped_arena_mesomicro_v2".to_string(),
            actor: format!("MESOMICRO-V2-{prefix}"),
            track: TRACK_ARM5_HIGH_RR.to_string(),
            symbol: format!("{prefix}-USDT"),
            round_id: format!("{prefix}-round-{i}"),
            round_number: Some(i as i64),
            fee_group: "C".to_string(),
            side: if i.is_multiple_of(2) { "LONG" } else { "SHORT" }.to_string(),
            entry_ts: 1_898_571_600.0 + i as f64,
            entry_ts_iso: "2026-12-30T05:00:00Z".to_string(),
            exit_ts: 1_898_571_660.0 + i as f64,
            exit_ts_iso: "2026-12-30T05:01:00Z".to_string(),
            entry_price: ep,
            exit_price: xp,
            entry_bid: Some(139.99),
            entry_ask: Some(140.01),
            exit_bid: Some(140.49),
            exit_ask: Some(140.51),
            bbo_spread_bps: Some(0.12),
            exit_spread_bps: Some(0.12),
            fee_bps: 3.0,
            fee_usdt: 0.065,
            gross_pnl_usdt: 0.5,
            gross_roe_pct: 5.0,
            net_pnl_usdt: 0.435,
            net_roe_pct: 4.35,
            hold_seconds: 60.0,
            close_reason: "CLOSE".to_string(),
            exit_reason: "ARM5_TRAIL_STOP".to_string(),
            trail_armed: 1,
            stacks: 1,
            max_stacks: 1,
            initial_margin: 10.0,
            base_leverage: 100,
            effective_leverage: 100,
            taker_fee_rate: 0.000065,
            mae_roe_pct: -1.0,
            peak_roe_pct: 6.0,
            z_meso_blend: Some(0.1),
            z_edge_60m: Some(0.1),
            z_edge_180m: Some(0.2),
            p_liq50_1h_dir: Some(0.05),
            p_tox_dir: Some(0.04),
            atr15_bps: Some(20.0),
            ridge_v_usdt: Some(0.2),
            policy_version: 4,
            features_json: "{}".to_string(),
            logits_json: "{}".to_string(),
            exit_features_json: "{}".to_string(),
            events_json: "{}".to_string(),
            created_at: "2026-12-30T05:01:00Z".to_string(),
            exec_entry_price: Some(ep),
            exec_exit_price: Some(xp),
        }
    }

    #[test]
    fn enqueue_is_nonblocking_and_flushes_in_order() {
        let dir =
            std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
        let path = dir.join("live_trades.sqlite");
        let db = LiveTradeDB::open(&path).expect("open db");

        // Hold the read connection lock: enqueue must not touch it (no lock-across-IO).
        let guard = db.inner.conn.lock();
        let t0 = Instant::now();
        for i in 0..64 {
            db.enqueue_trade(&sample_row("BTC", i)).unwrap();
        }
        assert!(
            t0.elapsed() < Duration::from_millis(250),
            "enqueue must return immediately without SQLite IO"
        );
        drop(guard);
        db.flush().expect("flush queued writes");

        assert_eq!(db.count_trades(), 64);
        let summary = db.summary_by_track();
        assert_eq!(summary[TRACK_ARM5_HIGH_RR]["trades"], 64);
        assert_eq!(db.journal_mode().to_ascii_lowercase(), "wal");

        drop(db);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_writers_are_serialized_through_writer_thread() {
        let dir =
            std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
        let path = dir.join("live_trades.sqlite");
        let db = Arc::new(LiveTradeDB::open(&path).expect("open db"));

        let mut handles = Vec::new();
        for t in 0..4 {
            let db = db.clone();
            handles.push(thread::spawn(move || {
                for i in 0..25 {
                    db.enqueue_trade(&sample_row(&format!("S{t}"), i)).unwrap();
                }
            }));
        }
        for h in handles {
            h.join().expect("writer thread join");
        }
        assert_eq!(db.count_trades(), 100);

        let sync_id = db.insert_trade(&sample_row("SYNC", 0)).expect("sync insert");
        assert!(sync_id > 0);
        assert_eq!(db.count_trades(), 101);

        // Schema preserves legacy 52 columns in identical positions + 2 BBO execution columns.
        {
            let conn = db.inner.conn.lock();
            let mut stmt = conn.prepare("PRAGMA table_info(trades)").unwrap();
            let cols: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .unwrap()
                .flatten()
                .collect();
            assert_eq!(cols.len(), 54);
            assert_eq!(cols[0], "id");
            assert_eq!(cols[1], "source");
            assert_eq!(cols[51], "created_at");
            assert_eq!(cols[52], "exec_entry_price");
            assert_eq!(cols[53], "exec_exit_price");
        }

        drop(db);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn backward_compatible_alter_table_preserves_legacy_52_col_rows() {
        let dir =
            std::env::temp_dir().join(format!("sniped-ledger-mig-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("live_trades.sqlite");
        {
            // Simulate pre-migration 52-column database from Tokyo sniped-prod
            let raw_conn = Connection::open(&path).unwrap();
            raw_conn
                .execute_batch(
                    "PRAGMA journal_mode=WAL;
                     CREATE TABLE trades (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source TEXT NOT NULL DEFAULT 'sniped_arena_mesomicro_v2',
                        actor TEXT NOT NULL,
                        track TEXT NOT NULL,
                        symbol TEXT NOT NULL,
                        round_id TEXT,
                        round_number INTEGER,
                        fee_group TEXT,
                        side TEXT NOT NULL,
                        entry_ts REAL NOT NULL,
                        entry_ts_iso TEXT NOT NULL,
                        exit_ts REAL NOT NULL,
                        exit_ts_iso TEXT NOT NULL,
                        entry_price REAL NOT NULL,
                        exit_price REAL NOT NULL,
                        entry_bid REAL,
                        entry_ask REAL,
                        exit_bid REAL,
                        exit_ask REAL,
                        bbo_spread_bps REAL,
                        exit_spread_bps REAL,
                        fee_bps REAL,
                        fee_usdt REAL,
                        gross_pnl_usdt REAL,
                        gross_roe_pct REAL,
                        net_pnl_usdt REAL NOT NULL,
                        net_roe_pct REAL NOT NULL,
                        hold_seconds REAL,
                        close_reason TEXT,
                        exit_reason TEXT,
                        trail_armed INTEGER DEFAULT 0,
                        stacks INTEGER DEFAULT 1,
                        max_stacks INTEGER DEFAULT 1,
                        initial_margin REAL,
                        base_leverage INTEGER,
                        effective_leverage INTEGER,
                        taker_fee_rate REAL,
                        mae_roe_pct REAL,
                        peak_roe_pct REAL,
                        z_meso_blend REAL,
                        z_edge_60m REAL,
                        z_edge_180m REAL,
                        p_liq50_1h_dir REAL,
                        p_tox_dir REAL,
                        atr15_bps REAL,
                        ridge_v_usdt REAL,
                        policy_version INTEGER,
                        features_json TEXT,
                        logits_json TEXT,
                        exit_features_json TEXT,
                        events_json TEXT,
                        created_at TEXT NOT NULL
                     );",
                )
                .unwrap();
            raw_conn
                .execute(
                    "INSERT INTO trades (
                        actor, track, symbol, round_id, round_number, side,
                        entry_ts, entry_ts_iso, exit_ts, exit_ts_iso,
                        entry_price, exit_price, net_pnl_usdt, net_roe_pct, created_at
                    ) VALUES (
                        'MESOMICRO-V2-DOGE', 'arm5_high_rr_trailing', 'DOGE-USDT', 'legacy-r22', 22, 'SHORT',
                        1798600000.0, '2026-12-30T14:00:00Z', 1798600120.0, '2026-12-30T14:02:00Z',
                        0.0472, 0.05, 4.79, 47.9, '2026-12-30T14:02:00Z'
                    )",
                    [],
                )
                .unwrap();
        }

        let db = LiveTradeDB::open(&path).expect("open & auto-migrate legacy 52-col DB");
        assert_eq!(db.count_trades(), 1);
        db.insert_trade(&sample_row("XRP", 1))
            .expect("insert post-migration row with exec_entry_price & exec_exit_price");
        assert_eq!(db.count_trades(), 2);

        {
            let conn = db.inner.conn.lock();
            let (legacy_sym, legacy_net, legacy_exec_ep): (String, f64, Option<f64>) = conn
                .query_row(
                    "SELECT symbol, net_pnl_usdt, exec_entry_price FROM trades WHERE id = 1",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .unwrap();
            assert_eq!(legacy_sym, "DOGE-USDT");
            assert!((legacy_net - 4.79).abs() < 1e-9);
            assert!(legacy_exec_ep.is_none());

            let (new_sym, new_exec_ep, new_exec_xp): (String, Option<f64>, Option<f64>) = conn
                .query_row(
                    "SELECT symbol, exec_entry_price, exec_exit_price FROM trades WHERE id = 2",
                    [],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .unwrap();
            assert_eq!(new_sym, "XRP-USDT");
            assert!(new_exec_ep.unwrap() > 0.0);
            assert!(new_exec_xp.unwrap() > 0.0);
        }

        drop(db);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_flushes_pending_queue_durably() {
        let dir =
            std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
        let path = dir.join("live_trades.sqlite");
        {
            let db = LiveTradeDB::open(&path).expect("open db");
            for i in 0..16 {
                db.enqueue_trade(&sample_row("ETH", i)).unwrap();
            }
            // Intentionally no explicit flush: Drop must drain the queue.
        }
        let reopened = LiveTradeDB::open(&path).expect("reopen db");
        assert_eq!(reopened.count_trades(), 16);
        drop(reopened);
        let _ = fs::remove_dir_all(&dir);
    }
}
