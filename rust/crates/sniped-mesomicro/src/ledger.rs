//! WAL SQLite Live Trade Persistence (`live_trades.sqlite`) & Round Settlement Recorder.
//!
//! 100% schema-compatible with existing `policy_version=2/3` records while tagging new
//! pure-Rust native settlements with `policy_version=4`.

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
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_v2_trades_symbol_entry_ts ON trades(symbol, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_track_entry_ts ON trades(track, entry_ts);
CREATE INDEX IF NOT EXISTS idx_v2_trades_entry_ts ON trades(entry_ts);
";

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
            features_json, logits_json, exit_features_json, events_json, created_at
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
            ?47, ?48, ?49, ?50, ?51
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
                            "[{} DB] SETTLED id={row_id} track={} side={} reason={} net={:+.4}U ({:+.2}%) fee={:.4}U hold={:.1}s stacks={}",
                            row.actor,
                            row.track,
                            row.side,
                            row.exit_reason,
                            row.net_pnl_usdt,
                            row.net_roe_pct,
                            row.fee_usdt,
                            row.hold_seconds,
                            row.max_stacks.max(1),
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

    pub fn summary_by_track(&self) -> serde_json::Map<String, Value> {
        let _ = self.flush();
        let guard = self.inner.conn.lock();
        let mut out = serde_json::Map::new();
        for trk in [TRACK_ARM5_HIGH_RR, TRACK_ARM2_HARD_MODE2] {
            let mut n = 0u64;
            let mut wins = 0u64;
            let mut net_sum = 0.0f64;
            let mut fee_sum = 0.0f64;
            if let Ok(mut stmt) =
                guard.prepare("SELECT net_pnl_usdt, COALESCE(fee_usdt, 0.0) FROM trades WHERE track = ?1")
            {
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
// Event Text Parsers (mirroring `_event_price`, `_event_fee`, `_event_locked`, `_classify_close_event`)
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
    last_cum_pnl: Option<f64>,
}

impl LiveTradeRecorderV2 {
    pub fn new(symbol: &str, db: LiveTradeDB) -> Self {
        Self {
            symbol: symbol.to_string(),
            db,
            position: None,
            last_cum_pnl: None,
        }
    }

    fn current_bbo(bars: &[LiveBar1s]) -> (Option<f64>, Option<f64>, Option<f64>) {
        let Some(last) = bars.last() else {
            return (None, None, None);
        };
        let bid = last.bid;
        let ask = last.ask;
        let spread = match (bid, ask) {
            (Some(b), Some(a)) if b > 0.0 && a >= b => {
                let mid = 0.5 * (b + a);
                (mid > 0.0).then_some((a - b) / mid * 1e4)
            }
            _ => None,
        };
        (bid, ask, spread)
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
        let events: &[Value] = rnd
            .get("events")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let cum_now = rnd.pointer("/stats/cumulative_pnl").and_then(Value::as_f64);
        let mut cum_delta = None;
        if let (Some(prev), Some(cur)) = (self.last_cum_pnl, cum_now) {
            let diff = cur - prev;
            if diff.abs() > 1e-9 {
                cum_delta = Some(diff);
            }
        } else if self.last_cum_pnl.is_none() {
            self.last_cum_pnl = cum_now;
        }

        if let Some(pos) = self.position.take() {
            let same_open_round = round_id == pos.round_id
                && round_number == pos.round_number
                && side == pos.side
                && status == "RUNNING";
            if same_open_round {
                self.position = Some(pos);
            } else {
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
                    events,
                    &close_events,
                    cum_delta,
                    now_wall,
                    now_mono,
                    bars,
                    strategy,
                );
            }
        }

        if self.position.is_none() && status == "RUNNING" && (side == "LONG" || side == "SHORT") {
            let (bid, ask, spread) = Self::current_bbo(bars);
            let seen_event_ids: HashSet<String> = events
                .iter()
                .filter_map(|ev| ev.get("id").and_then(Value::as_str).map(ToString::to_string))
                .collect();
            let entry_ts = extract_entry_event_epoch(events).unwrap_or(now_wall);
            let entry_price = rnd
                .get("entry_price")
                .and_then(Value::as_f64)
                .or_else(|| rnd.get("mark_price").and_then(Value::as_f64))
                .unwrap_or(0.0);
            let (default_grp, default_bp) = resolve_fee_group_and_bp(&symbol);
            let taker_fee_rate = rnd
                .get("taker_fee_rate")
                .and_then(Value::as_f64)
                .unwrap_or(default_bp * 1e-4);
            let st_pos = strategy.position_state.as_ref();
            let entry_diag = st_pos
                .map(|s| s.entry_diag.clone())
                .unwrap_or_default();
            let trail_armed = i64::from(st_pos.is_some_and(|s| s.trail_armed));
            let pv = i64::from(
                CLIENT_POLICY_VERSION
                    .max(strategy.policy_version)
                    .max(policy_version_wire),
            );

            tracing::info!(
                "[{} DB] OPEN round={} #{:?} track={} side={} entry={entry_price:.6}",
                strategy.actor_name,
                &round_id[..round_id.len().min(8)],
                round_number,
                strategy.track.as_str(),
                side
            );

            self.position = Some(TrackedPosition {
                symbol,
                round_id,
                round_number,
                side,
                entry_ts,
                entry_ts_iso: epoch_to_iso(entry_ts),
                entry_price,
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
                fees_paid: rnd.get("fees_paid").and_then(Value::as_f64).unwrap_or(0.0),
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
            if let Some(ep) = rnd.get("entry_price").and_then(Value::as_f64) {
                pos.entry_price = ep;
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

        if let Some(cur) = cum_now {
            self.last_cum_pnl = Some(cur);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_position(
        &mut self,
        pos: TrackedPosition,
        rnd: &Value,
        all_events: &[Value],
        close_events: &[Value],
        cum_delta: Option<f64>,
        now_wall: f64,
        now_mono: f64,
        bars: &[LiveBar1s],
        strategy: &mut MesoMicroV2Strategy,
    ) {
        let status = rnd
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("RUNNING")
            .to_ascii_uppercase();
        let initial_margin = if pos.initial_margin > 0.0 {
            pos.initial_margin
        } else {
            rnd.get("initial_margin")
                .and_then(Value::as_f64)
                .unwrap_or(10.0)
        };
        let entry_price = pos.entry_price;
        let entry_fee_total = pos.fees_paid;

        let mut close_reason: Option<String> = None;
        let mut exit_price: Option<f64> = None;
        let mut close_fee = 0.0f64;
        let mut locked_net: Option<f64> = None;

        for ev in close_events {
            let msg_txt = ev.get("message").and_then(Value::as_str).unwrap_or("");
            if let Some(reason) = classify_close_event(msg_txt) {
                close_reason = Some(reason.to_string());
                exit_price = parse_event_price(msg_txt).or(exit_price);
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
                    status.clone()
                } else {
                    end_reason
                }
            } else {
                "ARENA_CLOSED".to_string()
            }
        });

        let exit_price = exit_price
            .filter(|&p| p > 0.0)
            .or_else(|| rnd.get("mark_price").and_then(Value::as_f64))
            .unwrap_or(entry_price);

        let mut net_pnl = cum_delta.filter(|d| d.abs() > 1e-9);
        if net_pnl.is_none() && (status == "WIN" || status == "LOSS") {
            net_pnl = rnd.get("net_pnl").and_then(Value::as_f64);
        }
        if net_pnl.is_none() {
            if let Some(locked) = locked_net {
                net_pnl = Some(locked - entry_fee_total);
            }
        }
        let net_pnl = net_pnl.unwrap_or(0.0);

        let fees_paid_snapshot = rnd.get("fees_paid").and_then(Value::as_f64).unwrap_or(0.0);
        let fee_usdt = if (status == "WIN" || status == "LOSS") && fees_paid_snapshot > 0.0 {
            fees_paid_snapshot
        } else {
            entry_fee_total + close_fee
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
        let notional = (initial_margin * (pos.base_leverage.max(1) as f64)).max(1e-9);
        let fee_bps = fee_usdt / notional * 1e4;
        let hold_seconds = (now_wall - pos.entry_ts).max(0.0);

        let (strategy_tag, strategy_act, strategy_reason) =
            strategy.consume_exit_tag(&pos.round_id, &pos.side, now_mono, 30.0);
        let exit_reason = strategy_tag
            .clone()
            .unwrap_or_else(|| close_reason.clone());
        let (exit_bid, exit_ask, exit_spread) = Self::current_bbo(bars);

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
            entry_price: 140.0 + i as f64 * 0.01,
            exit_price: 140.5 + i as f64 * 0.01,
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
        }
    }

    #[test]
    fn enqueue_is_nonblocking_and_flushes_in_order() {
        let dir = std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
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
        let dir = std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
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

        // Schema column count/names must remain identical to the v2/v3/v4 contract.
        {
            let conn = db.inner.conn.lock();
            let mut stmt = conn.prepare("PRAGMA table_info(trades)").unwrap();
            let cols: Vec<String> = stmt
                .query_map([], |row| row.get::<_, String>(1))
                .unwrap()
                .flatten()
                .collect();
            assert_eq!(cols.len(), 52);
            assert_eq!(cols[0], "id");
            assert_eq!(cols[1], "source");
            assert_eq!(cols[51], "created_at");
        }

        drop(db);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drop_flushes_pending_queue_durably() {
        let dir = std::env::temp_dir().join(format!("sniped-ledger-test-{}", uuid::Uuid::new_v4()));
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
