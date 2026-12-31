//! Async Tokio runtime orchestrating 72 lightweight `lite=1` Arena WS sessions,
//! causal 5-minute MesoFM refresh loop, on-demand HUD indicator publishing, and atomic `heartbeat.json`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use chrono::{DateTime, SecondsFormat, Utc};
use futures_util::{SinkExt, StreamExt};
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::{json, Value};
use sniped_arena::ArenaTickPoint;
use tokio::sync::Notify;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;
use url::Url;

use crate::kernels::regime::FIVE_MIN_MS;
use crate::ledger::{extract_entry_event_epoch, LiveTradeDB, LiveTradeRecorderV2};
use crate::meso_updater::{assert_safe_player_path, now_epoch_ms, CausalMeso5mUpdater};
use crate::models::ShadowBundle;
use crate::strategy::{
    compute_meso_z_edge_scalar, DualTrackPositionState, GroupAConcurrencyCoordinator, LiveBar1s,
    MesoMicroV2Strategy, MesoStateStore, MesoV25BarrierSnapshot, TickInput, BAR_BUFFER_CAP,
    MAX_MESO_STALENESS_MS, MESO_HISTORY_BARS,
};
use crate::universe::{
    normalize_sniped_pair, partition_symbol_shards, ACTOR_PREFIX, CLIENT_POLICY_VERSION,
    CLIENT_POLICY_VERSION_V5, RUNTIME_ENGINE_NAME, SYMBOL_SESSION_SHARD_SIZE,
};
use crate::v25::{V25Bundle, P_WHIPSAW_ENTRY_MAX};

pub const DEFAULT_WS_URL: &str = "ws://127.0.0.1:8000/api/v1/arena/agent/stream";

pub fn utc_now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)
}

pub fn ms_to_utc_iso(ts_ms: i64) -> Option<String> {
    if ts_ms <= 0 {
        return None;
    }
    DateTime::<Utc>::from_timestamp_millis(ts_ms)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
}

pub fn now_wall_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

pub fn read_proc_rss_mb() -> (f64, f64) {
    let mut rss_kb = 0.0f64;
    let mut hwm_kb = 0.0f64;
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    rss_kb = tok.parse::<f64>().unwrap_or(0.0);
                }
            } else if let Some(rest) = line.strip_prefix("VmHWM:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    hwm_kb = tok.parse::<f64>().unwrap_or(0.0);
                }
            }
        }
    }
    (
        ((rss_kb / 1024.0) * 100.0).round() / 100.0,
        ((hwm_kb / 1024.0) * 100.0).round() / 100.0,
    )
}

/// Async wrapper so `/proc/self/status` file IO never blocks a Tokio worker thread.
pub async fn read_proc_rss_mb_async() -> (f64, f64) {
    tokio::task::spawn_blocking(read_proc_rss_mb)
        .await
        .unwrap_or((0.0, 0.0))
}

pub fn parse_dotenv_file(path: &Path) -> HashMap<String, String> {
    let mut out = HashMap::new();
    let Ok(content) = fs::read_to_string(path) else {
        return out;
    };
    for raw_line in content.lines() {
        let mut line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(stripped) = line.strip_prefix("export ") {
            line = stripped.trim();
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let mut val = v.trim();
        if val.len() >= 2
            && ((val.starts_with('"') && val.ends_with('"'))
                || (val.starts_with('\'') && val.ends_with('\'')))
        {
            val = val[1..val.len() - 1].trim();
        }
        if !key.is_empty() {
            out.insert(key.to_string(), val.to_string());
        }
    }
    out
}

pub fn resolve_player_credentials(
    env_file: &Path,
    ws_url_override: Option<&str>,
    dry_run: bool,
) -> Result<(String, String), String> {
    let file_vars = parse_dotenv_file(env_file);
    let env_key = std::env::var("SNIPED_API_KEY").unwrap_or_default();
    let api_key = if !env_key.trim().is_empty() {
        env_key.trim().to_string()
    } else {
        file_vars
            .get("SNIPED_API_KEY")
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };

    let env_ws = std::env::var("SNIPED_WS_URL").unwrap_or_default();
    let ws_url = ws_url_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .or_else(|| (!env_ws.trim().is_empty()).then(|| env_ws.trim().to_string()))
        .or_else(|| {
            file_vars
                .get("SNIPED_WS_URL")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| DEFAULT_WS_URL.to_string());

    if api_key.is_empty() {
        if dry_run {
            return Ok(("DRY_RUN_PLACEHOLDER_KEY".to_string(), ws_url));
        }
        return Err(format!(
            "Missing SNIPED_API_KEY in {} (or environment).",
            env_file.display()
        ));
    }
    Ok((api_key, ws_url))
}

/// Resolve active policy version (`4` = legacy v4 Dual-Track rollback, `5` = MesoFM v2.5 + Arm_S3_Exit).
/// Precedence: CLI `--policy-version` > process env `SNIPED_POLICY_VERSION` > `.env` file > default `5`.
pub fn resolve_policy_version(cli_override: Option<u32>, env_file: &Path) -> Result<u32, String> {
    let resolved = if let Some(v) = cli_override {
        v
    } else if let Ok(raw) = std::env::var("SNIPED_POLICY_VERSION") {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            CLIENT_POLICY_VERSION_V5
        } else {
            trimmed
                .parse::<u32>()
                .map_err(|e| format!("Invalid SNIPED_POLICY_VERSION='{trimmed}': {e}"))?
        }
    } else {
        let file_vars = parse_dotenv_file(env_file);
        match file_vars
            .get("SNIPED_POLICY_VERSION")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            Some(raw) => raw
                .parse::<u32>()
                .map_err(|e| format!("Invalid SNIPED_POLICY_VERSION='{raw}' in {}: {e}", env_file.display()))?,
            None => CLIENT_POLICY_VERSION_V5,
        }
    };
    match resolved {
        CLIENT_POLICY_VERSION | CLIENT_POLICY_VERSION_V5 => Ok(resolved),
        other => Err(format!(
            "Unsupported SNIPED_POLICY_VERSION={other}; expected 4 (v4 rollback) or 5 (MesoFM v2.5 Arm_S3_Exit)"
        )),
    }
}

#[derive(Debug, Clone)]
pub struct V25ArtifactPaths {
    pub meso_v25_npz: PathBuf,
    pub coupling_v25_npz: PathBuf,
    pub coupling_v25_manifest: PathBuf,
    pub whipsaw_calibration_json: PathBuf,
}

pub fn resolve_v25_artifact_paths(
    env_file: &Path,
    cli_meso: Option<&Path>,
    cli_coupling: Option<&Path>,
    cli_manifest: Option<&Path>,
    cli_calib: Option<&Path>,
) -> V25ArtifactPaths {
    let file_vars = parse_dotenv_file(env_file);
    let pick = |cli: Option<&Path>, env_key: &str, default_name: &str| -> PathBuf {
        if let Some(p) = cli {
            return p.to_path_buf();
        }
        if let Ok(v) = std::env::var(env_key) {
            if !v.trim().is_empty() {
                return PathBuf::from(v.trim());
            }
        }
        if let Some(v) = file_vars.get(env_key).map(|s| s.trim()).filter(|s| !s.is_empty()) {
            return PathBuf::from(v);
        }
        PathBuf::from(default_name)
    };
    V25ArtifactPaths {
        meso_v25_npz: pick(cli_meso, "SNIPED_MESO_V25_NPZ", "mesofm_v2_5_frozen.npz"),
        coupling_v25_npz: pick(
            cli_coupling,
            "SNIPED_COUPLING_V25_NPZ",
            "coupling_v2_5_frozen.npz",
        ),
        coupling_v25_manifest: pick(
            cli_manifest,
            "SNIPED_COUPLING_V25_MANIFEST",
            "coupling_v2_5_manifest.json",
        ),
        whipsaw_calibration_json: pick(
            cli_calib,
            "SNIPED_WHIPSAW_CALIBRATION_JSON",
            "sep2026_p_whipsaw_calibration.json",
        ),
    }
}

/// Determine whether the synchronized 72-symbol `MesoFM v2.5` 5-minute barrier needs to run
/// for `cur_5m_boundary`. Relies strictly on `v25_snapshot.t_barrier_ms` (and the `+2.5s`
/// candle-finalization grace offset) rather than per-symbol legacy v2 packet timestamps so
/// persistently `inactive` symbols (e.g. closed RWA markets) never trigger 12s re-run storms.
pub fn should_refresh_v25_barrier(
    now_ms: i64,
    cur_5m_boundary: i64,
    last_target_5m_ms: i64,
    v25_snap: Option<&MesoV25BarrierSnapshot>,
) -> bool {
    if now_ms < cur_5m_boundary + 2_500 {
        return false;
    }
    cur_5m_boundary > last_target_5m_ms
        || v25_snap.is_none_or(|snap| snap.t_barrier_ms < cur_5m_boundary)
}

pub fn build_symbol_ws_url(base_ws_url: &str, symbol: &str, lite: bool) -> Result<String, String> {
    let mut parsed =
        Url::parse(base_ws_url).map_err(|e| format!("Invalid base WS URL '{base_ws_url}': {e}"))?;
    let existing: Vec<(String, String)> = parsed
        .query_pairs()
        .filter(|(k, _)| k != "symbol" && k != "lite")
        .map(|(k, v)| (k.into_owned(), v.into_owned()))
        .collect();
    {
        let mut qp = parsed.query_pairs_mut();
        qp.clear();
        for (k, v) in existing {
            qp.append_pair(&k, &v);
        }
        qp.append_pair("symbol", &normalize_sniped_pair(symbol));
        if lite {
            qp.append_pair("lite", "1");
        }
    }
    Ok(parsed.into())
}

// ---------------------------------------------------------------------------
// Per-Symbol Session Telemetry & WebSocket Client
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct SymbolSessionSnapshot {
    pub actor: String,
    pub track: String,
    pub track_hud_code: f64,
    pub fee_group: String,
    pub connected: bool,
    pub ws_url: String,
    pub ws_msgs: u64,
    pub reconnects: u64,
    pub feed_lag_sec: Option<f64>,
    pub bars_1s: usize,
    pub bbo_live: bool,
    pub spread_bps: f64,
    pub round_number: Option<u32>,
    pub status: Option<String>,
    pub side: Option<String>,
    pub stacks: Option<usize>,
    pub remaining_seconds: Option<f64>,
    pub meso_bar_close_utc: Option<String>,
    pub meso_age_sec: Option<f64>,
    pub meso_fresh: bool,
    pub z_meso: Option<f64>,
    pub ridge_v: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub p_whipsaw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub v5_safe_mode: Option<bool>,
    pub p_long: f64,
    pub p_short: f64,
    pub infer_last_ms: f64,
    pub infer_last_us: f64,
    pub gate_reason: String,
    pub liquidity_reason: String,
    pub hud_active: bool,
    pub position_state: Option<DualTrackPositionState>,
}

struct SessionMutableState {
    strategy: MesoMicroV2Strategy,
    recorder: LiveTradeRecorderV2,
    bars: Vec<LiveBar1s>,
    policy: Value,
    connected: bool,
    reconnect_count: u64,
    msg_count: u64,
    last_msg_mono: Option<f64>,
    prev_side: String,
    last_close_mono: Option<f64>,
    last_action_mono: f64,
    last_ind_bar_ts: String,
    hud_active: bool,
    round_number: Option<u32>,
    round_status: Option<String>,
    round_side: Option<String>,
    round_stacks: Option<usize>,
    remaining_seconds: Option<f64>,
}

pub struct SymbolArenaSession {
    pub symbol: String,
    pub base_sym: String,
    pub ws_url: String,
    api_key: String,
    reconnect_base_sec: f64,
    reconnect_max_sec: f64,
    action_cooldown_sec: f64,
    mono_origin: Instant,
    active_hud_viewers: Arc<AtomicUsize>,
    inner: Mutex<SessionMutableState>,
}

impl SymbolArenaSession {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        strategy: MesoMicroV2Strategy,
        symbol: String,
        api_key: String,
        ws_url: String,
        db: LiveTradeDB,
        reconnect_base_sec: f64,
        reconnect_max_sec: f64,
        action_cooldown_sec: f64,
        mono_origin: Instant,
        active_hud_viewers: Arc<AtomicUsize>,
    ) -> Self {
        let base_sym = strategy.base_sym.clone();
        let recorder = LiveTradeRecorderV2::new(&symbol, db);
        Self {
            symbol,
            base_sym,
            ws_url,
            api_key,
            reconnect_base_sec: reconnect_base_sec.max(0.2),
            reconnect_max_sec: reconnect_max_sec.max(reconnect_base_sec.max(0.2)),
            action_cooldown_sec: action_cooldown_sec.max(0.05),
            mono_origin,
            active_hud_viewers,
            inner: Mutex::new(SessionMutableState {
                strategy,
                recorder,
                bars: Vec::with_capacity(BAR_BUFFER_CAP + 4),
                policy: json!({}),
                connected: false,
                reconnect_count: 0,
                msg_count: 0,
                last_msg_mono: None,
                prev_side: "FLAT".to_string(),
                last_close_mono: None,
                last_action_mono: -100.0,
                last_ind_bar_ts: String::new(),
                hud_active: false,
                round_number: None,
                round_status: None,
                round_side: None,
                round_stacks: None,
                remaining_seconds: None,
            }),
        }
    }

    fn now_mono(&self) -> f64 {
        self.mono_origin.elapsed().as_secs_f64()
    }

    fn set_hud_flag(&self, state: &mut SessionMutableState, new_flag: bool) {
        if state.hud_active == new_flag {
            return;
        }
        state.hud_active = new_flag;
        if new_flag {
            self.active_hud_viewers.fetch_add(1, Ordering::Relaxed);
        } else {
            let _ = self.active_hud_viewers.fetch_update(
                Ordering::Relaxed,
                Ordering::Relaxed,
                |cur| Some(cur.saturating_sub(1)),
            );
        }
    }

    pub fn snapshot(&self, meso_store: &MesoStateStore, now_ms: i64) -> SymbolSessionSnapshot {
        let now_m = self.now_mono();
        let guard = self.inner.lock();
        let st = &guard.strategy;
        let mpkt = meso_store.get(&st.base_sym);
        let m_fresh = mpkt
            .as_ref()
            .is_some_and(|p| p.is_fresh(now_ms, MAX_MESO_STALENESS_MS));
        let m_age = mpkt
            .as_ref()
            .map(|p| ((p.age_ms(now_ms) as f64) / 10.0).round() / 100.0);
        let z_m = mpkt
            .as_ref()
            .map(|p| {
                let z = compute_meso_z_edge_scalar(&p.z_edge_h, "60m_180m_blend");
                (z * 100_000.0).round() / 100_000.0
            });
        SymbolSessionSnapshot {
            actor: st.actor_name.clone(),
            track: st.track.as_str().to_string(),
            track_hud_code: st.track.hud_code(),
            fee_group: st.fee_group.to_string(),
            connected: guard.connected,
            ws_url: self.ws_url.clone(),
            ws_msgs: guard.msg_count,
            reconnects: guard.reconnect_count,
            feed_lag_sec: guard
                .last_msg_mono
                .map(|m| ((now_m - m).max(0.0) * 1000.0).round() / 1000.0),
            bars_1s: guard.bars.len(),
            bbo_live: st.last_bbo_live,
            spread_bps: (st.last_spread_bps * 1000.0).round() / 1000.0,
            round_number: guard.round_number,
            status: guard.round_status.clone(),
            side: guard.round_side.clone(),
            stacks: guard.round_stacks,
            remaining_seconds: guard.remaining_seconds,
            meso_bar_close_utc: mpkt.as_ref().and_then(|p| ms_to_utc_iso(p.bar_close_ts_ms)),
            meso_age_sec: m_age,
            meso_fresh: m_fresh,
            z_meso: z_m,
            ridge_v: st
                .last_ridge_v
                .map(|v| (v * 10_000.0).round() / 10_000.0),
            p_whipsaw: st
                .last_p_whipsaw
                .map(|v| (v * 1_000_000.0).round() / 1_000_000.0),
            v5_safe_mode: st.is_v5().then_some(st.last_v5_safe_mode),
            p_long: (st.last_p_long * 10_000.0).round() / 10_000.0,
            p_short: (st.last_p_short * 10_000.0).round() / 10_000.0,
            infer_last_ms: st.last_infer_ms,
            infer_last_us: st.last_infer_us,
            gate_reason: st.last_gate_reason.clone(),
            liquidity_reason: st.last_liquidity_reason.clone(),
            hud_active: guard.hud_active,
            position_state: st.position_state.clone(),
        }
    }

    fn track_subsec_bbo(state: &mut SessionMutableState, incoming: &[LiveBar1s]) {
        for b in incoming {
            if let (Some(bid), Some(ask)) = (b.bid, b.ask) {
                if bid > 0.0 && ask >= bid {
                    state
                        .strategy
                        .subsec_extremes
                        .entry(b.timestamp.clone())
                        .and_modify(|e| {
                            e.0 = e.0.min(bid);
                            e.1 = e.1.max(ask);
                        })
                        .or_insert((bid, ask));
                }
            }
        }
        if state.strategy.subsec_extremes.len() > BAR_BUFFER_CAP + 32 {
            let keep: std::collections::HashSet<&str> =
                state.bars.iter().map(|b| b.timestamp.as_str()).collect();
            state
                .strategy
                .subsec_extremes
                .retain(|k, _| keep.contains(k.as_str()));
        }
    }

    pub fn merge_recent_bars_vec(bars: &mut Vec<LiveBar1s>, recent: &[LiveBar1s]) {
        if recent.is_empty() {
            return;
        }
        if bars.is_empty() {
            let start = recent.len().saturating_sub(BAR_BUFFER_CAP);
            bars.extend_from_slice(&recent[start..]);
            return;
        }
        for b in recent {
            let search_start = bars.len().saturating_sub(12);
            let mut matched = None;
            for idx in (search_start..bars.len()).rev() {
                if bars[idx].timestamp == b.timestamp {
                    matched = Some(idx);
                    break;
                }
            }
            if let Some(idx) = matched {
                bars[idx] = b.clone();
            } else if let Some(last) = bars.last() {
                if b.timestamp > last.timestamp {
                    bars.push(b.clone());
                }
            }
        }
        if bars.len() > BAR_BUFFER_CAP {
            let drop_n = bars.len() - BAR_BUFFER_CAP;
            bars.drain(0..drop_n);
        }
    }

    fn parse_bars(raw: Option<&Value>) -> Vec<LiveBar1s> {
        let Some(arr) = raw.and_then(Value::as_array) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(arr.len());
        for (i, v) in arr.iter().enumerate() {
            if let Ok(pt) = serde_json::from_value::<ArenaTickPoint>(v.clone()) {
                out.push(LiveBar1s::from_tick_point(&pt, i));
            }
        }
        out
    }

    /// Process one incoming WS JSON message and return up to 2 outbound JSON frames (`indicators`, `act`).
    pub fn handle_frame(&self, msg: &Value) -> Vec<String> {
        let mut outbound = Vec::new();
        let now_mono = self.now_mono();
        let now_wall = now_wall_secs();
        let now_sec = now_wall.floor() as i64;

        let mut guard = self.inner.lock();
        guard.msg_count += 1;
        guard.last_msg_mono = Some(now_mono);

        let mtype = msg
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();

        if let Some(hud_flag) = msg.get("hud_active").and_then(Value::as_bool) {
            self.set_hud_flag(&mut guard, hud_flag);
        }

        if mtype == "policy_updated" {
            if let Some(pol) = msg.get("policy").filter(|p| p.is_object()) {
                guard.policy = pol.clone();
                let pv = pol
                    .get("policy_version")
                    .and_then(Value::as_u64)
                    .unwrap_or(1) as u32;
                let bias = pol
                    .get("directional_bias")
                    .and_then(Value::as_str)
                    .unwrap_or("BOTH");
                let auto_next = pol
                    .get("auto_next_round")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                guard.strategy.on_policy(pv, bias, auto_next);
            }
            return outbound;
        }

        if mtype == "act_result" {
            let ok = msg.get("ok").and_then(Value::as_bool).unwrap_or(false);
            let act = msg.get("action").and_then(Value::as_str).unwrap_or("");
            guard.strategy.on_act_result(ok, act);
            if ok {
                let rnd = msg
                    .get("round")
                    .filter(|v| v.is_object())
                    .or_else(|| msg.get("round_summary").filter(|v| v.is_object()))
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                if let Some(hist) = msg.pointer("/round/history") {
                    let parsed = Self::parse_bars(Some(hist));
                    if !parsed.is_empty() {
                        let start = parsed.len().saturating_sub(BAR_BUFFER_CAP);
                        guard.bars = parsed[start..].to_vec();
                        let snapshot_bars = guard.bars.clone();
                        Self::track_subsec_bbo(&mut guard, &snapshot_bars);
                    }
                } else if let Some(recent) = msg.get("recent_bars") {
                    let parsed = Self::parse_bars(Some(recent));
                    Self::track_subsec_bbo(&mut guard, &parsed);
                    Self::merge_recent_bars_vec(&mut guard.bars, &parsed);
                }
                Self::sync_round_header(&mut guard, &rnd, now_sec, now_mono);
                let roe = msg
                    .pointer("/features/unrealized_roe_pct")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0);
                let pv_wire = msg
                    .pointer("/policy/policy_version")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32;
                let SessionMutableState {
                    ref mut recorder,
                    ref bars,
                    ref mut strategy,
                    ..
                } = *guard;
                recorder.observe_frame(
                    "act_result",
                    Some(true),
                    &rnd,
                    roe,
                    pv_wire,
                    bars,
                    strategy,
                    now_wall,
                    now_mono,
                );
            } else {
                let err_txt = msg
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                tracing::warn!(
                    "[{}] REJECTED action={act}: {err_txt}",
                    guard.strategy.actor_name
                );
            }
            return outbound;
        }

        if mtype != "init" && mtype != "tick" && mtype != "state" {
            return outbound;
        }

        if let Some(pol) = msg.get("policy").filter(|p| p.is_object()) {
            let prev_ver = guard.policy.get("policy_version").and_then(Value::as_u64);
            let cur_ver = pol.get("policy_version").and_then(Value::as_u64);
            guard.policy = pol.clone();
            if cur_ver != prev_ver {
                let pv = cur_ver.unwrap_or(1) as u32;
                let bias = pol
                    .get("directional_bias")
                    .and_then(Value::as_str)
                    .unwrap_or("BOTH");
                let auto_next = pol
                    .get("auto_next_round")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                guard.strategy.on_policy(pv, bias, auto_next);
            }
        }

        let rnd = if mtype == "init" {
            let r = msg.get("round").cloned().unwrap_or_else(|| json!({}));
            let parsed = Self::parse_bars(r.get("history"));
            let start = parsed.len().saturating_sub(BAR_BUFFER_CAP);
            guard.bars = parsed[start..].to_vec();
            let snapshot_bars = guard.bars.clone();
            Self::track_subsec_bbo(&mut guard, &snapshot_bars);
            r
        } else if mtype == "tick" {
            let parsed = Self::parse_bars(msg.get("recent_bars"));
            Self::track_subsec_bbo(&mut guard, &parsed);
            Self::merge_recent_bars_vec(&mut guard.bars, &parsed);
            msg.get("round_summary")
                .cloned()
                .unwrap_or_else(|| json!({}))
        } else {
            let parsed = Self::parse_bars(msg.get("bars"));
            let start = parsed.len().saturating_sub(BAR_BUFFER_CAP);
            guard.bars = parsed[start..].to_vec();
            msg.get("round").cloned().unwrap_or_else(|| json!({}))
        };

        Self::sync_round_header(&mut guard, &rnd, now_sec, now_mono);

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
        let is_open = status == "RUNNING" && (side == "LONG" || side == "SHORT");

        let features = msg.get("features").cloned().unwrap_or_else(|| json!({}));
        let roe = features
            .get("unrealized_roe_pct")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| {
                let net = rnd.get("net_pnl").and_then(Value::as_f64).unwrap_or(0.0);
                let im = rnd
                    .get("initial_margin")
                    .and_then(Value::as_f64)
                    .unwrap_or(10.0);
                if side != "FLAT" && im > 0.0 {
                    (net / im) * 100.0
                } else {
                    0.0
                }
            });

        // Always refresh 1Hz MicroFM + Meso cache so heartbeat telemetry stays live on all 72 symbols,
        // while ONLY sending WS `indicators` frames when a frontend HUD viewer is subscribed OR position
        // is open (and no other room has an active HUD viewer).
        let hud_vals = {
            let SessionMutableState {
                ref mut strategy,
                ref bars,
                ..
            } = *guard;
            strategy.compute_hud_indicators(bars, now_wall)
        };
        let last_bar_ts = guard
            .bars
            .last()
            .map(|b| b.timestamp.clone())
            .unwrap_or_default();
        let should_push_hud = !hud_vals.is_empty()
            && !last_bar_ts.is_empty()
            && last_bar_ts != guard.last_ind_bar_ts
            && (guard.hud_active
                || (is_open && self.active_hud_viewers.load(Ordering::Relaxed) == 0));

        if should_push_hud {
            guard.last_ind_bar_ts = last_bar_ts.clone();
            let mut val_obj = serde_json::Map::with_capacity(hud_vals.len());
            for (k, v) in hud_vals {
                val_obj.insert(k, json!(v));
            }
            let ind_frame = json!({
                "type": "indicators",
                "actor": guard.strategy.actor_name,
                "values": val_obj,
                "meta": {
                    "z_meso": {"color": "#38bdf8", "overlay": false},
                    "ridge_v": {"color": "#a78bfa", "overlay": false},
                    "track": {"color": "#22c55e", "overlay": false},
                },
                "timestamp": last_bar_ts,
                "ack": false,
            });
            outbound.push(ind_frame.to_string());
        }

        // Observe frame in WAL SQLite trade recorder before potential NEXT_ROUND transition
        let pv_wire = guard
            .policy
            .get("policy_version")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32;
        {
            let SessionMutableState {
                ref mut recorder,
                ref bars,
                ref mut strategy,
                ..
            } = *guard;
            recorder.observe_frame(
                &mtype,
                None,
                &rnd,
                roe,
                pv_wire,
                bars,
                strategy,
                now_wall,
                now_mono,
            );
        }

        let paused = guard
            .policy
            .get("paused")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mode = guard
            .policy
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("DUAL");
        if paused || mode.eq_ignore_ascii_case("MANUAL") {
            return outbound;
        }

        if (now_mono - guard.last_action_mono) < self.action_cooldown_sec {
            return outbound;
        }

        if side == "LONG" || side == "SHORT" {
            // Position open
        } else if guard.prev_side == "LONG" || guard.prev_side == "SHORT" {
            guard.last_close_mono = Some(now_mono);
        }
        guard.prev_side = side.clone();

        let seconds_since_last_close = guard
            .last_close_mono
            .map(|t| (now_mono - t).max(0.0))
            .unwrap_or(999.0);

        let round_id = rnd
            .get("round_id")
            .and_then(Value::as_str)
            .unwrap_or("");
        let round_number = rnd
            .get("round_number")
            .and_then(Value::as_u64)
            .unwrap_or(1) as u32;
        let stacks = rnd
            .get("position_stacks")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let mark_price = rnd
            .get("mark_price")
            .and_then(Value::as_f64)
            .or_else(|| features.get("mark_price").and_then(Value::as_f64))
            .unwrap_or(0.0);
        let effective_leverage = rnd
            .get("effective_leverage")
            .or_else(|| rnd.get("base_leverage"))
            .or_else(|| guard.policy.get("base_leverage"))
            .and_then(Value::as_u64)
            .unwrap_or(100) as u32;
        let taker_fee_rate = rnd
            .get("taker_fee_rate")
            .and_then(Value::as_f64)
            .unwrap_or(guard.strategy.fee_bp * 1e-4);
        let remaining_seconds = rnd
            .get("remaining_seconds")
            .or_else(|| rnd.get("duration_seconds"))
            .and_then(Value::as_f64)
            .unwrap_or(3600.0);
        let trailing_lock_armed = rnd
            .get("trailing_lock_armed")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let lock_skill_ready = rnd
            .get("skills")
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|sk| {
                    sk.get("code").and_then(Value::as_str) == Some("LOCK")
                        && sk.get("status").and_then(Value::as_str) == Some("READY")
                })
            });
        let net_pnl = rnd.get("net_pnl").and_then(Value::as_f64);
        let vol_15s_bps = features
            .get("vol_15s_bps")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        let is_compression_override = features.get("smc").and_then(|smc| {
            if !smc.is_object() {
                return None;
            }
            let comp = smc
                .get("is_compression")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let zone = smc
                .get("price_zone")
                .and_then(Value::as_str)
                .unwrap_or("")
                .eq_ignore_ascii_case("COMPRESSION");
            Some(comp || zone)
        });
        let entry_event_epoch = rnd
            .get("events")
            .and_then(Value::as_array)
            .and_then(|evs| extract_entry_event_epoch(evs));
        let entry_price = rnd
            .get("entry_price")
            .and_then(Value::as_f64)
            .filter(|&p| p.is_finite() && p > 0.0);

        let decision = {
            let SessionMutableState {
                ref mut strategy,
                ref bars,
                ..
            } = *guard;
            let tick_in = TickInput {
                round_id,
                round_number,
                symbol: &self.symbol,
                status: &status,
                side: &side,
                stacks,
                mark_price,
                effective_leverage,
                taker_fee_rate,
                remaining_seconds,
                trailing_lock_armed,
                lock_skill_ready,
                net_pnl,
                roe_pct: roe,
                vol_15s_bps,
                is_compression_override,
                seconds_since_last_close,
                entry_event_epoch,
                entry_price,
                bars,
            };
            strategy.on_tick(&tick_in, now_mono, now_wall)
        };

        if let Some(dec) = decision {
            guard.last_action_mono = now_mono;
            let is_entry = dec.action == "LONG" || dec.action == "SHORT";
            let act_frame = json!({
                "type": "act",
                "action": dec.action,
                "actor": guard.strategy.actor_name,
                "confidence": (dec.confidence * 1000.0).round() / 1000.0,
                "reason": dec.reason,
                "ref_price": if is_entry { Value::from(mark_price) } else { Value::Null },
                "max_slippage_bps": if is_entry { Value::from(dec.max_slippage_bps) } else { Value::Null },
            });
            outbound.push(act_frame.to_string());
        }

        outbound
    }

    fn sync_round_header(
        state: &mut SessionMutableState,
        rnd: &Value,
        now_sec: i64,
        now_mono: f64,
    ) {
        if !rnd.is_object() {
            return;
        }
        state.round_number = rnd
            .get("round_number")
            .and_then(Value::as_u64)
            .map(|v| v as u32);
        let r_stat = rnd
            .get("status")
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_uppercase());
        let r_side = rnd
            .get("position_side")
            .and_then(Value::as_str)
            .map(|s| s.to_ascii_uppercase());
        state.round_stacks = rnd
            .get("position_stacks")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        state.remaining_seconds = rnd.get("remaining_seconds").and_then(Value::as_f64);
        let is_open = r_stat.as_deref() == Some("RUNNING")
            && matches!(r_side.as_deref(), Some("LONG" | "SHORT"));
        state.round_status = r_stat;
        state.round_side = r_side;
        if is_open || state.strategy.pending_open_side().is_none() {
            state
                .strategy
                .group_a_coord
                .sync_observation(&state.strategy.base_sym, is_open, now_sec, now_mono);
        }
    }

    pub async fn run_forever(self: Arc<Self>, stop_flag: Arc<AtomicBool>, stop_notify: Arc<Notify>) {
        let mut delay = self.reconnect_base_sec;
        while !stop_flag.load(Ordering::Relaxed) {
            let mut req = match self.ws_url.as_str().into_client_request() {
                Ok(r) => r,
                Err(err) => {
                    tracing::error!("[{}] invalid WS URL: {err}", self.symbol);
                    return;
                }
            };
            if let Ok(hv) = HeaderValue::from_str(&format!("Bearer {}", self.api_key)) {
                req.headers_mut().insert("Authorization", hv);
            }

            match tokio::time::timeout(
                Duration::from_secs(15),
                tokio_tungstenite::connect_async(req),
            )
            .await
            {
                Ok(Ok((ws_stream, _))) => {
                    {
                        let mut guard = self.inner.lock();
                        guard.connected = true;
                    }
                    delay = self.reconnect_base_sec;
                    let (mut write, mut read) = ws_stream.split();
                    let mut ping_iv = tokio::time::interval(Duration::from_secs(30));
                    ping_iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    ping_iv.tick().await;

                    loop {
                        tokio::select! {
                            _ = stop_notify.notified() => {
                                let _ = write.send(Message::Close(None)).await;
                                break;
                            }
                            _ = ping_iv.tick() => {
                                if write.send(Message::Ping(Vec::new().into())).await.is_err() {
                                    break;
                                }
                            }
                            incoming = read.next() => {
                                match incoming {
                                    Some(Ok(Message::Text(text))) => {
                                        let Ok(val) = serde_json::from_str::<Value>(&text) else {
                                            continue;
                                        };
                                        let out_frames = self.handle_frame(&val);
                                        let mut send_err = false;
                                        for frame in out_frames {
                                            if write.send(Message::Text(frame.into())).await.is_err() {
                                                send_err = true;
                                                break;
                                            }
                                        }
                                        if send_err {
                                            break;
                                        }
                                    }
                                    Some(Ok(Message::Ping(payload))) => {
                                        if write.send(Message::Pong(payload)).await.is_err() {
                                            break;
                                        }
                                    }
                                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => break,
                                    _ => {}
                                }
                            }
                        }
                        if stop_flag.load(Ordering::Relaxed) {
                            break;
                        }
                    }

                    let mut guard = self.inner.lock();
                    guard.connected = false;
                    self.set_hud_flag(&mut guard, false);
                }
                Ok(Err(err)) => {
                    let mut guard = self.inner.lock();
                    guard.connected = false;
                    guard.reconnect_count += 1;
                    self.set_hud_flag(&mut guard, false);
                    if !stop_flag.load(Ordering::Relaxed) {
                        tracing::warn!(
                            "[MESOMICRO-V2-{}] WS connect error ({err}); retry in {delay:.1}s",
                            self.base_sym
                        );
                    }
                }
                Err(_) => {
                    let mut guard = self.inner.lock();
                    guard.connected = false;
                    guard.reconnect_count += 1;
                    self.set_hud_flag(&mut guard, false);
                    if !stop_flag.load(Ordering::Relaxed) {
                        tracing::warn!(
                            "[MESOMICRO-V2-{}] WS connect timeout; retry in {delay:.1}s",
                            self.base_sym
                        );
                    }
                }
            }

            if stop_flag.load(Ordering::Relaxed) {
                break;
            }
            tokio::select! {
                _ = stop_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs_f64(delay)) => {}
            }
            delay = (delay * 2.0).min(self.reconnect_max_sec);
        }
    }
}

// ---------------------------------------------------------------------------
// Player Runtime Orchestrator
// ---------------------------------------------------------------------------

pub struct MesoMicroV2PlayerRuntime {
    pub bundle: Arc<ShadowBundle>,
    pub policy_version: u32,
    pub v25_bundle: Option<Arc<V25Bundle>>,
    pub meso_store: MesoStateStore,
    pub meso_updater: Arc<CausalMeso5mUpdater>,
    pub group_a_coord: GroupAConcurrencyCoordinator,
    pub db: LiveTradeDB,
    pub sessions: Vec<Arc<SymbolArenaSession>>,
    pub target_base_syms: Vec<String>,
    pub heartbeat_path: PathBuf,
    pub heartbeat_interval_sec: f64,
    pub max_runtime_sec: Option<f64>,
    pub started_utc: String,
    pub mono_origin: Instant,
    pub stop_flag: Arc<AtomicBool>,
    pub stop_notify: Arc<Notify>,
}

impl MesoMicroV2PlayerRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        bundle: Arc<ShadowBundle>,
        meso_store: MesoStateStore,
        meso_updater: Arc<CausalMeso5mUpdater>,
        group_a_coord: GroupAConcurrencyCoordinator,
        db: LiveTradeDB,
        sessions: Vec<Arc<SymbolArenaSession>>,
        heartbeat_path: PathBuf,
        heartbeat_interval_sec: f64,
        max_runtime_sec: Option<f64>,
        mono_origin: Instant,
    ) -> Result<Self, String> {
        assert_safe_player_path(&heartbeat_path)?;
        let target_base_syms = sessions.iter().map(|s| s.base_sym.clone()).collect();
        Ok(Self {
            bundle,
            policy_version: CLIENT_POLICY_VERSION,
            v25_bundle: None,
            meso_store,
            meso_updater,
            group_a_coord,
            db,
            sessions,
            target_base_syms,
            heartbeat_path,
            heartbeat_interval_sec: heartbeat_interval_sec.max(5.0),
            max_runtime_sec,
            started_utc: utc_now_iso(),
            mono_origin,
            stop_flag: Arc::new(AtomicBool::new(false)),
            stop_notify: Arc::new(Notify::new()),
        })
    }

    pub fn with_v25(mut self, policy_version: u32, v25_bundle: Arc<V25Bundle>) -> Self {
        self.policy_version = policy_version;
        self.v25_bundle = Some(v25_bundle);
        self
    }

    pub fn build_heartbeat(&self) -> Value {
        let now_mono = self.mono_origin.elapsed().as_secs_f64();
        let now_ms = now_epoch_ms();
        let (rss_mb, peak_rss_mb) = read_proc_rss_mb();

        let mut symbols_map = serde_json::Map::with_capacity(self.sessions.len());
        let mut connected_n = 0usize;
        let mut bbo_live_n = 0usize;
        let mut meso_fresh_n = 0usize;
        let mut infer_us_sum = 0.0f64;
        let mut infer_us_cnt = 0usize;

        for sess in &self.sessions {
            let snap = sess.snapshot(&self.meso_store, now_ms);
            if snap.connected {
                connected_n += 1;
            }
            if snap.bbo_live {
                bbo_live_n += 1;
            }
            if snap.meso_fresh {
                meso_fresh_n += 1;
            }
            if snap.infer_last_us > 0.0 {
                infer_us_sum += snap.infer_last_us;
                infer_us_cnt += 1;
            }
            symbols_map.insert(
                sess.symbol.clone(),
                serde_json::to_value(snap).unwrap_or_else(|_| json!({})),
            );
        }

        let (_, cycles_completed, last_cycle_utc, last_cycle_ms, last_compute_only_ms) =
            self.meso_store.telemetry(now_ms);
        let (v25_fresh_n, v25_active_n, v25_inactive_n, v25_barrier_ms) =
            self.meso_store.v25_telemetry(now_ms);
        let (meso_full_10800_n, meso_min_bars, meso_max_bars, meso_comp_bytes) =
            self.meso_updater.loaded_bars_summary(&self.target_base_syms);
        let meso_cache_mb = ((meso_comp_bytes as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0;
        let avg_infer_us = if infer_us_cnt > 0 {
            ((infer_us_sum / (infer_us_cnt as f64)) * 100.0).round() / 100.0
        } else {
            0.0
        };

        json!({
            "player": ACTOR_PREFIX,
            "policy_version": self.policy_version,
            "runtime_version": if self.policy_version >= CLIENT_POLICY_VERSION_V5 { "5.0.0" } else { "4.1.0" },
            "runtime_engine": RUNTIME_ENGINE_NAME,
            "meso_history_bars": MESO_HISTORY_BARS,
            "torch_loaded": false,
            "pid": std::process::id(),
            "started_at_utc": self.started_utc,
            "updated_at_utc": utc_now_iso(),
            "uptime_sec": (now_mono * 10.0).round() / 10.0,
            "bundle_sha256": self.bundle.models_npz_sha256,
            "meso_v25_sha256": self.v25_bundle.as_ref().map(|b| b.meso_v25_npz_sha256.as_str()),
            "coupling_v25_sha256": self.v25_bundle.as_ref().map(|b| b.coupling_v25_npz_sha256.as_str()),
            "p_whipsaw_entry_max": self.v25_bundle.as_ref().map(|_| P_WHIPSAW_ENTRY_MAX),
            "health": {
                "rss_mb": rss_mb,
                "peak_rss_mb": peak_rss_mb,
                "meso_cache_mb": meso_cache_mb,
                "meso_history_bars": MESO_HISTORY_BARS,
                "meso_loaded_10800_symbols": meso_full_10800_n,
                "meso_min_loaded_bars": meso_min_bars,
                "meso_max_loaded_bars": meso_max_bars,
                "ws_connected": connected_n,
                "ws_total": self.sessions.len(),
                "bbo_live": bbo_live_n,
                "fresh_meso": meso_fresh_n,
                "v25_barrier_fresh": v25_fresh_n,
                "v25_barrier_active": v25_active_n,
                "v25_barrier_inactive": v25_inactive_n,
                "v25_barrier_ts_utc": v25_barrier_ms.and_then(ms_to_utc_iso),
                "meso_cycles_completed": cycles_completed,
                "meso_last_cycle_utc": last_cycle_utc,
                "meso_last_cycle_ms": (last_cycle_ms * 100.0).round() / 100.0,
                "meso_last_compute_only_ms": (last_compute_only_ms * 100.0).round() / 100.0,
                "micro_72_sum_infer_us": (infer_us_sum * 100.0).round() / 100.0,
                "micro_avg_infer_us": avg_infer_us,
                "group_a_open": self.group_a_coord.current_open_count(Some(now_mono)),
                "group_a_max_concurrent": self.group_a_coord.max_concurrent,
                "group_a_holder": self.group_a_coord.active_symbol(Some(now_mono)),
                "group_a_holders": self.group_a_coord.active_symbols(Some(now_mono)),
                "group_a_peak_concurrent": self.group_a_coord.peak_concurrent(),
            },
            "db": {
                "path": self.db.path().to_string_lossy(),
                "total_settled_trades": self.db.count_trades(),
                "by_track": self.db.summary_by_track(),
            },
            "symbols": symbols_map,
        })
    }

    pub fn write_heartbeat_atomic(&self) -> Result<Value, String> {
        let snap = self.build_heartbeat();
        if let Some(parent) = self.heartbeat_path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp_name = format!(
            "{}.tmp.{}",
            self.heartbeat_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("heartbeat.json"),
            std::process::id()
        );
        let tmp_path = self.heartbeat_path.with_file_name(tmp_name);
        let payload = serde_json::to_string_pretty(&snap).map_err(|e| e.to_string())? + "\n";
        {
            let mut fh = File::create(&tmp_path).map_err(|e| e.to_string())?;
            fh.write_all(payload.as_bytes()).map_err(|e| e.to_string())?;
            fh.sync_all().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp_path, &self.heartbeat_path).map_err(|e| e.to_string())?;
        Ok(snap)
    }

    /// Run the full heartbeat snapshot + `/proc` RSS read + SQLite read + atomic JSON write
    /// on Tokio's blocking pool, keeping the 15s cadence off the WS worker threads.
    pub async fn write_heartbeat_atomic_async(self: &Arc<Self>) -> Result<Value, String> {
        let rt = self.clone();
        tokio::task::spawn_blocking(move || rt.write_heartbeat_atomic())
            .await
            .map_err(|e| format!("heartbeat blocking task join error: {e}"))?
    }

    async fn meso_5m_loop(&self) {
        let mut last_target_5m_ms = if self.meso_updater.has_v25() {
            self.meso_store
                .v25_snapshot()
                .map_or(0, |snap| snap.t_barrier_ms)
        } else {
            now_epoch_ms().div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS
        };
        while !self.stop_flag.load(Ordering::Relaxed) {
            let now_ms = now_epoch_ms();
            let cur_5m_boundary = now_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
            let next_wake_ms = cur_5m_boundary + FIVE_MIN_MS + 2_500;

            let needs_refresh = if self.meso_updater.has_v25() {
                let snap = self.meso_store.v25_snapshot();
                should_refresh_v25_barrier(
                    now_ms,
                    cur_5m_boundary,
                    last_target_5m_ms,
                    snap.as_deref(),
                )
            } else {
                (now_ms >= cur_5m_boundary + 2_500)
                    && (cur_5m_boundary > last_target_5m_ms
                        || self.target_base_syms.iter().any(|s| {
                            self.meso_store
                                .get(s)
                                .is_none_or(|p| p.bar_close_ts_ms < cur_5m_boundary)
                        }))
            };

            if !needs_refresh {
                let sleep_s = (((next_wake_ms - now_ms) as f64) / 1000.0).clamp(1.0, 15.0);
                tokio::select! {
                    _ = self.stop_notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs_f64(sleep_s)) => {}
                }
                continue;
            }

            if self.meso_updater.has_v25() {
                match self
                    .meso_updater
                    .refresh_5m_v25_barrier(&self.target_base_syms, Some(cur_5m_boundary))
                    .await
                {
                    Ok((v2_pkts, v25_snap, total_ms, compute_ms)) => {
                        let active_n = v25_snap.active_symbols;
                        let inactive_n = v25_snap.inactive_symbols;
                        let barrier_ts = v25_snap.t_barrier_ms;
                        self.meso_store.swap_v25_barrier_snapshot(
                            v2_pkts,
                            v25_snap,
                            total_ms,
                            compute_ms,
                            utc_now_iso(),
                        );
                        last_target_5m_ms = barrier_ts.max(cur_5m_boundary);
                        let (rss_mb, _) = read_proc_rss_mb_async().await;
                        tracing::info!(
                            "[MESOMICRO-V2.5 BARRIER] Atomic swap active={active_n}/{} inactive={inactive_n} @ {:?} in {total_ms:.1}ms (pure_rust_compute={compute_ms:.2}ms, RSS={rss_mb:.1}MB)",
                            self.target_base_syms.len(),
                            ms_to_utc_iso(barrier_ts),
                        );
                    }
                    Err(err) => {
                        tracing::error!("[MESOMICRO-V2.5 BARRIER] refresh error: {err}");
                        tokio::select! {
                            _ = self.stop_notify.notified() => break,
                            _ = tokio::time::sleep(Duration::from_secs(10)) => {}
                        }
                    }
                }
                continue;
            }

            let (updated, total_ms, compute_ms) = self
                .meso_updater
                .refresh_5m(&self.target_base_syms, None)
                .await;
            let updated_n = updated.len();
            self.meso_store
                .update_many(updated, total_ms, compute_ms, utc_now_iso());
            last_target_5m_ms = cur_5m_boundary;

            let (rss_mb, _) = read_proc_rss_mb_async().await;
            let caught_n = self
                .target_base_syms
                .iter()
                .filter(|s| {
                    self.meso_store
                        .get(s)
                        .is_some_and(|p| p.bar_close_ts_ms >= cur_5m_boundary)
                })
                .count();
            tracing::info!(
                "[MESOMICRO-V2 MESO] Refreshed {updated_n}/{} packets ({caught_n} @ {:?}) in {total_ms:.1}ms (pure_rust_compute={compute_ms:.2}ms, RSS={rss_mb:.1}MB)",
                self.target_base_syms.len(),
                ms_to_utc_iso(cur_5m_boundary),
            );
            if caught_n < self.target_base_syms.len() {
                tokio::select! {
                    _ = self.stop_notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs(12)) => {}
                }
            }
        }
    }

    async fn heartbeat_loop(self: &Arc<Self>) {
        while !self.stop_flag.load(Ordering::Relaxed) {
            if let Ok(snap) = self.write_heartbeat_atomic_async().await {
                let h = &snap["health"];
                tracing::info!(
                    "[MESOMICRO-V2 HB] up={}s rss={}MB (peak={}MB) ws={}/{} bbo={}/{} meso={}/{} bars10800={}/{} meso_compute={}ms micro72_sum={}us grpA={}/{} trades={}",
                    snap["uptime_sec"],
                    h["rss_mb"],
                    h["peak_rss_mb"],
                    h["ws_connected"],
                    h["ws_total"],
                    h["bbo_live"],
                    h["ws_total"],
                    h["fresh_meso"],
                    h["ws_total"],
                    h["meso_loaded_10800_symbols"],
                    h["ws_total"],
                    h["meso_last_compute_only_ms"],
                    h["micro_72_sum_infer_us"],
                    h["group_a_open"],
                    h["group_a_max_concurrent"],
                    snap["db"]["total_settled_trades"],
                );
            }
            if let Some(max_s) = self.max_runtime_sec {
                if self.mono_origin.elapsed().as_secs_f64() >= max_s {
                    tracing::info!(
                        "[MESOMICRO-V2] Reached max_runtime_sec={max_s}s; stopping."
                    );
                    self.request_stop();
                    break;
                }
            }
            tokio::select! {
                _ = self.stop_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs_f64(self.heartbeat_interval_sec)) => {}
            }
        }
    }

    pub fn request_stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.stop_notify.notify_waiters();
    }

    pub async fn run(self: Arc<Self>) -> Result<(), String> {
        // Initial causal 5m MesoFM warmup BEFORE opening Arena WS trading sessions
        if self.meso_updater.has_v25() {
            let (v2_pkts, v25_snap, warmup_total_ms, warmup_compute_ms) = self
                .meso_updater
                .warmup_all_v25_barrier(&self.target_base_syms, None, true)
                .await?;
            let active_n = v25_snap.active_symbols;
            let inactive_n = v25_snap.inactive_symbols;
            let latest_bar = ms_to_utc_iso(v25_snap.t_barrier_ms)
                .unwrap_or_else(|| "none".to_string());
            self.meso_store.swap_v25_barrier_snapshot(
                v2_pkts,
                v25_snap,
                warmup_total_ms,
                warmup_compute_ms,
                utc_now_iso(),
            );
            let (rss_mb, _) = read_proc_rss_mb_async().await;
            let (full_10800_n, min_bars, max_bars, comp_bytes) =
                self.meso_updater.loaded_bars_summary(&self.target_base_syms);
            tracing::info!(
                "[MESOMICRO-V2.5 BARRIER] Initial warmup ready: active={active_n}/{} inactive={inactive_n}, 1m_history={full_10800_n}/{} @ {} bars (min={min_bars}, max={max_bars}, cache={:.2}MB) in {warmup_total_ms:.1}ms (pure_rust_compute={warmup_compute_ms:.2}ms, barrier={latest_bar}, RSS={rss_mb:.1}MB)",
                self.target_base_syms.len(),
                self.target_base_syms.len(),
                MESO_HISTORY_BARS,
                (comp_bytes as f64) / (1024.0 * 1024.0),
            );
        } else {
            let (pkts, warmup_total_ms, warmup_compute_ms) = self
                .meso_updater
                .warmup_all(&self.target_base_syms, None, true)
                .await;
            let latest_bar = pkts
                .values()
                .next()
                .and_then(|p| ms_to_utc_iso(p.bar_close_ts_ms))
                .unwrap_or_else(|| "none".to_string());
            let pkts_n = pkts.len();
            self.meso_store.update_many(
                pkts,
                warmup_total_ms,
                warmup_compute_ms,
                utc_now_iso(),
            );
            let (rss_mb, _) = read_proc_rss_mb_async().await;
            let (full_10800_n, min_bars, max_bars, comp_bytes) =
                self.meso_updater.loaded_bars_summary(&self.target_base_syms);
            tracing::info!(
                "[MESOMICRO-V2 MESO] Initial warmup ready: {pkts_n}/{} symbols, 1m_history={full_10800_n}/{} @ {} bars (min={min_bars}, max={max_bars}, cache={:.2}MB) in {warmup_total_ms:.1}ms (pure_rust_compute={warmup_compute_ms:.2}ms, latest={latest_bar}, RSS={rss_mb:.1}MB)",
                self.target_base_syms.len(),
                self.target_base_syms.len(),
                MESO_HISTORY_BARS,
                (comp_bytes as f64) / (1024.0 * 1024.0),
            );
        }
        let _ = self.write_heartbeat_atomic_async().await;

        let rt_for_sig = self.clone();
        tokio::spawn(async move {
            let ctrl_c = async {
                let _ = tokio::signal::ctrl_c().await;
            };
            #[cfg(unix)]
            let sigterm = async {
                if let Ok(mut s) =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            };
            #[cfg(not(unix))]
            let sigterm = std::future::pending::<()>();

            tokio::select! {
                _ = ctrl_c => {}
                _ = sigterm => {}
            }
            tracing::info!("[MESOMICRO-V2] Shutdown signal received; stopping cleanly.");
            rt_for_sig.request_stop();
        });

        let mut handles = Vec::with_capacity(self.sessions.len() + 2);
        let rt_meso = self.clone();
        handles.push(tokio::spawn(async move {
            rt_meso.meso_5m_loop().await;
        }));
        let rt_hb = self.clone();
        handles.push(tokio::spawn(async move {
            rt_hb.heartbeat_loop().await;
        }));

        // Stagger shard connections slightly (6 shards of <=12 symbols)
        let sym_names: Vec<String> = self.sessions.iter().map(|s| s.symbol.clone()).collect();
        let shards = partition_symbol_shards(&sym_names, SYMBOL_SESSION_SHARD_SIZE);
        tracing::info!(
            "[MESOMICRO-V2] Launching {} WS sessions across {} shards (lite=1)",
            self.sessions.len(),
            shards.len()
        );

        for (idx, sess) in self.sessions.iter().enumerate() {
            let sess_cl = sess.clone();
            let sf = self.stop_flag.clone();
            let sn = self.stop_notify.clone();
            let shard_idx = idx / SYMBOL_SESSION_SHARD_SIZE;
            handles.push(tokio::spawn(async move {
                if shard_idx > 0 {
                    tokio::time::sleep(Duration::from_millis((shard_idx as u64) * 35)).await;
                }
                sess_cl.run_forever(sf, sn).await;
            }));
        }

        for h in handles {
            let _ = h.await;
        }
        let _ = self.write_heartbeat_atomic_async().await;
        Ok(())
    }
}
