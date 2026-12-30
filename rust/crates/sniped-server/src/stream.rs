//! High-frequency incremental WebSocket stream: `WS /api/v1/arena/stream`.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::HeaderMap;
use axum::response::Response;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sniped_arena::{
    compute_arena_features, compute_lite_arena_features, lite_summary_from_snapshot,
    normalize_arena_symbol, policy_patch_from_value, ArenaAgentIndicatorSeries, ArenaAgentPolicy,
    ArenaEndReason, ArenaEventItem, ArenaLiteFeatures, ArenaLiteRoundSummary,
    ArenaMarketDimensions, ArenaPlayerStats, ArenaPositionSide, ArenaRoundSnapshot,
    ArenaRoundStatus, ArenaSkillSnapshot, ArenaTickPoint,
};
use uuid::Uuid;

use crate::agent_handlers::{execute_agent_command, parse_agent_act_payload};
use crate::state::{
    authentication_required, compact_round_summary, extract_bearer_token, parse_bool_query,
    validation_error, AppState,
};

#[derive(Debug, Default, Deserialize)]
pub struct StreamQuery {
    token: Option<String>,
    access_token: Option<String>,
    api_key: Option<String>,
    symbol: Option<String>,
    round_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct SnapshotFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    round: &'a ArenaRoundSnapshot,
}

#[derive(Debug, Serialize)]
struct DeltaFrame {
    #[serde(rename = "type")]
    kind: &'static str,
    round_id: Uuid,
    bar: Option<ArenaTickPoint>,
    prev_bar: Option<ArenaTickPoint>,
    state: DeltaState,
}

#[derive(Debug, Serialize)]
struct DeltaState {
    round_id: Uuid,
    round_number: u32,
    symbol: String,
    status: ArenaRoundStatus,
    end_reason: Option<ArenaEndReason>,
    initial_margin: f64,
    target_profit: f64,
    base_leverage: u32,
    effective_leverage: u32,
    duration_seconds: f64,
    remaining_seconds: f64,
    timer_active: bool,
    balance: f64,
    unrealized_pnl: f64,
    equity: f64,
    net_pnl: f64,
    peak_pnl: f64,
    fee_group: String,
    taker_fee_rate: f64,
    fees_paid: f64,
    trade_count: u32,
    position_side: ArenaPositionSide,
    position_stacks: usize,
    entry_price: Option<f64>,
    liquidation_price: Option<f64>,
    target_price: Option<f64>,
    mark_price: f64,
    flow: f64,
    market_dimensions: ArenaMarketDimensions,
    trailing_lock_armed: bool,
    trailing_peak_pnl: Option<f64>,
    skills: Vec<ArenaSkillSnapshot>,
    stats: ArenaPlayerStats,
    agent_indicators: Vec<ArenaAgentIndicatorSeries>,
    new_events: Vec<ArenaEventItem>,
}

impl DeltaState {
    fn from_snapshot(snapshot: &ArenaRoundSnapshot, new_events: Vec<ArenaEventItem>) -> Self {
        Self {
            round_id: snapshot.round_id,
            round_number: snapshot.round_number,
            symbol: snapshot.symbol.clone(),
            status: snapshot.status,
            end_reason: snapshot.end_reason,
            initial_margin: snapshot.initial_margin,
            target_profit: snapshot.target_profit,
            base_leverage: snapshot.base_leverage,
            effective_leverage: snapshot.effective_leverage,
            duration_seconds: snapshot.duration_seconds,
            remaining_seconds: snapshot.remaining_seconds,
            timer_active: snapshot.timer_active,
            balance: snapshot.balance,
            unrealized_pnl: snapshot.unrealized_pnl,
            equity: snapshot.equity,
            net_pnl: snapshot.net_pnl,
            peak_pnl: snapshot.peak_pnl,
            fee_group: snapshot.fee_group.clone(),
            taker_fee_rate: snapshot.taker_fee_rate,
            fees_paid: snapshot.fees_paid,
            trade_count: snapshot.trade_count,
            position_side: snapshot.position_side,
            position_stacks: snapshot.position_stacks,
            entry_price: snapshot.entry_price,
            liquidation_price: snapshot.liquidation_price,
            target_price: snapshot.target_price,
            mark_price: snapshot.mark_price,
            flow: snapshot.flow,
            market_dimensions: snapshot.market_dimensions.clone(),
            trailing_lock_armed: snapshot.trailing_lock_armed,
            trailing_peak_pnl: snapshot.trailing_peak_pnl,
            skills: snapshot.skills.clone(),
            stats: snapshot.stats.clone(),
            agent_indicators: snapshot.agent_indicators.clone(),
            new_events,
        }
    }
}

const MAX_SEEN_EVENTS: usize = 256;

struct StreamTracker {
    round_id: Uuid,
    last_bar_key: Option<String>,
    last_bar: Option<ArenaTickPoint>,
    seen_events: HashSet<String>,
    seen_event_order: VecDeque<String>,
}

impl StreamTracker {
    fn from_snapshot(snapshot: &ArenaRoundSnapshot) -> Self {
        let last_bar = snapshot.history.last().cloned();
        let last_bar_key = last_bar.as_ref().map(bar_key);
        let mut tracker = Self {
            round_id: snapshot.round_id,
            last_bar_key,
            last_bar,
            seen_events: HashSet::new(),
            seen_event_order: VecDeque::new(),
        };
        tracker.record_snapshot_events(&snapshot.events);
        tracker
    }

    /// Returns events not seen before and records the current frame's event ids
    /// in a bounded sliding window. Oldest ids are evicted first, while ids that
    /// are present in the current frame are never evicted ahead of stale ones.
    fn record_snapshot_events(&mut self, events: &[ArenaEventItem]) -> Vec<ArenaEventItem> {
        let current_ids: HashSet<&str> = events.iter().map(|event| event.id.as_str()).collect();
        let mut new_events = Vec::new();
        for event in events {
            if self.seen_events.insert(event.id.clone()) {
                self.seen_event_order.push_back(event.id.clone());
                new_events.push(event.clone());
            }
        }
        while self.seen_event_order.len() > MAX_SEEN_EVENTS {
            let evict_index = self
                .seen_event_order
                .iter()
                .position(|id| !current_ids.contains(id.as_str()))
                .unwrap_or(0);
            if let Some(evicted) = self.seen_event_order.remove(evict_index) {
                self.seen_events.remove(&evicted);
            }
        }
        new_events
    }
}

fn bar_key(point: &ArenaTickPoint) -> String {
    point.timestamp.clone()
}

fn resolve_stream_token(query: &StreamQuery, headers: &HeaderMap) -> Result<String, Response> {
    if let Some(token) = query
        .token
        .as_deref()
        .or(query.access_token.as_deref())
        .or(query.api_key.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
    {
        let token = token
            .strip_prefix("Bearer ")
            .or_else(|| token.strip_prefix("bearer "))
            .unwrap_or(token);
        return Ok(token.to_string());
    }
    extract_bearer_token(headers)
}

pub async fn arena_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<StreamQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    let token = match resolve_stream_token(&query, &headers) {
        Ok(token) => token,
        Err(response) => return response,
    };
    let principal = match state
        .auth
        .authenticate_or_agent_key(&token, true)
        .await
    {
        Ok(principal) => principal,
        Err(_) => return authentication_required(),
    };
    let requested_round_id = match query.round_id.as_deref() {
        Some(raw) if !raw.trim().is_empty() => match Uuid::parse_str(raw.trim()) {
            Ok(round_id) => Some(round_id),
            Err(_) => return validation_error("round_id must be a valid UUID"),
        },
        _ => None,
    };
    let symbol = query
        .symbol
        .as_deref()
        .map(normalize_arena_symbol)
        .filter(|value| !value.is_empty());
    ws.on_upgrade(move |socket| {
        arena_stream_task(
            socket,
            state,
            principal.user_id,
            symbol,
            requested_round_id,
        )
    })
}

async fn send_json<S>(sender: &mut S, value: &Value) -> Result<(), ()>
where
    S: futures_util::Sink<Message> + Unpin,
{
    let text = serde_json::to_string(value).map_err(|_| ())?;
    sender
        .send(Message::Text(text.into()))
        .await
        .map_err(|_| ())
}

async fn send_serializable<S, T>(sender: &mut S, value: &T) -> Result<(), ()>
where
    S: futures_util::Sink<Message> + Unpin,
    T: Serialize,
{
    let text = serde_json::to_string(value).map_err(|_| ())?;
    sender
        .send(Message::Text(text.into()))
        .await
        .map_err(|_| ())
}

struct HudWsViewerGuard {
    arena: sniped_arena::ArenaEngine,
    user_id: Uuid,
    symbol: String,
}

impl HudWsViewerGuard {
    fn new(arena: sniped_arena::ArenaEngine, user_id: Uuid, symbol: String) -> Self {
        arena.set_hud_ws_subscribed(user_id, &symbol, true);
        Self {
            arena,
            user_id,
            symbol,
        }
    }
}

impl Drop for HudWsViewerGuard {
    fn drop(&mut self) {
        self.arena
            .set_hud_ws_subscribed(self.user_id, &self.symbol, false);
    }
}

async fn arena_stream_task(
    socket: WebSocket,
    state: AppState,
    user_id: Uuid,
    symbol: Option<String>,
    requested_round_id: Option<Uuid>,
) {
    let (mut sender, mut receiver) = socket.split();

    let initial = if let Some(round_id) = requested_round_id {
        state
            .arena
            .get_round(user_id, round_id)
            .map_err(|_| "Arena round not found.")
    } else {
        state
            .arena
            .get_active_round_for_symbol(user_id, symbol.as_deref(), true)
            .ok_or("Arena round not found.")
    };
    let initial = match initial {
        Ok(snapshot) => snapshot,
        Err(reason) => {
            let _ = sender.send(Message::Close(None)).await;
            tracing::debug!("arena stream rejected: {reason}");
            return;
        }
    };
    let mut hud_guard = HudWsViewerGuard::new(state.arena.clone(), user_id, initial.symbol.clone());

    let snapshot_frame = SnapshotFrame {
        kind: "snapshot",
        round: &initial,
    };
    if send_serializable(&mut sender, &snapshot_frame).await.is_err() {
        return;
    }
    let mut tracker = StreamTracker::from_snapshot(&initial);

    let mut interval = tokio::time::interval(Duration::from_millis(250));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    interval.tick().await;

    loop {
        tokio::select! {
            _ = interval.tick() => {
                let current = if let Some(round_id) = requested_round_id {
                    state.arena.get_round(user_id, round_id)
                } else {
                    match state.arena.get_active_round_for_symbol(user_id, symbol.as_deref(), false) {
                        Some(snapshot) => Ok(snapshot),
                        None => continue,
                    }
                };
                let Ok(current) = current else { continue; };
                if current.symbol != hud_guard.symbol {
                    hud_guard =
                        HudWsViewerGuard::new(state.arena.clone(), user_id, current.symbol.clone());
                }
                if current.round_id != tracker.round_id {
                    let frame = SnapshotFrame { kind: "snapshot", round: &current };
                    if send_serializable(&mut sender, &frame).await.is_err() {
                        break;
                    }
                    tracker = StreamTracker::from_snapshot(&current);
                    continue;
                }
                let delta = build_delta_frame(&current, &mut tracker);
                if send_serializable(&mut sender, &delta).await.is_err() {
                    break;
                }
            }
            message = receiver.next() => {
                match message {
                    Some(Ok(Message::Text(text))) => {
                        let Ok(value) = serde_json::from_str::<Value>(&text) else { continue; };
                        let message_type = value.get("type").and_then(Value::as_str).unwrap_or("");
                        if message_type == "ping" {
                            if send_json(&mut sender, &json!({"type": "pong"})).await.is_err() {
                                break;
                            }
                        } else if message_type == "snapshot" {
                            let snapshot = if let Some(round_id) = requested_round_id {
                                state.arena.get_round(user_id, round_id).ok()
                            } else {
                                state.arena.get_active_round_for_symbol(user_id, symbol.as_deref(), false)
                            };
                            if let Some(snapshot) = snapshot {
                                let frame = SnapshotFrame { kind: "snapshot", round: &snapshot };
                                if send_serializable(&mut sender, &frame).await.is_err() {
                                    break;
                                }
                                tracker = StreamTracker::from_snapshot(&snapshot);
                            }
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if sender.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

fn build_delta_frame(snapshot: &ArenaRoundSnapshot, tracker: &mut StreamTracker) -> DeltaFrame {
    let current_bar = snapshot.history.last().cloned();
    let current_key = current_bar.as_ref().map(bar_key);
    let prev_bar = if current_key != tracker.last_bar_key {
        if let Some(previous_key) = tracker.last_bar_key.as_ref() {
            if let Some(previous_bar) = tracker.last_bar.clone() {
                if snapshot.history.len() >= 2 {
                    let candidate = &snapshot.history[snapshot.history.len() - 2];
                    if &bar_key(candidate) == previous_key {
                        Some(candidate.clone())
                    } else {
                        Some(previous_bar)
                    }
                } else {
                    Some(previous_bar)
                }
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let new_events = tracker.record_snapshot_events(&snapshot.events);

    tracker.last_bar_key = current_key;
    tracker.last_bar = current_bar.clone();

    DeltaFrame {
        kind: "delta",
        round_id: snapshot.round_id,
        bar: current_bar,
        prev_bar,
        state: DeltaState::from_snapshot(snapshot, new_events),
    }
}


#[derive(Debug, Default, Deserialize)]
pub struct AgentStreamQuery {
    access_token: Option<String>,
    token: Option<String>,
    api_key: Option<String>,
    symbol: Option<String>,
    lite: Option<String>,
}

#[derive(Debug, Serialize)]
struct AgentLiteInitFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    req_id: Option<&'a Value>,
    policy: &'a ArenaAgentPolicy,
    round: &'a ArenaRoundSnapshot,
    features: ArenaLiteFeatures,
    hud_active: bool,
}

#[derive(Debug, Serialize)]
struct AgentLiteTickFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    policy: &'a ArenaAgentPolicy,
    round_summary: &'a ArenaLiteRoundSummary,
    recent_bars: &'a [ArenaTickPoint],
    features: ArenaLiteFeatures,
    hud_active: bool,
}

#[derive(Debug, Serialize)]
struct AgentLiteActResultFrame<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    req_id: Option<Value>,
    ok: bool,
    action: &'a str,
    error: Value,
    policy: &'a ArenaAgentPolicy,
    round_summary: ArenaLiteRoundSummary,
    #[serde(skip_serializing_if = "Option::is_none")]
    round: Option<&'a ArenaRoundSnapshot>,
    recent_bars: &'a [ArenaTickPoint],
    features: ArenaLiteFeatures,
    hud_active: bool,
}

fn resolve_agent_stream_token(
    query: &AgentStreamQuery,
    headers: &HeaderMap,
) -> Result<String, Response> {
    match extract_bearer_token(headers) {
        Ok(token) => Ok(token),
        Err(_) => {
            let raw = query
                .access_token
                .as_deref()
                .or(query.token.as_deref())
                .or(query.api_key.as_deref())
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .ok_or_else(authentication_required)?;
            let token = raw
                .strip_prefix("Bearer ")
                .or_else(|| raw.strip_prefix("bearer "))
                .unwrap_or(raw);
            Ok(token.to_string())
        }
    }
}

pub async fn agent_stream(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<AgentStreamQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    let token = match resolve_agent_stream_token(&query, &headers) {
        Ok(token) => token,
        Err(response) => return response,
    };
    let principal = match state
        .auth
        .authenticate_or_agent_key(&token, true)
        .await
    {
        Ok(principal) => principal,
        Err(_) => return authentication_required(),
    };
    let lite = match parse_bool_query(query.lite.as_deref(), false) {
        Ok(flag) => flag,
        Err(message) => return validation_error(message),
    };
    let symbol = query
        .symbol
        .as_deref()
        .map(normalize_arena_symbol)
        .filter(|value| !value.is_empty());
    ws.on_upgrade(move |socket| agent_stream_task(socket, state, principal.user_id, symbol, lite))
}

async fn send_init_frame<S>(
    sender: &mut S,
    state: &AppState,
    user_id: Uuid,
    snapshot: &ArenaRoundSnapshot,
    req_id: Option<Value>,
    lite: bool,
) -> Result<(), ()>
where
    S: futures_util::Sink<Message> + Unpin,
{
    let policy = state.arena.get_policy(user_id);
    if lite {
        let features = compute_lite_arena_features(
            &snapshot.history,
            snapshot.mark_price,
            snapshot.position_side,
            snapshot.initial_margin,
            snapshot.net_pnl,
        );
        let hud_active = state.arena.is_hud_subscribed(user_id, &snapshot.symbol);
        let frame = AgentLiteInitFrame {
            kind: "init",
            req_id: req_id.as_ref(),
            policy: &policy,
            round: snapshot,
            features,
            hud_active,
        };
        return send_serializable(sender, &frame).await;
    }
    let features = compute_arena_features(snapshot);
    let frame = json!({
        "type": "init",
        "req_id": req_id,
        "server_time": sniped_auth::now_iso(),
        "policy": policy,
        "round": snapshot,
        "features": features,
    });
    send_json(sender, &frame).await
}

async fn agent_stream_task(
    socket: WebSocket,
    state: AppState,
    user_id: Uuid,
    symbol: Option<String>,
    lite: bool,
) {
    let (mut sender, mut receiver) = socket.split();
    let initial = match state
        .arena
        .get_active_round_for_symbol(user_id, symbol.as_deref(), true)
    {
        Some(snapshot) => snapshot,
        None => return,
    };
    if send_init_frame(&mut sender, &state, user_id, &initial, None, lite)
        .await
        .is_err()
    {
        return;
    }
    let mut last_round_id = initial.round_id;
    let mut cur_position_side = initial.position_side;
    let mut cur_round_status = initial.status;
    let mut flat_subtick: u8 = 0;

    let mut interval = tokio::time::interval(Duration::from_millis(250));
    interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    interval.tick().await;

    loop {
        tokio::select! {
            _ = interval.tick() => {
                if lite {
                    // Adaptive cadence: 1Hz (every 4th 250ms tick) when FLAT & RUNNING;
                    // 4Hz (every 250ms) when holding an open position or awaiting NEXT_ROUND settlement.
                    if cur_position_side == ArenaPositionSide::Flat
                        && cur_round_status == ArenaRoundStatus::Running
                    {
                        flat_subtick = (flat_subtick + 1) & 3;
                        if flat_subtick != 0 {
                            continue;
                        }
                    } else {
                        flat_subtick = 0;
                    }

                    let Some(polled) = state.arena.poll_agent_lite(
                        user_id,
                        symbol.as_deref(),
                        Some(last_round_id),
                        true,
                    ) else {
                        continue;
                    };
                    cur_position_side = polled.position_side;
                    cur_round_status = polled.status;
                    if let Some(full_round) = &polled.full_round_if_new {
                        last_round_id = polled.round_id;
                        let frame = AgentLiteInitFrame {
                            kind: "init",
                            req_id: None,
                            policy: &polled.policy,
                            round: full_round,
                            features: polled.features,
                            hud_active: polled.hud_active,
                        };
                        if send_serializable(&mut sender, &frame).await.is_err() {
                            break;
                        }
                    } else {
                        let frame = AgentLiteTickFrame {
                            kind: "tick",
                            policy: &polled.policy,
                            round_summary: &polled.round_summary,
                            recent_bars: &polled.recent_bars,
                            features: polled.features,
                            hud_active: polled.hud_active,
                        };
                        if send_serializable(&mut sender, &frame).await.is_err() {
                            break;
                        }
                    }
                    continue;
                }

                let Some(current) = state
                    .arena
                    .get_active_round_for_symbol(user_id, symbol.as_deref(), true)
                else {
                    continue;
                };
                let policy = state.arena.get_policy(user_id);
                let features = compute_arena_features(&current);
                if current.round_id != last_round_id {
                    last_round_id = current.round_id;
                    let frame = json!({
                        "type": "init",
                        "server_time": sniped_auth::now_iso(),
                        "policy": policy,
                        "round": current,
                        "features": features,
                    });
                    if send_json(&mut sender, &frame).await.is_err() {
                        break;
                    }
                } else {
                    let recent_bars: Vec<ArenaTickPoint> = current
                        .history
                        .iter()
                        .rev()
                        .take(3)
                        .cloned()
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    let frame = json!({
                        "type": "tick",
                        "server_time": sniped_auth::now_iso(),
                        "policy": policy,
                        "round_summary": compact_round_summary(&current),
                        "recent_bars": recent_bars,
                        "features": features,
                    });
                    if send_json(&mut sender, &frame).await.is_err() {
                        break;
                    }
                }
            }
            message = receiver.next() => {
                match message {
                    Some(Ok(Message::Text(text))) => {
                        let Ok(incoming) = serde_json::from_str::<Value>(&text) else { continue; };
                        let msg_type = incoming
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase();
                        let req_id = incoming.get("req_id").cloned();
                        match msg_type.as_str() {
                            "ping" => {
                                let frame = json!({
                                    "type": "pong",
                                    "req_id": req_id,
                                    "server_time": sniped_auth::now_iso(),
                                });
                                if send_json(&mut sender, &frame).await.is_err() {
                                    break;
                                }
                            }
                            "snapshot" => {
                                if let Some(current) = state
                                    .arena
                                    .get_active_round_for_symbol(user_id, symbol.as_deref(), true)
                                {
                                    last_round_id = current.round_id;
                                    cur_position_side = current.position_side;
                                    cur_round_status = current.status;
                                    if send_init_frame(&mut sender, &state, user_id, &current, req_id, lite).await.is_err() {
                                        break;
                                    }
                                }
                            }
                            "tune_policy" => {
                                let raw_patch = incoming
                                    .get("patch")
                                    .cloned()
                                    .unwrap_or_else(|| json!({}));
                                let actor = incoming
                                    .get("actor")
                                    .and_then(Value::as_str)
                                    .unwrap_or("S2 · GEMINI")
                                    .chars()
                                    .take(40)
                                    .collect::<String>();
                                let reason = incoming
                                    .get("reason")
                                    .and_then(Value::as_str)
                                    .map(|text| text.chars().take(200).collect::<String>());
                                let result = policy_patch_from_value(&raw_patch)
                                    .and_then(|patch| {
                                        state
                                            .arena
                                            .update_policy(user_id, patch, &actor, reason.as_deref())
                                            .map_err(|error| error.to_string())
                                    });
                                let frame = match result {
                                    Ok(policy) => json!({
                                        "type": "policy_updated",
                                        "req_id": req_id,
                                        "ok": true,
                                        "policy": policy,
                                    }),
                                    Err(error) => json!({
                                        "type": "policy_updated",
                                        "req_id": req_id,
                                        "ok": false,
                                        "error": error,
                                    }),
                                };
                                if send_json(&mut sender, &frame).await.is_err() {
                                    break;
                                }
                            }
                            "act" => {
                                let raw_action = incoming.get("action").cloned().unwrap_or(Value::Null);
                                let payload_value = build_act_payload_value(&incoming, symbol.as_deref());
                                match parse_agent_act_payload(&payload_value) {
                                    Ok(payload) => {
                                        let action = payload.action.clone();
                                        match execute_agent_command(&state, user_id, &payload) {
                                            Ok(updated) => {
                                                let is_new_round = updated.round_id != last_round_id;
                                                last_round_id = updated.round_id;
                                                cur_position_side = updated.position_side;
                                                cur_round_status = updated.status;
                                                if cur_position_side != ArenaPositionSide::Flat {
                                                    flat_subtick = 0;
                                                }
                                                let recent_start = updated.history.len().saturating_sub(3);
                                                let recent_bars = &updated.history[recent_start..];
                                                let policy = state.arena.get_policy(user_id);
                                                if lite {
                                                    let features = compute_lite_arena_features(
                                                        &updated.history,
                                                        updated.mark_price,
                                                        updated.position_side,
                                                        updated.initial_margin,
                                                        updated.net_pnl,
                                                    );
                                                    let hud_active = state
                                                        .arena
                                                        .is_hud_subscribed(user_id, &updated.symbol);
                                                    let lite_frame = AgentLiteActResultFrame {
                                                        kind: "act_result",
                                                        req_id,
                                                        ok: true,
                                                        action: &action,
                                                        error: Value::Null,
                                                        policy: &policy,
                                                        round_summary: lite_summary_from_snapshot(&updated),
                                                        round: if is_new_round { Some(&updated) } else { None },
                                                        recent_bars,
                                                        features,
                                                        hud_active,
                                                    };
                                                    if send_serializable(&mut sender, &lite_frame).await.is_err() {
                                                        break;
                                                    }
                                                } else {
                                                    let features = compute_arena_features(&updated);
                                                    let frame = json!({
                                                        "type": "act_result",
                                                        "req_id": req_id,
                                                        "ok": true,
                                                        "action": action,
                                                        "error": Value::Null,
                                                        "policy": policy,
                                                        "round_summary": compact_round_summary(&updated),
                                                        "round": if is_new_round { Some(updated.clone()) } else { None },
                                                        "recent_bars": recent_bars,
                                                        "features": features,
                                                    });
                                                    if send_json(&mut sender, &frame).await.is_err() {
                                                        break;
                                                    }
                                                }
                                            }
                                            Err(_) => {
                                                let frame = json!({
                                                    "type": "act_result",
                                                    "req_id": req_id,
                                                    "ok": false,
                                                    "action": raw_action,
                                                    "error": "Arena action rejected.",
                                                });
                                                if send_json(&mut sender, &frame).await.is_err() {
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    Err(error) => {
                                        let frame = json!({
                                            "type": "act_result",
                                            "req_id": req_id,
                                            "ok": false,
                                            "action": raw_action,
                                            "error": error,
                                        });
                                        if send_json(&mut sender, &frame).await.is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            "indicators" => {
                                let ack = incoming.get("ack").and_then(Value::as_bool).unwrap_or(true);
                                let result = handle_indicator_message(&state, user_id, &incoming);
                                if ack {
                                    let frame = match result {
                                        Ok(count) => json!({
                                            "type": "indicators_ack",
                                            "req_id": req_id,
                                            "ok": true,
                                            "count": count,
                                        }),
                                        Err(error) => json!({
                                            "type": "indicators_ack",
                                            "req_id": req_id,
                                            "ok": false,
                                            "error": error,
                                        }),
                                    };
                                    if send_json(&mut sender, &frame).await.is_err() {
                                        break;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if sender.send(Message::Pong(payload)).await.is_err() {
                            break;
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    _ => {}
                }
            }
        }
    }
}

fn build_act_payload_value(incoming: &Value, default_symbol: Option<&str>) -> Value {
    let mut object = serde_json::Map::new();
    for key in [
        "action",
        "symbol",
        "round_id",
        "actor",
        "confidence",
        "reason",
        "ref_price",
        "max_slippage_bps",
    ] {
        if let Some(value) = incoming.get(key) {
            if !value.is_null() {
                object.insert(key.to_string(), value.clone());
            }
        }
    }
    if !object.contains_key("symbol") {
        if let Some(sym) = default_symbol {
            object.insert("symbol".to_string(), Value::String(sym.to_string()));
        }
    }
    Value::Object(object)
}

fn handle_indicator_message(
    state: &AppState,
    user_id: Uuid,
    incoming: &Value,
) -> Result<usize, String> {
    let Some(values) = incoming.get("values").and_then(Value::as_object) else {
        return Ok(0);
    };
    if values.is_empty() {
        return Ok(0);
    }
    let mut parsed = Vec::with_capacity(values.len());
    for (key, value) in values {
        let number = value
            .as_f64()
            .ok_or_else(|| format!("Indicator '{key}' must be numeric."))?;
        parsed.push((key.clone(), number));
    }
    let actor = incoming
        .get("actor")
        .and_then(Value::as_str)
        .unwrap_or("CUSTOM AGENT")
        .chars()
        .take(40)
        .collect::<String>();
    let meta = incoming.get("meta");
    let timestamp = incoming
        .get("timestamp")
        .and_then(Value::as_str)
        .map(ToString::to_string);
    let series = state.arena.publish_agent_indicators(
        user_id,
        &parsed,
        &actor,
        meta,
        timestamp,
    );
    Ok(series.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_tracker() -> StreamTracker {
        StreamTracker {
            round_id: Uuid::nil(),
            last_bar_key: None,
            last_bar: None,
            seen_events: HashSet::new(),
            seen_event_order: VecDeque::new(),
        }
    }

    fn event(id: &str) -> ArenaEventItem {
        ArenaEventItem {
            id: id.to_string(),
            timestamp: "2026-01-01T00:00:00Z".to_string(),
            message: format!("event {id}"),
            tone: "info".to_string(),
        }
    }

    #[test]
    fn sliding_event_window_never_duplicates_and_stays_bounded() {
        let mut tracker = empty_tracker();
        for index in 0..400 {
            let id = format!("event-{index}");
            let pushed = tracker.record_snapshot_events(&[event(&id)]);
            assert_eq!(pushed.len(), 1, "fresh event {id} should be pushed once");
            assert_eq!(pushed[0].id, id);
            assert!(tracker.seen_events.len() <= 256);
            assert_eq!(tracker.seen_events.len(), tracker.seen_event_order.len());
        }
        // The most recent 256 ids remain in the sliding window.
        assert_eq!(tracker.seen_events.len(), 256);
        for index in 144..400 {
            let id = format!("event-{index}");
            assert!(tracker.seen_events.contains(&id), "expected {id} in window");
        }
        for index in 0..144 {
            let id = format!("event-{index}");
            assert!(!tracker.seen_events.contains(&id), "{id} should be evicted");
        }
        // Replaying any retained event must not produce a duplicate push.
        for index in 144..400 {
            let id = format!("event-{index}");
            let pushed = tracker.record_snapshot_events(&[event(&id)]);
            assert!(pushed.is_empty(), "retained event {id} must not re-push");
        }
        assert_eq!(tracker.seen_events.len(), 256);
        assert_eq!(tracker.seen_event_order.len(), 256);
    }

    #[test]
    fn sliding_event_window_keeps_ids_present_in_current_frame() {
        let mut tracker = empty_tracker();
        let initial: Vec<ArenaEventItem> =
            (0..256).map(|index| event(&format!("event-{index}"))).collect();
        assert_eq!(tracker.record_snapshot_events(&initial).len(), 256);
        assert_eq!(tracker.seen_events.len(), 256);

        // Frame contains the oldest tracked id plus one brand-new id. The oldest
        // id must survive because it is still present in the current frame.
        let pushed = tracker.record_snapshot_events(&[event("event-0"), event("event-256")]);
        assert_eq!(pushed.len(), 1);
        assert_eq!(pushed[0].id, "event-256");
        assert_eq!(tracker.seen_events.len(), 256);
        assert!(tracker.seen_events.contains("event-0"));
        assert!(!tracker.seen_events.contains("event-1"));
        assert!(tracker.seen_events.contains("event-256"));
    }
}
