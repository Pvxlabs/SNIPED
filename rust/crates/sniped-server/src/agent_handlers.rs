//! `/api/v1/arena/agent/*` and `/api/v1/arena/mcp` compatibility routes.

use std::collections::BTreeMap;

use axum::body::Bytes;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use chrono::{DateTime, SecondsFormat, Utc};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use sniped_arena::{
    compute_arena_features, normalize_arena_symbol, policy_patch_from_value, ActionOptions,
    ArenaActionType, ArenaAgentMode, ArenaConditionalTriggers, ArenaError, ArenaPolicyPatch,
    ArenaRoundAttribution, ArenaRoundSnapshot, ArenaRoundStatus,
};
use uuid::Uuid;

use crate::arena_handlers::map_arena_error;
use crate::state::{
    json_error, parse_bool_query, parse_json_body, require_principal, validation_error, AppState,
};

const DEFAULT_OBSERVATION_BARS: usize = 120;
const DEFAULT_ACTION_BARS: usize = 60;
const MCP_PROTOCOL_VERSION: &str = "2025-11-25";
const MCP_SERVER_NAME: &str = "sniped-mcp";
const MCP_SERVER_VERSION: &str = "1.0.0";

#[derive(Debug, Clone)]
pub(crate) struct AgentActPayload {
    pub action: String,
    pub symbol: Option<String>,
    pub round_id: Option<Uuid>,
    pub actor: String,
    pub confidence: Option<f64>,
    pub reason: Option<String>,
    pub ref_price: Option<f64>,
    pub max_slippage_bps: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ObservationQuery {
    auto_start: Option<String>,
    bars_limit: Option<i64>,
    symbol: Option<String>,
}

pub async fn get_observation(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ObservationQuery>,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let auto_start = match parse_bool_query(query.auto_start.as_deref(), true) {
        Ok(value) => value,
        Err(message) => return validation_error(message),
    };
    let bars_limit = match query.bars_limit {
        None => DEFAULT_OBSERVATION_BARS,
        Some(value) if (1..=300).contains(&value) => value as usize,
        Some(_) => return validation_error("bars_limit must be between 1 and 300"),
    };
    let symbol = query
        .symbol
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let observation = build_observation_value(
        &state,
        principal.user_id,
        symbol,
        None,
        auto_start,
        bars_limit,
    );
    Json(observation).into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct DigestQuery {
    recent_limit: Option<i64>,
    auto_start: Option<String>,
    symbol: Option<String>,
}

pub async fn get_digest(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<DigestQuery>,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let auto_start = match parse_bool_query(query.auto_start.as_deref(), true) {
        Ok(value) => value,
        Err(message) => return validation_error(message),
    };
    let recent_limit = match query.recent_limit {
        None => 12,
        Some(value) if (1..=30).contains(&value) => value as usize,
        Some(_) => return validation_error("recent_limit must be between 1 and 30"),
    };
    let symbol = query
        .symbol
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let digest = build_digest_value(&state, principal.user_id, symbol, auto_start, recent_limit);
    Json(digest).into_response()
}

pub async fn get_policy(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    Json(state.arena.get_policy(principal.user_id)).into_response()
}

pub async fn put_policy(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let value: Value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(response) => return response,
    };
    let Some(mut object) = value.as_object().cloned() else {
        return validation_error("policy payload must be a JSON object");
    };
    let actor = match object.remove("actor") {
        None | Some(Value::Null) => "S2 · GEMINI".to_string(),
        Some(Value::String(text)) => text,
        Some(_) => return validation_error("actor must be a string"),
    };
    if actor.is_empty() || actor.chars().count() > 40 {
        return validation_error("actor must be between 1 and 40 characters");
    }
    let reason = match object.remove("reason") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            if text.chars().count() > 200 {
                return validation_error("reason must be at most 200 characters");
            }
            Some(text)
        }
        Some(_) => return validation_error("reason must be a string"),
    };
    let patch = match policy_patch_from_value(&Value::Object(object)) {
        Ok(patch) => patch,
        Err(message) => return validation_error(message),
    };
    match state
        .arena
        .update_policy(principal.user_id, patch, &actor, reason.as_deref())
    {
        Ok(updated) => Json(updated).into_response(),
        Err(ArenaError::InvalidValue(message)) => validation_error(message),
        Err(error) => map_arena_error(error),
    }
}

pub async fn get_triggers(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    Json(state.arena.get_triggers(principal.user_id)).into_response()
}

pub async fn put_triggers(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let triggers: ArenaConditionalTriggers = match parse_json_body(&body) {
        Ok(triggers) => triggers,
        Err(response) => return response,
    };
    match state.arena.set_triggers(principal.user_id, triggers) {
        Ok(stored) => Json(stored).into_response(),
        Err(ArenaError::InvalidValue(message)) => {
            json_error(StatusCode::BAD_REQUEST, message)
        }
        Err(error) => map_arena_error(error),
    }
}

pub async fn delete_triggers(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    Json(state.arena.clear_triggers(principal.user_id, "HUMAN")).into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct ShadowScoreboardQuery {
    api_key: Option<String>,
}

async fn require_agent_or_bearer_principal(
    state: &AppState,
    headers: &HeaderMap,
    api_key_query: Option<&str>,
) -> Result<sniped_auth::Principal, Response> {
    if let Ok(token) = crate::state::extract_bearer_token(headers) {
        return state
            .auth
            .authenticate_or_agent_key(&token, true)
            .await
            .map_err(|_| crate::state::authentication_required());
    }
    let fallback_token = headers
        .get("x-api-key")
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .or_else(|| api_key_query.map(str::trim).filter(|value| !value.is_empty()));
    let Some(token) = fallback_token else {
        return Err(crate::state::authentication_required());
    };
    state
        .auth
        .authenticate_or_agent_key(token, true)
        .await
        .map_err(|_| crate::state::authentication_required())
}

pub async fn put_shadow_scoreboard(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ShadowScoreboardQuery>,
    _body: Bytes,
) -> Response {
    if let Err(response) =
        require_agent_or_bearer_principal(&state, &headers, query.api_key.as_deref()).await
    {
        return response;
    }
    (
        StatusCode::GONE,
        Json(json!({
            "accepted": false,
            "deprecated": true,
            "detail": "Offline shadow_fleet dual-ledger has been retired; 4-gate GO/NO-GO admission is computed directly from the unified live Arena ledger.",
        })),
    )
        .into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct ActQuery {
    bars_limit: Option<i64>,
    symbol: Option<String>,
}

pub async fn post_act(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<ActQuery>,
    body: Bytes,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let bars_limit = match query.bars_limit {
        None => DEFAULT_ACTION_BARS,
        Some(value) if (1..=300).contains(&value) => value as usize,
        Some(_) => return validation_error("bars_limit must be between 1 and 300"),
    };
    let value: Value = match parse_json_body(&body) {
        Ok(value) => value,
        Err(response) => return response,
    };
    let mut payload = match parse_agent_act_payload(&value) {
        Ok(payload) => payload,
        Err(message) => return validation_error(message),
    };
    if payload.symbol.is_none() {
        if let Some(raw_sym) = query.symbol.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if raw_sym.chars().count() > 24 {
                return validation_error("symbol must be between 1 and 24 characters");
            }
            payload.symbol = Some(normalize_arena_symbol(raw_sym));
        }
    }
    let applied_action = payload.action.clone();
    let target_symbol = payload.symbol.clone();
    let snapshot = match execute_agent_command(&state, principal.user_id, &payload) {
        Ok(snapshot) => snapshot,
        Err(response) => return response,
    };
    let observation = build_observation_value(
        &state,
        principal.user_id,
        target_symbol.as_deref(),
        Some(snapshot),
        false,
        bars_limit,
    );
    Json(json!({
        "accepted": true,
        "applied_action": applied_action,
        "observation": observation,
    }))
    .into_response()
}

fn default_custom_agent_actor() -> String {
    "CUSTOM AGENT".to_string()
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct PublishIndicatorsLenient {
    actor: String,
    values: BTreeMap<String, f64>,
    meta: Option<Value>,
    timestamp: Option<String>,
}

impl Default for PublishIndicatorsLenient {
    fn default() -> Self {
        Self {
            actor: default_custom_agent_actor(),
            values: BTreeMap::new(),
            meta: None,
            timestamp: None,
        }
    }
}

pub async fn post_indicators(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_principal(&state, &headers, true).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let payload: PublishIndicatorsLenient = match parse_json_body(&body) {
        Ok(payload) => payload,
        Err(response) => return response,
    };
    if payload.actor.is_empty() || payload.actor.chars().count() > 40 {
        return validation_error("actor must be between 1 and 40 characters");
    }
    let values: Vec<(String, f64)> = payload.values.into_iter().collect();
    let series = state.arena.publish_agent_indicators(
        principal.user_id,
        &values,
        &payload.actor,
        payload.meta.as_ref(),
        payload.timestamp,
    );
    Json(json!({
        "accepted": true,
        "count": series.len(),
        "series": series,
    }))
    .into_response()
}

#[derive(Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct MintAgentKeyRequest {
    label: String,
    ttl_days: i64,
}

impl Default for MintAgentKeyRequest {
    fn default() -> Self {
        Self {
            label: "ARENA_DUAL_AGENT".to_string(),
            ttl_days: 30,
        }
    }
}

pub async fn mint_agent_key(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let principal = match require_principal(&state, &headers, false).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let payload: MintAgentKeyRequest = if body.iter().all(|byte| byte.is_ascii_whitespace()) {
        MintAgentKeyRequest::default()
    } else {
        match parse_json_body(&body) {
            Ok(payload) => payload,
            Err(response) => return response,
        }
    };
    let label_len = payload.label.chars().count();
    if !(1..=48).contains(&label_len) {
        return validation_error("label must be between 1 and 48 characters");
    }
    if !(1..=90).contains(&payload.ttl_days) {
        return validation_error("ttl_days must be between 1 and 90");
    }
    let clean_label = payload.label.trim();
    let clean_label = if clean_label.is_empty() {
        "ARENA_DUAL_AGENT".to_string()
    } else {
        clean_label.to_string()
    };
    let (api_key, expires_at) =
        state
            .auth
            .issue_agent_key(principal.user_id, &payload.label, payload.ttl_days);
    let expires_at_iso = DateTime::<Utc>::from_timestamp(expires_at, 0)
        .map(|value| value.to_rfc3339_opts(SecondsFormat::AutoSi, false))
        .unwrap_or_else(|| "1970-01-01T00:00:00+00:00".to_string());
    (
        StatusCode::CREATED,
        Json(json!({
            "api_key": api_key,
            "label": clean_label,
            "expires_at": expires_at_iso,
            "scope": "arena:agent",
        })),
    )
        .into_response()
}

pub(crate) fn parse_agent_act_payload(value: &Value) -> Result<AgentActPayload, String> {
    let Some(object) = value.as_object() else {
        return Err("agent action payload must be a JSON object".to_string());
    };
    let allowed = [
        "action",
        "symbol",
        "round_id",
        "actor",
        "confidence",
        "reason",
        "ref_price",
        "max_slippage_bps",
    ];
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Extra inputs are not permitted: {key}"));
        }
    }
    let action = object
        .get("action")
        .and_then(Value::as_str)
        .ok_or_else(|| "action is required".to_string())?
        .trim()
        .to_ascii_uppercase();
    if !matches!(
        action.as_str(),
        "LONG" | "SHORT" | "CLOSE" | "OVERDRIVE" | "AEGIS" | "FLIP" | "LOCK" | "NEXT_ROUND" | "HOLD"
    ) {
        return Err(format!("Invalid action: {action}"));
    }
    let symbol = match object.get("symbol") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() || trimmed.chars().count() > 24 {
                return Err("symbol must be between 1 and 24 characters".to_string());
            }
            Some(normalize_arena_symbol(trimmed))
        }
        Some(_) => return Err("symbol must be a string".to_string()),
    };
    let round_id = match object.get("round_id") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => Some(
            Uuid::parse_str(text).map_err(|_| "round_id must be a valid UUID".to_string())?,
        ),
        Some(_) => return Err("round_id must be a UUID string".to_string()),
    };
    let actor = match object.get("actor") {
        None | Some(Value::Null) => "S1 · MICROFM".to_string(),
        Some(Value::String(text)) => text.clone(),
        Some(_) => return Err("actor must be a string".to_string()),
    };
    if actor.is_empty() || actor.chars().count() > 40 {
        return Err("actor must be between 1 and 40 characters".to_string());
    }
    let confidence = optional_number(object, "confidence")?;
    if let Some(value) = confidence {
        if !(0.0..=1.0).contains(&value) {
            return Err("confidence must be between 0.0 and 1.0".to_string());
        }
    }
    let reason = match object.get("reason") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            if text.chars().count() > 160 {
                return Err("reason must be at most 160 characters".to_string());
            }
            Some(text.clone())
        }
        Some(_) => return Err("reason must be a string".to_string()),
    };
    let ref_price = optional_number(object, "ref_price")?;
    if let Some(value) = ref_price {
        if value <= 0.0 {
            return Err("ref_price must be greater than 0".to_string());
        }
    }
    let max_slippage_bps = optional_number(object, "max_slippage_bps")?;
    if let Some(value) = max_slippage_bps {
        if !(0.1..=500.0).contains(&value) {
            return Err("max_slippage_bps must be between 0.1 and 500".to_string());
        }
    }
    Ok(AgentActPayload {
        action,
        symbol,
        round_id,
        actor,
        confidence,
        reason,
        ref_price,
        max_slippage_bps,
    })
}

fn optional_number(
    object: &Map<String, Value>,
    key: &str,
) -> Result<Option<f64>, String> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number")),
        Some(_) => Err(format!("{key} must be a number")),
    }
}

pub(crate) fn execute_agent_command(
    state: &AppState,
    user_id: Uuid,
    payload: &AgentActPayload,
) -> Result<ArenaRoundSnapshot, Response> {
    let policy = state.arena.get_policy(user_id);
    if policy.paused && payload.actor.to_uppercase() != "HUMAN" {
        return Err(json_error(
            StatusCode::CONFLICT,
            "Agent execution is paused by operator.",
        ));
    }
    let explicit_symbol = payload.symbol.as_deref();
    let target_symbol = explicit_symbol.unwrap_or(&policy.symbol);

    if payload.action == "NEXT_ROUND" {
        let current = state
            .arena
            .get_active_round_for_symbol(user_id, explicit_symbol, false);
        if let Some(round) = current {
            if round.status == ArenaRoundStatus::Running {
                if round.position_side != sniped_arena::ArenaPositionSide::Flat {
                    return Err(json_error(
                        StatusCode::CONFLICT,
                        "Cannot start NEXT_ROUND while an active position is open; CLOSE first or wait for settlement.",
                    ));
                }
                if round.trade_count > 0 {
                    return Err(json_error(
                        StatusCode::CONFLICT,
                        "Round is still RUNNING with realized PnL; trade until TARGET_HIT, LIQUIDATED, or TIME_UP.",
                    ));
                }
            }
        }
        return Ok(state.arena.start_round(
            user_id,
            target_symbol,
            f64::from(policy.initial_margin),
            policy.base_leverage,
            Some(payload.actor.clone()),
        ));
    }

    let snapshot = if let Some(round_id) = payload.round_id {
        state
            .arena
            .get_round(user_id, round_id)
            .map_err(map_arena_error)?
    } else {
        state
            .arena
            .get_active_round_for_symbol(user_id, explicit_symbol, true)
            .ok_or_else(|| json_error(StatusCode::NOT_FOUND, "Arena round not found."))?
    };
    if payload.action == "HOLD" {
        return Ok(snapshot);
    }
    let snapshot = if snapshot.status != ArenaRoundStatus::Running
        && payload.round_id.is_none()
        && policy.auto_next_round
    {
        state.arena.start_round(
            user_id,
            target_symbol,
            f64::from(policy.initial_margin),
            policy.base_leverage,
            Some(payload.actor.clone()),
        )
    } else {
        snapshot
    };
    let action_type = ArenaActionType::parse(&payload.action)
        .map_err(validation_error)?;
    state
        .arena
        .execute_action(
            user_id,
            snapshot.round_id,
            action_type,
            ActionOptions {
                actor: Some(payload.actor.clone()),
                confidence: payload.confidence,
                reason: payload.reason.clone(),
                ref_price: payload.ref_price,
                max_slippage_bps: payload.max_slippage_bps,
            },
        )
        .map_err(map_arena_error)
}

pub(crate) fn build_observation_value(
    state: &AppState,
    user_id: Uuid,
    symbol: Option<&str>,
    snapshot: Option<ArenaRoundSnapshot>,
    auto_start: bool,
    bars_limit: usize,
) -> Value {
    let snapshot = match snapshot {
        Some(snapshot) => Some(snapshot),
        None => state
            .arena
            .get_active_round_for_symbol(user_id, symbol, auto_start),
    };
    let features = snapshot
        .as_ref()
        .map(compute_arena_features)
        .and_then(|features| serde_json::to_value(features).ok());
    let trimmed_round = snapshot.map(|mut round| {
        if round.history.len() > bars_limit {
            let skip = round.history.len() - bars_limit;
            round.history = round.history[skip..].to_vec();
        }
        round
    });
    let policy = state.arena.get_policy(user_id);
    json!({
        "server_time": sniped_auth::now_iso(),
        "round": trimmed_round,
        "features": features,
        "policy": policy,
    })
}

pub(crate) fn summarize_attributions(items: &[ArenaRoundAttribution]) -> Value {
    if items.is_empty() {
        return json!({
            "sample_rounds": 0,
            "win_rate_pct": 0.0,
            "net_pnl": 0.0,
            "avg_roe_pct": 0.0,
            "avg_mfe_roe_pct": 0.0,
            "avg_mae_roe_pct": 0.0,
            "mfe_giveback_roe_pct": 0.0,
            "liquidations": 0,
            "time_ups": 0,
            "target_hits": 0,
            "diagnostic_hint": "NO_SAMPLE_YET: evaluate live SMC structure and microstructure flow before tuning.",
        });
    }
    let n = items.len() as f64;
    let wins = items.iter().filter(|item| item.outcome == "WIN").count() as f64;
    let net_pnl = py_round(items.iter().map(|item| item.net_pnl).sum::<f64>(), 2);
    let avg_roe = py_round(
        items.iter().map(|item| item.net_roe_pct).sum::<f64>() / n,
        2,
    );
    let avg_mfe = py_round(
        items.iter().map(|item| item.mfe_roe_pct).sum::<f64>() / n,
        2,
    );
    let avg_mae = py_round(
        items.iter().map(|item| item.mae_roe_pct).sum::<f64>() / n,
        2,
    );
    let giveback = py_round((avg_mfe - avg_roe).max(0.0), 2);
    let liquidations = items
        .iter()
        .filter(|item| item.end_reason == "LIQUIDATED")
        .count();
    let time_ups = items.iter().filter(|item| item.end_reason == "TIME_UP").count();
    let target_hits = items
        .iter()
        .filter(|item| item.end_reason == "TARGET_HIT")
        .count();
    let count = items.len();
    let hint = if liquidations >= 1.max(count / 3) {
        "HIGH_LIQUIDATION_RATE: lower base_leverage, raise microfm_threshold, or trigger aegis_roe_pct earlier."
    } else if giveback >= 25.0 && avg_mfe >= 25.0 {
        "HIGH_MFE_GIVEBACK: entries capture alpha but exit late; tighten tp_roe_pct or lower lock_arm_roe_pct."
    } else if avg_mae <= -40.0 && wins / n < 0.5 {
        "DEEP_ADVERSE_EXCURSION: entries suffer adverse selection; enable smc_zone_gate or align directional_bias."
    } else if time_ups >= 2.max(count / 2) && avg_roe.abs() < 10.0 {
        "LOW_VOL_CHOP: rounds expiring flat; wait for fire_score >= 3 or use higher leverage only on BOS."
    } else {
        "BALANCED_EXECUTION: maintain current risk envelope and align directional_bias with swing/internal SMC trend."
    };
    json!({
        "sample_rounds": count,
        "win_rate_pct": py_round(wins / n * 100.0, 1),
        "net_pnl": net_pnl,
        "avg_roe_pct": avg_roe,
        "avg_mfe_roe_pct": avg_mfe,
        "avg_mae_roe_pct": avg_mae,
        "mfe_giveback_roe_pct": giveback,
        "liquidations": liquidations,
        "time_ups": time_ups,
        "target_hits": target_hits,
        "diagnostic_hint": hint,
    })
}

pub(crate) fn build_digest_value(
    state: &AppState,
    user_id: Uuid,
    symbol: Option<&str>,
    auto_start: bool,
    recent_limit: usize,
) -> Value {
    let snapshot = state
        .arena
        .get_active_round_for_symbol(user_id, symbol, auto_start);
    let features = snapshot
        .as_ref()
        .map(compute_arena_features)
        .and_then(|features| serde_json::to_value(features).ok());
    let recent = state
        .arena
        .get_recent_attributions_for_symbol(user_id, symbol, recent_limit);
    json!({
        "server_time": sniped_auth::now_iso(),
        "policy": state.arena.get_policy(user_id),
        "stats": state.arena.get_stats(user_id),
        "active_round_status": snapshot.as_ref().map(|round| round.status.as_str()).unwrap_or("NONE"),
        "active_round_number": snapshot.as_ref().map(|round| round.round_number),
        "features": features,
        "attribution_summary": summarize_attributions(&recent),
        "recent_rounds": recent,
    })
}

fn py_round(value: f64, decimals: i32) -> f64 {
    sniped_arena::types::py_round(value, decimals)
}

#[derive(Debug, Default, Deserialize)]
pub struct McpQuery {
    api_key: Option<String>,
}

async fn require_mcp_principal(
    state: &AppState,
    headers: &HeaderMap,
    query: &McpQuery,
) -> Result<sniped_auth::Principal, Response> {
    let token = match crate::state::extract_bearer_token(headers) {
        Ok(token) => token,
        Err(_) => {
            let Some(api_key) = query
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|value| !value.is_empty())
            else {
                return Err(crate::state::authentication_required());
            };
            api_key.to_string()
        }
    };
    state
        .auth
        .authenticate_or_agent_key(&token, true)
        .await
        .map_err(|_| crate::state::authentication_required())
}

fn mcp_tools() -> Value {
    json!([
        {
            "name": "arena_observe",
            "description": "Observe the live SNIPED Perpetual Arena round: mark price, 1s OHLCV+flow bars, position/PnL/ROE, 4 real-order tactical actions (OVERDRIVE=PYRAMID +50%, AEGIS=TRIM 50%, FLIP 1.0x, LOCK TRAIL), orderflow microstructure and SMC structure.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Optional target symbol (e.g. 'ZEC-USDT') for concurrent multi-symbol routing."},
                    "bars_limit": {"type": "integer", "default": 45},
                    "auto_start": {"type": "boolean", "default": true}
                }
            }
        },
        {
            "name": "arena_get_digest",
            "description": "Audit recent settled rounds alongside live microstructure and current triggers.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Optional symbol filter for concurrent multi-symbol arena digest."},
                    "recent_limit": {"type": "integer", "default": 12}
                }
            }
        },
        {
            "name": "arena_act",
            "description": "Execute an immediate action: LONG, SHORT, CLOSE, OVERDRIVE (real PYRAMID +50% BBO add), AEGIS (real TRIM 50% BBO close), FLIP (real 1.0x BBO reverse), LOCK (real trailing profit), NEXT_ROUND or HOLD.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["LONG", "SHORT", "CLOSE", "OVERDRIVE", "AEGIS", "FLIP", "LOCK", "NEXT_ROUND", "HOLD"]},
                    "symbol": {"type": "string", "description": "Optional target symbol (e.g. 'ZEC-USDT') for concurrent multi-symbol routing."},
                    "actor": {"type": "string", "default": "EXTERNAL AI"},
                    "reason": {"type": "string"},
                    "confidence": {"type": "number"},
                    "ref_price": {"type": "number"},
                    "max_slippage_bps": {"type": "number"}
                },
                "required": ["action"]
            }
        },
        {
            "name": "arena_push_indicators",
            "description": "Stream custom indicator values live onto the player's chart or HUD.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "actor": {"type": "string", "default": "EXTERNAL AI"},
                    "values": {"type": "object", "additionalProperties": {"type": "number"}},
                    "meta": {"type": "object"}
                },
                "required": ["values"]
            }
        },
        {
            "name": "arena_set_triggers",
            "description": "Arm transparent conditional order triggers evaluated deterministically on every live tick. Formula vars: close/c, open/o, high/h, low/l, volume/v, flow, hl2, hlc3, ohlc4, vwap, delta_15s, delta_1s, vol_15s_bps, vwap_diff_bps, fire_score, roe_pct, remaining_seconds, position_side, stacks. Funcs: ema(x,n), sma(x,n), rsi(x,n), stdev(x,n), highest(x,n), lowest(x,n), shift(x,n), abs(x), min(a,b), max(a,b), clamp(x,lo,hi). Ops: +, -, *, /, >, >=, <, <=, ==, !=, &&, ||, !.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean", "default": true, "description": "Whether the armed triggers are evaluated on live ticks."},
                    "actor": {"type": "string", "default": "EXTERNAL AI", "description": "Actor label recorded in trigger events (1-40 characters)."},
                    "note": {"type": "string", "description": "Short human-readable summary shown in the UI (at most 240 characters)."},
                    "long_when": {"type": "string", "description": "Formula expression that opens LONG when FLAT (at most 400 characters)."},
                    "short_when": {"type": "string", "description": "Formula expression that opens SHORT when FLAT (at most 400 characters)."},
                    "close_when": {"type": "string", "description": "Optional formula expression to CLOSE an open position (at most 400 characters)."},
                    "flip_when": {"type": "string", "description": "Optional formula expression to fire FLIP when in a position (at most 400 characters)."},
                    "overdrive_roe_pct": {"type": "number", "description": "ROE % threshold to fire OVERDRIVE (range 1-200, e.g. 7.0)."},
                    "lock_roe_pct": {"type": "number", "description": "ROE % threshold to arm LOCK (range 3-200, e.g. 18.0)."},
                    "aegis_roe_pct": {"type": "number", "description": "Negative ROE % threshold to deploy AEGIS (range -98 to -2, e.g. -15.0)."},
                    "tp_roe_pct": {"type": "number", "description": "Take-profit ROE % threshold (range 2-200, e.g. 40.0)."},
                    "sl_roe_pct": {"type": "number", "description": "Negative stop-loss ROE % threshold (range -100 to -2, e.g. -28.0)."},
                    "min_remaining_sec": {"type": "number", "default": 10.0, "description": "Minimum round time remaining in seconds before entries are allowed (range 0-59)."},
                    "cooldown_sec": {"type": "number", "default": 8.0, "description": "Cooldown in seconds after a trigger fires (range 0.5-60)."},
                    "auto_next_round": {"type": "boolean", "default": false, "description": "Automatically start the next round after settlement."},
                    "indicator_formulas": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                        "description": "Optional formula indicators auto-plotted live on the player's chart, at most 8 entries (e.g. {'ema8': 'ema(close, 8)'})."
                    }
                }
            }
        },
        {
            "name": "arena_get_triggers",
            "description": "Inspect currently armed conditional order triggers.",
            "inputSchema": {"type": "object", "properties": {}}
        },
        {
            "name": "arena_clear_triggers",
            "description": "Disarm and clear all conditional order triggers immediately.",
            "inputSchema": {
                "type": "object",
                "properties": {"actor": {"type": "string", "default": "EXTERNAL AI"}}
            }
        },
        {
            "name": "arena_tune_policy",
            "description": "Hot-reload tactical parameters for the System 1 millisecond MicroFM executor. Bumps policy_version immediately, broadcasts tuning rationale to the Web Execution Tape, and updates the live WebSocket runner within <250ms.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Target perpetual symbol for subsequent rounds (e.g. 'ETH-USDT', 'BTC-USDT', 'SOL-USDT')."},
                    "initial_margin": {"type": "integer", "enum": [1, 5, 10]},
                    "base_leverage": {"type": "integer", "enum": [50, 100, 200]},
                    "directional_bias": {"type": "string", "enum": ["BOTH", "LONG_ONLY", "SHORT_ONLY"]},
                    "microfm_threshold": {"type": "number", "description": "Minimum directional probability [0.50 - 0.95] required for S1 entry."},
                    "min_fire_score": {"type": "integer", "description": "Minimum 4-lamp Fire-Control confluence score (0-4)."},
                    "smc_zone_gate": {"type": "string", "enum": ["ANY", "DISCOUNT_PREMIUM", "OB_OR_FVG"], "description": "Require SMC Discount/Premium alignment or OB/FVG proximity."},
                    "max_vol_bps": {"type": "number", "description": "Maximum 15s volatility in bps allowed for new entries."},
                    "combo_max_stacks": {"type": "integer", "description": "Maximum pyramiding combo stacks per round (1-5)."},
                    "tp_roe_pct": {"type": "number", "description": "Take-profit ROE % threshold (e.g. 35.0 to 95.0)."},
                    "sl_roe_pct": {"type": "number", "description": "Stop-loss ROE % threshold (negative, e.g. -25.0 to -65.0)."},
                    "aegis_roe_pct": {"type": "number", "description": "ROE % drawdown trigger to deploy AEGIS // BUNKER."},
                    "lock_arm_roe_pct": {"type": "number", "description": "ROE % profit trigger to arm LOCK // RATCHET."},
                    "overdrive_on_bos": {"type": "boolean", "description": "Deploy OVERDRIVE when aligned internal BOS fires in profit."},
                    "flip_on_choch": {"type": "boolean", "description": "Deploy FLIP // PIVOT on opposite CHoCH + MicroFM reversal."},
                    "auto_next_round": {"type": "boolean"},
                    "actor": {"type": "string", "default": "S2 · GEMINI"},
                    "reason": {"type": "string", "description": "Concise strategic rationale shown in the live Execution Tape."}
                },
                "required": ["reason"]
            }
        },
        {
            "name": "arena_control",
            "description": "Switch operating mode or pause/resume agent execution.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paused": {"type": "boolean"},
                    "mode": {"type": "string", "enum": ["MANUAL", "DUAL", "LLM_DIRECT", "S1_AUTO"]},
                    "reason": {"type": "string", "default": "Remote MCP mode update"},
                    "actor": {"type": "string", "default": "EXTERNAL AI"}
                }
            }
        }
    ])
}

pub async fn get_mcp(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<McpQuery>,
) -> Response {
    let principal = match require_mcp_principal(&state, &headers, &query).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    Json(json!({
        "protocol": "mcp-streamable-http",
        "protocolVersion": MCP_PROTOCOL_VERSION,
        "serverInfo": {
            "name": MCP_SERVER_NAME,
            "title": "Sniped",
            "version": MCP_SERVER_VERSION,
            "websiteUrl": "https://sniped.proveuxs.com",
            "icons": [
                {
                    "src": "https://sniped.proveuxs.com/favicon.png",
                    "mimeType": "image/png",
                    "sizes": ["256x256"]
                },
                {
                    "src": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAYAAACqaXHeAAAQc0lEQVR42u2ba5BcxXXHf6f7zntmZ3bESkISliAQGTDSGkVgcMqJBCkbm6oYFBQq2CjYlcQW4KQsJ8aV2EAqDo8IfwEBKZcB+ZGHCGBXKbGdMiK2Y7BNwEK8ooABweq5aGZ2533ndnc+9OxoF620u3o4xkpXde3W7p07fU6f/p9z/ue0MHFowACk8/lBcXKVhZXi3OmI5ADh7TEczlUd8rISHnWKbzQqlWfeKiNvEUgDJpUqzlcx+zcOrhSRpHP+fW/PIYiAc67p4B/pqC80m6Wd45Ug44XP5PMrrJN/UCJznZfcdJ9Rb1MN2O7uaRHBOrfHWa5s1SrfH5NZxn5JZgu/pRTfRSSBcxEQHJc9kYk/ezbrJv48DiNCJMC5lrW8v1Wr/ADQAqh0emC2CzrbBBkAZ7pKOTYCK1DKS2uNw0QOY/zv1vpnlAKlBa1BB4LS3eetw9ljqgQDoh1uWKLYkkZjeF8AWBeEtylRA+4Y7byIF8haR7vpiNoec2IJRa6gyfVrMn2aRMoL2m466qOGatlQrRg63eeDhCKREpQSrHHHwjo0uEiJDNggvA1YI5lM/7ucdk93d12OBunHBA9blnbDomPCwsVJlrwnwzkXpDnt7CSzT4mTK2oSSUF3v8rgaLcc1ZJh3xshrzzf4tknGmz7cZ0d21uYjiORVsST6lgownWnESPnSqqvcIcS+bRzR2f6OhDaTUvYtMxeEGfFZXlWripw9vlpCskAASIcEQ6D8+jkxikO0AhBdzqg0op4/icNtjxU4bFHRtg3FBJPKRIphYmOSgtGRLR17kuSyuWfEVFL8KdtxmivlBekPmKYe2qc3//kAB+6usj8OXEMjiaWyDhwICKImgIELTjnQCDQQgqFRti5N+Rfv1rin+8ZZs+rIZm8RoQejszcO4hyzm6TdC5fQyRzpLveqBp0IKy+9iSu+Ys5nDwQp4Glbaz3n0pAvGDWeUUoLZMqwBovuBpTlOsCIZDQijSK3cMh99++l00b3sREjnROH7k1OFeXdF/BHanw1VLEGYMpPnfXKbznvTnqWNqRReuxAMQLpbQQFyGBQgENLB1cD2wcEENIo7BAG0voXO+zY+8yxpEIFBkUP/5RlVuue4OXtjbJFYMjVoKOJZI3HQnQ1coRl1xd5I4HT+PU05NUIgMCepwLiylFTmlEhKHXQ376/SqPfG0/2aJmwdwEobU4B2nRPLe1wdfv2ke1ZoilFLMKMTJKYwQi4xARtBasg4axnLooySVXFdm9s8PzP66TSB8ZfAUzFV4EauWIj39hLn9283yaGKrGEARdRDeOuFZktGbX/pBHugD2wn81GC0bnIl457I0ywazvXMfQ9j1asgDX9yF6IC+fs1Zv5HuAem8WXHqWELjrSsIhKoxxHPC7RtPZd6iOF/56z1kC3rGwdTMFKD8zl+/fj5r151M2USg/K47B8468jpguNzhvg17eOQr+9nzWghKSKUVuf6AegVicZmQXTj833QQkCkEhC3LE/9e5YnvjHLfLXu57OOzWH3tAAP9MUZNhChvDZGDqjV85uYFpPs0d35mJ9n+AGemrwE1kzNfK0d87Ma5rF13MqWo46O8LhIrgT4dsPnBEh89bzv3fH435X0RuWJANq9RelwkeJjpzz1k85pcMaC8L+Kez+/mo+dtZ/ODJfp0MOE7RUEp6rB23cl87Ma51MoROpBjq4AxwLtkTZFP3zSfctTpgZOxjoQSXBtuXLuDG1a/yr6hDn3FgCAmPaHGm2Umr+kPAgoJP/uDgExeH+QRTOQIYkJfMWDfUIcbVr/KjWt34NqQUIKxrodJ5ajDp2+azyVrilRL01fClF5AKWg1LIvOTPLAj36deEqIxGvfWEdKKUb2G9atfoWnt1TJ9cewbvIYXpTQbhh+949mcebZaZpdJ55Sihefb/CtL+8nkdY46ybPKUSoljucuzLHHZtOIz9L07QWrTw4Bg7CpuMP3/s/vPZii2RaTRknTKkAEei0Hff+4HSWL88yaoxHY+t3YbRkuPaDL/PCTxr0zQqIOm5KIG1U7UFCihLSOTUlgAUxYXR/xFnnp9nwb6fTV9S0rUMpD8B9WvPkkzU+8b6XiSVkyvepqUy/PmJY/amTuGB5jpHI9ABPO4jajnVXvDJt4cfMO9M93+NnJq+nhd5Rx9E3K+CFnzRYd8UrRG2Hdv69WgsjkeGC5TlWf+ok6iNmyqOgDrdTYcsyd1Gca26YQ83aCT4+ozW3rRvi6S3VaQvfi0PN5OA37cS+q4Snt1S5bd0QGa2xXYvSWqhZyzU3zGHuojhhyx4UdU5LAUoL7YZl9fUDzOuP07b+RcZ4V7f5myUe3vAmuWJsRsIfM3aj48gVYzy84U02f7NEXgcY40GxbS3z+uOsvn6AdsP2+IVpY4BIV8tFzTe2vpP+YkDU9dzaCfWq4SPLtjO8q0M8IUeakBz1UArCtmNgXoyvP7WYTE5jxHUDHKFcirhq8L8ZLRmC2OR4oA63+ytWFVgwK07Y3X1rHFml2HTPMDt/3p4Wyh5Xws9CMq3Y+fM2m+4ZJqs8XyACobUsmBVnxarCYa1gUgU469Ax4aIrCkTOJy3OQTxQ7CqHPHzvfhLpo87Jjw3HFXmy5OF797OrHBIPvCcRIHKOi64ooGMyqWudVAEi0Go4Fi5OcvbyNE3x2rPGkUGx5eEKe3eExJPqeBKYM8hoIZ5U7N0RsuXhChlUL4tsiuXs5WkWLk7SarhJwVBNZv5RaFlyYYb+eODJjK6fDnE89tAISssvhfDjlaC08NhDI4Q4pEvCRsbRHw9YcmGGKJz8GBzSC5xzQbqXqTjng57Xd7Z54ckGiZQ6pElNN6sc7591IId1VVMqwDoSKcULTzZ4fWfbh+buQD2nJ8t0joA1jlhCcdq7kkRdbVrrSKB46WdNahVDPCm9jExmSKKJ8h6mWoqwBqyBaiki6rgjepdfgxBPCrWK4aWfNUmgsNavPcJx2ruSxBJq0lgjeOvOmAhy/ZrZC+JeAV06SwPPPF7HRBHVEcFG3jSCuKeup3MklPIUeGEgYM0ts1n221kAnvqPGhv/bh+V4YhEanpuVQTaDUcUGhBBBYKNIp55vM4HL+33HKTyROzsBXFy/ZpG1aKDiXzBQXyAMY5cv+fuTdeGlBbqWC5eXeDs89K9LC+rNY9+p8I3/34/qZw+bDQnAp3QURjQ3P29X2Pp4gw1vKTLlmQ5//051l788mF99nicalYNH/6TWVz0gQI140PeqOM4eZEnT8bOu+GAPNXKwaHxQRZgI+eLFnHBjmNvOzjOGcxw7mDWk+o4igTsGg55KHpzyjOstNAeMay5fR5LF2fY0w4JYt7ma52IpYszrLlhDuuvGyI+BcfnLdVx5rI0l15apESERpDuOlscCH8tkIgLmT6NjRySlMNbgHP4ooUIHXfAdQjQtJZG99MmcujAp8rTCloiRzKrWLYiS81agphCqbEMT1GzlmUrsiSzyh+vaYxWwzJiIkajA/m/iPTeOyZPIEIiOYNI8EQakwZC7ZbDuImBg+sSF3kd0KcD+hIBeR2QTE9PhyoQWjXLU4/VyCpF1LFY68PZqGPJKsVTj9Vo1SxqmmxOMt1dT8KvKa8DUkpN4BtFwDhfepvsmAYHBRSBUB81tENHMiGM4VpMhGe31tn9WjgBBF98qoEOpvYC1viQdeOtezn/4twEEMwmAp7ZXmfjrXtJpNWUqbFzPnZ48akGmwdKB4HgWYNpOt0FaYFW6IuvapJ1HoQBWouv0pYNmbkxX8czjkyg+d6mCl+9ZRcqFpvgBpOZ6S06Fhcqw4a1F/+cNX8+mRs003KD1jiSGcW3vlzioQ1vHnCDnQ5Xf24eywezlEzkS+4I1XJEtWx6fMZhLUAHUC0b9g2FLJgbp93NLAyw9MIMOgjI5hXG10EOyf8dKnuLp4TRUsT6Px0imfFEaKtufPU3Nf3U2jlIpIVUJvAtIBpqlYClF2Z6vS9jALhvKKRa9gHcWy1g0lyg07a88lzLV2mtQymhjeWMd6fIFjRhy+Gsw5iZNzA463m9XDFAaVAacl0G+Uje5dfgCFuObEFzxrtTtLEo5dceILzyXItOe4a5wLNPNHr+z7MsjnfMT3DW8jTtpu0lHEeavIz38yY6upq/KF+aP2t5mnfMT9Du0uVjxceeLNPNBYK4YtvjdcphRNDVmrOOOMKKVfke6fDLMsbImhWr8sQ5kPsHWiiHEdserxPEJ8cpNdnuJNPCju0tnn+yQcodyK/rWFZeXmDOwqnJxl+k8GHLMmdhnJWXF3phsDWOlFM8/2SDHdtbJNMzCIRECabjePTBCoH4Op4IhJEnGy//xCzfAhP832tAB56+u/wTs5jXHyeM/MY4PAA++mAF03GHPLL/T4oejmYaHuqweWOJrKge5dxxloF8jOvXzyM8SjA8avNXQti0XL9+HgP5GB13gLrPimLzxhLDQ53D0ndqqsht053D7CqHJJQ6UH0xEZd+uMjl155EtdQhiP3ilRDEhGqpw+XXnsSlHy4yYqJe1SqhPHm76c7hKSNLNRXZuOe1kPtv3UtWeSvwpifUjeGzdyzg3JU5RvdHM1KC0oIOJs7DFS8OVR88d2WOz96xgLoxvWZM06Xu7791L3tem5q8PeGLoyd8eXzKJqnxR2H3zg4fuqxI21ifgCghtI5MRnPJlUXK+w1bf1hDEOKJg3dTKaFVt1x3+zz+4IoB3nleisHzMrx3eR+dtGPzfSXPOLuJFhMEQth0NGuGVZ8c4G+/toh0TtHqCu8cYBxZHfD5P97BT79bJZMPsOYI+IBDVV9yxYBvbyzxpZt20h/Eel0fWokPPRNw890LuXXTqcxeEGO0y/SOne/xQVN9xFCOIiptP8tRRH3ETBB6DCeijmO0FDF7QYxbN53KzXcvRBI+NB8T3hpHfxDjSzft5NsbSzNqm5t2k5SJHNn+gPtu3kMmp3tNUk75Y2IdjNqIS68ocv7FOTZtGD6oSSoWewv4dbWi9UQw7HQczaoB65i7KD5pk9TYd2KhGMS4+47d3HfzHrL9M+sZnFGXmLM+47rzMztpjJpem1zHOM/Pd11ktl9z/V/NY9UnT+r1+fo2uQhnIjqhm9CRLXjG2EQR1TL09WsGfzN3UJvcmKsbQ/uYFlJas/7GoV6b3EwLNjPuFBU50C53ydVF/vKuU+jLaUa73SO9DlHr+wXTKEIcb7ze5qWtTZ79aZ2Vv1dgyWCGRveQppVm29Y6W/6lwjnnZThjMMUp70gQR2h0+wOVmtgx2hdoRquGL173Bt/+asm3x9mZZ5UnfKuspHP5KiLZI1XC27xZuiapXH6riFp6YrbLu62S6iusVyLrTtALE+tP6CszyqpBAUj15R9QotYcv0tT3k6nf2nKP38cLk0BRCISWOceaI5WrjlRr83tVaaztF6vD4+/OPm+7sXJ5K/+xUn5nVat/J/dcoKvK0Rh6zUVJH4kwgeUSN8BjfWCtWM6nJs4j9Ow3alEROHcLmu5rFWr/HBs4/U4YNCm0341ptL/JMoVgcUiEueXigCfub2JiAKaDr4mUXhls159jkkuT/e82dg/0oXCUrF85Ffg+vz3MHyjXq9se6uMAP8LTcMV66oN4FgAAAAASUVORK5CYII=",
                    "mimeType": "image/png",
                    "sizes": ["64x64"]
                }
            ]
        },
        "authenticated_user_id": principal.user_id,
        "tools": [
            "arena_observe",
            "arena_get_digest",
            "arena_act",
            "arena_push_indicators",
            "arena_set_triggers",
            "arena_get_triggers",
            "arena_clear_triggers",
            "arena_control",
            "arena_tune_policy"
        ],
    }))
    .into_response()
}

pub async fn post_mcp(
    State(state): State<AppState>,
    headers: HeaderMap,
    Query(query): Query<McpQuery>,
    body: Bytes,
) -> Response {
    let principal = match require_mcp_principal(&state, &headers, &query).await {
        Ok(principal) => principal,
        Err(response) => return response,
    };
    let parsed: Result<Value, _> = serde_json::from_slice(&body);
    let Ok(value) = parsed else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": "Invalid JSON"}})),
        )
            .into_response();
    };
    let Some(object) = value.as_object() else {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32600, "message": "Invalid Request"}})),
        )
            .into_response();
    };
    let method = object
        .get("method")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let msg_id = object.get("id").cloned();
    let Some(msg_id) = msg_id.filter(|value| !value.is_null()) else {
        return (StatusCode::ACCEPTED, Json(json!({"ok": true}))).into_response();
    };
    let params = object
        .get("params")
        .cloned()
        .unwrap_or_else(|| json!({}));
    match method.as_str() {
        "initialize" => {
            let client_proto = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or(MCP_PROTOCOL_VERSION);
            Json(json!({
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
            "name": MCP_SERVER_NAME,
            "title": "Sniped",
            "version": MCP_SERVER_VERSION,
            "websiteUrl": "https://sniped.proveuxs.com",
            "icons": [
                {
                    "src": "https://sniped.proveuxs.com/favicon.png",
                    "mimeType": "image/png",
                    "sizes": ["256x256"]
                },
                {
                    "src": "data:image/png;base64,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",
                    "mimeType": "image/png",
                    "sizes": ["64x64"]
                }
            ]
        },
                },
            }))
            .into_response()
        }
        "ping" => Json(json!({"jsonrpc": "2.0", "id": msg_id, "result": {}})).into_response(),
        "tools/list" => Json(json!({
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {"tools": mcp_tools()},
        }))
        .into_response(),
        "tools/call" => {
            let tool_name = params
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let tool_args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| json!({}));
            match dispatch_mcp_tool(&state, principal.user_id, &tool_name, &tool_args) {
                Ok(output) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": serde_json::to_string_pretty(&output).unwrap_or_else(|_| "{}".to_string())}],
                        "isError": false,
                    },
                }))
                .into_response(),
                Err(message) => Json(json!({
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": format!("ERROR: {message}")}],
                        "isError": true,
                    },
                }))
                .into_response(),
            }
        }
        other => Json(json!({
            "jsonrpc": "2.0",
            "id": msg_id,
            "error": {"code": -32601, "message": format!("Method not found: {other}")},
        }))
        .into_response(),
    }
}

fn dispatch_mcp_tool(
    state: &AppState,
    user_id: Uuid,
    name: &str,
    args: &Value,
) -> Result<Value, String> {
    let object = args.as_object().cloned().unwrap_or_default();
    match name {
        "arena_observe" => {
            let bars_limit = object
                .get("bars_limit")
                .and_then(Value::as_i64)
                .unwrap_or(45)
                .clamp(1, 300) as usize;
            let auto_start = object
                .get("auto_start")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let symbol = object
                .get("symbol")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let mut out =
                build_observation_value(state, user_id, symbol, None, auto_start, bars_limit);
            if let Some(map) = out.as_object_mut() {
                map.insert(
                    "triggers".to_string(),
                    serde_json::to_value(state.arena.get_triggers(user_id))
                        .map_err(|error| error.to_string())?,
                );
            }
            Ok(out)
        }
        "arena_get_digest" => {
            let recent_limit = object
                .get("recent_limit")
                .and_then(Value::as_i64)
                .unwrap_or(12)
                .clamp(1, 30) as usize;
            let symbol = object
                .get("symbol")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty());
            let snapshot = state
                .arena
                .get_active_round_for_symbol(user_id, symbol, false);
            let features = snapshot
                .as_ref()
                .map(compute_arena_features)
                .and_then(|features| serde_json::to_value(features).ok());
            let recent = state
                .arena
                .get_recent_attributions_for_symbol(user_id, symbol, recent_limit);
            Ok(json!({
                "server_time": sniped_auth::now_iso(),
                "policy": state.arena.get_policy(user_id),
                "triggers": state.arena.get_triggers(user_id),
                "stats": state.arena.get_stats(user_id),
                "active_round_status": snapshot.as_ref().map(|r| r.status.as_str()).unwrap_or("NONE"),
                "active_round_number": snapshot.as_ref().map(|r| r.round_number),
                "features": features,
                "attribution_summary": summarize_attributions(&recent),
                "recent_rounds": recent,
            }))
        }
        "arena_act" => {
            let mut payload_obj = object.clone();
            payload_obj
                .entry("actor".to_string())
                .or_insert_with(|| json!("EXTERNAL AI"));
            let payload = parse_agent_act_payload(&Value::Object(payload_obj))?;
            let action = payload.action.clone();
            let target_symbol = payload.symbol.clone();
            let snapshot = execute_agent_command(state, user_id, &payload)
                .map_err(|_| "agent action failed".to_string())?;
            let observation = build_observation_value(
                state,
                user_id,
                target_symbol.as_deref(),
                Some(snapshot),
                false,
                15,
            );
            Ok(json!({
                "accepted": true,
                "applied_action": action,
                "observation": observation,
            }))
        }
        "arena_push_indicators" => {
            let actor = object
                .get("actor")
                .and_then(Value::as_str)
                .unwrap_or("EXTERNAL AI");
            let values = object
                .get("values")
                .and_then(Value::as_object)
                .ok_or_else(|| "values must be an object".to_string())?;
            let mut parsed = Vec::new();
            for (key, value) in values {
                let number = value
                    .as_f64()
                    .ok_or_else(|| format!("indicator value for {key} must be numeric"))?;
                parsed.push((key.clone(), number));
            }
            let meta = object.get("meta");
            let series = state.arena.publish_agent_indicators(
                user_id,
                &parsed,
                actor,
                meta,
                None,
            );
            Ok(json!({
                "accepted": true,
                "count": series.len(),
                "series": series,
            }))
        }
        "arena_set_triggers" => {
            let allowed = [
                "enabled",
                "actor",
                "note",
                "long_when",
                "short_when",
                "close_when",
                "flip_when",
                "overdrive_roe_pct",
                "lock_roe_pct",
                "aegis_roe_pct",
                "tp_roe_pct",
                "sl_roe_pct",
                "min_remaining_sec",
                "cooldown_sec",
                "auto_next_round",
                "indicator_formulas",
            ];
            let mut clean = Map::new();
            for key in allowed {
                if let Some(value) = object.get(key) {
                    if !value.is_null() {
                        clean.insert(key.to_string(), value.clone());
                    }
                }
            }
            if !clean.contains_key("enabled") {
                clean.insert("enabled".to_string(), json!(true));
            }
            let triggers: ArenaConditionalTriggers =
                serde_json::from_value(Value::Object(clean))
                    .map_err(|error| error.to_string())?;
            let stored = state
                .arena
                .set_triggers(user_id, triggers)
                .map_err(|error| error.to_string())?;
            Ok(serde_json::to_value(stored).map_err(|error| error.to_string())?)
        }
        "arena_get_triggers" => Ok(serde_json::to_value(state.arena.get_triggers(user_id))
            .map_err(|error| error.to_string())?),
        "arena_clear_triggers" => {
            let actor = object
                .get("actor")
                .and_then(Value::as_str)
                .unwrap_or("EXTERNAL AI");
            Ok(serde_json::to_value(state.arena.clear_triggers(user_id, actor))
                .map_err(|error| error.to_string())?)
        }
        "arena_tune_policy" => {
            let mut object = object;
            let actor = match object.remove("actor") {
                None | Some(Value::Null) => "S2 · GEMINI".to_string(),
                Some(Value::String(text)) => text,
                Some(_) => return Err("actor must be a string".to_string()),
            };
            if actor.is_empty() || actor.chars().count() > 40 {
                return Err("actor must be between 1 and 40 characters".to_string());
            }
            let reason = match object.remove("reason") {
                None | Some(Value::Null) => None,
                Some(Value::String(text)) => {
                    if text.chars().count() > 200 {
                        return Err("reason must be at most 200 characters".to_string());
                    }
                    Some(text)
                }
                Some(_) => return Err("reason must be a string".to_string()),
            };
            let patch = policy_patch_from_value(&Value::Object(object))?;
            let updated = state
                .arena
                .update_policy(user_id, patch, &actor, reason.as_deref())
                .map_err(|error| error.to_string())?;
            Ok(serde_json::to_value(updated).map_err(|error| error.to_string())?)
        }
        "arena_control" => {
            let mut patch = ArenaPolicyPatch::default();
            if let Some(paused) = object.get("paused").and_then(Value::as_bool) {
                patch.paused = Some(paused);
            }
            if let Some(mode) = object.get("mode").and_then(Value::as_str) {
                let mode = ArenaAgentMode::parse(mode)?;
                patch.mode = Some(mode);
            }
            let actor = object
                .get("actor")
                .and_then(Value::as_str)
                .unwrap_or("EXTERNAL AI");
            let reason = object
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("Remote MCP mode update");
            let updated = state
                .arena
                .update_policy(user_id, patch, actor, Some(reason))
                .map_err(|error| error.to_string())?;
            Ok(serde_json::to_value(updated).map_err(|error| error.to_string())?)
        }
        other => Err(format!("Unknown MCP tool: {other}")),
    }
}
