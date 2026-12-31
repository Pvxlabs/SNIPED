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
        "LONG"
            | "SHORT"
            | "CLOSE"
            | "EXTEND"
            | "OVERDRIVE"
            | "AEGIS"
            | "FLIP"
            | "LOCK"
            | "NEXT_ROUND"
            | "HOLD"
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
            "description": "Execute an immediate action: LONG, SHORT, CLOSE, EXTEND (legacy backward-compatible no-op; 60s forced close removed, 3600s safety cap), OVERDRIVE (real PYRAMID +50% BBO add), AEGIS (real TRIM 50% BBO close), FLIP (real 1.0x BBO reverse), LOCK (real trailing profit), NEXT_ROUND or HOLD.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["LONG", "SHORT", "CLOSE", "EXTEND", "OVERDRIVE", "AEGIS", "FLIP", "LOCK", "NEXT_ROUND", "HOLD"]},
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
                    "src": "data:image/png;base64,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",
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
