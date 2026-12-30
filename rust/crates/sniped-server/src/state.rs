//! Shared Axum state, auth extraction and response helpers.

use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use sniped_arena::{ArenaEngine, MarketEngineAdapter};
use sniped_auth::{AuthError, AuthService, AuthSettings, Principal};
use sniped_market::MarketEngine;
use std::sync::Arc;
use axum::Router;
use tower_http::cors::{AllowOrigin, CorsLayer};

const DEFAULT_CORS_ORIGINS: &str = "http://localhost:5173,http://127.0.0.1:5173";

#[derive(Clone)]
pub struct AppState {
    pub market: MarketEngine,
    pub arena: ArenaEngine,
    pub auth: AuthService,
}

impl AppState {
    pub fn new(market: MarketEngine, arena: ArenaEngine, auth: AuthService) -> Self {
        Self {
            market,
            arena,
            auth,
        }
    }

    pub fn from_market(market: MarketEngine) -> Self {
        let settings = AuthSettings::from_env()
            .unwrap_or_else(|_| AuthSettings::new("sniped-local-development-secret-32chars").expect("fixed secret"));
        let adapter = Arc::new(MarketEngineAdapter::new(market.clone()));
        let arena = ArenaEngine::new(adapter);
        Self::new(market, arena, AuthService::memory(settings))
    }

    pub fn with_auth(market: MarketEngine, auth: AuthService) -> Self {
        let adapter = Arc::new(MarketEngineAdapter::new(market.clone()));
        let arena = ArenaEngine::new(adapter);
        Self::new(market, arena, auth)
    }

    pub fn with_settings(market: MarketEngine, settings: AuthSettings) -> Self {
        Self::with_auth(market, AuthService::memory(settings))
    }
}

pub fn cors_layer() -> CorsLayer {
    let raw = sniped_auth::env_or_dotenv("CORS_ALLOWED_ORIGINS")
        .unwrap_or_else(|| DEFAULT_CORS_ORIGINS.to_string());
    let origins: Vec<HeaderValue> = raw
        .split(',')
        .map(str::trim)
        .filter(|origin| !origin.is_empty())
        .filter_map(|origin| HeaderValue::from_str(origin).ok())
        .collect();
    let mut layer = CorsLayer::new()
        .allow_credentials(true)
        .allow_methods([
            axum::http::Method::GET,
            axum::http::Method::POST,
            axum::http::Method::PATCH,
            axum::http::Method::PUT,
            axum::http::Method::DELETE,
            axum::http::Method::OPTIONS,
        ])
        .allow_headers([
            header::AUTHORIZATION,
            header::CONTENT_TYPE,
            header::HeaderName::from_static("x-api-key"),
            header::HeaderName::from_static("x-request-id"),
        ])
        .expose_headers([header::HeaderName::from_static("x-request-id")]);
    if origins.is_empty() {
        layer = layer.allow_origin(AllowOrigin::any());
    } else {
        layer = layer.allow_origin(AllowOrigin::list(origins));
    }
    layer
}

/// Assemble all routes, CORS and shared state into a ready Axum router.
pub fn build_router(state: AppState) -> Router {
    let routes = crate::build_routes(Router::new());
    routes.layer(cors_layer()).with_state(state)
}

pub fn json_error(status: StatusCode, detail: impl Into<String>) -> Response {
    (status, Json(json!({"detail": detail.into()}))).into_response()
}

pub fn authentication_required() -> Response {
    (
        StatusCode::UNAUTHORIZED,
        [(header::WWW_AUTHENTICATE, "Bearer")],
        Json(json!({"detail": "Authentication is required."})),
    )
        .into_response()
}

pub fn validation_error(message: impl Into<String>) -> Response {
    let message = message.into();
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({
            "detail": [{
                "type": "value_error",
                "loc": ["body"],
                "msg": message,
            }]
        })),
    )
        .into_response()
}

pub fn map_auth_error(error: AuthError) -> Response {
    match error {
        AuthError::InvalidCredentials => {
            json_error(StatusCode::UNAUTHORIZED, "Invalid email or password.")
        }
        AuthError::AuthenticationRequired | AuthError::InvalidSession => authentication_required(),
        AuthError::IdentityExists => json_error(
            StatusCode::CONFLICT,
            "Email or username is already registered.",
        ),
        AuthError::ProfileNotFound => json_error(
            StatusCode::NOT_FOUND,
            "Player profile does not exist.",
        ),
        AuthError::Validation(message) => validation_error(message),
        AuthError::Internal(message) => {
            tracing::error!("auth internal error: {message}");
            json_error(StatusCode::INTERNAL_SERVER_ERROR, "Internal Server Error")
        }
    }
}

pub fn extract_bearer_token(headers: &HeaderMap) -> Result<String, Response> {
    let Some(value) = headers.get(header::AUTHORIZATION) else {
        return Err(authentication_required());
    };
    let Ok(text) = value.to_str() else {
        return Err(authentication_required());
    };
    let Some((scheme, token)) = text.split_once(' ') else {
        return Err(authentication_required());
    };
    if !scheme.eq_ignore_ascii_case("bearer") || token.is_empty() || token.contains(' ') {
        return Err(authentication_required());
    }
    Ok(token.to_string())
}

pub async fn require_principal(
    state: &AppState,
    headers: &HeaderMap,
    allow_agent_key: bool,
) -> Result<Principal, Response> {
    let token = extract_bearer_token(headers)?;
    state
        .auth
        .authenticate_or_agent_key(&token, allow_agent_key)
        .await
        .map_err(|_| authentication_required())
}

pub async fn optional_principal(
    state: &AppState,
    headers: &HeaderMap,
    allow_agent_key: bool,
) -> Result<Option<Principal>, Response> {
    let Some(raw) = headers.get(header::AUTHORIZATION) else {
        return Ok(None);
    };
    if let Ok(text) = raw.to_str() {
        if text.trim().is_empty() {
            return Ok(None);
        }
    }
    require_principal(state, headers, allow_agent_key)
        .await
        .map(Some)
}

pub fn parse_bool_query(raw: Option<&str>, default: bool) -> Result<bool, String> {
    match raw.map(|value| value.trim().to_ascii_lowercase()) {
        None => Ok(default),
        Some(value) if matches!(value.as_str(), "true" | "1" | "yes" | "on" | "t") => Ok(true),
        Some(value) if matches!(value.as_str(), "false" | "0" | "no" | "off" | "f") => Ok(false),
        Some(value) => Err(format!("Invalid boolean query value: {value}")),
    }
}

pub fn parse_required_uuid(raw: &str, field: &str) -> Result<uuid::Uuid, Response> {
    uuid::Uuid::parse_str(raw.trim())
        .map_err(|_| validation_error(format!("{field} must be a valid UUID")))
}

pub fn parse_json_body<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Response> {
    serde_json::from_slice(body).map_err(|error| {
        let loc = error
            .line()
            .max(1)
            .to_string();
        (
            StatusCode::UNPROCESSABLE_ENTITY,
            Json(json!({
                "detail": [{
                    "type": "json_invalid",
                    "loc": ["body", loc],
                    "msg": error.to_string(),
                }]
            })),
        )
            .into_response()
    })
}

#[derive(serde::Serialize)]
struct CompactRoundSummaryBorrow<'a> {
    round_id: uuid::Uuid,
    round_number: u32,
    symbol: &'a str,
    status: sniped_arena::ArenaRoundStatus,
    end_reason: Option<sniped_arena::ArenaEndReason>,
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
    fee_group: &'a str,
    taker_fee_rate: f64,
    fees_paid: f64,
    trade_count: u32,
    position_side: sniped_arena::ArenaPositionSide,
    position_stacks: usize,
    entry_price: Option<f64>,
    liquidation_price: Option<f64>,
    target_price: Option<f64>,
    mark_price: f64,
    flow: f64,
    market_dimensions: &'a sniped_arena::ArenaMarketDimensions,
    trailing_lock_armed: bool,
    trailing_peak_pnl: Option<f64>,
    skills: &'a [sniped_arena::ArenaSkillSnapshot],
    events: &'a [sniped_arena::ArenaEventItem],
    stats: &'a sniped_arena::ArenaPlayerStats,
    agent_indicators: &'a [sniped_arena::ArenaAgentIndicatorSeries],
}

pub fn compact_round_summary(snapshot: &sniped_arena::ArenaRoundSnapshot) -> Value {
    let events_cap = snapshot.events.len().min(8);
    let view = CompactRoundSummaryBorrow {
        round_id: snapshot.round_id,
        round_number: snapshot.round_number,
        symbol: &snapshot.symbol,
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
        fee_group: &snapshot.fee_group,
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
        market_dimensions: &snapshot.market_dimensions,
        trailing_lock_armed: snapshot.trailing_lock_armed,
        trailing_peak_pnl: snapshot.trailing_peak_pnl,
        skills: &snapshot.skills,
        events: &snapshot.events[..events_cap],
        stats: &snapshot.stats,
        agent_indicators: &snapshot.agent_indicators,
    };
    serde_json::to_value(view).unwrap_or_else(|_| json!({}))
}
