use std::sync::Arc;

use axum::body::{to_bytes, Body};
use axum::http::{HeaderMap, Method, Request, StatusCode};
use axum::Router;
use serde_json::{json, Value};
use sniped_arena::{ArenaEngine, ManualArenaClock, MarketEngineAdapter};
use sniped_auth::{AuthService, AuthSettings};
use sniped_core::MarketConfig;
use sniped_market::{ManualClock, MarketEngine};
use sniped_server::{build_router, AppState};
use tower::ServiceExt;

fn test_settings() -> AuthSettings {
    AuthSettings::new("test-signing-secret-for-authentication-integration").unwrap()
}

fn test_state(now_ms: i64) -> (AppState, Arc<ManualClock>, Arc<ManualArenaClock>) {
    let clock = Arc::new(ManualClock::new(now_ms));
    let market = MarketEngine::with_clock(MarketConfig::offline_for_tests(), clock.clone());
    let adapter = Arc::new(MarketEngineAdapter::new(market.clone()));
    let arena_clock = Arc::new(ManualArenaClock::new(now_ms as f64 / 1000.0));
    let arena = ArenaEngine::with_clock(arena_clock.clone(), adapter);
    let auth = AuthService::memory(test_settings());
    let state = AppState::new(market, arena, auth);
    (state, clock, arena_clock)
}

async fn request_full(
    app: &Router,
    method: Method,
    uri: &str,
    token: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, HeaderMap, Value) {
    let mut builder = Request::builder().method(method).uri(uri);
    if let Some(token) = token {
        builder = builder.header("authorization", format!("Bearer {token}"));
    }
    let request = match body {
        Some(value) => builder
            .header("content-type", "application/json")
            .body(Body::from(value.to_string()))
            .unwrap(),
        None => builder.body(Body::empty()).unwrap(),
    };
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
    let json = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or(Value::Null)
    };
    (status, headers, json)
}

async fn register_and_login(app: &Router) -> (String, String) {
    let (status, _, body) = request_full(
        app,
        Method::POST,
        "/auth/register",
        None,
        Some(json!({
            "email": "pilot@example.com",
            "username": "Pilot_User",
            "password": "SecurePilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED, "registration failed: {body}");
    let user_id = body["user_id"].as_str().unwrap().to_string();
    let (status, _, login) = request_full(
        app,
        Method::POST,
        "/auth/login",
        None,
        Some(json!({
            "email": "pilot@example.com",
            "password": "SecurePilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "login failed: {login}");
    let token = login["access_token"].as_str().unwrap().to_string();
    (user_id, token)
}

fn feed_eth_ticks(engine: &MarketEngine) {
    engine.ingest_text(
        &json!({
            "arg": {"channel": "trade", "instId": "ETHUSDT"},
            "data": [{"price": "100.0", "size": "2", "side": "buy", "ts": "1000000"}]
        })
        .to_string(),
    );
    engine.ingest_text(
        &json!({
            "arg": {"channel": "trade", "instId": "ETHUSDT"},
            "data": [{"price": "102.0", "size": "2", "side": "sell", "ts": "1002000"}]
        })
        .to_string(),
    );
    engine.ingest_text(
        &json!({
            "arg": {"channel": "ticker", "instId": "ETHUSDT"},
            "data": [{
                "instId": "ETHUSDT",
                "lastPr": "102.5",
                "bidPr": "102.4",
                "askPr": "102.6",
                "bidSz": "5",
                "askSz": "7",
                "baseVolume": "1000",
                "ts": "1003500"
            }]
        })
        .to_string(),
    );
}

#[tokio::test]
async fn auth_routes_match_python_contract() {
    let (state, _clock, _arena_clock) = test_state(1_000_000);
    let app = build_router(state);

    let (status, _, body) = request_full(&app, Method::GET, "/health", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, json!({"status": "ok", "engine": "rust"}));

    let preflight = app
        .clone()
        .oneshot(
            Request::builder()
                .method(Method::OPTIONS)
                .uri("/auth/login")
                .header("origin", "http://localhost:5173")
                .header("access-control-request-method", "POST")
                .header(
                    "access-control-request-headers",
                    "authorization,content-type",
                )
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert!(preflight.status().is_success());
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-origin")
            .unwrap(),
        "http://localhost:5173"
    );
    assert_eq!(
        preflight
            .headers()
            .get("access-control-allow-credentials")
            .unwrap(),
        "true"
    );

    let (status, headers, body) = request_full(&app, Method::GET, "/auth/me", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(headers.get("www-authenticate").unwrap(), "Bearer");
    assert_eq!(body, json!({"detail": "Authentication is required."}));

    let (status, _, body) = request_full(
        &app,
        Method::POST,
        "/auth/register",
        None,
        Some(json!({
            "email": "pilot@example.com",
            "username": "pilot_user",
            "password": "short1",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(body["detail"].is_array());

    let (status, _, created) = request_full(
        &app,
        Method::POST,
        "/auth/register",
        None,
        Some(json!({
            "email": "Pilot@Example.com",
            "username": "Pilot_User",
            "password": "SecurePilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(created["username"], "pilot_user");
    assert!(created["user_id"].is_string());
    assert!(created["created_at"].is_string());

    let (status, _, duplicate) = request_full(
        &app,
        Method::POST,
        "/auth/register",
        None,
        Some(json!({
            "email": "pilot@example.com",
            "username": "pilot_user",
            "password": "SecurePilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        duplicate,
        json!({"detail": "Email or username is already registered."})
    );

    let (status, _, wrong) = request_full(
        &app,
        Method::POST,
        "/auth/login",
        None,
        Some(json!({
            "email": "pilot@example.com",
            "password": "IncorrectPilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
    assert_eq!(wrong, json!({"detail": "Invalid email or password."}));

    let (status, _, tokens) = request_full(
        &app,
        Method::POST,
        "/auth/login",
        None,
        Some(json!({
            "email": "PILOT@example.com",
            "password": "SecurePilot123",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tokens["expires_in"], 900);
    let access = tokens["access_token"].as_str().unwrap().to_string();
    let refresh = tokens["refresh_token"].as_str().unwrap().to_string();

    let (status, _, me) = request_full(&app, Method::GET, "/auth/me", Some(&access), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(me["user_id"], created["user_id"]);

    for path in ["/api/v1/user/profile", "/auth/profile"] {
        let (status, _, profile) = request_full(&app, Method::GET, path, Some(&access), None).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            profile,
            json!({
                "username": "pilot_user",
                "display_name": "pilot_user",
                "avatar": null,
                "level": 1,
                "xp": 0,
                "ranking": null,
                "achievements": [],
                "statistics": {},
            })
        );
    }

    let (status, _, updated) = request_full(
        &app,
        Method::PATCH,
        "/api/v1/user/profile",
        Some(&access),
        Some(json!({
            "display_name": "Chart Pilot",
            "avatar_url": "https://cdn.example.com/avatars/pilot.png",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(updated["display_name"], "Chart Pilot");
    assert_eq!(
        updated["avatar"],
        "https://cdn.example.com/avatars/pilot.png"
    );

    let (status, _, _rejected) = request_full(
        &app,
        Method::PATCH,
        "/api/v1/user/profile",
        Some(&access),
        Some(json!({"level": 99, "xp": 12345})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, _, rotated) = request_full(
        &app,
        Method::POST,
        "/auth/refresh",
        None,
        Some(json!({"refresh_token": refresh})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_ne!(rotated["access_token"], tokens["access_token"]);
    assert_ne!(rotated["refresh_token"], tokens["refresh_token"]);
    let rotated_access = rotated["access_token"].as_str().unwrap().to_string();

    let (status, _, _) = request_full(&app, Method::GET, "/auth/me", Some(&access), None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _, _) = request_full(
        &app,
        Method::POST,
        "/auth/logout",
        Some(&rotated_access),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NO_CONTENT);
    let (status, _, _) =
        request_full(&app, Method::GET, "/auth/me", Some(&rotated_access), None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn arena_http_routes_match_python_contract() {
    let (state, clock, arena_clock) = test_state(1_003_500);
    feed_eth_ticks(&state.market);
    let app = build_router(state);
    let (_user_id, token) = register_and_login(&app).await;

    // Public candles feed remains unauthenticated and matches the M1 contract.
    let (status, _, _) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/candles?symbol=ETH-USDT&timeframe=1s&limit=4",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, candles) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/candles?symbol=ETH-USDT&timeframe=1s&limit=4",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(candles["symbol"], "ETH-USDT");
    assert_eq!(candles["tf"], "1s");
    let candle_list = candles["candles"].as_array().unwrap();
    assert_eq!(candle_list.len(), 4);
    let expected_candle_keys: Vec<&str> = vec![
        "open",
        "high",
        "low",
        "close",
        "volume",
        "flow",
        "timestamp",
        "ts_ns",
        "bid",
        "ask",
        "bid_qty",
        "ask_qty",
    ];
    for candle in candle_list {
        let object = candle.as_object().unwrap();
        for key in &expected_candle_keys {
            assert!(object.contains_key(*key), "missing candle key {key}");
        }
        assert_eq!(object.len(), expected_candle_keys.len());
    }
    for pair in candle_list.windows(2) {
        assert_eq!(pair[0]["close"], pair[1]["open"]);
    }

    let (status, _, _) = request_full(&app, Method::GET, "/api/v1/arena/markets", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _, markets) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/markets",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let market_list = markets["markets"].as_array().unwrap();
    assert_eq!(market_list.len(), 72);
    assert_eq!(markets["ws_shards_total"], 6);
    assert_eq!(markets["live_bbo_symbols"], 1);
    let expected_market_keys: Vec<&str> = vec![
        "symbol",
        "category",
        "fee_group",
        "taker_fee_rate",
        "taker_fee_bps",
        "round_trip_fee_bps",
        "mark_price",
        "change_60s_pct",
        "vol_60s_bps",
        "vol_5m_bps",
        "volume_60s_usdt",
        "available",
        "bbo_fresh",
        "bbo_age_ms",
    ];
    for market in market_list {
        let object = market.as_object().unwrap();
        for key in &expected_market_keys {
            assert!(object.contains_key(*key), "missing market key {key}");
        }
        assert_eq!(object.len(), expected_market_keys.len());
    }
    assert_eq!(market_list[0]["symbol"], "BTC-USDT");
    assert_eq!(market_list[0]["fee_group"], "A");
    assert_eq!(market_list[0]["taker_fee_bps"], 1.5);
    assert_eq!(market_list[0]["round_trip_fee_bps"], 3.0);

    let eth = market_list
        .iter()
        .find(|m| m["symbol"] == "ETH-USDT")
        .unwrap();
    assert_eq!(eth["symbol"], "ETH-USDT");
    assert_eq!(eth["fee_group"], "A");
    assert_eq!(eth["taker_fee_bps"], 1.5);
    assert_eq!(eth["round_trip_fee_bps"], 3.0);
    assert_eq!(eth["available"], true);
    assert_eq!(eth["mark_price"], 102.5);
    let eth_vol_60s = eth["vol_60s_bps"].as_f64().unwrap();
    let eth_vol_5m = eth["vol_5m_bps"].as_f64().unwrap();
    assert!(eth_vol_5m >= eth_vol_60s);
    let nvda = market_list
        .iter()
        .find(|m| m["symbol"] == "NVDA-USDT")
        .unwrap();
    assert_eq!(nvda["category"], "RWA");
    assert_eq!(nvda["fee_group"], "C");
    assert_eq!(nvda["taker_fee_rate"], 0.000065);
    let zec = market_list
        .iter()
        .find(|m| m["symbol"] == "ZEC-USDT")
        .unwrap();
    assert_eq!(zec["category"], "CRYPTO");
    assert_eq!(zec["fee_group"], "B");
    assert_eq!(zec["taker_fee_bps"], 2.0);
    assert_eq!(zec["round_trip_fee_bps"], 4.0);

    let (status, _, stats) =
        request_full(&app, Method::GET, "/api/v1/arena/stats", Some(&token), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(
        stats,
        json!({
            "rounds_played": 0,
            "wins": 0,
            "losses": 0,
            "win_streak": 0,
            "cumulative_pnl": 0.0,
            "cumulative_fees": 0.0,
        })
    );

    let (status, _, active) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/rounds/active",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(active["round"].is_null());
    assert_eq!(active["policy"]["policy_version"], 1);
    assert_eq!(active["triggers"]["version"], 0);
    assert_eq!(active["triggers"]["enabled"], false);

    let (status, _, invalid_round) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&token),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 2, "base_leverage": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert!(invalid_round["detail"].is_array());

    let (status, _, round) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&token),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let snapshot_keys: Vec<&str> = vec![
        "round_id",
        "round_number",
        "symbol",
        "status",
        "end_reason",
        "initial_margin",
        "target_profit",
        "base_leverage",
        "effective_leverage",
        "duration_seconds",
        "remaining_seconds",
        "timer_active",
        "balance",
        "unrealized_pnl",
        "equity",
        "net_pnl",
        "peak_pnl",
        "fee_group",
        "taker_fee_rate",
        "fees_paid",
        "trade_count",
        "position_side",
        "position_stacks",
        "entry_price",
        "liquidation_price",
        "target_price",
        "mark_price",
        "flow",
        "market_dimensions",
        "trailing_lock_armed",
        "trailing_peak_pnl",
        "skills",
        "history",
        "events",
        "stats",
        "agent_indicators",
    ];
    for key in &snapshot_keys {
        assert!(round.get(*key).is_some(), "missing snapshot key {key}");
    }
    assert_eq!(round.as_object().unwrap().len(), snapshot_keys.len());
    assert_eq!(round["round_number"], 1);
    assert_eq!(round["symbol"], "ETH-USDT");
    assert_eq!(round["status"], "RUNNING");
    assert_eq!(round["fee_group"], "A");
    assert_eq!(round["taker_fee_rate"], 0.00015);
    assert_eq!(round["position_side"], "FLAT");
    assert_eq!(round["timer_active"], false);
    assert_eq!(round["duration_seconds"], 3600.0);
    assert_eq!(round["remaining_seconds"], 3600.0);
    let skills = round["skills"].as_array().unwrap();
    assert_eq!(
        skills
            .iter()
            .map(|skill| skill["code"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec!["OVERDRIVE", "AEGIS", "FLIP", "LOCK"]
    );
    let history = round["history"].as_array().unwrap();
    assert!(!history.is_empty());
    for pair in history.windows(2) {
        assert_eq!(pair[0]["close"], pair[1]["open"]);
    }
    let round_id = round["round_id"].as_str().unwrap().to_string();

    let (status, _, fetched) = request_full(
        &app,
        Method::GET,
        &format!("/api/v1/arena/rounds/{round_id}"),
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(fetched["round_id"], round_id);

    let (status, _, active) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/rounds/active?auto_start=false",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(active["round"]["round_id"], round_id);

    let (status, _, _) = request_full(
        &app,
        Method::POST,
        &format!("/api/v1/arena/rounds/{round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "INVALID"})),
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    let (status, _, acted) = request_full(
        &app,
        Method::POST,
        &format!("/api/v1/arena/rounds/{round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "LONG"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(acted["position_side"], "LONG");
    assert_eq!(acted["timer_active"], true);
    assert_eq!(acted["fees_paid"], 0.15);
    assert_eq!(acted["balance"], 9.85);
    assert!(acted["liquidation_price"].is_number());
    assert!(acted["target_price"].is_number());
    assert_eq!(acted["trade_count"], 1);

    let (status, _, missing) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/rounds/00000000-0000-4000-8000-000000000000",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(missing, json!({"detail": "Arena round not found."}));

    // Advancing past 60s (64.5s) must NOT force-close the position anymore.
    clock.set_ms(1_064_500);
    arena_clock.set(1_064.5);
    let (status, _, still_running) = request_full(
        &app,
        Method::GET,
        &format!("/api/v1/arena/rounds/{round_id}"),
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(still_running["status"], "RUNNING");
    assert_eq!(still_running["position_side"], "LONG");

    // Force 3600s safety-cap TIME_UP settlement, then verify finished-round action returns 409.
    clock.set_ms(4_605_000);
    arena_clock.set(4_605.0);
    let (status, _, settled) = request_full(
        &app,
        Method::GET,
        &format!("/api/v1/arena/rounds/{round_id}"),
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_ne!(settled["status"], "RUNNING");
    assert_eq!(settled["end_reason"], "TIME_UP");

    let (status, _, finished) = request_full(
        &app,
        Method::POST,
        &format!("/api/v1/arena/rounds/{round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "CLOSE"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(finished, json!({"detail": "Round has already settled."}));
}

#[tokio::test]
async fn agent_and_mcp_compatibility_routes_match_contract() {
    let (state, _clock, _arena_clock) = test_state(1_003_500);
    feed_eth_ticks(&state.market);
    let app = build_router(state);
    let (_user_id, token) = register_and_login(&app).await;

    let (status, _, policy) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/agent/policy",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(policy["policy_version"], 1);
    assert_eq!(policy["mode"], "DUAL");
    let expected_policy_keys: Vec<&str> = vec![
        "policy_version",
        "updated_at",
        "updated_by",
        "note",
        "mode",
        "paused",
        "symbol",
        "initial_margin",
        "base_leverage",
        "directional_bias",
        "microfm_threshold",
        "min_fire_score",
        "smc_zone_gate",
        "max_vol_bps",
        "combo_max_stacks",
        "tp_roe_pct",
        "sl_roe_pct",
        "aegis_roe_pct",
        "lock_arm_roe_pct",
        "overdrive_on_bos",
        "flip_on_choch",
        "auto_next_round",
    ];
    for key in &expected_policy_keys {
        assert!(policy.get(*key).is_some(), "missing policy key {key}");
    }
    assert_eq!(
        policy.as_object().unwrap().len(),
        expected_policy_keys.len()
    );

    let (status, _, tuned) = request_full(
        &app,
        Method::PUT,
        "/api/v1/arena/agent/policy",
        Some(&token),
        Some(json!({
            "actor": "S2 · GEMINI",
            "directional_bias": "LONG_ONLY",
            "microfm_threshold": 0.68,
            "tp_roe_pct": 40.0,
            "reason": "Bullish internal BOS + positive CVD slope",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tuned["policy_version"], 2);
    assert_eq!(tuned["directional_bias"], "LONG_ONLY");
    assert_eq!(tuned["microfm_threshold"], 0.68);

    let (status, _, obs) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/agent/observation",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(obs["round"]["round_number"], 1);
    assert!(obs["round"]["history"].is_array());
    assert!(obs["features"]["vwap_60s"].as_f64().unwrap() > 0.0);
    assert!(obs["features"]["smc"].is_object());
    assert!(obs["features"]["valid_actions"].is_array());
    assert_eq!(obs["policy"]["policy_version"], 2);

    let (status, _, slipped) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({
            "action": "LONG",
            "actor": "S1 · MICROFM",
            "confidence": 0.81,
            "ref_price": 100.0,
            "max_slippage_bps": 5.0,
            "reason": "MicroFM breakout",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(slipped["detail"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("slippage"));

    let (status, _, acted) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({
            "action": "LONG",
            "actor": "S1 · MICROFM",
            "confidence": 0.84,
            "reason": "CVD impulse + discount OB",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(acted["accepted"], true);
    assert_eq!(acted["applied_action"], "LONG");
    assert_eq!(acted["observation"]["round"]["position_side"], "LONG");
    assert!(acted["observation"]["round"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["message"]
            .as_str()
            .unwrap()
            .contains("S1 · MICROFM 84%")));

    let (status, _, closed) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({"action": "CLOSE", "actor": "S1 · MICROFM", "reason": "TP target hit"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(closed["observation"]["round"]["position_side"], "FLAT");

    let (status, _, digest) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/agent/digest",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(digest["attribution_summary"]["sample_rounds"], 1);
    assert_eq!(digest["recent_rounds"][0]["policy_version"], 2);

    let (status, _, paused) = request_full(
        &app,
        Method::PUT,
        "/api/v1/arena/agent/policy",
        Some(&token),
        Some(json!({"actor": "HUMAN", "paused": true, "reason": "Manual override"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(paused["paused"], true);
    let (status, _, paused_resp) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({"action": "LONG", "actor": "S1 · MICROFM"})),
    )
    .await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert!(paused_resp["detail"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("paused"));

    let (status, _, triggers) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/agent/triggers",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(triggers["version"], 0);
    assert_eq!(triggers["enabled"], false);

    let (status, _, stored) = request_full(
        &app,
        Method::PUT,
        "/api/v1/arena/agent/triggers",
        Some(&token),
        Some(json!({
            "enabled": true,
            "actor": "EXTERNAL AI",
            "long_when": "close > ema(close, 8) && flow > 0.2",
            "cooldown_sec": 5.0,
            "indicator_formulas": {"ema8": "ema(close, 8)"},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(stored["version"], 1);
    assert_eq!(stored["enabled"], true);
    assert!(stored["updated_at"].is_string());

    let (status, _, bad_formula) = request_full(
        &app,
        Method::PUT,
        "/api/v1/arena/agent/triggers",
        Some(&token),
        Some(json!({"enabled": true, "long_when": "evil(close)"})),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert!(bad_formula["detail"]
        .as_str()
        .unwrap()
        .contains("Unknown function"));

    let (status, _, cleared) = request_full(
        &app,
        Method::DELETE,
        "/api/v1/arena/agent/triggers",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(cleared["version"], 2);
    assert_eq!(cleared["enabled"], false);
    assert_eq!(cleared["actor"], "HUMAN");

    let (status, _, indicators) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/indicators",
        Some(&token),
        Some(json!({
            "actor": "CUSTOM AGENT",
            "values": {"ema_fast": 2501.2},
            "meta": {"ema_fast": {"color": "#38bdf8", "overlay": true}},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(indicators["accepted"], true);
    assert_eq!(indicators["count"], 1);
    assert_eq!(indicators["series"][0]["name"], "ema_fast");
    assert_eq!(indicators["series"][0]["color"], "#38bdf8");
    assert_eq!(indicators["series"][0]["overlay"], true);

    let (status, _, key_response) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/key",
        Some(&token),
        Some(json!({"label": "PIPELINE", "ttl_days": 30})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    assert_eq!(key_response["scope"], "arena:agent");
    let api_key = key_response["api_key"].as_str().unwrap().to_string();
    assert!(api_key.starts_with("dl_ak_"));

    let (status, _, _stats) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/stats",
        Some(&api_key),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let (status, _, _) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/key",
        Some(&api_key),
        Some(json!({"label": "X"})),
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _, mcp_info) =
        request_full(&app, Method::GET, "/api/v1/arena/mcp", Some(&api_key), None).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(mcp_info["protocol"], "mcp-streamable-http");
    assert_eq!(mcp_info["tools"].as_array().unwrap().len(), 9);
    assert!(mcp_info["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool == "arena_tune_policy"));

    let (status, _, init) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/mcp",
        Some(&api_key),
        Some(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(init["result"]["protocolVersion"], "2025-11-25");

    let (status, _, tools) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/mcp",
        Some(&api_key),
        Some(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let tool_list = tools["result"]["tools"].as_array().unwrap();
    assert_eq!(tool_list.len(), 9);
    let tune_tool = tool_list
        .iter()
        .find(|tool| tool["name"] == "arena_tune_policy")
        .expect("arena_tune_policy must be listed");
    let tune_props = tune_tool["inputSchema"]["properties"].as_object().unwrap();
    for key in [
        "symbol",
        "initial_margin",
        "base_leverage",
        "directional_bias",
        "microfm_threshold",
        "min_fire_score",
        "smc_zone_gate",
        "max_vol_bps",
        "combo_max_stacks",
        "tp_roe_pct",
        "sl_roe_pct",
        "aegis_roe_pct",
        "lock_arm_roe_pct",
        "overdrive_on_bos",
        "flip_on_choch",
        "auto_next_round",
        "actor",
        "reason",
    ] {
        assert!(
            tune_props.contains_key(key),
            "missing tune_policy property {key}"
        );
    }
    assert_eq!(tune_tool["inputSchema"]["required"], json!(["reason"]));

    let triggers_tool = tool_list
        .iter()
        .find(|tool| tool["name"] == "arena_set_triggers")
        .expect("arena_set_triggers must be listed");
    assert_eq!(triggers_tool["inputSchema"]["type"], json!("object"));
    let trigger_props = triggers_tool["inputSchema"]["properties"]
        .as_object()
        .expect("arena_set_triggers inputSchema.properties must be an object");
    let expected_trigger_fields = [
        ("enabled", "boolean"),
        ("actor", "string"),
        ("note", "string"),
        ("long_when", "string"),
        ("short_when", "string"),
        ("close_when", "string"),
        ("flip_when", "string"),
        ("overdrive_roe_pct", "number"),
        ("lock_roe_pct", "number"),
        ("aegis_roe_pct", "number"),
        ("tp_roe_pct", "number"),
        ("sl_roe_pct", "number"),
        ("min_remaining_sec", "number"),
        ("cooldown_sec", "number"),
        ("auto_next_round", "boolean"),
        ("indicator_formulas", "object"),
    ];
    assert_eq!(trigger_props.len(), expected_trigger_fields.len());
    for (key, expected_type) in expected_trigger_fields {
        let prop = trigger_props
            .get(key)
            .unwrap_or_else(|| panic!("missing arena_set_triggers property {key}"));
        let declared_type = prop["type"]
            .as_str()
            .unwrap_or_else(|| panic!("arena_set_triggers property {key} must declare a type"));
        assert!(!declared_type.is_empty());
        assert_eq!(
            declared_type, expected_type,
            "unexpected type for arena_set_triggers property {key}"
        );
    }
    assert_eq!(trigger_props["enabled"]["default"], json!(true));
    assert_eq!(trigger_props["actor"]["default"], json!("EXTERNAL AI"));
    assert_eq!(trigger_props["min_remaining_sec"]["default"], json!(10.0));
    assert_eq!(trigger_props["cooldown_sec"]["default"], json!(8.0));
    assert_eq!(trigger_props["auto_next_round"]["default"], json!(false));
    assert_eq!(
        trigger_props["indicator_formulas"]["additionalProperties"]["type"],
        json!("string")
    );

    let (status, _, before_policy) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/agent/policy",
        Some(&api_key),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let before_version = before_policy["policy_version"].as_u64().unwrap();

    let (status, _, tuned_mcp) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/mcp",
        Some(&api_key),
        Some(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "arena_tune_policy",
                "arguments": {
                    "actor": "S2 · GEMINI",
                    "reason": "Remote MCP hot tune: bearish CHoCH",
                    "directional_bias": "SHORT_ONLY",
                    "microfm_threshold": 0.72,
                    "tp_roe_pct": 45.0,
                    "sl_roe_pct": -35.0,
                    "auto_next_round": true
                }
            },
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(tuned_mcp["result"]["isError"], false);
    let tuned_text = tuned_mcp["result"]["content"][0]["text"].as_str().unwrap();
    let tuned_policy: Value = serde_json::from_str(tuned_text).unwrap();
    assert_eq!(tuned_policy["policy_version"], before_version + 1);
    assert_eq!(tuned_policy["directional_bias"], "SHORT_ONLY");
    assert_eq!(tuned_policy["microfm_threshold"], 0.72);
    assert_eq!(tuned_policy["tp_roe_pct"], 45.0);
    assert_eq!(tuned_policy["sl_roe_pct"], -35.0);
    assert_eq!(tuned_policy["auto_next_round"], true);
    assert_eq!(tuned_policy["updated_by"], "S2 · GEMINI");
    assert_eq!(tuned_policy["note"], "Remote MCP hot tune: bearish CHoCH");

    let (status, _, observe) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/mcp",
        Some(&api_key),
        Some(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "arena_observe", "arguments": {"bars_limit": 10}},
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(observe["result"]["isError"], false);
    let text = observe["result"]["content"][0]["text"].as_str().unwrap();
    let observed: Value = serde_json::from_str(text).unwrap();
    assert_eq!(observed["policy"]["policy_version"], before_version + 1);
    assert!(observed["triggers"].is_object());
    assert!(observed["round"]["history"].as_array().unwrap().len() <= 10);
    assert!(observed["round"]["events"]
        .as_array()
        .unwrap()
        .iter()
        .any(|event| event["message"].as_str().unwrap().contains("POLICY v")));
}

#[tokio::test]
async fn arena_markets_computes_5m_and_60s_volatility_from_300s_window() {
    // Set clock at t = 1240s (1_240_000 ms).
    let (state, _clock, _arena_clock) = test_state(1_240_000);

    // ETH-USDT: had a wider 5m swing [98.5, 101.5] ~3.5 minutes ago (t=1000..1010s),
    // then settled into a narrow [100.0, 100.2] range during the last 60s (t=1181..1240s).
    for (ts_ms, price, size) in [
        (1_000_000_i64, "98.5", "3"),
        (1_010_000_i64, "101.5", "4"),
        (1_175_000_i64, "100.0", "2"),
        (1_200_000_i64, "100.2", "5"),
        (1_240_000_i64, "100.0", "1"),
    ] {
        state.market.ingest_text(
            &json!({
                "arg": {"channel": "trade", "instId": "ETHUSDT"},
                "data": [{"price": price, "size": size, "side": "buy", "ts": ts_ms.to_string()}]
            })
            .to_string(),
        );
    }

    // SOL-USDT: moved 2 minutes ago [199.0, 201.0], then stayed completely flat at 200.0 in last 60s.
    for (ts_ms, price) in [
        (1_100_000_i64, "199.0"),
        (1_110_000_i64, "201.0"),
        (1_170_000_i64, "200.0"),
        (1_240_000_i64, "200.0"),
    ] {
        state.market.ingest_text(
            &json!({
                "arg": {"channel": "trade", "instId": "SOLUSDT"},
                "data": [{"price": price, "size": "1", "side": "buy", "ts": ts_ms.to_string()}]
            })
            .to_string(),
        );
    }

    let app = build_router(state);
    let (_user_id, token) = register_and_login(&app).await;
    let (status, _, body) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/markets",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let markets = body["markets"].as_array().unwrap();

    let eth = markets.iter().find(|m| m["symbol"] == "ETH-USDT").unwrap();
    assert_eq!(eth["mark_price"], 100.0);
    // 60s slice (1181..=1240): hi=100.2, lo=100.0 -> 20.0 bps; only trades at 1200s (5*100.2) + 1240s (1*100.0) = 601.0 USDT
    assert_eq!(eth["vol_60s_bps"], 20.0);
    // 5m slice (941..=1240): hi=101.5, lo=98.5 -> 300.0 bps
    assert_eq!(eth["vol_5m_bps"], 300.0);
    assert!(eth["vol_5m_bps"].as_f64().unwrap() >= eth["vol_60s_bps"].as_f64().unwrap());
    assert_eq!(eth["volume_60s_usdt"], 601.0);

    let sol = markets.iter().find(|m| m["symbol"] == "SOL-USDT").unwrap();
    assert_eq!(sol["mark_price"], 200.0);
    // Weekend-like quiet 60s window (0.0 bp), while 5m window still shows 100.0 bp amplitude
    assert_eq!(sol["vol_60s_bps"], 0.0);
    assert_eq!(sol["vol_5m_bps"], 100.0);
    assert!(sol["vol_5m_bps"].as_f64().unwrap() > sol["vol_60s_bps"].as_f64().unwrap());

    for market in markets {
        if market["available"].as_bool() == Some(true) {
            let v60 = market["vol_60s_bps"].as_f64().unwrap();
            let v5m = market["vol_5m_bps"].as_f64().unwrap();
            assert!(
                v5m >= v60,
                "expected vol_5m_bps ({v5m}) >= vol_60s_bps ({v60}) for {}",
                market["symbol"]
            );
        } else {
            assert!(market["vol_60s_bps"].is_null());
            assert!(market["vol_5m_bps"].is_null());
        }
    }
}

#[tokio::test]
async fn unified_single_ledger_scoreboard_multi_symbol_routing_and_persistence_survive_restart() {
    use sniped_server::persistence::build_persistent_arena_engine;
    use std::time::Duration;

    let tmp_dir =
        std::env::temp_dir().join(format!("sniped_server_persist_{}", uuid::Uuid::new_v4()));
    let json_path = tmp_dir.join("arena_state.json");

    let auth = AuthService::memory(test_settings());
    let market1 = MarketEngine::new(MarketConfig::offline_for_tests());
    feed_eth_ticks(&market1);
    let (arena1, persistence1) = build_persistent_arena_engine(
        market1.clone(),
        None,
        Some(json_path.clone()),
        Duration::from_millis(30),
    )
    .await;
    assert_eq!(persistence1.backend_kind(), "json_file");
    let app1 = build_router(AppState::new(market1, arena1, auth.clone()));

    let (_user_id, token) = register_and_login(&app1).await;

    // 1. Scoreboard requires auth and starts at $1,000.00 equity with all 72 unified arenas and NO shadow_fleet
    let (status, _, _) =
        request_full(&app1, Method::GET, "/api/v1/arena/scoreboard", None, None).await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    let (status, _, initial_sb) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/scoreboard",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(initial_sb["starting_bankroll_usdt"], 1000.0);
    assert_eq!(initial_sb["account_equity_usdt"], 1000.0);
    assert_eq!(initial_sb["cumulative_pnl_usdt"], 0.0);
    assert_eq!(initial_sb["rounds_played"], 0);
    assert!(initial_sb.get("shadow_fleet").is_none());
    let initial_arenas = initial_sb["arenas"].as_array().unwrap();
    assert_eq!(initial_arenas.len(), 72);
    assert!(initial_arenas
        .iter()
        .all(|row| row["rounds"] == 0 && row["status"] == "NO-GO" && row["net_pnl_usdt"] == 0.0));

    // 2. Tune policy to v3 (must NOT be reset on restart!)
    for thresh in [0.66, 0.73] {
        let (status, _, _) = request_full(
            &app1,
            Method::PUT,
            "/api/v1/arena/agent/policy",
            Some(&token),
            Some(json!({
                "actor": "S2 · GEMINI",
                "symbol": "ETH-USDT",
                "directional_bias": "LONG_ONLY",
                "microfm_threshold": thresh,
                "reason": "Persistence verification tune",
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    // 3. Concurrently run ETH-USDT, ZEC-USDT, and NVDA-USDT via REST & Agent symbol-routed endpoints!
    let (status, _, eth_round) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&token),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let eth_round_id = eth_round["round_id"].as_str().unwrap().to_string();

    let (status, _, zec_round) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/round/start",
        Some(&token),
        Some(json!({"symbol": "ZEC-USDT", "initial_margin": 5, "base_leverage": 50})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let zec_round_id = zec_round["round_id"].as_str().unwrap().to_string();
    assert_ne!(eth_round_id, zec_round_id);

    // Open LONG on ETH-USDT by symbol and SHORT on ZEC-USDT via agent/act with symbol
    let (status, _, eth_acted) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/round/action?symbol=ETH-USDT",
        Some(&token),
        Some(json!({"action_type": "LONG"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(eth_acted["round_id"], eth_round_id);
    assert_eq!(eth_acted["position_side"], "LONG");

    let (status, _, zec_acted) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({"action": "SHORT", "symbol": "ZEC-USDT", "actor": "S1 · MICROFM"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(zec_acted["observation"]["round"]["round_id"], zec_round_id);
    assert_eq!(zec_acted["observation"]["round"]["position_side"], "SHORT");

    // Observing NVDA-USDT with auto_start=true creates an NVDA-USDT round WITHOUT touching ETH or ZEC!
    let (status, _, nvda_obs) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/observe?symbol=NVDA-USDT&auto_start=true",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(nvda_obs["round"]["symbol"], "NVDA-USDT");
    assert_eq!(nvda_obs["round"]["status"], "RUNNING");

    // Verify ETH-USDT and ZEC-USDT are BOTH still RUNNING with their open positions intact!
    let (status, _, active_eth) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/rounds/active?symbol=ETH-USDT",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(active_eth["round"]["round_id"], eth_round_id);
    assert_eq!(active_eth["round"]["position_side"], "LONG");

    let (status, _, active_zec) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/rounds/active?symbol=ZEC-USDT",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(active_zec["round"]["round_id"], zec_round_id);
    assert_eq!(active_zec["round"]["position_side"], "SHORT");

    // Close ETH-USDT and ZEC-USDT to settle both into the unified single ledger
    let (status, _, _) = request_full(
        &app1,
        Method::POST,
        &format!("/api/v1/arena/rounds/{eth_round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "CLOSE"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _, _) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/action",
        Some(&token),
        Some(json!({"action": "CLOSE", "symbol": "ZEC-USDT", "actor": "S1 · MICROFM"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // 4. Retired shadow-scoreboard endpoint returns 410 Gone (harmless compatibility stub)
    let (status, _, key_resp) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/key",
        Some(&token),
        Some(json!({"label": "P620_UNIFIED_AGENT", "ttl_days": 30})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let agent_key = key_resp["api_key"].as_str().unwrap().to_string();

    let (status, _, put_res) = request_full(
        &app1,
        Method::PUT,
        "/api/v1/arena/agent/shadow-scoreboard",
        Some(&agent_key),
        Some(json!({"symbols": []})),
    )
    .await;
    assert_eq!(status, StatusCode::GONE);
    assert_eq!(put_res["accepted"], false);

    let (status, _, post_res) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/shadow-scoreboard",
        Some(&agent_key),
        Some(json!({"symbols": []})),
    )
    .await;
    assert_eq!(status, StatusCode::GONE);
    assert_eq!(post_res["accepted"], false);

    // Flush & shut down persistence worker, then simulate server restart from disk
    persistence1.shutdown().await;
    assert!(json_path.exists());

    let market2 = MarketEngine::new(MarketConfig::offline_for_tests());
    let (arena2, persistence2) = build_persistent_arena_engine(
        market2.clone(),
        None,
        Some(json_path.clone()),
        Duration::from_millis(30),
    )
    .await;
    let app2 = build_router(AppState::new(market2, arena2, auth));

    let (status, _, restored_policy) = request_full(
        &app2,
        Method::GET,
        "/api/v1/arena/agent/policy",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(restored_policy["policy_version"], 3);
    assert_eq!(restored_policy["microfm_threshold"], 0.73);
    assert_eq!(restored_policy["directional_bias"], "LONG_ONLY");

    let (status, _, restored_sb) = request_full(
        &app2,
        Method::GET,
        "/api/v1/arena/scoreboard",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(restored_sb["starting_bankroll_usdt"], 1000.0);
    assert_eq!(restored_sb["rounds_played"], 2);
    assert!(restored_sb.get("shadow_fleet").is_none());
    let cum_pnl = restored_sb["cumulative_pnl_usdt"].as_f64().unwrap();
    let eq = restored_sb["account_equity_usdt"].as_f64().unwrap();
    assert!((eq - (1000.0 + cum_pnl)).abs() < 0.01);

    let arenas = restored_sb["arenas"].as_array().unwrap();
    assert_eq!(arenas.len(), 72);
    let sum_arena_pnl: f64 = arenas
        .iter()
        .map(|row| row["net_pnl_usdt"].as_f64().unwrap())
        .sum();
    assert!((sum_arena_pnl - cum_pnl).abs() < 1e-6);

    let eth_row = arenas.iter().find(|r| r["symbol"] == "ETH-USDT").unwrap();
    assert_eq!(eth_row["samples"], 1);
    assert_eq!(eth_row["rounds"], 1);
    assert_eq!(eth_row["fee_group"], "A");
    assert_eq!(eth_row["status"], "NO-GO");

    let zec_row = arenas.iter().find(|r| r["symbol"] == "ZEC-USDT").unwrap();
    assert_eq!(zec_row["samples"], 1);
    assert_eq!(zec_row["fee_group"], "B");
    assert_eq!(zec_row["status"], "NO-GO");

    assert_eq!(restored_sb["trade_history"].as_array().unwrap().len(), 2);

    persistence2.shutdown().await;
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn leaderboard_and_player_drilldown_expose_all_players_survive_restart_and_leak_zero_secrets()
{
    use sniped_server::persistence::build_persistent_arena_engine;
    use std::time::Duration;

    let tmp_dir = std::env::temp_dir().join(format!(
        "sniped_leaderboard_persist_{}",
        uuid::Uuid::new_v4()
    ));
    let json_path = tmp_dir.join("arena_state.json");

    let clock = Arc::new(ManualClock::new(1_798_900_000_000));
    let market1 = MarketEngine::with_clock(MarketConfig::offline_for_tests(), clock.clone());
    let auth = AuthService::memory(test_settings());
    let (arena1, persistence1) = build_persistent_arena_engine(
        market1.clone(),
        None,
        Some(json_path.clone()),
        Duration::from_millis(25),
    )
    .await;
    let app1 = build_router(AppState::new(market1.clone(), arena1, auth.clone()));

    async fn register_custom(
        app: &Router,
        email: &str,
        username: &str,
        password: &str,
    ) -> (String, String) {
        let (status, _, reg) = request_full(
            app,
            Method::POST,
            "/auth/register",
            None,
            Some(json!({
                "email": email,
                "username": username,
                "password": password,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "reg failed: {reg}");
        let uid = reg["user_id"].as_str().unwrap().to_string();
        let (status, _, login) = request_full(
            app,
            Method::POST,
            "/auth/login",
            None,
            Some(json!({
                "email": email,
                "password": password,
            })),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "login failed: {login}");
        (uid, login["access_token"].as_str().unwrap().to_string())
    }

    let (v4r2_uid, v4r2_tok) = register_custom(
        &app1,
        "private_v4r2_owner@confidential.example",
        "tinzleung",
        "ConfidentialPass101",
    )
    .await;
    let (human_uid, human_tok) = register_custom(
        &app1,
        "private_human_owner@confidential.example",
        "alpha_sniper",
        "ConfidentialPass202",
    )
    .await;
    let (meso_uid, meso_tok) = register_custom(
        &app1,
        "private_meso_owner@confidential.example",
        "mesomicro_v2",
        "ConfidentialPass303",
    )
    .await;

    // Set MESOMICRO-V2 display_name and mint an Agent API key on v4r2 to verify zero secret leakage.
    let (status, _, _) = request_full(
        &app1,
        Method::PATCH,
        "/api/v1/user/profile",
        Some(&meso_tok),
        Some(json!({"display_name": "MESOMICRO-V2"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _, minted_key) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/key",
        Some(&v4r2_tok),
        Some(json!({"label": "V4R2_PROD_KEY", "ttl_days": 30})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let v4r2_agent_key = minted_key["api_key"].as_str().unwrap().to_string();

    // Feed controlled ETH-USDT ticks so tinzleung settles 2 wins + 1 loss (positive net PnL),
    // alpha_sniper settles 1 loss (negative net PnL), and mesomicro_v2 stays at 0 settled rounds.
    let ingest_eth = |market: &MarketEngine, ts_ms: i64, px: &str| {
        market.ingest_text(
            &json!({
                "arg": {"channel": "trade", "instId": "ETHUSDT"},
                "data": [{"price": px, "size": "2", "side": "buy", "ts": ts_ms.to_string()}]
            })
            .to_string(),
        );
    };

    // tinzleung trade 1: WIN (+~4.70 USDT)
    ingest_eth(&market1, 1_798_900_000_000, "2000.0");
    let (status, _, r1) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&v4r2_agent_key),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let _ = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&v4r2_agent_key),
        Some(json!({"action": "LONG", "symbol": "ETH-USDT", "actor": "MICROFM-V4R2-ETH-USDT"})),
    )
    .await;
    clock.set_ms(1_798_900_005_000);
    ingest_eth(&market1, 1_798_900_005_000, "2010.0");
    let (status, _, _) = request_full(
        &app1,
        Method::POST,
        &format!(
            "/api/v1/arena/rounds/{}/action",
            r1["round_id"].as_str().unwrap()
        ),
        Some(&v4r2_agent_key),
        Some(json!({"action_type": "CLOSE"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    // tinzleung trade 2: LOSS (-~2.30 USDT)
    clock.set_ms(1_798_900_010_000);
    ingest_eth(&market1, 1_798_900_010_000, "2010.0");
    let (_, _, r2) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&v4r2_agent_key),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    let _ = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&v4r2_agent_key),
        Some(json!({"action": "LONG", "symbol": "ETH-USDT", "actor": "MICROFM-V4R2-ETH-USDT"})),
    )
    .await;
    clock.set_ms(1_798_900_015_000);
    ingest_eth(&market1, 1_798_900_015_000, "2006.0");
    let _ = request_full(
        &app1,
        Method::POST,
        &format!(
            "/api/v1/arena/rounds/{}/action",
            r2["round_id"].as_str().unwrap()
        ),
        Some(&v4r2_agent_key),
        Some(json!({"action_type": "CLOSE"})),
    )
    .await;

    // alpha_sniper trade 1: LOSS (equity < $1,000, must still rank above 0-round mesomicro_v2)
    clock.set_ms(1_798_900_020_000);
    ingest_eth(&market1, 1_798_900_020_000, "2000.0");
    let (_, _, hr) = request_full(
        &app1,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&human_tok),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    let hr_id = hr["round_id"].as_str().unwrap();
    let _ = request_full(
        &app1,
        Method::POST,
        &format!("/api/v1/arena/rounds/{hr_id}/action"),
        Some(&human_tok),
        Some(json!({"action_type": "LONG"})),
    )
    .await;
    clock.set_ms(1_798_900_025_000);
    ingest_eth(&market1, 1_798_900_025_000, "1994.0");
    let _ = request_full(
        &app1,
        Method::POST,
        &format!("/api/v1/arena/rounds/{hr_id}/action"),
        Some(&human_tok),
        Some(json!({"action_type": "CLOSE"})),
    )
    .await;

    fn assert_zero_sensitive_leaks(payload: &Value, secret_agent_key: &str) {
        let raw = serde_json::to_string(payload).unwrap();
        let lower = raw.to_ascii_lowercase();
        for forbidden in [
            "email",
            "confidential.example",
            "password",
            "argon2",
            "refresh_token",
            "access_token",
            "api_key",
            "dl_ak_",
            "confidentialpass",
        ] {
            assert!(
                !lower.contains(forbidden),
                "sensitive marker '{forbidden}' leaked in response: {raw}"
            );
        }
        assert!(!raw.contains(secret_agent_key));
    }

    // Invalid bearer token on leaderboard must still reject with 401
    let (status, _, _) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/leaderboard",
        Some("invalid.jwt.token"),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNAUTHORIZED);

    // Authenticated GET /api/v1/arena/leaderboard marks is_self for caller
    let (status, _, lb) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/leaderboard",
        Some(&meso_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_zero_sensitive_leaks(&lb, &v4r2_agent_key);
    assert_eq!(lb["total_players"], 3);
    let entries = lb["entries"].as_array().unwrap();
    assert_eq!(entries.len(), 3);

    assert_eq!(entries[0]["rank"], 1);
    assert_eq!(entries[0]["user_id"], v4r2_uid);
    assert_eq!(entries[0]["username"], "tinzleung");
    assert_eq!(entries[0]["is_self"], false);
    assert_eq!(entries[0]["total_rounds"], 2);
    assert_eq!(entries[0]["wins"], 1);
    assert_eq!(entries[0]["losses"], 1);
    assert!(entries[0]["current_equity"].as_f64().unwrap() > 1000.0);
    assert!(entries[0]["payoff_ratio"].as_f64().unwrap() > 1.0);
    assert!(entries[0]["profit_factor"].as_f64().unwrap() > 1.0);
    assert!(entries[0]["max_dd_pct"].as_f64().unwrap() > 0.0);
    assert!(entries[0]["actor_tags"]
        .as_array()
        .unwrap()
        .contains(&json!("MICROFM-V4R2")));

    assert_eq!(entries[1]["rank"], 2);
    assert_eq!(entries[1]["user_id"], human_uid);
    assert_eq!(entries[1]["total_rounds"], 1);
    assert!(entries[1]["current_equity"].as_f64().unwrap() < 1000.0);

    assert_eq!(entries[2]["rank"], 3);
    assert_eq!(entries[2]["user_id"], meso_uid);
    assert_eq!(entries[2]["username"], "mesomicro_v2");
    assert_eq!(entries[2]["display_name"], "MESOMICRO-V2");
    assert_eq!(entries[2]["is_self"], true);
    assert_eq!(entries[2]["total_rounds"], 0);
    assert_eq!(entries[2]["current_equity"], 1000.0);
    assert!(entries[2]["payoff_ratio"].is_null());
    assert!(entries[2]["profit_factor"].is_null());
    assert!(entries[2]["actor_tags"]
        .as_array()
        .unwrap()
        .contains(&json!("MESOMICRO-V2")));

    // Unauthenticated GET /api/v1/arena/leaderboard succeeds with all is_self=false and zero secrets
    let (status, _, public_lb) =
        request_full(&app1, Method::GET, "/api/v1/arena/leaderboard", None, None).await;
    assert_eq!(status, StatusCode::OK);
    assert_zero_sensitive_leaks(&public_lb, &v4r2_agent_key);
    assert!(public_lb["entries"]
        .as_array()
        .unwrap()
        .iter()
        .all(|row| row["is_self"] == false));

    // Drill-down via both /api/v1/arena/leaderboard/{user_id}/scoreboard and /api/v1/arena/scoreboard?user_id=...
    let (status, _, v4r2_drill) = request_full(
        &app1,
        Method::GET,
        &format!("/api/v1/arena/leaderboard/{v4r2_uid}/scoreboard?limit=50"),
        Some(&meso_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_zero_sensitive_leaks(&v4r2_drill, &v4r2_agent_key);
    assert_eq!(v4r2_drill["user_id"], v4r2_uid);
    assert_eq!(v4r2_drill["username"], "tinzleung");
    assert_eq!(v4r2_drill["is_self"], false);
    assert_eq!(v4r2_drill["rounds_played"], 2);
    assert_eq!(v4r2_drill["arenas"].as_array().unwrap().len(), 72);
    assert_eq!(v4r2_drill["trade_history"].as_array().unwrap().len(), 2);

    let (status, _, meso_drill) = request_full(
        &app1,
        Method::GET,
        &format!("/api/v1/arena/scoreboard?user_id={meso_uid}"),
        Some(&v4r2_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_zero_sensitive_leaks(&meso_drill, &v4r2_agent_key);
    assert_eq!(meso_drill["user_id"], meso_uid);
    assert_eq!(meso_drill["display_name"], "MESOMICRO-V2");
    assert_eq!(meso_drill["account_equity_usdt"], 1000.0);
    assert_eq!(meso_drill["rounds_played"], 0);
    assert_eq!(meso_drill["arenas"].as_array().unwrap().len(), 72);
    assert_eq!(meso_drill["trade_history"].as_array().unwrap().len(), 0);

    // Unknown user_id returns 404; malformed UUID returns 422
    let (status, _, _) = request_full(
        &app1,
        Method::GET,
        &format!(
            "/api/v1/arena/leaderboard/{}/scoreboard",
            uuid::Uuid::new_v4()
        ),
        Some(&meso_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::NOT_FOUND);

    let (status, _, _) = request_full(
        &app1,
        Method::GET,
        "/api/v1/arena/leaderboard/not-a-uuid/scoreboard",
        Some(&meso_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);

    // Persist, shut down, restart ArenaEngine, and verify leaderboard & drilldown survive restart intact
    persistence1.shutdown().await;
    let market2 = MarketEngine::with_clock(MarketConfig::offline_for_tests(), clock);
    let (arena2, persistence2) = build_persistent_arena_engine(
        market2.clone(),
        None,
        Some(json_path.clone()),
        Duration::from_millis(25),
    )
    .await;
    let app2 = build_router(AppState::new(market2, arena2, auth));

    let (status, _, restarted_lb) = request_full(
        &app2,
        Method::GET,
        "/api/v1/arena/leaderboard",
        Some(&v4r2_tok),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_zero_sensitive_leaks(&restarted_lb, &v4r2_agent_key);
    let restarted_entries = restarted_lb["entries"].as_array().unwrap();
    assert_eq!(restarted_entries.len(), 3);
    assert_eq!(restarted_entries[0]["user_id"], v4r2_uid);
    assert_eq!(restarted_entries[0]["is_self"], true);
    assert_eq!(restarted_entries[0]["total_rounds"], 2);
    assert_eq!(
        restarted_entries[0]["payoff_ratio"],
        entries[0]["payoff_ratio"]
    );
    assert_eq!(
        restarted_entries[0]["profit_factor"],
        entries[0]["profit_factor"]
    );
    assert_eq!(restarted_entries[2]["display_name"], "MESOMICRO-V2");

    persistence2.shutdown().await;
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn extend_action_works_over_http_round_and_agent_act_routes() {
    let (state, clock, arena_clock) = test_state(2_000_000);
    feed_eth_ticks(&state.market);
    let app = build_router(state);
    let (_uid, token) = register_and_login(&app).await;

    let (status, _, started) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/rounds",
        Some(&token),
        Some(json!({"symbol": "ETH-USDT", "initial_margin": 10, "base_leverage": 100})),
    )
    .await;
    assert_eq!(status, StatusCode::CREATED);
    let round_id = started["round_id"].as_str().unwrap().to_string();

    let (status, _, opened) = request_full(
        &app,
        Method::POST,
        &format!("/api/v1/arena/rounds/{round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "LONG"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(opened["position_stacks"], 1);
    assert_eq!(opened["fees_paid"], 0.15);

    // Advance 51s -> remaining 3549.0s -> legacy EXTEND via /api/v1/arena/rounds/{id}/action is a safe no-op
    clock.set_ms(2_051_000);
    arena_clock.set(2051.0);
    let (status, _, ext1) = request_full(
        &app,
        Method::POST,
        &format!("/api/v1/arena/rounds/{round_id}/action"),
        Some(&token),
        Some(json!({"action_type": "EXTEND"})),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ext1["duration_seconds"], 3600.0);
    assert_eq!(ext1["remaining_seconds"], 3549.0);
    assert_eq!(ext1["position_stacks"], 1);
    assert_eq!(ext1["fees_paid"], 0.15);
    assert_eq!(ext1["trade_count"], 1);

    // Advance another 54s (total 105s > 60s) -> still RUNNING; legacy EXTEND via /api/v1/arena/agent/act is a safe no-op
    clock.set_ms(2_105_000);
    arena_clock.set(2105.0);
    let (status, _, ext2) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({
            "action": "EXTEND",
            "symbol": "ETH-USDT",
            "actor": "MESOMICRO-V2-ETH",
            "confidence": 0.91,
            "reason": "LEGACY_EXTEND_NOOP",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(ext2["accepted"], true);
    assert_eq!(ext2["applied_action"], "EXTEND");
    assert_eq!(ext2["observation"]["round"]["status"], "RUNNING");
    assert_eq!(ext2["observation"]["round"]["remaining_seconds"], 3495.0);
    assert_eq!(ext2["observation"]["round"]["position_stacks"], 1);
    assert_eq!(ext2["observation"]["round"]["fees_paid"], 0.15);

    // Advance another 40s (total 145.0s) and CLOSE -> scoreboard trade_history records hold_seconds == 145.0
    clock.set_ms(2_145_000);
    arena_clock.set(2145.0);
    let (status, _, _) = request_full(
        &app,
        Method::POST,
        "/api/v1/arena/agent/act",
        Some(&token),
        Some(json!({
            "action": "CLOSE",
            "symbol": "ETH-USDT",
            "actor": "MESOMICRO-V2-ETH",
            "confidence": 0.95,
            "reason": "ARM5_MAX_HOLD_TEST",
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let (status, _, board) = request_full(
        &app,
        Method::GET,
        "/api/v1/arena/scoreboard",
        Some(&token),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(board["trade_history"][0]["hold_seconds"], 145.0);
}
