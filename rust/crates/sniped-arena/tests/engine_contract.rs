use std::sync::Arc;

use parking_lot::Mutex;
use serde_json::json;
use sniped_arena::{
    compute_arena_features, ActionOptions, ArenaActionType, ArenaEndReason, ArenaEngine,
    ArenaMarket, ArenaMarketDimensions, ArenaPolicyPatch, ArenaPositionSide, ArenaRoundStatus,
    ArenaSkillState, ArenaTickPoint, ManualArenaClock, MarketSample,
};
use sniped_core::CandleBar;

#[derive(Debug, Clone)]
struct MockState {
    price: f64,
    flow: f64,
    bars: Vec<CandleBar>,
    bbo: Option<(f64, f64)>,
}

struct MockMarket {
    state: Mutex<MockState>,
}

impl MockMarket {
    fn new(price: f64, flow: f64) -> Self {
        Self {
            state: Mutex::new(MockState {
                price,
                flow,
                bars: Vec::new(),
                bbo: None,
            }),
        }
    }

    fn with_bars(price: f64, flow: f64, bars: Vec<CandleBar>) -> Self {
        Self {
            state: Mutex::new(MockState {
                price,
                flow,
                bars,
                bbo: None,
            }),
        }
    }

    fn set_price(&self, price: f64) {
        self.state.lock().price = price;
    }

    fn set_bars(&self, bars: Vec<CandleBar>) {
        self.state.lock().bars = bars;
    }

    fn set_bbo(&self, bid: f64, ask: f64) {
        self.state.lock().bbo = Some((bid, ask));
    }

    fn clear_bbo(&self) {
        self.state.lock().bbo = None;
    }

    fn replace_bar(&self, index: usize, bar: CandleBar) {
        self.state.lock().bars[index] = bar;
    }

    fn push_bar(&self, bar: CandleBar) {
        self.state.lock().bars.push(bar);
    }
}

impl ArenaMarket for MockMarket {
    fn sample(&self, _symbol: &str) -> MarketSample {
        let guard = self.state.lock();
        MarketSample {
            price: guard.price,
            flow: guard.flow,
            dimensions: ArenaMarketDimensions::default(),
        }
    }

    fn recent_candles(&self, _symbol: &str, count: usize) -> Vec<CandleBar> {
        let guard = self.state.lock();
        if guard.bars.len() <= count {
            guard.bars.clone()
        } else {
            guard.bars[guard.bars.len() - count..].to_vec()
        }
    }

    fn latest_candle(&self, _symbol: &str) -> Option<CandleBar> {
        self.state.lock().bars.last().cloned()
    }

    fn bbo(&self, _symbol: &str) -> Option<(f64, f64)> {
        self.state.lock().bbo
    }
}

fn bar(sec: i64, open: f64, high: f64, low: f64, close: f64, volume: f64, flow: f64) -> CandleBar {
    let ts_ns = sec * 1_000_000_000;
    CandleBar {
        open,
        high,
        low,
        close,
        volume,
        flow,
        timestamp: format!("1970-01-01T00:00:{sec:02}Z"),
        ts_ns: Some(ts_ns),
        bid: None,
        ask: None,
        bid_qty: None,
        ask_qty: None,
    }
}

fn engine_with_clock(
    price: f64,
    flow: f64,
    secs: f64,
) -> (ArenaEngine, Arc<ManualArenaClock>, Arc<MockMarket>) {
    let clock = Arc::new(ManualArenaClock::new(secs));
    let market = Arc::new(MockMarket::new(price, flow));
    let engine = ArenaEngine::with_clock(clock.clone(), market.clone());
    (engine, clock, market)
}

fn clock_engine(market: Arc<MockMarket>, secs: f64) -> (ArenaEngine, Arc<ManualArenaClock>) {
    let clock = Arc::new(ManualArenaClock::new(secs));
    let engine = ArenaEngine::with_clock(clock.clone(), market);
    (engine, clock)
}

#[test]
fn empty_position_does_not_drain_timer_and_100x_target_liquidation_match() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 100.0);
    let user_id = uuid::Uuid::new_v4();

    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    assert_eq!(round.equity, 10.0);
    assert_eq!(round.base_leverage, 100);
    assert!(!round.timer_active);
    clock.advance(120.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.status, ArenaRoundStatus::Running);
    assert_eq!(round.remaining_seconds, 60.0);
    assert!(!round.timer_active);

    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Long);
    assert!(round.timer_active);
    assert_eq!(round.liquidation_price, Some(990.15));
    assert_eq!(round.target_price, Some(1010.15));
    assert_eq!(round.fees_paid, 0.15);

    market.set_price(1010.20);
    clock.advance(5.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.status, ArenaRoundStatus::Win);
    assert_eq!(round.end_reason, Some(ArenaEndReason::TargetHit));
    assert!(round.equity < 20.0 && round.equity > 19.8);
    assert!(round.fees_paid >= 0.30);
    assert_eq!(round.stats.wins, 1);

    // Round 2: $5 @ 200x liquidates at -0.5%.
    market.set_price(1000.0);
    let round = engine.start_round(user_id, "ETH-USDT", 5.0, 200, None);
    assert_eq!(round.initial_margin, 5.0);
    assert_eq!(round.base_leverage, 200);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.liquidation_price, Some(995.15));
    assert_eq!(round.target_price, Some(1005.15));
    market.set_price(995.0);
    clock.advance(3.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.status, ArenaRoundStatus::Loss);
    assert_eq!(round.end_reason, Some(ArenaEndReason::Liquidated));
    assert_eq!(round.equity, 0.0);
    assert_eq!(round.stats.losses, 1);
}

#[test]
fn pyramid_add_executes_real_half_base_notional_and_keeps_leverage() {
    let (engine, clock, market) = engine_with_clock(2000.0, 0.2, 200.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    clock.advance(5.0);
    market.set_price(2005.0);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Overdrive,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.effective_leverage, 50);
    assert_eq!(round.position_side, ArenaPositionSide::Long);
    // Base notional is $10 * 50x = $500; PYRAMID adds 50% = $250 at $2005.
    let expected_entry = 750.0 / (500.0 / 2000.0 + 250.0 / 2005.0);
    assert!((round.entry_price.unwrap() - expected_entry).abs() < 0.001);
    assert!((round.fees_paid - 0.1125).abs() < 0.02);
    assert!((round.balance - 9.8875).abs() < 0.02);
    assert_eq!(round.trade_count, 2);
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("PYRAMID // +50%")));
    // Symmetric full notional PnL: no 2x upside multiplier remains.
    market.set_price(2010.0);
    clock.advance(1.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    let expected_pnl = 750.0 * ((2010.0 - expected_entry) / expected_entry);
    assert!((round.unrealized_pnl - expected_pnl).abs() < 0.03);
    // Second PYRAMID is rejected (once per round).
    let before = round.clone();
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Overdrive,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.trade_count, before.trade_count);
    assert_eq!(round.entry_price, before.entry_price);
    // Flat position cannot arm PYRAMID/TRIM/LOCK.
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Flat);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Overdrive,
            ActionOptions::default(),
        )
        .unwrap();
    let skill = round.skills.iter().find(|s| s.code == "OVERDRIVE").unwrap();
    assert_eq!(skill.status, ArenaSkillState::Ready);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Lock,
            ActionOptions::default(),
        )
        .unwrap();
    let skill = round.skills.iter().find(|s| s.code == "LOCK").unwrap();
    assert_eq!(skill.status, ArenaSkillState::Ready);
}

#[test]
fn five_stack_magazine_cap_and_50x_overdrive_metadata() {
    let (engine, clock, _market) = engine_with_clock(2000.0, 0.2, 1000.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let overdrive = round.skills.iter().find(|s| s.code == "OVERDRIVE").unwrap();
    assert_eq!(overdrive.name, "PYRAMID");
    assert!(overdrive.description.contains("0.5x BASE NOTIONAL"));
    let aegis = round.skills.iter().find(|s| s.code == "AEGIS").unwrap();
    assert_eq!(aegis.name, "TRIM");
    let flip = round.skills.iter().find(|s| s.code == "FLIP").unwrap();
    assert_eq!(flip.name, "FLIP");
    let lock = round.skills.iter().find(|s| s.code == "LOCK").unwrap();
    assert_eq!(lock.name, "LOCK");

    let mut round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_stacks, 1);
    for expected_stacks in 2..=5 {
        clock.advance(15.0);
        round = engine
            .execute_action(
                user_id,
                round.round_id,
                ArenaActionType::Long,
                ActionOptions::default(),
            )
            .unwrap();
        assert_eq!(round.position_stacks, expected_stacks);
        assert_eq!(round.remaining_seconds, 60.0);
    }
    assert_eq!(round.initial_margin, 50.0);
    assert_eq!(round.trade_count, 5);
    clock.advance(20.0);
    round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_stacks, 5);
    assert_eq!(round.initial_margin, 50.0);
    assert_eq!(round.trade_count, 5);
    assert_eq!(round.remaining_seconds, 60.0);
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("MAX COMBO x5")));
}

#[test]
fn taker_fee_groups_a_b_c_are_accounted_exactly() {
    let (engine, _clock, _market) = engine_with_clock(1000.0, 0.2, 2000.0);
    let user_id = uuid::Uuid::new_v4();

    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    assert_eq!(round.fee_group, "A");
    assert_eq!(round.taker_fee_rate, 0.00015);
    assert_eq!(round.fees_paid, 0.0);
    assert_eq!(round.stats.cumulative_fees, 0.0);

    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.fees_paid, 0.15);
    assert_eq!(round.balance, 9.85);
    assert_eq!(round.net_pnl, -0.15);
    assert_eq!(round.stats.cumulative_fees, 0.0);

    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.stats.rounds_played, 1);
    assert_eq!(round.stats.losses, 1);
    assert_eq!(round.stats.cumulative_pnl, -0.30);
    assert_eq!(round.stats.cumulative_fees, 0.30);

    let round_b = engine.start_round(user_id, "ZEC-USDT", 10.0, 100, None);
    assert_eq!(round_b.fee_group, "B");
    assert_eq!(round_b.taker_fee_rate, 0.00020);
    let round_c = engine.start_round(user_id, "NVDA-USDT", 10.0, 100, None);
    assert_eq!(round_c.fee_group, "C");
    assert_eq!(round_c.taker_fee_rate, 0.000065);
    assert_eq!(round_b.fees_paid, 0.0);

    let round_b = engine
        .execute_action(
            user_id,
            round_b.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round_b.fees_paid, 0.20);
    assert_eq!(round_b.balance, 9.80);
    let round_c = engine
        .execute_action(
            user_id,
            round_c.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round_c.fees_paid, 0.07);
    assert_eq!(round_c.balance, 9.94);
}

#[test]
fn real_bbo_spread_cost_and_side_aware_fills() {
    let (engine, _clock, market) = engine_with_clock(1000.0, 0.2, 1000.0);
    market.set_bbo(999.0, 1001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.entry_price, Some(1001.0));
    assert_eq!(round.fees_paid, 0.15);
    // Mark is 1000, but LONG is marked at real bid 999.
    let expected_upnl = 1000.0 * ((999.0 - 1001.0) / 1001.0);
    assert!((round.unrealized_pnl - expected_upnl).abs() < 0.02);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();
    let exit_notional = 1000.0 * (999.0 / 1001.0);
    let expected_fee = 0.15 + exit_notional * 0.00015;
    assert!((round.stats.cumulative_fees - expected_fee).abs() < 0.02);
    assert_eq!(round.position_side, ArenaPositionSide::Flat);

    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Short,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.entry_price, Some(999.0));
    let expected_short_upnl = 1000.0 * ((999.0 - 1001.0) / 999.0);
    assert!((round.unrealized_pnl - expected_short_upnl).abs() < 0.02);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();
    let short_exit_notional = 1000.0 * (1001.0 / 999.0);
    let expected_short_fee = 0.15 + short_exit_notional * 0.00015;
    let cumulative_short_fee = expected_fee + expected_short_fee;
    assert!((round.stats.cumulative_fees - cumulative_short_fee).abs() < 0.03);
    assert_eq!(round.position_side, ArenaPositionSide::Flat);

    // Invalid BBO falls back to mark price.
    market.clear_bbo();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.entry_price, Some(1000.0));
}

#[test]
fn pyramid_real_bbo_weighted_average_and_symmetric_pnl() {
    let (engine, clock, market) = engine_with_clock(2000.0, 0.2, 1500.0);
    market.set_bbo(1999.0, 2001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.entry_price, Some(2001.0));
    assert!((round.balance - 9.925).abs() < 0.02);
    // Base notional = $10 * 50x = $500; PYRAMID adds $250 at real ask $2007.
    market.set_bbo(2005.0, 2007.0);
    clock.advance(1.0);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Overdrive,
            ActionOptions::default(),
        )
        .unwrap();
    let expected_entry = 750.0 / (500.0 / 2001.0 + 250.0 / 2007.0);
    assert!((round.entry_price.unwrap() - expected_entry).abs() < 0.001);
    assert!((round.fees_paid - 0.1125).abs() < 0.02);
    assert!((round.balance - 9.8875).abs() < 0.02);
    assert_eq!(round.trade_count, 2);
    // Equal +/- 0.3% BBO moves around the weighted entry produce symmetric PnL.
    let up_bid = expected_entry * 1.003;
    market.set_bbo(up_bid, up_bid + 1.0);
    clock.advance(1.0);
    let gained = engine.get_round(user_id, round.round_id).unwrap();
    let expected_gain = 750.0 * ((up_bid - expected_entry) / expected_entry);
    assert!((gained.unrealized_pnl - expected_gain).abs() < 0.02);
    let down_bid = expected_entry * 0.997;
    market.set_bbo(down_bid, down_bid + 1.0);
    clock.advance(1.0);
    let lost = engine.get_round(user_id, round.round_id).unwrap();
    let expected_loss = 750.0 * ((down_bid - expected_entry) / expected_entry);
    assert!((lost.unrealized_pnl - expected_loss).abs() < 0.02);
    assert!((gained.unrealized_pnl + lost.unrealized_pnl).abs() < 0.05);
}

#[test]
fn trim_50_percent_settles_half_pnl_and_charges_real_close_fee() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 1800.0);
    market.set_bbo(999.0, 1001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    market.set_bbo(1009.0, 1011.0);
    clock.advance(1.0);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Aegis,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Long);
    assert_eq!(round.entry_price, Some(1001.0));
    let full_upnl = 500.0 * ((1009.0 - 1001.0) / 1001.0);
    let half_exit_notional = 250.0 * (1009.0 / 1001.0);
    let close_fee = half_exit_notional * 0.00015;
    let expected_balance = 9.925 + (full_upnl * 0.5 - close_fee);
    assert!((round.balance - expected_balance).abs() < 0.02);
    assert!((round.fees_paid - (0.075 + close_fee)).abs() < 0.02);
    assert_eq!(round.trade_count, 2);
    let trim_skill = round.skills.iter().find(|s| s.code == "AEGIS").unwrap();
    assert_eq!(trim_skill.status, ArenaSkillState::Used);
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("TRIM // 50%")));
    // Remaining 50% keeps the original average entry.
    let remaining_upnl = 250.0 * ((1009.0 - 1001.0) / 1001.0);
    assert!((round.unrealized_pnl - remaining_upnl).abs() < 0.02);
    // A second TRIM is a no-op.
    let before = round.clone();
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Aegis,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.trade_count, before.trade_count);
    assert_eq!(round.balance, before.balance);
}

#[test]
fn flip_1x_closes_real_bbo_and_reopens_with_both_taker_fees() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 2500.0);
    market.set_bbo(999.0, 1001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    market.set_bbo(1009.0, 1011.0);
    clock.advance(1.0);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Flip,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Short);
    assert_eq!(round.entry_price, Some(1009.0));
    let close_upnl = 500.0 * ((1009.0 - 1001.0) / 1001.0);
    let close_notional = 500.0 * (1009.0 / 1001.0);
    let close_fee = close_notional * 0.00015;
    let balance_after_close = 9.925 + close_upnl - close_fee;
    // 1.0x base notional: no free 1.2x counter boost.
    let open_notional = balance_after_close * 50.0;
    let open_fee = open_notional * 0.00015;
    let expected_balance = balance_after_close - open_fee;
    assert!((round.balance - expected_balance).abs() < 0.03);
    assert!((round.fees_paid - (0.075 + close_fee + open_fee)).abs() < 0.03);
    assert_eq!(round.trade_count, 2);
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("FLIP 1.0x")));
    market.set_bbo(1005.0, 1007.0);
    clock.advance(1.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    let expected_short_upnl = open_notional * ((1009.0 - 1007.0) / 1009.0);
    assert!((round.unrealized_pnl - expected_short_upnl).abs() < 0.03);
}

#[test]
fn lock_trailing_requires_positive_pnl_and_exits_at_real_bbo() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 3500.0);
    market.set_bbo(999.0, 1001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 50, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    // At the bid-ask spread, unrealized PnL is negative: LOCK cannot arm.
    let neg = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Lock,
            ActionOptions::default(),
        )
        .unwrap();
    assert!(!neg.trailing_lock_armed);
    let lock_skill = neg.skills.iter().find(|s| s.code == "LOCK").unwrap();
    assert_eq!(lock_skill.status, ArenaSkillState::Ready);
    // Positive PnL arms the trailing take-profit.
    market.set_bbo(1011.0, 1013.0);
    clock.advance(1.0);
    let armed = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Lock,
            ActionOptions::default(),
        )
        .unwrap();
    assert!(armed.trailing_lock_armed);
    let peak = armed.trailing_peak_pnl.unwrap();
    assert!(peak > 0.0);
    let lock_skill = armed.skills.iter().find(|s| s.code == "LOCK").unwrap();
    assert_eq!(lock_skill.status, ArenaSkillState::Active);
    // 25% giveback line hit -> closes at real bid and charges close fee.
    market.set_bbo(1007.0, 1009.0);
    clock.advance(1.0);
    let exited = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(exited.position_side, ArenaPositionSide::Flat);
    assert!(exited.fees_paid > 0.12);
    assert!(exited
        .events
        .iter()
        .any(|event| event.message.contains("TRAIL LOCK")));
}

#[test]
fn liquidation_uses_real_equity_without_any_skill_immunity() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 4200.0);
    market.set_bbo(999.0, 1001.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 5.0, 200, None);
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    // Real spread loss already consumes equity; TRIM cannot grant immunity.
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Aegis,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Long);
    market.set_bbo(990.0, 992.0);
    clock.advance(1.0);
    let round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.status, ArenaRoundStatus::Loss);
    assert_eq!(round.end_reason, Some(ArenaEndReason::Liquidated));
    assert_eq!(round.equity, 0.0);
}

#[test]
fn polling_250ms_same_second_does_not_duplicate_and_cross_second_backfills() {
    let base = 1_800_000_000i64;
    let initial = vec![bar(base, 1575.0, 1575.05, 1574.98, 1575.02, 1.0, 0.1)];
    let market = Arc::new(MockMarket::with_bars(1575.0, 0.1, initial));
    let (engine, clock) = clock_engine(market.clone(), 1000.0);
    let user_id = uuid::Uuid::new_v4();
    let mut round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    assert_eq!(round.history.len(), 1);
    assert_eq!(round.history[0].close, 1575.02);

    for dt in [0.25, 0.50, 0.75] {
        clock.set(1000.0 + dt);
        round = engine.get_round(user_id, round.round_id).unwrap();
        assert_eq!(round.history.len(), 1);
    }

    // Finalize bar 0 and append seconds 1,2,3 after a multi-second poll gap.
    market.replace_bar(0, bar(base, 1575.0, 1575.18, 1574.98, 1575.15, 5.0, 0.1));
    market.push_bar(bar(base + 1, 1575.15, 1575.22, 1575.13, 1575.20, 2.0, 0.1));
    market.push_bar(bar(base + 2, 1575.20, 1575.22, 1575.08, 1575.10, 2.0, 0.1));
    market.push_bar(bar(base + 3, 1575.10, 1575.27, 1575.08, 1575.25, 2.0, 0.1));
    market.set_price(1575.25);
    clock.set(1003.2);
    round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.history.len(), 4);
    assert_eq!(round.history[0].close, 1575.15);
    for pair in round.history.windows(2) {
        assert_eq!(pair[0].close, pair[1].open);
    }

    // Long pause (>60s gap) snaps cleanly to the fresh continuous tail.
    let fresh: Vec<CandleBar> = (0..5)
        .map(|i| {
            let p = 1580.0 + i as f64 * 0.1;
            bar(base + 300 + i, p, p + 0.1, p - 0.05, p + 0.1, 3.0, 0.2)
        })
        .collect();
    market.set_bars(fresh);
    market.set_price(1580.5);
    clock.set(1305.0);
    round = engine.get_round(user_id, round.round_id).unwrap();
    assert_eq!(round.history.len(), 5);
    assert_eq!(round.history[0].open, 1580.0);
}

#[test]
fn integration_with_m1_market_engine_is_continuous_across_seconds() {
    use sniped_arena::MarketEngineAdapter;
    use sniped_core::{MarketConfig, Symbol};
    use sniped_market::{ManualClock, MarketEngine, TimeSource};

    let clock = Arc::new(ManualClock::new(1_002_000));
    let market_engine = MarketEngine::with_clock(MarketConfig::offline_for_tests(), clock.clone());
    market_engine.ingest_text(
        &json!({
            "arg": {"channel": "trade", "instId": "ETHUSDT"},
            "data": [{"price": "100.0", "size": "2", "side": "buy", "ts": "1000000"}]
        })
        .to_string(),
    );
    clock.set_ms(1_002_000);
    market_engine.ingest_text(
        &json!({
            "arg": {"channel": "trade", "instId": "ETHUSDT"},
            "data": [{"price": "102.0", "size": "2", "side": "sell", "ts": "1002000"}]
        })
        .to_string(),
    );
    let adapter = Arc::new(MarketEngineAdapter::new(market_engine));
    let arena_clock = Arc::new(ManualArenaClock::new(1002.0));
    let engine = ArenaEngine::with_clock(arena_clock.clone(), adapter);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    assert_eq!(round.history.len(), 3);
    assert_eq!(round.history[0].timestamp, "1970-01-01T00:16:40Z");
    // Gap second 1001 is a flat zero-volume bar and every open chains prev close.
    assert_eq!(round.history[1].open, 100.0);
    assert_eq!(round.history[1].close, 100.0);
    assert_eq!(round.history[1].volume, 0.0);
    assert_eq!(round.history[2].open, 100.0);
    assert_eq!(round.history[2].close, 102.0);
    for pair in round.history.windows(2) {
        assert_eq!(pair[0].close, pair[1].open);
    }
    assert_eq!(Symbol::parse_symbol("ETH-USDT").unwrap(), Symbol::EthUsdt);
    assert_eq!(clock.now_sec(), 1002);

    let snapshot = engine.get_stats(user_id);
    assert_eq!(snapshot.rounds_played, 0);
    let features = compute_arena_features(&round);
    assert!(features.mark_price > 0.0);
    assert!(!features.valid_actions.is_empty());
    let analysis = engine.get_round(user_id, round.round_id).unwrap();
    assert!(analysis.history.len() >= 3);
    let _ = ArenaTickPoint::from_candle(&bar(1, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0));
}

#[test]
fn policy_triggers_indicators_and_attribution_state_structures() {
    let (engine, clock, _market) = engine_with_clock(1000.0, 0.2, 4000.0);
    let user_id = uuid::Uuid::new_v4();
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);

    let policy = engine.get_policy(user_id);
    assert_eq!(policy.policy_version, 1);
    assert_eq!(policy.mode.as_str(), "DUAL");
    let patch = ArenaPolicyPatch {
        microfm_threshold: Some(0.68),
        directional_bias: Some(sniped_arena::ArenaDirectionalBias::LongOnly),
        ..ArenaPolicyPatch::default()
    };
    let updated = engine
        .update_policy(
            user_id,
            patch,
            "S2 · GEMINI",
            Some("Bullish internal BOS + positive CVD slope"),
        )
        .unwrap();
    assert_eq!(updated.policy_version, 2);
    assert_eq!(updated.microfm_threshold, 0.68);
    assert_eq!(updated.note, "Bullish internal BOS + positive CVD slope");
    let round = engine.get_round(user_id, round.round_id).unwrap();
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("POLICY v2")));

    let mut triggers = engine.get_triggers(user_id);
    assert_eq!(triggers.version, 0);
    assert!(!triggers.enabled);
    triggers.enabled = true;
    triggers.actor = "EXTERNAL AI".to_string();
    triggers.long_when = Some("close > ema(close, 8) && flow > 0.2".to_string());
    triggers.cooldown_sec = 5.0;
    let stored = engine.set_triggers(user_id, triggers.clone()).unwrap();
    assert_eq!(stored.version, 1);
    assert!(stored.updated_at.is_some());
    assert!(engine.get_triggers(user_id).enabled);

    let mut bad_triggers = stored.clone();
    bad_triggers.long_when = Some("evil(close)".to_string());
    assert!(engine.set_triggers(user_id, bad_triggers).is_err());

    let cleared = engine.clear_triggers(user_id, "HUMAN");
    assert_eq!(cleared.version, 2);
    assert!(!cleared.enabled);
    assert_eq!(cleared.note, "Cleared by operator");
    assert_eq!(cleared.actor, "HUMAN");

    let series = engine.publish_agent_indicators(
        user_id,
        &[
            ("ema_fast".to_string(), 1001.2345678),
            ("alpha".to_string(), 64.5),
        ],
        "CUSTOM AGENT",
        Some(&json!({"ema_fast": {"color": "#38bdf8", "overlay": true}})),
        Some("2026-12-26T00:00:00+00:00".to_string()),
    );
    assert_eq!(series.len(), 2);
    let ema = series.iter().find(|s| s.name == "ema_fast").unwrap();
    assert_eq!(ema.color, "#38bdf8");
    assert!(ema.overlay);
    assert_eq!(ema.latest, 1001.234568);
    assert_eq!(ema.points.len(), 1);

    // Same timestamp updates the tip instead of appending a duplicate.
    let series = engine.publish_agent_indicators(
        user_id,
        &[("ema_fast".to_string(), 1002.0)],
        "CUSTOM AGENT",
        None,
        Some("2026-12-26T00:00:00+00:00".to_string()),
    );
    if let Some(ema) = series.iter().find(|s| s.name == "ema_fast") {
        assert_eq!(ema.points.len(), 1);
        assert_eq!(ema.latest, 1002.0);
    }
    clock.advance(61.0);
    let series = engine.publish_agent_indicators(user_id, &[], "CUSTOM AGENT", None, None);
    assert!(series.is_empty());

    // Attribution recorded on manual CLOSE.
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    let round = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions {
                actor: Some("S1 · MICROFM".to_string()),
                confidence: Some(0.84),
                reason: Some("CVD impulse".to_string()),
                ..ActionOptions::default()
            },
        )
        .unwrap();
    assert_eq!(round.position_side, ArenaPositionSide::Flat);
    assert!(round
        .events
        .iter()
        .any(|event| event.message.contains("S1 · MICROFM 84%")));
    let attributions = engine.get_recent_attributions(user_id, 10);
    assert_eq!(attributions.len(), 1);
    assert_eq!(attributions[0].end_reason, "AGENT_CLOSE");
    assert_eq!(attributions[0].actor, "S1 · MICROFM");
}

#[test]
fn atomic_json_persistence_retains_500_attributions_per_symbol_stats_and_exact_tuned_policy() {
    use sniped_arena::AtomicJsonArenaFile;

    let tmp_dir = std::env::temp_dir().join(format!("sniped_arena_test_{}", uuid::Uuid::new_v4()));
    let json_path = tmp_dir.join("arena_state.json");
    let store = AtomicJsonArenaFile::new(&json_path);

    // Use a real post-2000 Unix epoch timestamp so advancing by 86,400s crosses UTC trading days.
    let (engine, clock, market) = engine_with_clock(100.0, 0.3, 1_798_243_200.0);
    let user_id = uuid::Uuid::new_v4();

    // Tune policy multiple times up to v4 — must NEVER reset to v1 or hardcoded v2 on reload.
    for (bias, thresh, reason) in [
        (sniped_arena::ArenaDirectionalBias::LongOnly, 0.64, "tune 1"),
        (
            sniped_arena::ArenaDirectionalBias::ShortOnly,
            0.71,
            "tune 2",
        ),
        (sniped_arena::ArenaDirectionalBias::Both, 0.77, "tune 3"),
    ] {
        engine
            .update_policy(
                user_id,
                ArenaPolicyPatch {
                    symbol: Some("NVDA-USDT".to_string()),
                    directional_bias: Some(bias),
                    microfm_threshold: Some(thresh),
                    tp_roe_pct: Some(55.0),
                    ..ArenaPolicyPatch::default()
                },
                "S2 · GEMINI",
                Some(reason),
            )
            .unwrap();
    }
    assert_eq!(engine.get_policy(user_id).policy_version, 4);

    // Arm conditional triggers
    let mut triggers = engine.get_triggers(user_id);
    triggers.enabled = true;
    triggers.actor = "S2 · GEMINI".to_string();
    triggers.long_when = Some("flow > 0.15".to_string());
    engine.set_triggers(user_id, triggers).unwrap();

    // Play 505 settled rounds across NVDA-USDT (253 rounds across 4 UTC days) and ETH-USDT (252 rounds)
    // to verify 500-attribution cap + lifetime per-symbol 4-gate GO/NO-GO + strict PnL conservation.
    for idx in 0..505 {
        if idx == 150 || idx == 300 || idx == 450 {
            clock.advance(86_400.0);
        }
        let sym = if idx % 2 == 0 {
            "NVDA-USDT"
        } else {
            "ETH-USDT"
        };
        market.set_price(100.0);
        let round = engine.start_round(user_id, sym, 10.0, 100, Some("S1 · MICROFM".to_string()));
        let side = if idx % 3 == 0 {
            ArenaActionType::Short
        } else {
            ArenaActionType::Long
        };
        engine
            .execute_action(user_id, round.round_id, side, ActionOptions::default())
            .unwrap();
        clock.advance(2.0);
        // NVDA-USDT has positive edge -> GO; ETH-USDT loses -> NO-GO.
        let exit_px = if sym == "NVDA-USDT" {
            if side == ArenaActionType::Long {
                100.4
            } else {
                99.6
            }
        } else if side == ArenaActionType::Long {
            99.8
        } else {
            100.2
        };
        market.set_price(exit_px);
        engine
            .execute_action(
                user_id,
                round.round_id,
                ArenaActionType::Close,
                ActionOptions {
                    actor: Some("S1 · MICROFM".to_string()),
                    ..ActionOptions::default()
                },
            )
            .unwrap();
    }

    // Save atomically to disk and hydrate into a fresh ArenaEngine
    let exported = engine.export_all_persisted_state();
    store.save_atomic(exported).unwrap();
    assert!(json_path.exists());

    let loaded = store.load().unwrap().expect("snapshot must exist");
    let (restarted, _clock2, _market2) = engine_with_clock(100.0, 0.1, 1_798_700_000.0);
    restarted.hydrate_persisted_states(loaded.users.into_values().collect());

    let restored_policy = restarted.get_policy(user_id);
    assert_eq!(restored_policy.policy_version, 4);
    assert_eq!(restored_policy.symbol, "NVDA-USDT");
    assert_eq!(restored_policy.microfm_threshold, 0.77);
    assert_eq!(restored_policy.tp_roe_pct, 55.0);

    let restored_triggers = restarted.get_triggers(user_id);
    assert!(restored_triggers.enabled);
    assert_eq!(restored_triggers.version, 1);
    assert_eq!(restored_triggers.long_when.as_deref(), Some("flow > 0.15"));

    let sb = restarted.get_scoreboard(user_id, 500);
    assert_eq!(sb.starting_bankroll_usdt, 1000.0);
    assert!((sb.account_equity_usdt - (1000.0 + sb.cumulative_pnl_usdt)).abs() < 0.01);
    assert_eq!(sb.rounds_played, 505);
    assert_eq!(sb.trade_history.len(), 500);
    // All 10 canonical SNIPED arenas are always returned in unified single-ledger breakdown
    assert_eq!(sb.arenas.len(), 72);
    assert_eq!(
        sb.arenas.iter().map(|a| a.rounds).sum::<u32>(),
        505,
        "lifetime per-arena round counts must survive 500 attribution truncation"
    );
    let sum_arena_pnl: f64 = sb.arenas.iter().map(|a| a.net_pnl_usdt).sum();
    assert!(
        (sum_arena_pnl - sb.cumulative_pnl_usdt).abs() < 1e-6,
        "sum of per-arena net_pnl_usdt ({sum_arena_pnl}) must strictly equal cumulative_pnl_usdt ({})",
        sb.cumulative_pnl_usdt
    );
    let nvda = sb.arenas.iter().find(|r| r.symbol == "NVDA-USDT").unwrap();
    assert_eq!(nvda.fee_group, "C");
    assert_eq!(nvda.samples, 253);
    assert!(nvda.trading_days >= 3.0);
    assert!(nvda.net_ev_usdt > 0.0);
    assert!(nvda.bootstrap_p05_usdt.unwrap() > 0.0);
    assert!(
        nvda.gates.samples_200
            && nvda.gates.days_3
            && nvda.gates.positive_ev
            && nvda.gates.positive_p05
    );
    assert_eq!(nvda.status, "GO");

    let eth = sb.arenas.iter().find(|r| r.symbol == "ETH-USDT").unwrap();
    assert_eq!(eth.samples, 252);
    assert!(eth.net_ev_usdt < 0.0);
    assert!(eth.max_drawdown_pct > 0.0);
    assert_eq!(eth.status, "NO-GO");

    let zec = sb.arenas.iter().find(|r| r.symbol == "ZEC-USDT").unwrap();
    assert_eq!(zec.samples, 0);
    assert_eq!(zec.trading_days, 0.0);
    assert_eq!(zec.bootstrap_p05_usdt, None);
    assert_eq!(zec.net_pnl_usdt, 0.0);
    assert_eq!(zec.status, "NO-GO");

    assert!(sb
        .trade_history
        .iter()
        .all(|row| row.direction == "LONG" || row.direction == "SHORT"));

    // Next started round continues monotonically past 505
    let next_round = restarted.start_round(user_id, "NVDA-USDT", 10.0, 100, None);
    assert!(next_round.round_number > 505);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn all_72_symbols_run_concurrently_for_same_user_without_interrupting_each_other() {
    use sniped_core::Symbol;

    let (engine, clock, market) = engine_with_clock(500.0, 0.25, 1_798_500_000.0);
    let user_id = uuid::Uuid::new_v4();

    // Start concurrent rounds across all 72 OMD-72 symbols and open alternating LONG/SHORT positions.
    let mut round_ids = std::collections::HashMap::new();
    for (idx, sym) in Symbol::ARENA_MARKETS.iter().enumerate() {
        let sym_str = sym.as_str();
        let snap = engine.start_round(
            user_id,
            sym_str,
            10.0,
            100,
            Some("S1 · MICROFM".to_string()),
        );
        assert_eq!(snap.symbol, sym_str);
        assert_eq!(snap.status, ArenaRoundStatus::Running);
        round_ids.insert(sym_str.to_string(), snap.round_id);

        let action = if idx % 2 == 0 {
            ArenaActionType::Long
        } else {
            ArenaActionType::Short
        };
        let acted = engine
            .execute_action_for_symbol(user_id, Some(sym_str), action, ActionOptions::default())
            .unwrap();
        assert_eq!(acted.symbol, sym_str);
        assert_eq!(acted.trade_count, 1);
    }

    // user_active_symbol defaults to the most recently started symbol when symbol is omitted.
    let expected_last_active = Symbol::ARENA_MARKETS.last().map(|s| s.as_str()).unwrap();
    let fallback_active = engine.get_active_round(user_id, false).unwrap();
    assert_eq!(fallback_active.symbol, expected_last_active);

    // Advance clock 12s and verify all 72 symbol rounds are STILL RUNNING concurrently with independent timers & positions!
    clock.advance(12.0);
    market.set_price(501.0);
    for (idx, sym) in Symbol::ARENA_MARKETS.iter().enumerate() {
        let sym_str = sym.as_str();
        let snap = engine
            .get_active_round_for_symbol(user_id, Some(sym_str), false)
            .expect("each of the 72 symbols must retain its own active round");
        assert_eq!(snap.round_id, round_ids[sym_str]);
        assert_eq!(snap.status, ArenaRoundStatus::Running);
        assert_eq!(snap.remaining_seconds, 48.0);
        let expected_side = if idx % 2 == 0 {
            ArenaPositionSide::Long
        } else {
            ArenaPositionSide::Short
        };
        assert_eq!(snap.position_side, expected_side);
    }

    // Close ZEC-USDT and restart BTC-USDT; verify the other 70 symbols remain untouched and RUNNING with open positions!
    let closed_zec = engine
        .execute_action_for_symbol(
            user_id,
            Some("ZEC-USDT"),
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(closed_zec.symbol, "ZEC-USDT");
    assert_eq!(closed_zec.position_side, ArenaPositionSide::Flat);

    let restarted_btc = engine.start_round(user_id, "BTC-USDT", 5.0, 50, None);
    assert_ne!(restarted_btc.round_id, round_ids["BTC-USDT"]);
    assert_eq!(restarted_btc.initial_margin, 5.0);

    for sym in Symbol::ARENA_MARKETS {
        let sym_str = sym.as_str();
        if sym_str == "ZEC-USDT" || sym_str == "BTC-USDT" {
            continue;
        }
        let snap = engine
            .get_active_round_for_symbol(user_id, Some(sym_str), false)
            .unwrap();
        assert_eq!(snap.round_id, round_ids[sym_str]);
        assert_eq!(snap.status, ArenaRoundStatus::Running);
        assert_ne!(snap.position_side, ArenaPositionSide::Flat);
    }

    let sb = engine.get_scoreboard(user_id, 500);
    assert_eq!(sb.arenas.len(), 72);
    assert_eq!(sb.rounds_played, 1);
    let sum_pnl: f64 = sb.arenas.iter().map(|r| r.net_pnl_usdt).sum();
    assert!((sum_pnl - sb.cumulative_pnl_usdt).abs() < 1e-6);
}

#[test]
fn leaderboard_ranks_settled_players_before_zero_round_newcomers_computes_payoff_pf_dd_and_hydrates_legacy_attributions(
) {
    use sniped_arena::{
        infer_ai_identity_tag, normalize_actor_tag, ArenaLeaderboardPlayerSeed,
        ArenaRoundAttribution, PersistedPlayerStats, PersistedUserArenaState,
    };

    assert_eq!(
        normalize_actor_tag("MICROFM-V4R2-SUI-USDT").as_deref(),
        Some("MICROFM-V4R2")
    );
    assert_eq!(
        normalize_actor_tag("MESOMICRO-V2-HYPE").as_deref(),
        Some("MESOMICRO-V2")
    );
    assert_eq!(
        normalize_actor_tag("mesomicro_v2_btc_usdt").as_deref(),
        Some("MESOMICRO_V2")
    );
    assert_eq!(
        normalize_actor_tag("S2 · GEMINI").as_deref(),
        Some("S2 · GEMINI")
    );
    assert_eq!(
        infer_ai_identity_tag("MESOMICRO-V2", "mesomicro_v2").as_deref(),
        Some("MESOMICRO-V2")
    );
    assert_eq!(
        infer_ai_identity_tag("mcpverify20261227111217", "mcpverify20261227111217"),
        None
    );

    let (engine, clock, market) = engine_with_clock(100.0, 0.2, 1_798_800_000.0);
    let v4r2_id = uuid::Uuid::new_v4();
    let losing_trader_id = uuid::Uuid::new_v4();
    let mesomicro_id = uuid::Uuid::new_v4();
    let dormant_id = uuid::Uuid::new_v4();

    // 1. Simulate legacy persisted user (pre-leaderboard schema: gross_profit/gross_loss/account_dd = 0,
    //    only attributions + cumulative_pnl present) to verify startup backfill accuracy.
    //    Chronological settlements: +$12.00 (eq 1012), -$6.00 (eq 1006 -> dd = 6/1012 = 0.59%), +$18.00 (eq 1024).
    //    Gross profit = $30.00 (2 wins -> AvgWin = $15.00), Gross loss = $6.00 (1 loss -> AvgLoss = $6.00).
    //    Payoff ratio = 15.0 / 6.0 = 2.50; Profit factor = 30.0 / 6.0 = 5.00; Cumulative Net PnL = +$24.00.
    let legacy_state = PersistedUserArenaState {
        user_id: v4r2_id,
        policy: None,
        triggers: None,
        stats: PersistedPlayerStats {
            rounds_started: 3,
            rounds_played: 3,
            wins: 2,
            losses: 1,
            win_streak: 1,
            cumulative_pnl: 24.0,
            cumulative_fees: 0.45,
            ..PersistedPlayerStats::default()
        },
        attributions: vec![
            ArenaRoundAttribution {
                round_number: 3,
                symbol: "NVDA-USDT".to_string(),
                direction: "LONG".to_string(),
                outcome: "WIN".to_string(),
                end_reason: "AGENT_CLOSE".to_string(),
                initial_margin: 10.0,
                base_leverage: 100,
                net_pnl: 18.0,
                net_roe_pct: 180.0,
                mfe_roe_pct: 190.0,
                mae_roe_pct: -5.0,
                trade_count: 1,
                hold_seconds: 15.0,
                actor: "MICROFM-V4R2-NVDA-USDT".to_string(),
                policy_version: 2,
                settled_at: "2026-12-29T10:15:00+00:00".to_string(),
            },
            ArenaRoundAttribution {
                round_number: 2,
                symbol: "SUI-USDT".to_string(),
                direction: "SHORT".to_string(),
                outcome: "LOSS".to_string(),
                end_reason: "AGENT_CLOSE".to_string(),
                initial_margin: 10.0,
                base_leverage: 100,
                net_pnl: -6.0,
                net_roe_pct: -60.0,
                mfe_roe_pct: 4.0,
                mae_roe_pct: -65.0,
                trade_count: 1,
                hold_seconds: 22.0,
                actor: "MICROFM-V4R2-SUI-USDT".to_string(),
                policy_version: 2,
                settled_at: "2026-12-29T10:10:00+00:00".to_string(),
            },
            ArenaRoundAttribution {
                round_number: 1,
                symbol: "ETH-USDT".to_string(),
                direction: "LONG".to_string(),
                outcome: "WIN".to_string(),
                end_reason: "TARGET_HIT".to_string(),
                initial_margin: 10.0,
                base_leverage: 100,
                net_pnl: 12.0,
                net_roe_pct: 120.0,
                mfe_roe_pct: 120.0,
                mae_roe_pct: -2.0,
                trade_count: 1,
                hold_seconds: 11.0,
                actor: "MICROFM-V4R2-ETH-USDT".to_string(),
                policy_version: 2,
                settled_at: "2026-12-29T10:05:00+00:00".to_string(),
            },
        ],
        updated_at: "2026-12-29T10:15:01+00:00".to_string(),
    };
    engine.hydrate_persisted_states(vec![legacy_state]);

    // 2. Second player settles 1 live losing round -> equity drops below $1,000.00,
    //    yet must STILL outrank 0-round newcomers sitting at untouched $1,000.00!
    market.set_price(100.0);
    let lose_round = engine.start_round(losing_trader_id, "ETH-USDT", 10.0, 100, None);
    engine
        .execute_action(
            losing_trader_id,
            lose_round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    clock.advance(4.0);
    market.set_price(99.5);
    engine
        .execute_action(
            losing_trader_id,
            lose_round.round_id,
            ArenaActionType::Close,
            ActionOptions::default(),
        )
        .unwrap();

    // 3. Newly launched MESOMICRO-V2 connects 3 active symbols (0 settled rounds yet).
    for sym in ["BTC-USDT", "ETH-USDT", "SOL-USDT"] {
        let _ = engine.get_active_round_for_symbol(mesomicro_id, Some(sym), true);
    }

    let seeds = vec![
        ArenaLeaderboardPlayerSeed {
            user_id: dormant_id,
            username: "btczecverify".to_string(),
            display_name: "btczecverify".to_string(),
            created_at: Some("2026-12-26T15:00:00+00:00".to_string()),
        },
        ArenaLeaderboardPlayerSeed {
            user_id: mesomicro_id,
            username: "mesomicro_v2".to_string(),
            display_name: "MESOMICRO-V2".to_string(),
            created_at: Some("2026-12-29T11:55:00+00:00".to_string()),
        },
        ArenaLeaderboardPlayerSeed {
            user_id: losing_trader_id,
            username: "human_pilot".to_string(),
            display_name: "Human Pilot".to_string(),
            created_at: Some("2026-12-28T09:00:00+00:00".to_string()),
        },
        ArenaLeaderboardPlayerSeed {
            user_id: v4r2_id,
            username: "tinzleung".to_string(),
            display_name: "tinzleung".to_string(),
            created_at: Some("2026-12-25T08:00:00+00:00".to_string()),
        },
    ];

    let lb = engine.get_leaderboard(&seeds, Some(mesomicro_id));
    assert_eq!(lb.total_players, 4);
    assert_eq!(lb.active_players, 3);
    assert_eq!(lb.entries.len(), 4);

    // Rank 1: tinzleung (MICROFM-V4R2)
    let r1 = &lb.entries[0];
    assert_eq!(r1.rank, 1);
    assert_eq!(r1.user_id, v4r2_id);
    assert!(!r1.is_self);
    assert_eq!(r1.initial_capital, 1000.0);
    assert_eq!(r1.current_equity, 1024.0);
    assert_eq!(r1.cumulative_net_pnl, 24.0);
    assert_eq!(r1.roi_pct, 2.4);
    assert_eq!(r1.total_rounds, 3);
    assert_eq!(r1.wins, 2);
    assert_eq!(r1.losses, 1);
    assert_eq!(r1.win_rate_pct, 66.7);
    assert_eq!(r1.payoff_ratio, Some(2.5));
    assert_eq!(r1.profit_factor, Some(5.0));
    assert_eq!(r1.max_dd_pct, 0.59);
    assert_eq!(r1.net_ev_usd, 8.0);
    assert_eq!(r1.active_arenas, 3);
    assert_eq!(r1.actor_tags, vec!["MICROFM-V4R2".to_string()]);
    assert_eq!(
        r1.last_settled_at.as_deref(),
        Some("2026-12-29T10:15:00+00:00")
    );

    // Rank 2: human_pilot (settled rounds > 0 outranks 0-round accounts even with < $1,000 equity)
    let r2 = &lb.entries[1];
    assert_eq!(r2.rank, 2);
    assert_eq!(r2.user_id, losing_trader_id);
    assert_eq!(r2.total_rounds, 1);
    assert!(r2.current_equity < 1000.0);
    assert_eq!(r2.payoff_ratio, None);
    assert_eq!(r2.profit_factor, Some(0.0));
    assert!(r2.max_dd_pct > 0.0);

    // Rank 3: MESOMICRO-V2 (0 settled rounds, 3 active running arenas, self-marked)
    let r3 = &lb.entries[2];
    assert_eq!(r3.rank, 3);
    assert_eq!(r3.user_id, mesomicro_id);
    assert!(r3.is_self);
    assert_eq!(r3.display_name, "MESOMICRO-V2");
    assert_eq!(r3.current_equity, 1000.0);
    assert_eq!(r3.cumulative_net_pnl, 0.0);
    assert_eq!(r3.total_rounds, 0);
    assert_eq!(r3.payoff_ratio, None);
    assert_eq!(r3.profit_factor, None);
    assert_eq!(r3.active_arenas, 3);
    assert_eq!(r3.actor_tags, vec!["MESOMICRO-V2".to_string()]);
    assert_eq!(r3.last_settled_at, None);

    // Rank 4: dormant 0-round account still present on board
    let r4 = &lb.entries[3];
    assert_eq!(r4.rank, 4);
    assert_eq!(r4.user_id, dormant_id);
    assert_eq!(r4.total_rounds, 0);
    assert_eq!(r4.active_arenas, 0);
    assert!(r4.actor_tags.is_empty());

    // Player drill-down returns complete 72-arena breakdown + trade history
    let drill = engine.get_player_scoreboard(&seeds[3], Some(mesomicro_id), 500);
    assert_eq!(drill.user_id, v4r2_id);
    assert_eq!(drill.username, "tinzleung");
    assert!(!drill.is_self);
    assert_eq!(drill.scoreboard.arenas.len(), 72);
    assert_eq!(drill.scoreboard.trade_history.len(), 3);
    assert_eq!(drill.scoreboard.payoff_ratio, Some(2.5));
    assert_eq!(drill.scoreboard.profit_factor, Some(5.0));
}

#[test]
fn extend_resets_60s_timer_zero_fee_zero_add_tracks_cumulative_hold_and_enforces_3600s_cap() {
    let (engine, clock, market) = engine_with_clock(1000.0, 0.2, 5000.0);
    market.set_bbo(999.5, 1000.5);
    let user_id = uuid::Uuid::new_v4();

    // 1. EXTEND on Flat position is a safe no-op without corrupting the round.
    let round = engine.start_round(user_id, "ETH-USDT", 10.0, 100, None);
    let flat_ext = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Extend,
            ActionOptions {
                actor: Some("MESOMICRO-V2-ETH".to_string()),
                confidence: Some(0.90),
                reason: Some("flat-noop".to_string()),
                ..ActionOptions::default()
            },
        )
        .unwrap();
    assert_eq!(flat_ext.status, ArenaRoundStatus::Running);
    assert_eq!(flat_ext.position_side, ArenaPositionSide::Flat);
    assert_eq!(flat_ext.position_stacks, 0);
    assert_eq!(flat_ext.fees_paid, 0.0);
    assert_eq!(flat_ext.trade_count, 0);
    assert_eq!(flat_ext.remaining_seconds, 60.0);
    assert!(!flat_ext
        .events
        .iter()
        .any(|ev| ev.message.contains("EXTEND · HOLD TIMER RESET")));

    // 2. Open 1x LONG ($10 @ 100x = $1000 notional, $0.15 entry fee), hold across five 60s renewals to 296.0s.
    let opened = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Long,
            ActionOptions {
                actor: Some("MESOMICRO-V2-ETH".to_string()),
                confidence: Some(0.88),
                reason: Some("arm5_entry".to_string()),
                ..ActionOptions::default()
            },
        )
        .unwrap();
    assert_eq!(opened.position_side, ArenaPositionSide::Long);
    assert_eq!(opened.position_stacks, 1);
    assert_eq!(opened.entry_price, Some(1000.5));
    assert_eq!(opened.initial_margin, 10.0);
    assert_eq!(opened.fees_paid, 0.15);
    assert_eq!(opened.trade_count, 1);
    let features = compute_arena_features(&opened);
    assert!(features.valid_actions.contains(&"EXTEND".to_string()));

    // Advance 52s x 5 = 260s via EXTEND, then 36s more = 296.0s total cumulative hold.
    for step in 1..=5 {
        clock.advance(52.0);
        let pre = engine.get_round(user_id, round.round_id).unwrap();
        assert_eq!(pre.remaining_seconds, 8.0);
        let extended = engine
            .execute_action(
                user_id,
                round.round_id,
                ArenaActionType::Extend,
                ActionOptions {
                    actor: Some("MESOMICRO-V2-ETH".to_string()),
                    confidence: Some(0.90),
                    reason: Some(format!("ARM5_EXTEND_60S #{step}")),
                    ..ActionOptions::default()
                },
            )
            .unwrap();
        assert_eq!(extended.status, ArenaRoundStatus::Running);
        assert_eq!(extended.remaining_seconds, 60.0);
        assert_eq!(extended.position_stacks, 1);
        assert_eq!(extended.entry_price, Some(1000.5));
        assert_eq!(extended.initial_margin, 10.0);
        assert_eq!(extended.balance, opened.balance);
        assert_eq!(extended.fees_paid, 0.15);
        assert_eq!(extended.trade_count, 1);
        assert!(extended.events[0].message.contains(
            "[MESOMICRO-V2-ETH 90%] EXTEND · HOLD TIMER RESET 60.0s (1x · $0.00 FEE) · ARM5_EXTEND_60S"
        ));
    }

    clock.advance(36.0);
    market.set_bbo(1003.5, 1004.5);
    let closed = engine
        .execute_action(
            user_id,
            round.round_id,
            ArenaActionType::Close,
            ActionOptions {
                actor: Some("MESOMICRO-V2-ETH".to_string()),
                confidence: Some(0.94),
                reason: Some("ARM5_TRAIL_STOP".to_string()),
                ..ActionOptions::default()
            },
        )
        .unwrap();
    assert_eq!(closed.position_side, ArenaPositionSide::Flat);
    let attrs = engine.get_recent_attributions(user_id, 5);
    assert_eq!(attrs.len(), 1);
    assert_eq!(attrs[0].hold_seconds, 296.0);
    assert_eq!(attrs[0].trade_count, 1);
    assert_eq!(attrs[0].end_reason, "AGENT_CLOSE");

    // 3. Also verify COMBO cumulative hold_seconds & MAX_TOTAL_HOLD_SECONDS = 3600.0s physical TimeUp cap.
    let cap_round = engine.start_round(user_id, "SOL-USDT", 10.0, 100, None);
    market.set_bbo(199.9, 200.1);
    engine
        .execute_action(
            user_id,
            cap_round.round_id,
            ArenaActionType::Long,
            ActionOptions::default(),
        )
        .unwrap();
    // 71 EXTENDs every 50s -> 3550.0s cumulative hold.
    for _ in 0..71 {
        clock.advance(50.0);
        let snap = engine
            .execute_action(
                user_id,
                cap_round.round_id,
                ArenaActionType::Extend,
                ActionOptions::default(),
            )
            .unwrap();
        assert_eq!(snap.status, ArenaRoundStatus::Running);
        assert_eq!(snap.position_stacks, 1);
        assert_eq!(snap.fees_paid, 0.15);
    }
    // At 3595.0s, calling EXTEND cannot push remaining_seconds past the 3600.0s hard total cap (only 5.0s left).
    clock.advance(45.0);
    let near_cap = engine
        .execute_action(
            user_id,
            cap_round.round_id,
            ArenaActionType::Extend,
            ActionOptions::default(),
        )
        .unwrap();
    assert_eq!(near_cap.status, ArenaRoundStatus::Running);
    assert_eq!(near_cap.remaining_seconds, 5.0);

    // Reaching 3600.0s triggers clean TimeUp settlement with hold_seconds == 3600.0.
    clock.advance(5.0);
    let settled = engine.get_round(user_id, cap_round.round_id).unwrap();
    assert_ne!(settled.status, ArenaRoundStatus::Running);
    assert_eq!(settled.end_reason, Some(ArenaEndReason::TimeUp));
    assert_eq!(settled.remaining_seconds, 0.0);
    let sol_attrs = engine.get_recent_attributions_for_symbol(user_id, Some("SOL-USDT"), 5);
    assert_eq!(sol_attrs.len(), 1);
    assert_eq!(sol_attrs[0].end_reason, "TIME_UP");
    assert_eq!(sol_attrs[0].hold_seconds, 3600.0);
    assert_eq!(sol_attrs[0].trade_count, 1);
}
