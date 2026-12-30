//! Per-symbol live candle ring buffers and BBO/ticker state.

use std::collections::BTreeMap;
use std::time::Instant;

use chrono::{DateTime, Utc};
use sniped_core::{round_to, BboSnapshot, CandleBar};

pub const MAX_CANDLE_SECONDS: i64 = 600;
const MAX_CANDLE_BUCKET_SLACK: usize = 30;
const MAX_BBO_BUCKET_SLACK: usize = 120;
const BBO_EXTRA_SECONDS: i64 = 60;

/// Aggregate of live trade/ticker prices for one second.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandleBucket {
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub buy_vol: f64,
    pub sell_vol: f64,
}

/// A BBO bucket is simply a timestamped best bid/offer snapshot.
pub type BboBucket = BboSnapshot;

/// Latest WS ticker quote with local receive timestamp for freshness checks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickerSnapshot {
    pub price: f64,
    pub volume: f64,
    pub ts_ms: i64,
    pub observed: Instant,
}

/// Raw ticker quote fields (price plus optional top-of-book quantities).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickerQuote {
    pub price: f64,
    pub volume: f64,
    pub ts_ms: i64,
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub bid_qty: Option<f64>,
    pub ask_qty: Option<f64>,
}

#[derive(Debug, Clone, Copy)]
struct StampedBbo {
    bbo: BboSnapshot,
    observed: Instant,
}

/// Format epoch seconds as `YYYY-MM-DDTHH:MM:SSZ` without strftime format parsing overhead.
pub fn format_epoch_utc(epoch_secs: i64) -> String {
    if (0..=253_402_300_799).contains(&epoch_secs) {
        let days = epoch_secs.div_euclid(86_400);
        let sod = epoch_secs.rem_euclid(86_400) as u32;
        let hour = sod / 3_600;
        let rem = sod % 3_600;
        let min = rem / 60;
        let sec = rem % 60;

        // Howard Hinnant's civil_from_days algorithm (proleptic Gregorian calendar).
        let z = days + 719_468;
        let era = z.div_euclid(146_097);
        let doe = (z - era * 146_097) as u32;
        let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
        let mut y = (yoe as i64) + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        if m <= 2 {
            y += 1;
        }
        let year = y as u32;
        let mut buf = [0u8; 20];
        buf[0] = b'0' + ((year / 1000) % 10) as u8;
        buf[1] = b'0' + ((year / 100) % 10) as u8;
        buf[2] = b'0' + ((year / 10) % 10) as u8;
        buf[3] = b'0' + (year % 10) as u8;
        buf[4] = b'-';
        buf[5] = b'0' + ((m / 10) % 10) as u8;
        buf[6] = b'0' + (m % 10) as u8;
        buf[7] = b'-';
        buf[8] = b'0' + ((d / 10) % 10) as u8;
        buf[9] = b'0' + (d % 10) as u8;
        buf[10] = b'T';
        buf[11] = b'0' + ((hour / 10) % 10) as u8;
        buf[12] = b'0' + (hour % 10) as u8;
        buf[13] = b':';
        buf[14] = b'0' + ((min / 10) % 10) as u8;
        buf[15] = b'0' + (min % 10) as u8;
        buf[16] = b':';
        buf[17] = b'0' + ((sec / 10) % 10) as u8;
        buf[18] = b'0' + (sec % 10) as u8;
        buf[19] = b'Z';
        return String::from_utf8(buf.to_vec()).expect("valid ascii timestamp");
    }
    DateTime::<Utc>::from_timestamp(epoch_secs, 0)
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_else(|| "1970-01-01T00:00:00Z".to_string())
}

/// Mutable per-symbol market state; always accessed under a short mutex guard.
#[derive(Debug, Default)]
pub struct SymbolState {
    buckets: BTreeMap<i64, CandleBucket>,
    bbo_buckets: BTreeMap<i64, BboBucket>,
    latest_bbo: Option<StampedBbo>,
    latest_ticker: Option<TickerSnapshot>,
}

impl SymbolState {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bucket_count(&self) -> usize {
        self.buckets.len()
    }

    fn prune_buckets(&mut self, sec_epoch: i64) {
        if self.buckets.len() > MAX_CANDLE_SECONDS as usize + MAX_CANDLE_BUCKET_SLACK {
            let cutoff = sec_epoch - MAX_CANDLE_SECONDS;
            self.buckets.retain(|sec, _| *sec >= cutoff);
        }
    }

    fn prune_bbo_buckets(&mut self, sec_epoch: i64) {
        if self.bbo_buckets.len() > MAX_CANDLE_SECONDS as usize + MAX_BBO_BUCKET_SLACK {
            let cutoff = sec_epoch - MAX_CANDLE_SECONDS - BBO_EXTRA_SECONDS;
            self.bbo_buckets.retain(|sec, _| *sec >= cutoff);
        }
    }

    /// Upsert a second bucket with a price and optional buy/sell volume.
    pub fn upsert_candle(&mut self, sec_epoch: i64, price: f64, buy_vol: f64, sell_vol: f64) {
        if !price.is_finite() || price <= 0.0 {
            return;
        }
        match self.buckets.get_mut(&sec_epoch) {
            Some(bucket) => {
                if price > bucket.high {
                    bucket.high = price;
                }
                if price < bucket.low {
                    bucket.low = price;
                }
                bucket.close = price;
                bucket.buy_vol += buy_vol.max(0.0);
                bucket.sell_vol += sell_vol.max(0.0);
            }
            None => {
                self.buckets.insert(
                    sec_epoch,
                    CandleBucket {
                        open: price,
                        high: price,
                        low: price,
                        close: price,
                        buy_vol: buy_vol.max(0.0),
                        sell_vol: sell_vol.max(0.0),
                    },
                );
            }
        }
        self.prune_buckets(sec_epoch);
    }

    /// Store a validated BBO snapshot for a given second and mark it live.
    pub fn upsert_bbo(&mut self, sec_epoch: i64, bbo: BboSnapshot, observed: Instant) {
        if !bbo.bid.is_finite()
            || !bbo.ask.is_finite()
            || bbo.bid <= 0.0
            || bbo.ask <= 0.0
            || bbo.ask < bbo.bid
        {
            return;
        }
        let sanitized = BboSnapshot {
            bid: bbo.bid,
            ask: bbo.ask,
            bid_qty: if bbo.bid_qty.is_finite() {
                bbo.bid_qty.max(0.0)
            } else {
                0.0
            },
            ask_qty: if bbo.ask_qty.is_finite() {
                bbo.ask_qty.max(0.0)
            } else {
                0.0
            },
            ts_ms: bbo.ts_ms,
        };
        self.bbo_buckets.insert(sec_epoch, sanitized);
        self.latest_bbo = Some(StampedBbo {
            bbo: sanitized,
            observed,
        });
        self.prune_bbo_buckets(sec_epoch);
    }

    /// Apply a ticker quote (price is always recorded; BBO recorded when valid).
    pub fn record_ticker(&mut self, quote: TickerQuote, observed: Instant) {
        if !quote.price.is_finite() || quote.price <= 0.0 || quote.ts_ms <= 0 {
            return;
        }
        self.latest_ticker = Some(TickerSnapshot {
            price: quote.price,
            volume: if quote.volume.is_finite() {
                quote.volume
            } else {
                0.0
            },
            ts_ms: quote.ts_ms,
            observed,
        });
        let sec_epoch = quote.ts_ms / 1000;
        self.upsert_candle(sec_epoch, quote.price, 0.0, 0.0);
        if let (Some(bid), Some(ask)) = (quote.bid, quote.ask) {
            self.upsert_bbo(
                sec_epoch,
                BboSnapshot {
                    bid,
                    ask,
                    bid_qty: quote.bid_qty.unwrap_or(0.0),
                    ask_qty: quote.ask_qty.unwrap_or(0.0),
                    ts_ms: quote.ts_ms,
                },
                observed,
            );
        }
    }

    /// Apply one trade fill to the second bucket.
    pub fn record_trade(&mut self, price: f64, size: f64, is_buy: bool, ts_ms: i64) {
        if !price.is_finite() || price <= 0.0 || ts_ms <= 0 {
            return;
        }
        let size = if size.is_finite() { size.abs() } else { 0.0 };
        let sec_epoch = ts_ms / 1000;
        if is_buy {
            self.upsert_candle(sec_epoch, price, size, 0.0);
        } else {
            self.upsert_candle(sec_epoch, price, 0.0, size);
        }
    }

    /// Apply a books1/books row with Python-compatible prev-level fallback.
    pub fn record_books(
        &mut self,
        sec_epoch: i64,
        bid: Option<f64>,
        ask: Option<f64>,
        bid_qty: Option<f64>,
        ask_qty: Option<f64>,
        observed: Instant,
    ) {
        let prev = self.latest_bbo.map(|stamped| stamped.bbo);
        let mut bid = bid;
        let mut ask = ask;
        let mut bid_qty = bid_qty;
        let mut ask_qty = ask_qty;
        if bid.is_none() {
            if let Some(prev) = prev {
                bid = Some(prev.bid);
                bid_qty = Some(prev.bid_qty);
            }
        }
        if ask.is_none() {
            if let Some(prev) = prev {
                ask = Some(prev.ask);
                ask_qty = Some(prev.ask_qty);
            }
        }
        if bid_qty.is_none() {
            if let Some(prev) = prev {
                if bid == Some(prev.bid) {
                    bid_qty = Some(prev.bid_qty);
                }
            }
        }
        if ask_qty.is_none() {
            if let Some(prev) = prev {
                if ask == Some(prev.ask) {
                    ask_qty = Some(prev.ask_qty);
                }
            }
        }
        if let (Some(bid), Some(ask)) = (bid, ask) {
            self.upsert_bbo(
                sec_epoch,
                BboSnapshot {
                    bid,
                    ask,
                    bid_qty: bid_qty.unwrap_or(0.0),
                    ask_qty: ask_qty.unwrap_or(0.0),
                    ts_ms: sec_epoch * 1000,
                },
                observed,
            );
        }
    }

    /// Return the freshest live BBO if newer than `stale_after`.
    pub fn fresh_bbo(&self, stale_after: std::time::Duration) -> Option<BboSnapshot> {
        let stamped = self.latest_bbo?;
        if stamped.observed.elapsed() <= stale_after {
            Some(stamped.bbo)
        } else {
            None
        }
    }

    /// Age in milliseconds of the latest received BBO, if any.
    pub fn latest_bbo_age_ms(&self) -> Option<i64> {
        self.latest_bbo
            .map(|stamped| stamped.observed.elapsed().as_millis().min(i64::MAX as u128) as i64)
    }

    /// `(fresh, age_ms)` freshness status for the latest BBO.
    pub fn bbo_freshness(&self, stale_after: std::time::Duration) -> (bool, Option<i64>) {
        let age_ms = self.latest_bbo_age_ms();
        let fresh = self
            .latest_bbo
            .is_some_and(|stamped| stamped.observed.elapsed() <= stale_after);
        (fresh, age_ms)
    }

    /// Return the freshest ticker quote if newer than `stale_after`.
    pub fn fresh_ticker(&self, stale_after: std::time::Duration) -> Option<TickerSnapshot> {
        let ticker = self.latest_ticker?;
        if ticker.observed.elapsed() <= stale_after {
            Some(ticker)
        } else {
            None
        }
    }

    /// Build continuous 1s candles ending at `max(last_bucket, now_sec)`.
    ///
    /// Every bar's `open` is pinned to the previous bar's `close`; missing
    /// seconds are forward-filled as flat zero-volume bars. The last seen BBO
    /// is carried forward into each bar.
    pub fn build_continuous(&self, count: usize, now_sec: i64) -> Vec<CandleBar> {
        if self.buckets.is_empty() {
            return Vec::new();
        }
        let count = count.max(1);
        let first_key = *self.buckets.keys().next().unwrap_or(&0);
        let last_key = *self.buckets.keys().next_back().unwrap_or(&0);
        let end_sec = last_key.max(now_sec);
        let start_sec = first_key.max(end_sec - count as i64 + 1);

        let mut prev_close: Option<f64> = self
            .buckets
            .range(..start_sec)
            .next_back()
            .map(|(_, bucket)| bucket.close);
        let mut last_bbo: Option<BboSnapshot> = self
            .bbo_buckets
            .range(..=start_sec)
            .next_back()
            .map(|(_, bbo)| *bbo);

        let cap = (end_sec - start_sec + 1).max(1) as usize;
        let mut out = Vec::with_capacity(cap.min(count + 1));
        for sec in start_sec..=end_sec {
            let (open, high, low, close, volume, flow) = if let Some(raw) = self.buckets.get(&sec) {
                let open = prev_close.unwrap_or(raw.open);
                let high = raw.high.max(open);
                let low = raw.low.min(open);
                let close = raw.close;
                let total = raw.buy_vol + raw.sell_vol;
                let flow = if total > 0.0 {
                    (raw.buy_vol - raw.sell_vol) / total
                } else {
                    0.0
                };
                prev_close = Some(close);
                (open, high, low, close, total, flow)
            } else if let Some(prev) = prev_close {
                (prev, prev, prev, prev, 0.0, 0.0)
            } else {
                continue;
            };

            if let Some(bbo) = self.bbo_buckets.get(&sec) {
                last_bbo = Some(*bbo);
            }
            out.push(CandleBar {
                open,
                high,
                low,
                close,
                volume,
                flow: flow.clamp(-1.0, 1.0),
                timestamp: format_epoch_utc(sec),
                ts_ns: Some(sec * 1_000_000_000),
                bid: last_bbo.map(|bbo| round_to(bbo.bid, 6)),
                ask: last_bbo.map(|bbo| round_to(bbo.ask, 6)),
                bid_qty: last_bbo.map(|bbo| round_to(bbo.bid_qty, 6)),
                ask_qty: last_bbo.map(|bbo| round_to(bbo.ask_qty, 6)),
            });
        }
        let len = out.len();
        if len > count {
            out.split_off(len - count)
        } else {
            out
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_epoch_utc_matches_chrono_across_leap_years() {
        for &sec in &[
            0i64,
            86_399,
            86_400,
            1_700_000_000,
            1_709_251_199, // 2024-02-29T23:59:59Z
            1_709_251_200, // 2024-03-01T00:00:00Z
            1_798_605_851, // 2026-12-30T04:44:11Z
            2_000_000_000,
        ] {
            let expected = DateTime::<Utc>::from_timestamp(sec, 0)
                .unwrap()
                .format("%Y-%m-%dT%H:%M:%SZ")
                .to_string();
            assert_eq!(format_epoch_utc(sec), expected, "mismatch at sec={sec}");
        }
    }

    #[test]
    fn continuous_1s_open_equals_prev_close_with_gap_fill() {
        let mut state = SymbolState::new();
        let now = Instant::now();
        // 1000: open 100 -> close 101, buy 2 / sell 1
        state.upsert_candle(1000, 100.0, 2.0, 0.0);
        state.upsert_candle(1000, 101.0, 0.0, 1.0);
        state.upsert_bbo(
            1000,
            BboSnapshot {
                bid: 100.9,
                ask: 101.1,
                bid_qty: 5.0,
                ask_qty: 6.0,
                ts_ms: 1_000_000,
            },
            now,
        );
        // Gap at 1001. 1002 raw open is 99.0 but must be pinned to prev close 101.0.
        state.upsert_candle(1002, 99.0, 0.0, 4.0);
        state.upsert_candle(1002, 105.0, 3.0, 0.0);
        // 1003 has a new BBO
        state.upsert_bbo(
            1003,
            BboSnapshot {
                bid: 104.9,
                ask: 105.1,
                bid_qty: 7.0,
                ask_qty: 8.0,
                ts_ms: 1_003_000,
            },
            now,
        );

        let bars = state.build_continuous(6, 1005);
        assert_eq!(bars.len(), 6);
        assert_eq!(
            bars.iter()
                .map(|bar| bar.ts_ns.unwrap() / 1_000_000_000)
                .collect::<Vec<_>>(),
            vec![1000, 1001, 1002, 1003, 1004, 1005]
        );
        for pair in bars.windows(2) {
            assert_eq!(pair[0].close, pair[1].open, "open must equal prev_close");
        }
        // Flat forward-filled gap bar
        assert_eq!(bars[1].open, 101.0);
        assert_eq!(bars[1].close, 101.0);
        assert_eq!(bars[1].volume, 0.0);
        assert_eq!(bars[1].flow, 0.0);
        // Real bucket pinned open, with high/low expanded to include prev_close
        assert_eq!(bars[2].open, 101.0);
        assert_eq!(bars[2].low, 99.0);
        assert_eq!(bars[2].high, 105.0);
        assert_eq!(bars[2].close, 105.0);
        assert_eq!(bars[2].volume, 7.0);
        assert!((bars[2].flow + 1.0 / 7.0).abs() < 1e-12);
        // BBO carried forward then replaced at 1003
        assert_eq!(bars[0].bid, Some(100.9));
        assert_eq!(bars[2].bid, Some(100.9));
        assert_eq!(bars[3].bid, Some(104.9));
        assert_eq!(bars[5].ask_qty, Some(8.0));
        // The first bar uses its own open because no prior close exists
        assert_eq!(bars[0].open, 100.0);
    }

    #[test]
    fn continuous_uses_prev_close_before_window() {
        let mut state = SymbolState::new();
        state.upsert_candle(999, 50.0, 0.0, 0.0);
        state.upsert_candle(1000, 55.0, 0.0, 0.0);
        state.upsert_candle(1001, 60.0, 0.0, 0.0);
        let bars = state.build_continuous(2, 1001);
        assert_eq!(bars.len(), 2);
        // Window starts at 1000, so open is pinned to the 999 close (50.0).
        assert_eq!(bars[0].open, 50.0);
        assert_eq!(bars[0].close, 55.0);
        assert_eq!(bars[1].open, 55.0);
        assert_eq!(bars[1].close, 60.0);
    }

    #[test]
    fn ring_buffer_prunes_old_seconds() {
        let mut state = SymbolState::new();
        for sec in 0..900 {
            state.upsert_candle(sec, 100.0 + sec as f64, 1.0, 0.0);
        }
        assert!(state.bucket_count() <= MAX_CANDLE_SECONDS as usize + MAX_CANDLE_BUCKET_SLACK);
        let bars = state.build_continuous(600, 899);
        assert_eq!(bars.len(), 600);
        for pair in bars.windows(2) {
            assert_eq!(pair[0].close, pair[1].open);
        }
    }

    #[test]
    fn record_trade_updates_flow_and_bbo_fallback() {
        let mut state = SymbolState::new();
        let now = Instant::now();
        state.record_trade(100.0, 3.0, true, 1_000_000);
        state.record_trade(99.5, 1.0, false, 1_000_500);
        let bars = state.build_continuous(1, 1000);
        assert_eq!(bars[0].open, 100.0);
        assert_eq!(bars[0].high, 100.0);
        assert_eq!(bars[0].low, 99.5);
        assert_eq!(bars[0].close, 99.5);
        assert_eq!(bars[0].volume, 4.0);
        assert_eq!(bars[0].flow, 0.5);

        state.record_books(1000, Some(99.4), Some(99.6), Some(10.0), Some(12.0), now);
        // Missing bid/ask fall back to previous BBO
        state.record_books(1001, None, None, None, None, now);
        assert_eq!(
            state
                .fresh_bbo(std::time::Duration::from_secs(10))
                .unwrap()
                .bid,
            99.4
        );
        assert_eq!(state.build_continuous(2, 1001)[1].ask_qty, Some(12.0));
    }
}
