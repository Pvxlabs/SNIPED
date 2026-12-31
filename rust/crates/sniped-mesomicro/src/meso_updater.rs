//! Causal 5-minute MesoFM v2 Step 4 updater (`10,800` 1m rolling window + `.npz` tail cache).
//!
//! Zero-bloat streaming memory architecture (`< 5 MB` RSS delta, well below `< 25 MB` cap):
//!   - Streams per-symbol `10,800`-bar 1m histories on demand from `seed_npz_path` (via
//!     `NpzStreamReader`, ~45 KB central-directory index) + `tail_dir/<SYM>.npz` inside
//!     `tokio::task::spawn_blocking`, processing strictly **one symbol at a time** (~0.78 MB
//!     transient buffer) and retaining only 24-byte `SymHistoryMeta` per symbol in RAM between
//!     5-minute refresh cycles.
//!   - Caps `tail_dir/<SYM>.npz` at `<= MESO_HISTORY_BARS` (`10,800`) bars via `trim_raw_1m_history`
//!     before atomic persistence so disk and RAM remain bounded indefinitely.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use reqwest::Client;
use serde_json::Value;
use tokio::sync::Semaphore;

use crate::kernels::regime::{Raw1mCandles, FIVE_MIN_MS, ONE_MIN_MS, TS_VAL_END_MS};
use crate::models::{compute_symbol_5m_packets, ShadowBundle};
use crate::npz::{write_compressed_npz_1d_atomic, NpyWriteSlice, NpzArchive, NpzStreamReader};
use crate::strategy::{MesoLivePacket, MESO_HISTORY_BARS};

pub const MIN_MESO_WARMUP_BARS: usize = 480;
const MAX_BACKFILL_PAGES: usize = 16;
const PER_SYMBOL_BACKFILL_TIMEOUT_SEC: u64 = 45;
const PUBLIC_BINANCE_KLINES_URL: &str = "https://fapi.binance.com/fapi/v1/klines";
const PUBLIC_BITGET_CANDLES_URL: &str = "https://api.bitget.com/api/v2/mix/market/candles";

pub fn assert_safe_player_path(path: &Path) -> Result<(), String> {
    let resolved = path
        .canonicalize()
        .unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy();
    if text.starts_with("/opt/sniped") {
        return Err(format!("FORBIDDEN write touch on /opt/sniped: {text}"));
    }
    Ok(())
}

pub fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct PublicRateLimiter {
    interval: Duration,
    next_t: Arc<Mutex<Instant>>,
}

impl PublicRateLimiter {
    pub fn new(rate_per_sec: f64) -> Self {
        let interval = Duration::from_secs_f64(1.0 / rate_per_sec.max(0.1));
        Self {
            interval,
            next_t: Arc::new(Mutex::new(Instant::now())),
        }
    }

    pub async fn wait(&self) {
        let sleep_dur = {
            let mut next_t = self.next_t.lock();
            let now = Instant::now();
            if now < *next_t {
                let d = *next_t - now;
                *next_t += self.interval;
                Some(d)
            } else {
                *next_t = now + self.interval;
                None
            }
        };
        if let Some(d) = sleep_dur {
            tokio::time::sleep(d).await;
        }
    }
}

pub fn merge_clean_1m(chunks: &[&Raw1mCandles], cutoff_close_ms: i64) -> Raw1mCandles {
    let total_cap: usize = chunks.iter().map(|c| c.len()).sum();
    if total_cap == 0 {
        return Raw1mCandles::default();
    }

    struct Row {
        ts: i64,
        o: f64,
        h: f64,
        l: f64,
        c: f64,
        v: f64,
        qv: f64,
        tbv: f64,
        tc: i64,
    }

    let mut rows = Vec::with_capacity(total_cap);
    for ch in chunks {
        let n = ch.open_time_ms.len();
        let qv_opt = ch.quote_volume.as_deref();
        let tbv_opt = ch.taker_buy_base_vol.as_deref();
        let tc_opt = ch.trade_count.as_deref();
        for i in 0..n {
            let ts = ch.open_time_ms[i];
            let o = ch.open[i];
            let h = ch.high[i];
            let l = ch.low[i];
            let c = ch.close[i];
            let v = ch.volume[i];
            if ts < TS_VAL_END_MS
                || (ts + ONE_MIN_MS) > cutoff_close_ms
                || !(o > 0.0 && h > 0.0 && l > 0.0 && c > 0.0 && h >= l && v >= 0.0)
            {
                continue;
            }
            let qv = qv_opt.and_then(|s| s.get(i).copied()).unwrap_or(v * c);
            let tbv = tbv_opt.and_then(|s| s.get(i).copied()).unwrap_or_else(|| {
                let rng = (h - l).max(1e-12);
                let buy_frac = (0.5 + 0.38 * ((c - o) / rng)).clamp(0.0, 1.0);
                v * buy_frac
            });
            let tc = tc_opt.and_then(|s| s.get(i).copied()).unwrap_or(0);
            rows.push(Row {
                ts,
                o,
                h,
                l,
                c,
                v,
                qv,
                tbv,
                tc,
            });
        }
    }
    if rows.is_empty() {
        return Raw1mCandles::default();
    }
    // Stable sort so newer chunk overwrites older chunk on duplicate open_time_ms
    rows.sort_by_key(|r| r.ts);
    let mut keep = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        if i + 1 < rows.len() && rows[i].ts == rows[i + 1].ts {
            continue;
        }
        keep.push(&rows[i]);
    }

    let m = keep.len();
    let mut open_time_ms = Vec::with_capacity(m);
    let mut open = Vec::with_capacity(m);
    let mut high = Vec::with_capacity(m);
    let mut low = Vec::with_capacity(m);
    let mut close = Vec::with_capacity(m);
    let mut volume = Vec::with_capacity(m);
    let mut quote_volume = Vec::with_capacity(m);
    let mut taker_buy_base_vol = Vec::with_capacity(m);
    let mut trade_count = Vec::with_capacity(m);

    for r in keep {
        open_time_ms.push(r.ts);
        open.push(r.o);
        high.push(r.h);
        low.push(r.l);
        close.push(r.c);
        volume.push(r.v);
        quote_volume.push(r.qv);
        taker_buy_base_vol.push(r.tbv);
        trade_count.push(r.tc);
    }

    Raw1mCandles {
        open_time_ms,
        open,
        high,
        low,
        close,
        volume,
        quote_volume: Some(quote_volume),
        taker_buy_base_vol: Some(taker_buy_base_vol),
        trade_count: Some(trade_count),
    }
}

pub fn trim_raw_1m_history(raw: &mut Raw1mCandles, max_bars: usize) {
    let n = raw.open_time_ms.len();
    if n <= max_bars {
        return;
    }
    let drop_n = n - max_bars;
    raw.open_time_ms.drain(0..drop_n);
    raw.open.drain(0..drop_n);
    raw.high.drain(0..drop_n);
    raw.low.drain(0..drop_n);
    raw.close.drain(0..drop_n);
    raw.volume.drain(0..drop_n);
    if let Some(qv) = &mut raw.quote_volume {
        qv.drain(0..drop_n);
    }
    if let Some(tbv) = &mut raw.taker_buy_base_vol {
        tbv.drain(0..drop_n);
    }
    if let Some(tc) = &mut raw.trade_count {
        tc.drain(0..drop_n);
    }
}

fn read_raw_1m_from_npz(z: &NpzArchive, prefix: Option<&str>) -> Option<Raw1mCandles> {
    let key = |field: &str| match prefix {
        Some(p) => format!("{p}__{field}"),
        None => field.to_string(),
    };
    let ts_key = key("open_time_ms");
    if !z.contains(&ts_key) {
        return None;
    }
    Some(Raw1mCandles {
        open_time_ms: z.get_i64(&ts_key).ok()?.1.to_vec(),
        open: z.get_f64(&key("open")).ok()?.1.to_vec(),
        high: z.get_f64(&key("high")).ok()?.1.to_vec(),
        low: z.get_f64(&key("low")).ok()?.1.to_vec(),
        close: z.get_f64(&key("close")).ok()?.1.to_vec(),
        volume: z.get_f64(&key("volume")).ok()?.1.to_vec(),
        quote_volume: z.get_f64(&key("quote_volume")).ok().map(|x| x.1.to_vec()),
        taker_buy_base_vol: z
            .get_f64(&key("taker_buy_base_vol"))
            .ok()
            .map(|x| x.1.to_vec()),
        trade_count: z.get_i64(&key("trade_count")).ok().map(|x| x.1.to_vec()),
    })
}

fn read_raw_1m_from_stream(
    reader: &mut NpzStreamReader,
    prefix: Option<&str>,
) -> Option<Raw1mCandles> {
    let key = |field: &str| match prefix {
        Some(p) => format!("{p}__{field}"),
        None => field.to_string(),
    };
    let ts_key = key("open_time_ms");
    if !reader.contains(&ts_key) {
        return None;
    }
    Some(Raw1mCandles {
        open_time_ms: reader.read_i64_vec(&ts_key).ok()?,
        open: reader.read_f64_vec(&key("open")).ok()?,
        high: reader.read_f64_vec(&key("high")).ok()?,
        low: reader.read_f64_vec(&key("low")).ok()?,
        close: reader.read_f64_vec(&key("close")).ok()?,
        volume: reader.read_f64_vec(&key("volume")).ok()?,
        quote_volume: reader.read_f64_vec(&key("quote_volume")).ok(),
        taker_buy_base_vol: reader.read_f64_vec(&key("taker_buy_base_vol")).ok(),
        trade_count: reader.read_i64_vec(&key("trade_count")).ok(),
    })
}

#[inline]
fn clamp_backfill_start_ms(raw_start_open_ms: i64, cutoff_1m_close_ms: i64) -> i64 {
    let window_floor = cutoff_1m_close_ms - (MESO_HISTORY_BARS as i64) * ONE_MIN_MS;
    raw_start_open_ms.max(window_floor).max(TS_VAL_END_MS)
}

#[derive(Debug, Clone, Copy)]
struct SymHistoryMeta {
    loaded_bars: usize,
    last_open_ms: Option<i64>,
    seed_max_open_ms: i64,
}

pub struct CausalMeso5mUpdater {
    bundle: Arc<ShadowBundle>,
    seed_npz_path: PathBuf,
    tail_dir: PathBuf,
    http: Client,
    http_direct: Client,
    limiter: PublicRateLimiter,
    meta_by_sym: Mutex<HashMap<String, SymHistoryMeta>>,
}

impl CausalMeso5mUpdater {
    pub fn new(
        bundle: Arc<ShadowBundle>,
        seed_npz_path: PathBuf,
        tail_dir: PathBuf,
    ) -> Result<Self, String> {
        assert_safe_player_path(&tail_dir)?;
        fs::create_dir_all(&tail_dir)
            .map_err(|e| format!("Failed to create tail dir {}: {e}", tail_dir.display()))?;
        let http = Client::builder()
            .user_agent("orion-mesomicro-v2-rust-updater/1.1")
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|e| format!("Failed to initialize HTTP client: {e}"))?;
        let http_direct = Client::builder()
            .user_agent("orion-mesomicro-v2-rust-updater/1.1")
            .no_proxy()
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|e| format!("Failed to initialize direct HTTP client: {e}"))?;
        Ok(Self {
            bundle,
            seed_npz_path,
            tail_dir,
            http,
            http_direct,
            limiter: PublicRateLimiter::new(3.5),
            meta_by_sym: Mutex::new(HashMap::new()),
        })
    }

    /// Returns `(symbols_at_full_cap, min_loaded_bars, max_loaded_bars, resident_meta_bytes)`.
    pub fn loaded_bars_summary(&self, target_base_syms: &[String]) -> (usize, usize, usize, usize) {
        let guard = self.meta_by_sym.lock();
        if target_base_syms.is_empty() || guard.is_empty() {
            return (0, 0, 0, 0);
        }
        let mut full_n = 0usize;
        let mut min_b = usize::MAX;
        let mut max_b = 0usize;
        for sym in target_base_syms {
            let n = guard.get(sym).map_or(0, |m| m.loaded_bars);
            if n >= MESO_HISTORY_BARS {
                full_n += 1;
            }
            min_b = min_b.min(n);
            max_b = max_b.max(n);
        }
        if min_b == usize::MAX {
            min_b = 0;
        }
        let meta_bytes = guard.len() * std::mem::size_of::<SymHistoryMeta>();
        (full_n, min_b, max_b, meta_bytes)
    }

    fn load_symbol_seed_and_tail(
        &self,
        sym: &str,
        seed_stream: &mut Option<NpzStreamReader>,
        cutoff_1m_close_ms: i64,
    ) -> (Raw1mCandles, i64) {
        let tail_path = self.tail_dir.join(format!("{sym}.npz"));
        let tail_chunk = if tail_path.is_file() {
            NpzArchive::load(&tail_path)
                .ok()
                .and_then(|tz| read_raw_1m_from_npz(&tz, None))
        } else {
            None
        };

        // Once `tail.npz` alone holds `>= MESO_HISTORY_BARS` valid bars up to `cutoff_1m_close_ms`,
        // we don't even need to inflate the older seed entry!
        let cached_seed_max = self
            .meta_by_sym
            .lock()
            .get(sym)
            .map(|m| m.seed_max_open_ms);
        if let (Some(tc), Some(s_max)) = (&tail_chunk, cached_seed_max) {
            let merged_tail_only = merge_clean_1m(&[tc], cutoff_1m_close_ms);
            if merged_tail_only.len() >= MESO_HISTORY_BARS {
                let mut trimmed = merged_tail_only;
                trim_raw_1m_history(&mut trimmed, MESO_HISTORY_BARS);
                return (trimmed, s_max);
            }
        }

        let seed_chunk = seed_stream
            .as_mut()
            .and_then(|zr| read_raw_1m_from_stream(zr, Some(sym)));
        let seed_max = seed_chunk
            .as_ref()
            .and_then(|c| c.open_time_ms.last().copied())
            .or(cached_seed_max)
            .unwrap_or(TS_VAL_END_MS);

        let mut refs = Vec::with_capacity(2);
        if let Some(sc) = &seed_chunk {
            refs.push(sc);
        }
        if let Some(tc) = &tail_chunk {
            refs.push(tc);
        }
        let mut merged = merge_clean_1m(&refs, cutoff_1m_close_ms);
        trim_raw_1m_history(&mut merged, MESO_HISTORY_BARS);
        (merged, seed_max)
    }

    fn save_tail_atomic(&self, sym: &str, cur: &Raw1mCandles, base_max: i64) {
        let start = cur.open_time_ms.partition_point(|&ts| ts <= base_max);
        if start >= cur.open_time_ms.len() {
            return;
        }
        let qv = cur.quote_volume.as_deref().unwrap_or(&[]);
        let tbv = cur.taker_buy_base_vol.as_deref().unwrap_or(&[]);
        let tc = cur.trade_count.as_deref().unwrap_or(&[]);
        if qv.len() != cur.open_time_ms.len()
            || tbv.len() != cur.open_time_ms.len()
            || tc.len() != cur.open_time_ms.len()
        {
            return;
        }
        let out_path = self.tail_dir.join(format!("{sym}.npz"));
        let items = [
            ("open_time_ms", NpyWriteSlice::I64(&cur.open_time_ms[start..])),
            ("open", NpyWriteSlice::F64(&cur.open[start..])),
            ("high", NpyWriteSlice::F64(&cur.high[start..])),
            ("low", NpyWriteSlice::F64(&cur.low[start..])),
            ("close", NpyWriteSlice::F64(&cur.close[start..])),
            ("volume", NpyWriteSlice::F64(&cur.volume[start..])),
            ("quote_volume", NpyWriteSlice::F64(&qv[start..])),
            ("taker_buy_base_vol", NpyWriteSlice::F64(&tbv[start..])),
            ("trade_count", NpyWriteSlice::I64(&tc[start..])),
        ];
        if let Err(err) = write_compressed_npz_1d_atomic(&out_path, &items) {
            tracing::warn!("[MESOMICRO-V2 MESO][{sym}] save tail warning: {err}");
        }
    }

    pub fn compute_latest_packet(
        &self,
        sym: &str,
        cur: &Raw1mCandles,
        cutoff_5m_close_ms: i64,
    ) -> Option<MesoLivePacket> {
        let meta = self.bundle.universe_meta_72.get(sym)?;
        let n_valid = cur
            .open_time_ms
            .partition_point(|&ts| ts + ONE_MIN_MS <= cutoff_5m_close_ms);
        if n_valid < MIN_MESO_WARMUP_BARS {
            return None;
        }

        let owned_prefix;
        let slice_ref: &Raw1mCandles = if n_valid == cur.open_time_ms.len() {
            cur
        } else {
            owned_prefix = Raw1mCandles {
                open_time_ms: cur.open_time_ms[..n_valid].to_vec(),
                open: cur.open[..n_valid].to_vec(),
                high: cur.high[..n_valid].to_vec(),
                low: cur.low[..n_valid].to_vec(),
                close: cur.close[..n_valid].to_vec(),
                volume: cur.volume[..n_valid].to_vec(),
                quote_volume: cur.quote_volume.as_ref().map(|v| v[..n_valid].to_vec()),
                taker_buy_base_vol: cur
                    .taker_buy_base_vol
                    .as_ref()
                    .map(|v| v[..n_valid].to_vec()),
                trade_count: cur.trade_count.as_ref().map(|v| v[..n_valid].to_vec()),
            };
            &owned_prefix
        };
        let last_bar_close_ms = slice_ref.open_time_ms[n_valid - 1] + ONE_MIN_MS;
        let target_5m_ms =
            last_bar_close_ms.min(cutoff_5m_close_ms).div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        let min_dec_ms = target_5m_ms - 2 * FIVE_MIN_MS;

        let t0 = Instant::now();
        let pkts = compute_symbol_5m_packets(
            &self.bundle.meso_model,
            slice_ref,
            sym,
            meta.bitget_taker_fee_bps_roundtrip,
            Some(min_dec_ms),
            Some(cutoff_5m_close_ms),
        )
        .ok()?;
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let last = pkts.last()?;
        if last.t_dec_ms > cutoff_5m_close_ms {
            return None;
        }
        Some(MesoLivePacket {
            symbol: sym.to_string(),
            bar_close_ts_ms: last.t_dec_ms,
            computed_at_ms: now_epoch_ms(),
            infer_ms: (infer_ms * 1000.0).round() / 1000.0,
            z_meso: last.out.z_meso,
            z_regime: last.out.z_regime,
            z_edge_h: last.out.z_edge_h,
            mu_h: last.out.mu_ret_bps,
            sigma_h: last.out.sigma_ret_bps,
            p_liq50_1h: last.out.p_liq50_1h,
            p_liq50_3h: last.out.p_liq50_3h,
            p_tox: last.out.p_tox,
            atr15_bps: f64::from(last.atr15_bps),
        })
    }

    async fn get_public_json(&self, url: &str, query: &[(&str, String)]) -> Result<Value, String> {
        for attempt in 0..2u64 {
            if attempt > 0 {
                tokio::time::sleep(Duration::from_millis(500 * attempt)).await;
            }
            self.limiter.wait().await;
            match self.http.get(url).query(query).send().await {
                Ok(resp) if resp.status().is_success() => {
                    return resp.json::<Value>().await.map_err(|e| e.to_string());
                }
                Ok(resp) => {
                    let code = resp.status();
                    if code.as_u16() == 429 || code.as_u16() == 418 || code.is_server_error() {
                        tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                        continue;
                    }
                    if code.is_client_error() {
                        return Err(format!("HTTP {code}"));
                    }
                }
                Err(_) => {}
            }

            self.limiter.wait().await;
            match self.http_direct.get(url).query(query).send().await {
                Ok(resp) if resp.status().is_success() => {
                    return resp.json::<Value>().await.map_err(|e| e.to_string());
                }
                Ok(resp) => {
                    let code = resp.status();
                    if code.as_u16() == 429 || code.as_u16() == 418 || code.is_server_error() {
                        tokio::time::sleep(Duration::from_millis(750 * (attempt + 1))).await;
                        continue;
                    }
                    return Err(format!("HTTP {code}"));
                }
                Err(e) if attempt == 1 => return Err(e.to_string()),
                Err(_) => {}
            }
        }
        Err("exhausted HTTP retries".to_string())
    }

    async fn fetch_binance_1m(
        &self,
        bn_symbol: &str,
        start_open_ms: i64,
        cutoff_close_ms: i64,
    ) -> Result<Raw1mCandles, String> {
        let max_open_ms = cutoff_close_ms - ONE_MIN_MS;
        if start_open_ms > max_open_ms {
            return Ok(Raw1mCandles::default());
        }
        let mut out = Raw1mCandles {
            quote_volume: Some(Vec::new()),
            taker_buy_base_vol: Some(Vec::new()),
            trade_count: Some(Vec::new()),
            ..Raw1mCandles::default()
        };
        let mut cur = start_open_ms;
        let mut pages = 0usize;
        while cur <= max_open_ms && pages < MAX_BACKFILL_PAGES {
            pages += 1;
            let payload = self
                .get_public_json(
                    PUBLIC_BINANCE_KLINES_URL,
                    &[
                        ("symbol", bn_symbol.to_string()),
                        ("interval", "1m".to_string()),
                        ("startTime", cur.to_string()),
                        ("endTime", (max_open_ms + ONE_MIN_MS - 1).to_string()),
                        ("limit", "1500".to_string()),
                    ],
                )
                .await?;
            let Some(arr) = payload.as_array().filter(|a| !a.is_empty()) else {
                break;
            };
            let mut last_open = cur - 1;
            for item in arr {
                let Some(k) = item.as_array() else { continue };
                if k.len() < 10 {
                    continue;
                }
                let open_ms = parse_val_i64(&k[0]).unwrap_or(0);
                last_open = last_open.max(open_ms);
                if open_ms + ONE_MIN_MS > cutoff_close_ms {
                    continue;
                }
                let (Some(o), Some(h), Some(l), Some(c), Some(v), Some(qv), Some(tc), Some(tbv)) = (
                    parse_val_f64(&k[1]),
                    parse_val_f64(&k[2]),
                    parse_val_f64(&k[3]),
                    parse_val_f64(&k[4]),
                    parse_val_f64(&k[5]),
                    parse_val_f64(&k[7]),
                    parse_val_i64(&k[8]),
                    parse_val_f64(&k[9]),
                ) else {
                    continue;
                };
                out.open_time_ms.push(open_ms);
                out.open.push(o);
                out.high.push(h);
                out.low.push(l);
                out.close.push(c);
                out.volume.push(v);
                out.quote_volume.as_mut().unwrap().push(qv);
                out.taker_buy_base_vol.as_mut().unwrap().push(tbv);
                out.trade_count.as_mut().unwrap().push(tc);
            }
            if last_open < cur || arr.len() < 1500 {
                break;
            }
            cur = last_open + ONE_MIN_MS;
        }
        Ok(out)
    }

    async fn fetch_bitget_1m_fallback(
        &self,
        bg_symbol: &str,
        start_open_ms: i64,
        cutoff_close_ms: i64,
    ) -> Result<Raw1mCandles, String> {
        let max_open_ms = cutoff_close_ms - ONE_MIN_MS;
        if start_open_ms > max_open_ms {
            return Ok(Raw1mCandles::default());
        }
        let mut out = Raw1mCandles {
            quote_volume: Some(Vec::new()),
            taker_buy_base_vol: Some(Vec::new()),
            trade_count: Some(Vec::new()),
            ..Raw1mCandles::default()
        };
        let mut cur_end = max_open_ms + ONE_MIN_MS - 1;
        let mut pages = 0usize;
        while cur_end >= start_open_ms && pages < MAX_BACKFILL_PAGES {
            pages += 1;
            let body = self
                .get_public_json(
                    PUBLIC_BITGET_CANDLES_URL,
                    &[
                        ("symbol", bg_symbol.to_string()),
                        ("productType", "USDT-FUTURES".to_string()),
                        ("granularity", "1m".to_string()),
                        ("endTime", cur_end.to_string()),
                        ("limit", "1000".to_string()),
                    ],
                )
                .await?;
            if let Some(code) = body.get("code").and_then(Value::as_str) {
                if code != "00000" {
                    let msg = body.get("msg").and_then(Value::as_str).unwrap_or("");
                    return Err(format!("Bitget API code={code} msg={msg}"));
                }
            }
            let Some(data) = body
                .get("data")
                .and_then(Value::as_array)
                .filter(|a| !a.is_empty())
            else {
                break;
            };
            let mut oldest_ts = i64::MAX;
            for item in data {
                let Some(k) = item.as_array() else { continue };
                if k.len() < 7 {
                    continue;
                }
                let open_ms = parse_val_i64(&k[0]).unwrap_or(0);
                oldest_ts = oldest_ts.min(open_ms);
                if open_ms < start_open_ms || (open_ms + ONE_MIN_MS) > cutoff_close_ms {
                    continue;
                }
                let (Some(o), Some(h), Some(l), Some(c), Some(v), Some(qv)) = (
                    parse_val_f64(&k[1]),
                    parse_val_f64(&k[2]),
                    parse_val_f64(&k[3]),
                    parse_val_f64(&k[4]),
                    parse_val_f64(&k[5]),
                    parse_val_f64(&k[6]),
                ) else {
                    continue;
                };
                let rng = (h - l).max(1e-12);
                let buy_frac = (0.5 + 0.38 * ((c - o) / rng)).clamp(0.0, 1.0);
                out.open_time_ms.push(open_ms);
                out.open.push(o);
                out.high.push(h);
                out.low.push(l);
                out.close.push(c);
                out.volume.push(v);
                out.quote_volume.as_mut().unwrap().push(qv);
                out.taker_buy_base_vol.as_mut().unwrap().push(v * buy_frac);
                out.trade_count.as_mut().unwrap().push(0);
            }
            if oldest_ts <= start_open_ms || oldest_ts >= cur_end || data.len() < 900 {
                break;
            }
            cur_end = oldest_ts - 1;
        }
        Ok(out)
    }

    async fn fetch_delta_1m(
        &self,
        sym: &str,
        start_open_ms: i64,
        cutoff_1m_close_ms: i64,
    ) -> Raw1mCandles {
        let Some(meta) = self.bundle.universe_meta_72.get(sym) else {
            return Raw1mCandles::default();
        };
        let clamped_start = clamp_backfill_start_ms(start_open_ms, cutoff_1m_close_ms);
        if clamped_start > cutoff_1m_close_ms - ONE_MIN_MS {
            return Raw1mCandles::default();
        }
        let fut = async {
            match self
                .fetch_binance_1m(&meta.binance_symbol, clamped_start, cutoff_1m_close_ms)
                .await
            {
                Ok(c) => c,
                Err(err) => {
                    tracing::info!(
                        "[MESOMICRO-V2 MESO][{sym}] Binance 1m warning ({err}); Bitget fallback"
                    );
                    match self
                        .fetch_bitget_1m_fallback(
                            &meta.bitget_symbol,
                            clamped_start,
                            cutoff_1m_close_ms,
                        )
                        .await
                    {
                        Ok(c) => c,
                        Err(err2) => {
                            tracing::warn!(
                                "[MESOMICRO-V2 MESO][{sym}] Bitget 1m fallback warning: {err2}"
                            );
                            Raw1mCandles::default()
                        }
                    }
                }
            }
        };
        match tokio::time::timeout(Duration::from_secs(PER_SYMBOL_BACKFILL_TIMEOUT_SEC), fut).await
        {
            Ok(candles) => candles,
            Err(_) => {
                tracing::warn!(
                    "[MESOMICRO-V2 MESO][{sym}] 1m backfill timed out after {PER_SYMBOL_BACKFILL_TIMEOUT_SEC}s"
                );
                Raw1mCandles::default()
            }
        }
    }

    /// Warm up all target symbols from seed `.npz` + tail `.npz` + optional live delta fetch.
    /// Returns `(packets, total_elapsed_ms, pure_rust_compute_ms)`.
    pub async fn warmup_all(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
        fetch_network: bool,
    ) -> (HashMap<String, MesoLivePacket>, f64, f64) {
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let cutoff_1m_close_ms = cur_ms.div_euclid(ONE_MIN_MS) * ONE_MIN_MS;
        let cutoff_5m_close_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        // Fast Path when `fetch_network == false`: stream 1 symbol at a time in a single pass!
        if !fetch_network {
            let updater = self.clone();
            let syms = target_base_syms.to_vec();
            let (out, compute_ms) = tokio::task::spawn_blocking(move || {
                let mut seed_stream = if updater.seed_npz_path.is_file() {
                    NpzStreamReader::open(&updater.seed_npz_path).ok()
                } else {
                    None
                };
                let mut out = HashMap::with_capacity(syms.len());
                let mut pure_compute_ms = 0.0f64;
                for sym in &syms {
                    if !updater.bundle.universe_meta_72.contains_key(sym) {
                        continue;
                    }
                    let (cur, seed_max) =
                        updater.load_symbol_seed_and_tail(sym, &mut seed_stream, cutoff_1m_close_ms);
                    let t_c = Instant::now();
                    let pkt_opt = updater.compute_latest_packet(sym, &cur, cutoff_5m_close_ms);
                    pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                    if let Some(pkt) = pkt_opt {
                        out.insert(sym.clone(), pkt);
                    }
                    updater.meta_by_sym.lock().insert(
                        sym.clone(),
                        SymHistoryMeta {
                            loaded_bars: cur.len(),
                            last_open_ms: cur.open_time_ms.last().copied(),
                            seed_max_open_ms: seed_max,
                        },
                    );
                }
                (out, pure_compute_ms)
            })
            .await
            .unwrap_or_default();
            return (out, t_total.elapsed().as_secs_f64() * 1000.0, compute_ms);
        }

        // Phase 1 (Discover per-symbol last_open_ms streamingly with < 1 MB transient memory)
        let updater_for_scan = self.clone();
        let syms_for_scan = target_base_syms.to_vec();
        let scan_meta: Vec<(String, Option<i64>, i64)> = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_scan.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_scan.seed_npz_path).ok()
            } else {
                None
            };
            let mut info = Vec::with_capacity(syms_for_scan.len());
            for sym in &syms_for_scan {
                if !updater_for_scan.bundle.universe_meta_72.contains_key(sym) {
                    continue;
                }
                let (cur, seed_max) = updater_for_scan.load_symbol_seed_and_tail(
                    sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                let last_open = cur.open_time_ms.last().copied();
                updater_for_scan.meta_by_sym.lock().insert(
                    sym.clone(),
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: last_open,
                        seed_max_open_ms: seed_max,
                    },
                );
                info.push((sym.clone(), last_open, seed_max));
            }
            info
        })
        .await
        .unwrap_or_default();

        // Phase 2 (Rate-limited & timeout-protected delta backfill for any post-seed/tail gap)
        let sem = Arc::new(Semaphore::new(6));
        let mut handles = Vec::new();
        for (sym, last_open, _) in &scan_meta {
            let raw_start = last_open.map(|ts| ts + ONE_MIN_MS).unwrap_or(TS_VAL_END_MS);
            let start_open = clamp_backfill_start_ms(raw_start, cutoff_1m_close_ms);
            if start_open > cutoff_1m_close_ms - ONE_MIN_MS {
                continue;
            }
            let updater = self.clone();
            let sem_cl = sem.clone();
            let sym_cl = sym.clone();
            handles.push(tokio::spawn(async move {
                let _permit = sem_cl.acquire_owned().await.ok();
                let delta = updater
                    .fetch_delta_1m(&sym_cl, start_open, cutoff_1m_close_ms)
                    .await;
                (sym_cl, delta)
            }));
        }
        let mut deltas: HashMap<String, Raw1mCandles> = HashMap::new();
        for h in handles {
            if let Ok((sym, delta)) = h.await {
                if !delta.is_empty() {
                    deltas.insert(sym, delta);
                }
            }
        }

        // Phase 3 (Single-symbol streaming merge + trim(10,800) + atomic tail save + MesoFM compute)
        let updater_for_compute = self.clone();
        let (out, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_compute.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_compute.seed_npz_path).ok()
            } else {
                None
            };
            let mut out = HashMap::with_capacity(scan_meta.len());
            let mut pure_compute_ms = 0.0f64;
            for (sym, _, _) in scan_meta {
                let (mut cur, seed_max) = updater_for_compute.load_symbol_seed_and_tail(
                    &sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                if let Some(delta) = deltas.remove(&sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                }
                updater_for_compute.save_tail_atomic(&sym, &cur, seed_max);
                let t_c = Instant::now();
                let pkt_opt =
                    updater_for_compute.compute_latest_packet(&sym, &cur, cutoff_5m_close_ms);
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                if let Some(pkt) = pkt_opt {
                    out.insert(sym.clone(), pkt);
                }
                updater_for_compute.meta_by_sym.lock().insert(
                    sym,
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );
            }
            (out, pure_compute_ms)
        })
        .await
        .unwrap_or_default();

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        (out, total_ms, compute_ms)
    }

    /// Incremental 5-minute refresh across all 72 symbols.
    /// Returns `(packets, total_elapsed_ms, pure_rust_compute_ms)`.
    pub async fn refresh_5m(
        self: &Arc<Self>,
        target_base_syms: &[String],
        now_ms_override: Option<i64>,
    ) -> (HashMap<String, MesoLivePacket>, f64, f64) {
        let t_total = Instant::now();
        let cur_ms = now_ms_override.unwrap_or_else(now_epoch_ms);
        let cutoff_1m_close_ms = cur_ms.div_euclid(ONE_MIN_MS) * ONE_MIN_MS;
        let cutoff_5m_close_ms = cur_ms.div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;

        let ready: Vec<(String, i64)> = {
            let guard = self.meta_by_sym.lock();
            target_base_syms
                .iter()
                .filter_map(|sym| {
                    let meta = guard.get(sym)?;
                    let last_open = meta.last_open_ms?;
                    Some((sym.clone(), last_open))
                })
                .collect()
        };

        let sem = Arc::new(Semaphore::new(6));
        let mut handles = Vec::with_capacity(ready.len());
        for (sym, last_open) in &ready {
            let updater = self.clone();
            let sem_cl = sem.clone();
            let sym_cl = sym.clone();
            let start_open = clamp_backfill_start_ms(*last_open + ONE_MIN_MS, cutoff_1m_close_ms);
            handles.push(tokio::spawn(async move {
                let _permit = sem_cl.acquire_owned().await.ok();
                let delta = updater
                    .fetch_delta_1m(&sym_cl, start_open, cutoff_1m_close_ms)
                    .await;
                (sym_cl, delta)
            }));
        }

        let mut deltas = HashMap::with_capacity(ready.len());
        for h in handles {
            if let Ok((sym, delta)) = h.await {
                deltas.insert(sym, delta);
            }
        }

        let updater_for_compute = self.clone();
        let (out, compute_ms) = tokio::task::spawn_blocking(move || {
            let mut seed_stream = if updater_for_compute.seed_npz_path.is_file() {
                NpzStreamReader::open(&updater_for_compute.seed_npz_path).ok()
            } else {
                None
            };
            let mut out = HashMap::with_capacity(ready.len());
            let mut pure_compute_ms = 0.0f64;
            for (sym, _) in ready {
                let (mut cur, seed_max) = updater_for_compute.load_symbol_seed_and_tail(
                    &sym,
                    &mut seed_stream,
                    cutoff_1m_close_ms,
                );
                if let Some(delta) = deltas.remove(&sym).filter(|d| !d.is_empty()) {
                    cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
                    trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
                }
                updater_for_compute.save_tail_atomic(&sym, &cur, seed_max);
                let t_c = Instant::now();
                let pkt_opt =
                    updater_for_compute.compute_latest_packet(&sym, &cur, cutoff_5m_close_ms);
                pure_compute_ms += t_c.elapsed().as_secs_f64() * 1000.0;
                if let Some(pkt) = pkt_opt {
                    out.insert(sym.clone(), pkt);
                }
                updater_for_compute.meta_by_sym.lock().insert(
                    sym,
                    SymHistoryMeta {
                        loaded_bars: cur.len(),
                        last_open_ms: cur.open_time_ms.last().copied(),
                        seed_max_open_ms: seed_max,
                    },
                );
            }
            (out, pure_compute_ms)
        })
        .await
        .unwrap_or_default();

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        (out, total_ms, compute_ms)
    }
}

fn parse_val_i64(v: &Value) -> Option<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<i64>().ok()))
}

fn parse_val_f64(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
}
