//! Causal 5-minute MesoFM v2 Step 4 updater (`720` 1m rolling window + `.npz` tail cache).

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
use crate::npz::{write_compressed_npz_1d_atomic, NpyWriteSlice, NpzArchive};
use crate::strategy::{MesoLivePacket, MESO_HISTORY_BARS};

pub const MIN_MESO_WARMUP_BARS: usize = 480;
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

pub struct CausalMeso5mUpdater {
    bundle: Arc<ShadowBundle>,
    seed_npz_path: PathBuf,
    tail_dir: PathBuf,
    http: Client,
    http_direct: Client,
    limiter: PublicRateLimiter,
    raw_by_sym: Mutex<HashMap<String, Raw1mCandles>>,
    seed_max_open_by_sym: Mutex<HashMap<String, i64>>,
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
            .user_agent("orion-mesomicro-v2-rust-updater/1.0")
            .timeout(Duration::from_secs(12))
            .build()
            .map_err(|e| format!("Failed to initialize HTTP client: {e}"))?;
        let http_direct = Client::builder()
            .user_agent("orion-mesomicro-v2-rust-updater/1.0")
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
            raw_by_sym: Mutex::new(HashMap::new()),
            seed_max_open_by_sym: Mutex::new(HashMap::new()),
        })
    }

    fn save_tail_atomic(&self, sym: &str, cur: &Raw1mCandles) {
        let base_max = self
            .seed_max_open_by_sym
            .lock()
            .get(sym)
            .copied()
            .unwrap_or(TS_VAL_END_MS);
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

    async fn save_tail_offloaded(self: &Arc<Self>, sym: &str, cur: &Raw1mCandles) {
        let updater = self.clone();
        let sym_owned = sym.to_string();
        let cur_owned = cur.clone();
        if let Err(err) = tokio::task::spawn_blocking(move || {
            updater.save_tail_atomic(&sym_owned, &cur_owned);
        })
        .await
        {
            tracing::warn!("[MESOMICRO-V2 MESO][{sym}] tail save blocking task join error: {err}");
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

        let slice = Raw1mCandles {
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
        let last_bar_close_ms = slice.open_time_ms[n_valid - 1] + ONE_MIN_MS;
        let target_5m_ms =
            last_bar_close_ms.min(cutoff_5m_close_ms).div_euclid(FIVE_MIN_MS) * FIVE_MIN_MS;
        let min_dec_ms = target_5m_ms - 2 * FIVE_MIN_MS;

        let t0 = Instant::now();
        let pkts = compute_symbol_5m_packets(
            &self.bundle.meso_model,
            &slice,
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
        self.limiter.wait().await;
        match self.http.get(url).query(query).send().await {
            Ok(resp) if resp.status().is_success() => {
                return resp.json::<Value>().await.map_err(|e| e.to_string());
            }
            Ok(resp) => {
                // On HTTP 4xx (e.g., symbol not listed on Binance), do not retry via direct client.
                if resp.status().is_client_error() {
                    return Err(format!("HTTP {}", resp.status()));
                }
            }
            Err(_) => {}
        }
        let resp = self
            .http_direct
            .get(url)
            .query(query)
            .send()
            .await
            .map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        resp.json::<Value>().await.map_err(|e| e.to_string())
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
        while cur <= max_open_ms {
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
        while cur_end >= start_open_ms {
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
            if oldest_ts >= cur_end || data.len() < 900 {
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
        // Exact match with `run_mesomicro_v2_player.py`: always query Binance FAPI first
        // (includes TRADIFI_PERPETUAL with exact `taker_buy_base_vol` & `trade_count`),
        // falling back to Bitget USDT-FUTURES only if Binance errors.
        match self
            .fetch_binance_1m(&meta.binance_symbol, start_open_ms, cutoff_1m_close_ms)
            .await
        {
            Ok(c) => c,
            Err(err) => {
                tracing::info!(
                    "[MESOMICRO-V2 MESO][{sym}] Binance 1m warning ({err}); Bitget fallback"
                );
                match self
                    .fetch_bitget_1m_fallback(&meta.bitget_symbol, start_open_ms, cutoff_1m_close_ms)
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

        let updater_for_seed = self.clone();
        let syms_for_seed = target_base_syms.to_vec();
        let mut base_merged: HashMap<String, Raw1mCandles> =
            tokio::task::spawn_blocking(move || {
                let seed_archive = if updater_for_seed.seed_npz_path.is_file() {
                    NpzArchive::load(&updater_for_seed.seed_npz_path).ok()
                } else {
                    None
                };

                let mut base_merged: HashMap<String, Raw1mCandles> = HashMap::new();
                for sym in &syms_for_seed {
                    if !updater_for_seed.bundle.universe_meta_72.contains_key(sym) {
                        continue;
                    }
                    let seed_chunk = seed_archive
                        .as_ref()
                        .and_then(|z| read_raw_1m_from_npz(z, Some(sym)));
                    let seed_max = seed_chunk
                        .as_ref()
                        .and_then(|c| c.open_time_ms.last().copied())
                        .unwrap_or(TS_VAL_END_MS);
                    updater_for_seed
                        .seed_max_open_by_sym
                        .lock()
                        .insert(sym.clone(), seed_max);

                    let tail_path = updater_for_seed.tail_dir.join(format!("{sym}.npz"));
                    let tail_chunk = if tail_path.is_file() {
                        NpzArchive::load(&tail_path)
                            .ok()
                            .and_then(|tz| read_raw_1m_from_npz(&tz, None))
                    } else {
                        None
                    };

                    let mut refs = Vec::new();
                    if let Some(sc) = &seed_chunk {
                        refs.push(sc);
                    }
                    if let Some(tc) = &tail_chunk {
                        refs.push(tc);
                    }
                    let merged = merge_clean_1m(&refs, cutoff_1m_close_ms);
                    base_merged.insert(sym.clone(), merged);
                }
                drop(seed_archive);
                base_merged
            })
            .await
            .unwrap_or_default();

        if fetch_network {
            let sem = Arc::new(Semaphore::new(6));
            let mut handles = Vec::new();
            for sym in target_base_syms {
                let Some(cur) = base_merged.get(sym) else {
                    continue;
                };
                let last_open = cur.open_time_ms.last().copied().unwrap_or(TS_VAL_END_MS);
                let start_open = last_open + ONE_MIN_MS;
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
            for h in handles {
                if let Ok((sym, delta)) = h.await {
                    if !delta.is_empty() {
                        if let Some(prev) = base_merged.remove(&sym) {
                            let merged = merge_clean_1m(&[&prev, &delta], cutoff_1m_close_ms);
                            base_merged.insert(sym, merged);
                        }
                    }
                }
            }
        }

        let t_compute = Instant::now();
        let mut out = HashMap::new();
        for sym in target_base_syms {
            let Some(mut cur) = base_merged.remove(sym) else {
                continue;
            };
            trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
            if fetch_network {
                self.save_tail_offloaded(sym, &cur).await;
            }
            if let Some(pkt) = self.compute_latest_packet(sym, &cur, cutoff_5m_close_ms) {
                out.insert(sym.clone(), pkt);
            }
            self.raw_by_sym.lock().insert(sym.clone(), cur);
        }
        let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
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
            let guard = self.raw_by_sym.lock();
            target_base_syms
                .iter()
                .filter_map(|sym| {
                    let cur = guard.get(sym)?;
                    let last_open = *cur.open_time_ms.last()?;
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
            let start_open = *last_open + ONE_MIN_MS;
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

        let t_compute = Instant::now();
        let mut out = HashMap::with_capacity(ready.len());
        for (sym, _) in ready {
            let prev = { self.raw_by_sym.lock().remove(&sym) };
            let Some(mut cur) = prev else { continue };
            if let Some(delta) = deltas.remove(&sym).filter(|d| !d.is_empty()) {
                cur = merge_clean_1m(&[&cur, &delta], cutoff_1m_close_ms);
            }
            trim_raw_1m_history(&mut cur, MESO_HISTORY_BARS);
            self.save_tail_offloaded(&sym, &cur).await;
            if let Some(pkt) = self.compute_latest_packet(&sym, &cur, cutoff_5m_close_ms) {
                out.insert(sym.clone(), pkt);
            }
            self.raw_by_sym.lock().insert(sym, cur);
        }
        let compute_ms = t_compute.elapsed().as_secs_f64() * 1000.0;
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
