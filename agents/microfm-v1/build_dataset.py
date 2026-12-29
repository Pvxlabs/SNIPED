#!/usr/bin/env python3
"""Build strictly causal 1s ETH-USDT perp bars & fee-aware Triple-Barrier labels from /hot canonical."""
from __future__ import annotations
import json, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

ROOT = Path("/hot/orion-data/canonical/parquet/venue=bitget/market=perp/stream=trade/symbol=ETH")
OUT = Path("/home/pvxlabs/dev/sniped-microfm-player/data")
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_DAYS = [f"2026-12-{d:02d}" for d in range(12, 22)]
VAL_DAYS = ["2026-12-23", "2026-12-24"]
BLIND_DAYS = ["2026-12-25"]

FEE_BPS = 7.5  # VIP3 0.0375% x 2 = 7.5 bps round-trip
TP_NET_BPS = 16.0  # +16% ROE at 100x net of fees => +23.5 bps gross move
SL_NET_BPS = -14.0  # -14% ROE at 100x net of fees => -6.5 bps gross adverse move
HORIZON = 45  # 45s horizon inside 60s SNIPED round


def load_day_1s(day: str) -> dict[str, np.ndarray] | None:
    day_dir = ROOT / f"date={day}"
    files = sorted(day_dir.glob("*.parquet"))
    if not files:
        return None
    ts_list, px_list, qty_list, side_list = [], [], [], []
    for f in files:
        tbl = pq.read_table(f, columns=["exch_ts_ns", "price", "size", "side"])
        if tbl.num_rows == 0:
            continue
        ts_list.append(tbl["exch_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64))
        px_list.append(tbl["price"].to_numpy(zero_copy_only=False).astype(np.float64))
        qty_list.append(tbl["size"].to_numpy(zero_copy_only=False).astype(np.float64))
        s_arr = tbl["side"].to_numpy(zero_copy_only=False)
        # side can be 'buy'/'sell' or 1/-1 or bool
        if s_arr.dtype.kind in ("U", "S", "O"):
            is_buy = np.array([str(x).lower() in ("b", "buy", "1", "true") for x in s_arr], dtype=np.bool_)
        else:
            is_buy = s_arr.astype(np.int8) > 0
        side_list.append(is_buy)
    if not ts_list:
        return None
    ts = np.concatenate(ts_list)
    px = np.concatenate(px_list)
    qty = np.concatenate(qty_list)
    is_buy = np.concatenate(side_list)
    order = np.argsort(ts, kind="mergesort")
    ts, px, qty, is_buy = ts[order], px[order], qty[order], is_buy[order]

    sec = ts // 1_000_000_000
    uniq_sec, start_idx, counts = np.unique(sec, return_index=True, return_counts=True)
    # Keep only contiguous segments >= 600s (no dropout cliffs)
    n_u = len(uniq_sec)
    o = np.empty(n_u, dtype=np.float64)
    h = np.empty(n_u, dtype=np.float64)
    l = np.empty(n_u, dtype=np.float64)
    c = np.empty(n_u, dtype=np.float64)
    v = np.empty(n_u, dtype=np.float64)
    fl = np.empty(n_u, dtype=np.float64)

    for i in range(n_u):
        a = start_idx[i]
        b = a + counts[i]
        p_sl = px[a:b]
        q_sl = qty[a:b]
        b_sl = is_buy[a:b]
        o[i] = p_sl[0]
        h[i] = p_sl.max()
        l[i] = p_sl.min()
        c[i] = p_sl[-1]
        tot = q_sl.sum()
        v[i] = tot
        if tot > 0:
            bv = q_sl[b_sl].sum()
            fl[i] = (2.0 * bv - tot) / tot
        else:
            fl[i] = 0.0

    # Forward-fill gaps <= 3s, split segments on gaps > 3s
    seg_ids = np.zeros(n_u, dtype=np.int32)
    cur_seg = 0
    for i in range(1, n_u):
        if uniq_sec[i] - uniq_sec[i - 1] > 3:
            cur_seg += 1
        seg_ids[i] = cur_seg

    # Filter to segments with >= 600 bars
    keep = np.zeros(n_u, dtype=np.bool_)
    for s in range(cur_seg + 1):
        idx = np.where(seg_ids == s)[0]
        if len(idx) >= 600:
            keep[idx] = True

    return {
        "day": day,
        "sec": uniq_sec[keep],
        "seg": seg_ids[keep],
        "open": o[keep],
        "high": h[keep],
        "low": l[keep],
        "close": c[keep],
        "volume": v[keep],
        "flow": fl[keep],
    }


def compute_features_and_labels(bars: dict[str, np.ndarray]):
    c = bars["close"]
    o = bars["open"]
    h = bars["high"]
    l = bars["low"]
    v = bars["volume"]
    fl = bars["flow"]
    seg = bars["seg"]
    n = len(c)

    # Strictly causal 14 fast features + 5 slow regime features
    fast = np.zeros((n, 14), dtype=np.float32)
    slow = np.zeros((n, 5), dtype=np.float32)
    y_cls = np.zeros(n, dtype=np.int64)
    y_roe = np.zeros((n, 2), dtype=np.float32)  # [long_net_bps, short_net_bps]
    valid = np.zeros(n, dtype=np.bool_)

    eps = 1e-9
    log_c = np.log(np.maximum(c, eps))
    vol_log = np.log1p(np.maximum(v, 0.0))

    # Process each contiguous segment independently (zero cross-segment leakage)
    for s_id in np.unique(seg):
        idx = np.where(seg == s_id)[0]
        m = len(idx)
        if m < 360:
            continue
        cs = c[idx]
        os_ = o[idx]
        hs = h[idx]
        ls = l[idx]
        vs = v[idx]
        fls = fl[idx]
        lcs = log_c[idx]
        vls = vol_log[idx]

        r1 = np.zeros(m, dtype=np.float64)
        r1[1:] = (lcs[1:] - lcs[:-1]) * 1e4
        r5 = np.zeros(m, dtype=np.float64)
        r5[5:] = (lcs[5:] - lcs[:-5]) * 1e4
        r15 = np.zeros(m, dtype=np.float64)
        r15[15:] = (lcs[15:] - lcs[:-15]) * 1e4
        r60 = np.zeros(m, dtype=np.float64)
        r60[60:] = (lcs[60:] - lcs[:-60]) * 1e4

        body = (cs - os_) / np.maximum(cs, eps) * 1e4
        rng = (hs - ls) / np.maximum(cs, eps) * 1e4
        uwick = (hs - np.maximum(os_, cs)) / np.maximum(cs, eps) * 1e4
        lwick = (np.minimum(os_, cs) - ls) / np.maximum(cs, eps) * 1e4
        svol = fls * vls

        # Causal EMA15 of flow
        fema15 = np.zeros(m, dtype=np.float64)
        alpha15 = 2.0 / 16.0
        for i in range(m):
            fema15[i] = fls[i] if i == 0 else alpha15 * fls[i] + (1.0 - alpha15) * fema15[i - 1]

        # Causal 60s VWAP diff (bps)
        pv = np.cumsum(cs * vs)
        vv = np.cumsum(vs)
        pv60 = pv.copy()
        vv60 = vv.copy()
        pv60[60:] -= pv[:-60]
        vv60[60:] -= vv[:-60]
        vwap60 = np.where(vv60 > eps, pv60 / np.maximum(vv60, eps), cs)
        vwap_diff = (cs - vwap60) / np.maximum(vwap60, eps) * 1e4

        # Causal 15s & 120s rolling std of r1
        cs_r = np.cumsum(r1)
        cs_r2 = np.cumsum(r1 * r1)
        def roll_std(w):
            sr = cs_r.copy(); sr[w:] -= cs_r[:-w]
            sr2 = cs_r2.copy(); sr2[w:] -= cs_r2[:-w]
            cnt = np.minimum(np.arange(1, m + 1), w)
            var = np.maximum(sr2 / cnt - (sr / cnt) ** 2, 0.0)
            return np.sqrt(var)

        vol15 = roll_std(15)
        vol120 = roll_std(120)

        # Slow regime context (120s / 300s)
        r120 = np.zeros(m, dtype=np.float64)
        r120[120:] = (lcs[120:] - lcs[:-120]) * 1e4
        r300 = np.zeros(m, dtype=np.float64)
        r300[300:] = (lcs[300:] - lcs[:-300]) * 1e4
        cs_fl = np.cumsum(fls)
        fl120 = cs_fl.copy(); fl120[120:] -= cs_fl[:-120]
        fl120 /= np.minimum(np.arange(1, m + 1), 120)
        vol_ratio = vol15 / np.maximum(vol120, 0.5)

        fast[idx, 0] = r1
        fast[idx, 1] = r5
        fast[idx, 2] = r15
        fast[idx, 3] = r60
        fast[idx, 4] = body
        fast[idx, 5] = rng
        fast[idx, 6] = uwick
        fast[idx, 7] = lwick
        fast[idx, 8] = vls
        fast[idx, 9] = fls
        fast[idx, 10] = svol
        fast[idx, 11] = fema15
        fast[idx, 12] = vwap_diff
        fast[idx, 13] = vol15

        slow[idx, 0] = vol120
        slow[idx, 1] = vol_ratio
        slow[idx, 2] = r120
        slow[idx, 3] = r300
        slow[idx, 4] = fl120

        # Fee-aware Triple-Barrier Taker Labels (HORIZON=45s)
        gross_tp = TP_NET_BPS + FEE_BPS      # +23.5 bps favorable
        gross_sl = SL_NET_BPS + FEE_BPS      # -6.5 bps adverse (since -6.5 - 7.5 = -14.0 net)
        for i in range(300, m - HORIZON):
            entry = cs[i]
            inv_e = 1e4 / entry
            fut_h = (hs[i + 1 : i + 1 + HORIZON] - entry) * inv_e
            fut_l = (ls[i + 1 : i + 1 + HORIZON] - entry) * inv_e
            end_ret = (cs[i + HORIZON] - entry) * inv_e

            # Long outcome
            l_tp = np.where(fut_h >= gross_tp)[0]
            l_sl = np.where(fut_l <= gross_sl)[0]
            t_ltp = l_tp[0] if len(l_tp) else 999
            t_lsl = l_sl[0] if len(l_sl) else 999
            if t_ltp < t_lsl:
                l_net = TP_NET_BPS
                l_win = True
            elif t_lsl < t_ltp:
                l_net = SL_NET_BPS
                l_win = False
            else:
                l_net = end_ret - FEE_BPS
                l_win = l_net >= 6.0

            # Short outcome (mirror)
            s_tp = np.where(-fut_l >= gross_tp)[0]
            s_sl = np.where(-fut_h <= gross_sl)[0]
            t_stp = s_tp[0] if len(s_tp) else 999
            t_ssl = s_sl[0] if len(s_sl) else 999
            if t_stp < t_ssl:
                s_net = TP_NET_BPS
                s_win = True
            elif t_ssl < t_stp:
                s_net = SL_NET_BPS
                s_win = False
            else:
                s_net = -end_ret - FEE_BPS
                s_win = s_net >= 6.0

            gi = idx[i]
            y_roe[gi, 0] = np.clip(l_net, -30.0, 30.0)
            y_roe[gi, 1] = np.clip(s_net, -30.0, 30.0)
            if l_win and not s_win:
                y_cls[gi] = 1
            elif s_win and not l_win:
                y_cls[gi] = 2
            elif l_win and s_win:
                y_cls[gi] = 1 if t_ltp <= t_stp else 2
            else:
                y_cls[gi] = 0
            valid[gi] = True

    return fast, slow, y_cls, y_roe, valid


def process_split(name: str, days: list[str]):
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(12, len(days))) as ex:
        results = list(ex.map(load_day_1s, days))
    fasts, slows, clss, roes, valids, closes, highs, lows, secs, segs = [], [], [], [], [], [], [], [], [], []
    seg_offset = 0
    for r in results:
        if r is None or len(r["close"]) == 0:
            continue
        f, sl, yc, yr, va = compute_features_and_labels(r)
        fasts.append(f); slows.append(sl); clss.append(yc); roes.append(yr); valids.append(va)
        closes.append(r["close"]); highs.append(r["high"]); lows.append(r["low"]); secs.append(r["sec"])
        segs.append(r["seg"] + seg_offset)
        seg_offset += int(r["seg"].max()) + 1

    fast_all = np.concatenate(fasts)
    slow_all = np.concatenate(slows)
    cls_all = np.concatenate(clss)
    roe_all = np.concatenate(roes)
    val_all = np.concatenate(valids)
    close_all = np.concatenate(closes)
    high_all = np.concatenate(highs)
    low_all = np.concatenate(lows)
    sec_all = np.concatenate(secs)
    seg_all = np.concatenate(segs)

    np.savez(
        OUT / f"{name}.npz",
        fast=fast_all, slow=slow_all, y_cls=cls_all, y_roe=roe_all, valid=val_all,
        close=close_all, high=high_all, low=low_all, sec=sec_all, seg=seg_all,
    )
    vc = cls_all[val_all]
    c0, c1, c2 = int((vc == 0).sum()), int((vc == 1).sum()), int((vc == 2).sum())
    print(f"[{name}] days={len(days)} bars={len(close_all):,} valid={int(val_all.sum()):,} "
          f"WAIT={c0:,} ({c0/max(1,len(vc))*100:.1f}%) LONG={c1:,} ({c1/max(1,len(vc))*100:.1f}%) "
          f"SHORT={c2:,} ({c2/max(1,len(vc))*100:.1f}%) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    process_split("train", TRAIN_DAYS)
    process_split("val", VAL_DAYS)
    process_split("blind", BLIND_DAYS)
