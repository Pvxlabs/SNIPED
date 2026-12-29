#!/usr/bin/env python3
"""Build multi-asset (ETH, SOL, SUI) 24-feature causal 1s dataset with exact SNIPED Taker labels."""
from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

BASE = Path("/hot/orion-data/canonical/parquet/venue=bitget/market=perp/stream=trade")
OUT = Path("/home/pvxlabs/dev/sniped-microfm-player/data_v2")
OUT.mkdir(parents=True, exist_ok=True)

SYMBOLS = ["ETH", "SOL", "SUI"]
TRAIN_DAYS = [f"2026-12-{d:02d}" for d in range(12, 22)]
VAL_DAYS = ["2026-12-23", "2026-12-24"]
BLIND_DAYS = ["2026-12-25"]

FEE_BPS = 7.5
# Label: does favorable excursion reach +14 bps (which with OVERDRIVE 2x = +28% gross => +20.5% net!)
# before adverse excursion hits -18 bps within 45s?
GROSS_TP_BPS = 14.0
GROSS_SL_BPS = -18.0
HORIZON = 45


def load_sym_day(args: tuple[str, str]):
    sym, day = args
    day_dir = BASE / f"symbol={sym}" / f"date={day}"
    if not day_dir.exists():
        return None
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
        side_list.append(s_arr.astype(np.int8) > 0)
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
        fl[i] = (2.0 * q_sl[b_sl].sum() - tot) / tot if tot > 0 else 0.0

    seg_ids = np.zeros(n_u, dtype=np.int32)
    cur_seg = 0
    for i in range(1, n_u):
        if uniq_sec[i] - uniq_sec[i - 1] > 3:
            cur_seg += 1
        seg_ids[i] = cur_seg

    keep = np.zeros(n_u, dtype=np.bool_)
    for s in range(cur_seg + 1):
        idx = np.where(seg_ids == s)[0]
        if len(idx) >= 600:
            keep[idx] = True

    if not keep.any():
        return None
    return {
        "sym": sym, "day": day, "sec": uniq_sec[keep], "seg": seg_ids[keep],
        "open": o[keep], "high": h[keep], "low": l[keep], "close": c[keep],
        "volume": v[keep], "flow": fl[keep],
    }


def extract_features_v2(bars: dict):
    c, o, h, l, v, fl, seg = (
        bars["close"], bars["open"], bars["high"], bars["low"],
        bars["volume"], bars["flow"], bars["seg"],
    )
    n = len(c)
    fast = np.zeros((n, 20), dtype=np.float32)
    slow = np.zeros((n, 6), dtype=np.float32)
    y_cls = np.zeros(n, dtype=np.int64)
    y_mfe = np.zeros((n, 2), dtype=np.float32)  # [long_mfe_bps, short_mfe_bps]
    valid = np.zeros(n, dtype=np.bool_)

    eps = 1e-9
    log_c = np.log(np.maximum(c, eps))
    vol_log = np.log1p(np.maximum(v, 0.0))

    for s_id in np.unique(seg):
        idx = np.where(seg == s_id)[0]
        m = len(idx)
        if m < 360:
            continue
        cs, os_, hs, ls, vs, fls = c[idx], o[idx], h[idx], l[idx], v[idx], fl[idx]
        lcs, vls = log_c[idx], vol_log[idx]

        r1 = np.zeros(m); r1[1:] = (lcs[1:] - lcs[:-1]) * 1e4
        r3 = np.zeros(m); r3[3:] = (lcs[3:] - lcs[:-3]) * 1e4
        r10 = np.zeros(m); r10[10:] = (lcs[10:] - lcs[:-10]) * 1e4
        r30 = np.zeros(m); r30[30:] = (lcs[30:] - lcs[:-30]) * 1e4
        r60 = np.zeros(m); r60[60:] = (lcs[60:] - lcs[:-60]) * 1e4

        body = (cs - os_) / np.maximum(cs, eps) * 1e4
        rng = (hs - ls) / np.maximum(cs, eps) * 1e4
        uwick = (hs - np.maximum(os_, cs)) / np.maximum(cs, eps) * 1e4
        lwick = (np.minimum(os_, cs) - ls) / np.maximum(cs, eps) * 1e4
        wick_imb = (lwick - uwick) / np.maximum(rng, 0.1)

        svol = fls * vls

        # Causal rolling helpers
        cs_r = np.cumsum(r1); cs_r2 = np.cumsum(r1 * r1)
        cs_vl = np.cumsum(vls); cs_vl2 = np.cumsum(vls * vls)
        cs_fl = np.cumsum(fls)

        def rmean(csum, w):
            s = csum.copy(); s[w:] -= csum[:-w]
            return s / np.minimum(np.arange(1, m + 1), w)

        def rstd(csum, csum2, w):
            mu = rmean(csum, w)
            mu2 = rmean(csum2, w)
            return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

        vol15 = rstd(cs_r, cs_r2, 15)
        vol60 = rstd(cs_r, cs_r2, 60)
        vol300 = rstd(cs_r, cs_r2, 300)
        v_z = (vls - rmean(cs_vl, 60)) / np.maximum(rstd(cs_vl, cs_vl2, 60), 0.1)
        fl5 = rmean(cs_fl, 5)
        fl15 = rmean(cs_fl, 15)
        fl60 = rmean(cs_fl, 60)
        fl_accel = fl5 - fl15

        # Causal 60s VWAP diff & z-score
        pv = np.cumsum(cs * vs); vv = np.cumsum(vs)
        pv60 = pv.copy(); vv60 = vv.copy()
        pv60[60:] -= pv[:-60]; vv60[60:] -= vv[:-60]
        vwap60 = np.where(vv60 > eps, pv60 / np.maximum(vv60, eps), cs)
        vwap_diff = (cs - vwap60) / np.maximum(vwap60, eps) * 1e4

        # Liquidity sweep / Range position in 60s & 300s (strictly causal)
        hi60 = np.maximum.accumulate(hs)
        lo60 = np.minimum.accumulate(ls)
        # Fast sliding window max/min via stride_tricks for w=60 and w=300
        def roll_max(arr, w):
            out = np.empty(m)
            for i in range(m):
                a = 0 if i < w else i - w + 1
                out[i] = arr[a : i + 1].max()
            return out
        def roll_min(arr, w):
            out = np.empty(m)
            for i in range(m):
                a = 0 if i < w else i - w + 1
                out[i] = arr[a : i + 1].min()
            return out

        h60 = roll_max(hs, 60); l60 = roll_min(ls, 60)
        h300 = roll_max(hs, 300); l300 = roll_min(ls, 300)
        dist_h60 = (h60 - cs) / np.maximum(cs, eps) * 1e4
        dist_l60 = (cs - l60) / np.maximum(cs, eps) * 1e4
        pos60 = (cs - l60) / np.maximum(h60 - l60, 1e-6)
        pos300 = (cs - l300) / np.maximum(h300 - l300, 1e-6)

        # RSI-14 causal
        up = np.maximum(r1, 0.0); dn = np.maximum(-r1, 0.0)
        au = rmean(np.cumsum(up), 14); ad = rmean(np.cumsum(dn), 14)
        rsi14 = (100.0 * au / np.maximum(au + ad, 1e-6) - 50.0) / 50.0

        # Flow-price absorption divergence (strong flow but small/opposite move)
        absorb = fl5 - np.tanh(r5 := r10 / 5.0)

        fast[idx, 0] = r1
        fast[idx, 1] = r3
        fast[idx, 2] = r10
        fast[idx, 3] = r30
        fast[idx, 4] = r60
        fast[idx, 5] = body
        fast[idx, 6] = rng
        fast[idx, 7] = wick_imb
        fast[idx, 8] = v_z
        fast[idx, 9] = fls
        fast[idx, 10] = fl5
        fast[idx, 11] = fl15
        fast[idx, 12] = fl_accel
        fast[idx, 13] = svol
        fast[idx, 14] = vwap_diff
        fast[idx, 15] = vol15
        fast[idx, 16] = dist_h60
        fast[idx, 17] = dist_l60
        fast[idx, 18] = rsi14
        fast[idx, 19] = absorb

        r300 = np.zeros(m); r300[300:] = (lcs[300:] - lcs[:-300]) * 1e4
        slow[idx, 0] = vol60
        slow[idx, 1] = vol300
        slow[idx, 2] = vol15 / np.maximum(vol300, 0.5)
        slow[idx, 3] = r300
        slow[idx, 4] = pos60
        slow[idx, 5] = pos300

        # Asymmetric high-hit-rate Taker burst labels
        for i in range(300, m - HORIZON):
            entry = cs[i]
            inv_e = 1e4 / entry
            fh = (hs[i + 1 : i + 1 + HORIZON] - entry) * inv_e
            fl_ = (ls[i + 1 : i + 1 + HORIZON] - entry) * inv_e

            l_tp = np.where(fh >= GROSS_TP_BPS)[0]
            l_sl = np.where(fl_ <= GROSS_SL_BPS)[0]
            t_ltp = int(l_tp[0]) if len(l_tp) else 999
            t_lsl = int(l_sl[0]) if len(l_sl) else 999
            l_win = t_ltp < t_lsl

            s_tp = np.where(-fl_ >= GROSS_TP_BPS)[0]
            s_sl = np.where(-fh <= GROSS_SL_BPS)[0]
            t_stp = int(s_tp[0]) if len(s_tp) else 999
            t_ssl = int(s_sl[0]) if len(s_sl) else 999
            s_win = t_stp < t_ssl

            gi = idx[i]
            y_mfe[gi, 0] = np.clip(float(fh.max()), 0.0, 60.0)
            y_mfe[gi, 1] = np.clip(float((-fl_).max()), 0.0, 60.0)
            if l_win and not s_win:
                y_cls[gi] = 1
            elif s_win and not l_win:
                y_cls[gi] = 2
            elif l_win and s_win:
                y_cls[gi] = 1 if t_ltp <= t_stp else 2
            else:
                y_cls[gi] = 0
            valid[gi] = True

    return fast, slow, y_cls, y_mfe, valid


def build_split(name: str, symbols: list[str], days: list[str]):
    t0 = time.time()
    tasks = [(sym, d) for sym in symbols for d in days]
    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(load_sym_day, tasks))

    fasts, slows, clss, mfes, valids, closes, highs, lows, flows, secs, segs, syms = (
        [], [], [], [], [], [], [], [], [], [], [], []
    )
    seg_offset = 0
    sym_map = {s: i for i, s in enumerate(SYMBOLS)}
    for r in results:
        if r is None or len(r["close"]) == 0:
            continue
        f, sl, yc, ym, va = extract_features_v2(r)
        fasts.append(f); slows.append(sl); clss.append(yc); mfes.append(ym); valids.append(va)
        closes.append(r["close"]); highs.append(r["high"]); lows.append(r["low"])
        flows.append(r["flow"]); secs.append(r["sec"])
        segs.append(r["seg"] + seg_offset)
        syms.append(np.full(len(r["close"]), sym_map[r["sym"]], dtype=np.int8))
        seg_offset += int(r["seg"].max()) + 1

    np.savez(
        OUT / f"{name}.npz",
        fast=np.concatenate(fasts), slow=np.concatenate(slows),
        y_cls=np.concatenate(clss), y_mfe=np.concatenate(mfes),
        valid=np.concatenate(valids), close=np.concatenate(closes),
        high=np.concatenate(highs), low=np.concatenate(lows),
        flow=np.concatenate(flows), sec=np.concatenate(secs),
        seg=np.concatenate(segs), sym=np.concatenate(syms),
    )
    va_all = np.concatenate(valids)
    yc_all = np.concatenate(clss)[va_all]
    c0, c1, c2 = int((yc_all == 0).sum()), int((yc_all == 1).sum()), int((yc_all == 2).sum())
    print(f"[{name}] syms={symbols} bars={len(va_all):,} valid={int(va_all.sum()):,} "
          f"WAIT={c0/len(yc_all)*100:.1f}% LONG={c1/len(yc_all)*100:.1f}% SHORT={c2/len(yc_all)*100:.1f}% ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    build_split("train", SYMBOLS, TRAIN_DAYS)
    build_split("val", SYMBOLS, VAL_DAYS)
    build_split("blind_eth", ["ETH"], BLIND_DAYS)
    build_split("blind_sol", ["SOL"], BLIND_DAYS)
