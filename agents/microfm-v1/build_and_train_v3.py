#!/usr/bin/env python3
"""MicroFM-SNIPED v3: Single-Venue Bitget BBO + Trade Multi-Asset (ETH/SOL/SUI/HYPE) + Full Skill Policy."""
from __future__ import annotations
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(16)
torch.manual_seed(42)
np.random.seed(42)

TRADE_BASE = Path("/hot/orion-data/canonical/parquet/venue=bitget/market=perp/stream=trade")
BBO_BASE = Path("/hot/orion-data/canonical/parquet/venue=bitget/market=perp/stream=bbo")
MODEL_PATH = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v3.pt")

SYMBOLS = ["ETH", "SOL", "SUI", "HYPE"]
TRAIN_DAYS = [f"2026-12-{d:02d}" for d in range(12, 22)]
VAL_DAYS = ["2026-12-23", "2026-12-24"]
BLIND_DAYS = ["2026-12-25"]

SEQ_LEN = 32
FEE_BPS = 7.5
GROSS_TP_BPS = 14.0
GROSS_SL_BPS = -18.0
HORIZON = 45


def load_sym_day_bbo_trade(args: tuple[str, str]):
    sym, day = args
    bbo_dir = BBO_BASE / f"symbol={sym}" / f"date={day}"
    tr_dir = TRADE_BASE / f"symbol={sym}" / f"date={day}"
    if not bbo_dir.exists() or not tr_dir.exists():
        return None
    bbo_files = sorted(bbo_dir.glob("*.parquet"))
    tr_files = sorted(tr_dir.glob("*.parquet"))
    if not bbo_files:
        return None

    # 1. Load BBO -> 1-second continuous spine (last BBO per second)
    bts_l, bid_l, ask_l, bsz_l, asz_l = [], [], [], [], []
    for f in bbo_files:
        tbl = pq.read_table(f, columns=["exch_ts_ns", "bid", "ask", "bid_sz", "ask_sz"])
        if tbl.num_rows == 0:
            continue
        bts_l.append(tbl["exch_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64))
        bid_l.append(tbl["bid"].to_numpy(zero_copy_only=False).astype(np.float64))
        ask_l.append(tbl["ask"].to_numpy(zero_copy_only=False).astype(np.float64))
        bsz_l.append(tbl["bid_sz"].to_numpy(zero_copy_only=False).astype(np.float64))
        asz_l.append(tbl["ask_sz"].to_numpy(zero_copy_only=False).astype(np.float64))
    if not bts_l:
        return None
    bts = np.concatenate(bts_l); bid = np.concatenate(bid_l); ask = np.concatenate(ask_l)
    bsz = np.concatenate(bsz_l); asz = np.concatenate(asz_l)
    ord_b = np.argsort(bts, kind="mergesort")
    bts, bid, ask, bsz, asz = bts[ord_b], bid[ord_b], ask[ord_b], bsz[ord_b], asz[ord_b]

    bsec = bts // 1_000_000_000
    # Last index per unique second
    uniq_sec, first_idx, counts = np.unique(bsec, return_index=True, return_counts=True)
    last_idx = first_idx + counts - 1
    n_u = len(uniq_sec)
    if n_u < 600:
        return None

    b_bid = bid[last_idx]; b_ask = ask[last_idx]
    b_bsz = bsz[last_idx]; b_asz = asz[last_idx]
    mid = 0.5 * (b_bid + b_ask)

    # High/Low from BBO mid within each second
    hi = np.empty(n_u, dtype=np.float64)
    lo = np.empty(n_u, dtype=np.float64)
    op = np.empty(n_u, dtype=np.float64)
    raw_mid = 0.5 * (bid + ask)
    for i in range(n_u):
        a = first_idx[i]; b = a + counts[i]
        sl = raw_mid[a:b]
        op[i] = sl[0]; hi[i] = sl.max(); lo[i] = sl.min()
    cl = mid.copy()

    # 2. Overlay Trade volume & signed flow aligned onto uniq_sec
    vol = np.zeros(n_u, dtype=np.float64)
    flow = np.zeros(n_u, dtype=np.float64)
    if tr_files:
        tts_l, tsz_l, tsd_l = [], [], []
        for f in tr_files:
            tbl = pq.read_table(f, columns=["exch_ts_ns", "size", "side"])
            if tbl.num_rows == 0:
                continue
            tts_l.append(tbl["exch_ts_ns"].to_numpy(zero_copy_only=False).astype(np.int64))
            tsz_l.append(tbl["size"].to_numpy(zero_copy_only=False).astype(np.float64))
            tsd_l.append(tbl["side"].to_numpy(zero_copy_only=False).astype(np.int8) > 0)
        if tts_l:
            tsec = np.concatenate(tts_l) // 1_000_000_000
            tsz = np.concatenate(tsz_l)
            tbuy = np.concatenate(tsd_l)
            pos = np.searchsorted(uniq_sec, tsec)
            valid_t = (pos < n_u) & (uniq_sec[np.minimum(pos, n_u - 1)] == tsec)
            pos = pos[valid_t]; tsz = tsz[valid_t]; tbuy = tbuy[valid_t]
            np.add.at(vol, pos, tsz)
            signed = np.where(tbuy, tsz, -tsz)
            net_v = np.zeros(n_u, dtype=np.float64)
            np.add.at(net_v, pos, signed)
            flow = np.where(vol > 0, net_v / np.maximum(vol, 1e-12), 0.0)

    # Split into contiguous segments (gap <= 3s, length >= 600s)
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
        "open": op[keep], "high": hi[keep], "low": lo[keep], "close": cl[keep],
        "bid": b_bid[keep], "ask": b_ask[keep], "bid_sz": b_bsz[keep], "ask_sz": b_asz[keep],
        "volume": vol[keep], "flow": flow[keep],
    }


def extract_v3(bars: dict):
    c, o, h, l, v, fl, seg = (
        bars["close"], bars["open"], bars["high"], bars["low"],
        bars["volume"], bars["flow"], bars["seg"],
    )
    bid, ask, bsz, asz = bars["bid"], bars["ask"], bars["bid_sz"], bars["ask_sz"]
    n = len(c)
    fast = np.zeros((n, 24), dtype=np.float32)
    slow = np.zeros((n, 6), dtype=np.float32)
    y_cls = np.zeros(n, dtype=np.int64)
    valid = np.zeros(n, dtype=np.bool_)
    eps = 1e-9
    log_c = np.log(np.maximum(c, eps))
    vol_log = np.log1p(np.maximum(v, 0.0))

    # Single-venue BBO microstructure features
    tot_sz = np.maximum(bsz + asz, eps)
    bbo_imb = (bsz - asz) / tot_sz
    micro_px = (bid * asz + ask * bsz) / tot_sz
    micro_bps = (micro_px - c) / np.maximum(c, eps) * 1e4
    spread_bps = (ask - bid) / np.maximum(c, eps) * 1e4

    for s_id in np.unique(seg):
        idx = np.where(seg == s_id)[0]
        m = len(idx)
        if m < 360:
            continue
        cs, os_, hs, ls, vs, fls = c[idx], o[idx], h[idx], l[idx], v[idx], fl[idx]
        lcs, vls = log_c[idx], vol_log[idx]
        bi, mb, spb = bbo_imb[idx], micro_bps[idx], spread_bps[idx]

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

        cs_r = np.cumsum(r1); cs_r2 = np.cumsum(r1 * r1)
        cs_vl = np.cumsum(vls); cs_vl2 = np.cumsum(vls * vls)
        cs_fl = np.cumsum(fls); cs_bi = np.cumsum(bi)

        def rmean(csum, w):
            s = csum.copy(); s[w:] -= csum[:-w]
            return s / np.minimum(np.arange(1, m + 1), w)
        def rstd(csum, csum2, w):
            mu = rmean(csum, w); mu2 = rmean(csum2, w)
            return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))

        vol15 = rstd(cs_r, cs_r2, 15)
        vol60 = rstd(cs_r, cs_r2, 60)
        vol300 = rstd(cs_r, cs_r2, 300)
        v_z = (vls - rmean(cs_vl, 60)) / np.maximum(rstd(cs_vl, cs_vl2, 60), 0.1)
        fl5 = rmean(cs_fl, 5); fl15 = rmean(cs_fl, 15)
        bi5 = rmean(cs_bi, 5); bi_diff = bi - bi5
        bbo_div = bi - fls  # wall absorption divergence

        pv = np.cumsum(cs * np.maximum(vs, 1e-6)); vv = np.cumsum(np.maximum(vs, 1e-6))
        pv60 = pv.copy(); vv60 = vv.copy()
        pv60[60:] -= pv[:-60]; vv60[60:] -= vv[:-60]
        vwap60 = pv60 / np.maximum(vv60, eps)
        vwap_diff = (cs - vwap60) / np.maximum(vwap60, eps) * 1e4

        # Fast sliding window max/min
        h60 = np.array([hs[max(0, i - 59) : i + 1].max() for i in range(m)])
        l60 = np.array([ls[max(0, i - 59) : i + 1].min() for i in range(m)])
        h300 = np.array([hs[max(0, i - 299) : i + 1].max() for i in range(m)])
        l300 = np.array([ls[max(0, i - 299) : i + 1].min() for i in range(m)])
        pos60 = (cs - l60) / np.maximum(h60 - l60, 1e-6)
        pos300 = (cs - l300) / np.maximum(h300 - l300, 1e-6)

        up = np.maximum(r1, 0.0); dn = np.maximum(-r1, 0.0)
        au = rmean(np.cumsum(up), 14); ad = rmean(np.cumsum(dn), 14)
        rsi14 = (100.0 * au / np.maximum(au + ad, 1e-6) - 50.0) / 50.0

        fast[idx, 0] = r1; fast[idx, 1] = r3; fast[idx, 2] = r10; fast[idx, 3] = r30; fast[idx, 4] = r60
        fast[idx, 5] = body; fast[idx, 6] = rng; fast[idx, 7] = wick_imb
        fast[idx, 8] = v_z; fast[idx, 9] = fls; fast[idx, 10] = fl5; fast[idx, 11] = fl15
        fast[idx, 12] = fl5 - fl15; fast[idx, 13] = fls * vls; fast[idx, 14] = vwap_diff
        fast[idx, 15] = vol15; fast[idx, 16] = rsi14; fast[idx, 17] = pos60
        # 6 single-venue BBO microstructure features
        fast[idx, 18] = bi
        fast[idx, 19] = bi5
        fast[idx, 20] = bi_diff
        fast[idx, 21] = mb
        fast[idx, 22] = spb
        fast[idx, 23] = bbo_div

        r300 = np.zeros(m); r300[300:] = (lcs[300:] - lcs[:-300]) * 1e4
        slow[idx, 0] = vol60; slow[idx, 1] = vol300
        slow[idx, 2] = vol15 / np.maximum(vol300, 0.5)
        slow[idx, 3] = r300; slow[idx, 4] = pos60; slow[idx, 5] = pos300

        for i in range(300, m - HORIZON):
            entry = cs[i]; inv_e = 1e4 / entry
            fh = (hs[i + 1 : i + 1 + HORIZON] - entry) * inv_e
            fl_ = (ls[i + 1 : i + 1 + HORIZON] - entry) * inv_e
            l_tp = np.where(fh >= GROSS_TP_BPS)[0]; l_sl = np.where(fl_ <= GROSS_SL_BPS)[0]
            t_ltp = int(l_tp[0]) if len(l_tp) else 999; t_lsl = int(l_sl[0]) if len(l_sl) else 999
            l_win = t_ltp < t_lsl

            s_tp = np.where(-fl_ >= GROSS_TP_BPS)[0]; s_sl = np.where(-fh <= GROSS_SL_BPS)[0]
            t_stp = int(s_tp[0]) if len(s_tp) else 999; t_ssl = int(s_sl[0]) if len(s_sl) else 999
            s_win = t_stp < t_ssl

            gi = idx[i]
            if l_win and not s_win:
                y_cls[gi] = 1
            elif s_win and not l_win:
                y_cls[gi] = 2
            elif l_win and s_win:
                y_cls[gi] = 1 if t_ltp <= t_stp else 2
            else:
                y_cls[gi] = 0
            valid[gi] = True

    return fast, slow, y_cls, valid


class MicroFMSnipedV3(nn.Module):
    def __init__(self, fast_dim: int = 24, slow_dim: int = 6, hidden: int = 48):
        super().__init__()
        self.proj = nn.Linear(fast_dim, hidden)
        self.conv = nn.Conv1d(hidden, hidden, kernel_size=3, padding=2)
        self.norm1 = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True)
        self.slow_enc = nn.Sequential(
            nn.Linear(slow_dim, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, hidden * 2),
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.25)
        self.cls_head = nn.Linear(hidden, 3)

    def forward(self, xf, xs):
        x = F.gelu(self.proj(xf))
        xc = self.conv(x.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2)
        x = self.norm1(x + F.gelu(xc))
        h = self.gru(x)[0][:, -1, :]
        gamma, beta = self.slow_enc(xs).chunk(2, dim=-1)
        h = self.drop(self.norm2(h * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta))
        return self.cls_head(h)


def build_mem_split(symbols, days):
    tasks = [(s, d) for s in symbols for d in days]
    with ProcessPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(load_sym_day_bbo_trade, tasks))
    fasts, slows, clss, valids, closes, segs = [], [], [], [], [], []
    seg_off = 0
    for r in results:
        if r is None:
            continue
        f, sl, yc, va = extract_v3(r)
        fasts.append(f); slows.append(sl); clss.append(yc); valids.append(va)
        closes.append(r["close"]); segs.append(r["seg"] + seg_off)
        seg_off += int(r["seg"].max()) + 1
    if not fasts:
        return None
    return {
        "fast": np.concatenate(fasts), "slow": np.concatenate(slows),
        "y_cls": np.concatenate(clss), "valid": np.concatenate(valids),
        "close": np.concatenate(closes), "seg": np.concatenate(segs),
    }


def scale_split(sp, f_med, f_iqr, s_med, s_iqr):
    f = np.clip((sp["fast"] - f_med) / f_iqr, -8.0, 8.0).astype(np.float32)
    s = np.clip((sp["slow"] - s_med) / s_iqr, -8.0, 8.0).astype(np.float32)
    seg = sp["seg"]
    idxs = np.where(sp["valid"])[0]
    keep = np.array([i for i in idxs if i >= SEQ_LEN - 1 and seg[i] == seg[i - SEQ_LEN + 1]], dtype=np.int64)
    return {"fast": f, "slow": s, "y_cls": sp["y_cls"], "idx": keep, "close": sp["close"], "seg": seg}


@torch.no_grad()
def predict_probs(model, sp, batch_size=1024):
    model.eval()
    idxs = sp["idx"]
    probs = np.zeros((len(idxs), 3), dtype=np.float32)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    for st in range(0, len(idxs), batch_size):
        b = idxs[st : st + batch_size]
        xf = torch.from_numpy(sp["fast"][b[:, None] + offsets[None, :]])
        xs = torch.from_numpy(sp["slow"][b])
        probs[st : st + batch_size] = F.softmax(model(xf, xs), dim=-1).numpy()
    return probs


def sim_v3(sp, probs, p_th: float, tp_net: float, sl_net: float, fee_bps: float = 7.5, ov_trig: float = 2.5, aegis_trig: float = -10.0, cooldown: int = 4):
    """Exact SNIPED 100x simulator with OVERDRIVE + AEGIS smart skill selection & VIP3/custom fee."""
    idxs, close, seg = sp["idx"], sp["close"], sp["seg"]
    n_tot = len(close)
    wins = losses = 0
    net_pnl = fees = 0.0
    win_p, loss_p = [], []
    next_ok = -1
    hours = len(idxs) / 3600.0

    for k, i in enumerate(idxs):
        if i < next_ok:
            continue
        p_l, p_s = float(probs[k, 1]), float(probs[k, 2])
        side = 1 if (p_l >= p_th and p_l > p_s) else (-1 if (p_s >= p_th and p_s > p_l) else 0)
        if side == 0:
            continue

        entry = close[i]; inv_e = 1e4 / entry
        horizon = 58
        skill_used = False
        ov_until = -1
        aegis_until = -1
        t = 1
        final_net = -fee_bps
        hit_j = i + 1

        while t <= horizon and (i + t) < n_tot and seg[i + t] == seg[i]:
            j = i + t
            raw = (close[j] - entry) * inv_e if side == 1 else (entry - close[j]) * inv_e

            if not skill_used:
                if raw >= ov_trig:
                    skill_used = True
                    ov_until = t + 10
                    horizon = min(70, horizon + 12)
                elif raw <= aegis_trig:
                    skill_used = True
                    aegis_until = t + 8
                    horizon = min(64, horizon + 6)

            if t <= ov_until and raw > 0:
                gross = raw * 2.0
            elif t <= aegis_until and raw < 0:
                gross = raw * 0.35
            else:
                gross = raw
            net = gross - fee_bps

            if net >= tp_net:
                final_net = net; hit_j = j; break
            if net <= sl_net:
                final_net = net; hit_j = j; break
            if net <= -95.0:
                final_net = -100.0; hit_j = j; break
            final_net = net; hit_j = j
            t += 1

        pnl = 10.0 * (final_net / 100.0)
        net_pnl += pnl
        fees += 10.0 * (fee_bps / 100.0)
        if pnl > 0:
            wins += 1; win_p.append(pnl)
        else:
            losses += 1; loss_p.append(pnl)
        next_ok = hit_j + cooldown

    tot = wins + losses
    return {
        "trades": tot, "tph": round(tot / max(hours, 1e-6), 1),
        "wr": round(wins / max(1, tot) * 100.0, 1),
        "net": round(net_pnl, 2), "gross": round(net_pnl + fees, 2), "fees": round(fees, 2),
        "avg_w": round(float(np.mean(win_p)), 2) if win_p else 0.0,
        "avg_l": round(float(np.mean(loss_p)), 2) if loss_p else 0.0,
    }


def main():
    t0 = time.time()
    print("Loading Bitget BBO + Trade 1s bars across ETH, SOL, SUI, HYPE...", flush=True)
    tr_raw = build_mem_split(SYMBOLS, TRAIN_DAYS)
    va_raw = build_mem_split(SYMBOLS, VAL_DAYS)
    bl_syms = {}
    for s in SYMBOLS:
        d = build_mem_split([s], BLIND_DAYS)
        if d is not None:
            bl_syms[s] = d
    print(f"Loaded train={int(tr_raw['valid'].sum()):,} val={int(va_raw['valid'].sum()):,} "
          f"blind={ {k: int(v['valid'].sum()) for k, v in bl_syms.items()} } in {time.time()-t0:.1f}s", flush=True)

    tm = tr_raw["valid"]
    f_med = np.median(tr_raw["fast"][tm], axis=0).astype(np.float32)
    f_iqr = np.maximum(np.percentile(tr_raw["fast"][tm], 75, axis=0) - np.percentile(tr_raw["fast"][tm], 25, axis=0), 1e-4).astype(np.float32)
    s_med = np.median(tr_raw["slow"][tm], axis=0).astype(np.float32)
    s_iqr = np.maximum(np.percentile(tr_raw["slow"][tm], 75, axis=0) - np.percentile(tr_raw["slow"][tm], 25, axis=0), 1e-4).astype(np.float32)

    tr = scale_split(tr_raw, f_med, f_iqr, s_med, s_iqr)
    va = scale_split(va_raw, f_med, f_iqr, s_med, s_iqr)
    bls = {k: scale_split(v, f_med, f_iqr, s_med, s_iqr) for k, v in bl_syms.items()}

    model = MicroFMSnipedV3()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-2)
    epochs = 12
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    best_ce, best_state = 1e9, None

    for ep in range(1, epochs + 1):
        model.train()
        sub = tr["idx"][(ep - 1) % 6 :: 6]
        perm = sub[np.random.permutation(len(sub))]
        for st in range(0, len(perm), 256):
            b = perm[st : st + 256]
            xf = torch.from_numpy(tr["fast"][b[:, None] + offsets[None, :]])
            xs = torch.from_numpy(tr["slow"][b])
            yc = torch.from_numpy(tr["y_cls"][b])
            loss = F.cross_entropy(model(xf, xs), yc, label_smoothing=0.05)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        vp = predict_probs(model, va)
        ce = -float(np.mean(np.log(np.clip(vp[np.arange(len(va["idx"])), va["y_cls"][va["idx"]]], 1e-6, 1.0))))
        if ce < best_ce:
            best_ce = ce; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12):
            print(f"ep={ep:2d} val_ce={ce:.4f} best={best_ce:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    va_p = predict_probs(model, va)
    vp_max = np.maximum(va_p[:, 1], va_p[:, 2])

    # Pick operating threshold on VAL (strict zero-leakage)
    p_th = float(np.quantile(vp_max, 0.85))
    print(f"\n=== VAL (Dec 23-24, p>={p_th:.3f} [q85]) ===", flush=True)
    for fee in (7.5, 3.0):
        print(f"  fee={fee:.1f}bps -> {sim_v3(va, va_p, p_th, tp_net=10.0, sl_net=-22.0, fee_bps=fee)}", flush=True)

    print(f"\n=== STRICT BLIND TEST (Dec 25, p>={p_th:.3f} from VAL — ZERO LEAKAGE) ===", flush=True)
    for sym, bsp in bls.items():
        bp = predict_probs(model, bsp)
        r_vip3 = sim_v3(bsp, bp, p_th, tp_net=10.0, sl_net=-22.0, fee_bps=7.5)
        r_arena = sim_v3(bsp, bp, p_th, tp_net=10.0, sl_net=-22.0, fee_bps=3.0)
        print(f"  {sym:<4} [VIP3  7.5bps] -> {r_vip3}", flush=True)
        print(f"  {sym:<4} [Arena 3.0bps] -> {r_arena}", flush=True)

    torch.save({
        "state_dict": best_state,
        "f_med": f_med, "f_iqr": f_iqr, "s_med": s_med, "s_iqr": s_iqr,
        "p_th": p_th, "seq_len": SEQ_LEN,
    }, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
