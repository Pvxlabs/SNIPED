#!/usr/bin/env python3
"""Strict spread-crossing (ask-buy / bid-sell) + directional margin audit for MicroFM-SNIPED v4-r2."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from build_and_train_v3 import extract_v3, load_sym_day_bbo_trade, SEQ_LEN
from train_v4_r2_sniped import MicroFMSnipedV4R2

CKPT_PATH = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v4_r2.pt")
FEE_RT_BPS = {"ETH": 3.0, "SOL": 3.0, "SUI": 4.0, "HYPE": 4.0, "NVDA": 1.3, "TSLA": 1.3, "MSTR": 1.3, "MU": 1.3}


@torch.no_grad()
def infer_sym_day(model, ckpt, sym: str, day: str):
    bars = load_sym_day_bbo_trade((sym, day))
    if bars is None:
        return None
    f, s, y, v = extract_v3(bars)
    f = np.clip((f - ckpt["f_med"]) / ckpt["f_iqr"], -8.0, 8.0).astype(np.float32)
    s = np.clip((s - ckpt["s_med"]) / ckpt["s_iqr"], -8.0, 8.0).astype(np.float32)
    idx = np.where(v)[0]
    if len(idx) == 0:
        return None
    offsets = np.arange(-SEQ_LEN + 1, 1)
    probs = np.zeros((len(idx), 3), dtype=np.float32)
    bs = 1024
    for st in range(0, len(idx), bs):
        b = idx[st : st + bs]
        xf = torch.from_numpy(f[b[:, None] + offsets[None, :]])
        xs = torch.from_numpy(s[b])
        probs[st : st + bs] = torch.softmax(model(xf, xs), dim=-1).numpy()
    return {
        "idx": idx,
        "probs": probs,
        "close": bars["close"],
        "bid": bars["bid"],
        "ask": bars["ask"],
        "seg": bars["seg"],
    }


def sim_strict(sp, p_th: float, margin: float, fee_bps: float,
               tp_net: float, sl_net: float, use_bbo: bool = True,
               use_skills: bool = True, cooldown: int = 5):
    idxs, probs = sp["idx"], sp["probs"]
    close, bid, ask, seg = sp["close"], sp["bid"], sp["ask"], sp["seg"]
    n_tot = len(close)
    wins = losses = 0
    net_pnl = fees = 0.0
    win_p, loss_p = [], []
    next_ok = -1
    for k, i in enumerate(idxs):
        if i < next_ok:
            continue
        p_l, p_s = float(probs[k, 1]), float(probs[k, 2])
        diff = p_l - p_s
        if p_l >= p_th and diff >= margin:
            side = 1
        elif p_s >= p_th and (-diff) >= margin:
            side = -1
        else:
            continue
        entry = float(ask[i] if side == 1 else bid[i]) if use_bbo else float(close[i])
        if entry <= 0:
            continue
        inv_e = 1e4 / entry
        horizon = 58
        skill_used = False
        ov_until = -1
        aegis_until = -1
        t = 1
        final_net = -fee_bps
        hit_j = i + 1
        while t <= horizon:
            j = i + t
            if j >= n_tot or seg[j] != seg[i]:
                break
            exit_px = float(bid[j] if side == 1 else ask[j]) if use_bbo else float(close[j])
            raw = side * (exit_px - entry) * inv_e
            if use_skills and not skill_used:
                if raw >= 2.5:
                    skill_used = True; ov_until = t + 10; horizon = min(68, horizon + 12)
                elif raw <= -6.0:
                    skill_used = True; aegis_until = t + 8; horizon = min(64, horizon + 6)
            if use_skills and t <= ov_until and raw > 0:
                gross = raw * 2.0
            elif use_skills and t <= aegis_until and raw < 0:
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
        net_pnl += pnl; fees += 10.0 * (fee_bps / 100.0)
        if pnl > 0:
            wins += 1; win_p.append(pnl)
        else:
            losses += 1; loss_p.append(pnl)
        next_ok = hit_j + cooldown
    tot = wins + losses
    return {
        "n": tot,
        "wr": round(wins / max(1, tot) * 100.0, 1),
        "net": round(net_pnl, 2),
        "avg_w": round(float(np.mean(win_p)), 2) if win_p else 0.0,
        "avg_l": round(float(np.mean(loss_p)), 2) if loss_p else 0.0,
    }


def main():
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model = MicroFMSnipedV4R2(load_v04_weights=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    p_th = float(ckpt["p_th_q90"])

    syms = ["ETH", "SOL", "SUI", "HYPE", "MSTR"]
    day = "2026-12-25"
    print(f"=== STRICT BLIND AUDIT ({day}) | p_th={p_th:.3f} ===")
    data = {}
    for s in syms:
        d = infer_sym_day(model, ckpt, s, day)
        if d is not None:
            data[s] = d

    # 1. Symmetric TP=+10% / SL=-10%, NO skills, REAL BBO spread crossing (true directional WR)
    print("\n[1] TRUE DIRECTIONAL WR (Symmetric TP +10% / SL -10%, NO skills, REAL BBO ask/bid fill)")
    for margin in (0.00, 0.05, 0.10, 0.15):
        tot_n = tot_w = 0
        tot_net = 0.0
        parts = []
        for s, sp in data.items():
            r = sim_strict(sp, p_th, margin, FEE_RT_BPS[s], tp_net=10.0, sl_net=-10.0, use_bbo=True, use_skills=False)
            tot_n += r["n"]
            tot_w += round(r["n"] * r["wr"] / 100.0)
            tot_net += r["net"]
            parts.append(f"{s}:{r['n']}t/{r['wr']}%/{r['net']:+.1f}")
        wr_all = tot_w / max(1, tot_n) * 100.0
        print(f"  margin>={margin:.2f} | ALL: {tot_n:3d}t wr={wr_all:4.1f}% net={tot_net:+6.2f} | " + "  ".join(parts))

    # 2. SNIPED TP=+8% / SL=-24% WITH skills, REAL BBO spread crossing vs naive close fill
    print("\n[2] SNIPED MODE (TP +8% / SL -24% + skills, REAL BBO ask/bid fill)")
    for margin in (0.00, 0.05, 0.08, 0.12, 0.16):
        tot_n = tot_w = 0
        tot_net = 0.0
        parts = []
        for s, sp in data.items():
            r = sim_strict(sp, p_th, margin, FEE_RT_BPS[s], tp_net=8.0, sl_net=-24.0, use_bbo=True, use_skills=True)
            tot_n += r["n"]
            tot_w += round(r["n"] * r["wr"] / 100.0)
            tot_net += r["net"]
            parts.append(f"{s}:{r['n']}t/{r['wr']}%/{r['net']:+.1f}")
        wr_all = tot_w / max(1, tot_n) * 100.0
        print(f"  margin>={margin:.2f} | ALL: {tot_n:3d}t wr={wr_all:4.1f}% net={tot_net:+6.2f} | " + "  ".join(parts))


if __name__ == "__main__":
    main()
