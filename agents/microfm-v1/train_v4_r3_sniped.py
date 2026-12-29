#!/usr/bin/env python3
"""MicroFM-SNIPED v4-r3: Orthogonal Direction + Magnitude + Spread-Crossed Edge Readout
on top of Frozen Orion-MicroFM v0.4-r2 CT-GatedSSM Backbone (Single-Venue Bitget BBO+Trade).

Fixes v4-r2 volatility-collapse by decomposing targets into:
  1. Pure Directional BCE (conditioned on |ret_H| >= 4bp so it CANNOT cheat with volatility)
  2. Move Magnitude Huber (|ret_H| in bps)
  3. Spread-Crossed Net Edge Huber (ask->bid long_edge_bps, bid->ask short_edge_bps)
Evaluated strictly with REAL BBO ask/bid spread-crossing + exact Group A/B/C Bitget Taker fees.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_and_train_v3 import (
    SEQ_LEN,
    extract_v3,
    load_sym_day_bbo_trade,
)
from train_v4_r2_sniped import (
    BLIND_DAYS,
    SYM_FEE_RT_BPS as FEE_RT_BPS,
    FrozenCTGatedSSMLayer,
    SYMBOLS,
    TRAIN_DAYS,
    V04_R2_CKPT,
    VAL_DAYS,
)

OUT_MODEL_PATH = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v4_r3.pt")
HORIZON = 45  # 45s directional horizon inside 60s SNIPED round


class MicroFMSnipedV4R3(nn.Module):
    """Frozen v0.4-r2 CT-GatedSSM core + orthogonal Direction / Magnitude / Spread-Crossed Edge heads."""
    def __init__(self, f_dim: int = 24, s_dim: int = 6, load_v04_weights: bool = True) -> None:
        super().__init__()
        self.sv_adapter = nn.Sequential(
            nn.Linear(f_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.layer1 = FrozenCTGatedSSMLayer(64, 128)
        self.inter_proj = nn.Linear(128, 40)
        self.layer2 = FrozenCTGatedSSMLayer(40, 128)

        if load_v04_weights and V04_R2_CKPT.exists():
            ckpt = torch.load(V04_R2_CKPT, map_location="cpu", weights_only=False)
            sd = ckpt["model_state_dict"]
            self.layer1.load_state_dict({
                "log_tau_base": sd["fast_core.layer1.log_tau_base"],
                "w_g.weight": sd["fast_core.layer1.w_g.weight"],
                "w_s.weight": sd["fast_core.layer1.w_s.weight"],
                "w_s.bias": sd["fast_core.layer1.w_s.bias"],
                "w_tau.weight": sd["fast_core.layer1.w_tau.weight"],
            })
            self.inter_proj.load_state_dict({
                "weight": sd["fast_core.inter_proj.weight"],
                "bias": sd["fast_core.inter_proj.bias"],
            })
            self.layer2.load_state_dict({
                "log_tau_base": sd["fast_core.layer2.log_tau_base"],
                "w_g.weight": sd["fast_core.layer2.w_g.weight"],
                "w_s.weight": sd["fast_core.layer2.w_s.weight"],
                "w_s.bias": sd["fast_core.layer2.w_s.bias"],
                "w_tau.weight": sd["fast_core.layer2.w_tau.weight"],
            })

        for mod in (self.layer1, self.inter_proj, self.layer2):
            for p in mod.parameters():
                p.requires_grad = False

        self.slow_film = nn.Sequential(
            nn.Linear(s_dim, 64),
            nn.GELU(),
            nn.Linear(64, 256),
        )
        self.trunk = nn.Sequential(
            nn.LayerNorm(128 + s_dim),
            nn.Linear(128 + s_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        # Head 1: Pure directional logit P(up | move)
        self.dir_head = nn.Linear(64, 1)
        # Head 2: Move magnitude |ret_45s| in bps (softplus > 0)
        self.mag_head = nn.Linear(64, 1)
        # Head 3: Spread-crossed net edge [long_edge_bps, short_edge_bps]
        self.edge_head = nn.Linear(64, 2)

    def forward(self, xf: torch.Tensor, xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.sv_adapter(xf)
        h1 = self.layer1(z, dt=1.0)
        m1 = F.gelu(self.inter_proj(h1))
        h2 = self.layer2(m1, dt=1.0)[:, -1, :]
        gb = self.slow_film(xs)
        gamma, beta = gb[:, :128], gb[:, 128:]
        h_mod = h2 * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        feat = self.trunk(torch.cat([h_mod, xs], dim=-1))
        dir_logit = self.dir_head(feat).squeeze(-1)
        mag_bps = F.softplus(self.mag_head(feat).squeeze(-1))
        edges_bps = self.edge_head(feat)
        return dir_logit, mag_bps, edges_bps


def compute_orthogonal_targets(bars: dict, horizon: int = HORIZON):
    """Compute spread-crossed 45s future returns (strictly within same contiguous segment)."""
    c = bars["close"]
    bid = bars["bid"]
    ask = bars["ask"]
    seg = bars["seg"]
    n = len(c)
    mid = 0.5 * (bid + ask)
    mid = np.where((bid > 0) & (ask > 0), mid, c)
    bid_s = np.where(bid > 0, bid, c)
    ask_s = np.where(ask > 0, ask, c)

    mid_ret = np.zeros(n, dtype=np.float32)
    long_edge = np.zeros(n, dtype=np.float32)
    short_edge = np.zeros(n, dtype=np.float32)
    valid_t = np.zeros(n, dtype=bool)

    if n > horizon:
        same_seg = seg[:-horizon] == seg[horizon:]
        # Use 15s-to-45s average future bid/ask to reduce single-second endpoint noise
        # (fast cumulative sum over [t+15, t+45])
        cs_m = np.concatenate([[0.0], np.cumsum(mid)])
        cs_b = np.concatenate([[0.0], np.cumsum(bid_s)])
        cs_a = np.concatenate([[0.0], np.cumsum(ask_s)])
        w0, w1 = 15, horizon
        wlen = float(w1 - w0)
        idx = np.arange(0, n - horizon)
        fut_mid = (cs_m[idx + w1 + 1] - cs_m[idx + w0 + 1]) / wlen
        fut_bid = (cs_b[idx + w1 + 1] - cs_b[idx + w0 + 1]) / wlen
        fut_ask = (cs_a[idx + w1 + 1] - cs_a[idx + w0 + 1]) / wlen

        eps = 1e-9
        mr = (fut_mid - mid[idx]) / np.maximum(mid[idx], eps) * 1e4
        le = (fut_bid - ask_s[idx]) / np.maximum(ask_s[idx], eps) * 1e4
        se = (bid_s[idx] - fut_ask) / np.maximum(bid_s[idx], eps) * 1e4

        mid_ret[: n - horizon] = np.clip(mr, -80.0, 80.0)
        long_edge[: n - horizon] = np.clip(le, -80.0, 80.0)
        short_edge[: n - horizon] = np.clip(se, -80.0, 80.0)
        valid_t[: n - horizon] = same_seg & (bid_s[idx] > 0) & (ask_s[idx] > 0)

    return mid_ret, long_edge, short_edge, valid_t


def build_split_v4r3(syms: list[str], days: list[str]):
    tasks = [(s, d) for s in syms for d in days]
    with ProcessPoolExecutor(max_workers=16) as ex:
        raw_list = list(ex.map(load_sym_day_bbo_trade, tasks))
    fasts, slows, valids = [], [], []
    mrs, les, ses = [], [], []
    closes, bids, asks, segs = [], [], [], []
    seg_off = 0
    for bars in raw_list:
        if bars is None:
            continue
        f, s, _y, v = extract_v3(bars)
        mr, le, se, vt = compute_orthogonal_targets(bars)
        fasts.append(f); slows.append(s); valids.append(v & vt)
        mrs.append(mr); les.append(le); ses.append(se)
        closes.append(bars["close"]); bids.append(bars["bid"]); asks.append(bars["ask"])
        segs.append(bars["seg"] + seg_off)
        seg_off += int(bars["seg"].max()) + 1
    if not fasts:
        return None
    return {
        "fast": np.concatenate(fasts, axis=0),
        "slow": np.concatenate(slows, axis=0),
        "valid": np.concatenate(valids, axis=0),
        "mid_ret": np.concatenate(mrs, axis=0),
        "long_edge": np.concatenate(les, axis=0),
        "short_edge": np.concatenate(ses, axis=0),
        "close": np.concatenate(closes, axis=0),
        "bid": np.concatenate(bids, axis=0),
        "ask": np.concatenate(asks, axis=0),
        "seg": np.concatenate(segs, axis=0),
    }


@torch.no_grad()
def predict_v4r3(model: nn.Module, sp: dict, bs: int = 1024):
    model.eval()
    idx = sp["idx"]
    offsets = np.arange(-SEQ_LEN + 1, 1)
    n = len(idx)
    p_up = np.zeros(n, dtype=np.float32)
    mag = np.zeros(n, dtype=np.float32)
    edges = np.zeros((n, 2), dtype=np.float32)
    for st in range(0, n, bs):
        b = idx[st : st + bs]
        xf = torch.from_numpy(sp["fast"][b[:, None] + offsets[None, :]])
        xs = torch.from_numpy(sp["slow"][b])
        dl, mb, ed = model(xf, xs)
        p_up[st : st + bs] = torch.sigmoid(dl).numpy()
        mag[st : st + bs] = mb.numpy()
        edges[st : st + bs] = ed.numpy()
    return p_up, mag, edges


def sim_v4r3_strict(sp, p_up, edges, dir_margin: float, min_edge_bps: float, fee_bps: float,
                    tp_net: float, sl_net: float, use_skills: bool = True, cooldown: int = 5):
    idxs = sp["idx"]
    bid, ask, seg = sp["bid"], sp["ask"], sp["seg"]
    n_tot = len(bid)
    wins = losses = 0
    net_pnl = 0.0
    next_ok = -1
    for k, i in enumerate(idxs):
        if i < next_ok:
            continue
        pu = float(p_up[k])
        el, es = float(edges[k, 0]), float(edges[k, 1])
        if (pu - 0.5) >= dir_margin and (el - fee_bps) >= min_edge_bps:
            side = 1
        elif (0.5 - pu) >= dir_margin and (es - fee_bps) >= min_edge_bps:
            side = -1
        else:
            continue
        entry = float(ask[i] if side == 1 else bid[i])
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
            exit_px = float(bid[j] if side == 1 else ask[j])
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
        net_pnl += pnl
        if pnl > 0:
            wins += 1
        else:
            losses += 1
        next_ok = hit_j + cooldown
    tot = wins + losses
    return {"n": tot, "wr": round(wins / max(1, tot) * 100.0, 1), "net": round(net_pnl, 2)}


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    print("Loading 8-symbol Bitget BBO+Trade for v4-r3 orthogonal training...", flush=True)
    tr_raw = build_split_v4r3(SYMBOLS, TRAIN_DAYS)
    va_raw = build_split_v4r3(SYMBOLS, VAL_DAYS)
    bl_syms = {}
    for s in SYMBOLS:
        d = build_split_v4r3([s], BLIND_DAYS)
        if d is not None:
            bl_syms[s] = d

    # Causal normalization fit strictly on TRAIN
    tr_v = tr_raw["valid"]
    f_med = np.median(tr_raw["fast"][tr_v], axis=0).astype(np.float32)
    f_iqr = np.maximum(
        np.percentile(tr_raw["fast"][tr_v], 75, axis=0) - np.percentile(tr_raw["fast"][tr_v], 25, axis=0),
        1e-4,
    ).astype(np.float32)
    s_med = np.median(tr_raw["slow"][tr_v], axis=0).astype(np.float32)
    s_iqr = np.maximum(
        np.percentile(tr_raw["slow"][tr_v], 75, axis=0) - np.percentile(tr_raw["slow"][tr_v], 25, axis=0),
        1e-4,
    ).astype(np.float32)

    def norm_sp(sp):
        sp["fast"] = np.clip((sp["fast"] - f_med) / f_iqr, -8.0, 8.0).astype(np.float32)
        sp["slow"] = np.clip((sp["slow"] - s_med) / s_iqr, -8.0, 8.0).astype(np.float32)
        sp["idx"] = np.where(sp["valid"])[0]
        return sp

    tr_sp = norm_sp(tr_raw)
    va_sp = norm_sp(va_raw)
    for s in bl_syms:
        bl_syms[s] = norm_sp(bl_syms[s])

    print(
        f"Loaded train={len(tr_sp['idx']):,} val={len(va_sp['idx']):,} "
        f"blind={ {k: len(v['idx']) for k, v in bl_syms.items()} } in {time.time()-t0:.1f}s",
        flush=True,
    )

    model = MicroFMSnipedV4R3(f_dim=24, s_dim=6, load_v04_weights=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    train_n = sum(p.numel() for p in trainable)
    print(f"MicroFMSnipedV4R3 ready: frozen_v04_r2={frozen:,} | trainable={train_n:,}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=2e-3, weight_decay=1e-3)
    epochs = 8
    steps_per_ep = 350
    bs = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep)

    rng = np.random.default_rng(42)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    tr_idx = tr_sp["idx"]
    tr_mr = tr_sp["mid_ret"][tr_idx]
    # Balance 50% decisive directional moves (|mid_ret| >= 4bp) + 50% uniform samples
    decisive_pool = tr_idx[np.abs(tr_mr) >= 4.0]
    print(f"Decisive move pool (|ret45|>=4bp): {len(decisive_pool):,} / {len(tr_idx):,}", flush=True)

    best_ic = -999.0
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for _ in range(steps_per_ep):
            b1 = rng.choice(decisive_pool, size=bs // 2, replace=False)
            b2 = rng.choice(tr_idx, size=bs - bs // 2, replace=False)
            b = np.concatenate([b1, b2])
            xf = torch.from_numpy(tr_sp["fast"][b[:, None] + offsets[None, :]])
            xs = torch.from_numpy(tr_sp["slow"][b])
            mr = torch.from_numpy(tr_sp["mid_ret"][b])
            le = torch.from_numpy(tr_sp["long_edge"][b])
            se = torch.from_numpy(tr_sp["short_edge"][b])

            dl, mb, ed = model(xf, xs)

            # 1. Pure directional BCE ONLY on decisive moves (|mr| >= 4bp)
            mask = mr.abs() >= 4.0
            if mask.any():
                y_dir = (mr[mask] > 0).float()
                loss_dir = F.binary_cross_entropy_with_logits(dl[mask], y_dir)
            else:
                loss_dir = torch.tensor(0.0)

            # 2. Magnitude Huber (bps / 10 scale)
            loss_mag = F.huber_loss(mb / 10.0, mr.abs() / 10.0, delta=1.5)

            # 3. Spread-crossed Long/Short net edge Huber (bps / 10 scale)
            y_ed = torch.stack([le, se], dim=-1) / 10.0
            loss_edge = F.huber_loss(ed / 10.0, y_ed, delta=1.5)

            loss = 1.5 * loss_dir + 0.5 * loss_mag + 1.0 * loss_edge
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            tot_loss += float(loss.item())

        # Validation directional IC & decisive accuracy
        va_pu, va_mag, va_ed = predict_v4r3(model, va_sp)
        va_mr = va_sp["mid_ret"][va_sp["idx"]]
        dec = np.abs(va_mr) >= 4.0
        dir_acc = float(((va_pu[dec] > 0.5) == (va_mr[dec] > 0)).mean() * 100.0)
        # Directional score = (p_up - 0.5) * mag vs realized mid_ret
        dir_score = (va_pu - 0.5) * 2.0
        ic = float(np.corrcoef(dir_score, va_mr)[0, 1])
        edge_diff = va_ed[:, 0] - va_ed[:, 1]
        ic_edge = float(np.corrcoef(edge_diff, va_mr)[0, 1])
        comb_ic = 0.5 * (ic + ic_edge)
        if comb_ic > best_ic:
            best_ic = comb_ic
            best_sd = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"ep={ep:2d} loss={tot_loss/steps_per_ep:.4f} | val dir_acc(|r|>=4bp)={dir_acc:.2f}% "
            f"dir_IC={ic:+.4f} edge_IC={ic_edge:+.4f} best={best_ic:+.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    model.load_state_dict(best_sd)

    # Strict REAL BBO spread-crossing blind audit on Dec 25
    print("\n=== STRICT BLIND AUDIT v4-r3 (2026-12-25, REAL BBO ask/bid fill) ===", flush=True)
    bl_preds = {}
    for s, sp in bl_syms.items():
        pu, mb, ed = predict_v4r3(model, sp)
        mr = sp["mid_ret"][sp["idx"]]
        dec = np.abs(mr) >= 4.0
        acc = float(((pu[dec] > 0.5) == (mr[dec] > 0)).mean() * 100.0) if dec.any() else 0.0
        ic = float(np.corrcoef(pu - 0.5, mr)[0, 1])
        print(f"  {s:4s}: blind dir_acc(|r|>=4bp)={acc:.2f}% dir_IC={ic:+.4f} mean_p_up={pu.mean():.3f} std_p_up={pu.std():.3f}", flush=True)
        bl_preds[s] = (pu, mb, ed)

    print("\n[1] TRUE DIRECTIONAL WR (Symmetric TP +10% / SL -10%, NO skills, REAL BBO)", flush=True)
    for dm, me in ((0.05, -2.0), (0.08, -2.0), (0.10, -2.0), (0.08, 0.0), (0.12, 0.0)):
        tot_n = tot_w = 0; tot_net = 0.0; parts = []
        for s, sp in bl_syms.items():
            pu, _mb, ed = bl_preds[s]
            r = sim_v4r3_strict(sp, pu, ed, dm, me, FEE_RT_BPS[s], tp_net=10.0, sl_net=-10.0, use_skills=False)
            tot_n += r["n"]; tot_w += round(r["n"] * r["wr"] / 100.0); tot_net += r["net"]
            parts.append(f"{s}:{r['n']}t/{r['wr']}%/{r['net']:+.1f}")
        print(f"  dm>={dm:.2f} edge>={me:+.1f} | ALL:{tot_n:3d}t wr={tot_w/max(1,tot_n)*100:4.1f}% net={tot_net:+6.2f} | " + " ".join(parts), flush=True)

    print("\n[2] SNIPED MODE (TP +8% / SL -24% + skills, REAL BBO)", flush=True)
    for dm, me in ((0.05, -2.0), (0.08, -2.0), (0.10, -2.0), (0.08, 0.0), (0.12, 0.0)):
        tot_n = tot_w = 0; tot_net = 0.0; parts = []
        for s, sp in bl_syms.items():
            pu, _mb, ed = bl_preds[s]
            r = sim_v4r3_strict(sp, pu, ed, dm, me, FEE_RT_BPS[s], tp_net=8.0, sl_net=-24.0, use_skills=True)
            tot_n += r["n"]; tot_w += round(r["n"] * r["wr"] / 100.0); tot_net += r["net"]
            parts.append(f"{s}:{r['n']}t/{r['wr']}%/{r['net']:+.1f}")
        print(f"  dm>={dm:.2f} edge>={me:+.1f} | ALL:{tot_n:3d}t wr={tot_w/max(1,tot_n)*100:4.1f}% net={tot_net:+6.2f} | " + " ".join(parts), flush=True)

    torch.save(
        {
            "state_dict": best_sd,
            "v04_r2_source": str(V04_R2_CKPT),
            "f_med": f_med,
            "f_iqr": f_iqr,
            "s_med": s_med,
            "s_iqr": s_iqr,
            "seq_len": SEQ_LEN,
            "horizon": HORIZON,
            "symbols": SYMBOLS,
            "best_val_ic": best_ic,
        },
        OUT_MODEL_PATH,
    )
    print(f"\nSaved {OUT_MODEL_PATH} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
