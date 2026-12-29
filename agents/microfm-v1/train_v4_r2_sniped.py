#!/usr/bin/env python3
"""MicroFM-SNIPED v4-r2: Frozen Orion-MicroFM v0.4-r2 CT-GatedSSM Core + Single-Venue Bitget BBO+Trade
8-Asset (Group A: ETH/SOL, Group B: SUI/HYPE, Group C RWA: NVDA/TSLA/MSTR/MU) Pure-Taker Readout."""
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
    SEQ_LEN, TRAIN_DAYS, VAL_DAYS, BLIND_DAYS,
    load_sym_day_bbo_trade, extract_v3, scale_split,
)

torch.set_num_threads(16)
torch.manual_seed(42)
np.random.seed(42)

V04_R2_CKPT = Path("/hot/orion-research/orion-microfm/runs/stage2_v0.4_r2_m1_sw250_incr_8h/best_v04.pt")
MODEL_OUT = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v4_r2.pt")

SYMBOLS = ["ETH", "SOL", "SUI", "HYPE", "NVDA", "TSLA", "MSTR", "MU"]
SYM_FEE_RT_BPS = {
    "ETH": 3.0, "SOL": 3.0,          # Group A: 1.5bp/side
    "SUI": 4.0, "HYPE": 4.0,         # Group B: 2.0bp/side
    "NVDA": 1.3, "TSLA": 1.3, "MSTR": 1.3, "MU": 1.3,  # Group C RWA: 0.65bp/side
}


class FrozenCTGatedSSMLayer(nn.Module):
    """Exact CT-GatedSSM recurrence matching Orion-MicroFM v0.4-r2 checkpoint tensors."""
    def __init__(self, in_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.log_tau_base = nn.Parameter(torch.zeros(hidden_dim))
        self.w_g = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_s = nn.Linear(in_dim, hidden_dim, bias=True)
        self.w_tau = nn.Linear(in_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
        # x: (B, T, D)
        B, T, _ = x.shape
        g = torch.sigmoid(self.w_g(x))
        s = torch.tanh(self.w_s(x))
        log_tau = self.log_tau_base.view(1, 1, -1) + self.w_tau(x)
        tau = F.softplus(log_tau) + 1e-3
        alpha = torch.exp(-dt / tau)  # (B, T, H)
        inp = (1.0 - alpha) * (g * s)
        h = torch.zeros(B, inp.size(-1), device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            h = alpha[:, t, :] * h + inp[:, t, :]
            outs.append(h)
        return torch.stack(outs, dim=1)


class MicroFMSnipedV4R2(nn.Module):
    """Frozen Orion-MicroFM v0.4-r2 CT-GatedSSM backbone + trainable single-venue adapter & Taker head."""
    def __init__(self, f_dim: int = 24, s_dim: int = 6, load_v04_weights: bool = True) -> None:
        super().__init__()
        self.sv_adapter = nn.Sequential(
            nn.Linear(f_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        # Frozen v0.4-r2 CT-GatedSSM core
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

        # Freeze v0.4-r2 core parameters (pure readout & adapter training)
        for mod in (self.layer1, self.inter_proj, self.layer2):
            for p in mod.parameters():
                p.requires_grad = False

        # Slow FiLM modulator + SNIPED 60s Pure-Taker Readout Head
        self.slow_film = nn.Sequential(
            nn.Linear(s_dim, 64),
            nn.GELU(),
            nn.Linear(64, 256),  # gamma (128) + beta (128)
        )
        self.taker_head = nn.Sequential(
            nn.LayerNorm(128 + s_dim),
            nn.Linear(128 + s_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 3),  # [HOLD, LONG, SHORT]
        )

    def forward(self, xf: torch.Tensor, xs: torch.Tensor) -> torch.Tensor:
        z = self.sv_adapter(xf)
        h1 = self.layer1(z, dt=1.0)
        m1 = F.gelu(self.inter_proj(h1))
        h2 = self.layer2(m1, dt=1.0)[:, -1, :]  # frozen v0.4-r2 h_2 representation
        gb = self.slow_film(xs)
        gamma, beta = gb[:, :128], gb[:, 128:]
        h_mod = h2 * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        return self.taker_head(torch.cat([h_mod, xs], dim=-1))


def build_mem_split_8(syms: list[str], days: list[str]):
    tasks = [(s, d) for s in syms for d in days]
    with ProcessPoolExecutor(max_workers=16) as ex:
        raw_list = list(ex.map(load_sym_day_bbo_trade, tasks))
    fasts, slows, ys, valids, closes, segs = [], [], [], [], [], []
    seg_off = 0
    for bars in raw_list:
        if bars is None:
            continue
        f, s, y, v = extract_v3(bars)
        fasts.append(f); slows.append(s); ys.append(y); valids.append(v)
        closes.append(bars["close"])
        segs.append(bars["seg"] + seg_off)
        seg_off += int(bars["seg"].max()) + 1
    if not fasts:
        return None
    return {
        "fast": np.concatenate(fasts, axis=0),
        "slow": np.concatenate(slows, axis=0),
        "y_cls": np.concatenate(ys, axis=0),
        "valid": np.concatenate(valids, axis=0),
        "close": np.concatenate(closes, axis=0),
        "seg": np.concatenate(segs, axis=0),
    }


@torch.no_grad()
def predict_probs(model: nn.Module, sp: dict, bs: int = 1024) -> np.ndarray:
    model.eval()
    idx = sp["idx"]
    offsets = np.arange(-SEQ_LEN + 1, 1)
    out = np.zeros((len(idx), 3), dtype=np.float32)
    for st in range(0, len(idx), bs):
        b = idx[st : st + bs]
        xf = torch.from_numpy(sp["fast"][b[:, None] + offsets[None, :]])
        xs = torch.from_numpy(sp["slow"][b])
        out[st : st + bs] = torch.softmax(model(xf, xs), dim=-1).numpy()
    return out


def sim_sniped(sp, probs, p_th: float, fee_bps: float, tp_net: float = 8.0, sl_net: float = -24.0,
               ov_trig: float = 2.5, aegis_trig: float = -6.0, cooldown: int = 5):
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
        entry = float(close[i])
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
            raw = side * (float(close[j]) - entry) * inv_e
            if not skill_used:
                if raw >= ov_trig:
                    skill_used = True; ov_until = t + 10; horizon = min(68, horizon + 12)
                elif raw <= aegis_trig:
                    skill_used = True; aegis_until = t + 8; horizon = min(64, horizon + 6)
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
        net_pnl += pnl; fees += 10.0 * (fee_bps / 100.0)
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
    print("Loading 8-symbol Bitget BBO+Trade (Group A/B + Group C RWA)...", flush=True)
    tr_raw = build_mem_split_8(SYMBOLS, TRAIN_DAYS)
    va_raw = build_mem_split_8(SYMBOLS, VAL_DAYS)
    bl_syms = {}
    for s in SYMBOLS:
        d = build_mem_split_8([s], BLIND_DAYS)
        if d is not None:
            bl_syms[s] = d
    print(
        f"Loaded train={int(tr_raw['valid'].sum()):,} val={int(va_raw['valid'].sum()):,} "
        f"blind={ {k: int(v['valid'].sum()) for k, v in bl_syms.items()} } in {time.time()-t0:.1f}s",
        flush=True,
    )

    tm = tr_raw["valid"]
    f_med = np.median(tr_raw["fast"][tm], axis=0).astype(np.float32)
    f_iqr = np.maximum(np.percentile(tr_raw["fast"][tm], 75, axis=0) - np.percentile(tr_raw["fast"][tm], 25, axis=0), 1e-4).astype(np.float32)
    s_med = np.median(tr_raw["slow"][tm], axis=0).astype(np.float32)
    s_iqr = np.maximum(np.percentile(tr_raw["slow"][tm], 75, axis=0) - np.percentile(tr_raw["slow"][tm], 25, axis=0), 1e-4).astype(np.float32)

    tr = scale_split(tr_raw, f_med, f_iqr, s_med, s_iqr)
    va = scale_split(va_raw, f_med, f_iqr, s_med, s_iqr)
    bls = {k: scale_split(v, f_med, f_iqr, s_med, s_iqr) for k, v in bl_syms.items()}

    model = MicroFMSnipedV4R2(load_v04_weights=True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_tr = sum(p.numel() for p in trainable)
    n_fr = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(f"MicroFMSnipedV4R2 ready: frozen_v04_r2={n_fr:,} params | trainable_head={n_tr:,} params", flush=True)

    opt = torch.optim.AdamW(trainable, lr=3e-3, weight_decay=2e-2)
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    best_ce, best_state = 1e9, None

    for ep in range(1, epochs + 1):
        model.train()
        sub = tr["idx"][(ep - 1) % 8 :: 8]
        perm = sub[np.random.permutation(len(sub))]
        for st in range(0, len(perm), 512):
            b = perm[st : st + 512]
            xf = torch.from_numpy(tr["fast"][b[:, None] + offsets[None, :]])
            xs = torch.from_numpy(tr["slow"][b])
            yc = torch.from_numpy(tr["y_cls"][b])
            loss = F.cross_entropy(model(xf, xs), yc, label_smoothing=0.05)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
        sched.step()
        vp = predict_probs(model, va)
        ce = -float(np.mean(np.log(np.clip(vp[np.arange(len(va["idx"])), va["y_cls"][va["idx"]]], 1e-6, 1.0))))
        if ce < best_ce:
            best_ce = ce
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 7, 10):
            print(f"ep={ep:2d} val_ce={ce:.4f} best={best_ce:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    va_p = predict_probs(model, va)
    vp_max = np.maximum(va_p[:, 1], va_p[:, 2])
    p_th_q90 = float(np.quantile(vp_max, 0.90))
    p_th_q95 = float(np.quantile(vp_max, 0.95))
    print(f"\nVAL thresholds: q90={p_th_q90:.3f} | q95={p_th_q95:.3f}", flush=True)

    print(f"\n=== STRICT BLIND TEST (Dec 25, Exact Bitget Group A=3.0bp / B=4.0bp / C=1.3bp RT) ===", flush=True)
    for label, pth in [("q90", p_th_q90), ("q95", p_th_q95)]:
        print(f"-- {label} (p>={pth:.3f}) --", flush=True)
        g_stats = {"A": [0, 0, 0.0, 0.0], "B": [0, 0, 0.0, 0.0], "C": [0, 0, 0.0, 0.0]}
        for sym, bsp in bls.items():
            bp = predict_probs(model, bsp)
            fee_rt = SYM_FEE_RT_BPS[sym]
            grp = "A" if fee_rt == 3.0 else ("B" if fee_rt == 4.0 else "C")
            r = sim_sniped(bsp, bp, pth, fee_bps=fee_rt, tp_net=6.0 if grp == "C" else 8.0, sl_net=-24.0)
            print(f"  {sym:<4} [Grp {grp} {fee_rt:.1f}bp] -> {r}", flush=True)
            g_stats[grp][0] += r["trades"]
            g_stats[grp][1] += round(r["trades"] * r["wr"] / 100.0)
            g_stats[grp][2] += r["net"]
            g_stats[grp][3] += r["gross"]
        for grp in ("A", "B", "C"):
            tr_n, w_n, net_n, gr_n = g_stats[grp]
            print(f"  >> GROUP {grp} TOTAL: trades={tr_n} wr={w_n/max(1,tr_n)*100:.1f}% net={net_n:+.2f} gross={gr_n:+.2f}", flush=True)

    torch.save({
        "state_dict": best_state,
        "v04_r2_source": str(V04_R2_CKPT),
        "f_med": f_med, "f_iqr": f_iqr, "s_med": s_med, "s_iqr": s_iqr,
        "p_th_q90": p_th_q90, "p_th_q95": p_th_q95, "seq_len": SEQ_LEN,
        "symbols": SYMBOLS,
    }, MODEL_OUT)
    print(f"\nSaved {MODEL_OUT} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
