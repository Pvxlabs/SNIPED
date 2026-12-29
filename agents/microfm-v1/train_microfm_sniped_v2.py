#!/usr/bin/env python3
"""Train MicroFM-SNIPED v2 (Multi-Scale FiLM-ConvGRU) + Exact SNIPED Skill-Policy Simulator."""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(16)
torch.manual_seed(42)
np.random.seed(42)

DATA_DIR = Path("/home/pvxlabs/dev/sniped-microfm-player/data_v2")
MODEL_PATH = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v2.pt")

SEQ_LEN = 32
FEE_BPS = 7.5  # VIP3 0.0375% x 2


class MicroFMSnipedV2(nn.Module):
    def __init__(self, fast_dim: int = 20, slow_dim: int = 6, hidden: int = 48):
        super().__init__()
        # Multi-scale causal Conv1d (kernel=3) + 1-layer GRU + FiLM slow regime modulation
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
        self.cls_head = nn.Linear(hidden, 3)   # WAIT / LONG / SHORT
        self.mfe_head = nn.Linear(hidden, 2)   # [E_long_mfe_bps, E_short_mfe_bps]

    def forward(self, x_fast: torch.Tensor, x_slow: torch.Tensor):
        x = F.gelu(self.proj(x_fast))
        # Causal conv1d: trim right padding
        xc = self.conv(x.transpose(1, 2))[:, :, : x.size(1)].transpose(1, 2)
        x = self.norm1(x + F.gelu(xc))
        h_seq, _ = self.gru(x)
        h = h_seq[:, -1, :]
        gb = self.slow_enc(x_slow)
        gamma, beta = gb.chunk(2, dim=-1)
        h = self.norm2(h * (1.0 + 0.3 * torch.tanh(gamma)) + 0.3 * beta)
        h = self.drop(h)
        return self.cls_head(h), self.mfe_head(h)


def fit_scaler(arr: np.ndarray):
    med = np.median(arr, axis=0).astype(np.float32)
    iqr = np.maximum(np.percentile(arr, 75, axis=0) - np.percentile(arr, 25, axis=0), 1e-4).astype(np.float32)
    return med, iqr


def apply_scaler(arr, med, iqr):
    return np.clip((arr - med) / iqr, -8.0, 8.0).astype(np.float32)


def load_split(name: str, f_med, f_iqr, s_med, s_iqr):
    d = np.load(DATA_DIR / f"{name}.npz")
    fast = apply_scaler(d["fast"], f_med, f_iqr)
    slow = apply_scaler(d["slow"], s_med, s_iqr)
    seg = d["seg"]
    idxs = np.where(d["valid"])[0]
    keep = np.array([i for i in idxs if i >= SEQ_LEN - 1 and seg[i] == seg[i - SEQ_LEN + 1]], dtype=np.int64)
    return {
        "fast": fast, "slow": slow, "y_cls": d["y_cls"], "y_mfe": d["y_mfe"],
        "idx": keep, "close": d["close"], "high": d["high"], "low": d["low"],
        "flow": d["flow"], "seg": seg,
    }


@torch.no_grad()
def predict_all(model, sp, batch_size=1024):
    model.eval()
    idxs = sp["idx"]
    probs = np.zeros((len(idxs), 3), dtype=np.float32)
    mfes = np.zeros((len(idxs), 2), dtype=np.float32)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    for start in range(0, len(idxs), batch_size):
        b = idxs[start : start + batch_size]
        xf = torch.from_numpy(sp["fast"][b[:, None] + offsets[None, :]])
        xs = torch.from_numpy(sp["slow"][b])
        logits, mfe = model(xf, xs)
        probs[start : start + batch_size] = F.softmax(logits, dim=-1).numpy()
        mfes[start : start + batch_size] = mfe.numpy()
    return probs, mfes


def simulate_sniped_with_skills(
    sp, probs, mfes,
    p_th: float, mfe_th: float,
    tp_net_pct: float, sl_net_pct: float,
    skill_mode: str = "OVERDRIVE",  # NONE | OVERDRIVE | LOCK | HYBRID
    ov_trig_bps: float = 3.0,
    lock_trig_net: float = 7.0,
    cooldown: int = 4,
):
    """Exact SNIPED 100x ($10 margin) round simulator with VIP3 7.5bps fee & 1-skill/round mechanics."""
    idxs = sp["idx"]
    close, high, low, seg = sp["close"], sp["high"], sp["low"], sp["seg"]
    n_total = len(close)
    idx_to_k = {int(i): k for k, i in enumerate(idxs)}

    wins = losses = 0
    net_pnl = 0.0
    fees = 0.0
    win_pnls, loss_pnls = [], []
    next_allowed = -1
    hours = len(idxs) / 3600.0

    for k, i in enumerate(idxs):
        if i < next_allowed:
            continue
        p_l, p_s = float(probs[k, 1]), float(probs[k, 2])
        m_l, m_s = float(mfes[k, 0]), float(mfes[k, 1])

        side = 0
        if p_l >= p_th and m_l >= mfe_th and p_l > p_s:
            side = 1
        elif p_s >= p_th and m_s >= mfe_th and p_s > p_l:
            side = -1
        if side == 0:
            continue

        entry = close[i]
        inv_e = 1e4 / entry
        base_horizon = 58
        skill_used = False
        ov_until = -1
        lock_armed = False
        lock_floor_net = -999.0
        peak_upnl_pct = 0.0

        t = 1
        final_net_pct = -FEE_BPS
        hit_j = i + 1
        while t <= base_horizon and (i + t) < n_total and seg[i + t] == seg[i]:
            j = i + t
            # Use close for mark-to-market 1s ticks (same as SNIPED 1s engine)
            raw_bps = (close[j] - entry) * inv_e if side == 1 else (entry - close[j]) * inv_e

            # OVERDRIVE 2x upside multiplier during active 10s window (1x downside)
            mult = 2.0 if (t <= ov_until and raw_bps > 0) else 1.0
            gross_roe = raw_bps * mult
            net_roe = gross_roe - FEE_BPS

            # Skill trigger (1 per round)
            if not skill_used:
                if skill_mode == "OVERDRIVE" and raw_bps >= ov_trig_bps:
                    skill_used = True
                    ov_until = t + 10
                    base_horizon = min(70, base_horizon + 12)
                    # Immediate re-eval with 2x upside
                    gross_roe = raw_bps * 2.0
                    net_roe = gross_roe - FEE_BPS
                elif skill_mode == "LOCK" and net_roe >= lock_trig_net:
                    skill_used = True
                    lock_armed = True
                    peak_upnl_pct = gross_roe
                    lock_floor_net = max(1.5, gross_roe * 0.45) - FEE_BPS
                elif skill_mode == "HYBRID":
                    if raw_bps >= ov_trig_bps:
                        skill_used = True
                        ov_until = t + 10
                        base_horizon = min(70, base_horizon + 12)
                        gross_roe = raw_bps * 2.0
                        net_roe = gross_roe - FEE_BPS

            if lock_armed:
                if gross_roe > peak_upnl_pct:
                    peak_upnl_pct = gross_roe
                    lock_floor_net = max(lock_floor_net, peak_upnl_pct * 0.75 - FEE_BPS)
                if net_roe <= lock_floor_net:
                    final_net_pct = lock_floor_net
                    hit_j = j
                    break

            # Active TP / SL exit
            if net_roe >= tp_net_pct:
                final_net_pct = net_roe
                hit_j = j
                break
            if net_roe <= sl_net_pct:
                final_net_pct = net_roe
                hit_j = j
                break

            # Liquidation check
            if net_roe <= -95.0:
                final_net_pct = -100.0
                hit_j = j
                break

            final_net_pct = net_roe
            hit_j = j
            t += 1

        pnl_usd = 10.0 * (final_net_pct / 100.0)
        net_pnl += pnl_usd
        fees += 0.75
        if pnl_usd > 0:
            wins += 1
            win_pnls.append(pnl_usd)
        else:
            losses += 1
            loss_pnls.append(pnl_usd)
        next_allowed = hit_j + cooldown

    tot = wins + losses
    return {
        "trades": tot,
        "tph": round(tot / max(hours, 1e-6), 1),
        "wr": round(wins / max(1, tot) * 100.0, 1),
        "net_pnl": round(net_pnl, 2),
        "fees": round(fees, 2),
        "gross_pnl": round(net_pnl + fees, 2),
        "avg_w": round(float(np.mean(win_pnls)), 2) if win_pnls else 0.0,
        "avg_l": round(float(np.mean(loss_pnls)), 2) if loss_pnls else 0.0,
    }


def main():
    t0 = time.time()
    tr_raw = np.load(DATA_DIR / "train.npz")
    tr_mask = tr_raw["valid"]
    f_med, f_iqr = fit_scaler(tr_raw["fast"][tr_mask])
    s_med, s_iqr = fit_scaler(tr_raw["slow"][tr_mask])

    tr = load_split("train", f_med, f_iqr, s_med, s_iqr)
    va = load_split("val", f_med, f_iqr, s_med, s_iqr)
    bl = load_split("blind_eth", f_med, f_iqr, s_med, s_iqr)

    model = MicroFMSnipedV2()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=3e-2)
    epochs = 16
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    offsets = np.arange(-SEQ_LEN + 1, 1)

    best_val_ce = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        # Stride-5 subsampling with rotating offset prevents overlapping-window memorization
        sub = tr["idx"][(ep - 1) % 5 :: 5]
        perm = sub[np.random.permutation(len(sub))]
        tot_loss = 0.0
        nb = 0
        for start in range(0, len(perm), batch_size):
            b = perm[start : start + batch_size]
            xf = torch.from_numpy(tr["fast"][b[:, None] + offsets[None, :]])
            xs = torch.from_numpy(tr["slow"][b])
            yc = torch.from_numpy(tr["y_cls"][b])
            ym = torch.from_numpy(tr["y_mfe"][b])

            logits, pred_mfe = model(xf, xs)
            loss = F.cross_entropy(logits, yc, label_smoothing=0.05) + 0.02 * F.smooth_l1_loss(pred_mfe, ym, beta=5.0)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            nb += 1
        sched.step()

        va_p, _ = predict_all(model, va)
        va_ce = -float(np.mean(np.log(np.clip(va_p[np.arange(len(va["idx"])), va["y_cls"][va["idx"]]], 1e-6, 1.0))))
        if va_ce < best_val_ce:
            best_val_ce = va_ce
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12, 16):
            print(f"ep={ep:2d} train_loss={tot_loss/nb:.4f} val_ce={va_ce:.4f} best={best_val_ce:.4f} ({time.time()-t0:.1f}s)", flush=True)

    model.load_state_dict(best_state)
    va_p, va_m = predict_all(model, va)
    bl_p, bl_m = predict_all(model, bl)

    print("\n=== VAL (Dec 23-24) SKILL-POLICY SWEEP ===", flush=True)
    best_cfg = None
    best_obj = -1e9
    for mode in ("NONE", "OVERDRIVE"):
        for p_th in (0.28, 0.32, 0.36, 0.40):
            for tp_net, sl_net in ((10.0, -24.0), (12.0, -24.0), (14.0, -26.0), (10.0, -30.0)):
                res = simulate_sniped_with_skills(va, va_p, va_m, p_th=p_th, mfe_th=11.0, tp_net_pct=tp_net, sl_net_pct=sl_net, skill_mode=mode)
                if res["trades"] >= 30 and res["wr"] >= 55.0:
                    print(f"  {mode:<9} p>={p_th:.2f} TP={tp_net:+.0f}% SL={sl_net:+.0f}% -> {res}", flush=True)
                if res["trades"] >= 30:
                    obj = res["net_pnl"] + (0.4 * res["wr"] if res["net_pnl"] > 0 else 0.0)
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = (mode, p_th, tp_net, sl_net, res)

    print("\n=== STRICT BLIND ETH TEST (Dec 25 — ZERO LEAKAGE) ===", flush=True)
    if best_cfg:
        mode, p_th, tp_net, sl_net, va_res = best_cfg
        bl_res = simulate_sniped_with_skills(bl, bl_p, bl_m, p_th=p_th, mfe_th=11.0, tp_net_pct=tp_net, sl_net_pct=sl_net, skill_mode=mode)
        print(f"Best VAL config: {mode} p>={p_th:.2f} TP={tp_net:+.0f}% SL={sl_net:+.0f}%")
        print(f"  VAL (Dec 23-24):   {va_res}")
        print(f"  BLIND (Dec 25):    {bl_res}")
        # Compare NONE vs OVERDRIVE on exact same threshold in BLIND
        bl_none = simulate_sniped_with_skills(bl, bl_p, bl_m, p_th=p_th, mfe_th=11.0, tp_net_pct=tp_net, sl_net_pct=sl_net, skill_mode="NONE")
        print(f"  BLIND (NO SKILL):  {bl_none}")

    print("\n=== BLIND ETH (Dec 25) FULL GRID (OVERDRIVE) ===", flush=True)
    for p_th in (0.26, 0.30, 0.34, 0.38):
        for tp_net, sl_net in ((10.0, -24.0), (12.0, -26.0), (8.0, -28.0)):
            r = simulate_sniped_with_skills(bl, bl_p, bl_m, p_th=p_th, mfe_th=10.0, tp_net_pct=tp_net, sl_net_pct=sl_net, skill_mode="OVERDRIVE")
            print(f"  p>={p_th:.2f} TP={tp_net:+.0f}% SL={sl_net:+.0f}% -> {r}", flush=True)

    torch.save({
        "state_dict": best_state,
        "f_med": f_med, "f_iqr": f_iqr,
        "s_med": s_med, "s_iqr": s_iqr,
        "best_cfg": best_cfg[:4] if best_cfg else ("OVERDRIVE", 0.32, 10.0, -24.0),
        "seq_len": SEQ_LEN,
    }, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
