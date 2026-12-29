#!/usr/bin/env python3
"""Train MicroFM-SNIPED v1 (Dual-Speed FiLM-GRU Taker) with strict train/val/blind split."""
from __future__ import annotations
import json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(16)
torch.manual_seed(42)
np.random.seed(42)

DATA_DIR = Path("/home/pvxlabs/dev/sniped-microfm-player/data")
MODEL_PATH = Path("/home/pvxlabs/dev/sniped-microfm-player/microfm_sniped_v1.pt")

SEQ_LEN = 32
FEE_BPS = 7.5
TP_NET = 16.0
SL_NET = -14.0
HORIZON = 45


class MicroFMSnipedV1(nn.Module):
    def __init__(self, fast_dim: int = 14, slow_dim: int = 5, hidden: int = 64):
        super().__init__()
        self.fast_in = nn.Sequential(nn.Linear(fast_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, dropout=0.15)
        self.slow_enc = nn.Sequential(
            nn.Linear(slow_dim, 32), nn.LayerNorm(32), nn.GELU(),
            nn.Linear(32, hidden * 2),
        )
        self.head_norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.15)
        self.cls_head = nn.Linear(hidden, 3)  # 0=WAIT, 1=LONG, 2=SHORT
        self.roe_head = nn.Linear(hidden, 2)  # [E_long_net_bps, E_short_net_bps]

    def forward(self, x_fast: torch.Tensor, x_slow: torch.Tensor):
        h_seq, _ = self.gru(self.fast_in(x_fast))
        h = h_seq[:, -1, :]
        gb = self.slow_enc(x_slow)
        gamma, beta = gb.chunk(2, dim=-1)
        h = self.head_norm(h * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta)
        h = self.drop(h)
        return self.cls_head(h), self.roe_head(h)


def fit_robust_scaler(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = np.median(arr, axis=0).astype(np.float32)
    q75 = np.percentile(arr, 75, axis=0)
    q25 = np.percentile(arr, 25, axis=0)
    iqr = np.maximum(q75 - q25, 1e-4).astype(np.float32)
    return med, iqr


def apply_scaler(arr: np.ndarray, med: np.ndarray, iqr: np.ndarray) -> np.ndarray:
    return np.clip((arr - med) / iqr, -8.0, 8.0).astype(np.float32)


def make_windows(npz, f_med, f_iqr, s_med, s_iqr):
    fast = apply_scaler(npz["fast"], f_med, f_iqr)
    slow = apply_scaler(npz["slow"], s_med, s_iqr)
    valid = npz["valid"]
    seg = npz["seg"]
    idxs = np.where(valid)[0]
    # Keep only indices where [i - SEQ_LEN + 1 .. i] stays in same segment
    keep = [i for i in idxs if i >= SEQ_LEN - 1 and seg[i] == seg[i - SEQ_LEN + 1]]
    keep = np.array(keep, dtype=np.int64)
    return fast, slow, npz["y_cls"], npz["y_roe"], keep, npz["close"], npz["high"], npz["low"], npz["seg"]


@torch.no_grad()
def predict_all(model, fast, slow, idxs, batch_size=1024):
    model.eval()
    probs = np.zeros((len(idxs), 3), dtype=np.float32)
    roes = np.zeros((len(idxs), 2), dtype=np.float32)
    offsets = np.arange(-SEQ_LEN + 1, 1)
    for start in range(0, len(idxs), batch_size):
        b_idx = idxs[start : start + batch_size]
        win_idx = b_idx[:, None] + offsets[None, :]
        xf = torch.from_numpy(fast[win_idx])
        xs = torch.from_numpy(slow[b_idx])
        logits, pred_roe = model(xf, xs)
        probs[start : start + batch_size] = F.softmax(logits, dim=-1).numpy()
        roes[start : start + batch_size] = pred_roe.numpy()
    return probs, roes


def simulate_sniped(idxs, probs, pred_roes, close, high, low, seg, p_th: float, roe_th: float, tp_net=TP_NET, sl_net=SL_NET, cooldown=5):
    """Exact non-overlapping SNIPED 100x ($10 margin) round simulator with VIP3 7.5 bps fee."""
    gross_tp = tp_net + FEE_BPS
    gross_sl = sl_net + FEE_BPS
    wins = losses = 0
    net_pnl = 0.0
    fees = 0.0
    next_allowed = -1
    n_total = len(close)
    hours = len(idxs) / 3600.0

    for k, i in enumerate(idxs):
        if i < next_allowed:
            continue
        p_l, p_s = float(probs[k, 1]), float(probs[k, 2])
        r_l, r_s = float(pred_roes[k, 0]), float(pred_roes[k, 1])

        side = 0
        if p_l >= p_th and r_l >= roe_th and p_l > p_s:
            side = 1
        elif p_s >= p_th and r_s >= roe_th and p_s > p_l:
            side = -1
        if side == 0:
            continue

        # Simulate forward up to HORIZON bars inside same segment
        entry = close[i]
        inv_e = 1e4 / entry
        end_j = min(i + HORIZON, n_total - 1)
        # Ensure same segment
        while end_j > i and seg[end_j] != seg[i]:
            end_j -= 1
        if end_j <= i:
            continue

        hit_j = end_j
        if side == 1:
            fh = (high[i + 1 : end_j + 1] - entry) * inv_e
            fl = (low[i + 1 : end_j + 1] - entry) * inv_e
            tp_hits = np.where(fh >= gross_tp)[0]
            sl_hits = np.where(fl <= gross_sl)[0]
            t_tp = int(tp_hits[0]) if len(tp_hits) else 999
            t_sl = int(sl_hits[0]) if len(sl_hits) else 999
            if t_tp < t_sl:
                roe_net = tp_net
                hit_j = i + 1 + t_tp
            elif t_sl < t_tp:
                roe_net = sl_net
                hit_j = i + 1 + t_sl
            else:
                roe_net = (close[end_j] - entry) * inv_e - FEE_BPS
        else:
            fh = (high[i + 1 : end_j + 1] - entry) * inv_e
            fl = (low[i + 1 : end_j + 1] - entry) * inv_e
            tp_hits = np.where(-fl >= gross_tp)[0]
            sl_hits = np.where(-fh <= gross_sl)[0]
            t_tp = int(tp_hits[0]) if len(tp_hits) else 999
            t_sl = int(sl_hits[0]) if len(sl_hits) else 999
            if t_tp < t_sl:
                roe_net = tp_net
                hit_j = i + 1 + t_tp
            elif t_sl < t_tp:
                roe_net = sl_net
                hit_j = i + 1 + t_sl
            else:
                roe_net = (entry - close[end_j]) * inv_e - FEE_BPS

        pnl_usd = 10.0 * (roe_net / 100.0)
        net_pnl += pnl_usd
        fees += 0.75
        if pnl_usd > 0:
            wins += 1
        else:
            losses += 1
        next_allowed = hit_j + cooldown

    tot = wins + losses
    wr = (wins / tot * 100.0) if tot else 0.0
    tph = tot / max(hours, 1e-6)
    return {"trades": tot, "tph": round(tph, 1), "wins": wins, "losses": losses,
            "wr": round(wr, 1), "net_pnl": round(net_pnl, 2), "fees": round(fees, 2),
            "gross_pnl": round(net_pnl + fees, 2)}


def main():
    t0 = time.time()
    tr = np.load(DATA_DIR / "train.npz")
    va = np.load(DATA_DIR / "val.npz")
    bl = np.load(DATA_DIR / "blind.npz")

    # Fit robust scaler strictly on train valid bars
    tr_mask = tr["valid"]
    f_med, f_iqr = fit_robust_scaler(tr["fast"][tr_mask])
    s_med, s_iqr = fit_robust_scaler(tr["slow"][tr_mask])

    tr_f, tr_s, tr_yc, tr_yr, tr_idx, tr_c, tr_h, tr_l, tr_seg = make_windows(tr, f_med, f_iqr, s_med, s_iqr)
    va_f, va_s, va_yc, va_yr, va_idx, va_c, va_h, va_l, va_seg = make_windows(va, f_med, f_iqr, s_med, s_iqr)
    bl_f, bl_s, bl_yc, bl_yr, bl_idx, bl_c, bl_h, bl_l, bl_seg = make_windows(bl, f_med, f_iqr, s_med, s_iqr)

    model = MicroFMSnipedV1()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    epochs = 12
    batch_size = 512
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    offsets = np.arange(-SEQ_LEN + 1, 1)

    best_val_loss = 1e9
    best_state = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(tr_idx)
        tot_loss = 0.0
        n_batches = 0
        for start in range(0, len(perm), batch_size):
            b_idx = perm[start : start + batch_size]
            win_idx = b_idx[:, None] + offsets[None, :]
            xf = torch.from_numpy(tr_f[win_idx])
            xs = torch.from_numpy(tr_s[b_idx])
            yc = torch.from_numpy(tr_yc[b_idx])
            yr = torch.from_numpy(tr_yr[b_idx])

            logits, pred_roe = model(xf, xs)
            loss_cls = F.cross_entropy(logits, yc)
            loss_roe = F.smooth_l1_loss(pred_roe, yr, beta=5.0)
            loss = loss_cls + 0.05 * loss_roe

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_batches += 1
        sched.step()

        # Quick val loss check
        va_probs, va_roes = predict_all(model, va_f, va_s, va_idx)
        va_ce = -np.mean(np.log(np.clip(va_probs[np.arange(len(va_idx)), va_yc[va_idx]], 1e-6, 1.0)))
        if va_ce < best_val_loss:
            best_val_loss = va_ce
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep in (1, 4, 8, 12):
            print(f"ep={ep:2d} train_loss={tot_loss/n_batches:.4f} val_ce={va_ce:.4f} ({time.time()-t0:.1f}s)")

    model.load_state_dict(best_state)
    va_probs, va_roes = predict_all(model, va_f, va_s, va_idx)
    bl_probs, bl_roes = predict_all(model, bl_f, bl_s, bl_idx)

    print("\n=== VAL (Dec 23-24) THRESHOLD CALIBRATION ===")
    best_cfg = None
    best_score = -1e9
    for p_th in (0.28, 0.32, 0.36, 0.40, 0.44, 0.48):
        for roe_th in (-2.0, 0.0, 1.5, 3.0):
            res = simulate_sniped(va_idx, va_probs, va_roes, va_c, va_h, va_l, va_seg, p_th, roe_th)
            if res["trades"] >= 15:
                print(f"  p>={p_th:.2f} roe>={roe_th:+.1f} -> {res}")
                # Prefer positive net_pnl with healthy win rate and reasonable trade count
                score = res["net_pnl"] + 0.05 * res["trades"] if res["net_pnl"] > 0 else res["net_pnl"]
                if score > best_score:
                    best_score = score
                    best_cfg = (p_th, roe_th, res)

    print("\n=== STRICT BLIND TEST (Dec 25 — ZERO LEAKAGE) ===")
    if best_cfg:
        p_th, roe_th, va_res = best_cfg
        bl_res = simulate_sniped(bl_idx, bl_probs, bl_roes, bl_c, bl_h, bl_l, bl_seg, p_th, roe_th)
        print(f"Selected on VAL: p>={p_th:.2f}, roe>={roe_th:+.1f} | VAL={va_res}")
        print(f"BLIND (Dec 25):  {bl_res}")
    else:
        p_th, roe_th = 0.36, 0.0
        bl_res = simulate_sniped(bl_idx, bl_probs, bl_roes, bl_c, bl_h, bl_l, bl_seg, p_th, roe_th)
        print(f"Default p>={p_th:.2f}, roe>={roe_th:+.1f} | BLIND={bl_res}")

    # Also show blind curve across thresholds for full transparency
    print("\n=== BLIND (Dec 25) SENSITIVITY ===")
    for p in (0.28, 0.32, 0.36, 0.40, 0.44):
        print(f"  p>={p:.2f} roe>=0.0 -> {simulate_sniped(bl_idx, bl_probs, bl_roes, bl_c, bl_h, bl_l, bl_seg, p, 0.0)}")

    torch.save({
        "state_dict": best_state,
        "f_med": f_med, "f_iqr": f_iqr,
        "s_med": s_med, "s_iqr": s_iqr,
        "p_th": p_th, "roe_th": roe_th,
        "seq_len": SEQ_LEN, "tp_net": TP_NET, "sl_net": SL_NET,
    }, MODEL_PATH)
    print(f"\nSaved model to {MODEL_PATH} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
