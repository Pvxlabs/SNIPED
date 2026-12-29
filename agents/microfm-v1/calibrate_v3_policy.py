import time
import numpy as np
import torch
from build_and_train_v3 import (
    SYMBOLS, VAL_DAYS, BLIND_DAYS, MODEL_PATH,
    MicroFMSnipedV3, build_mem_split, scale_split, predict_probs,
)

def sim_policy(sp, probs, p_th, tp_net=8.0, sl_net=-24.0, fee_bps=7.5,
               ov_trig=3.5, lock_trig=None, aegis_trig=-6.0, cooldown=8, max_h=58):
    idx = sp["idx"]
    close = sp["close"]
    seg = sp["seg"]
    wins = losses = 0
    net_pnl = fees = 0.0
    win_p, loss_p = [], []
    next_ok = 0
    hours = len(idx) / 3600.0
    n = len(close)
    for k, i in enumerate(idx):
        if i < next_ok:
            continue
        p_long, p_short = float(probs[k, 1]), float(probs[k, 2])
        if max(p_long, p_short) < p_th:
            continue
        side = 1.0 if p_long >= p_short else -1.0
        entry = float(close[i])
        if entry <= 0:
            continue

        horizon = max_h
        skill_used = False
        ov_until = -1
        aegis_until = -1
        lock_active = False
        lock_peak = 0.0
        final_net = -fee_bps
        hit_j = i + 1
        t = 1
        while t <= horizon:
            j = i + t
            if j >= n or seg[j] != seg[i]:
                break
            raw = side * (float(close[j]) - entry) / entry * 10000.0  # 100x => 1bp = 1% margin
            if not skill_used:
                if lock_trig is not None and raw >= lock_trig:
                    skill_used = True
                    lock_active = True
                    lock_peak = raw
                elif ov_trig is not None and raw >= ov_trig:
                    skill_used = True
                    ov_until = t + 10
                    horizon = min(68, horizon + 12)
                elif aegis_trig is not None and raw <= aegis_trig:
                    skill_used = True
                    aegis_until = t + 8
                    horizon = min(64, horizon + 6)

            if lock_active:
                if raw > lock_peak:
                    lock_peak = raw
                floor_gross = max(1.5, 0.45 * lock_peak)
                trail_gross = lock_peak * 0.75
                gross = max(raw, floor_gross)
                net = gross - fee_bps
                if raw <= max(floor_gross, trail_gross):
                    final_net = max(floor_gross, raw) - fee_bps
                    hit_j = j
                    break
            else:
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
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    model = MicroFMSnipedV3()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    f_med, f_iqr, s_med, s_iqr = ckpt["f_med"], ckpt["f_iqr"], ckpt["s_med"], ckpt["s_iqr"]

    va_raw = build_mem_split(SYMBOLS, VAL_DAYS)
    va = scale_split(va_raw, f_med, f_iqr, s_med, s_iqr)
    va_p = predict_probs(model, va)
    vp_max = np.maximum(va_p[:, 1], va_p[:, 2])

    bl_syms = {}
    bl_probs = {}
    for s in SYMBOLS:
        d = build_mem_split([s], BLIND_DAYS)
        if d is not None:
            sp = scale_split(d, f_med, f_iqr, s_med, s_iqr)
            bl_syms[s] = sp
            bl_probs[s] = predict_probs(model, sp)
    print(f"Inference done in {time.time()-t0:.1f}s\n", flush=True)

    configs = [
        ("q85_base",  0.85, 10.0, -22.0, 3.5, None, -6.0),
        ("q90_ov",    0.90,  8.0, -24.0, 3.0, None, -6.0),
        ("q93_ov",    0.93,  8.0, -24.0, 3.0, None, -6.0),
        ("q95_ov",    0.95,  8.0, -26.0, 2.5, None, -6.0),
        ("q95_hi_wr", 0.95,  6.0, -28.0, 2.5, None, -5.0),
        ("q97_sniper",0.97,  8.0, -28.0, 2.5, None, -5.0),
        ("q95_lock",  0.95, 10.0, -24.0, None, 5.5, -6.0),
    ]

    for fee_name, fee_bps in [("VIP3_7.5bps", 7.5), ("Arena_3.0bps", 3.0), ("Arena_2.0bps", 2.0)]:
        print(f"=== VAL (Dec 23-24) [{fee_name}] ===")
        best_cfg = None
        best_score = -1e9
        for name, q, tp, sl, ov, lk, ae in configs:
            pth = float(np.quantile(vp_max, q))
            r = sim_policy(va, va_p, pth, tp_net=tp, sl_net=sl, fee_bps=fee_bps,
                           ov_trig=ov, lock_trig=lk, aegis_trig=ae)
            print(f"  {name:<11} p>={pth:.3f} -> {r}")
            # select highest net PnL with >= 4 trades/hr on VAL
            if r["tph"] >= 4.0 and r["net"] > best_score:
                best_score = r["net"]
                best_cfg = (name, q, pth, tp, sl, ov, lk, ae)
        if best_cfg:
            name, q, pth, tp, sl, ov, lk, ae = best_cfg
            print(f"  >>> VAL-LOCKED BEST [{fee_name}]: {name} (p>={pth:.3f}, TP={tp}, SL={sl}) -> BLIND Dec 25:")
            tot_tr = tot_w = 0
            tot_net = tot_gross = tot_fees = 0.0
            for s in SYMBOLS:
                rb = sim_policy(bl_syms[s], bl_probs[s], pth, tp_net=tp, sl_net=sl, fee_bps=fee_bps,
                                ov_trig=ov, lock_trig=lk, aegis_trig=ae)
                print(f"      {s:<4} -> {rb}")
                tot_tr += rb["trades"]
                tot_w += round(rb["trades"] * rb["wr"] / 100.0)
                tot_net += rb["net"]; tot_gross += rb["gross"]; tot_fees += rb["fees"]
            print(f"      ALL4 -> trades={tot_tr} wr={tot_w/max(1,tot_tr)*100:.1f}% net={tot_net:+.2f} gross={tot_gross:+.2f} fees={tot_fees:.2f}\n")

if __name__ == "__main__":
    main()
