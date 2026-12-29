#!/usr/bin/env python3
"""Secret-free CLI status dashboard for MESOMICRO-V2 live SNIPED Arena player."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DEFAULT_HB = HERE / "heartbeat.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="MESOMICRO-V2 live SNIPED player status")
    parser.add_argument("--heartbeat", type=Path, default=DEFAULT_HB)
    args = parser.parse_args()

    if not args.heartbeat.is_file():
        print(f"Heartbeat file not found: {args.heartbeat}", file=sys.stderr)
        return 1

    hb = json.loads(args.heartbeat.read_text(encoding="utf-8"))
    h = hb.get("health") or {}
    db = hb.get("db") or {}
    print("=" * 126)
    print(
        f"  Player & PID  : {hb.get('player')} (policy_v={hb.get('policy_version', 2)}) | "
        f"PID={hb.get('pid')} | Engine={hb.get('runtime_engine')} (torch={hb.get('torch_loaded')})"
    )
    print(
        f"  Memory & Time : RSS={h.get('rss_mb')} MB (Peak={h.get('peak_rss_mb')} MB) | "
        f"Uptime={hb.get('uptime_sec')}s | Updated={hb.get('updated_at_utc')}"
    )
    print(
        f"  Arena & Meso  : WS={h.get('ws_connected')}/{h.get('ws_total')} | "
        f"LiveBBO={h.get('bbo_live')}/{h.get('ws_total')} | FreshMeso={h.get('fresh_meso')}/{h.get('ws_total')} | "
        f"GrpA_Open={h.get('group_a_open')}/1 (Holder={h.get('group_a_holder')}, Peak={h.get('group_a_peak_concurrent')})"
    )
    print(
        f"  WAL SQLite DB : {db.get('path')} | SettledTrades={db.get('total_settled_trades')} | "
        f"ByTrack={json.dumps(db.get('by_track') or {}, separators=(',', ':'))}"
    )
    print("-" * 126)
    print(
        f"  {'Symbol':<10} {'Grp':<3} {'Actor':<19} {'Track':<22} {'WS':<4} {'1sBars':>6} "
        f"{'Side':<6} {'Stk':>3} {'Rem(s)':>6} {'Fresh':<5} {'zMeso':>9} {'RidgeV':>8} {'InferMs':>8}"
    )
    print("  " + "-" * 122)
    for sym, s in (hb.get("symbols") or {}).items():
        ws_txt = "OK" if s.get("connected") else "DOWN"
        fresh_txt = "YES" if s.get("meso_fresh") else "NO"
        zm = f"{s['z_meso']:+.5f}" if s.get("z_meso") is not None else "    -    "
        rv = f"{s['ridge_v']:+.4f}" if s.get("ridge_v") is not None else "   -    "
        rem = f"{float(s['remaining_seconds']):.1f}" if s.get("remaining_seconds") is not None else "  -  "
        inf_ms = f"{float(s.get('infer_last_ms') or 0.0):.3f}"
        print(
            f"  {sym:<10} {str(s.get('fee_group') or '-'):<3} {str(s.get('actor') or '-'):<19} "
            f"{str(s.get('track') or '-'):<22} {ws_txt:<4} {int(s.get('bars_1s') or 0):>6} "
            f"{str(s.get('side') or '-'):<6} {int(s.get('stacks') or 0):>3} {rem:>6} "
            f"{fresh_txt:<5} {zm:>9} {rv:>8} {inf_ms:>8}"
        )
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
