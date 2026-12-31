import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  ArenaApiClient,
  ArenaApiError,
  type ArenaActionType,
  type ArenaAgentPolicy,
  type ArenaCandle,
  type ArenaConditionalTriggers,
  fetchArenaMarkets,
  type ArenaMarketSummary,
  type ArenaRoundSnapshot,
} from '../api/arena-client.ts';
import {
  ArenaStreamClient,
  applyArenaStreamDelta,
} from '../api/arena-ws.ts';
import { resolveRealtimeBaseUrl } from '../api/runtime-config.ts';
import {
  SettingsModal,
  type SettingsTab,
} from './SettingsModal.tsx';
import { ScoreboardView } from './ScoreboardView.tsx';
import { TopbarMenu } from './TopbarMenu.tsx';
import {
  SystemErrorModal,
  type SystemErrorInfo,
} from '../components/SystemErrorModal.tsx';
import { arenaSfx } from './arena-sfx.ts';
import { computeFireControl } from './fire-control.ts';
import {
  OpenMarketChart,
  normalizeArenaChartCandles,
} from './OpenMarketChart.tsx';
import {
  captureSmcEntrySnapshot,
  evaluatePreTradeGuard,
  fmtSmcPrice,
  gradeRoundSmcExecution,
  type SmcEntrySnapshot,
} from './smc-playbook.ts';
import { resolveActiveFee } from './fee-groups.ts';
import {
  computeSmartMoneyConcepts,
  readStoredSmcConfig,
  writeStoredSmcConfig,
  type SmcConfig,
} from './smart-money-concepts.ts';
import './openmarket-arena.css';

export interface PerpetualArenaProps {
  readonly client: ArenaApiClient;
  readonly accessToken: string | null;
  readonly userEmail?: string | null;
  readonly symbol: string;
  readonly onSelectSymbol?: (nextSymbol: string) => void;
  readonly onUnauthorized: () => void;
  readonly onOpenLogin?: () => void;
  readonly onLogout?: () => void;
}

function isPageHidden(): boolean {
  return typeof document !== 'undefined' && document.visibilityState === 'hidden';
}

function listenForPageVisible(onVisible: () => void): () => void {
  if (typeof document === 'undefined') return () => {};
  const listener = () => {
    if (document.visibilityState === 'visible') {
      onVisible();
    }
  };
  document.addEventListener('visibilitychange', listener);
  return () => document.removeEventListener('visibilitychange', listener);
}

const formatHoldDuration = (seconds: number): string => {
  const clamped = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
  if (clamped < 60) {
    return `${clamped.toFixed(1)}s`;
  }
  const mins = Math.floor(clamped / 60);
  const secs = Math.floor(clamped % 60);
  return `${mins}:${secs.toString().padStart(2, '0')}`;
};

const fmtPrice = (val: number) =>
  val.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });

const fmtSignedUsd = (val: number) => `${val >= 0 ? '+' : '-'}$${Math.abs(val).toFixed(2)}`;

type SnipeTargetMode = 'QUICK' | 'HEADSHOT' | 'MAX';

const SNIPE_TARGET_MODES: readonly {
  readonly mode: SnipeTargetMode;
  readonly name: string;
  readonly hint: string;
  readonly tpRoePct: number | null;
  readonly slRoePct: number | null;
}[] = [
  { mode: 'QUICK', name: 'QUICK', hint: 'QUICK: TP +15% / SL -15%', tpRoePct: 15, slRoePct: -15 },
  { mode: 'HEADSHOT', name: 'HEADSHOT', hint: 'HEADSHOT: TP +30% / SL -20%', tpRoePct: 30, slRoePct: -20 },
  { mode: 'MAX', name: 'MAX', hint: 'MAX: Free target', tpRoePct: null, slRoePct: null },
];

const SKILL_DISPLAY_NAMES: Readonly<Record<string, string>> = {
  OVERDRIVE: 'PYRAMID',
  AEGIS: 'TRIM',
  FLIP: 'FLIP',
  LOCK: 'LOCK',
  EXTEND: 'EXTEND',
};

const FALLBACK_MARKETS: ArenaMarketSummary[] = [
  { symbol: 'BTC-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ETH-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SOL-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'XRP-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'DOGE-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'PEPE-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SUI-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'HYPE-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'TAO-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ADA-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ONDO-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'LTC-USDT', category: 'CRYPTO', fee_group: 'A', taker_fee_rate: 0.00015, taker_fee_bps: 1.5, round_trip_fee_bps: 3.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ZEC-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'NEAR-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'STRK-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ENA-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'WLD-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'UNI-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ALGO-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ARB-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'BNB-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'LINK-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'AVAX-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'XPL-USDT', category: 'CRYPTO', fee_group: 'B', taker_fee_rate: 0.0002, taker_fee_bps: 2.0, round_trip_fee_bps: 4.0, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'NVDA-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'MU-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'TSLA-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'MSTR-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'AMD-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'QQQ-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SOXS-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ANT-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SKHY-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SKHYNIX-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'XAU-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'TQQQ-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'NVDL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'MSTU-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'KORU-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'CRCL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SAMSUNG-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SPY-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'BMNR-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'GOOGL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'INTC-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'HOOD-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'COIN-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'PLTR-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SQQQ-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'AAPL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'CL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'XAG-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SNXX-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SPCX-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SNDK-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SOXL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'NBIS-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'OPENAI-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'SOXX-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'MUU-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'IBIT-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'UVXY-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'COPPER-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'BZ-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'EWY-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'META-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'MSFT-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'AVGO-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'TSM-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'AMZN-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'ORCL-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
  { symbol: 'XPT-USDT', category: 'RWA', fee_group: 'C', taker_fee_rate: 0.000065, taker_fee_bps: 0.65, round_trip_fee_bps: 1.3, mark_price: null, change_60s_pct: null, vol_60s_bps: null, vol_5m_bps: null, volume_60s_usdt: null, available: true },
];

function pickSettlementQuip(round: ArenaRoundSnapshot): string {
  const key = `${round.round_id}:${round.round_number}`;
  let h = 2166136261 >>> 0;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }

  if (round.status === 'WIN') {
    if (round.end_reason === 'TARGET_HIT') {
      const pool = [
        "Clean headshot. The orderbook didn't even see you coming.",
        '100% target bagged. Market makers would like a word with you.',
        'Surgical snipe. Take a bow and reload the clip.',
      ];
      return pool[h % pool.length];
    }
    if (round.stats.win_streak >= 3) {
      const pool = [
        "You're on a heater — liquidity pools are filing a restraining order.",
        'Hot hand unlocked. Somebody check this sniper scope.',
        'Another green print. Making 100x look suspiciously relaxing.',
      ];
      return pool[h % pool.length];
    }
    if (round.net_pnl < Math.max(0.5, round.initial_margin * 0.15)) {
      const pool = [
        'Coffee money secured. Hey, green is green.',
        'Barely grazed it, still counts in the win column.',
        'Pocket change looted before the buzzer. Smooth.',
      ];
      return pool[h % pool.length];
    }
    const pool = [
      'Market makers just paid for your coffee. Smooth exit.',
      'Clean loot, zero sweat. Nice work.',
      'Bagged and tagged on your terms. Wallet approves.',
      'In, out, paid. Clean execution.',
    ];
    return pool[h % pool.length];
  }

  if (round.end_reason === 'LIQUIDATED') {
    const pool = [
      'Leverage giveth, leverage taketh away. Dust off the scope.',
      'Wicked out by a rogue candle. Revenge round?',
      'Margin vanished at light speed. Fresh clip is ready below.',
    ];
    return pool[h % pool.length];
  }
  if (round.trade_count === 0) {
    return 'Intense staring contest. Pull the trigger next round!';
  }
  const pool = [
    'Market borrowed your lunch money. Go get it back.',
    'Wrong side of the 1s chop. Shake it off and re-aim.',
    'Close, no cigar. Next setup looks way juicier.',
    'Tuition paid to the orderbook gods. Ready when you are.',
  ];
  return pool[h % pool.length];
}

function splitActorPrefix(msg: string): { actor: string | null; kind: 's1' | 's2' | 'other'; body: string } {
  if (!msg.startsWith('[')) {
    return { actor: null, kind: 'other', body: msg };
  }
  const closeIdx = msg.indexOf('] ');
  if (closeIdx <= 1 || closeIdx > 46) {
    return { actor: null, kind: 'other', body: msg };
  }
  const actor = msg.slice(1, closeIdx);
  const upper = actor.toUpperCase();
  const kind: 's1' | 's2' | 'other' =
    upper.includes('S2') || upper.includes('GEMINI') || upper.includes('MCP')
      ? 's2'
      : upper.includes('S1') ||
          upper.includes('MICROFM') ||
          upper.includes('MESOMICRO') ||
          upper.includes('MESOFM') ||
          upper.includes('AGENT')
        ? 's1'
        : 'other';
  return { actor, kind, body: msg.slice(closeIdx + 2) };
}

export function PerpetualArena({
  client,
  accessToken,
  userEmail,
  symbol,
  onSelectSymbol,
  onUnauthorized,
  onOpenLogin,
  onLogout,
}: PerpetualArenaProps) {
  const [round, setRound] = useState<ArenaRoundSnapshot | null>(null);
  const [marginChoice, setMarginChoice] = useState<1 | 5 | 10>(10);
  const [leverageChoice, setLeverageChoice] = useState<50 | 100 | 200>(100);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [triggeredSkills, setTriggeredSkills] = useState<Readonly<Record<string, number>>>({});
  const [arenaError, setArenaError] = useState<SystemErrorInfo | null>(null);
  const [sfxMuted, setSfxMuted] = useState<boolean>(() => arenaSfx.isMuted());
  const [agentPolicy, setAgentPolicy] = useState<ArenaAgentPolicy | null>(null);
  const [agentTriggers, setAgentTriggers] = useState<ArenaConditionalTriggers | null>(null);
  const [settingsTab, setSettingsTab] = useState<SettingsTab | null>(null);
  const [lastSettingsTab, setLastSettingsTab] = useState<SettingsTab>('account');
  const [scoreboardOpen, setScoreboardOpen] = useState(false);
  const [wsStreamLive, setWsStreamLive] = useState(false);
  const [smcConfig, setSmcConfig] = useState<SmcConfig>(() => readStoredSmcConfig());
  const [chartTimeframe, setChartTimeframe] = useState<'1s' | '1m'>('1s');
  const [minuteCandles, setMinuteCandles] = useState<readonly ArenaCandle[]>([]);
  const [minuteLoading, setMinuteLoading] = useState(false);
  const [candleReloadNonce, setCandleReloadNonce] = useState(0);
  const [marketModalOpen, setMarketModalOpen] = useState(false);
  const [markets, setMarkets] = useState<ArenaMarketSummary[]>([]);
  const [marketsLoading, setMarketsLoading] = useState(false);
  const [marketGroupFilter, setMarketGroupFilter] = useState<'ALL' | 'A' | 'B' | 'C'>('ALL');
  const [marketSearch, setMarketSearch] = useState('');
  const [internalSymbol, setInternalSymbol] = useState<string>(symbol);
  const [switchingSymbol, setSwitchingSymbol] = useState<boolean>(false);
  useEffect(() => {
    setInternalSymbol(symbol);
  }, [symbol]);
  const effectiveSymbol = onSelectSymbol ? symbol : internalSymbol;
  const hasBootstrappedRef = useRef(false);
  const [toolbarRightEl, setToolbarRightEl] = useState<HTMLDivElement | null>(null);
  const marketsRef = useRef<ArenaMarketSummary[]>(markets);
  marketsRef.current = markets;
  const marketsReqSeqRef = useRef(0);
  const minuteReqSeqRef = useRef(0);
  const fallbackPollSeqRef = useRef(0);
  const minuteInFlightRef = useRef(false);
  const marketsInFlightRef = useRef(false);
  const displayMarkets = markets.length > 0 ? markets : FALLBACK_MARKETS;
  const filteredMarkets = useMemo(() => {
    const query = marketSearch.trim().toUpperCase();
    return displayMarkets.filter((market) => {
      const group = (market.fee_group || '').trim().toUpperCase();
      if (marketGroupFilter !== 'ALL' && group !== marketGroupFilter) return false;
      if (!query) return true;
      return (
        market.symbol.toUpperCase().includes(query) ||
        market.category.toUpperCase().includes(query)
      );
    });
  }, [displayMarkets, marketGroupFilter, marketSearch]);
  const activeFee = resolveActiveFee(effectiveSymbol, round, displayMarkets);
  const activeFeeGrp = activeFee.feeGroup;
  const activeFeeRate = activeFee.takerFeeRate;
  const activeFeeBp = activeFee.feeBp;
  const [targetMode, setTargetMode] = useState<SnipeTargetMode>('QUICK');
  const [autoBeEnabled, setAutoBeEnabled] = useState(true);
  const [hoveredSide, setHoveredSide] = useState<'LONG' | 'SHORT' | null>(null);
  const autoBeStateRef = useRef<{ key: string; armed: boolean }>({ key: '', armed: false });
  const autoCloseInFlightRef = useRef(false);
  const firstEntrySnapshotsRef = useRef<
    Map<string, { readonly snapshot: SmcEntrySnapshot; readonly provisional: boolean }>
  >(new Map());
  const roundCompressionStatsRef = useRef<
    Map<string, { total: number; compression: number }>
  >(new Map());

  const handleSmcConfigChange = useCallback((next: SmcConfig) => {
    setSmcConfig(next);
    writeStoredSmcConfig(next);
  }, []);
  const busyActionRef = useRef<string | null>(null);
  busyActionRef.current = busyAction;
  const [laserShot, setLaserShot] = useState<{ readonly id: number; readonly side: 'LONG' | 'SHORT' | 'FLIP' } | null>(null);
  const [hitCallouts, setHitCallouts] = useState<
    readonly {
      readonly id: number;
      readonly text: string;
      readonly sub: string;
      readonly tone: 'long' | 'short' | 'combo' | 'flip' | 'close-up' | 'close-down';
      readonly price: number;
    }[]
  >([]);

  const pushCallout = useCallback(
    (
      text: string,
      sub: string,
      tone: 'long' | 'short' | 'combo' | 'flip' | 'close-up' | 'close-down',
      price: number,
    ) => {
      const id = Date.now() + Math.random();
      setHitCallouts((prev) => [...prev.slice(-4), { id, text, sub, tone, price }]);
      window.setTimeout(() => {
        setHitCallouts((prev) => prev.filter((item) => item.id !== id));
      }, 1050);
    },
    [],
  );
  const laserTimerRef = useRef<number | null>(null);
  const prevStatusRef = useRef<string | null>(null);
  const settledSfxKeyRef = useRef<string | null>(null);
  const roundRef = useRef<ArenaRoundSnapshot | null>(null);
  roundRef.current = round;
  const skillStatusRef = useRef<{ roundId: string; statuses: Record<string, string> }>({
    roundId: '',
    statuses: {},
  });
  const skillPulseTimersRef = useRef<Record<string, number>>({});

  const pulseSkill = useCallback((code: string) => {
    const now = Date.now();
    setTriggeredSkills((prev) => ({ ...prev, [code]: now }));
    const existing = skillPulseTimersRef.current[code];
    if (existing !== undefined) {
      window.clearTimeout(existing);
    }
    skillPulseTimersRef.current[code] = window.setTimeout(() => {
      delete skillPulseTimersRef.current[code];
      setTriggeredSkills((prev) => {
        if (prev[code] !== now) return prev;
        const next = { ...prev };
        delete next[code];
        return next;
      });
    }, 1400);
  }, []);

  useEffect(() => {
    const current = round;
    if (!current) {
      skillStatusRef.current = { roundId: '', statuses: {} };
      return;
    }
    const prev = skillStatusRef.current;
    const sameRound = prev.roundId === current.round_id;
    const nextStatuses: Record<string, string> = {};
    const activated: string[] = [];
    for (const skill of current.skills ?? []) {
      nextStatuses[skill.code] = skill.status;
      if (
        sameRound &&
        prev.statuses[skill.code] === 'READY' &&
        (skill.status === 'USED' || skill.status === 'ACTIVE')
      ) {
        activated.push(skill.code);
      }
    }
    skillStatusRef.current = { roundId: current.round_id, statuses: nextStatuses };
    if (!sameRound) {
      for (const timer of Object.values(skillPulseTimersRef.current)) {
        window.clearTimeout(timer);
      }
      skillPulseTimersRef.current = {};
      setTriggeredSkills({});
      return;
    }
    for (const code of activated) {
      pulseSkill(code);
    }
  }, [pulseSkill, round]);

  useEffect(() => {
    return () => {
      for (const timer of Object.values(skillPulseTimersRef.current)) {
        window.clearTimeout(timer);
      }
      skillPulseTimersRef.current = {};
    };
  }, []);

  const triggerLaserFx = useCallback((side: 'LONG' | 'SHORT' | 'FLIP') => {
    if (laserTimerRef.current !== null) {
      window.clearTimeout(laserTimerRef.current);
    }
    setLaserShot({ id: Date.now() + Math.random(), side });
    laserTimerRef.current = window.setTimeout(() => {
      setLaserShot(null);
      laserTimerRef.current = null;
    }, 460);
  }, []);

  useEffect(() => {
    return () => {
      if (laserTimerRef.current !== null) {
        window.clearTimeout(laserTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    const status = round?.status ?? null;
    const settleKey = round ? `${round.round_id}:${round.round_number}:${status}` : null;
    if (
      round &&
      (status === 'WIN' || status === 'LOSS') &&
      settledSfxKeyRef.current !== settleKey &&
      prevStatusRef.current === 'RUNNING'
    ) {
      settledSfxKeyRef.current = settleKey;
      arenaSfx.playSettlement(status === 'WIN');
    }
    prevStatusRef.current = status;
  }, [round]);

  const toggleSfx = useCallback(() => {
    setSfxMuted((prev) => {
      const next = !prev;
      arenaSfx.setMuted(next);
      return next;
    });
  }, []);

  const handleApiError = useCallback(
    (err: unknown) => {
      const status = err instanceof ArenaApiError ? err.status : null;
      const message = err instanceof Error ? err.message : 'Market connection error.';
      setArenaError({ message, status });
      if (status === 401) {
        onUnauthorized();
      }
    },
    [onUnauthorized],
  );

  const startFreshRound = useCallback(
    async (
      targetSymbol: string,
      targetMargin: 1 | 5 | 10 = marginChoice,
      targetLeverage: 50 | 100 | 200 = leverageChoice,
    ) => {
      if (!accessToken) {
        setRound(null);
        return;
      }
      setBusyAction('START');
      setArenaError(null);
      try {
        const created = await client.startRound(targetSymbol, accessToken, {
          initialMargin: targetMargin,
          baseLeverage: targetLeverage,
        });
        setRound(created);
        setArenaError(null);
      } catch (err) {
        handleApiError(err);
      } finally {
        setBusyAction(null);
      }
    },
    [accessToken, client, handleApiError, leverageChoice, marginChoice],
  );

  const isAuthenticated = Boolean(accessToken);

  // Attach to active symbol round if running, otherwise start a fresh round.
  // Switching symbols in the UI only switches the viewed symbol without
  // interrupting or destroying any of the other 9 symbols' running rounds.
  useEffect(() => {
    if (!isAuthenticated || !accessToken) {
      hasBootstrappedRef.current = false;
      setSwitchingSymbol(false);
      setRound(null);
      setAgentPolicy(null);
      setAgentTriggers(null);
      return;
    }
    if (roundRef.current && roundRef.current.symbol === effectiveSymbol) {
      hasBootstrappedRef.current = true;
      setSwitchingSymbol(false);
      return;
    }
    const isInitialAttach = !hasBootstrappedRef.current && roundRef.current === null;
    if (!isInitialAttach) {
      setSwitchingSymbol(true);
    }
    if (typeof client.getActiveRound === 'function') {
      let cancelled = false;
      const activePromise = isInitialAttach
        ? client.getActiveRound(accessToken, false)
        : client.getActiveRound(accessToken, false, effectiveSymbol);
      void activePromise
        .then(async (res) => {
          if (cancelled) return;
          setArenaError(null);
          setAgentPolicy(res.policy);
          if (res.triggers) setAgentTriggers(res.triggers);
          if (
            res.round &&
            res.round.status === 'RUNNING' &&
            (isInitialAttach || res.round.symbol === effectiveSymbol)
          ) {
            hasBootstrappedRef.current = true;
            roundRef.current = res.round;
            setRound(res.round);
            if (isInitialAttach && res.round.symbol !== effectiveSymbol) {
              if (onSelectSymbol) {
                onSelectSymbol(res.round.symbol);
              } else {
                setInternalSymbol(res.round.symbol);
              }
            }
          } else {
            await startFreshRound(effectiveSymbol, marginChoice, leverageChoice);
            if (!cancelled) {
              hasBootstrappedRef.current = true;
            }
          }
        })
        .catch(async (err) => {
          if (cancelled) return;
          if (err instanceof ArenaApiError && err.status === 401) {
            handleApiError(err);
            return;
          }
          await startFreshRound(effectiveSymbol, marginChoice, leverageChoice);
          if (!cancelled) {
            hasBootstrappedRef.current = true;
          }
        })
        .finally(() => {
          if (!cancelled) {
            setSwitchingSymbol(false);
          }
        });
      return () => {
        cancelled = true;
      };
    }
    let cancelled = false;
    void startFreshRound(effectiveSymbol, marginChoice, leverageChoice).finally(() => {
      if (!cancelled) {
        hasBootstrappedRef.current = true;
        setSwitchingSymbol(false);
      }
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectiveSymbol, isAuthenticated, accessToken]);

  const detectRemoteFx = useCallback(
    (prev: ArenaRoundSnapshot | null, next: ArenaRoundSnapshot) => {
      if (!prev) return;
      if (
        prev.round_id === next.round_id &&
        next.trade_count > prev.trade_count &&
        busyActionRef.current === null &&
        (next.position_side === 'LONG' || next.position_side === 'SHORT')
      ) {
        const sideNow = next.position_side;
        const flipped = prev.position_side !== 'FLAT' && prev.position_side !== sideNow;
        arenaSfx.playLaserFire(sideNow, next.position_stacks ?? 1);
        triggerLaserFx(flipped ? 'FLIP' : sideNow);
        pushCallout(
          `AGENT ${sideNow} @ $${fmtPrice(next.mark_price)}`,
          `REMOTE MCP · ${next.effective_leverage}x`,
          flipped ? 'flip' : sideNow === 'LONG' ? 'long' : 'short',
          next.mark_price,
        );
      } else if (
        prev.round_id === next.round_id &&
        prev.position_side !== 'FLAT' &&
        next.position_side === 'FLAT' &&
        next.status === 'RUNNING' &&
        busyActionRef.current === null
      ) {
        const pnlDelta =
          (next.stats.cumulative_pnl - prev.stats.cumulative_pnl) ||
          (next.balance - prev.balance);
        arenaSfx.playClose(pnlDelta >= 0);
      }
    },
    [pushCallout, triggerLaserFx],
  );

  // Preferred transport: high-frequency incremental WebSocket stream.
  // Once the first snapshot frame lands, the 250ms HTTP poll below pauses; if
  // the socket closes/errors (legacy Python backend or offline unit test), it
  // silently falls back to HTTP polling with zero user-visible interruption.
  const hasRound = Boolean(round?.round_id) && !switchingSymbol;

  useEffect(() => {
    if (!accessToken || !hasRound) {
      setWsStreamLive(false);
      return;
    }
    if (typeof WebSocket === 'undefined') {
      setWsStreamLive(false);
      return;
    }
    let connection: { disconnect(): void } | null = null;
    try {
      const streamClient = new ArenaStreamClient({
        realtimeBaseUrl: resolveRealtimeBaseUrl(client.baseUrl),
        accessToken,
        symbol: effectiveSymbol,
      });
      connection = streamClient.connect({
        onConnectionState: (state) => {
          if (state !== 'CONNECTED') {
            setWsStreamLive(false);
          }
        },
        onSnapshot: (snapshot) => {
          const prev = roundRef.current;
          if (prev && prev.round_id === snapshot.round_id) {
            detectRemoteFx(prev, snapshot);
          }
          roundRef.current = snapshot;
          setRound(snapshot);
          if (snapshot.symbol && snapshot.symbol !== effectiveSymbol) {
            onSelectSymbol?.(snapshot.symbol);
          }
          setArenaError(null);
          setWsStreamLive(true);
        },
        onDelta: (delta) => {
          const prev = roundRef.current;
          if (!prev || prev.round_id !== delta.round_id) return;
          const next = applyArenaStreamDelta(prev, delta);
          detectRemoteFx(prev, next);
          roundRef.current = next;
          setRound(next);
          setArenaError(null);
        },
        onError: () => {
          // Stream churn is non-fatal: HTTP polling remains the fallback path.
        },
      });
    } catch {
      setWsStreamLive(false);
      return;
    }
    return () => {
      connection?.disconnect();
      setWsStreamLive(false);
    };
  }, [accessToken, client.baseUrl, detectRemoteFx, effectiveSymbol, hasRound]);

  // 250ms HTTP fallback polling (automatically paused while WS stream is live).
  useEffect(() => {
    if (!accessToken || !round || switchingSymbol) {
      fallbackPollSeqRef.current += 1;
      return;
    }
    if (wsStreamLive) {
      fallbackPollSeqRef.current += 1;
      return;
    }
    const hasActiveEndpoint = typeof client.getActiveRound === 'function';
    if (!hasActiveEndpoint && round.status !== 'RUNNING') {
      fallbackPollSeqRef.current += 1;
      return;
    }
    let cancelled = false;
    let inFlight = false;
    const roundId = round.round_id;
    const polledSymbol = round.symbol || effectiveSymbol;
    const finishRequest = (reqSeq: number) => {
      if (!cancelled && reqSeq === fallbackPollSeqRef.current) {
        inFlight = false;
      }
    };
    const pollOnce = () => {
      if (cancelled || inFlight || isPageHidden()) return;
      const reqSeq = ++fallbackPollSeqRef.current;
      inFlight = true;
      if (hasActiveEndpoint) {
        void client
          .getActiveRound(accessToken, false, polledSymbol)
          .then((res) => {
            if (cancelled || reqSeq !== fallbackPollSeqRef.current) return;
            setArenaError(null);
            setAgentPolicy(res.policy);
            if (res.triggers) setAgentTriggers(res.triggers);
            const next = res.round;
            if (!next) return;
            detectRemoteFx(roundRef.current, next);
            setRound(next);
          })
          .catch((err: unknown) => {
            if (!cancelled && reqSeq === fallbackPollSeqRef.current) {
              handleApiError(err);
            }
          })
          .finally(() => finishRequest(reqSeq));
      } else {
        void client
          .getRound(roundId, accessToken)
          .then((next) => {
            if (cancelled || reqSeq !== fallbackPollSeqRef.current) return;
            setRound(next);
            setArenaError(null);
          })
          .catch((err: unknown) => {
            if (!cancelled && reqSeq === fallbackPollSeqRef.current) {
              handleApiError(err);
            }
          })
          .finally(() => finishRequest(reqSeq));
      }
    };
    const timer = window.setInterval(pollOnce, 250);
    const stopVisibility = listenForPageVisible(pollOnce);
    return () => {
      cancelled = true;
      fallbackPollSeqRef.current += 1;
      window.clearInterval(timer);
      stopVisibility();
    };
  }, [
    accessToken,
    client,
    detectRemoteFx,
    effectiveSymbol,
    handleApiError,
    round?.round_id,
    round?.status,
    round?.symbol,
    switchingSymbol,
    wsStreamLive,
  ]);

  const sendAction = useCallback(
    async (action: ArenaActionType) => {
      if (!accessToken) {
        onOpenLogin?.();
        return;
      }
      const active = roundRef.current;
      if (!active || active.status !== 'RUNNING') {
        return;
      }
      if (action === 'LONG' || action === 'SHORT') {
        if (
          active.position_side === 'FLAT' &&
          !firstEntrySnapshotsRef.current.has(active.round_id)
        ) {
          const preCandles = normalizeArenaChartCandles(active.history ?? []);
          const activeFeeNow = resolveActiveFee(
            effectiveSymbol,
            active,
            marketsRef.current.length > 0 ? marketsRef.current : FALLBACK_MARKETS,
          );
          const feeBps =
            smcConfig.roundTripFeeBps ??
            activeFeeNow.takerFeeRate * 20_000;
          const preSmc =
            preCandles.length > 0
              ? computeSmartMoneyConcepts(preCandles, {
                  ...smcConfig,
                  roundTripFeeBps: feeBps,
                })
              : null;
          const preFc = computeFireControl(active, leverageChoice, activeFeeNow.takerFeeRate);
          if (firstEntrySnapshotsRef.current.size >= 16) {
            const oldestKey = firstEntrySnapshotsRef.current.keys().next().value;
            if (oldestKey !== undefined) {
              firstEntrySnapshotsRef.current.delete(oldestKey);
            }
          }
          firstEntrySnapshotsRef.current.set(active.round_id, {
            snapshot: captureSmcEntrySnapshot({
              roundId: active.round_id,
              side: action,
              entryPrice: active.mark_price,
              smcResult: preSmc,
              bars: preCandles,
              flow1s: active.flow,
              delta15s: preFc.delta15s,
            }),
            provisional: true,
          });
        }
        const isComboAdd = active.position_side === action;
        const nextStacks = isComboAdd ? Math.min(5, (active.position_stacks ?? 1) + 1) : 1;
        arenaSfx.playLaserFire(action, nextStacks);
        triggerLaserFx(action);
        if (isComboAdd) {
          const atCap = (active.position_stacks ?? 1) >= 5;
          const nextTotalMargin = atCap ? active.initial_margin : active.initial_margin + marginChoice;
          pushCallout(
            atCap
              ? `MAX COMBO x5 · @ $${fmtPrice(active.mark_price)}`
              : `COMBO x${nextStacks} · +$${marginChoice} @ $${fmtPrice(active.mark_price)}`,
            `TOTAL $${nextTotalMargin.toFixed(0)} · ${active.effective_leverage}x`,
            'combo',
            active.mark_price,
          );
        } else {
          pushCallout(
            `SNIPED @ $${fmtPrice(active.mark_price)}`,
            `${action} ${active.effective_leverage}x`,
            action === 'LONG' ? 'long' : 'short',
            active.mark_price,
          );
        }
      } else if (action === 'FLIP') {
        arenaSfx.playSkill('FLIP');
        triggerLaserFx('FLIP');
        pushCallout(
          `FLIPPED @ $${fmtPrice(active.mark_price)}`,
          'FLIP // 1.0x · REAL BBO',
          'flip',
          active.mark_price,
        );
      } else if (action === 'OVERDRIVE') {
        arenaSfx.playSkill('OVERDRIVE');
        pushCallout(
          'PYRAMID // +50%',
          'ADD 0.5x BASE @ REAL BBO · FEE',
          'combo',
          active.mark_price,
        );
      } else if (action === 'AEGIS') {
        arenaSfx.playSkill('AEGIS');
        pushCallout(
          'TRIM // 50%',
          'CLOSE 50% @ REAL BBO · FEE',
          'long',
          active.mark_price,
        );
      } else if (action === 'LOCK') {
        arenaSfx.playSkill('LOCK');
        pushCallout(
          'LOCK // TRAIL',
          'TRAIL PEAK PROFIT ARMED',
          'close-up',
          active.mark_price,
        );
      } else if (action === 'EXTEND') {
        arenaSfx.playSkill('EXTEND');
        pushCallout(
          'EXTEND // NO-OP',
          'NO 60s CAP · $0.00 FEE',
          'combo',
          active.mark_price,
        );
      } else if (action === 'CLOSE') {
        const upnl = active.unrealized_pnl ?? 0;
        arenaSfx.playClose(upnl >= 0);
        pushCallout(
          `LOCKED ${fmtSignedUsd(upnl)}`,
          `CLOSED @ $${fmtPrice(active.mark_price)}`,
          upnl >= 0 ? 'close-up' : 'close-down',
          active.mark_price,
        );
      } else {
        arenaSfx.playSkill(action);
      }
      if (
        action === 'OVERDRIVE' ||
        action === 'AEGIS' ||
        action === 'FLIP' ||
        action === 'LOCK'
      ) {
        pulseSkill(action);
      }
      setBusyAction(action);
      setArenaError(null);
      try {
        const updated = await client.submitAction(active.round_id, action, accessToken);
        setRound(updated);
        setArenaError(null);
      } catch (err) {
        handleApiError(err);
      } finally {
        setBusyAction(null);
      }
    },
    [accessToken, client, effectiveSymbol, handleApiError, leverageChoice, marginChoice, onOpenLogin, pulseSkill, pushCallout, smcConfig, triggerLaserFx],
  );

  const activeTargetSpec =
    SNIPE_TARGET_MODES.find((item) => item.mode === targetMode) ?? SNIPE_TARGET_MODES[0];

  // 1M candles fetch for chart timeframe switch
  useEffect(() => {
    if (chartTimeframe !== '1m') {
      minuteReqSeqRef.current += 1;
      setMinuteLoading(false);
      return;
    }
    if (!accessToken) {
      minuteReqSeqRef.current += 1;
      setMinuteCandles([]);
      setMinuteLoading(false);
      return;
    }
    const candleClient = client as ArenaApiClient & {
      getCandles?: (sym: string, tf?: string, limit?: number) => Promise<ArenaCandle[]>;
    };
    if (typeof candleClient.getCandles !== 'function') {
      return;
    }
    let cancelled = false;
    const loadMinuteCandles = async (silent: boolean) => {
      if (minuteInFlightRef.current) return;
      minuteInFlightRef.current = true;
      const seq = ++minuteReqSeqRef.current;
      if (!silent) {
        setMinuteLoading(true);
      }
      try {
        const rows = await candleClient.getCandles!(effectiveSymbol, '1m', 120);
        if (cancelled || seq !== minuteReqSeqRef.current) {
          return;
        }
        setMinuteCandles(Array.isArray(rows) ? rows : []);
      } catch (err) {
        if (cancelled || seq !== minuteReqSeqRef.current) {
          return;
        }
        if (err instanceof ArenaApiError && err.status === 401) {
          handleApiError(err);
        }
      } finally {
        if (seq === minuteReqSeqRef.current) {
          minuteInFlightRef.current = false;
          if (!cancelled) {
            setMinuteLoading(false);
          }
        }
      }
    };
    void loadMinuteCandles(false);
    const timer = window.setInterval(() => {
      if (isPageHidden()) return;
      void loadMinuteCandles(true);
    }, 30000);
    const stopVisibility = listenForPageVisible(() => {
      void loadMinuteCandles(true);
    });
    return () => {
      cancelled = true;
      minuteReqSeqRef.current += 1;
      minuteInFlightRef.current = false;
      window.clearInterval(timer);
      stopVisibility();
    };
  }, [accessToken, candleReloadNonce, chartTimeframe, client, effectiveSymbol, handleApiError]);

  // Merge live 1s latest tick into latest 1M candle so chart stays realtime
  const mergedMinuteCandles = useMemo(() => {
    if (chartTimeframe !== '1m' || minuteCandles.length === 0) {
      return undefined;
    }
    const history = round?.history ?? [];
    const latest = history[history.length - 1];
    if (!latest) {
      return minuteCandles;
    }
    const latestPrice = latest.close ?? latest.price ?? round?.mark_price;
    if (!Number.isFinite(latestPrice)) {
      return minuteCandles;
    }
    const last = minuteCandles[minuteCandles.length - 1];
    const mergedLast: ArenaCandle = {
      ...last,
      high: Math.max(last.high, latestPrice, latest.high ?? latestPrice),
      low: Math.min(last.low, latestPrice, latest.low ?? latestPrice),
      close: latestPrice,
      flow: latest.flow ?? last.flow,
    };
    return [...minuteCandles.slice(0, -1), mergedLast];
  }, [chartTimeframe, minuteCandles, round?.history, round?.mark_price]);

  // Snipe target TP/SL visual levels derived from selected ROE target and leverage
  const snipeTarget = useMemo(() => {
    const spec = activeTargetSpec;
    const entry = round?.entry_price ?? null;
    const side = round?.position_side ?? 'FLAT';
    if (spec.mode === 'MAX' || side === 'FLAT' || entry === null || entry <= 0) {
      return {
        mode: spec.mode,
        tpPrice: null as number | null,
        slPrice: null as number | null,
        tpRoePct: spec.tpRoePct,
        slRoePct: spec.slRoePct,
      };
    }
    const lev = Math.max(1, round?.effective_leverage ?? leverageChoice);
    const dir = side === 'LONG' ? 1 : -1;
    const tpPrice =
      spec.tpRoePct !== null ? entry * (1 + (dir * (spec.tpRoePct / 100)) / lev) : null;
    const slPrice =
      spec.slRoePct !== null ? entry * (1 + (dir * (spec.slRoePct / 100)) / lev) : null;
    return {
      mode: spec.mode,
      tpPrice,
      slPrice,
      tpRoePct: spec.tpRoePct,
      slRoePct: spec.slRoePct,
    };
  }, [activeTargetSpec, leverageChoice, round?.effective_leverage, round?.entry_price, round?.position_side]);

  // Auto-BE + snipe target auto close (client-side tactical assist on authoritative snapshot)
  useEffect(() => {
    const active = round;
    if (!active || active.status !== 'RUNNING' || active.position_side === 'FLAT') {
      autoBeStateRef.current = { key: '', armed: false };
      autoCloseInFlightRef.current = false;
      return;
    }
    const marginBase = Math.max(0.01, active.initial_margin || 1);
    const inconsistentFixture =
      Math.abs(active.unrealized_pnl) > 0 &&
      Math.abs(active.net_pnl) === 0 &&
      Math.abs(active.equity - active.initial_margin) < 0.01;
    const netUsd = inconsistentFixture ? active.unrealized_pnl : active.net_pnl;
    const roePct = (netUsd / marginBase) * 100;
    const effLev = Math.max(1, active.effective_leverage ?? leverageChoice);
    const takerRate = activeFeeRate;
    const rtFeeBps = Math.max(0, takerRate) * 2 * 10000;
    const safeRoePct = Math.max(8, (rtFeeBps * effLev) / 100 * 2.5);
    const posKey = `${active.round_id}:${active.round_number}:${active.position_side}:${active.entry_price ?? 0}:${active.position_stacks ?? 1}`;
    if (autoBeStateRef.current.key !== posKey) {
      autoBeStateRef.current = { key: posKey, armed: false };
    }
    if (!autoBeEnabled) {
      autoBeStateRef.current.armed = false;
    } else if (roePct >= safeRoePct) {
      autoBeStateRef.current.armed = true;
    }
    const spec = SNIPE_TARGET_MODES.find((item) => item.mode === targetMode) ?? SNIPE_TARGET_MODES[0];
    const hitTargetTp = spec.tpRoePct !== null && roePct >= spec.tpRoePct;
    const hitTargetSl = spec.slRoePct !== null && roePct <= spec.slRoePct;
    const autoBeTrailHit =
      autoBeEnabled && autoBeStateRef.current.armed && roePct <= 2;
    if (
      !(hitTargetTp || hitTargetSl || autoBeTrailHit) ||
      busyAction !== null ||
      autoCloseInFlightRef.current
    ) {
      return;
    }
    autoCloseInFlightRef.current = true;
    void sendAction('CLOSE').finally(() => {
      autoCloseInFlightRef.current = false;
    });
  }, [activeFeeRate, autoBeEnabled, busyAction, leverageChoice, round, sendAction, targetMode]);

  // Instant keyboard controls (A/Up=LONG, S/Down=SHORT, X/Space=CLOSE, 1-4=Skills, Enter=Next Round)
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (settingsTab !== null || arenaError !== null || scoreboardOpen) {
        return;
      }
      const target = event.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) {
        return;
      }
      const active = roundRef.current;
      if (!active) return;

      if (active.status !== 'RUNNING') {
        if (event.key === 'Enter') {
          event.preventDefault();
          void startFreshRound(effectiveSymbol, marginChoice, leverageChoice);
        }
        return;
      }

      const key = event.key.toLowerCase();
      if (key === 'a' || event.key === 'ArrowUp') {
        event.preventDefault();
        void sendAction('LONG');
      } else if (key === 's' || key === 'b' || event.key === 'ArrowDown') {
        event.preventDefault();
        void sendAction('SHORT');
      } else if (key === 'x' || key === ' ') {
        event.preventDefault();
        void sendAction('CLOSE');
      } else if (key === '1') {
        void sendAction('OVERDRIVE');
      } else if (key === '2') {
        void sendAction('AEGIS');
      } else if (key === '3') {
        void sendAction('FLIP');
      } else if (key === '4') {
        void sendAction('LOCK');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [arenaError, effectiveSymbol, scoreboardOpen, sendAction, settingsTab, startFreshRound]);

  const isRunning = round?.status === 'RUNNING';

  const fireControl = useMemo(
    () => computeFireControl(round, leverageChoice, activeFeeRate),
    [round, leverageChoice, activeFeeRate],
  );

  // Reuse a single Smart Money Concepts computation across chart HUD, Pre-Trade Guard,
  // first-entry snapshot latching (manual + remote Agent WS), and post-round grading.
  const arenaChartSource =
    mergedMinuteCandles && mergedMinuteCandles.length > 0
      ? mergedMinuteCandles
      : round?.history ?? [];
  const arenaChartCandles = useMemo(
    () => normalizeArenaChartCandles(arenaChartSource),
    [arenaChartSource],
  );
  const arenaSmcResult = useMemo(() => {
    if (arenaChartCandles.length === 0) return null;
    const feeBps =
      smcConfig.roundTripFeeBps ??
      activeFeeRate * 20_000;
    return computeSmartMoneyConcepts(arenaChartCandles, {
      ...smcConfig,
      roundTripFeeBps: feeBps,
    });
  }, [activeFeeRate, arenaChartCandles, smcConfig]);

  // Synchronously latch the first-entry SMC snapshot when position_side transitions
  // from FLAT -> LONG | SHORT (covers manual HTTP action and MICROFM-V4R2 WS pushes).
  if (
    round &&
    (round.position_side === 'LONG' || round.position_side === 'SHORT')
  ) {
    const existing = firstEntrySnapshotsRef.current.get(round.round_id);
    if (!existing || existing.provisional) {
      if (!existing && firstEntrySnapshotsRef.current.size >= 16) {
        const oldestKey = firstEntrySnapshotsRef.current.keys().next().value;
        if (oldestKey !== undefined) {
          firstEntrySnapshotsRef.current.delete(oldestKey);
        }
      }
      firstEntrySnapshotsRef.current.set(round.round_id, {
        snapshot: captureSmcEntrySnapshot({
          roundId: round.round_id,
          side: round.position_side,
          entryPrice: round.entry_price ?? round.mark_price,
          smcResult: arenaSmcResult,
          bars: arenaChartCandles,
          flow1s: round.flow,
          delta15s: fireControl.delta15s,
        }),
        provisional: false,
      });
    }
  }

  useEffect(() => {
    if (!round || round.status !== 'RUNNING') return;
    let stats = roundCompressionStatsRef.current.get(round.round_id);
    if (!stats) {
      if (roundCompressionStatsRef.current.size >= 16) {
        const oldestKey = roundCompressionStatsRef.current.keys().next().value;
        if (oldestKey !== undefined) {
          roundCompressionStatsRef.current.delete(oldestKey);
        }
      }
      stats = { total: 0, compression: 0 };
      roundCompressionStatsRef.current.set(round.round_id, stats);
    }
    stats.total += 1;
    if (arenaSmcResult?.isCompression) {
      stats.compression += 1;
    }
  }, [arenaSmcResult?.isCompression, round?.history.length, round?.round_id, round?.status]);

  useEffect(() => {
    if (!isRunning || round?.position_side !== 'FLAT') {
      setHoveredSide(null);
    }
  }, [isRunning, round?.position_side, round?.round_id]);

  const preTradeGuard = useMemo(() => {
    if (!round) return null;
    return evaluatePreTradeGuard({
      status: round.status,
      positionSide: round.position_side,
      hoveredSide,
      smcResult: arenaSmcResult,
      bars: arenaChartCandles,
      markPrice: round.mark_price,
    });
  }, [arenaChartCandles, arenaSmcResult, hoveredSide, round]);

  const executionGrade = useMemo(() => {
    if (!round || round.status === 'RUNNING') return null;
    const latched = firstEntrySnapshotsRef.current.get(round.round_id)?.snapshot ?? null;
    const compStats = roundCompressionStatsRef.current.get(round.round_id);
    const wasMostlyCompression = Boolean(
      compStats && compStats.total > 0 && compStats.compression / compStats.total >= 0.5,
    );
    return gradeRoundSmcExecution({
      status: round.status,
      tradeCount: round.trade_count,
      netPnl: round.net_pnl,
      firstEntry: latched,
      wasMostlyCompression,
      fallbackSmcResult: arenaSmcResult,
    });
  }, [arenaSmcResult, round]);
  const margin = round?.initial_margin ?? marginChoice;
  const winEquity = margin * 2;
  const equity = round?.equity ?? margin;
  const equityPct = Math.max(0, Math.min(100, winEquity > 0 ? (equity / winEquity) * 100 : 50));
  const netPnl = round?.net_pnl ?? 0;
  const duration = round?.duration_seconds ?? 3600;
  const remaining = round?.remaining_seconds ?? duration;
  const holdElapsed = Math.max(0, duration - remaining);
  const side = round?.position_side ?? 'FLAT';
  const stacks = round?.position_stacks ?? (side === 'FLAT' ? 0 : 1);
  const timerActive = round?.timer_active ?? (isRunning && side !== 'FLAT');
  const timerTone = !timerActive ? 'timer-standby' : 'timer-ok';
  const lev = round?.effective_leverage ?? leverageChoice;
  const canConfigure = !isRunning || side === 'FLAT';

  const handleSelectMargin = (nextMargin: 1 | 5 | 10) => {
    setMarginChoice(nextMargin);
    if (isRunning && side === 'FLAT') {
      void startFreshRound(effectiveSymbol, nextMargin, leverageChoice);
    }
  };

  const handleSelectLeverage = (nextLev: 50 | 100 | 200) => {
    setLeverageChoice(nextLev);
    if (isRunning && side === 'FLAT') {
      void startFreshRound(effectiveSymbol, marginChoice, nextLev);
    }
  };

  const handleErrorReset = useCallback(() => {
    setArenaError(null);
    setBusyAction(null);
    setMarketModalOpen(false);
    setMinuteLoading(false);
    autoBeStateRef.current = { key: '', armed: false };
    autoCloseInFlightRef.current = false;
    setCandleReloadNonce((n) => n + 1);
    if (!accessToken) {
      return;
    }
    void (async () => {
      try {
        if (typeof client.getActiveRound === 'function') {
          const res = await client.getActiveRound(accessToken, false, effectiveSymbol);
          setAgentPolicy(res.policy);
          if (res.triggers) setAgentTriggers(res.triggers);
          if (res.round && res.round.symbol === effectiveSymbol && res.round.status === 'RUNNING') {
            setRound(res.round);
            setArenaError(null);
            return;
          }
        }
        const current = roundRef.current;
        if (current && current.symbol === effectiveSymbol && typeof client.getRound === 'function') {
          const refreshed = await client.getRound(current.round_id, accessToken);
          setRound(refreshed);
          setArenaError(null);
          return;
        }
        await startFreshRound(effectiveSymbol, marginChoice, leverageChoice);
      } catch (err) {
        handleApiError(err);
      }
    })();
  }, [accessToken, client, effectiveSymbol, handleApiError, leverageChoice, marginChoice, startFreshRound]);

  useEffect(() => {
    if (!marketModalOpen) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMarketModalOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [marketModalOpen]);

  useEffect(() => {
    if (!marketModalOpen) {
      setMarketsLoading(false);
      return;
    }
    if (!accessToken) {
      marketsReqSeqRef.current += 1;
      setMarketsLoading(false);
      if (marketsRef.current.length === 0) {
        setMarkets(FALLBACK_MARKETS);
      }
      return;
    }
    let cancelled = false;
    const refreshMarkets = async (silent: boolean) => {
      if (marketsInFlightRef.current) return;
      marketsInFlightRef.current = true;
      const seq = ++marketsReqSeqRef.current;
      if (!silent && marketsRef.current.length === 0) {
        setMarketsLoading(true);
      }
      try {
        const list = await fetchArenaMarkets(accessToken, client.baseUrl);
        if (cancelled || seq !== marketsReqSeqRef.current) {
          return;
        }
        if (list.length > 0) {
          setMarkets(list);
        } else if (marketsRef.current.length === 0) {
          setMarkets(FALLBACK_MARKETS);
        }
      } catch {
        if (cancelled || seq !== marketsReqSeqRef.current) {
          return;
        }
        if (marketsRef.current.length === 0) {
          setMarkets(FALLBACK_MARKETS);
        }
      } finally {
        if (seq === marketsReqSeqRef.current) {
          marketsInFlightRef.current = false;
          if (!cancelled) {
            setMarketsLoading(false);
          }
        }
      }
    };

    void refreshMarkets(false);
    const timer = window.setInterval(() => {
      if (isPageHidden()) return;
      void refreshMarkets(true);
    }, 3000);
    const stopVisibility = listenForPageVisible(() => {
      void refreshMarkets(true);
    });

    return () => {
      cancelled = true;
      marketsReqSeqRef.current += 1;
      marketsInFlightRef.current = false;
      window.clearInterval(timer);
      stopVisibility();
    };
  }, [marketModalOpen, accessToken, client.baseUrl]);

  const handleSelectSymbol = (nextSym: string) => {
    setMarketModalOpen(false);
    if (nextSym === effectiveSymbol) return;
    if (onSelectSymbol) {
      onSelectSymbol(nextSym);
    } else {
      setInternalSymbol(nextSym);
    }
  };

  const fmtCompactVol = (val: number | null): string => {
    if (val === null || !Number.isFinite(val)) return '--';
    if (val >= 1_000_000) return `$${(val / 1_000_000).toFixed(2)}M`;
    if (val >= 1_000) return `$${(val / 1_000).toFixed(1)}K`;
    return `$${val.toFixed(0)}`;
  };

  return (
    <main className="arena-shell" data-testid="perpetual-arena">
      <header className="arena-topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <span>SNIPED</span>
        </div>
        <div className="arena-topbar-right">
          <button
            type="button"
            className={`sniped-topbar-btn${scoreboardOpen ? ' is-active' : ''}`}
            data-testid="topbar-scoreboard-btn"
            aria-pressed={scoreboardOpen}
            onClick={() => setScoreboardOpen((prev) => !prev)}
          >
            <svg
              className="sniped-topbar-btn-icon"
              width="12"
              height="11"
              viewBox="0 0 12 11"
              fill="none"
              aria-hidden="true"
            >
              <rect x="1" y="5.5" width="2.2" height="4.5" stroke="currentColor" strokeWidth="1.2" />
              <rect x="4.9" y="1.5" width="2.2" height="8.5" stroke="currentColor" strokeWidth="1.2" />
              <rect x="8.8" y="3.5" width="2.2" height="6.5" stroke="currentColor" strokeWidth="1.2" />
            </svg>
            <span>SCOREBOARD</span>
          </button>
          <TopbarMenu
            isOpen={settingsTab !== null}
            onToggle={() =>
              setSettingsTab((prev) => (prev !== null ? null : lastSettingsTab))
            }
          />
        </div>
      </header>

      {scoreboardOpen ? (
        <ScoreboardView
          client={client}
          accessToken={accessToken}
          fallbackStats={round?.stats ?? null}
          onBack={() => setScoreboardOpen(false)}
          onUnauthorized={onUnauthorized}
          onOpenLogin={onOpenLogin}
        />
      ) : (
      <div className="arena-workspace">
        <section className="arena-left">
          {/* Core 10 USDT Equity Gauge + Hold Duration Clock + Position Summary */}
          <div className="arena-hud">
            <div className="arena-equity-box">
              <div className="arena-hud-row">
                <span>MARGIN EQUITY ($0 LIQ → ${winEquity.toFixed(0)} WIN)</span>
                <strong className={netPnl >= 0 ? 'txt-up' : 'txt-down'}>
                  ${equity.toFixed(2)} ({fmtSignedUsd(netPnl)})
                </strong>
              </div>
              <div className="arena-equity-track">
                <span className="arena-equity-mid" />
                <div
                  className={`arena-equity-fill ${netPnl >= 0 ? 'fill-up' : 'fill-down'}`}
                  style={{ width: `${equityPct}%` }}
                />
              </div>
              <div className="arena-hud-sub">
                <span>LIQ $0.00</span>
                <span>START ${margin.toFixed(2)}</span>
                <span>WIN ${winEquity.toFixed(2)}</span>
              </div>
            </div>

            <div
              className={`arena-clock ${timerTone}`}
              data-testid="arena-hold-clock"
              title={
                timerActive
                  ? `Elapsed hold duration (${holdElapsed.toFixed(1)}s)`
                  : 'Hold duration (paused while FLAT)'
              }
            >
              <strong>{formatHoldDuration(holdElapsed)}</strong>
            </div>

            <div className="arena-position-box">
              <div className="arena-hud-row">
                <span>ACTIVE POSITION</span>
                <strong className={side === 'LONG' ? 'txt-up' : side === 'SHORT' ? 'txt-down' : ''}>
                  {side === 'FLAT' ? 'FLAT (CASH)' : `${side} ${lev}x${stacks > 1 ? ` · x${stacks}` : ''}`}
                </strong>
              </div>
              <div className="arena-pos-metrics">
                <div>
                  <span>{stacks > 1 ? `AVG COST (x${stacks})` : 'ENTRY'}</span>
                  <strong
                    className={
                      round?.entry_price
                        ? `arena-entry-val${side === 'LONG' ? ' is-long' : side === 'SHORT' ? ' is-short' : ''}${stacks > 1 ? ' is-cost' : ''}`
                        : ''
                    }
                  >
                    {round?.entry_price ? `$${fmtPrice(round.entry_price)}` : '--'}
                  </strong>
                </div>
                <div>
                  <span>UNREALIZED</span>
                  <strong className={(round?.unrealized_pnl ?? 0) >= 0 ? 'txt-up' : 'txt-down'}>
                    {side === 'FLAT' ? '$0.00' : fmtSignedUsd(round?.unrealized_pnl ?? 0)}
                  </strong>
                </div>
                <div>
                  <span>LOCKED BAL</span>
                  <strong>${(round?.balance ?? margin).toFixed(2)}</strong>
                </div>
                <div>
                  <span>ROUND FEE</span>
                  <strong className={(round?.fees_paid ?? 0) > 0 ? 'txt-amber' : ''}>
                    {(round?.fees_paid ?? 0) > 0 ? `-$${(round?.fees_paid ?? 0).toFixed(2)}` : '$0.00'}
                  </strong>
                </div>
              </div>
            </div>
          </div>

          {/* Real-time Perpetual Chart with Entry / BE / snipe TP-SL lines */}
          <section className="arena-chart-panel">
            <div className="arena-chart-toolbar">
              <div className="arena-toolbar-left">
                <button
                  type="button"
                  className="arena-symbol-trigger"
                  data-testid="arena-symbol-trigger"
                  onClick={() => setMarketModalOpen(true)}
                  title="Select Arena Symbol"
                >
                  <span className="arena-symbol-name">{effectiveSymbol}</span>
                  <span className="arena-fee-badge">{activeFeeBp}bp</span>
                  <span className="arena-symbol-caret" aria-hidden="true">▾</span>
                </button>
                <div className="arena-tf-switch" role="group" aria-label="Chart Timeframe">
                  <button
                    type="button"
                    className={`arena-tf-btn${chartTimeframe === '1s' ? ' is-active' : ''}`}
                    data-testid="chart-tf-1s"
                    aria-pressed={chartTimeframe === '1s'}
                    onClick={() => setChartTimeframe('1s')}
                  >
                    1S
                  </button>
                  <button
                    type="button"
                    className={`arena-tf-btn${chartTimeframe === '1m' ? ' is-active' : ''}`}
                    data-testid="chart-tf-1m"
                    aria-pressed={chartTimeframe === '1m'}
                    onClick={() => setChartTimeframe('1m')}
                  >
                    1M
                  </button>
                </div>
                <span className="arena-tf-loading" aria-live="polite">
                  {chartTimeframe === '1m' && minuteLoading ? 'SYNC...' : ''}
                </span>
                <div className="arena-toolbar-metrics">
                  <span className="arena-toolbar-chip">
                    <em>MARK</em>
                    <strong>{fmtSmcPrice(round?.mark_price)}</strong>
                  </span>
                  <span className="arena-toolbar-chip">
                    <em>VOL 15S</em>
                    <strong>{fireControl ? `${fireControl.vol15sBps.toFixed(1)}bp` : '--'}</strong>
                  </span>
                </div>
              </div>
              <div className="arena-toolbar-right" ref={setToolbarRightEl} />
            </div>

            {marketModalOpen && (
              <div
                className="arena-market-backdrop"
                role="dialog"
                aria-modal="true"
                aria-label="Select Arena Market"
                onClick={() => setMarketModalOpen(false)}
              >
                <div className="arena-market-modal" onClick={(e) => e.stopPropagation()}>
                  <div className="arena-market-modal-head">
                    <div>
                      <span className="arena-market-kicker">ARENA MARKETS // BITGET PERP</span>
                      <h3>SELECT TRADING ARENA</h3>
                    </div>
                    <div className="arena-market-head-actions">
                      <button
                        type="button"
                        className="arena-market-close"
                        onClick={() => setMarketModalOpen(false)}
                        aria-label="Close"
                      >
                        ✕
                      </button>
                    </div>
                  </div>

                  <div className="arena-market-controls" data-testid="arena-market-controls">
                    <div
                      className="arena-market-group-tabs"
                      role="group"
                      aria-label="Market Fee Group Filter"
                    >
                      {(['ALL', 'A', 'B', 'C'] as const).map((group) => (
                        <button
                          key={group}
                          type="button"
                          className={`arena-market-group-btn${
                            marketGroupFilter === group ? ' is-active' : ''
                          }`}
                          data-testid={`arena-market-group-${group}`}
                          aria-pressed={marketGroupFilter === group}
                          onClick={() => setMarketGroupFilter(group)}
                        >
                          {group === 'ALL' ? 'ALL' : `GRP ${group}`}
                        </button>
                      ))}
                    </div>
                    <input
                      type="search"
                      className="arena-market-search"
                      data-testid="arena-market-search"
                      aria-label="Search Arena Symbol"
                      placeholder="SEARCH SYMBOL..."
                      value={marketSearch}
                      onChange={(event) => setMarketSearch(event.target.value)}
                    />
                    <span className="arena-market-count">
                      {filteredMarkets.length} / {displayMarkets.length}
                    </span>
                  </div>

                  <div className="arena-market-table-wrap">
                    <table className="arena-market-table">
                      <thead>
                        <tr>
                          <th>SYMBOL</th>
                          <th>MARK PRICE</th>
                          <th>VOLATILITY</th>
                          <th>60S VOLUME</th>
                          <th>TAKER FEE (1X / RT)</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredMarkets.map((m) => {
                          const isCurrent = m.symbol === effectiveSymbol;
                          const chg = m.change_60s_pct;
                          return (
                            <tr
                              key={m.symbol}
                              className={`arena-market-row${isCurrent ? ' is-active' : ''}`}
                              onClick={() => handleSelectSymbol(m.symbol)}
                            >
                              <td>
                                <div className="arena-mkt-sym-cell">
                                  <strong>{m.symbol}</strong>
                                  {isCurrent && <span className="arena-mkt-live-dot" aria-label="Active" />}
                                </div>
                              </td>
                              <td>
                                <div className="arena-mkt-px-cell">
                                  <strong>{fmtSmcPrice(m.mark_price)}</strong>
                                  {chg !== null && (
                                    <span className={chg >= 0 ? 'txt-up' : 'txt-dn'}>
                                      {chg >= 0 ? '+' : ''}{chg.toFixed(2)}%
                                    </span>
                                  )}
                                </div>
                              </td>
                              <td>
                                <div className="arena-mkt-fee-cell arena-mkt-vol-cell">
                                  <strong className={(m.vol_60s_bps ?? 0) >= 12 ? 'txt-hot' : ''}>
                                    {m.vol_60s_bps !== null ? `${m.vol_60s_bps.toFixed(1)} bp` : '--'}
                                  </strong>
                                  {m.vol_5m_bps != null && Number.isFinite(m.vol_5m_bps) && (
                                    <span>5m {m.vol_5m_bps.toFixed(1)} bp</span>
                                  )}
                                </div>
                              </td>
                              <td>
                                <strong>{fmtCompactVol(m.volume_60s_usdt)}</strong>
                              </td>
                              <td>
                                <div className="arena-mkt-fee-cell">
                                  <strong>{m.taker_fee_bps} bp</strong>
                                  <span>RT {m.round_trip_fee_bps} bp</span>
                                </div>
                              </td>
                            </tr>
                          );
                        })}
                        {filteredMarkets.length === 0 && (
                          <tr>
                            <td colSpan={5} className="arena-market-empty">
                              NO MATCHING ARENA MARKETS
                            </td>
                          </tr>
                        )}
                      </tbody>
                    </table>
                    {marketsLoading && markets.length === 0 && (
                      <div className="arena-market-loading">LOADING MARKET TELEMETRY...</div>
                    )}
                  </div>
                </div>
              </div>
            )}

            <div className="arena-chart-stage">
              {round && round.history.length > 0 ? (
                <OpenMarketChart
                  round={round}
                  laserShot={laserShot}
                  hitCallouts={hitCallouts}
                  fireControl={fireControl}
                  smcConfig={smcConfig}
                  smcResult={arenaSmcResult}
                  takerFeeRate={activeFeeRate}
                  toolbarRightEl={toolbarRightEl}
                  candles={mergedMinuteCandles}
                  timeframe={chartTimeframe}
                  snipeTarget={snipeTarget}
                />
              ) : (
                <div className="arena-chart-empty">
                  {accessToken ? (
                    'LOADING /HOT PERP STREAM...'
                  ) : (
                    <div className="arena-guest-prompt">
                      <span>BITGET PERP // 1S ARENA READY</span>
                      {onOpenLogin && (
                        <button type="button" className="arena-next-btn" onClick={onOpenLogin}>
                          LOGIN TO ENTER ARENA
                        </button>
                      )}
                    </div>
                  )}
                </div>
              )}

              {round && round.status !== 'RUNNING' && (
                <div className={`arena-settlement-overlay ${round.status === 'WIN' ? 'is-win' : 'is-loss'}`}>
                  <div className="arena-settle-core">
                    <p className="arena-settle-kicker">
                      ROUND #{String(round.round_number).padStart(2, '0')} · {round.end_reason}
                    </p>
                    <h2>
                      {round.status === 'WIN'
                        ? `VICTORY · ${fmtSignedUsd(round.net_pnl)}`
                        : `ROUND LOST · ${fmtSignedUsd(round.net_pnl)}`}
                    </h2>
                    <p className="arena-settle-quip">{pickSettlementQuip(round)}</p>
                    {executionGrade && (
                      <div
                        className={`arena-smc-grade is-${executionGrade.tone}`}
                        data-testid="smc-execution-grade"
                        data-grade={executionGrade.grade}
                      >
                        <div className="arena-smc-grade-head">
                          <span className="arena-smc-grade-kicker">SMC EXECUTION GRADE</span>
                          <strong className="arena-smc-grade-badge">{executionGrade.label}</strong>
                        </div>
                        <p className="arena-smc-grade-reason">{executionGrade.summary}</p>
                      </div>
                    )}
                    <div className="arena-settle-metrics">
                      <span>FINAL EQUITY: ${round.equity.toFixed(2)}</span>
                      <span>PEAK PnL: {fmtSignedUsd(round.peak_pnl)}</span>
                      <span>TRADES: {round.trade_count}</span>
                    </div>
                  </div>
                  <div className="arena-settle-footer">
                    <button
                      type="button"
                      className="arena-next-btn"
                      disabled={busyAction !== null}
                      onClick={() => void startFreshRound(effectiveSymbol, marginChoice, leverageChoice)}
                    >
                      {busyAction === 'START' ? 'LAUNCHING...' : 'NEXT ROUND'}
                    </button>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Execution Tape */}
          <section className="event-surface arena-tape">
            <header>
              <strong>EXECUTION TAPE</strong>
              <span>
                {agentTriggers?.enabled
                  ? `AI TRIGGERS v${agentTriggers.version} · ${
                      agentPolicy?.paused ? 'PAUSED' : agentPolicy?.directional_bias ?? 'BOTH'
                    }`
                  : agentPolicy?.paused
                    ? 'AGENT PAUSED'
                    : 'SERVER AUTHORITATIVE'}
              </span>
            </header>
            <ol>
              {(round?.events ?? []).map((ev) => {
                const parsed = splitActorPrefix(ev.message);
                return (
                  <li className={`tone-${ev.tone}`} key={ev.id}>
                    <time>{ev.timestamp.slice(11, 19)}</time>
                    <span>
                      {parsed.actor && (
                        <em className={`tape-actor-badge is-${parsed.kind}`}>{parsed.actor}</em>
                      )}
                      {parsed.body}
                    </span>
                  </li>
                );
              })}
            </ol>
          </section>
        </section>

        {/* Right Trading Command Stack */}
        <aside className="command-rail arena-rail">
          <header className="command-title">
            <strong>TRADE //<br />LIVE CONTROLLER</strong>
            <span className="command-title-meta">
              <em>{lev}x PERP</em>
              <b>${margin.toFixed(0)} MARGIN</b>
            </span>
          </header>

          <div className="arena-config-bar" role="group" aria-label="Margin and Leverage Selector">
            <div className="arena-param-field">
              <label className="arena-param-label" htmlFor="arena-margin-select">
                MARGIN
              </label>
              <div className="arena-select-wrap">
                <select
                  id="arena-margin-select"
                  className="arena-param-select"
                  data-testid="margin-select"
                  value={marginChoice}
                  disabled={!canConfigure || busyAction !== null}
                  onChange={(event) =>
                    handleSelectMargin(Number(event.target.value) as 1 | 5 | 10)
                  }
                >
                  {([1, 5, 10] as const).map((m) => (
                    <option key={m} value={m}>
                      ${m}
                    </option>
                  ))}
                </select>
                <span className="arena-select-caret" aria-hidden="true">
                  ▾
                </span>
              </div>
            </div>
            <div className="arena-param-field">
              <label className="arena-param-label" htmlFor="arena-leverage-select">
                LEVERAGE
              </label>
              <div className="arena-select-wrap">
                <select
                  id="arena-leverage-select"
                  className="arena-param-select"
                  data-testid="leverage-select"
                  value={leverageChoice}
                  disabled={!canConfigure || busyAction !== null}
                  onChange={(event) =>
                    handleSelectLeverage(Number(event.target.value) as 50 | 100 | 200)
                  }
                >
                  {([50, 100, 200] as const).map((lv) => (
                    <option key={lv} value={lv}>
                      {lv}x
                    </option>
                  ))}
                </select>
                <span className="arena-select-caret" aria-hidden="true">
                  ▾
                </span>
              </div>
            </div>
          </div>

          <div className="arena-target-group" role="group" aria-label="Snipe Target Mode">
            <span className="arena-target-label">TARGET</span>
            <div className="arena-target-grid">
              {SNIPE_TARGET_MODES.map((item) => (
                <button
                  key={item.mode}
                  type="button"
                  className={`arena-target-btn${targetMode === item.mode ? ' is-active' : ''}`}
                  data-testid={`target-mode-${item.mode.toLowerCase()}`}
                  title={item.hint}
                  aria-pressed={targetMode === item.mode}
                  onClick={() => setTargetMode(item.mode)}
                >
                  {item.name}
                </button>
              ))}
              <button
                type="button"
                className={`arena-target-btn arena-autobe-toggle${autoBeEnabled ? ' is-on' : ''}`}
                data-testid="auto-be-toggle"
                title={
                  autoBeEnabled
                    ? 'AUTO-BE: ON · Lock +2% after clearing BE'
                    : 'AUTO-BE: OFF · Lock +2% after clearing BE'
                }
                aria-pressed={autoBeEnabled}
                onClick={() => setAutoBeEnabled((prev) => !prev)}
              >
                <i className="arena-autobe-dot" aria-hidden="true" />
                <span>AUTO-BE</span>
              </button>
            </div>
          </div>

          <div className="primary-command-grid">
            <div
              className="command-duo"
              onMouseEnter={(event) => {
                const btn = (event.target as Element | null)?.closest?.('button');
                if (btn?.classList.contains('command-ascend')) {
                  setHoveredSide('LONG');
                } else if (btn?.classList.contains('command-descend')) {
                  setHoveredSide('SHORT');
                }
              }}
              onMouseLeave={() => setHoveredSide(null)}
            >
              <button
                type="button"
                className={`primary-command command-ascend${side === 'LONG' ? ' is-pos-active' : ''}`}
                disabled={!isRunning || busyAction !== null}
                onMouseEnter={() => setHoveredSide('LONG')}
                onMouseLeave={() => setHoveredSide((prev) => (prev === 'LONG' ? null : prev))}
                onClick={() => void sendAction('LONG')}
              >
                <span className="command-key">A</span>
                <span className="command-copy">
                  <strong>{side === 'LONG' ? `COMBO x${Math.min(5, stacks + 1)}` : 'LONG //'}</strong>
                  {side === 'LONG' ? (
                    <span className="command-combo-meta">
                      {stacks >= 5 ? 'MAX x5' : `+$${marginChoice} · ${lev}x`}
                    </span>
                  ) : (
                    <span className="command-lev">{lev}x</span>
                  )}
                </span>
              </button>

              <button
                type="button"
                className={`primary-command command-descend${side === 'SHORT' ? ' is-pos-active' : ''}`}
                disabled={!isRunning || busyAction !== null}
                onMouseEnter={() => setHoveredSide('SHORT')}
                onMouseLeave={() => setHoveredSide((prev) => (prev === 'SHORT' ? null : prev))}
                onClick={() => void sendAction('SHORT')}
              >
                <span className="command-key">S</span>
                <span className="command-copy">
                  <strong>{side === 'SHORT' ? `COMBO x${Math.min(5, stacks + 1)}` : 'SHORT //'}</strong>
                  {side === 'SHORT' ? (
                    <span className="command-combo-meta">
                      {stacks >= 5 ? 'MAX x5' : `+$${marginChoice} · ${lev}x`}
                    </span>
                  ) : (
                    <span className="command-lev">{lev}x</span>
                  )}
                </span>
              </button>
            </div>

            {preTradeGuard && (
              <div
                className={`smc-pretrade-guard is-${preTradeGuard.tone}`}
                data-testid="smc-pretrade-guard"
                data-guard-tone={preTradeGuard.tone}
                title={preTradeGuard.summary}
              >
                <span className="smc-guard-badge">{preTradeGuard.badge}</span>
                <span className="smc-guard-text">{preTradeGuard.summary}</span>
              </div>
            )}

            <button
              type="button"
              className={`primary-command command-exfil${
                fireControl.exitAlert?.type === 'CUT_LOSS'
                  ? ' is-cut-alert'
                  : fireControl.exitAlert?.type === 'TAKE_PROFIT'
                    ? ' is-tp-alert'
                    : ''
              }`}
              disabled={!isRunning || side === 'FLAT' || busyAction !== null}
              onClick={() => void sendAction('CLOSE')}
            >
              <span className="command-key">X</span>
              <span>
                <strong>
                  {side === 'FLAT'
                    ? 'CLOSE // FLAT'
                    : `CLOSE // ${fmtSignedUsd(round?.net_pnl ?? 0)}`}
                </strong>
                <small>
                  {fireControl.exitAlert
                    ? `${fireControl.exitAlert.label} · ${fireControl.exitAlert.sub}`
                    : 'LOCK UNREALIZED PnL TO MARGIN'}
                </small>
              </span>
            </button>
          </div>

          <section className="protocol-panel">
            <div className="protocol-heading">
              <strong>TACTICAL SKILLS</strong>
              <span>1 / RND</span>
            </div>
            <div className="protocol-grid">
              {(round?.skills ?? []).map((skill) => {
                const clickable = isRunning && skill.status === 'READY' && busyAction === null;
                const compactSpec =
                  skill.code === 'OVERDRIVE'
                    ? '+50% ADD · REAL BBO'
                    : skill.code === 'AEGIS'
                      ? '50% TRIM · REAL BBO'
                      : skill.code === 'FLIP'
                        ? '1.0x REVERSE · REAL BBO'
                        : 'TRAIL PEAK · REAL BBO';
                const statusLabel =
                  skill.status === 'ACTIVE'
                    ? skill.remaining_seconds > 0
                      ? `ACTIVE · ${skill.remaining_seconds.toFixed(1)}s`
                      : 'TRAIL ARMED'
                    : skill.status === 'USED'
                      ? 'EXPENDED'
                      : compactSpec;
                const isSkillActive =
                  busyAction === skill.code ||
                  skill.status === 'ACTIVE' ||
                  triggeredSkills[skill.code] !== undefined;
                return (
                  <button
                    key={skill.code}
                    type="button"
                    title={skill.description}
                    className={`protocol-button${isSkillActive ? ' is-active-skill' : ''}`}
                    data-availability={skill.status}
                    disabled={!clickable}
                    onClick={() => void sendAction(skill.code)}
                  >
                    <span className="protocol-btn-top">
                      <strong>
                        {SKILL_DISPLAY_NAMES[skill.code] ?? skill.name.split('//')[0].trim()}
                      </strong>
                      <kbd className="protocol-hotkey">[{skill.hotkey}]</kbd>
                    </span>
                    <small>{statusLabel}</small>
                  </button>
                );
              })}
            </div>
          </section>

          <section className="fire-control">
            <div className="control-heading">
              <span>RISK TELEMETRY</span>
              <small>{lev}x PERP MATH</small>
            </div>
            <div className="control-grid">
              <div className="control-readout">
                <span>LIQ PRICE (-${margin.toFixed(0)})</span>
                <strong className="txt-down">
                  {round?.liquidation_price ? `$${fmtPrice(round.liquidation_price)}` : '--'}
                </strong>
              </div>
              <div className="control-readout">
                <span>TARGET (+${margin.toFixed(0)})</span>
                <strong className="txt-up">
                  {round?.target_price ? `$${fmtPrice(round.target_price)}` : '--'}
                </strong>
              </div>
            </div>
            <div className={`control-vol-strip vol-${fireControl.volRegime.toLowerCase()}`}>
              <div className="control-vol-left">
                <span className="control-vol-kicker">VOL // 15S</span>
                <strong>{round ? `${fireControl.vol15sBps.toFixed(1)} bps` : '--'}</strong>
              </div>
              <div className="control-vol-right">
                <span className="control-vol-badge">
                  <i className="control-vol-lamp" aria-hidden="true" />
                  {fireControl.volRegime}
                </span>
                <small>{fireControl.volHint}</small>
              </div>
            </div>
            <div className="control-vol-strip control-delta-strip">
              <div className="control-vol-left">
                <span className="control-vol-kicker">DELTA // 15S · 1S</span>
                <strong className={fireControl.delta15s >= 0 ? 'txt-up' : 'txt-down'}>
                  {round ? `${fireControl.delta15s >= 0 ? '+' : ''}${(fireControl.delta15s * 100).toFixed(1)}%` : '--'}
                </strong>
              </div>
              <div className="control-vol-right">
                <span
                  className={`control-delta-badge ${
                    fireControl.delta15s >= 0.12
                      ? 'txt-up'
                      : fireControl.delta15s <= -0.12
                        ? 'txt-down'
                        : ''
                  }`}
                >
                  {round ? fireControl.deltaLabel : 'BITGET PERP'}
                </span>
                <small>
                  {round ? `1S ${round.flow >= 0 ? '+' : ''}${(round.flow * 100).toFixed(0)}%` : '--'}
                </small>
              </div>
            </div>
            <div
              className={`control-confluence-strip ${
                fireControl.exitAlert
                  ? fireControl.exitAlert.type === 'CUT_LOSS'
                    ? 'is-short'
                    : 'is-long'
                  : fireControl.strikeAction === 'STRIKE_LONG'
                    ? 'is-long'
                    : fireControl.strikeAction === 'STRIKE_SHORT'
                      ? 'is-short'
                      : 'is-wait'
              }`}
            >
              <div className="conf-lamps">
                {fireControl.lamps.map((lamp) => (
                  <span
                    key={lamp.key}
                    className={`conf-lamp${lamp.active ? ` is-on tone-${lamp.tone}` : ''}`}
                  >
                    <i aria-hidden="true" />
                    {lamp.key}
                  </span>
                ))}
              </div>
              <strong className="conf-verdict">
                {fireControl.exitAlert
                  ? fireControl.exitAlert.label
                  : fireControl.strikeAction === 'STRIKE_LONG'
                    ? `LONG ${fireControl.score}/4`
                    : fireControl.strikeAction === 'STRIKE_SHORT'
                      ? `SHORT ${fireControl.score}/4`
                      : fireControl.strikeAction === 'HOLD_FIRE'
                        ? 'HOLD FIRE'
                        : `WAIT ${fireControl.score}/4`}
              </strong>
            </div>
          </section>

          <section className="arena-session-panel" aria-label="Account Net PnL">
            <div className="session-panel-head">
              <strong>ACCOUNT NET PnL</strong>
              <span>GRP {activeFeeGrp} · {activeFeeBp}bp · {lev}x</span>
            </div>
            <div className="session-panel-rows">
              <div className="session-stat-row is-hero">
                <span>NET PnL</span>
                <strong className={(round?.stats.cumulative_pnl ?? 0) >= 0 ? 'txt-up' : 'txt-down'}>
                  {fmtSignedUsd(round?.stats.cumulative_pnl ?? 0)}
                </strong>
              </div>
              <div className="session-stat-row">
                <span>WIN RATE</span>
                <strong className="session-wr-val">
                  {(round?.stats.rounds_played ?? 0) > 0
                    ? `${Math.round(((round?.stats.wins ?? 0) / (round?.stats.rounds_played ?? 1)) * 100)}%`
                    : '0%'}
                </strong>
              </div>
              <div className="session-stat-row">
                <span>ROUNDS</span>
                <strong>{round?.stats.rounds_played ?? 0}</strong>
              </div>
              <div className="session-stat-row">
                <span>WINS</span>
                <strong className="txt-up">{round?.stats.wins ?? 0}</strong>
              </div>
              <div className="session-stat-row">
                <span>LOSSES</span>
                <strong className="txt-down">{round?.stats.losses ?? 0}</strong>
              </div>
              <div className="session-stat-row">
                <span>WIN STREAK</span>
                <strong className={(round?.stats.win_streak ?? 0) > 0 ? 'txt-up' : ''}>
                  {round?.stats.win_streak ?? 0}
                </strong>
              </div>
            </div>
          </section>

        </aside>
      </div>
      )}

      {settingsTab !== null && (
        <SettingsModal
          initialTab={settingsTab}
          client={client}
          accessToken={accessToken}
          userEmail={userEmail}
          stats={round?.stats ?? null}
          policy={agentPolicy}
          triggers={agentTriggers}
          onTriggersUpdated={(next) => setAgentTriggers(next)}
          smcConfig={smcConfig}
          onSmcConfigChange={handleSmcConfigChange}
          sfxMuted={sfxMuted}
          onToggleSfx={toggleSfx}
          onPolicyUpdated={setAgentPolicy}
          onTabChange={setLastSettingsTab}
          onOpenLogin={onOpenLogin}
          onLogout={onLogout}
          onClose={() => setSettingsTab(null)}
        />
      )}

      {arenaError !== null && (
        <SystemErrorModal
          error={arenaError}
          onReset={handleErrorReset}
          onDismiss={() => setArenaError(null)}
        />
      )}
    </main>
  );
}

