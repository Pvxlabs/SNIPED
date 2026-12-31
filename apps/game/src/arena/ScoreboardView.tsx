import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  ArenaApiClient,
  ArenaApiError,
  type ArenaLeaderboardEntry,
  type ArenaLeaderboardResponse,
  type ArenaPlayerScoreboardResponse,
  type ArenaPlayerStats,
  type ArenaScoreboardResponse,
  type ArenaScoreboardSymbolRow,
} from '../api/arena-client.ts';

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

export interface ScoreboardViewProps {
  readonly client: ArenaApiClient;
  readonly accessToken: string | null;
  readonly fallbackStats: ArenaPlayerStats | null;
  readonly onBack: () => void;
  readonly onUnauthorized: () => void;
  readonly onOpenLogin?: () => void;
}

export type ScoreboardModeTab = 'LEADERBOARD' | 'MY_LEDGER';

type LeaderboardSortKey =
  | 'rank'
  | 'equity'
  | 'pnl'
  | 'win_rate'
  | 'payoff'
  | 'pf'
  | 'max_dd'
  | 'rounds'
  | 'last_active';

type SortDirection = 'asc' | 'desc';

interface DrilldownTarget {
  readonly userId: string;
  readonly username: string;
  readonly displayName: string;
  readonly isSelf: boolean;
  readonly actorTags: readonly string[];
  readonly summary?: ArenaLeaderboardEntry;
}

const SCOREBOARD_REFRESH_INTERVAL_MS = 10_000;

const ARENA_ROSTER: readonly { readonly symbol: string; readonly feeGroup: string }[] = [
  { symbol: 'BTC-USDT', feeGroup: 'A' },
  { symbol: 'ETH-USDT', feeGroup: 'A' },
  { symbol: 'SOL-USDT', feeGroup: 'A' },
  { symbol: 'XRP-USDT', feeGroup: 'A' },
  { symbol: 'DOGE-USDT', feeGroup: 'A' },
  { symbol: 'PEPE-USDT', feeGroup: 'A' },
  { symbol: 'SUI-USDT', feeGroup: 'A' },
  { symbol: 'HYPE-USDT', feeGroup: 'A' },
  { symbol: 'TAO-USDT', feeGroup: 'A' },
  { symbol: 'ADA-USDT', feeGroup: 'A' },
  { symbol: 'ONDO-USDT', feeGroup: 'A' },
  { symbol: 'LTC-USDT', feeGroup: 'A' },
  { symbol: 'ZEC-USDT', feeGroup: 'B' },
  { symbol: 'NEAR-USDT', feeGroup: 'B' },
  { symbol: 'STRK-USDT', feeGroup: 'B' },
  { symbol: 'ENA-USDT', feeGroup: 'B' },
  { symbol: 'WLD-USDT', feeGroup: 'B' },
  { symbol: 'UNI-USDT', feeGroup: 'B' },
  { symbol: 'ALGO-USDT', feeGroup: 'B' },
  { symbol: 'ARB-USDT', feeGroup: 'B' },
  { symbol: 'BNB-USDT', feeGroup: 'B' },
  { symbol: 'LINK-USDT', feeGroup: 'B' },
  { symbol: 'AVAX-USDT', feeGroup: 'B' },
  { symbol: 'XPL-USDT', feeGroup: 'B' },
  { symbol: 'NVDA-USDT', feeGroup: 'C' },
  { symbol: 'MU-USDT', feeGroup: 'C' },
  { symbol: 'TSLA-USDT', feeGroup: 'C' },
  { symbol: 'MSTR-USDT', feeGroup: 'C' },
  { symbol: 'AMD-USDT', feeGroup: 'C' },
  { symbol: 'QQQ-USDT', feeGroup: 'C' },
  { symbol: 'SOXS-USDT', feeGroup: 'C' },
  { symbol: 'ANT-USDT', feeGroup: 'C' },
  { symbol: 'SKHY-USDT', feeGroup: 'C' },
  { symbol: 'SKHYNIX-USDT', feeGroup: 'C' },
  { symbol: 'XAU-USDT', feeGroup: 'C' },
  { symbol: 'TQQQ-USDT', feeGroup: 'C' },
  { symbol: 'NVDL-USDT', feeGroup: 'C' },
  { symbol: 'MSTU-USDT', feeGroup: 'C' },
  { symbol: 'KORU-USDT', feeGroup: 'C' },
  { symbol: 'CRCL-USDT', feeGroup: 'C' },
  { symbol: 'SAMSUNG-USDT', feeGroup: 'C' },
  { symbol: 'SPY-USDT', feeGroup: 'C' },
  { symbol: 'BMNR-USDT', feeGroup: 'C' },
  { symbol: 'GOOGL-USDT', feeGroup: 'C' },
  { symbol: 'INTC-USDT', feeGroup: 'C' },
  { symbol: 'HOOD-USDT', feeGroup: 'C' },
  { symbol: 'COIN-USDT', feeGroup: 'C' },
  { symbol: 'PLTR-USDT', feeGroup: 'C' },
  { symbol: 'SQQQ-USDT', feeGroup: 'C' },
  { symbol: 'AAPL-USDT', feeGroup: 'C' },
  { symbol: 'CL-USDT', feeGroup: 'C' },
  { symbol: 'XAG-USDT', feeGroup: 'C' },
  { symbol: 'SNXX-USDT', feeGroup: 'C' },
  { symbol: 'SPCX-USDT', feeGroup: 'C' },
  { symbol: 'SNDK-USDT', feeGroup: 'C' },
  { symbol: 'SOXL-USDT', feeGroup: 'C' },
  { symbol: 'NBIS-USDT', feeGroup: 'C' },
  { symbol: 'OPENAI-USDT', feeGroup: 'C' },
  { symbol: 'SOXX-USDT', feeGroup: 'C' },
  { symbol: 'MUU-USDT', feeGroup: 'C' },
  { symbol: 'IBIT-USDT', feeGroup: 'C' },
  { symbol: 'UVXY-USDT', feeGroup: 'C' },
  { symbol: 'COPPER-USDT', feeGroup: 'C' },
  { symbol: 'BZ-USDT', feeGroup: 'C' },
  { symbol: 'EWY-USDT', feeGroup: 'C' },
  { symbol: 'META-USDT', feeGroup: 'C' },
  { symbol: 'MSFT-USDT', feeGroup: 'C' },
  { symbol: 'AVGO-USDT', feeGroup: 'C' },
  { symbol: 'TSM-USDT', feeGroup: 'C' },
  { symbol: 'AMZN-USDT', feeGroup: 'C' },
  { symbol: 'ORCL-USDT', feeGroup: 'C' },
  { symbol: 'XPT-USDT', feeGroup: 'C' },
];

interface NormalizedArenaRow {
  readonly symbol: string;
  readonly feeGroup: string;
  readonly rounds: number;
  readonly targetSamples: number;
  readonly wins: number;
  readonly losses: number;
  readonly tradingDays: number;
  readonly targetTradingDays: number;
  readonly winRatePct: number;
  readonly netEvUsdt: number;
  readonly netEvBp: number;
  readonly bootstrapP05Usdt: number | null;
  readonly maxDrawdownPct: number;
  readonly netPnlUsdt: number;
  readonly gatesSummary: string;
  readonly status: 'GO' | 'NO-GO';
}

function resolveFeeGroupFallback(symbol: string): string {
  const found = ARENA_ROSTER.find((item) => item.symbol === symbol);
  return found ? found.feeGroup : 'B';
}

function fmtUsd(value: number): string {
  return `$${value.toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  })}`;
}

function fmtSignedUsd(value: number): string {
  const abs = Math.abs(value).toLocaleString('en-US', {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
  if (Math.abs(value) < 0.005) {
    return '$0.00';
  }
  return `${value > 0 ? '+' : '-'}$${abs}`;
}

function fmtSignedPct(value: number, digits = 2): string {
  if (!Number.isFinite(value) || Math.abs(value) < 0.005) {
    return `0.${'0'.repeat(digits)}%`;
  }
  return `${value > 0 ? '+' : ''}${value.toFixed(digits)}%`;
}

function fmtCompactTimestamp(iso: string | null | undefined): string {
  if (!iso) return '--';
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) {
    return iso.slice(0, 19).replace('T', ' ');
  }
  const mm = String(parsed.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(parsed.getUTCDate()).padStart(2, '0');
  const hh = String(parsed.getUTCHours()).padStart(2, '0');
  const mi = String(parsed.getUTCMinutes()).padStart(2, '0');
  const ss = String(parsed.getUTCSeconds()).padStart(2, '0');
  return `${mm}-${dd} ${hh}:${mi}:${ss} UTC`;
}

function fmtDays(days: number): string {
  if (!Number.isFinite(days) || days <= 0) return '0';
  return Number.isInteger(days) ? String(days) : days.toFixed(1);
}

function fmtRatio(
  value: number | null | undefined,
  wins: number,
  losses: number,
  suffix = '',
): string {
  if (value !== null && value !== undefined && Number.isFinite(value)) {
    return `${value.toFixed(2)}${suffix}`;
  }
  if (wins > 0 && losses === 0) {
    return '∞';
  }
  return '--';
}

function extractAiTags(actorTags: readonly string[] | undefined): string[] {
  if (!actorTags || actorTags.length === 0) return [];
  const out: string[] = [];
  for (const raw of actorTags) {
    const clean = raw.trim();
    if (!clean) continue;
    const upper = clean.toUpperCase();
    if (upper === 'HUMAN' || upper === 'SYSTEM' || upper === 'NONE') continue;
    if (!out.some((existing) => existing.toUpperCase() === upper)) {
      out.push(clean);
    }
    if (out.length >= 2) break;
  }
  return out;
}

function summarizeGates(gates: ArenaScoreboardSymbolRow['gates']): string {
  if (!gates || typeof gates !== 'object') return '';
  return Object.entries(gates)
    .map(([k, v]) => `${k}:${v === true ? 'PASS' : v === false ? 'FAIL' : String(v)}`)
    .join(' · ');
}

function pnlTone(value: number): string {
  if (value > 0.004) return 'is-pos';
  if (value < -0.004) return 'is-neg';
  return 'is-flat';
}

function pfTone(pf: number | null | undefined, wins: number, losses: number): string {
  if (pf === null || pf === undefined) {
    return wins > 0 && losses === 0 ? 'is-pos' : 'sb-muted';
  }
  if (pf >= 1.05) return 'is-pos';
  if (pf < 0.95 && wins + losses > 0) return 'is-neg';
  return 'is-flat';
}

function normalizeArenaRow(
  symbol: string,
  defaultFeeGroup: string,
  raw?: ArenaScoreboardSymbolRow,
): NormalizedArenaRow {
  const rounds = raw?.samples ?? raw?.rounds ?? 0;
  const targetSamples = raw?.target_samples ?? 200;
  const targetTradingDays = raw?.target_trading_days ?? 3;
  const tradingDays = raw?.trading_days ?? (rounds > 0 ? 1 : 0);
  const wins = raw?.wins ?? 0;
  const losses = raw?.losses ?? 0;
  const winRatePct = raw?.win_rate_pct ?? (rounds > 0 ? (wins / rounds) * 100 : 0);
  const netPnlUsdt = raw?.net_pnl_usdt ?? 0;
  const netEvUsdt =
    raw?.net_ev_usdt ?? raw?.avg_pnl_usdt ?? (rounds > 0 ? netPnlUsdt / rounds : 0);
  const netEvBp = raw?.net_ev_bp ?? netEvUsdt * 10;
  const bootstrapP05Usdt =
    raw?.bootstrap_p05_usdt !== undefined ? raw.bootstrap_p05_usdt : null;
  const maxDrawdownPct = raw?.max_drawdown_pct ?? 0;
  const statusUpper = (raw?.status ?? '').trim().toUpperCase();
  const computedGo =
    rounds >= targetSamples &&
    tradingDays >= targetTradingDays &&
    netEvUsdt > 0 &&
    bootstrapP05Usdt !== null &&
    bootstrapP05Usdt > 0;
  const status: 'GO' | 'NO-GO' =
    statusUpper === 'GO' ? 'GO' : statusUpper === 'NO-GO' ? 'NO-GO' : computedGo ? 'GO' : 'NO-GO';

  return {
    symbol,
    feeGroup: (raw?.fee_group || defaultFeeGroup).trim().toUpperCase(),
    rounds,
    targetSamples,
    wins,
    losses,
    tradingDays,
    targetTradingDays,
    winRatePct,
    netEvUsdt,
    netEvBp,
    bootstrapP05Usdt,
    maxDrawdownPct,
    netPnlUsdt,
    gatesSummary: summarizeGates(raw?.gates),
    status,
  };
}

function defaultDirectionForSortKey(key: LeaderboardSortKey): SortDirection {
  return key === 'rank' || key === 'max_dd' ? 'asc' : 'desc';
}

function compareNullableMetric(
  aVal: number | null,
  bVal: number | null,
  direction: SortDirection,
): number {
  if (aVal === null && bVal === null) return 0;
  if (aVal === null) return 1;
  if (bVal === null) return -1;
  const diff = aVal - bVal;
  return direction === 'asc' ? diff : -diff;
}

export function ScoreboardView({
  client,
  accessToken,
  fallbackStats,
  onBack,
  onUnauthorized,
  onOpenLogin,
}: ScoreboardViewProps) {
  const supportsLeaderboard = typeof client.getLeaderboard === 'function';
  const [activeTab, setActiveTab] = useState<ScoreboardModeTab>(() =>
    supportsLeaderboard ? 'LEADERBOARD' : 'MY_LEDGER',
  );

  // My Ledger state
  const [myData, setMyData] = useState<ArenaScoreboardResponse | null>(null);
  const [myLoading, setMyLoading] = useState<boolean>(false);
  const [myError, setMyError] = useState<string | null>(null);
  const mySeqRef = useRef(0);
  const myDataRef = useRef<ArenaScoreboardResponse | null>(null);
  myDataRef.current = myData;

  // Global Leaderboard state
  const [lbData, setLbData] = useState<ArenaLeaderboardResponse | null>(null);
  const [lbLoading, setLbLoading] = useState<boolean>(false);
  const [lbError, setLbError] = useState<string | null>(null);
  const [sortKey, setSortKey] = useState<LeaderboardSortKey>('rank');
  const [sortDir, setSortDir] = useState<SortDirection>('asc');
  const lbSeqRef = useRef(0);
  const lbDataRef = useRef<ArenaLeaderboardResponse | null>(null);
  lbDataRef.current = lbData;

  // Drill-down player ledger state
  const [drillTarget, setDrillTarget] = useState<DrilldownTarget | null>(null);
  const [drillData, setDrillData] = useState<ArenaPlayerScoreboardResponse | null>(null);
  const [drillLoading, setDrillLoading] = useState<boolean>(false);
  const [drillError, setDrillError] = useState<string | null>(null);
  const drillSeqRef = useRef(0);
  const drillDataRef = useRef<ArenaPlayerScoreboardResponse | null>(null);
  drillDataRef.current = drillData;

  const [selectedSymbol, setSelectedSymbol] = useState<string>('ALL');
  const [symbolGroupFilter, setSymbolGroupFilter] = useState<'ALL' | 'A' | 'B' | 'C'>('ALL');
  const [symbolSearch, setSymbolSearch] = useState('');
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);

  const loadLeaderboard = useCallback(
    async (silent = false) => {
      if (typeof client.getLeaderboard !== 'function') {
        setLbLoading(false);
        return;
      }
      const seq = ++lbSeqRef.current;
      if (!silent && lbDataRef.current === null) {
        setLbLoading(true);
      } else if (!silent) {
        setLbLoading(true);
      }
      if (!silent) {
        setLbError(null);
      }
      try {
        const response = await client.getLeaderboard(accessToken);
        if (seq !== lbSeqRef.current) return;
        setLbData(response);
        setLastSyncedAt(new Date().toISOString());
        setLbError(null);
      } catch (err) {
        if (seq !== lbSeqRef.current) return;
        if (err instanceof ArenaApiError && err.status === 401 && accessToken) {
          onUnauthorized();
          return;
        }
        if (!silent || lbDataRef.current === null) {
          setLbError(err instanceof Error ? err.message : 'Failed to load leaderboard.');
        }
      } finally {
        if (!silent && seq === lbSeqRef.current) {
          setLbLoading(false);
        }
      }
    },
    [accessToken, client, onUnauthorized],
  );

  const loadMyScoreboard = useCallback(
    async (silent = false) => {
      if (!accessToken) {
        setMyData(null);
        setMyLoading(false);
        setMyError(null);
        return;
      }
      if (typeof client.getScoreboard !== 'function') {
        setMyLoading(false);
        return;
      }
      const seq = ++mySeqRef.current;
      if (!silent) {
        setMyLoading(true);
        setMyError(null);
      }
      try {
        const response = await client.getScoreboard(accessToken, 500);
        if (seq !== mySeqRef.current) return;
        setMyData(response);
        setLastSyncedAt(new Date().toISOString());
        setMyError(null);
      } catch (err) {
        if (seq !== mySeqRef.current) return;
        if (err instanceof ArenaApiError && err.status === 401) {
          onUnauthorized();
          return;
        }
        if (!silent || myDataRef.current === null) {
          setMyError(err instanceof Error ? err.message : 'Failed to load scoreboard.');
        }
      } finally {
        if (!silent && seq === mySeqRef.current) {
          setMyLoading(false);
        }
      }
    },
    [accessToken, client, onUnauthorized],
  );

  const loadDrillScoreboard = useCallback(
    async (targetUserId: string, silent = false) => {
      if (typeof client.getPlayerScoreboard !== 'function') {
        setDrillLoading(false);
        return;
      }
      const seq = ++drillSeqRef.current;
      if (!silent) {
        setDrillLoading(true);
        setDrillError(null);
      }
      try {
        const response = await client.getPlayerScoreboard(targetUserId, accessToken, 500);
        if (seq !== drillSeqRef.current) return;
        setDrillData(response);
        setLastSyncedAt(new Date().toISOString());
        setDrillError(null);
      } catch (err) {
        if (seq !== drillSeqRef.current) return;
        if (err instanceof ArenaApiError && err.status === 401 && accessToken) {
          onUnauthorized();
          return;
        }
        if (!silent || drillDataRef.current === null) {
          setDrillError(err instanceof Error ? err.message : 'Failed to load player ledger.');
        }
      } finally {
        if (!silent && seq === drillSeqRef.current) {
          setDrillLoading(false);
        }
      }
    },
    [accessToken, client, onUnauthorized],
  );

  // Active polling effect for LEADERBOARD view (when not drilled down)
  useEffect(() => {
    if (activeTab !== 'LEADERBOARD' || drillTarget !== null || !supportsLeaderboard) {
      return () => {
        lbSeqRef.current += 1;
      };
    }
    void loadLeaderboard(lbDataRef.current !== null);
    const timer = window.setInterval(() => {
      if (isPageHidden()) return;
      void loadLeaderboard(true);
    }, SCOREBOARD_REFRESH_INTERVAL_MS);
    const stopVisibility = listenForPageVisible(() => {
      void loadLeaderboard(true);
    });
    return () => {
      window.clearInterval(timer);
      stopVisibility();
      lbSeqRef.current += 1;
    };
  }, [activeTab, drillTarget, loadLeaderboard, supportsLeaderboard]);

  // Active polling effect for Drill-Down player view
  const drillUserId = drillTarget?.userId ?? null;
  useEffect(() => {
    if (activeTab !== 'LEADERBOARD' || !drillUserId) {
      return () => {
        drillSeqRef.current += 1;
      };
    }
    void loadDrillScoreboard(drillUserId, false);
    const timer = window.setInterval(() => {
      if (isPageHidden()) return;
      void loadDrillScoreboard(drillUserId, true);
    }, SCOREBOARD_REFRESH_INTERVAL_MS);
    const stopVisibility = listenForPageVisible(() => {
      void loadDrillScoreboard(drillUserId, true);
    });
    return () => {
      window.clearInterval(timer);
      stopVisibility();
      drillSeqRef.current += 1;
    };
  }, [activeTab, drillUserId, loadDrillScoreboard]);

  // Active polling effect for MY LEDGER view
  useEffect(() => {
    if (activeTab !== 'MY_LEDGER') {
      return () => {
        mySeqRef.current += 1;
      };
    }
    void loadMyScoreboard(false);
    if (!accessToken) {
      return () => {
        mySeqRef.current += 1;
      };
    }
    const timer = window.setInterval(() => {
      if (isPageHidden()) return;
      void loadMyScoreboard(true);
    }, SCOREBOARD_REFRESH_INTERVAL_MS);
    const stopVisibility = listenForPageVisible(() => {
      void loadMyScoreboard(true);
    });
    return () => {
      window.clearInterval(timer);
      stopVisibility();
      mySeqRef.current += 1;
    };
  }, [accessToken, activeTab, loadMyScoreboard]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        if (activeTab === 'LEADERBOARD' && drillTarget !== null) {
          setDrillTarget(null);
          setDrillData(null);
          setDrillError(null);
          setSelectedSymbol('ALL');
        } else {
          onBack();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [activeTab, drillTarget, onBack]);

  const handleSortClick = useCallback(
    (key: LeaderboardSortKey) => {
      if (sortKey === key) {
        setSortDir((prev) => (prev === 'asc' ? 'desc' : 'asc'));
      } else {
        setSortKey(key);
        setSortDir(defaultDirectionForSortKey(key));
      }
    },
    [sortKey],
  );

  const handleOpenDrilldown = useCallback((entry: ArenaLeaderboardEntry) => {
    setSelectedSymbol('ALL');
    setDrillData(null);
    setDrillError(null);
    setDrillTarget({
      userId: entry.user_id,
      username: entry.username,
      displayName: entry.display_name || entry.username,
      isSelf: entry.is_self,
      actorTags: entry.actor_tags,
      summary: entry,
    });
  }, []);

  const handleExitDrilldown = useCallback(() => {
    drillSeqRef.current += 1;
    setDrillTarget(null);
    setDrillData(null);
    setDrillError(null);
    setSelectedSymbol('ALL');
  }, []);

  const handleSwitchTab = useCallback((tab: ScoreboardModeTab) => {
    setSelectedSymbol('ALL');
    if (tab === 'LEADERBOARD') {
      drillSeqRef.current += 1;
      setDrillTarget(null);
      setDrillData(null);
      setDrillError(null);
    }
    setActiveTab(tab);
  }, []);

  const handleManualRefresh = useCallback(() => {
    if (activeTab === 'MY_LEDGER') {
      void loadMyScoreboard(false);
    } else if (drillTarget !== null) {
      void loadDrillScoreboard(drillTarget.userId, false);
    } else {
      void loadLeaderboard(false);
    }
  }, [activeTab, drillTarget, loadDrillScoreboard, loadLeaderboard, loadMyScoreboard]);

  const isLeaderboardList = activeTab === 'LEADERBOARD' && drillTarget === null;
  const isDrilldown = activeTab === 'LEADERBOARD' && drillTarget !== null;
  const isMyLedger = activeTab === 'MY_LEDGER';

  const currentLoading = isMyLedger ? myLoading : isDrilldown ? drillLoading : lbLoading;
  const currentError = isMyLedger ? myError : isDrilldown ? drillError : lbError;
  const refreshDisabled = currentLoading || (isMyLedger && !accessToken);

  const sortedEntries = useMemo<readonly ArenaLeaderboardEntry[]>(() => {
    const entries = lbData?.entries ?? [];
    if (entries.length <= 1 || (sortKey === 'rank' && sortDir === 'asc')) {
      return entries;
    }
    const copy = [...entries];
    copy.sort((a, b) => {
      let cmp = 0;
      switch (sortKey) {
        case 'rank':
          cmp = sortDir === 'asc' ? a.rank - b.rank : b.rank - a.rank;
          break;
        case 'equity':
          cmp =
            sortDir === 'asc'
              ? a.current_equity - b.current_equity
              : b.current_equity - a.current_equity;
          break;
        case 'pnl':
          cmp =
            sortDir === 'asc'
              ? a.cumulative_net_pnl - b.cumulative_net_pnl
              : b.cumulative_net_pnl - a.cumulative_net_pnl;
          break;
        case 'win_rate': {
          const aRate = a.total_rounds > 0 ? a.win_rate_pct : null;
          const bRate = b.total_rounds > 0 ? b.win_rate_pct : null;
          cmp = compareNullableMetric(aRate, bRate, sortDir);
          break;
        }
        case 'payoff': {
          const aPayoff =
            a.payoff_ratio !== null
              ? a.payoff_ratio
              : a.wins > 0 && a.losses === 0
                ? Number.POSITIVE_INFINITY
                : null;
          const bPayoff =
            b.payoff_ratio !== null
              ? b.payoff_ratio
              : b.wins > 0 && b.losses === 0
                ? Number.POSITIVE_INFINITY
                : null;
          cmp = compareNullableMetric(aPayoff, bPayoff, sortDir);
          break;
        }
        case 'pf': {
          const aPf =
            a.profit_factor !== null
              ? a.profit_factor
              : a.wins > 0 && a.losses === 0
                ? Number.POSITIVE_INFINITY
                : null;
          const bPf =
            b.profit_factor !== null
              ? b.profit_factor
              : b.wins > 0 && b.losses === 0
                ? Number.POSITIVE_INFINITY
                : null;
          cmp = compareNullableMetric(aPf, bPf, sortDir);
          break;
        }
        case 'max_dd': {
          const aDd = a.total_rounds > 0 ? a.max_dd_pct : null;
          const bDd = b.total_rounds > 0 ? b.max_dd_pct : null;
          cmp = compareNullableMetric(aDd, bDd, sortDir);
          break;
        }
        case 'rounds':
          cmp =
            sortDir === 'asc'
              ? a.total_rounds - b.total_rounds
              : b.total_rounds - a.total_rounds;
          break;
        case 'last_active': {
          const aTs = a.last_settled_at ? Date.parse(a.last_settled_at) : null;
          const bTs = b.last_settled_at ? Date.parse(b.last_settled_at) : null;
          cmp = compareNullableMetric(
            aTs !== null && !Number.isNaN(aTs) ? aTs : null,
            bTs !== null && !Number.isNaN(bTs) ? bTs : null,
            sortDir,
          );
          break;
        }
      }
      return cmp !== 0 ? cmp : a.rank - b.rank;
    });
    return copy;
  }, [lbData?.entries, sortDir, sortKey]);

  const lbSummary = useMemo(() => {
    const entries = lbData?.entries ?? [];
    const settledCount = entries.filter((item) => item.total_rounds > 0).length;
    const liveCount = entries.filter((item) => item.active_arenas > 0).length;
    const totalRounds = entries.reduce((acc, item) => acc + item.total_rounds, 0);
    const totalLiveArenas = entries.reduce((acc, item) => acc + item.active_arenas, 0);
    const leader = entries[0] ?? null;
    return {
      totalPlayers: lbData?.total_players ?? entries.length,
      settledCount,
      liveCount,
      totalRounds,
      totalLiveArenas,
      leader,
    };
  }, [lbData]);

  // Active ledger source (used in MY_LEDGER and DRILLDOWN views)
  const activeLedgerData: ArenaScoreboardResponse | null = isDrilldown ? drillData : myData;
  const useSelfFallback = isMyLedger && myData === null;

  const startingBankroll =
    activeLedgerData?.starting_bankroll_usdt ?? drillTarget?.summary?.initial_capital ?? 100;
  const cumulativePnl =
    activeLedgerData?.cumulative_pnl_usdt ??
    (isDrilldown
      ? drillTarget?.summary?.cumulative_net_pnl ?? 0
      : useSelfFallback
        ? fallbackStats?.cumulative_pnl ?? 0
        : 0);
  const accountEquity =
    activeLedgerData?.account_equity_usdt ?? startingBankroll + cumulativePnl;
  const roiPct =
    activeLedgerData?.roi_pct ??
    (startingBankroll > 0 ? (cumulativePnl / startingBankroll) * 100 : 0);
  const roundsPlayed =
    activeLedgerData?.rounds_played ??
    (isDrilldown
      ? drillTarget?.summary?.total_rounds ?? 0
      : useSelfFallback
        ? fallbackStats?.rounds_played ?? 0
        : 0);
  const wins =
    activeLedgerData?.wins ??
    (isDrilldown
      ? drillTarget?.summary?.wins ?? 0
      : useSelfFallback
        ? fallbackStats?.wins ?? 0
        : 0);
  const losses =
    activeLedgerData?.losses ??
    (isDrilldown
      ? drillTarget?.summary?.losses ?? 0
      : useSelfFallback
        ? fallbackStats?.losses ?? 0
        : 0);
  const winStreak =
    activeLedgerData?.win_streak ??
    (useSelfFallback ? fallbackStats?.win_streak ?? 0 : 0);
  const winRatePct =
    activeLedgerData?.win_rate_pct ?? (roundsPlayed > 0 ? (wins / roundsPlayed) * 100 : 0);

  const ledgerPayoff =
    activeLedgerData?.payoff_ratio !== undefined
      ? activeLedgerData.payoff_ratio
      : drillTarget?.summary?.payoff_ratio ?? null;
  const ledgerPf =
    activeLedgerData?.profit_factor !== undefined
      ? activeLedgerData.profit_factor
      : drillTarget?.summary?.profit_factor ?? null;
  const ledgerMaxDd =
    activeLedgerData?.max_dd_pct !== undefined
      ? activeLedgerData.max_dd_pct
      : drillTarget?.summary?.max_dd_pct ?? 0;

  const rawArenas = useMemo(() => activeLedgerData?.arenas ?? [], [activeLedgerData]);
  const tradeHistory = useMemo(
    () => activeLedgerData?.trade_history ?? [],
    [activeLedgerData],
  );

  const arenaRows = useMemo<readonly NormalizedArenaRow[]>(() => {
    const bySymbol = new Map<string, ArenaScoreboardSymbolRow>();
    for (const row of rawArenas) {
      bySymbol.set(row.symbol.trim().toUpperCase(), row);
    }
    const rows: NormalizedArenaRow[] = ARENA_ROSTER.map((item) => {
      const match = bySymbol.get(item.symbol);
      bySymbol.delete(item.symbol);
      return normalizeArenaRow(item.symbol, item.feeGroup, match);
    });
    for (const [extraSym, extraRow] of bySymbol.entries()) {
      rows.push(normalizeArenaRow(extraSym, resolveFeeGroupFallback(extraSym), extraRow));
    }
    return rows;
  }, [rawArenas]);

  const visibleArenaRows = useMemo<readonly NormalizedArenaRow[]>(() => {
    const query = symbolSearch.trim().toUpperCase();
    return arenaRows.filter((row) => {
      if (symbolGroupFilter !== 'ALL' && row.feeGroup !== symbolGroupFilter) return false;
      if (!query) return true;
      return row.symbol.toUpperCase().includes(query);
    });
  }, [arenaRows, symbolGroupFilter, symbolSearch]);

  const activeArenaCount = useMemo(
    () => visibleArenaRows.filter((row) => row.rounds > 0).length,
    [visibleArenaRows],
  );
  const goArenaCount = useMemo(
    () => visibleArenaRows.filter((row) => row.status === 'GO').length,
    [visibleArenaRows],
  );

  const filterSymbols = useMemo(() => {
    const query = symbolSearch.trim().toUpperCase();
    const matchesFilter = (symbol: string): boolean => {
      const row = arenaRows.find((item) => item.symbol === symbol);
      if (symbolGroupFilter !== 'ALL' && row?.feeGroup !== symbolGroupFilter) return false;
      if (!query) return true;
      return symbol.toUpperCase().includes(query);
    };
    const ordered: string[] = visibleArenaRows.map((row) => row.symbol);
    for (const row of tradeHistory) {
      if (!ordered.includes(row.symbol) && matchesFilter(row.symbol)) {
        ordered.push(row.symbol);
      }
    }
    return ordered;
  }, [arenaRows, symbolGroupFilter, symbolSearch, tradeHistory, visibleArenaRows]);

  useEffect(() => {
    if (selectedSymbol !== 'ALL' && !filterSymbols.includes(selectedSymbol)) {
      setSelectedSymbol('ALL');
    }
  }, [filterSymbols, selectedSymbol]);

  const filteredTrades = useMemo(() => {
    if (selectedSymbol === 'ALL') return tradeHistory;
    return tradeHistory.filter((item) => item.symbol === selectedSymbol);
  }, [selectedSymbol, tradeHistory]);

  const drillDisplayName =
    drillData?.display_name || drillTarget?.displayName || drillTarget?.username || '';
  const drillUsername = drillData?.username || drillTarget?.username || '';
  const drillIsSelf = drillData?.is_self ?? drillTarget?.isSelf ?? false;
  const drillAiTags = useMemo(
    () => extractAiTags(drillData?.actor_tags ?? drillTarget?.actorTags),
    [drillData?.actor_tags, drillTarget?.actorTags],
  );

  const renderSortHeader = (label: string, key: LeaderboardSortKey) => {
    const isActive = sortKey === key;
    const glyph = isActive ? (sortDir === 'asc' ? '▴' : '▾') : '·';
    return (
      <button
        type="button"
        className={`sb-sort-btn${isActive ? ' is-active' : ''}`}
        data-testid={`leaderboard-sort-${key}`}
        onClick={() => handleSortClick(key)}
      >
        <span>{label}</span>
        <span className="sb-sort-glyph" aria-hidden="true">
          {glyph}
        </span>
      </button>
    );
  };

  const subtitleText = isLeaderboardList
    ? 'GLOBAL MULTI-PLAYER STANDINGS · UNIFIED $100 BASELINE · LIVE EXECUTION TELEMETRY'
    : isDrilldown
      ? `PLAYER LEDGER INSPECTOR · ${drillDisplayName.toUpperCase()} · READ-ONLY 72-ARENA ATTRIBUTION`
      : 'UNIFIED ACCOUNT LEDGER · 72-ARENA LIVE ADMISSION · TRADE ATTRIBUTION';

  return (
    <section className="sb-page" data-testid="arena-scoreboard-view" aria-label="Arena Scoreboard">
      <header className="sb-header">
        <div className="sb-header-left">
          <button
            type="button"
            className="sb-btn sb-btn-back"
            data-testid="scoreboard-back-btn"
            onClick={onBack}
          >
            <span aria-hidden="true">←</span>
            <span>BACK TO ARENA</span>
          </button>
          <div className="sb-title-block">
            <h1>SCOREBOARD</h1>
            <p>{subtitleText}</p>
          </div>
        </div>

        <div className="sb-header-right">
          {supportsLeaderboard && (
            <div
              className="sb-mode-tabs"
              role="tablist"
              aria-label="Scoreboard Mode"
              data-testid="scoreboard-mode-tabs"
            >
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'LEADERBOARD'}
                className={`sb-mode-tab${activeTab === 'LEADERBOARD' ? ' is-active' : ''}`}
                data-testid="scoreboard-tab-leaderboard"
                onClick={() => handleSwitchTab('LEADERBOARD')}
              >
                <span>LEADERBOARD</span>
                {lbData && (
                  <span className="sb-mode-tab-count">[{lbData.total_players}]</span>
                )}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={activeTab === 'MY_LEDGER'}
                className={`sb-mode-tab${activeTab === 'MY_LEDGER' ? ' is-active' : ''}`}
                data-testid="scoreboard-tab-my-ledger"
                onClick={() => handleSwitchTab('MY_LEDGER')}
              >
                <span>MY LEDGER</span>
              </button>
            </div>
          )}

          {lastSyncedAt && (
            <span className="sb-sync-stamp" title={lastSyncedAt}>
              AUTO 10S · SYNCED {fmtCompactTimestamp(lastSyncedAt)}
            </span>
          )}
          <button
            type="button"
            className="sb-btn"
            data-testid="scoreboard-refresh-btn"
            disabled={refreshDisabled}
            onClick={handleManualRefresh}
          >
            {currentLoading ? 'REFRESHING...' : 'REFRESH'}
          </button>
        </div>
      </header>

      <div className="sb-scroll">
        {isMyLedger && !accessToken && (
          <div className="sb-notice" data-testid="scoreboard-guest-notice">
            <span>Sign in to sync persistent arena scoreboard and trade attribution history.</span>
            {onOpenLogin && (
              <button type="button" className="sb-btn sb-btn-primary" onClick={onOpenLogin}>
                LOGIN
              </button>
            )}
          </div>
        )}

        {currentError && (
          <div className="sb-notice is-error" role="alert">
            <span>{currentError}</span>
            <button type="button" className="sb-btn" onClick={handleManualRefresh}>
              RETRY
            </button>
          </div>
        )}

        {isLeaderboardList ? (
          <>
            <section
              className="sb-kpi-strip sb-kpi-strip-4"
              data-testid="leaderboard-kpi-strip"
              aria-label="Leaderboard Summary"
            >
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">REGISTERED PLAYERS</span>
                <strong className="sb-kpi-value">{lbSummary.totalPlayers}</strong>
                <small className="sb-kpi-sub">
                  {lbSummary.settledCount} SETTLED · {lbSummary.liveCount} ACTIVE
                </small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">LEADING EQUITY</span>
                <strong className="sb-kpi-value">
                  {lbSummary.leader ? fmtUsd(lbSummary.leader.current_equity) : '$100.00'}
                </strong>
                <small className="sb-kpi-sub">
                  {lbSummary.leader
                    ? `${lbSummary.leader.display_name || lbSummary.leader.username} (${fmtSignedPct(lbSummary.leader.roi_pct, 2)})`
                    : 'AWAITING SESSIONS'}
                </small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">SETTLED ROUNDS</span>
                <strong className="sb-kpi-value">{lbSummary.totalRounds}</strong>
                <small className="sb-kpi-sub">
                  {lbSummary.totalLiveArenas} ARENA STREAMS ONLINE
                </small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">BASELINE CAPITAL</span>
                <strong className="sb-kpi-value">
                  {fmtUsd(lbSummary.leader?.initial_capital ?? 100)}
                </strong>
                <small className="sb-kpi-sub">UNIFIED 72-SYMBOL LEDGER</small>
              </div>
            </section>

            <section className="sb-panel" data-testid="scoreboard-leaderboard-panel">
              <div className="sb-panel-head">
                <div>
                  <h2>GLOBAL LEADERBOARD</h2>
                  <span>Click any player row to inspect 72-arena breakdown &amp; settled fills</span>
                </div>
                <div className="sb-head-chips">
                  <span className="sb-chip">{lbSummary.totalPlayers} PLAYERS</span>
                  <span className={`sb-chip${lbSummary.liveCount > 0 ? ' is-accent' : ''}`}>
                    {lbSummary.liveCount} ONLINE
                  </span>
                </div>
              </div>

              {sortedEntries.length === 0 ? (
                <div className="sb-empty">
                  {lbLoading ? 'Loading global leaderboard...' : 'No registered players found.'}
                </div>
              ) : (
                <div className="sb-table-wrap">
                  <table className="sb-table" data-testid="scoreboard-leaderboard-table">
                    <thead>
                      <tr>
                        <th>{renderSortHeader('RANK', 'rank')}</th>
                        <th>PLAYER</th>
                        <th className="is-num">{renderSortHeader('EQUITY', 'equity')}</th>
                        <th className="is-num">{renderSortHeader('NET PnL & ROI', 'pnl')}</th>
                        <th className="is-num">{renderSortHeader('WIN RATE', 'win_rate')}</th>
                        <th className="is-num">{renderSortHeader('PAYOFF R:R', 'payoff')}</th>
                        <th className="is-num">{renderSortHeader('PF', 'pf')}</th>
                        <th className="is-num">{renderSortHeader('MAX DD', 'max_dd')}</th>
                        <th className="is-num">{renderSortHeader('ROUNDS', 'rounds')}</th>
                        <th className="is-right">
                          {renderSortHeader('LAST ACTIVE', 'last_active')}
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {sortedEntries.map((entry) => {
                        const primaryName = entry.display_name || entry.username;
                        const hasDistinctHandle =
                          primaryName.trim().toLowerCase() !==
                          entry.username.trim().toLowerCase();
                        const aiTags = extractAiTags(entry.actor_tags);
                        const isZeroRounds = entry.total_rounds === 0;

                        return (
                          <tr
                            key={entry.user_id}
                            data-testid={`leaderboard-row-${entry.username}`}
                            className={`sb-clickable-row sb-lb-row${entry.is_self ? ' is-self' : ''}${isZeroRounds && entry.active_arenas === 0 ? ' is-idle' : ''}`}
                            onClick={() => handleOpenDrilldown(entry)}
                            title={`Inspect ${primaryName} 72-arena ledger & trade history`}
                          >
                            <td className={`sb-rank-cell${entry.rank === 1 ? ' is-top' : ''}`}>
                              #{String(entry.rank).padStart(2, '0')}
                            </td>
                            <td>
                              <div className="sb-player-cell">
                                <div className="sb-player-main">
                                  <strong className="sb-sym">{primaryName}</strong>
                                  {entry.is_self && (
                                    <span
                                      className="sb-you-badge"
                                      data-testid={`leaderboard-you-${entry.username}`}
                                    >
                                      YOU
                                    </span>
                                  )}
                                  {aiTags.map((tag, idx) => {
                                    const label =
                                      tag.toUpperCase() === primaryName.toUpperCase()
                                        ? 'AI'
                                        : tag;
                                    return (
                                      <span
                                        key={tag}
                                        className={`sb-ai-badge${idx > 0 ? ' is-secondary' : ''}`}
                                        data-ai-tag={tag}
                                        data-testid={
                                          idx === 0
                                            ? `leaderboard-ai-${entry.username}`
                                            : undefined
                                        }
                                      >
                                        {label}
                                      </span>
                                    );
                                  })}
                                </div>
                                <span className="sb-player-sub">
                                  {entry.active_arenas > 0 && (
                                    <span className="sb-live-dot" aria-hidden="true" />
                                  )}
                                  {hasDistinctHandle ? `@${entry.username} · ` : ''}
                                  {entry.active_arenas}/72 ARENAS
                                </span>
                              </div>
                            </td>
                            <td className="is-num sb-mono sb-strong">
                              {fmtUsd(entry.current_equity)}
                            </td>
                            <td
                              className={`is-num sb-mono ${
                                isZeroRounds ? 'is-flat' : pnlTone(entry.cumulative_net_pnl)
                              }`}
                            >
                              <div className="sb-strong">
                                {fmtSignedUsd(entry.cumulative_net_pnl)}
                              </div>
                              <small className="sb-sub-bp">
                                {fmtSignedPct(entry.roi_pct, 2)}
                              </small>
                            </td>
                            <td className="is-num sb-mono">
                              {isZeroRounds ? (
                                <span className="sb-muted">--</span>
                              ) : (
                                <>
                                  <div>{entry.win_rate_pct.toFixed(1)}%</div>
                                  <small className="sb-sub-wl">
                                    {entry.wins}W / {entry.losses}L
                                  </small>
                                </>
                              )}
                            </td>
                            <td className="is-num sb-mono">
                              {isZeroRounds ? (
                                <span className="sb-muted">--</span>
                              ) : (
                                fmtRatio(entry.payoff_ratio, entry.wins, entry.losses, 'x')
                              )}
                            </td>
                            <td
                              className={`is-num sb-mono ${
                                isZeroRounds
                                  ? 'sb-muted'
                                  : pfTone(entry.profit_factor, entry.wins, entry.losses)
                              }`}
                            >
                              {isZeroRounds
                                ? '--'
                                : fmtRatio(entry.profit_factor, entry.wins, entry.losses)}
                            </td>
                            <td
                              className={`is-num sb-mono ${
                                isZeroRounds
                                  ? 'sb-muted'
                                  : entry.max_dd_pct > 0
                                    ? 'is-neg'
                                    : 'is-flat'
                              }`}
                            >
                              {isZeroRounds
                                ? '--'
                                : entry.max_dd_pct > 0
                                  ? `-${Math.abs(entry.max_dd_pct).toFixed(2)}%`
                                  : '0.00%'}
                            </td>
                            <td className="is-num sb-mono">
                              <div>{entry.total_rounds}</div>
                              <small className="sb-sub-bp">
                                {isZeroRounds
                                  ? '0 SETTLED'
                                  : `EV ${fmtSignedUsd(entry.net_ev_usd)}`}
                              </small>
                            </td>
                            <td className="is-right sb-mono sb-muted">
                              {entry.last_settled_at
                                ? fmtCompactTimestamp(entry.last_settled_at)
                                : entry.active_arenas > 0
                                  ? 'LIVE · 0 SETTLED'
                                  : 'NEW · 0 ROUNDS'}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        ) : (
          <>
            {isDrilldown && drillTarget && (
              <div className="sb-drill-bar" data-testid="leaderboard-drilldown-bar">
                <div className="sb-drill-left">
                  <button
                    type="button"
                    className="sb-btn"
                    data-testid="drilldown-back-btn"
                    onClick={handleExitDrilldown}
                  >
                    <span aria-hidden="true">←</span>
                    <span>BACK TO LEADERBOARD</span>
                  </button>
                  <div className="sb-drill-identity">
                    <span className="sb-drill-label">PLAYER</span>
                    <strong className="sb-drill-name">{drillDisplayName}</strong>
                    {drillDisplayName.toLowerCase() !== drillUsername.toLowerCase() && (
                      <span className="sb-drill-handle">@{drillUsername}</span>
                    )}
                    {drillIsSelf && <span className="sb-you-badge">YOU</span>}
                    {drillAiTags.map((tag, idx) => {
                      const label =
                        tag.toUpperCase() === drillDisplayName.toUpperCase() ? 'AI' : tag;
                      return (
                        <span
                          key={tag}
                          className={`sb-ai-badge${idx > 0 ? ' is-secondary' : ''}`}
                          data-ai-tag={tag}
                        >
                          {label}
                        </span>
                      );
                    })}
                  </div>
                </div>
                <div className="sb-drill-metrics">
                  <span className="sb-chip">
                    R:R {roundsPlayed > 0 ? fmtRatio(ledgerPayoff, wins, losses, 'x') : '--'}
                  </span>
                  <span className="sb-chip">
                    PF {roundsPlayed > 0 ? fmtRatio(ledgerPf, wins, losses) : '--'}
                  </span>
                  <span className="sb-chip">
                    MAX DD{' '}
                    {roundsPlayed > 0
                      ? ledgerMaxDd > 0
                        ? `-${Math.abs(ledgerMaxDd).toFixed(2)}%`
                        : '0.00%'
                      : '--'}
                  </span>
                  <span className="sb-chip">READ-ONLY</span>
                </div>
              </div>
            )}

            {/* 1. Top Account Overview KPI Strip */}
            <section
              className="sb-kpi-strip"
              data-testid="scoreboard-kpi-strip"
              aria-label="Account Overview"
            >
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">INITIAL CAPITAL</span>
                <strong className="sb-kpi-value">{fmtUsd(startingBankroll)}</strong>
                <small className="sb-kpi-sub">USDT BASELINE</small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">CURRENT EQUITY</span>
                <strong className="sb-kpi-value">{fmtUsd(accountEquity)}</strong>
                <small className="sb-kpi-sub">{fmtUsd(startingBankroll)} + NET PnL</small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">CUMULATIVE NET PnL</span>
                <strong className={`sb-kpi-value ${pnlTone(cumulativePnl)}`}>
                  {fmtSignedUsd(cumulativePnl)}
                </strong>
                <small className="sb-kpi-sub">NET OF ALL FEES</small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">ROI %</span>
                <strong className={`sb-kpi-value ${pnlTone(roiPct)}`}>
                  {fmtSignedPct(roiPct, 2)}
                </strong>
                <small className="sb-kpi-sub">
                  RETURN ON ${startingBankroll.toLocaleString('en-US')}
                </small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">WIN RATE</span>
                <strong className="sb-kpi-value">{winRatePct.toFixed(1)}%</strong>
                <small className="sb-kpi-sub">
                  {wins}W / {losses}L · STREAK {winStreak}
                </small>
              </div>
              <div className="sb-kpi-cell">
                <span className="sb-kpi-label">TOTAL ROUNDS</span>
                <strong className="sb-kpi-value">{roundsPlayed}</strong>
                <small className="sb-kpi-sub">
                  {roundsPlayed > 0 && (ledgerPf !== null || ledgerPayoff !== null)
                    ? `PF ${fmtRatio(ledgerPf, wins, losses)} · R:R ${fmtRatio(ledgerPayoff, wins, losses, 'x')}`
                    : 'SETTLED SESSIONS'}
                </small>
              </div>
            </section>

            {/* 2. Unified 10-Symbol Per-Arena Breakdown + 4-Gate GO/NO-GO Admission */}
            <section className="sb-panel" data-testid="scoreboard-arenas-panel">
              <div className="sb-panel-head">
                <div>
                  <h2>PER-ARENA BREAKDOWN</h2>
                  <span>
                    Unified 72-arena ledger &amp; 4-gate live admission (Rounds ≥ 200 · Days ≥ 3 · Net EV &gt; 0 · 95% P05 &gt; 0)
                  </span>
                </div>
                <div className="sb-head-chips">
                  <div
                    className="sb-group-tabs"
                    role="group"
                    aria-label="Arena Fee Group Filter"
                  >
                    {(['ALL', 'A', 'B', 'C'] as const).map((group) => (
                      <button
                        key={group}
                        type="button"
                        className={`sb-group-btn${
                          symbolGroupFilter === group ? ' is-active' : ''
                        }`}
                        data-testid={`scoreboard-group-${group}`}
                        aria-pressed={symbolGroupFilter === group}
                        onClick={() => setSymbolGroupFilter(group)}
                      >
                        {group === 'ALL' ? 'ALL' : `GRP ${group}`}
                      </button>
                    ))}
                  </div>
                  <input
                    type="search"
                    className="sb-search-input"
                    data-testid="scoreboard-symbol-search"
                    aria-label="Search Arena Symbol"
                    placeholder="SEARCH SYMBOL..."
                    value={symbolSearch}
                    onChange={(event) => setSymbolSearch(event.target.value)}
                  />
                  <span className="sb-chip" data-testid="scoreboard-visible-count">
                    {visibleArenaRows.length} SHOWN
                  </span>
                  <span className="sb-chip">
                    {activeArenaCount} / {visibleArenaRows.length} ACTIVE
                  </span>
                  <span
                    className={`sb-chip${goArenaCount > 0 ? ' is-accent' : ''}`}
                    data-testid="scoreboard-go-summary"
                  >
                    {goArenaCount} / {visibleArenaRows.length} GO
                  </span>
                </div>
              </div>

              <div className="sb-table-wrap">
                <table className="sb-table" data-testid="scoreboard-arenas-table">
                  <thead>
                    <tr>
                      <th>SYMBOL</th>
                      <th>FEE GRP</th>
                      <th className="is-num">ROUNDS / 200</th>
                      <th className="is-num">DAYS / 3</th>
                      <th className="is-num">WIN RATE</th>
                      <th className="is-num">NET EV</th>
                      <th className="is-num">95% P05</th>
                      <th className="is-num">MAX DD</th>
                      <th className="is-num">NET PnL</th>
                      <th className="is-right">ADMISSION</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleArenaRows.map((row) => {
                      const isFiltered = selectedSymbol === row.symbol;
                      const isIdle = row.rounds === 0;
                      const isGo = row.status === 'GO';
                      const samplePct = Math.max(
                        0,
                        Math.min(100, (row.rounds / row.targetSamples) * 100),
                      );
                      const rowTitle = row.gatesSummary
                        ? `${row.gatesSummary} · Click to filter Trade History`
                        : 'Click to filter Trade History by symbol';

                      return (
                        <tr
                          key={row.symbol}
                          data-testid={`arena-row-${row.symbol}`}
                          className={`sb-clickable-row${isIdle ? ' is-idle' : ''}${isFiltered ? ' is-selected' : ''}`}
                          onClick={() =>
                            setSelectedSymbol((prev) => (prev === row.symbol ? 'ALL' : row.symbol))
                          }
                          title={rowTitle}
                        >
                          <td>
                            <strong className="sb-sym">{row.symbol}</strong>
                          </td>
                          <td>
                            <span className="sb-fee-tag">GRP {row.feeGroup}</span>
                          </td>
                          <td className="is-num">
                            <div className="sb-progress-cell">
                              <span>
                                {row.rounds} <em className="sb-muted">/ {row.targetSamples}</em>
                              </span>
                              <div className="sb-progress-track" aria-hidden="true">
                                <div
                                  className={`sb-progress-fill${
                                    row.rounds >= row.targetSamples ? ' is-complete' : ''
                                  }`}
                                  style={{ width: `${samplePct}%` }}
                                />
                              </div>
                            </div>
                          </td>
                          <td className="is-num sb-mono">
                            <span
                              className={row.tradingDays >= row.targetTradingDays ? 'is-pos' : ''}
                            >
                              {fmtDays(row.tradingDays)}
                            </span>{' '}
                            <span className="sb-muted">/ {row.targetTradingDays}</span>
                          </td>
                          <td className="is-num sb-mono">
                            {isIdle ? (
                              <span className="sb-muted">--</span>
                            ) : (
                              <div>
                                <div>{row.winRatePct.toFixed(1)}%</div>
                                <small className="sb-sub-wl">
                                  {row.wins}W / {row.losses}L
                                </small>
                              </div>
                            )}
                          </td>
                          <td
                            className={`is-num sb-mono ${
                              isIdle ? 'sb-muted' : pnlTone(row.netEvUsdt)
                            }`}
                          >
                            {isIdle ? (
                              '--'
                            ) : (
                              <>
                                <div>{fmtSignedUsd(row.netEvUsdt)}</div>
                                <small className="sb-sub-bp">
                                  {row.netEvBp >= 0 ? '+' : ''}
                                  {row.netEvBp.toFixed(2)} bp
                                </small>
                              </>
                            )}
                          </td>
                          <td
                            className={`is-num sb-mono ${
                              row.bootstrapP05Usdt !== null
                                ? pnlTone(row.bootstrapP05Usdt)
                                : 'sb-muted'
                            }`}
                          >
                            {row.bootstrapP05Usdt !== null
                              ? fmtSignedUsd(row.bootstrapP05Usdt)
                              : '--'}
                          </td>
                          <td
                            className={`is-num sb-mono ${
                              isIdle ? 'sb-muted' : row.maxDrawdownPct > 0 ? 'is-neg' : 'is-flat'
                            }`}
                          >
                            {isIdle
                              ? '--'
                              : row.maxDrawdownPct > 0
                                ? `-${Math.abs(row.maxDrawdownPct).toFixed(2)}%`
                                : '0.00%'}
                          </td>
                          <td
                            className={`is-num sb-strong ${
                              isIdle ? 'sb-muted' : pnlTone(row.netPnlUsdt)
                            }`}
                          >
                            {fmtSignedUsd(row.netPnlUsdt)}
                          </td>
                          <td className="is-right">
                            <span
                              className={`sb-status-badge ${isGo ? 'is-go' : 'is-nogo'}`}
                              data-status={row.status}
                            >
                              {row.status}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                    {visibleArenaRows.length === 0 && (
                      <tr>
                        <td colSpan={10} className="sb-empty-row">
                          NO ARENA SYMBOLS MATCH FILTER
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>

            {/* 3. Trade History */}
            <section className="sb-panel" data-testid="scoreboard-history-panel">
              <div className="sb-panel-head">
                <div>
                  <h2>TRADE HISTORY</h2>
                  <span>Recent settled rounds (up to 500 persisted sessions)</span>
                </div>
                <div className="sb-filter-bar">
                  {selectedSymbol !== 'ALL' && (
                    <button
                      type="button"
                      className="sb-btn sb-btn-compact"
                      onClick={() => setSelectedSymbol('ALL')}
                    >
                      CLEAR ({selectedSymbol})
                    </button>
                  )}
                  <label className="sb-filter-label" htmlFor="sb-symbol-filter">
                    FILTER
                  </label>
                  <select
                    id="sb-symbol-filter"
                    className="sb-select"
                    data-testid="scoreboard-symbol-filter"
                    value={selectedSymbol}
                    onChange={(e) => setSelectedSymbol(e.target.value)}
                  >
                    <option value="ALL">ALL SYMBOLS ({tradeHistory.length})</option>
                    {filterSymbols.map((sym) => (
                      <option key={sym} value={sym}>
                        {sym}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {filteredTrades.length === 0 ? (
                <div className="sb-empty">
                  {tradeHistory.length === 0
                    ? 'No settled trade history yet.'
                    : `No settled rounds matching ${selectedSymbol}.`}
                </div>
              ) : (
                <div className="sb-table-wrap sb-history-wrap">
                  <table className="sb-table" data-testid="scoreboard-history-table">
                    <thead>
                      <tr>
                        <th>RND</th>
                        <th>SETTLED AT</th>
                        <th>SYMBOL</th>
                        <th>SIDE / RESULT</th>
                        <th>END REASON</th>
                        <th className="is-num">HOLD</th>
                        <th className="is-num">MFE / MAE</th>
                        <th className="is-num">NET PnL</th>
                        <th>ACTOR</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredTrades.map((row, index) => {
                        const isWin =
                          row.outcome !== undefined
                            ? row.outcome === 'WIN'
                            : row.net_pnl_usdt >= 0;
                        const outcomeLabel = row.outcome ?? (isWin ? 'WIN' : 'LOSS');
                        const sideUpper = (row.direction || 'FLAT').toUpperCase();
                        return (
                          <tr key={`${row.round_number}-${row.settled_at}-${index}`}>
                            <td className="sb-mono">#{String(row.round_number).padStart(2, '0')}</td>
                            <td className="sb-mono sb-muted" title={row.settled_at}>
                              {fmtCompactTimestamp(row.settled_at)}
                            </td>
                            <td>
                              <strong className="sb-sym">{row.symbol}</strong>
                            </td>
                            <td>
                              <span className="sb-dir-cell">
                                <span
                                  className={`sb-side-tag ${
                                    sideUpper === 'LONG'
                                      ? 'is-long'
                                      : sideUpper === 'SHORT'
                                        ? 'is-short'
                                        : ''
                                  }`}
                                >
                                  {sideUpper}
                                </span>
                                <span className={`sb-outcome-dot ${isWin ? 'is-pos' : 'is-neg'}`}>
                                  {outcomeLabel}
                                </span>
                              </span>
                            </td>
                            <td className="sb-mono">{row.end_reason}</td>
                            <td className="is-num sb-mono">{row.hold_seconds.toFixed(1)}s</td>
                            <td className="is-num sb-mono">
                              <span className="is-pos">{fmtSignedPct(row.mfe_pct, 1)}</span>
                              <span className="sb-muted"> / </span>
                              <span className="is-neg">{fmtSignedPct(row.mae_pct, 1)}</span>
                            </td>
                            <td className={`is-num sb-strong ${pnlTone(row.net_pnl_usdt)}`}>
                              {fmtSignedUsd(row.net_pnl_usdt)}
                            </td>
                            <td>
                              <span className="sb-actor-pill">{row.actor || 'HUMAN'}</span>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}
      </div>
    </section>
  );
}
