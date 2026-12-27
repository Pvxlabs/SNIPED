import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  ArenaApiClient,
  ArenaApiError,
  type ArenaPlayerStats,
  type ArenaScoreboardResponse,
  type ArenaScoreboardSymbolRow,
} from '../api/arena-client.ts';

export interface ScoreboardViewProps {
  readonly client: ArenaApiClient;
  readonly accessToken: string | null;
  readonly fallbackStats: ArenaPlayerStats | null;
  readonly onBack: () => void;
  readonly onUnauthorized: () => void;
  readonly onOpenLogin?: () => void;
}

const SCOREBOARD_REFRESH_INTERVAL_MS = 10_000;

const ARENA_ROSTER: readonly { readonly symbol: string; readonly feeGroup: string }[] = [
  { symbol: 'BTC-USDT', feeGroup: 'A' },
  { symbol: 'ETH-USDT', feeGroup: 'A' },
  { symbol: 'SOL-USDT', feeGroup: 'A' },
  { symbol: 'SUI-USDT', feeGroup: 'B' },
  { symbol: 'HYPE-USDT', feeGroup: 'B' },
  { symbol: 'ZEC-USDT', feeGroup: 'B' },
  { symbol: 'NVDA-USDT', feeGroup: 'C' },
  { symbol: 'TSLA-USDT', feeGroup: 'C' },
  { symbol: 'MSTR-USDT', feeGroup: 'C' },
  { symbol: 'MU-USDT', feeGroup: 'C' },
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
  if (found) return found.feeGroup;
  if (['NVDA-USDT', 'TSLA-USDT', 'MSTR-USDT', 'MU-USDT'].includes(symbol)) return 'C';
  if (['BTC-USDT', 'ETH-USDT', 'SOL-USDT'].includes(symbol)) return 'A';
  return 'B';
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
  const netEvUsdt = raw?.net_ev_usdt ?? raw?.avg_pnl_usdt ?? (rounds > 0 ? netPnlUsdt / rounds : 0);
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

export function ScoreboardView({
  client,
  accessToken,
  fallbackStats,
  onBack,
  onUnauthorized,
  onOpenLogin,
}: ScoreboardViewProps) {
  const [data, setData] = useState<ArenaScoreboardResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedSymbol, setSelectedSymbol] = useState<string>('ALL');
  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);
  const reqSeqRef = useRef(0);
  const dataRef = useRef<ArenaScoreboardResponse | null>(null);
  dataRef.current = data;

  const loadScoreboard = useCallback(
    async (silent = false) => {
      if (!accessToken) {
        setData(null);
        setLoading(false);
        setErrorMsg(null);
        return;
      }
      if (typeof client.getScoreboard !== 'function') {
        setLoading(false);
        return;
      }
      const seq = ++reqSeqRef.current;
      if (!silent) {
        setLoading(true);
        setErrorMsg(null);
      }
      try {
        const response = await client.getScoreboard(accessToken, 500);
        if (seq !== reqSeqRef.current) return;
        setData(response);
        setLastSyncedAt(new Date().toISOString());
        setErrorMsg(null);
      } catch (err) {
        if (seq !== reqSeqRef.current) return;
        if (err instanceof ArenaApiError && err.status === 401) {
          onUnauthorized();
          return;
        }
        if (!silent || dataRef.current === null) {
          setErrorMsg(err instanceof Error ? err.message : 'Failed to load scoreboard.');
        }
      } finally {
        if (!silent && seq === reqSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [accessToken, client, onUnauthorized],
  );

  useEffect(() => {
    void loadScoreboard(false);
    if (!accessToken) {
      return () => {
        reqSeqRef.current += 1;
      };
    }
    const timer = window.setInterval(() => {
      void loadScoreboard(true);
    }, SCOREBOARD_REFRESH_INTERVAL_MS);
    return () => {
      window.clearInterval(timer);
      reqSeqRef.current += 1;
    };
  }, [accessToken, loadScoreboard]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        event.preventDefault();
        onBack();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onBack]);

  const startingBankroll = data?.starting_bankroll_usdt ?? 1000;
  const cumulativePnl = data?.cumulative_pnl_usdt ?? fallbackStats?.cumulative_pnl ?? 0;
  const accountEquity = data?.account_equity_usdt ?? startingBankroll + cumulativePnl;
  const roiPct =
    data?.roi_pct ?? (startingBankroll > 0 ? (cumulativePnl / startingBankroll) * 100 : 0);
  const roundsPlayed = data?.rounds_played ?? fallbackStats?.rounds_played ?? 0;
  const wins = data?.wins ?? fallbackStats?.wins ?? 0;
  const losses = data?.losses ?? fallbackStats?.losses ?? 0;
  const winStreak = data?.win_streak ?? fallbackStats?.win_streak ?? 0;
  const winRatePct =
    data?.win_rate_pct ?? (roundsPlayed > 0 ? (wins / roundsPlayed) * 100 : 0);

  const rawArenas = data?.arenas ?? [];
  const tradeHistory = data?.trade_history ?? [];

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

  const activeArenaCount = useMemo(
    () => arenaRows.filter((row) => row.rounds > 0).length,
    [arenaRows],
  );
  const goArenaCount = useMemo(
    () => arenaRows.filter((row) => row.status === 'GO').length,
    [arenaRows],
  );

  const filterSymbols = useMemo(() => {
    const ordered: string[] = arenaRows.map((row) => row.symbol);
    for (const row of tradeHistory) {
      if (!ordered.includes(row.symbol)) {
        ordered.push(row.symbol);
      }
    }
    return ordered;
  }, [arenaRows, tradeHistory]);

  useEffect(() => {
    if (selectedSymbol !== 'ALL' && !filterSymbols.includes(selectedSymbol)) {
      setSelectedSymbol('ALL');
    }
  }, [filterSymbols, selectedSymbol]);

  const filteredTrades = useMemo(() => {
    if (selectedSymbol === 'ALL') return tradeHistory;
    return tradeHistory.filter((item) => item.symbol === selectedSymbol);
  }, [selectedSymbol, tradeHistory]);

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
            <p>UNIFIED ACCOUNT LEDGER · 10-ARENA LIVE ADMISSION · TRADE ATTRIBUTION</p>
          </div>
        </div>
        <div className="sb-header-right">
          {lastSyncedAt && (
            <span className="sb-sync-stamp" title={lastSyncedAt}>
              AUTO 10S · SYNCED {fmtCompactTimestamp(lastSyncedAt)}
            </span>
          )}
          <button
            type="button"
            className="sb-btn"
            data-testid="scoreboard-refresh-btn"
            disabled={loading || !accessToken}
            onClick={() => void loadScoreboard(false)}
          >
            {loading ? 'REFRESHING...' : 'REFRESH'}
          </button>
        </div>
      </header>

      <div className="sb-scroll">
        {!accessToken && (
          <div className="sb-notice" data-testid="scoreboard-guest-notice">
            <span>Sign in to sync persistent arena scoreboard and trade attribution history.</span>
            {onOpenLogin && (
              <button type="button" className="sb-btn sb-btn-primary" onClick={onOpenLogin}>
                LOGIN
              </button>
            )}
          </div>
        )}

        {errorMsg && (
          <div className="sb-notice is-error" role="alert">
            <span>{errorMsg}</span>
            <button type="button" className="sb-btn" onClick={() => void loadScoreboard(false)}>
              RETRY
            </button>
          </div>
        )}

        {/* 1. Top Account Overview KPI Strip */}
        <section className="sb-kpi-strip" data-testid="scoreboard-kpi-strip" aria-label="Account Overview">
          <div className="sb-kpi-cell">
            <span className="sb-kpi-label">INITIAL CAPITAL</span>
            <strong className="sb-kpi-value">{fmtUsd(startingBankroll)}</strong>
            <small className="sb-kpi-sub">USDT BASELINE</small>
          </div>
          <div className="sb-kpi-cell">
            <span className="sb-kpi-label">CURRENT EQUITY</span>
            <strong className="sb-kpi-value">{fmtUsd(accountEquity)}</strong>
            <small className="sb-kpi-sub">$1,000.00 + NET PnL</small>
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
            <small className="sb-kpi-sub">RETURN ON $1,000</small>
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
            <small className="sb-kpi-sub">SETTLED SESSIONS</small>
          </div>
        </section>

        {/* 2. Unified 10-Symbol Per-Arena Breakdown + 4-Gate GO/NO-GO Admission */}
        <section className="sb-panel" data-testid="scoreboard-arenas-panel">
          <div className="sb-panel-head">
            <div>
              <h2>PER-ARENA BREAKDOWN</h2>
              <span>
                Unified 10-arena ledger &amp; 4-gate live admission (Rounds ≥ 200 · Days ≥ 3 · Net EV &gt; 0 · 95% P05 &gt; 0)
              </span>
            </div>
            <div className="sb-head-chips">
              <span className="sb-chip">
                {activeArenaCount} / {arenaRows.length} ACTIVE
              </span>
              <span
                className={`sb-chip${goArenaCount > 0 ? ' is-accent' : ''}`}
                data-testid="scoreboard-go-summary"
              >
                {goArenaCount} / {arenaRows.length} GO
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
                {arenaRows.map((row) => {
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
                        <span className={row.tradingDays >= row.targetTradingDays ? 'is-pos' : ''}>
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
      </div>
    </section>
  );
}
