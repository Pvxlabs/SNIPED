import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import {
  ArenaApiClient,
  ArenaApiError,
  type ArenaPlayerStats,
  type ArenaScoreboardResponse,
  type ShadowFleetSymbolEntry,
} from '../api/arena-client.ts';

export interface ScoreboardViewProps {
  readonly client: ArenaApiClient;
  readonly accessToken: string | null;
  readonly fallbackStats: ArenaPlayerStats | null;
  readonly onBack: () => void;
  readonly onUnauthorized: () => void;
  readonly onOpenLogin?: () => void;
}

const SHADOW_FLEET_ROSTER: readonly { readonly symbol: string; readonly feeGroup: string }[] = [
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
  if (!Number.isFinite(days)) return '0';
  return Number.isInteger(days) ? String(days) : days.toFixed(1);
}

function summarizeGates(gates: ShadowFleetSymbolEntry['gates']): string {
  if (!gates) return '';
  if (Array.isArray(gates)) {
    return gates.map(String).join(' · ');
  }
  if (typeof gates === 'object') {
    return Object.entries(gates)
      .map(([k, v]) => `${k}:${v === true ? 'PASS' : v === false ? 'FAIL' : String(v)}`)
      .join(' · ');
  }
  return '';
}

function pnlTone(value: number): string {
  if (value > 0.004) return 'is-pos';
  if (value < -0.004) return 'is-neg';
  return 'is-flat';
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

  const loadScoreboard = useCallback(async () => {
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
    setLoading(true);
    setErrorMsg(null);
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
      setErrorMsg(err instanceof Error ? err.message : 'Failed to load scoreboard.');
    } finally {
      if (seq === reqSeqRef.current) {
        setLoading(false);
      }
    }
  }, [accessToken, client, onUnauthorized]);

  useEffect(() => {
    void loadScoreboard();
    return () => {
      reqSeqRef.current += 1;
    };
  }, [loadScoreboard]);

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

  const arenas = data?.arenas ?? [];
  const tradeHistory = data?.trade_history ?? [];
  const shadowFleet = data?.shadow_fleet ?? null;

  const filterSymbols = useMemo(() => {
    const set = new Set<string>();
    for (const row of arenas) set.add(row.symbol);
    for (const row of tradeHistory) set.add(row.symbol);
    return Array.from(set).sort();
  }, [arenas, tradeHistory]);

  useEffect(() => {
    if (selectedSymbol !== 'ALL' && !filterSymbols.includes(selectedSymbol)) {
      setSelectedSymbol('ALL');
    }
  }, [filterSymbols, selectedSymbol]);

  const filteredTrades = useMemo(() => {
    if (selectedSymbol === 'ALL') return tradeHistory;
    return tradeHistory.filter((item) => item.symbol === selectedSymbol);
  }, [selectedSymbol, tradeHistory]);

  const shadowGoCount = useMemo(() => {
    if (!shadowFleet) return 0;
    return shadowFleet.symbols.filter((item) => item.status.toUpperCase() === 'GO').length;
  }, [shadowFleet]);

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
            <p>PERSISTENT ACCOUNT LEDGER · PER-ARENA ATTRIBUTION · MICROFM SHADOW FLEET</p>
          </div>
        </div>
        <div className="sb-header-right">
          {lastSyncedAt && (
            <span className="sb-sync-stamp" title={lastSyncedAt}>
              SYNCED {fmtCompactTimestamp(lastSyncedAt)}
            </span>
          )}
          <button
            type="button"
            className="sb-btn"
            data-testid="scoreboard-refresh-btn"
            disabled={loading || !accessToken}
            onClick={() => void loadScoreboard()}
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
            <button type="button" className="sb-btn" onClick={() => void loadScoreboard()}>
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

        {/* 2. Per-Arena Breakdown */}
        <section className="sb-panel" data-testid="scoreboard-arenas-panel">
          <div className="sb-panel-head">
            <div>
              <h2>PER-ARENA BREAKDOWN</h2>
              <span>Aggregated net performance across traded perpetual arenas</span>
            </div>
            <span className="sb-panel-meta">{arenas.length} ACTIVE ARENAS</span>
          </div>

          {arenas.length === 0 ? (
            <div className="sb-empty">
              No settled rounds recorded yet. Complete a round in the Arena to populate per-symbol attribution.
            </div>
          ) : (
            <div className="sb-table-wrap">
              <table className="sb-table" data-testid="scoreboard-arenas-table">
                <thead>
                  <tr>
                    <th>SYMBOL</th>
                    <th className="is-num">ROUNDS</th>
                    <th className="is-num">W / L</th>
                    <th className="is-num">WIN RATE</th>
                    <th className="is-num">NET PnL</th>
                    <th className="is-num">AVG PnL</th>
                    <th className="is-num">BEST / WORST</th>
                  </tr>
                </thead>
                <tbody>
                  {arenas.map((row) => {
                    const isFiltered = selectedSymbol === row.symbol;
                    return (
                      <tr
                        key={row.symbol}
                        className={`sb-clickable-row${isFiltered ? ' is-selected' : ''}`}
                        onClick={() =>
                          setSelectedSymbol((prev) => (prev === row.symbol ? 'ALL' : row.symbol))
                        }
                        title="Click to filter Trade History by symbol"
                      >
                        <td>
                          <strong className="sb-sym">{row.symbol}</strong>
                        </td>
                        <td className="is-num">{row.rounds}</td>
                        <td className="is-num">
                          <span className="is-pos">{row.wins}</span>
                          <span className="sb-muted"> / </span>
                          <span className="is-neg">{row.losses}</span>
                        </td>
                        <td className="is-num">{row.win_rate_pct.toFixed(1)}%</td>
                        <td className={`is-num sb-strong ${pnlTone(row.net_pnl_usdt)}`}>
                          {fmtSignedUsd(row.net_pnl_usdt)}
                        </td>
                        <td className={`is-num ${pnlTone(row.avg_pnl_usdt)}`}>
                          {fmtSignedUsd(row.avg_pnl_usdt)}
                        </td>
                        <td className="is-num">
                          <span className={pnlTone(row.best_trade_usdt)}>
                            {fmtSignedUsd(row.best_trade_usdt)}
                          </span>
                          <span className="sb-muted"> / </span>
                          <span className={pnlTone(row.worst_trade_usdt)}>
                            {fmtSignedUsd(row.worst_trade_usdt)}
                          </span>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* 3. Trade History */}
        <section className="sb-panel" data-testid="scoreboard-history-panel">
          <div className="sb-panel-head">
            <div>
              <h2>TRADE HISTORY</h2>
              <span>Recent settled rounds (up to 500 persisted sessions)</span>
            </div>
            <div className="sb-filter-bar">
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

        {/* 4. 10-Symbol MicroFM Shadow Fleet GO/NO-GO Admission Board */}
        <section className="sb-panel" data-testid="scoreboard-shadow-fleet">
          <div className="sb-panel-head">
            <div>
              <h2>MICROFM SHADOW FLEET · GO / NO-GO ADMISSION</h2>
              <span>
                10-symbol live shadow validation gate (Samples ≥ 200 · Days ≥ 3 · Positive Net EV &amp; 95% Bootstrap P05)
              </span>
              <span className="sb-shadow-disambig">
                OFFLINE 10-SYMBOL SIM · INDEPENDENT FROM $1,000 ARENA BANKROLL
              </span>
            </div>
            <div className="sb-shadow-head-meta">
              {shadowFleet ? (
                <>
                  <span className="sb-chip">{shadowFleet.model}</span>
                  <span className="sb-chip is-accent">
                    {shadowGoCount} / {shadowFleet.symbols.length || 10} GO
                  </span>
                  <span className="sb-sync-stamp" title={shadowFleet.updated_at}>
                    UPDATED {fmtCompactTimestamp(shadowFleet.updated_at)}
                  </span>
                </>
              ) : (
                <span className="sb-chip">STANDBY · AWAITING P620 PUSH</span>
              )}
            </div>
          </div>

          {!shadowFleet || shadowFleet.symbols.length === 0 ? (
            <div className="sb-shadow-waiting" data-testid="shadow-fleet-waiting">
              <div className="sb-shadow-waiting-copy">
                <strong>AWAITING P620 SHADOW FLEET TELEMETRY</strong>
                <p>
                  No shadow scoreboard snapshot has been pushed yet. P620 10-symbol MicroFM fleet reports will appear automatically once pushed to{' '}
                  <code>/api/v1/arena/agent/shadow-scoreboard</code>.
                </p>
              </div>
              <div className="sb-shadow-roster">
                {SHADOW_FLEET_ROSTER.map((item) => (
                  <div key={item.symbol} className="sb-roster-pill">
                    <strong>{item.symbol}</strong>
                    <span>GRP {item.feeGroup} · 0/200</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="sb-table-wrap">
              <table className="sb-table" data-testid="shadow-fleet-table">
                <thead>
                  <tr>
                    <th>SYMBOL</th>
                    <th>FEE GRP</th>
                    <th className="is-num">SAMPLES / 200</th>
                    <th className="is-num">DAYS / 3</th>
                    <th className="is-num">WIN RATE</th>
                    <th className="is-num">NET EV</th>
                    <th className="is-num">95% BOOTSTRAP P05</th>
                    <th className="is-num">MAX DD</th>
                    <th className="is-num">SHADOW PNL</th>
                    <th className="is-right">ADMISSION</th>
                  </tr>
                </thead>
                <tbody>
                  {shadowFleet.symbols.map((item) => {
                    const statusUpper = (item.status || 'NO-GO').toUpperCase();
                    const isGo = statusUpper === 'GO';
                    const samplePct = Math.max(0, Math.min(100, (item.trades / 200) * 100));
                    const gatesSummary = summarizeGates(item.gates);
                    return (
                      <tr key={item.symbol} title={gatesSummary || undefined}>
                        <td>
                          <strong className="sb-sym">{item.symbol}</strong>
                        </td>
                        <td>
                          <span className="sb-fee-tag">GRP {item.fee_group || '--'}</span>
                        </td>
                        <td className="is-num">
                          <div className="sb-progress-cell">
                            <span>
                              {item.trades} <em className="sb-muted">/ 200</em>
                            </span>
                            <div className="sb-progress-track" aria-hidden="true">
                              <div
                                className={`sb-progress-fill${item.trades >= 200 ? ' is-complete' : ''}`}
                                style={{ width: `${samplePct}%` }}
                              />
                            </div>
                          </div>
                        </td>
                        <td className="is-num sb-mono">
                          {fmtDays(item.trading_days)} <span className="sb-muted">/ 3</span>
                        </td>
                        <td className="is-num sb-mono">{item.win_rate_pct.toFixed(1)}%</td>
                        <td className={`is-num sb-mono ${pnlTone(item.net_ev_usdt)}`}>
                          <div>{fmtSignedUsd(item.net_ev_usdt)}</div>
                          <small className="sb-sub-bp">
                            {item.net_ev_bp >= 0 ? '+' : ''}
                            {item.net_ev_bp.toFixed(2)} bp
                          </small>
                        </td>
                        <td
                          className={`is-num sb-mono ${
                            item.bootstrap_p05_usdt !== null
                              ? pnlTone(item.bootstrap_p05_usdt)
                              : 'sb-muted'
                          }`}
                        >
                          {item.bootstrap_p05_usdt !== null
                            ? fmtSignedUsd(item.bootstrap_p05_usdt)
                            : '--'}
                        </td>
                        <td className="is-num sb-mono is-neg">
                          {item.max_drawdown_pct > 0
                            ? `-${Math.abs(item.max_drawdown_pct).toFixed(2)}%`
                            : '0.00%'}
                        </td>
                        <td className={`is-num sb-strong ${pnlTone(item.total_net_pnl_usdt)}`}>
                          {fmtSignedUsd(item.total_net_pnl_usdt)}
                        </td>
                        <td className="is-right">
                          <span
                            className={`sb-status-badge ${isGo ? 'is-go' : 'is-nogo'}`}
                            data-status={statusUpper}
                          >
                            {statusUpper}
                          </span>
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
