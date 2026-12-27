import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type {
  ArenaApiClient,
  ArenaRoundSnapshot,
  ArenaScoreboardResponse,
} from '../api/arena-client.ts';
import { PerpetualArena } from '../arena/PerpetualArena.tsx';

function makeRound(overrides: Partial<ArenaRoundSnapshot> = {}): ArenaRoundSnapshot {
  return {
    round_id: 'round-sb-1',
    round_number: 4,
    symbol: 'ETH-USDT',
    status: 'RUNNING',
    end_reason: null,
    initial_margin: 10,
    target_profit: 10,
    base_leverage: 100,
    effective_leverage: 100,
    duration_seconds: 60,
    remaining_seconds: 60,
    timer_active: false,
    balance: 10,
    unrealized_pnl: 0,
    equity: 10,
    net_pnl: 0,
    peak_pnl: 0,
    fee_group: 'A',
    taker_fee_rate: 0.00015,
    fees_paid: 0,
    trade_count: 0,
    position_side: 'FLAT',
    entry_price: null,
    liquidation_price: null,
    target_price: null,
    mark_price: 2520.5,
    flow: 0.2,
    market_dimensions: {
      trend: 'UP',
      volatility: 'MEDIUM',
      condition: 'NORMAL',
      regime: 'TREND',
      pressure: 'LOW',
    },
    trailing_lock_armed: false,
    trailing_peak_pnl: null,
    skills: [],
    history: [
      { price: 2519.0, flow: 0.1, timestamp: '2026-12-27T12:00:01Z' },
      { price: 2520.5, flow: 0.2, timestamp: '2026-12-27T12:00:02Z' },
    ],
    events: [],
    stats: {
      rounds_played: 3,
      wins: 2,
      losses: 1,
      win_streak: 2,
      cumulative_pnl: 42.5,
      cumulative_fees: 1.35,
    },
    ...overrides,
  };
}

function makeScoreboard(
  overrides: Partial<ArenaScoreboardResponse> = {},
): ArenaScoreboardResponse {
  return {
    starting_bankroll_usdt: 1000.0,
    account_equity_usdt: 1042.5,
    cumulative_pnl_usdt: 42.5,
    roi_pct: 4.25,
    rounds_played: 3,
    wins: 2,
    losses: 1,
    win_rate_pct: 66.7,
    win_streak: 2,
    arenas: [
      {
        symbol: 'NVDA-USDT',
        rounds: 2,
        wins: 2,
        losses: 0,
        win_rate_pct: 100.0,
        net_pnl_usdt: 48.0,
        avg_pnl_usdt: 24.0,
        best_trade_usdt: 30.0,
        worst_trade_usdt: 18.0,
      },
      {
        symbol: 'ETH-USDT',
        rounds: 1,
        wins: 0,
        losses: 1,
        win_rate_pct: 0.0,
        net_pnl_usdt: -5.5,
        avg_pnl_usdt: -5.5,
        best_trade_usdt: -5.5,
        worst_trade_usdt: -5.5,
      },
    ],
    trade_history: [
      {
        round_number: 3,
        settled_at: '2026-12-27T11:58:00Z',
        symbol: 'NVDA-USDT',
        direction: 'LONG',
        outcome: 'WIN',
        end_reason: 'TARGET_HIT',
        hold_seconds: 14.2,
        mfe_pct: 102.4,
        mae_pct: -4.1,
        net_pnl_usdt: 30.0,
        actor: 'S1 · MICROFM',
      },
      {
        round_number: 2,
        settled_at: '2026-12-27T11:55:00Z',
        symbol: 'NVDA-USDT',
        direction: 'SHORT',
        outcome: 'WIN',
        end_reason: 'AGENT_CLOSE',
        hold_seconds: 22.8,
        mfe_pct: 48.0,
        mae_pct: -6.5,
        net_pnl_usdt: 18.0,
        actor: 'S1 · MICROFM',
      },
      {
        round_number: 1,
        settled_at: '2026-12-27T11:50:00Z',
        symbol: 'ETH-USDT',
        direction: 'LONG',
        outcome: 'LOSS',
        end_reason: 'MANUAL_CLOSE',
        hold_seconds: 31.0,
        mfe_pct: 8.5,
        mae_pct: -58.0,
        net_pnl_usdt: -5.5,
        actor: 'HUMAN',
      },
    ],
    shadow_fleet: null,
    ...overrides,
  };
}

describe('ScoreboardView & SESSION NET PnL Taker Fees Removal', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('removes standalone TAKER FEES row from right-rail SESSION NET PnL panel while retaining NET PnL and win stats', async () => {
    const snap = makeRound();
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
      getScoreboard: vi.fn().mockResolvedValue(makeScoreboard()),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const sessionPanel = await screen.findByLabelText('Session Net PnL');
    expect(within(sessionPanel).getByText('NET PnL')).toBeTruthy();
    expect(within(sessionPanel).getByText('+$42.50')).toBeTruthy();
    expect(within(sessionPanel).getByText('WIN RATE')).toBeTruthy();
    expect(within(sessionPanel).getByText('ROUNDS')).toBeTruthy();
    expect(within(sessionPanel).queryByText('TAKER FEES')).toBeNull();
    expect(within(sessionPanel).queryByText('-$1.35')).toBeNull();
  });

  it('switches to Scoreboard from topbar, displays KPIs, per-arena breakdown, filterable trade history, and Shadow Fleet GO/NO-GO states', async () => {
    const snap = makeRound();
    const populatedShadow = makeScoreboard({
      shadow_fleet: {
        updated_at: '2026-12-27T21:40:00Z',
        model: 'MicroFM-v4r2',
        symbols: [
          'BTC-USDT',
          'ETH-USDT',
          'SOL-USDT',
          'SUI-USDT',
          'HYPE-USDT',
          'ZEC-USDT',
          'NVDA-USDT',
          'TSLA-USDT',
          'MSTR-USDT',
          'MU-USDT',
        ].map((sym, idx) => ({
          symbol: sym,
          fee_group: idx < 3 ? 'A' : idx < 6 ? 'B' : 'C',
          trades: idx === 6 ? 240 : 85,
          trading_days: idx === 6 ? 3.5 : 1.5,
          win_rate_pct: idx === 6 ? 61.2 : 49.4,
          net_ev_usdt: idx === 6 ? 0.38 : -0.04,
          net_ev_bp: idx === 6 ? 3.8 : -0.4,
          bootstrap_p05_usdt: idx === 6 ? 0.14 : -0.19,
          max_drawdown_pct: idx === 6 ? 4.2 : 11.5,
          total_net_pnl_usdt: idx === 6 ? 91.2 : -3.4,
          gates: { trades_200: idx === 6, days_3: idx === 6, p05_pos: idx === 6 },
          status: idx === 6 ? 'GO' : 'NO-GO',
        })),
      },
    });

    const getScoreboard = vi
      .fn()
      .mockResolvedValueOnce(makeScoreboard({ shadow_fleet: null }))
      .mockResolvedValueOnce(populatedShadow);

    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
      getScoreboard,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const topbarBtn = await screen.findByTestId('topbar-scoreboard-btn');
    expect(topbarBtn.textContent).toContain('SCOREBOARD');
    fireEvent.click(topbarBtn);

    const view = await screen.findByTestId('arena-scoreboard-view');
    await waitFor(() => {
      expect(getScoreboard).toHaveBeenCalledWith('tok-test', 500);
    });

    // 1. Account Overview KPIs ($1,000.00 starting + $42.50 Net PnL = $1,042.50)
    const kpi = within(view).getByTestId('scoreboard-kpi-strip');
    expect(kpi.textContent).toContain('$1,000.00');
    expect(kpi.textContent).toContain('$1,042.50');
    expect(kpi.textContent).toContain('+$42.50');
    expect(kpi.textContent).toContain('+4.25%');
    expect(kpi.textContent).toContain('66.7%');

    // 2. Per-Arena Breakdown
    const arenasTable = within(view).getByTestId('scoreboard-arenas-table');
    expect(arenasTable.textContent).toContain('NVDA-USDT');
    expect(arenasTable.textContent).toContain('+$48.00');
    expect(arenasTable.textContent).toContain('ETH-USDT');
    expect(arenasTable.textContent).toContain('-$5.50');

    // 3. Trade History + Symbol Filter
    const historyTable = within(view).getByTestId('scoreboard-history-table');
    expect(within(historyTable).getAllByRole('row')).toHaveLength(4); // header + 3 rows

    const filterSelect = within(view).getByTestId('scoreboard-symbol-filter');
    fireEvent.change(filterSelect, { target: { value: 'NVDA-USDT' } });
    expect(within(historyTable).getAllByRole('row')).toHaveLength(3); // header + 2 NVDA rows
    expect(historyTable.textContent).not.toContain('MANUAL_CLOSE');

    // 4. Waiting state before P620 push, then manual REFRESH loads 10-symbol Shadow Fleet board
    expect(within(view).getByTestId('shadow-fleet-waiting')).toBeTruthy();

    fireEvent.click(within(view).getByTestId('scoreboard-refresh-btn'));
    const fleetTable = await within(view).findByTestId('shadow-fleet-table');
    expect(getScoreboard).toHaveBeenCalledTimes(2);
    expect(within(fleetTable).getAllByRole('row')).toHaveLength(11); // header + 10 symbols
    expect(fleetTable.textContent).toContain('240');
    expect(fleetTable.textContent).toContain('3.5');
    expect(fleetTable.textContent).toContain('+$0.38');
    expect(fleetTable.textContent).toContain('+$0.14');
    expect(fleetTable.textContent).toContain('GO');
    expect(fleetTable.textContent).toContain('NO-GO');

    // Shadow Fleet scope disambiguation: SHADOW PNL column + offline sim subtitle
    const shadowPanel = within(view).getByTestId('scoreboard-shadow-fleet');
    const fleetHeaders = within(fleetTable).getAllByRole('columnheader');
    expect(fleetHeaders.some((th) => th.textContent === 'SHADOW PNL')).toBe(true);
    expect(fleetHeaders.some((th) => th.textContent === 'TOTAL NET PNL')).toBe(false);
    expect(shadowPanel.textContent).toContain(
      'OFFLINE 10-SYMBOL SIM · INDEPENDENT FROM $1,000 ARENA BANKROLL',
    );

    // Return to Arena
    fireEvent.click(within(view).getByTestId('scoreboard-back-btn'));
    expect(screen.queryByTestId('arena-scoreboard-view')).toBeNull();
    expect(document.querySelector('.arena-workspace')).not.toBeNull();
  });
});
