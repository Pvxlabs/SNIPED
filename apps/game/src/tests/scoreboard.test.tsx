import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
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
      rounds_played: 243,
      wins: 150,
      losses: 93,
      win_streak: 2,
      cumulative_pnl: 85.7,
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
    account_equity_usdt: 1085.7,
    cumulative_pnl_usdt: 85.7,
    roi_pct: 8.57,
    rounds_played: 243,
    wins: 150,
    losses: 93,
    win_rate_pct: 61.7,
    win_streak: 2,
    arenas: [
      {
        symbol: 'NVDA-USDT',
        fee_group: 'C',
        samples: 240,
        target_samples: 200,
        rounds: 240,
        wins: 149,
        losses: 91,
        trading_days: 3.5,
        target_trading_days: 3,
        win_rate_pct: 62.1,
        net_ev_usdt: 0.38,
        net_ev_bp: 3.8,
        bootstrap_p05_usdt: 0.14,
        max_drawdown_pct: 4.2,
        net_pnl_usdt: 91.2,
        avg_pnl_usdt: 0.38,
        best_trade_usdt: 30.0,
        worst_trade_usdt: -8.0,
        gates: {
          samples_200: true,
          days_3: true,
          positive_ev: true,
          positive_p05: true,
        },
        status: 'GO',
      },
      {
        symbol: 'ETH-USDT',
        fee_group: 'A',
        samples: 3,
        target_samples: 200,
        rounds: 3,
        wins: 1,
        losses: 2,
        trading_days: 1,
        target_trading_days: 3,
        win_rate_pct: 33.3,
        net_ev_usdt: -1.83,
        net_ev_bp: -18.3,
        bootstrap_p05_usdt: -4.1,
        max_drawdown_pct: 0.6,
        net_pnl_usdt: -5.5,
        avg_pnl_usdt: -1.83,
        best_trade_usdt: 2.0,
        worst_trade_usdt: -5.5,
        gates: {
          samples_200: false,
          days_3: false,
          positive_ev: false,
          positive_p05: false,
        },
        status: 'NO-GO',
      },
    ],
    trade_history: [
      {
        round_number: 243,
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
        round_number: 242,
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
    ...overrides,
  };
}

describe('Unified Single-Ledger ScoreboardView & ACCOUNT NET PnL Panel', () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('labels right-rail global cumulative panel as ACCOUNT NET PnL without standalone TAKER FEES row', async () => {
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

    const accountPanel = await screen.findByLabelText('Account Net PnL');
    expect(within(accountPanel).getByText('ACCOUNT NET PnL')).toBeTruthy();
    expect(within(accountPanel).queryByText('SESSION NET PnL')).toBeNull();
    expect(within(accountPanel).getByText('NET PnL')).toBeTruthy();
    expect(within(accountPanel).getByText('+$85.70')).toBeTruthy();
    expect(within(accountPanel).getByText('WIN RATE')).toBeTruthy();
    expect(within(accountPanel).getByText('ROUNDS')).toBeTruthy();
    expect(within(accountPanel).queryByText('TAKER FEES')).toBeNull();
  });

  it('renders unified 10-symbol PER-ARENA BREAKDOWN with 4-gate GO/NO-GO admission, removes offline Shadow Fleet, filters history by row click, and auto-refreshes every 10s', async () => {
    vi.useFakeTimers();
    const snap = makeRound();
    const updatedScoreboard = makeScoreboard({
      cumulative_pnl_usdt: 95.7,
      account_equity_usdt: 1095.7,
      roi_pct: 9.57,
      rounds_played: 244,
    });

    const getScoreboard = vi
      .fn()
      .mockResolvedValueOnce(makeScoreboard())
      .mockResolvedValueOnce(updatedScoreboard);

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

    await act(async () => {
      await Promise.resolve();
    });

    const topbarBtn = screen.getByTestId('topbar-scoreboard-btn');
    fireEvent.click(topbarBtn);

    await act(async () => {
      await Promise.resolve();
    });

    const view = screen.getByTestId('arena-scoreboard-view');
    expect(getScoreboard).toHaveBeenCalledTimes(1);
    expect(getScoreboard).toHaveBeenCalledWith('tok-test', 500);

    // Offline Shadow Fleet dual-ledger module is completely removed
    expect(within(view).queryByTestId('scoreboard-shadow-fleet')).toBeNull();
    expect(within(view).queryByText(/MICROFM SHADOW FLEET/i)).toBeNull();
    expect(within(view).queryByText(/SHADOW PNL/i)).toBeNull();

    // 1. Account Overview KPIs ($1,000.00 + $85.70 = $1,085.70; equals sum of per-arena Net PnL: +$91.20 - $5.50 = +$85.70)
    const kpi = within(view).getByTestId('scoreboard-kpi-strip');
    expect(kpi.textContent).toContain('$1,000.00');
    expect(kpi.textContent).toContain('$1,085.70');
    expect(kpi.textContent).toContain('+$85.70');
    expect(kpi.textContent).toContain('+8.57%');

    // 2. Unified 10-symbol PER-ARENA BREAKDOWN with 4-gate admission columns
    const arenasTable = within(view).getByTestId('scoreboard-arenas-table');
    const headers = within(arenasTable).getAllByRole('columnheader').map((th) => th.textContent);
    expect(headers).toEqual([
      'SYMBOL',
      'FEE GRP',
      'ROUNDS / 200',
      'DAYS / 3',
      'WIN RATE',
      'NET EV',
      '95% P05',
      'MAX DD',
      'NET PnL',
      'ADMISSION',
    ]);
    // Header + all 10 SNIPED symbols shown by default
    expect(within(arenasTable).getAllByRole('row')).toHaveLength(11);
    expect(within(view).getByTestId('scoreboard-go-summary').textContent).toContain('1 / 10 GO');

    const nvdaRow = within(view).getByTestId('arena-row-NVDA-USDT');
    expect(nvdaRow.textContent).toContain('GRP C');
    expect(nvdaRow.textContent).toContain('240');
    expect(nvdaRow.textContent).toContain('3.5');
    expect(nvdaRow.textContent).toContain('+$0.38');
    expect(nvdaRow.textContent).toContain('+$0.14');
    expect(nvdaRow.textContent).toContain('+$91.20');
    expect(nvdaRow.textContent).toContain('GO');

    // 0-round symbol renders in restrained idle state with NO-GO
    const zecRow = within(view).getByTestId('arena-row-ZEC-USDT');
    expect(zecRow.classList.contains('is-idle')).toBe(true);
    expect(zecRow.textContent).toContain('GRP B');
    expect(zecRow.textContent).toContain('0 / 200');
    expect(zecRow.textContent).toContain('$0.00');
    expect(zecRow.textContent).toContain('NO-GO');

    // 3. Clicking an active or 0-round symbol row filters Trade History
    const historyTable = within(view).getByTestId('scoreboard-history-table');
    expect(within(historyTable).getAllByRole('row')).toHaveLength(4); // header + 3 rows

    fireEvent.click(nvdaRow);
    expect(within(historyTable).getAllByRole('row')).toHaveLength(3); // header + 2 NVDA rows
    expect(historyTable.textContent).not.toContain('MANUAL_CLOSE');

    // Clicking a 0-round symbol row shows empty filtered message cleanly
    fireEvent.click(zecRow);
    expect(within(view).getByText('No settled rounds matching ZEC-USDT.')).toBeTruthy();

    // Clicking the same row again resets filter to ALL
    fireEvent.click(zecRow);
    expect(within(view).getByTestId('scoreboard-history-table')).toBeTruthy();

    // 4. Silent 10-second auto-refresh updates KPIs without button flicker, and cleans up on unmount
    const refreshBtn = within(view).getByTestId('scoreboard-refresh-btn');
    expect(refreshBtn.textContent).toBe('REFRESH');

    await act(async () => {
      vi.advanceTimersByTime(10_000);
      await Promise.resolve();
    });
    expect(getScoreboard).toHaveBeenCalledTimes(2);
    expect(kpi.textContent).toContain('$1,095.70');
    expect(kpi.textContent).toContain('+$95.70');

    // Return to Arena -> unmounts ScoreboardView and clears the 10s interval
    fireEvent.click(within(view).getByTestId('scoreboard-back-btn'));
    expect(screen.queryByTestId('arena-scoreboard-view')).toBeNull();

    await act(async () => {
      vi.advanceTimersByTime(30_000);
      await Promise.resolve();
    });
    expect(getScoreboard).toHaveBeenCalledTimes(2);
  });
});
