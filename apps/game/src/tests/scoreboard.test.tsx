import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  ArenaApiClient,
  type ArenaLeaderboardResponse,
  type ArenaPlayerScoreboardResponse,
  type ArenaRoundSnapshot,
  type ArenaScoreboardResponse,
} from '../api/arena-client.ts';
import { PerpetualArena } from '../arena/PerpetualArena.tsx';
import { ScoreboardView } from '../arena/ScoreboardView.tsx';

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

function setDocumentVisibility(state: 'visible' | 'hidden'): void {
  Object.defineProperty(document, 'visibilityState', {
    configurable: true,
    get: () => state,
  });
  document.dispatchEvent(new Event('visibilitychange'));
}

describe('Unified Single-Ledger ScoreboardView & ACCOUNT NET PnL Panel', () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      get: () => 'visible',
    });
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
    // Header + all 72 OMD-72 SNIPED symbols shown by default
    expect(within(arenasTable).getAllByRole('row')).toHaveLength(73);
    expect(within(view).getByTestId('scoreboard-go-summary').textContent).toContain('1 / 72 GO');
    expect(within(view).getByTestId('scoreboard-visible-count').textContent).toContain('72 SHOWN');

    // Group filter GRP C shows 48 RWA symbols, SEARCH narrows further, ALL restores
    fireEvent.click(within(view).getByTestId('scoreboard-group-C'));
    expect(within(arenasTable).getAllByRole('row')).toHaveLength(49);
    expect(within(view).getByTestId('scoreboard-visible-count').textContent).toContain('48 SHOWN');
    fireEvent.change(within(view).getByTestId('scoreboard-symbol-search'), { target: { value: 'NVDA' } });
    expect(within(arenasTable).getAllByRole('row')).toHaveLength(2);
    fireEvent.change(within(view).getByTestId('scoreboard-symbol-search'), { target: { value: '' } });
    fireEvent.click(within(view).getByTestId('scoreboard-group-ALL'));
    expect(within(arenasTable).getAllByRole('row')).toHaveLength(73);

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

  it('renders LEADERBOARD | MY LEDGER tabs, YOU & AI tags (MICROFM-V4R2, MESOMICRO-V2), column sorting, 10s silent refresh, and read-only player drill-down', async () => {
    vi.useFakeTimers();

    const initialLeaderboard: ArenaLeaderboardResponse = {
      updated_at: '2026-12-29T12:00:00Z',
      total_players: 3,
      active_players: 3,
      entries: [
        {
          rank: 1,
          user_id: '8aa595f4-34e5-4ac0-bdcd-d84ecbac3c32',
          username: 'tinzleung',
          display_name: 'tinzleung',
          is_self: false,
          initial_capital: 1000,
          current_equity: 1085.7,
          cumulative_net_pnl: 85.7,
          roi_pct: 8.57,
          total_rounds: 243,
          wins: 150,
          losses: 93,
          win_rate_pct: 61.7,
          payoff_ratio: 1.42,
          profit_factor: 2.29,
          max_dd_pct: 4.2,
          net_ev_usd: 0.35,
          active_arenas: 72,
          actor_tags: ['MICROFM-V4R2', 'S2 · GEMINI'],
          last_settled_at: '2026-12-29T11:58:00Z',
        },
        {
          rank: 2,
          user_id: '4bf981ed-8c37-4a86-accc-ac07932abee2',
          username: 'alpha_pilot',
          display_name: 'Alpha Pilot',
          is_self: true,
          initial_capital: 1000,
          current_equity: 992.5,
          cumulative_net_pnl: -7.5,
          roi_pct: -0.75,
          total_rounds: 10,
          wins: 4,
          losses: 6,
          win_rate_pct: 40.0,
          payoff_ratio: 1.12,
          profit_factor: 0.75,
          max_dd_pct: 1.85,
          net_ev_usd: -0.75,
          active_arenas: 2,
          actor_tags: ['HUMAN'],
          last_settled_at: '2026-12-29T11:40:00Z',
        },
        {
          rank: 3,
          user_id: 'c2a95b39-7c57-4697-bc09-f4dd5ea540e4',
          username: 'mesomicro_v2',
          display_name: 'MESOMICRO-V2',
          is_self: false,
          initial_capital: 1000,
          current_equity: 1000.0,
          cumulative_net_pnl: 0.0,
          roi_pct: 0.0,
          total_rounds: 0,
          wins: 0,
          losses: 0,
          win_rate_pct: 0.0,
          payoff_ratio: null,
          profit_factor: null,
          max_dd_pct: 0.0,
          net_ev_usd: 0.0,
          active_arenas: 72,
          actor_tags: ['MESOMICRO-V2'],
          last_settled_at: null,
        },
      ],
    };

    const refreshedLeaderboard: ArenaLeaderboardResponse = {
      ...initialLeaderboard,
      entries: [
        {
          ...initialLeaderboard.entries[0]!,
          current_equity: 1098.4,
          cumulative_net_pnl: 98.4,
          roi_pct: 9.84,
          total_rounds: 244,
        },
        initialLeaderboard.entries[1]!,
        initialLeaderboard.entries[2]!,
      ],
    };

    const tinzleungDrill: ArenaPlayerScoreboardResponse = {
      ...makeScoreboard({
        payoff_ratio: 1.42,
        profit_factor: 2.29,
        max_dd_pct: 4.2,
        net_ev_usd: 0.35,
      }),
      user_id: '8aa595f4-34e5-4ac0-bdcd-d84ecbac3c32',
      username: 'tinzleung',
      display_name: 'tinzleung',
      is_self: false,
      active_arenas: 72,
      actor_tags: ['MICROFM-V4R2', 'S2 · GEMINI'],
      last_settled_at: '2026-12-29T11:58:00Z',
    };

    const mesomicroDrill: ArenaPlayerScoreboardResponse = {
      starting_bankroll_usdt: 1000,
      account_equity_usdt: 1000,
      cumulative_pnl_usdt: 0,
      roi_pct: 0,
      rounds_played: 0,
      wins: 0,
      losses: 0,
      win_rate_pct: 0,
      win_streak: 0,
      payoff_ratio: null,
      profit_factor: null,
      max_dd_pct: 0,
      net_ev_usd: 0,
      arenas: [],
      trade_history: [],
      user_id: 'c2a95b39-7c57-4697-bc09-f4dd5ea540e4',
      username: 'mesomicro_v2',
      display_name: 'MESOMICRO-V2',
      is_self: false,
      active_arenas: 10,
      actor_tags: ['MESOMICRO-V2'],
      last_settled_at: null,
    };

    const getLeaderboard = vi
      .fn()
      .mockResolvedValueOnce(initialLeaderboard)
      .mockResolvedValue(refreshedLeaderboard);
    const getPlayerScoreboard = vi.fn().mockImplementation((uid: string) => {
      if (uid === '8aa595f4-34e5-4ac0-bdcd-d84ecbac3c32') {
        return Promise.resolve(tinzleungDrill);
      }
      return Promise.resolve(mesomicroDrill);
    });
    const getScoreboard = vi.fn().mockResolvedValue(makeScoreboard());

    const client = {
      baseUrl: '',
      getLeaderboard,
      getPlayerScoreboard,
      getScoreboard,
    } as unknown as ArenaApiClient;

    const onBack = vi.fn();
    render(
      <ScoreboardView
        client={client}
        accessToken="tok-alpha"
        fallbackStats={null}
        onBack={onBack}
        onUnauthorized={vi.fn()}
      />,
    );

    await act(async () => {
      await Promise.resolve();
    });

    const view = screen.getByTestId('arena-scoreboard-view');
    const lbTab = within(view).getByTestId('scoreboard-tab-leaderboard');
    const myTab = within(view).getByTestId('scoreboard-tab-my-ledger');
    expect(lbTab.getAttribute('aria-selected')).toBe('true');
    expect(myTab.getAttribute('aria-selected')).toBe('false');
    expect(getLeaderboard).toHaveBeenCalledWith('tok-alpha');

    // Verify all 10 leaderboard columns
    const lbTable = within(view).getByTestId('scoreboard-leaderboard-table');
    const colText = within(lbTable)
      .getAllByRole('columnheader')
      .map((th) => th.textContent?.replace(/[▴▾·]/g, '').trim());
    expect(colText).toEqual([
      'RANK',
      'PLAYER',
      'EQUITY',
      'NET PnL & ROI',
      'WIN RATE',
      'PAYOFF R:R',
      'PF',
      'MAX DD',
      'ROUNDS',
      'LAST ACTIVE',
    ]);

    // Verify YOU badge & AI badges (MICROFM-V4R2 and MESOMICRO-V2)
    const rowV4r2 = within(lbTable).getByTestId('leaderboard-row-tinzleung');
    expect(rowV4r2.textContent).toContain('#01');
    expect(rowV4r2.textContent).toContain('tinzleung');
    expect(rowV4r2.textContent).toContain('MICROFM-V4R2');
    expect(rowV4r2.textContent).toContain('$1,085.70');
    expect(rowV4r2.textContent).toContain('1.42x');
    expect(rowV4r2.textContent).toContain('2.29');
    expect(rowV4r2.textContent).toContain('-4.20%');

    const rowAlpha = within(lbTable).getByTestId('leaderboard-row-alpha_pilot');
    expect(within(rowAlpha).getByTestId('leaderboard-you-alpha_pilot').textContent).toBe('YOU');
    expect(within(rowAlpha).queryByTestId('leaderboard-ai-alpha_pilot')).toBeNull();

    const rowMeso = within(lbTable).getByTestId('leaderboard-row-mesomicro_v2');
    expect(rowMeso.textContent).toContain('#03');
    expect(rowMeso.textContent).toContain('MESOMICRO-V2');
    expect(rowMeso.textContent).toContain('@mesomicro_v2');
    expect(rowMeso.textContent).toContain('72/72 ARENAS');
    expect(rowMeso.textContent).toContain('$1,000.00');
    expect(rowMeso.textContent).toContain('LIVE · 0 SETTLED');
    const mesoAiBadge = within(rowMeso).getByTestId('leaderboard-ai-mesomicro_v2');
    expect(mesoAiBadge.getAttribute('data-ai-tag')).toBe('MESOMICRO-V2');

    // Column sorting: sort by EQUITY desc puts $1,085.70 -> $1,000.00 -> $992.50
    fireEvent.click(within(lbTable).getByTestId('leaderboard-sort-equity'));
    const bodyRowsAfterEquitySort = within(lbTable).getAllByRole('row').slice(1);
    expect(bodyRowsAfterEquitySort[0]!.textContent).toContain('tinzleung');
    expect(bodyRowsAfterEquitySort[1]!.textContent).toContain('MESOMICRO-V2');
    expect(bodyRowsAfterEquitySort[2]!.textContent).toContain('Alpha Pilot');

    // Silent 10s auto-refresh updates leaderboard equity without toggling button label
    await act(async () => {
      vi.advanceTimersByTime(10_000);
      await Promise.resolve();
    });
    expect(getLeaderboard).toHaveBeenCalledTimes(2);
    expect(within(lbTable).getByTestId('leaderboard-row-tinzleung').textContent).toContain(
      '$1,098.40',
    );

    // Click tinzleung row -> enters read-only 10-arena + trade history drill-down view
    fireEvent.click(within(lbTable).getByTestId('leaderboard-row-tinzleung'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(getPlayerScoreboard).toHaveBeenCalledWith(
      '8aa595f4-34e5-4ac0-bdcd-d84ecbac3c32',
      'tok-alpha',
      500,
    );
    const drillBar = within(view).getByTestId('leaderboard-drilldown-bar');
    expect(drillBar.textContent).toContain('tinzleung');
    expect(drillBar.textContent).toContain('MICROFM-V4R2');
    expect(drillBar.textContent).toContain('READ-ONLY');
    expect(within(view).getByTestId('scoreboard-arenas-table')).toBeTruthy();
    expect(within(view).getAllByRole('row', { hidden: false }).length).toBeGreaterThan(10);
    expect(within(view).getByTestId('scoreboard-history-table')).toBeTruthy();

    // Escape exits drill-down back to leaderboard first (does NOT close entire scoreboard)
    fireEvent.keyDown(window, { key: 'Escape' });
    expect(onBack).not.toHaveBeenCalled();
    expect(within(view).getByTestId('scoreboard-leaderboard-table')).toBeTruthy();

    // Click 0-round newcomer MESOMICRO-V2 -> shows all 72 arenas at 0/200 NO-GO cleanly
    fireEvent.click(within(view).getByTestId('leaderboard-row-mesomicro_v2'));
    await act(async () => {
      await Promise.resolve();
    });
    expect(within(view).getByTestId('leaderboard-drilldown-bar').textContent).toContain(
      'MESOMICRO-V2',
    );
    expect(
      within(within(view).getByTestId('scoreboard-arenas-table')).getAllByRole('row'),
    ).toHaveLength(73);
    expect(within(view).getByText('No settled trade history yet.')).toBeTruthy();

    // One-click BACK TO LEADERBOARD button returns to leaderboard
    fireEvent.click(within(view).getByTestId('drilldown-back-btn'));
    expect(within(view).getByTestId('scoreboard-leaderboard-table')).toBeTruthy();

    // Switch to MY LEDGER tab loads personal scoreboard
    fireEvent.click(myTab);
    await act(async () => {
      await Promise.resolve();
    });
    expect(getScoreboard).toHaveBeenCalledWith('tok-alpha', 500);
    expect(within(view).getByTestId('scoreboard-kpi-strip').textContent).toContain('$1,085.70');
  });

  it('ArenaApiClient calls leaderboard and player drill-down endpoints with optional auth', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async () =>
      new Response(JSON.stringify({ updated_at: 'now', total_players: 0, active_players: 0, entries: [] }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    const api = new ArenaApiClient('https://sniped.example');
    await api.getLeaderboard('jwt-123');
    expect(fetchSpy).toHaveBeenNthCalledWith(
      1,
      'https://sniped.example/api/v1/arena/leaderboard',
      expect.objectContaining({
        headers: expect.objectContaining({ Authorization: 'Bearer jwt-123' }),
      }),
    );

    await api.getPlayerScoreboard('c2a95b39-7c57-4697-bc09-f4dd5ea540e4', null, 250);
    const secondCallInit = fetchSpy.mock.calls[1]?.[1] as RequestInit;
    expect(fetchSpy.mock.calls[1]?.[0]).toBe(
      'https://sniped.example/api/v1/arena/leaderboard/c2a95b39-7c57-4697-bc09-f4dd5ea540e4/scoreboard?limit=250',
    );
    expect((secondCallInit.headers as Record<string, string>).Authorization).toBeUndefined();
  });

  it('pauses 10s polling across leaderboard, drilldown, and MY LEDGER while hidden and refreshes visible views immediately with stale seq protection', async () => {
    vi.useFakeTimers();
    const makeLeaderboard = (equity: number): ArenaLeaderboardResponse => ({
      updated_at: '2026-12-29T12:00:00Z',
      total_players: 1,
      active_players: 1,
      entries: [
        {
          rank: 1,
          user_id: 'u-alpha',
          username: 'alpha_pilot',
          display_name: 'Alpha Pilot',
          is_self: true,
          initial_capital: 1000,
          current_equity: equity,
          cumulative_net_pnl: equity - 1000,
          roi_pct: ((equity - 1000) / 1000) * 100,
          total_rounds: 1,
          wins: 1,
          losses: 0,
          win_rate_pct: 100,
          payoff_ratio: null,
          profit_factor: null,
          max_dd_pct: 0,
          net_ev_usd: 0,
          active_arenas: 72,
          actor_tags: ['HUMAN'],
          last_settled_at: null,
        },
      ],
    });
    let resolveVisibleLb!: (value: ArenaLeaderboardResponse) => void;
    let resolveManualLb!: (value: ArenaLeaderboardResponse) => void;
    const getLeaderboard = vi
      .fn()
      .mockResolvedValueOnce(makeLeaderboard(1000))
      .mockImplementationOnce(
        () =>
          new Promise<ArenaLeaderboardResponse>((resolve) => {
            resolveVisibleLb = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaLeaderboardResponse>((resolve) => {
            resolveManualLb = resolve;
          }),
      );
    const playerDrill: ArenaPlayerScoreboardResponse = {
      ...makeScoreboard(),
      user_id: 'u-alpha',
      username: 'alpha_pilot',
      display_name: 'Alpha Pilot',
      is_self: true,
      active_arenas: 72,
      actor_tags: ['HUMAN'],
      last_settled_at: null,
    };
    const getPlayerScoreboard = vi.fn().mockResolvedValue(playerDrill);
    const getScoreboard = vi.fn().mockResolvedValue(makeScoreboard());
    const client = {
      baseUrl: '',
      getLeaderboard,
      getPlayerScoreboard,
      getScoreboard,
    } as unknown as ArenaApiClient;

    render(
      <ScoreboardView
        client={client}
        accessToken="tok-vis-sb"
        fallbackStats={null}
        onBack={vi.fn()}
        onUnauthorized={vi.fn()}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });
    expect(getLeaderboard).toHaveBeenCalledTimes(1);
    const view = screen.getByTestId('arena-scoreboard-view');
    expect(
      within(within(view).getByTestId('scoreboard-leaderboard-table')).getByTestId(
        'leaderboard-row-alpha_pilot',
      ).textContent,
    ).toContain('$1,000.00');

    // LEADERBOARD: hidden pauses the 10s interval completely.
    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(30_000);
    });
    expect(getLeaderboard).toHaveBeenCalledTimes(1);

    // Returning visible fires one silent refresh immediately (no REFRESHING label).
    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getLeaderboard).toHaveBeenCalledTimes(2);
    expect(within(view).getByTestId('scoreboard-refresh-btn').textContent).toBe('REFRESH');

    // A newer refresh supersedes the visible-triggered request; the stale one must be dropped.
    fireEvent.click(within(view).getByTestId('scoreboard-refresh-btn'));
    expect(getLeaderboard).toHaveBeenCalledTimes(3);
    await act(async () => {
      resolveManualLb(makeLeaderboard(1100));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(
      within(within(view).getByTestId('scoreboard-leaderboard-table')).getByTestId(
        'leaderboard-row-alpha_pilot',
      ).textContent,
    ).toContain('$1,100.00');
    await act(async () => {
      resolveVisibleLb(makeLeaderboard(900));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(
      within(within(view).getByTestId('scoreboard-leaderboard-table')).getByTestId(
        'leaderboard-row-alpha_pilot',
      ).textContent,
    ).toContain('$1,100.00');

    // Drill-down view: hidden pauses and visible refreshes immediately.
    fireEvent.click(
      within(within(view).getByTestId('scoreboard-leaderboard-table')).getByTestId(
        'leaderboard-row-alpha_pilot',
      ),
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getPlayerScoreboard).toHaveBeenCalledTimes(1);
    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(30_000);
    });
    expect(getPlayerScoreboard).toHaveBeenCalledTimes(1);
    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getPlayerScoreboard).toHaveBeenCalledTimes(2);

    // MY LEDGER view: hidden pauses and visible refreshes immediately.
    fireEvent.click(within(view).getByTestId('scoreboard-tab-my-ledger'));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getScoreboard).toHaveBeenCalledTimes(1);
    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(30_000);
    });
    expect(getScoreboard).toHaveBeenCalledTimes(1);
    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getScoreboard).toHaveBeenCalledTimes(2);
  });
});
