import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  ArenaApiError,
  type ArenaApiClient,
  type ArenaCandle,
  type ArenaMarketSummary,
  type ArenaRoundSnapshot,
} from '../api/arena-client.ts';
import { PerpetualArena } from '../arena/PerpetualArena.tsx';

function makeSnapshot(overrides: Partial<ArenaRoundSnapshot> = {}): ArenaRoundSnapshot {
  return {
    round_id: 'round-1',
    round_number: 1,
    symbol: 'ETH-USDT',
    status: 'RUNNING',
    end_reason: null,
    initial_margin: 10,
    target_profit: 10,
    base_leverage: 100,
    effective_leverage: 100,
    duration_seconds: 60,
    remaining_seconds: 58.4,
    balance: 10,
    unrealized_pnl: 0,
    equity: 10,
    net_pnl: 0,
    peak_pnl: 0,
    trade_count: 0,
    position_side: 'FLAT',
    entry_price: null,
    liquidation_price: null,
    target_price: null,
    mark_price: 2500.5,
    flow: 0.25,
    market_dimensions: {
      trend: 'UP',
      volatility: 'MEDIUM',
      condition: 'NORMAL',
      regime: 'TREND',
      pressure: 'LOW',
    },
    trailing_lock_armed: false,
    trailing_peak_pnl: null,
    skills: [
      {
        code: 'OVERDRIVE',
        name: 'PYRAMID',
        hotkey: '1',
        description: 'Once per round add 0.5x base notional at real BBO with taker fee',
        status: 'READY',
        remaining_seconds: 0,
      },
      {
        code: 'AEGIS',
        name: 'TRIM',
        hotkey: '2',
        description: 'Once per round close 50% at real BBO, settle PnL and taker fee',
        status: 'READY',
        remaining_seconds: 0,
      },
      {
        code: 'FLIP',
        name: 'FLIP',
        hotkey: '3',
        description: 'Close at real BBO then reopen 1.0x reverse with taker fees',
        status: 'READY',
        remaining_seconds: 0,
      },
      {
        code: 'LOCK',
        name: 'LOCK',
        hotkey: '4',
        description: 'Only arms in profit, trails peak profit and exits at real BBO',
        status: 'READY',
        remaining_seconds: 0,
      },
    ],
    history: [
      { price: 2499.0, flow: 0.1, timestamp: '2026-12-24T00:00:01Z' },
      { price: 2500.5, flow: 0.25, timestamp: '2026-12-24T00:00:02Z' },
    ],
    events: [
      {
        id: 'ev-1',
        timestamp: '2026-12-24T00:00:02Z',
        message: 'ROUND #1 LIVE · $10.00 MARGIN · 50x',
        tone: 'info',
      },
    ],
    stats: {
      rounds_played: 0,
      wins: 0,
      losses: 0,
      win_streak: 0,
      cumulative_pnl: 0,
    },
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

describe('PerpetualArena', () => {
  afterEach(() => {
    cleanup();
    vi.useRealTimers();
    vi.restoreAllMocks();
    Object.defineProperty(document, 'visibilityState', {
      configurable: true,
      get: () => 'visible',
    });
  });

  it('starts a 60s 10 USDT 50x round, executes LONG and PYRAMID (OVERDRIVE wire code), and starts next round on WIN', async () => {
    const startRound = vi
      .fn()
      .mockResolvedValueOnce(makeSnapshot())
      .mockResolvedValueOnce(makeSnapshot({ round_id: 'round-2', round_number: 2 }));
    const getRound = vi.fn().mockResolvedValue(makeSnapshot());
    const submitAction = vi
      .fn()
      .mockResolvedValueOnce(
        makeSnapshot({
          position_side: 'LONG',
          entry_price: 2500.5,
          liquidation_price: 2450.49,
          target_price: 2550.51,
          trade_count: 1,
        }),
      )
      .mockResolvedValueOnce(
        makeSnapshot({
          status: 'WIN',
          end_reason: 'TARGET_HIT',
          equity: 20,
          net_pnl: 10,
          balance: 20,
          effective_leverage: 100,
          stats: {
            rounds_played: 1,
            wins: 1,
            losses: 0,
            win_streak: 1,
            cumulative_pnl: 10,
          },
        }),
      );

    const client = {
      baseUrl: '',
      startRound,
      getRound,
      submitAction,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(startRound).toHaveBeenCalledWith('ETH-USDT', 'tok-test', { initialMargin: 10, baseLeverage: 100 });
    });

    const longBtn = await screen.findByRole('button', { name: /LONG/i });
    fireEvent.click(longBtn);
    await waitFor(() => {
      expect(submitAction).toHaveBeenCalledWith('round-1', 'LONG', 'tok-test');
    });

    expect(document.querySelector('.arena-rail .arena-session-panel')).not.toBeNull();
    expect(document.querySelector('.arena-footer')).toBeNull();

    const overdriveBtn = screen.getByRole('button', { name: /PYRAMID/i });
    fireEvent.click(overdriveBtn);
    await waitFor(() => {
      expect(submitAction).toHaveBeenCalledWith('round-1', 'OVERDRIVE', 'tok-test');
    });

    const nextButtons = await screen.findAllByRole('button', { name: /^NEXT ROUND$/i });
    expect(nextButtons.length).toBeGreaterThan(0);
    expect(document.querySelector('.arena-settle-quip')?.textContent?.length).toBeGreaterThan(10);
    fireEvent.click(nextButtons[0]);
    await waitFor(() => {
      expect(startRound).toHaveBeenCalledTimes(2);
    });
  });

  it('renders AGENT console popover, mints dl_ak_ key, and highlights S1/S2 actor badges', async () => {
    const policy = {
      policy_version: 3,
      updated_at: '2026-12-25T13:00:00Z',
      updated_by: 'S2 · GEMINI',
      note: 'Bullish internal BOS + discount OB',
      mode: 'DUAL' as const,
      paused: false,
      symbol: 'ETH-USDT',
      initial_margin: 10 as const,
      base_leverage: 100 as const,
      directional_bias: 'LONG_ONLY' as const,
      microfm_threshold: 0.65,
      min_fire_score: 2,
      smc_zone_gate: 'DISCOUNT_PREMIUM' as const,
      max_vol_bps: 35,
      combo_max_stacks: 2,
      tp_roe_pct: 40,
      sl_roe_pct: -30,
      aegis_roe_pct: -55,
      lock_arm_roe_pct: 25,
      overdrive_on_bos: true,
      flip_on_choch: false,
      auto_next_round: true,
    };
    const snap = makeSnapshot({
      events: [
        {
          id: 'ev-s2',
          timestamp: '2026-12-25T13:00:01Z',
          message: '[S2 · GEMINI] POLICY v3 -> directional_bias=LONG_ONLY',
          tone: 'warning',
        },
        {
          id: 'ev-s1',
          timestamp: '2026-12-25T13:00:02Z',
          message: '[S1 · MICROFM 82%] SNIPED LONG 100x @ $2,500.50 · CVD impulse',
          tone: 'up',
        },
      ],
    });
    const getActiveRound = vi.fn().mockResolvedValue({ round: snap, policy });
    const issueAgentKey = vi.fn().mockResolvedValue({
      api_key: 'dl_ak_test_token_123',
      label: 'ARENA_DUAL_AGENT',
      expires_at: '2027-01-24T00:00:00Z',
      scope: 'arena:agent',
    });
    const updateAgentPolicy = vi.fn().mockResolvedValue({ ...policy, paused: true, policy_version: 4 });

    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      getActiveRound,
      submitAction: vi.fn().mockResolvedValue(snap),
      issueAgentKey,
      updateAgentPolicy,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    expect(await screen.findByText('S2 · GEMINI')).toBeTruthy();
    expect(screen.getByText('S1 · MICROFM 82%')).toBeTruthy();
    // Topbar no longer renders the AGENT // v3 pill button
    expect(screen.queryByRole('button', { name: /AGENT \/\//i })).toBeNull();

    // Open Settings via hamburger MENU and select AI Agent & MCP tab
    fireEvent.click(screen.getByRole('button', { name: /Open settings menu/i }));
    fireEvent.click(await screen.findByRole('tab', { name: /AI Agent & MCP/i }));
    const mintBtn = await screen.findByRole('button', { name: /MINT 30D KEY|ROTATE KEY/i });
    fireEvent.click(mintBtn);
    await waitFor(() => {
      expect(issueAgentKey).toHaveBeenCalled();
    });
    expect((screen.getByLabelText('Remote MCP URL') as HTMLInputElement).value).toContain(
      '/api/v1/arena/mcp?api_key=dl_ak_test_token_123',
    );
  });

  it('opens fixed-frame Settings modal directly from topbar hamburger MENU button, configures tabs without intermediate dropdown, and triggers Sign Out', async () => {
    window.localStorage.removeItem('sniped_exchange_api_v1');
    const snap = makeSnapshot();
    const onLogout = vi.fn();
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        userEmail="tinzlive@gmail.com"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
        onLogout={onLogout}
      />,
    );

    const menuTrigger = await screen.findByRole('button', { name: /Open settings menu/i });
    expect(menuTrigger.textContent).toBe('MENU');
    expect(menuTrigger.querySelector('.sniped-hamburger-icon')).toBeTruthy();
    expect(screen.queryByRole('menu')).toBeNull();
    // SMC CFG button is moved off the main chart into Settings
    expect(screen.queryByTestId('smc-config-btn')).toBeNull();

    // Clicking hamburger MENU directly opens full Settings dialog
    fireEvent.click(menuTrigger);
    const dialog = await screen.findByRole('dialog', { name: /SNIPED Settings/i });
    const shell = dialog.querySelector('.sniped-settings-shell');
    expect(shell).toBeTruthy();

    // Switch across all 4 tabs inside the same persistent fixed-size shell
    fireEvent.click(screen.getByRole('tab', { name: /Exchange API/i }));
    expect(dialog.querySelector('.sniped-settings-shell')).toBe(shell);
    const apiKeyInput = await screen.findByPlaceholderText(/bg_\.\.\. \(BITGET\)/i);
    fireEvent.change(apiKeyInput, { target: { value: 'bg_local_test_key' } });
    fireEvent.click(screen.getByRole('button', { name: /SAVE LOCAL CONFIG/i }));
    expect(window.localStorage.getItem('sniped_exchange_api_v1')).toContain('bg_local_test_key');

    fireEvent.click(screen.getByRole('tab', { name: /Smart Money \(SMC\)/i }));
    expect(dialog.querySelector('.sniped-settings-shell')).toBe(shell);
    expect(screen.getByTestId('smc-config-pane')).toBeTruthy();

    fireEvent.click(screen.getByRole('tab', { name: /AI Agent & MCP/i }));
    expect(dialog.querySelector('.sniped-settings-shell')).toBe(shell);

    fireEvent.click(screen.getByRole('tab', { name: /Preferences/i }));
    expect(dialog.querySelector('.sniped-settings-shell')).toBe(shell);

    // Return to Account tab and trigger Sign Out
    fireEvent.click(screen.getByRole('tab', { name: /Account/i }));
    fireEvent.click(screen.getByRole('button', { name: /^SIGN OUT$/i }));
    expect(onLogout).toHaveBeenCalledTimes(1);
  });

  it('retries round bootstrap after 401 token refresh without restarting an already-loaded round', async () => {
    const snap = makeSnapshot({ round_id: 'round-recovered', round_number: 7 });
    const policy = {
      mode: 'MANUAL' as const,
      paused: false,
      policy_version: 1,
      directional_bias: 'NEUTRAL' as const,
      leverage_cap: 100 as const,
      min_signal_score: 2,
      smc_zone_gate: 'OFF' as const,
      max_vol_bps: 35,
      combo_max_stacks: 2,
      tp_roe_pct: 40,
      sl_roe_pct: -30,
      aegis_roe_pct: -55,
      lock_arm_roe_pct: 25,
      overdrive_on_bos: true,
      flip_on_choch: false,
      auto_next_round: true,
    };
    const onUnauthorized = vi.fn();
    const getActiveRound = vi
      .fn()
      .mockRejectedValueOnce(new ArenaApiError(401, 'Unauthorized'))
      .mockResolvedValue({ round: snap, policy });
    const startRound = vi.fn().mockResolvedValue(snap);

    const client = {
      baseUrl: '',
      startRound,
      getRound: vi.fn().mockResolvedValue(snap),
      getActiveRound,
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    const { rerender } = render(
      <PerpetualArena
        client={client}
        accessToken="tok-expired"
        symbol="ETH-USDT"
        onUnauthorized={onUnauthorized}
      />,
    );

    await waitFor(() => {
      expect(onUnauthorized).toHaveBeenCalledTimes(1);
    });
    expect(startRound).not.toHaveBeenCalled();

    // Token refreshes from expired -> fresh while round is still null: must re-bootstrap
    rerender(
      <PerpetualArena
        client={client}
        accessToken="tok-fresh"
        symbol="ETH-USDT"
        onUnauthorized={onUnauthorized}
      />,
    );

    await waitFor(() => {
      expect(getActiveRound).toHaveBeenCalledWith('tok-fresh', false);
    });
    expect(await screen.findByText(/ROUND #1 LIVE/i)).toBeTruthy();

    // Routine token rotation while round is already loaded must not restart the round
    const callsAfterLoad = getActiveRound.mock.calls.length;
    rerender(
      <PerpetualArena
        client={client}
        accessToken="tok-fresh-2"
        symbol="ETH-USDT"
        onUnauthorized={onUnauthorized}
      />,
    );
    expect(startRound).not.toHaveBeenCalled();
    expect(getActiveRound.mock.calls.length).toBe(callsAfterLoad);
  });

  it('serializes 250ms fallback polling and ignores a stale in-flight response after switching rounds', async () => {
    vi.useFakeTimers();
    const ethSnapshot = makeSnapshot({
      round_id: 'round-eth',
      symbol: 'ETH-USDT',
      mark_price: 2500.5,
    });
    const btcSnapshot = makeSnapshot({
      round_id: 'round-btc',
      symbol: 'BTC-USDT',
      mark_price: 95000,
    });
    let resolveSlowPoll!: (snap: ArenaRoundSnapshot) => void;
    const getRound = vi.fn().mockImplementationOnce(
      () =>
        new Promise<ArenaRoundSnapshot>((resolve) => {
          resolveSlowPoll = resolve;
        }),
    );
    const startRound = vi
      .fn()
      .mockResolvedValueOnce(ethSnapshot)
      .mockResolvedValueOnce(btcSnapshot);
    const client = {
      baseUrl: '',
      startRound,
      getRound,
      submitAction: vi.fn().mockResolvedValue(ethSnapshot),
    } as unknown as ArenaApiClient;

    const { rerender } = render(
      <PerpetualArena
        client={client}
        accessToken="tok-poll"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );
    const markText = () =>
      document.querySelector('.arena-toolbar-chip strong')?.textContent;

    await act(async () => {
      await Promise.resolve();
    });
    expect(startRound).toHaveBeenCalledWith('ETH-USDT', 'tok-poll', {
      initialMargin: 10,
      baseLeverage: 100,
    });
    expect(markText()).toBe('$2,500.50');

    // First 250ms tick starts one request; later ticks must not overlap it.
    await act(async () => {
      vi.advanceTimersByTime(250);
    });
    expect(getRound).toHaveBeenCalledTimes(1);
    await act(async () => {
      vi.advanceTimersByTime(750);
    });
    expect(getRound).toHaveBeenCalledTimes(1);

    // Switch symbols while the old 250ms poll is still in flight.
    await act(async () => {
      rerender(
        <PerpetualArena
          client={client}
          accessToken="tok-poll"
          symbol="BTC-USDT"
          onUnauthorized={vi.fn()}
        />,
      );
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(startRound).toHaveBeenLastCalledWith('BTC-USDT', 'tok-poll', {
      initialMargin: 10,
      baseLeverage: 100,
    });
    expect(markText()).toBe('$95,000.00');

    // Late stale ETH response must be dropped and never overwrite the BTC round.
    await act(async () => {
      resolveSlowPoll(ethSnapshot);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(markText()).toBe('$95,000.00');
    expect(markText()).not.toBe('$2,500.50');
  });

  it('silently refreshes 1M candles every 30s while serializing in-flight requests', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const makeCandle = (timestamp: string, close: number): ArenaCandle => ({
      open: close,
      high: close + 1,
      low: close - 1,
      close,
      volume: 10,
      flow: 0.1,
      timestamp,
    });
    let resolveFirst!: (rows: ArenaCandle[]) => void;
    let resolveSecond!: (rows: ArenaCandle[]) => void;
    let resolveThird!: (rows: ArenaCandle[]) => void;
    const getCandles = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveSecond = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveThird = resolve;
          }),
      );
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      // Fallback 250ms polling stays in-flight and never mutates state here.
      getRound: vi.fn().mockImplementation(() => new Promise<ArenaRoundSnapshot>(() => {})),
      submitAction: vi.fn().mockResolvedValue(snap),
      getCandles,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-candles"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    await act(async () => {
      await Promise.resolve();
    });

    fireEvent.click(screen.getByTestId('chart-tf-1m'));
    const loadingText = () =>
      document.querySelector('.arena-tf-loading')?.textContent ?? '';
    const renderedCandles = () =>
      screen.getByTestId('arena-chart-canvas').getAttribute('data-rendered-candles');

    expect(getCandles).toHaveBeenCalledTimes(1);
    expect(getCandles).toHaveBeenCalledWith('ETH-USDT', '1m', 120);
    expect(loadingText()).toContain('SYNC...');

    await act(async () => {
      resolveFirst([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(loadingText()).toBe('');
    expect(renderedCandles()).toBe('2');

    // 30s background refresh must stay silent (no SYNC... flicker).
    await act(async () => {
      vi.advanceTimersByTime(30000);
    });
    expect(getCandles).toHaveBeenCalledTimes(2);
    expect(loadingText()).toBe('');

    // A second interval while request #2 is still pending must be throttled.
    await act(async () => {
      vi.advanceTimersByTime(30000);
    });
    expect(getCandles).toHaveBeenCalledTimes(2);
    expect(loadingText()).toBe('');

    await act(async () => {
      resolveSecond([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('2');
    expect(loadingText()).toBe('');

    await act(async () => {
      vi.advanceTimersByTime(30000);
    });
    expect(getCandles).toHaveBeenCalledTimes(3);
    await act(async () => {
      resolveThird([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
        makeCandle('2026-12-25T10:02:00Z', 102),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('3');
    expect(loadingText()).toBe('');
  });

  it('displays 60s + 5m dual-window volatility in market modal, silently refreshes every 3s without loading flicker, and clears interval on close', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const client = {
      baseUrl: 'https://sniped.test',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    const makeMarketsPayload = (
      ethVol60: number,
      ethVol5m: number,
      nvdaVol60: number,
      nvdaVol5m: number,
      ethMark = 2500.5,
    ): { markets: ArenaMarketSummary[] } => ({
      markets: [
        {
          symbol: 'ETH-USDT',
          category: 'CRYPTO',
          fee_group: 'A',
          taker_fee_rate: 0.00015,
          taker_fee_bps: 1.5,
          round_trip_fee_bps: 3.0,
          mark_price: ethMark,
          change_60s_pct: 0.18,
          vol_60s_bps: ethVol60,
          vol_5m_bps: ethVol5m,
          volume_60s_usdt: 145000,
          available: true,
        },
        {
          symbol: 'NVDA-USDT',
          category: 'RWA',
          fee_group: 'C',
          taker_fee_rate: 0.000065,
          taker_fee_bps: 0.65,
          round_trip_fee_bps: 1.3,
          mark_price: 138.4,
          change_60s_pct: 0.0,
          vol_60s_bps: nvdaVol60,
          vol_5m_bps: nvdaVol5m,
          volume_60s_usdt: 12000,
          available: true,
        },
      ],
    });

    let resolveFirstFetch!: (res: Response) => void;
    let resolveSecondFetch!: (res: Response) => void;
    let resolveThirdFetch!: (res: Response) => void;

    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveFirstFetch = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveSecondFetch = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveThirdFetch = resolve;
          }),
      );

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-markets"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    // Flush initial round bootstrap promise
    await act(async () => {
      await Promise.resolve();
    });

    // Open market selector modal
    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    expect(within(dialog).getByText('VOLATILITY')).toBeTruthy();
    expect(within(dialog).queryByText('60S VOLATILITY')).toBeNull();

    // First open with empty markets list shows loading indicator
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(fetchSpy).toHaveBeenLastCalledWith(
      'https://sniped.test/api/v1/arena/markets',
      expect.objectContaining({
        method: 'GET',
        headers: { Authorization: 'Bearer tok-markets' },
      }),
    );
    expect(dialog.querySelector('.arena-market-loading')?.textContent).toContain(
      'LOADING MARKET TELEMETRY...',
    );

    // Resolve initial telemetry: ETH 8.1 / 19.4 bp, NVDA weekend flat 60s 0.0 / 5m 14.2 bp
    await act(async () => {
      resolveFirstFetch(
        new Response(JSON.stringify(makeMarketsPayload(8.1, 19.4, 0.0, 14.2, 2500.5)), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
      await Promise.resolve();
    });

    expect(dialog.querySelector('.arena-market-loading')).toBeNull();
    expect(within(dialog).getByText('8.1 bp').classList.contains('txt-hot')).toBe(false);
    expect(within(dialog).getByText('5m 19.4 bp')).toBeTruthy();
    // Weekend quiet 60s (0.0 bp) still clearly displays 5m 14.2 bp sub-line
    expect(within(dialog).getByText('0.0 bp')).toBeTruthy();
    expect(within(dialog).getByText('5m 14.2 bp')).toBeTruthy();

    // Advance 3000ms -> triggers silent refresh #2 without loading flicker
    await act(async () => {
      vi.advanceTimersByTime(3000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    // Must NOT show loading indicator while silent refresh is in-flight
    expect(dialog.querySelector('.arena-market-loading')).toBeNull();

    await act(async () => {
      resolveSecondFetch(
        new Response(JSON.stringify(makeMarketsPayload(15.3, 32.8, 0.4, 14.6, 2512.75)), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
      await Promise.resolve();
    });

    expect(within(dialog).getByText('$2,512.75')).toBeTruthy();
    const hotVol = within(dialog).getByText('15.3 bp');
    expect(hotVol.classList.contains('txt-hot')).toBe(true);
    expect(within(dialog).getByText('5m 32.8 bp')).toBeTruthy();
    expect(within(dialog).getByText('5m 14.6 bp')).toBeTruthy();

    // Advance another 3000ms -> triggers silent refresh #3, then close modal before it resolves
    await act(async () => {
      vi.advanceTimersByTime(3000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(3);

    fireEvent.click(within(dialog).getByRole('button', { name: /Close/i }));
    expect(screen.queryByRole('dialog', { name: /Select Arena Market/i })).toBeNull();

    // Advancing 9000ms while modal is closed must NOT fire any further market fetches
    await act(async () => {
      vi.advanceTimersByTime(9000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(3);

    // Stale in-flight response resolving after close must be ignored and not overwrite latest state
    await act(async () => {
      resolveThirdFetch(
        new Response(JSON.stringify(makeMarketsPayload(1.1, 2.2, 0.0, 1.0, 1999.0)), {
          status: 200,
          headers: { 'Content-Type': 'application/json' },
        }),
      );
      await Promise.resolve();
    });

    fetchSpy.mockImplementationOnce(() => new Promise<Response>(() => {}));
    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const reopened = screen.getByRole('dialog', { name: /Select Arena Market/i });
    // Reopening with cached markets shows latest valid price ($2,512.75, not stale $1,999.00) and no loading flicker
    expect(reopened.querySelector('.arena-market-loading')).toBeNull();
    expect(within(reopened).getByText('$2,512.75')).toBeTruthy();
    expect(within(reopened).queryByText('$1,999.00')).toBeNull();
  });

  it('shows non-blocking Pre-Trade R:R Guard on LONG/SHORT hover and latches first-shot SMC snapshot (manual & remote Agent) for settlement grade', async () => {
    const baseMs = Date.UTC(2026, 11, 26, 12, 0, 0);
    // 28-bar 1s sequence: initial pivot low (bar 2) -> pivot high 2504 (bar 8) -> pullback (bar 13)
    // -> impulsive body-close bullish BOS to 2512 (bar 20) -> retrace into <50% Discount ~2503.6
    const closes = [
      2501.5, 2500.6, 2499.8, 2500.7, 2501.4, 2502.1, 2502.8, 2503.5, 2504.2,
      2503.4, 2502.7, 2502.0, 2501.5, 2501.2, 2502.4, 2503.8, 2505.6, 2507.5,
      2509.2, 2510.8, 2512.0, 2509.8, 2507.6, 2505.8, 2504.4, 2503.4, 2503.2, 2503.6,
    ];
    const history = closes.map((close, idx) => {
      const prev = idx > 0 ? closes[idx - 1] : close - 0.2;
      return {
        price: close,
        open: prev,
        high: Math.max(prev, close) + 0.3,
        low: Math.min(prev, close) - 0.3,
        close,
        flow: 0.28,
        volume: idx >= 16 && idx <= 20 ? 32 : 14,
        timestamp: new Date(baseMs + idx * 1000).toISOString(),
      };
    });
    const lastClose = closes[closes.length - 1];

    const flatSnap = makeSnapshot({
      round_id: 'round-smc-p2',
      position_side: 'FLAT',
      mark_price: lastClose,
      flow: 0.28,
      history,
    });
    // Remote Agent MICROFM-V4R2 opens LONG in Discount, then later settles WIN
    const agentEntrySnap = makeSnapshot({
      round_id: 'round-smc-p2',
      position_side: 'LONG',
      entry_price: lastClose,
      mark_price: lastClose + 0.5,
      trade_count: 1,
      flow: 0.32,
      history,
    });
    const settledSnap = makeSnapshot({
      round_id: 'round-smc-p2',
      status: 'WIN',
      end_reason: 'TARGET_HIT',
      position_side: 'FLAT',
      entry_price: null,
      mark_price: 2510,
      net_pnl: 4.2,
      equity: 14.2,
      trade_count: 1,
      history,
    });

    let activeRound = flatSnap;
    const getActiveRound = vi.fn().mockImplementation(() =>
      Promise.resolve({ round: activeRound, policy: null }),
    );
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(flatSnap),
      getRound: vi.fn().mockImplementation(() => Promise.resolve(activeRound)),
      getActiveRound,
      submitAction: vi.fn().mockResolvedValue(agentEntrySnap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-smc"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const longBtn = await screen.findByRole('button', { name: /LONG/i });
    const shortBtn = screen.getByRole('button', { name: /SHORT/i });
    expect(longBtn).not.toBeDisabled();
    expect(shortBtn).not.toBeDisabled();
    expect(document.querySelector('.command-duo')).not.toBeNull();

    // Hovering LONG in Discount shows favorable Pre-Trade R:R Guard without disabling buttons
    fireEvent.mouseEnter(longBtn);
    const guardLong = await screen.findByTestId('smc-pretrade-guard');
    expect(guardLong.getAttribute('data-guard-tone')).toBe('favorable');
    expect(guardLong.textContent).toContain('EQ');
    expect(longBtn).not.toBeDisabled();

    // Hovering SHORT in Discount warns counter-trend / unfavorable R:R
    fireEvent.mouseEnter(shortBtn);
    expect(screen.getByTestId('smc-pretrade-guard').getAttribute('data-guard-tone')).not.toBe(
      'favorable',
    );

    fireEvent.mouseLeave(document.querySelector('.command-duo')!);
    expect(screen.queryByTestId('smc-pretrade-guard')).toBeNull();

    // Simulate remote Agent entry arriving over live poll/stream (FLAT -> LONG)
    activeRound = agentEntrySnap;
    await screen.findByTestId('arena-entry-tag', {}, { timeout: 1500 });
    expect(screen.queryByTestId('smc-pretrade-guard')).toBeNull();

    // Settle the round and verify SMC EXECUTION GRADE sits strictly between quip and metrics
    activeRound = settledSnap;
    const gradeEl = await screen.findByTestId('smc-execution-grade', {}, { timeout: 1500 });
    expect(gradeEl.getAttribute('data-grade')).toBe('A');
    expect(gradeEl.textContent).toContain('GRADE A · 教科书狙击');

    const quipEl = document.querySelector('.arena-settle-quip')!;
    const metricsEl = document.querySelector('.arena-settle-metrics')!;
    expect(quipEl.compareDocumentPosition(gradeEl) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);
    expect(gradeEl.compareDocumentPosition(metricsEl) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);
  });

  it('passively warns in 1s COMPRESSION, locks first manual entry against later PYRAMID, and warns lucky WIN is negative-EV variance', async () => {
    const baseMs = Date.UTC(2026, 11, 26, 12, 10, 0);
    // 36 bars oscillating within a 2-tick 1s compression range (65.79 - 65.80)
    const compHistory = Array.from({ length: 36 }, (_, idx) => {
      const close = idx % 2 === 0 ? 65.79 : 65.8;
      return {
        price: close,
        open: idx % 2 === 0 ? 65.8 : 65.79,
        high: 65.8,
        low: 65.78,
        close,
        flow: idx % 2 === 0 ? 0.1 : -0.1,
        volume: 5,
        timestamp: new Date(baseMs + idx * 1000).toISOString(),
      };
    });

    const flatCompSnap = makeSnapshot({
      round_id: 'round-comp-c',
      symbol: 'MU-USDT',
      position_side: 'FLAT',
      mark_price: 65.79,
      taker_fee_rate: 0.00015,
      history: compHistory,
    });
    const entryCompSnap = makeSnapshot({
      round_id: 'round-comp-c',
      symbol: 'MU-USDT',
      position_side: 'LONG',
      entry_price: 65.8,
      mark_price: 65.8,
      trade_count: 1,
      taker_fee_rate: 0.00015,
      history: compHistory,
    });
    const luckyWinSnap = makeSnapshot({
      round_id: 'round-comp-c',
      symbol: 'MU-USDT',
      status: 'WIN',
      end_reason: 'TIME_UP',
      position_side: 'FLAT',
      entry_price: null,
      mark_price: 65.95,
      net_pnl: 0.35,
      equity: 10.35,
      trade_count: 2,
      taker_fee_rate: 0.00015,
      history: compHistory,
    });

    let liveCompSnap = flatCompSnap;
    const submitAction = vi
      .fn()
      .mockImplementationOnce(async () => {
        liveCompSnap = entryCompSnap;
        return entryCompSnap;
      })
      .mockImplementationOnce(async () => {
        liveCompSnap = luckyWinSnap;
        return luckyWinSnap;
      });
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(flatCompSnap),
      getRound: vi.fn().mockImplementation(() => Promise.resolve(liveCompSnap)),
      submitAction,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-comp"
        symbol="MU-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    // Passive Pre-Trade R:R Guard renders immediately in COMPRESSION even without button hover
    const passiveGuard = await screen.findByTestId('smc-pretrade-guard');
    expect(passiveGuard.textContent).toContain('COMPRESSION');
    // Chart Playbook HUD shows COMPRESSION · NO EDGE with 0 active steps
    const hud = screen.getByTestId('smc-playbook-hud');
    expect(hud.getAttribute('data-active-steps')).toBe('0');
    expect(hud.textContent).toContain('COMPRESSION · NO EDGE');

    fireEvent.click(screen.getByRole('button', { name: /LONG/i }));
    await waitFor(() => {
      expect(submitAction).toHaveBeenCalledWith('round-comp-c', 'LONG', 'tok-comp');
    });

    fireEvent.click(screen.getByRole('button', { name: /PYRAMID/i }));
    await waitFor(() => {
      expect(submitAction).toHaveBeenCalledWith('round-comp-c', 'OVERDRIVE', 'tok-comp');
    });

    const gradeEl = await screen.findByTestId('smc-execution-grade');
    expect(gradeEl.getAttribute('data-grade')).toBe('C');
    expect(gradeEl.textContent).toContain('GRADE C · 流动性燃料');
    expect(gradeEl.textContent).toContain('随机波动');
    expect(gradeEl.textContent).toContain('长期必亏');
  });

  it('includes BTC-USDT and ZEC-USDT with correct fee groups in fallback market roster', () => {
    const client = {
      baseUrl: '',
      startRound: vi.fn(),
      getRound: vi.fn(),
      submitAction: vi.fn(),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken={null}
        symbol="BTC-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    expect(within(dialog).getAllByRole('row')).toHaveLength(73);

    // Group filter GRP A (12 crypto majors) and SEARCH work inside 72-symbol selector
    fireEvent.click(within(dialog).getByTestId('arena-market-group-A'));
    expect(within(dialog).getAllByRole('row')).toHaveLength(13);
    fireEvent.change(within(dialog).getByTestId('arena-market-search'), { target: { value: 'XRP' } });
    expect(within(dialog).getAllByRole('row')).toHaveLength(2);
    fireEvent.change(within(dialog).getByTestId('arena-market-search'), { target: { value: '' } });
    fireEvent.click(within(dialog).getByTestId('arena-market-group-ALL'));
    expect(within(dialog).getAllByRole('row')).toHaveLength(73);

    const btcRow = within(dialog).getByText('BTC-USDT').closest('tr');
    const zecRow = within(dialog).getByText('ZEC-USDT').closest('tr');
    expect(btcRow?.textContent).toContain('1.5 bp');
    expect(btcRow?.textContent).toContain('RT 3 bp');
    expect(zecRow?.textContent).toContain('2 bp');
    expect(zecRow?.textContent).toContain('RT 4 bp');
  });

  it('shows ZEC-USDT GRP B · 2bp in session panel when the round snapshot omits fee_group', async () => {
    const snap = makeSnapshot({ symbol: 'ZEC-USDT' });
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-zec"
        symbol="ZEC-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    expect(await screen.findByText('GRP B · 2bp · 100x')).toBeTruthy();
    expect(screen.getAllByText('2bp').length).toBeGreaterThan(0);
  });

  it('formats market modal mark prices with thousands separators, ZEC precision, and null fallback', async () => {
    const snap = makeSnapshot();
    const client = {
      baseUrl: 'https://sniped.test',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;
    const marketRows: ArenaMarketSummary[] = [
      {
        symbol: 'BTC-USDT',
        category: 'CRYPTO',
        fee_group: 'A',
        taker_fee_rate: 0.00015,
        taker_fee_bps: 1.5,
        round_trip_fee_bps: 3.0,
        mark_price: 104500.25,
        change_60s_pct: 0.42,
        vol_60s_bps: 12.5,
        vol_5m_bps: 22.1,
        volume_60s_usdt: 1250000,
        available: true,
      },
      {
        symbol: 'ZEC-USDT',
        category: 'CRYPTO',
        fee_group: 'B',
        taker_fee_rate: 0.0002,
        taker_fee_bps: 2.0,
        round_trip_fee_bps: 4.0,
        mark_price: 512.34,
        change_60s_pct: -0.15,
        vol_60s_bps: 9.4,
        vol_5m_bps: 18.2,
        volume_60s_usdt: 88000,
        available: true,
      },
      {
        symbol: 'ETH-USDT',
        category: 'CRYPTO',
        fee_group: 'A',
        taker_fee_rate: 0.00015,
        taker_fee_bps: 1.5,
        round_trip_fee_bps: 3.0,
        mark_price: null,
        change_60s_pct: 0.1,
        vol_60s_bps: 8.1,
        vol_5m_bps: 19.4,
        volume_60s_usdt: 145000,
        available: true,
      },
    ];
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      new Response(JSON.stringify({ markets: marketRows }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      }),
    );

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-modal-px"
        symbol="BTC-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    await waitFor(() => {
      expect(within(dialog).getByText('$104,500.25')).toBeTruthy();
    });
    const btcRow = within(dialog).getByText('BTC-USDT').closest('tr');
    const zecRow = within(dialog).getByText('ZEC-USDT').closest('tr');
    const ethRow = within(dialog).getByText('ETH-USDT').closest('tr');
    expect(btcRow?.textContent).toContain('$104,500.25');
    expect(zecRow?.textContent).toContain('$512.34');
    expect(within(ethRow!).getByText('--')).toBeTruthy();
    expect(fetchSpy).toHaveBeenCalled();
  });

  it('switches viewed symbol freely while a position is open without closing or restarting existing concurrent symbol rounds', async () => {
    const ethOpenRound = makeSnapshot({
      round_id: 'round-eth-live',
      symbol: 'ETH-USDT',
      position_side: 'LONG',
      entry_price: 2500.5,
      trade_count: 1,
    });
    const zecOpenRound = makeSnapshot({
      round_id: 'round-zec-live',
      symbol: 'ZEC-USDT',
      position_side: 'SHORT',
      entry_price: 510.0,
      mark_price: 508.5,
      trade_count: 1,
    });

    const getActiveRound = vi.fn().mockImplementation((_tok: string, _auto: boolean, sym?: string) => {
      if (sym === 'ZEC-USDT') {
        return Promise.resolve({ round: zecOpenRound, policy: null });
      }
      return Promise.resolve({ round: ethOpenRound, policy: null });
    });
    const startRound = vi.fn();
    const submitAction = vi.fn();
    const onSelectSymbol = vi.fn();

    const client = {
      baseUrl: '',
      startRound,
      getRound: vi.fn().mockResolvedValue(ethOpenRound),
      getActiveRound,
      submitAction,
    } as unknown as ArenaApiClient;

    const { rerender } = render(
      <PerpetualArena
        client={client}
        accessToken="tok-multi"
        symbol="ETH-USDT"
        onSelectSymbol={onSelectSymbol}
        onUnauthorized={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(screen.getAllByText(/LONG 100x/i).length).toBeGreaterThan(0);
    });

    // Open Market Modal while LONG position is active on ETH-USDT — switching is NOT locked!
    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    expect(within(dialog).queryByText('CLOSE POSITION TO SWITCH')).toBeNull();
    fireEvent.click(within(dialog).getByText('ZEC-USDT'));

    expect(onSelectSymbol).toHaveBeenCalledWith('ZEC-USDT');
    expect(submitAction).not.toHaveBeenCalled();

    rerender(
      <PerpetualArena
        client={client}
        accessToken="tok-multi"
        symbol="ZEC-USDT"
        onSelectSymbol={onSelectSymbol}
        onUnauthorized={vi.fn()}
      />,
    );

    await waitFor(() => {
      expect(getActiveRound).toHaveBeenCalledWith('tok-multi', false, 'ZEC-USDT');
    });
    expect((await screen.findAllByText(/SHORT 100x/i)).length).toBeGreaterThan(0);
    // Attaches directly to ZEC-USDT's running round without starting a new round or closing ETH-USDT!
    expect(startRound).not.toHaveBeenCalled();
    expect(submitAction).not.toHaveBeenCalled();
  });

  it('throttles in-flight 1M candle polling across intervals and drops stale seq after symbol switch', async () => {
    vi.useFakeTimers();
    const ethSnap = makeSnapshot({
      round_id: 'round-candle-eth',
      symbol: 'ETH-USDT',
      mark_price: 2500.5,
    });
    const btcSnap = makeSnapshot({
      round_id: 'round-candle-btc',
      symbol: 'BTC-USDT',
      mark_price: 95000,
    });
    const makeCandle = (timestamp: string, close: number): ArenaCandle => ({
      open: close,
      high: close + 1,
      low: close - 1,
      close,
      volume: 10,
      flow: 0.1,
      timestamp,
    });
    let resolveFirst!: (rows: ArenaCandle[]) => void;
    let resolveSecond!: (rows: ArenaCandle[]) => void;
    let resolveThird!: (rows: ArenaCandle[]) => void;
    const getCandles = vi
      .fn()
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveSecond = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveThird = resolve;
          }),
      );
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValueOnce(ethSnap).mockResolvedValueOnce(btcSnap),
      getRound: vi.fn().mockImplementation(() => new Promise<ArenaRoundSnapshot>(() => {})),
      submitAction: vi.fn().mockResolvedValue(ethSnap),
      getCandles,
    } as unknown as ArenaApiClient;
    const onUnauthorized = vi.fn();

    const { rerender } = render(
      <PerpetualArena
        client={client}
        accessToken="tok-throttle-candles"
        symbol="ETH-USDT"
        onUnauthorized={onUnauthorized}
      />,
    );

    await act(async () => {
      await Promise.resolve();
    });

    fireEvent.click(screen.getByTestId('chart-tf-1m'));
    expect(getCandles).toHaveBeenCalledTimes(1);

    // A slow request spanning two 30s intervals must not spawn overlapping polls.
    await act(async () => {
      vi.advanceTimersByTime(60_000);
    });
    expect(getCandles).toHaveBeenCalledTimes(1);

    // Once it settles, finally clears inFlight and the next interval polls again.
    await act(async () => {
      resolveFirst([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    await act(async () => {
      vi.advanceTimersByTime(30_000);
    });
    expect(getCandles).toHaveBeenCalledTimes(2);

    // Switching symbols while request #2 is in flight starts the new first frame immediately.
    await act(async () => {
      rerender(
        <PerpetualArena
          client={client}
          accessToken="tok-throttle-candles"
          symbol="BTC-USDT"
          onUnauthorized={onUnauthorized}
        />,
      );
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getCandles).toHaveBeenCalledTimes(3);
    expect(getCandles).toHaveBeenLastCalledWith('BTC-USDT', '1m', 120);

    const renderedCandles = () =>
      screen.getByTestId('arena-chart-canvas').getAttribute('data-rendered-candles');
    await act(async () => {
      resolveThird([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
        makeCandle('2026-12-25T10:02:00Z', 102),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('3');

    // Stale ETH response carries an older seq and must be dropped.
    await act(async () => {
      resolveSecond([makeCandle('2026-12-25T10:00:00Z', 99)]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('3');
  });

  it('throttles in-flight 3s market modal polling across intervals and drops stale seq after close', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const client = {
      baseUrl: 'https://sniped.test',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    const makePayload = (mark: number) => ({
      markets: [
        {
          symbol: 'ETH-USDT',
          category: 'CRYPTO',
          fee_group: 'A',
          taker_fee_rate: 0.00015,
          taker_fee_bps: 1.5,
          round_trip_fee_bps: 3.0,
          mark_price: mark,
          change_60s_pct: 0.1,
          vol_60s_bps: 8.1,
          vol_5m_bps: 19.4,
          volume_60s_usdt: 145000,
          available: true,
        },
      ],
    });
    const response = (mark: number) =>
      new Response(JSON.stringify(makePayload(mark)), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    let resolveFirst!: (res: Response) => void;
    let resolveSecond!: (res: Response) => void;
    let resolveThird!: (res: Response) => void;
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveFirst = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveSecond = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<Response>((resolve) => {
            resolveThird = resolve;
          }),
      );

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-throttle-markets"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });

    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    // Slow initial fetch spans two 3s intervals -> only one request in flight.
    await act(async () => {
      vi.advanceTimersByTime(6_000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    await act(async () => {
      resolveFirst(response(2500.5));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(within(dialog).getByText('$2,500.50')).toBeTruthy();

    await act(async () => {
      vi.advanceTimersByTime(3_000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(2);

    // Close while request #2 is pending: cleanup bumps seq, late response must be dropped.
    fireEvent.click(within(dialog).getByRole('button', { name: /Close/i }));
    await act(async () => {
      resolveSecond(response(1999));
      await Promise.resolve();
      await Promise.resolve();
    });

    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const reopened = screen.getByRole('dialog', { name: /Select Arena Market/i });
    expect(fetchSpy).toHaveBeenCalledTimes(3);
    expect(within(reopened).getByText('$2,500.50')).toBeTruthy();
    expect(within(reopened).queryByText('$1,999.00')).toBeNull();

    // Reopen request #3 is also throttled while in flight and finally resets on settle.
    await act(async () => {
      vi.advanceTimersByTime(6_000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(3);
    await act(async () => {
      resolveThird(response(2512.75));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(within(reopened).getByText('$2,512.75')).toBeTruthy();
  });

  it('pauses 250ms fallback polling while hidden and refreshes immediately on visible', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const getRound = vi.fn().mockResolvedValue(snap);
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound,
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-vis-fallback"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });

    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(1_500);
    });
    expect(getRound).not.toHaveBeenCalled();

    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getRound).toHaveBeenCalledTimes(1);

    await act(async () => {
      vi.advanceTimersByTime(500);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getRound.mock.calls.length).toBeGreaterThanOrEqual(2);
  });

  it('pauses 1M candle polling while hidden and refreshes immediately on visible with stale seq protection', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const makeCandle = (timestamp: string, close: number): ArenaCandle => ({
      open: close,
      high: close + 1,
      low: close - 1,
      close,
      volume: 10,
      flow: 0.1,
      timestamp,
    });
    let resolveSecond!: (rows: ArenaCandle[]) => void;
    let resolveThird!: (rows: ArenaCandle[]) => void;
    const getCandles = vi
      .fn()
      .mockResolvedValueOnce([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
      ])
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveSecond = resolve;
          }),
      )
      .mockImplementationOnce(
        () =>
          new Promise<ArenaCandle[]>((resolve) => {
            resolveThird = resolve;
          }),
      );
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockImplementation(() => new Promise<ArenaRoundSnapshot>(() => {})),
      submitAction: vi.fn().mockResolvedValue(snap),
      getCandles,
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-vis-candles"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });
    fireEvent.click(screen.getByTestId('chart-tf-1m'));
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getCandles).toHaveBeenCalledTimes(1);
    const renderedCandles = () =>
      screen.getByTestId('arena-chart-canvas').getAttribute('data-rendered-candles');
    const loadingText = () =>
      document.querySelector('.arena-tf-loading')?.textContent ?? '';
    expect(renderedCandles()).toBe('2');

    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(90_000);
    });
    expect(getCandles).toHaveBeenCalledTimes(1);

    // Returning visible fires one silent refresh immediately.
    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getCandles).toHaveBeenCalledTimes(2);
    expect(loadingText()).toBe('');

    // Toggle timeframe to invalidate seq, then load again.
    fireEvent.click(screen.getByTestId('chart-tf-1s'));
    await act(async () => {
      fireEvent.click(screen.getByTestId('chart-tf-1m'));
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(getCandles).toHaveBeenCalledTimes(3);
    await act(async () => {
      resolveThird([
        makeCandle('2026-12-25T10:00:00Z', 100),
        makeCandle('2026-12-25T10:01:00Z', 101),
        makeCandle('2026-12-25T10:02:00Z', 102),
      ]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('3');

    // Late response from the visible-refresh request carries an expired seq and is dropped.
    await act(async () => {
      resolveSecond([makeCandle('2026-12-25T10:00:00Z', 88)]);
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(renderedCandles()).toBe('3');
  });

  it('pauses 3s market modal polling while hidden and silently refreshes immediately on visible', async () => {
    vi.useFakeTimers();
    const snap = makeSnapshot();
    const client = {
      baseUrl: 'https://sniped.test',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;
    const makePayload = (mark: number) => ({
      markets: [
        {
          symbol: 'ETH-USDT',
          category: 'CRYPTO',
          fee_group: 'A',
          taker_fee_rate: 0.00015,
          taker_fee_bps: 1.5,
          round_trip_fee_bps: 3.0,
          mark_price: mark,
          change_60s_pct: 0.1,
          vol_60s_bps: 8.1,
          vol_5m_bps: 19.4,
          volume_60s_usdt: 145000,
          available: true,
        },
      ],
    });
    const response = (mark: number) =>
      new Response(JSON.stringify(makePayload(mark)), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    const fetchSpy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValueOnce(response(2500.5))
      .mockResolvedValueOnce(response(2512.75));

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-vis-markets"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );
    await act(async () => {
      await Promise.resolve();
    });
    fireEvent.click(screen.getByTestId('arena-symbol-trigger'));
    const dialog = screen.getByRole('dialog', { name: /Select Arena Market/i });
    await act(async () => {
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(within(dialog).getByText('$2,500.50')).toBeTruthy();

    await act(async () => {
      setDocumentVisibility('hidden');
    });
    await act(async () => {
      vi.advanceTimersByTime(9_000);
    });
    expect(fetchSpy).toHaveBeenCalledTimes(1);

    await act(async () => {
      setDocumentVisibility('visible');
      await Promise.resolve();
      await Promise.resolve();
      await Promise.resolve();
    });
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(dialog.querySelector('.arena-market-loading')).toBeNull();
    expect(within(dialog).getByText('$2,512.75')).toBeTruthy();
  });
});
