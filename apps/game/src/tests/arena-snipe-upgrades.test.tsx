import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { ArenaApiClient, ArenaCandle, ArenaRoundSnapshot } from '../api/arena-client.ts';
import { PerpetualArena } from '../arena/PerpetualArena.tsx';

function makeSnapshot(overrides: Partial<ArenaRoundSnapshot> = {}): ArenaRoundSnapshot {
  return {
    round_id: 'round-upgrade-1',
    round_number: 1,
    symbol: 'ETH-USDT',
    status: 'RUNNING',
    end_reason: null,
    initial_margin: 10,
    target_profit: 10,
    base_leverage: 100,
    effective_leverage: 100,
    duration_seconds: 60,
    remaining_seconds: 50,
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
    mark_price: 2500,
    flow: 0.1,
    market_dimensions: {
      trend: 'UP',
      volatility: 'LOW',
      condition: 'NORMAL',
      regime: 'RANGE',
      pressure: 'LOW',
    },
    trailing_lock_armed: false,
    trailing_peak_pnl: null,
    skills: [
      { code: 'OVERDRIVE', name: 'OVERDRIVE', hotkey: '1', description: '', status: 'READY', remaining_seconds: 0 },
      { code: 'AEGIS', name: 'AEGIS', hotkey: '2', description: '', status: 'READY', remaining_seconds: 0 },
      { code: 'FLIP', name: 'FLIP', hotkey: '3', description: '', status: 'READY', remaining_seconds: 0 },
      { code: 'LOCK', name: 'LOCK', hotkey: '4', description: '', status: 'READY', remaining_seconds: 0 },
    ],
    history: [
      { price: 2499.8, open: 2499.8, high: 2500.1, low: 2499.6, close: 2499.8, flow: 0.2, volume: 10, timestamp: '2026-12-25T10:00:00Z' },
      { price: 2500, open: 2499.8, high: 2500.2, low: 2499.7, close: 2500, flow: 0.25, volume: 12, timestamp: '2026-12-25T10:00:01Z' },
      { price: 2500.5, open: 2500, high: 2500.7, low: 2499.9, close: 2500.5, flow: 0.3, volume: 14, timestamp: '2026-12-25T10:00:02Z' },
    ],
    events: [],
    stats: {
      rounds_played: 0,
      wins: 0,
      losses: 0,
      win_streak: 0,
      cumulative_pnl: 0,
      cumulative_fees: 0,
    },
    ...overrides,
  };
}

describe('SNIPED arena upgrades', () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it('switches 1S to 1M, fetches candles, and merges latest live tick into last 1M candle', async () => {
    const snap = makeSnapshot();
    const candles: ArenaCandle[] = [
      { open: 2490, high: 2495, low: 2489, close: 2494, volume: 100, flow: 0.1, timestamp: '2026-12-25T10:00:00Z' },
      { open: 2494, high: 2500, low: 2493, close: 2498, volume: 120, flow: 0.2, timestamp: '2026-12-25T10:01:00Z' },
    ];
    const getCandles = vi.fn().mockResolvedValue(candles);
    const submitAction = vi.fn().mockResolvedValue(makeSnapshot({ position_side: 'FLAT' }));
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound: vi.fn().mockResolvedValue(snap),
      submitAction,
      getCandles,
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
      expect(screen.getByTestId('chart-tf-1s')).toHaveAttribute('aria-pressed', 'true');
    });
    fireEvent.click(screen.getByTestId('chart-tf-1m'));

    await waitFor(() => {
      expect(getCandles).toHaveBeenCalledWith('ETH-USDT', '1m', 120);
    });
    expect(await screen.findByLabelText(/ETH-USDT perpetual 1m live candlestick chart/i)).toBeTruthy();
    await waitFor(() => {
      const canvas = screen.getByTestId('arena-chart-canvas');
      expect(canvas.getAttribute('data-rendered-candles')).toBe('2');
    });
    expect(document.querySelectorAll('g[data-candle]')).toHaveLength(0);
    expect(document.querySelector('.om-legend-ohlc')?.textContent).toContain('2,500.50');
  });

  it('renders fee-adjusted breakeven line and highlights BE ✓ when price is above breakeven', async () => {
    const snap = makeSnapshot({
      position_side: 'LONG',
      entry_price: 2500,
      mark_price: 2502,
      liquidation_price: 2475,
      target_price: 2550,
    });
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
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const tag = await screen.findByTestId('arena-breakeven-tag');
    expect(tag.textContent).toContain('BE ✓');
    // 2500 * (1 + 0.00015 * 2) = 2500.75
    expect(tag.textContent).toContain('2,500.75');
    expect(screen.getByTestId('arena-breakeven-line')).toBeTruthy();
  });

  it('exposes TARGET modes, AUTO-BE toggle, and snipe TP/SL chart levels while LIQ/TP stay telemetry-only', async () => {
    const snap = makeSnapshot({
      position_side: 'LONG',
      entry_price: 2500,
      mark_price: 2500.2,
      liquidation_price: 2498,
      target_price: 2550,
      history: [
        { price: 2496, open: 2496, high: 2501, low: 2495, close: 2499.8, flow: 0.2, volume: 10, timestamp: '2026-12-25T10:00:00Z' },
        { price: 2500, open: 2499.8, high: 2505, low: 2496, close: 2500, flow: 0.25, volume: 12, timestamp: '2026-12-25T10:00:01Z' },
        { price: 2500.2, open: 2500, high: 2504.5, low: 2495.5, close: 2500.2, flow: 0.3, volume: 14, timestamp: '2026-12-25T10:00:02Z' },
      ],
    });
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
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const quick = await screen.findByTestId('target-mode-quick');
    expect(quick).toHaveAttribute('aria-pressed', 'true');
    expect(quick.textContent).toBe('QUICK');
    expect(quick).toHaveAttribute('title', 'QUICK: TP +15% / SL -15%');

    const headshot = screen.getByTestId('target-mode-headshot');
    expect(headshot.textContent).toBe('HEADSHOT');
    expect(headshot).toHaveAttribute('title', 'HEADSHOT: TP +30% / SL -20%');
    expect(screen.getByTestId('target-mode-max').textContent).toBe('MAX');
    expect(screen.getByTestId('target-mode-max')).toHaveAttribute('title', 'MAX: Free target');
    expect(screen.getByTestId('auto-be-toggle').textContent).toBe('AUTO-BE');
    expect(screen.getByTestId('auto-be-toggle')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByTestId('auto-be-toggle')).toHaveClass('is-on');

    expect(await screen.findByTestId('arena-snipe-tp-line')).toBeTruthy();
    expect(screen.getByTestId('arena-snipe-sl-line')).toBeTruthy();
    expect(document.querySelector('.tag-tp')).toBeNull();
    expect(document.querySelector('.tag-liq')).toBeNull();
    const riskTelemetry = screen.getByText('RISK TELEMETRY').closest('.fire-control');
    expect(riskTelemetry?.textContent).toContain('LIQ PRICE');
    expect(riskTelemetry?.textContent).toContain('$2,498.00');
    expect(riskTelemetry?.textContent).toContain('$2,550.00');

    fireEvent.click(headshot);
    expect(headshot).toHaveAttribute('aria-pressed', 'true');
    expect(quick).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(screen.getByTestId('auto-be-toggle'));
    expect(screen.getByTestId('auto-be-toggle')).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByTestId('auto-be-toggle')).not.toHaveClass('is-on');

    fireEvent.click(screen.getByTestId('target-mode-max'));
    expect(screen.getByTestId('target-mode-max')).toHaveAttribute('aria-pressed', 'true');
    expect(headshot).toHaveAttribute('aria-pressed', 'false');
    await waitFor(() => {
      expect(screen.queryByTestId('arena-snipe-tp-line')).toBeNull();
      expect(screen.queryByTestId('arena-snipe-sl-line')).toBeNull();
    });
  });

  it('switches MARGIN and LEVERAGE via dual-column selects and restarts a flat round', async () => {
    const snap = makeSnapshot({ status: 'RUNNING', position_side: 'FLAT' });
    const startRound = vi.fn().mockResolvedValue(snap);
    const getRound = vi.fn().mockResolvedValue(snap);
    const client = {
      baseUrl: '',
      startRound,
      getRound,
      submitAction: vi.fn().mockResolvedValue(snap),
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
      expect(startRound).toHaveBeenCalledTimes(1);
    });
    const marginSelect = screen.getByLabelText('MARGIN') as HTMLSelectElement;
    const leverageSelect = screen.getByLabelText('LEVERAGE') as HTMLSelectElement;
    expect(marginSelect.value).toBe('10');
    expect(leverageSelect.value).toBe('100');

    fireEvent.change(marginSelect, { target: { value: '5' } });
    await waitFor(() => {
      expect(startRound).toHaveBeenLastCalledWith('ETH-USDT', 'tok-test', {
        initialMargin: 5,
        baseLeverage: 100,
      });
    });
    await waitFor(() => {
      expect(screen.getByTestId('margin-select')).not.toBeDisabled();
    });

    fireEvent.change(screen.getByTestId('leverage-select'), { target: { value: '200' } });
    await waitFor(() => {
      expect(startRound).toHaveBeenLastCalledWith('ETH-USDT', 'tok-test', {
        initialMargin: 5,
        baseLeverage: 200,
      });
    });
    expect((screen.getByTestId('margin-select') as HTMLSelectElement).value).toBe('5');
    expect((screen.getByTestId('leverage-select') as HTMLSelectElement).value).toBe('200');
  });

  it('renders concise tactical skill titles, hotkey brackets, and compact effect values', async () => {
    const snap = makeSnapshot({
      skills: [
        { code: 'OVERDRIVE', name: 'PYRAMID', hotkey: '1', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'AEGIS', name: 'TRIM', hotkey: '2', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'FLIP', name: 'FLIP', hotkey: '3', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'LOCK', name: 'LOCK', hotkey: '4', description: '', status: 'READY', remaining_seconds: 0 },
      ],
    });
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
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const pyramid = await screen.findByRole('button', { name: /PYRAMID/i });
    expect(pyramid.textContent).toContain('PYRAMID');
    expect(pyramid.textContent).not.toContain('//');
    expect(pyramid.querySelector('.protocol-hotkey')?.textContent).toBe('[1]');
    const trim = screen.getByRole('button', { name: /TRIM/i });
    expect(trim.textContent).toContain('TRIM');
    expect(trim.textContent).not.toContain('//');
    const flip = screen.getByRole('button', { name: /FLIP/i });
    expect(flip.textContent).toContain('FLIP');
    expect(flip.textContent).not.toContain('//');
    const lock = screen.getByRole('button', { name: /^LOCK/ });
    expect(lock.textContent).toContain('LOCK');
    expect(lock.textContent).not.toContain('//');
    expect(pyramid).not.toHaveClass('is-active-skill');
    expect(trim).not.toHaveClass('is-active-skill');
    expect(flip).not.toHaveClass('is-active-skill');
    expect(lock).not.toHaveClass('is-active-skill');
    expect(document.body.textContent).toContain('+50% ADD · REAL BBO');
    expect(document.body.textContent).not.toContain('2x UPSIDE');
    expect(document.body.textContent).not.toContain('LIQ IMMUNE');
    expect(document.body.textContent).not.toContain('-65%');
    expect(document.body.textContent).not.toContain('1.2x PIVOT');
    expect(document.body.textContent).not.toContain('0 SLIP');
  });

  it('highlights a skill card only while triggered or ACTIVE and keeps idle cards dark', async () => {
    const readySnap = makeSnapshot({
      skills: [
        { code: 'OVERDRIVE', name: 'PYRAMID', hotkey: '1', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'AEGIS', name: 'TRIM', hotkey: '2', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'FLIP', name: 'FLIP', hotkey: '3', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'LOCK', name: 'LOCK', hotkey: '4', description: '', status: 'READY', remaining_seconds: 0 },
      ],
    });
    const usedSnap = makeSnapshot({
      skills: [
        { code: 'OVERDRIVE', name: 'PYRAMID', hotkey: '1', description: '', status: 'USED', remaining_seconds: 0 },
        { code: 'AEGIS', name: 'TRIM', hotkey: '2', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'FLIP', name: 'FLIP', hotkey: '3', description: '', status: 'READY', remaining_seconds: 0 },
        { code: 'LOCK', name: 'LOCK', hotkey: '4', description: '', status: 'ACTIVE', remaining_seconds: 12 },
      ],
    });
    let currentSnap = readySnap;
    let resolveAction!: (snap: ArenaRoundSnapshot) => void;
    const submitAction = vi.fn().mockImplementation(
      () =>
        new Promise<ArenaRoundSnapshot>((resolve) => {
          resolveAction = resolve;
        }),
    );
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(readySnap),
      getRound: vi.fn().mockImplementation(() => Promise.resolve(currentSnap)),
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

    const pyramid = await screen.findByRole('button', { name: /PYRAMID/i });
    const lock = screen.getByRole('button', { name: /^LOCK/ });
    expect(pyramid).not.toHaveClass('is-active-skill');
    expect(lock).not.toHaveClass('is-active-skill');

    fireEvent.click(pyramid);
    await waitFor(() => {
      expect(submitAction).toHaveBeenCalledWith('round-upgrade-1', 'OVERDRIVE', 'tok-test');
    });
    expect(pyramid).toHaveClass('is-active-skill');
    expect(lock).not.toHaveClass('is-active-skill');

    currentSnap = usedSnap;
    await act(async () => {
      resolveAction(usedSnap);
    });
    await waitFor(() => {
      expect(pyramid).toHaveAttribute('data-availability', 'USED');
    });
    expect(pyramid).toHaveClass('is-active-skill');
    expect(lock).toHaveAttribute('data-availability', 'ACTIVE');
    expect(lock).toHaveClass('is-active-skill');
  });

  it('arms AUTO-BE after safe ROE and auto-closes on pullback to +2%', async () => {
    const armedSnap = makeSnapshot({
      position_side: 'LONG',
      entry_price: 2500,
      mark_price: 2501,
      balance: 10,
      unrealized_pnl: 1.0,
      equity: 11.0,
      net_pnl: 1.0,
      trade_count: 1,
    });
    const retraceSnap = makeSnapshot({
      position_side: 'LONG',
      entry_price: 2500,
      mark_price: 2500.15,
      balance: 10,
      unrealized_pnl: 0.15,
      equity: 10.15,
      net_pnl: 0.15,
      trade_count: 1,
    });
    const flatSnap = makeSnapshot({ position_side: 'FLAT', mark_price: 2500.15, net_pnl: 0.14, equity: 10.14 });
    const submitAction = vi.fn().mockResolvedValue(flatSnap);
    const getRound = vi.fn().mockResolvedValueOnce(retraceSnap).mockResolvedValue(retraceSnap);
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(armedSnap),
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

    await waitFor(
      () => {
        expect(submitAction).toHaveBeenCalledWith(armedSnap.round_id, 'CLOSE', 'tok-test');
      },
      { timeout: 1500 },
    );
  });

  it('auto-closes via CLOSE when QUICK target ROE is reached', async () => {
    const openSnap = makeSnapshot({
      position_side: 'LONG',
      entry_price: 2500,
      mark_price: 2504,
      balance: 10,
      unrealized_pnl: 1.6,
      equity: 11.6,
      net_pnl: 1.6,
      trade_count: 1,
    });
    const flatSnap = makeSnapshot({ position_side: 'FLAT', mark_price: 2504, net_pnl: 1.5, equity: 11.5 });
    const submitAction = vi.fn().mockResolvedValue(flatSnap);
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(openSnap),
      getRound: vi.fn().mockResolvedValue(openSnap),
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
      expect(submitAction).toHaveBeenCalledWith(openSnap.round_id, 'CLOSE', 'tok-test');
    });
  });

  it('renders MESOMICRO-V2 EXTEND zero-fee hold timer reset events with AI actor badge', async () => {
    const extendAction: import('../api/arena-client.ts').ArenaActionType = 'EXTEND';
    expect(extendAction).toBe('EXTEND');

    const extendSnap = makeSnapshot({
      position_side: 'LONG',
      position_stacks: 1,
      remaining_seconds: 60.0,
      entry_price: 2500,
      mark_price: 2501,
      fees_paid: 0.15,
      events: [
        {
          id: 'ev-extend-1',
          timestamp: '2026-12-29T22:00:52Z',
          message:
            '[MESOMICRO-V2-ETH 90%] EXTEND · HOLD TIMER RESET 60.0s (1x · $0.00 FEE) · ARM5_EXTEND_60S',
          tone: 'protocol',
        },
      ],
    });
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(extendSnap),
      getRound: vi.fn().mockResolvedValue(extendSnap),
      submitAction: vi.fn().mockResolvedValue(extendSnap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const badge = await screen.findByText('MESOMICRO-V2-ETH 90%');
    expect(badge).toHaveClass('tape-actor-badge', 'is-s1');
    expect(
      screen.getByText(/EXTEND · HOLD TIMER RESET 60\.0s \(1x · \$0\.00 FEE\)/),
    ).toBeInTheDocument();
  });

  it('displays elapsed hold duration cleanly without 60s red countdown alarm', async () => {
    const heldSnap = makeSnapshot({
      position_side: 'LONG',
      position_stacks: 1,
      duration_seconds: 3600,
      remaining_seconds: 3415,
      timer_active: true,
      entry_price: 2500,
      mark_price: 2502,
      fees_paid: 0.15,
    });
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(heldSnap),
      getRound: vi.fn().mockResolvedValue(heldSnap),
      submitAction: vi.fn().mockResolvedValue(heldSnap),
    } as unknown as ArenaApiClient;

    render(
      <PerpetualArena
        client={client}
        accessToken="tok-test"
        symbol="ETH-USDT"
        onUnauthorized={vi.fn()}
      />,
    );

    const clock = await screen.findByTestId('arena-hold-clock');
    expect(clock).toHaveTextContent('3:05');
    expect(clock).toHaveClass('timer-ok');
    expect(clock).not.toHaveClass('timer-warn');
    expect(clock).not.toHaveClass('timer-critical');
  });
});
