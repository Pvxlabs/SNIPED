import { createElement } from 'react';
import { act, cleanup, render, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

import type { ArenaApiClient, ArenaRoundSnapshot, ArenaTickPoint } from '../api/arena-client.ts';
import {
  MAX_ARENA_EVENTS,
  applyArenaStreamDelta,
  createArenaStreamClient,
  createArenaStreamUrl,
  type ArenaStreamDeltaFrame,
  type ArenaStreamSocket,
  type ArenaStreamSocketFactory,
} from '../api/arena-ws.ts';
import { PerpetualArena } from '../arena/PerpetualArena.tsx';

function makeTick(timestamp: string, close: number, overrides: Partial<ArenaTickPoint> = {}): ArenaTickPoint {
  return {
    price: close,
    open: close - 0.1,
    high: close + 0.2,
    low: close - 0.2,
    close,
    flow: 0.1,
    volume: 10,
    timestamp,
    ...overrides,
  };
}

function makeSnapshot(overrides: Partial<ArenaRoundSnapshot> = {}): ArenaRoundSnapshot {
  return {
    round_id: 'round-ws-1',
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
    timer_active: true,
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
    position_stacks: 0,
    entry_price: null,
    liquidation_price: null,
    target_price: null,
    mark_price: 100.5,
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
      {
        code: 'OVERDRIVE',
        name: 'PYRAMID',
        hotkey: '1',
        description: '',
        status: 'READY',
        remaining_seconds: 0,
      },
    ],
    history: [
      makeTick('2026-12-25T10:00:00Z', 100.0),
      makeTick('2026-12-25T10:00:01Z', 100.2),
      makeTick('2026-12-25T10:00:02Z', 100.5),
    ],
    events: [
      {
        id: 'ev-1',
        timestamp: '2026-12-25T10:00:00Z',
        message: 'ROUND #1 LIVE',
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

class FakeSocket implements ArenaStreamSocket {
  onopen: (() => void) | null = null;
  onmessage: ((event: { readonly data: unknown }) => void) | null = null;
  onerror: (() => void) | null = null;
  onclose: ((event: { readonly code: number; readonly reason: string }) => void) | null = null;
  readonly sent: string[] = [];
  readonly closeCalls: { readonly code?: number; readonly reason?: string }[] = [];

  constructor(readonly url: string) {}

  send(data: string): void {
    this.sent.push(data);
  }

  close(code?: number, reason?: string): void {
    this.closeCalls.push({ code, reason });
    this.onclose?.({ code: code ?? 1000, reason: reason ?? 'client-closed' });
  }

  open(): void {
    this.onopen?.();
  }

  receive(payload: unknown): void {
    this.onmessage?.({ data: JSON.stringify(payload) });
  }

  closeFromServer(): void {
    this.onclose?.({ code: 1006, reason: 'network interruption' });
  }
}

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('applyArenaStreamDelta', () => {
  it('upserts the current bar in place when the timestamp is unchanged and merges state', () => {
    const prev = makeSnapshot();
    const updatedBar = makeTick('2026-12-25T10:00:02Z', 100.9, {
      high: 101.0,
      low: 100.3,
      volume: 18,
    });
    const delta: ArenaStreamDeltaFrame = {
      type: 'delta',
      round_id: prev.round_id,
      prev_bar: null,
      bar: updatedBar,
      state: {
        position_side: 'LONG',
        position_stacks: 1,
        entry_price: 100.5,
        mark_price: 100.9,
        unrealized_pnl: 0.4,
        equity: 10.4,
        balance: 10,
        remaining_seconds: 42.5,
        trade_count: 1,
        flow: 0.35,
        skills: [
          {
            code: 'OVERDRIVE',
            name: 'PYRAMID',
            hotkey: '1',
            description: '',
            status: 'USED',
            remaining_seconds: 0,
          },
        ],
        market_dimensions: {
          trend: 'UP',
          volatility: 'HIGH',
          condition: 'TRENDING',
          regime: 'BREAKOUT',
          pressure: 'HIGH',
        },
        stats: {
          rounds_played: 0,
          wins: 0,
          losses: 0,
          win_streak: 0,
          cumulative_pnl: 0.4,
        },
        new_events: [],
      },
    };

    const next = applyArenaStreamDelta(prev, delta);
    expect(next.history).toHaveLength(3);
    expect(next.history[2]).toEqual(updatedBar);
    expect(next.history[0]).toEqual(prev.history[0]);
    expect(next.history[1]).toEqual(prev.history[1]);
    expect(prev.history[2].close).toBe(100.5);
    expect(next.position_side).toBe('LONG');
    expect(next.entry_price).toBe(100.5);
    expect(next.unrealized_pnl).toBeCloseTo(0.4, 9);
    expect(next.equity).toBeCloseTo(10.4, 9);
    expect(next.remaining_seconds).toBe(42.5);
    expect(next.trade_count).toBe(1);
    expect(next.skills[0].status).toBe('USED');
    expect(next.market_dimensions.volatility).toBe('HIGH');
    expect(next.stats.cumulative_pnl).toBeCloseTo(0.4, 9);
  });

  it('writes back prev_bar and appends the new bar on a cross-second rollover', () => {
    const prev = makeSnapshot();
    const finalizedPrev = makeTick('2026-12-25T10:00:02Z', 100.75, {
      close: 100.75,
      high: 101.1,
      low: 100.1,
      volume: 25,
    });
    const nextBar = makeTick('2026-12-25T10:00:03Z', 101.2, {
      open: 100.75,
      close: 101.2,
      high: 101.3,
      low: 100.7,
      volume: 12,
    });
    const delta: ArenaStreamDeltaFrame = {
      type: 'delta',
      round_id: prev.round_id,
      prev_bar: finalizedPrev,
      bar: nextBar,
      state: {
        mark_price: 101.2,
        new_events: [],
      },
    };

    const next = applyArenaStreamDelta(prev, delta);
    expect(next.history).toHaveLength(4);
    expect(next.history[2]).toEqual(finalizedPrev);
    expect(next.history[3]).toEqual(nextBar);
    expect(next.history[2].close).toBe(100.75);
    expect(next.history[3].open).toBe(100.75);
  });

  it('trims history to the last 300 bars', () => {
    const history = Array.from({ length: 300 }, (_, idx) =>
      makeTick(
        new Date(Date.UTC(2026, 11, 25, 10, 0, idx)).toISOString(),
        100 + idx * 0.01,
      ),
    );
    const prev = makeSnapshot({ history });
    const finalizedPrev = { ...history[299], close: 103.5, price: 103.5 };
    const nextBar = makeTick(new Date(Date.UTC(2026, 11, 25, 10, 5, 0)).toISOString(), 103.8);
    const next = applyArenaStreamDelta(prev, {
      type: 'delta',
      round_id: prev.round_id,
      prev_bar: finalizedPrev,
      bar: nextBar,
      state: { new_events: [] },
    });

    expect(next.history).toHaveLength(300);
    expect(next.history[0].timestamp).toBe(history[1].timestamp);
    expect(next.history[298].timestamp).toBe(history[299].timestamp);
    expect(next.history[298].close).toBe(103.5);
    expect(next.history[299]).toEqual(nextBar);
  });

  it('deduplicates and appends new_events', () => {
    const prev = makeSnapshot();
    const event2 = {
      id: 'ev-2',
      timestamp: '2026-12-25T10:00:03Z',
      message: '[S1 · MICROFM] SNIPED LONG 100x',
      tone: 'up',
    };
    const event3 = {
      id: 'ev-3',
      timestamp: '2026-12-25T10:00:04Z',
      message: 'TIME UP',
      tone: 'warning',
    };
    const next = applyArenaStreamDelta(prev, {
      type: 'delta',
      round_id: prev.round_id,
      prev_bar: null,
      bar: null,
      state: {
        new_events: [prev.events[0], event2, event2, event3],
      },
    });
    expect(next.events.map((event) => event.id)).toEqual(['ev-1', 'ev-2', 'ev-3']);
    expect(prev.events).toHaveLength(1);
  });

  it('trims merged events to MAX_ARENA_EVENTS keeping the newest tail', () => {
    const prev = makeSnapshot();
    const incoming = Array.from({ length: MAX_ARENA_EVENTS + 5 }, (_, idx) => ({
      id: `ev-new-${idx + 1}`,
      timestamp: '2026-12-25T10:01:00Z',
      message: `EVENT ${idx + 1}`,
      tone: 'info',
    }));
    const next = applyArenaStreamDelta(prev, {
      type: 'delta',
      round_id: prev.round_id,
      prev_bar: null,
      bar: null,
      state: {
        new_events: [prev.events[0], ...incoming],
      },
    });
    expect(MAX_ARENA_EVENTS).toBe(100);
    expect(next.events).toHaveLength(MAX_ARENA_EVENTS);
    expect(next.events[0].id).toBe('ev-new-6');
    expect(next.events[next.events.length - 1].id).toBe(
      `ev-new-${MAX_ARENA_EVENTS + 5}`,
    );
    expect(prev.events).toHaveLength(1);
  });
});

describe('ArenaStreamClient', () => {
  it('builds same-origin ws/wss stream URLs with token, symbol and round_id', () => {
    expect(
      createArenaStreamUrl('', {
        accessToken: 'tok-1',
        symbol: 'ETH-USDT',
        roundId: 'round-1',
      }),
    ).toBe(
      `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/api/v1/arena/stream?token=tok-1&symbol=ETH-USDT&round_id=round-1`,
    );
    expect(
      createArenaStreamUrl('https://sniped.example.test/', {
        accessToken: 'tok-1',
        symbol: 'BTC-USDT',
        roundId: null,
      }),
    ).toBe(
      'wss://sniped.example.test/api/v1/arena/stream?token=tok-1&symbol=BTC-USDT',
    );
  });

  it('sends 15s heartbeat pings and reconnects with exponential backoff', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };
    const onSnapshot = vi.fn();
    const onPong = vi.fn();
    const onConnectionState = vi.fn();
    const connection = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-1',
        symbol: 'ETH-USDT',
        roundId: 'round-1',
        heartbeatIntervalMs: 15_000,
        reconnectInitialDelayMs: 100,
        reconnectMaximumDelayMs: 400,
      },
      factory,
    ).connect({ onSnapshot, onPong, onConnectionState });

    expect(sockets).toHaveLength(1);
    expect(sockets[0].url).toContain('/api/v1/arena/stream?token=tok-1');
    sockets[0].open();
    vi.advanceTimersByTime(15_000);
    expect(sockets[0].sent).toContain(JSON.stringify({ type: 'ping' }));

    const snap = makeSnapshot();
    sockets[0].receive({ type: 'snapshot', round: snap });
    expect(onSnapshot).toHaveBeenCalledWith(snap);
    sockets[0].receive({ type: 'pong' });
    expect(onPong).toHaveBeenCalledTimes(1);

    sockets[0].closeFromServer();
    vi.advanceTimersByTime(99);
    expect(sockets).toHaveLength(1);
    vi.advanceTimersByTime(1);
    expect(sockets).toHaveLength(2);

    sockets[1].closeFromServer();
    vi.advanceTimersByTime(199);
    expect(sockets).toHaveLength(2);
    vi.advanceTimersByTime(1);
    expect(sockets).toHaveLength(3);

    connection.disconnect();
    expect(onConnectionState).toHaveBeenLastCalledWith('DISCONNECTED');
  });

  it('actively closes a silent half-open socket and reconnects after the heartbeat watchdog threshold', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };
    const onConnectionState = vi.fn();
    const connection = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-watchdog',
        symbol: 'ETH-USDT',
        heartbeatIntervalMs: 1_000,
        reconnectInitialDelayMs: 100,
        reconnectMaximumDelayMs: 400,
      },
      factory,
    ).connect({ onConnectionState });

    expect(sockets).toHaveLength(1);
    sockets[0].open();

    vi.advanceTimersByTime(1_000);
    expect(sockets[0].sent).toContain(JSON.stringify({ type: 'ping' }));
    expect(sockets[0].closeCalls).toHaveLength(0);

    vi.advanceTimersByTime(1_000);
    expect(sockets[0].closeCalls).toHaveLength(1);
    expect(sockets[0].closeCalls[0].code).toBe(4000);
    expect(onConnectionState).toHaveBeenCalledWith('RECONNECTING');

    vi.advanceTimersByTime(100);
    expect(sockets).toHaveLength(2);

    connection.disconnect();
  });

  it('resets the heartbeat watchdog on incoming frames and does not reconnect while pongs arrive', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };
    const onConnectionState = vi.fn();
    const connection = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-pong',
        symbol: 'ETH-USDT',
        heartbeatIntervalMs: 1_000,
        reconnectInitialDelayMs: 100,
        reconnectMaximumDelayMs: 400,
      },
      factory,
    ).connect({ onConnectionState });

    sockets[0].open();
    for (let i = 0; i < 3; i += 1) {
      vi.advanceTimersByTime(1_000);
      sockets[0].receive({ type: 'pong' });
    }

    expect(sockets).toHaveLength(1);
    expect(sockets[0].closeCalls).toHaveLength(0);
    expect(onConnectionState).not.toHaveBeenCalledWith('RECONNECTING');
    connection.disconnect();
  });

  it('times out a handshake that never opens using the max(heartbeat, 8s) default, closes with 4000 and reconnects', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };
    const onConnectionState = vi.fn();
    const connection = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-connect-timeout',
        symbol: 'ETH-USDT',
        heartbeatIntervalMs: 1_000,
        reconnectInitialDelayMs: 100,
        reconnectMaximumDelayMs: 400,
      },
      factory,
    ).connect({ onConnectionState });

    expect(sockets).toHaveLength(1);
    vi.advanceTimersByTime(7_999);
    expect(sockets[0].closeCalls).toHaveLength(0);
    expect(onConnectionState).not.toHaveBeenCalledWith('RECONNECTING');

    vi.advanceTimersByTime(1);
    expect(sockets[0].closeCalls).toHaveLength(1);
    expect(sockets[0].closeCalls[0]?.code).toBe(4000);
    expect(sockets[0].onopen).toBeNull();
    expect(sockets[0].onmessage).toBeNull();
    expect(sockets[0].onerror).toBeNull();
    expect(sockets[0].onclose).toBeNull();
    expect(onConnectionState).toHaveBeenCalledWith('RECONNECTING');

    vi.advanceTimersByTime(100);
    expect(sockets).toHaveLength(2);
    expect(sockets[1].closeCalls).toHaveLength(0);
    connection.disconnect();
  });

  it('clears the handshake timeout on open and never leaks it across disconnect races', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };

    // Opening in time must clear the connect timeout.
    const openedState = vi.fn();
    const opened = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-open-clears',
        heartbeatIntervalMs: 0,
        connectTimeoutMs: 1_000,
        reconnectInitialDelayMs: 100,
      },
      factory,
    ).connect({ onConnectionState: openedState });
    sockets[0].open();
    vi.advanceTimersByTime(5_000);
    expect(sockets).toHaveLength(1);
    expect(sockets[0].closeCalls).toHaveLength(0);
    expect(openedState).not.toHaveBeenCalledWith('RECONNECTING');
    opened.disconnect();
    expect(vi.getTimerCount()).toBe(0);

    // Disconnecting before the timeout fires must clear the timer.
    const earlyState = vi.fn();
    const early = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-disconnect-early',
        heartbeatIntervalMs: 0,
        connectTimeoutMs: 1_000,
        reconnectInitialDelayMs: 100,
      },
      factory,
    ).connect({ onConnectionState: earlyState });
    expect(sockets).toHaveLength(2);
    expect(vi.getTimerCount()).toBe(1);
    early.disconnect();
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(5_000);
    expect(sockets).toHaveLength(2);
    expect(sockets[1].closeCalls).toHaveLength(1);
    expect(sockets[1].closeCalls[0]?.code).toBe(1000);
    expect(earlyState).not.toHaveBeenCalledWith('RECONNECTING');
    expect(earlyState).toHaveBeenLastCalledWith('DISCONNECTED');

    // Disconnecting after the timeout fired but before backoff reconnect must clear the reconnect timer.
    const lateState = vi.fn();
    const late = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-disconnect-late',
        heartbeatIntervalMs: 0,
        connectTimeoutMs: 1_000,
        reconnectInitialDelayMs: 200,
      },
      factory,
    ).connect({ onConnectionState: lateState });
    expect(sockets).toHaveLength(3);
    vi.advanceTimersByTime(1_000);
    expect(sockets[2].closeCalls).toHaveLength(1);
    expect(sockets[2].closeCalls[0]?.code).toBe(4000);
    expect(lateState).toHaveBeenCalledWith('RECONNECTING');
    expect(vi.getTimerCount()).toBe(1);
    late.disconnect();
    expect(vi.getTimerCount()).toBe(0);
    vi.advanceTimersByTime(5_000);
    expect(sockets).toHaveLength(3);
    expect(lateState).toHaveBeenLastCalledWith('DISCONNECTED');
    expect(lateState.mock.calls.filter((call) => call[0] === 'RECONNECTING')).toHaveLength(1);
  });

  it('never trips the watchdog after disconnect, while CONNECTING, or when heartbeats are disabled', () => {
    vi.useFakeTimers();
    const sockets: FakeSocket[] = [];
    const factory: ArenaStreamSocketFactory = (url) => {
      const socket = new FakeSocket(url);
      sockets.push(socket);
      return socket;
    };

    // Still CONNECTING: no watchdog until open.
    const connectingState = vi.fn();
    const connecting = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-connecting',
        heartbeatIntervalMs: 1_000,
        connectTimeoutMs: 60_000,
        reconnectInitialDelayMs: 100,
      },
      factory,
    ).connect({ onConnectionState: connectingState });
    vi.advanceTimersByTime(10_000);
    expect(sockets).toHaveLength(1);
    expect(connectingState).not.toHaveBeenCalledWith('RECONNECTING');
    connecting.disconnect();

    // Opened then disconnected: watchdog timer is cleared.
    const disconnectedState = vi.fn();
    const disconnected = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-disconnect',
        heartbeatIntervalMs: 1_000,
        reconnectInitialDelayMs: 100,
      },
      factory,
    ).connect({ onConnectionState: disconnectedState });
    sockets[1].open();
    disconnected.disconnect();
    vi.advanceTimersByTime(10_000);
    expect(sockets).toHaveLength(2);
    expect(disconnectedState).not.toHaveBeenCalledWith('RECONNECTING');
    expect(disconnectedState).toHaveBeenLastCalledWith('DISCONNECTED');

    // heartbeatIntervalMs <= 0 disables both pings and the watchdog.
    const disabledState = vi.fn();
    const disabled = createArenaStreamClient(
      {
        realtimeBaseUrl: 'wss://sniped.example.test',
        accessToken: 'tok-disabled',
        heartbeatIntervalMs: 0,
        reconnectInitialDelayMs: 100,
      },
      factory,
    ).connect({ onConnectionState: disabledState });
    sockets[2].open();
    vi.advanceTimersByTime(60_000);
    expect(sockets).toHaveLength(3);
    expect(sockets[2].sent).toHaveLength(0);
    expect(disabledState).not.toHaveBeenCalledWith('RECONNECTING');
    disabled.disconnect();
  });
});

describe('PerpetualArena WebSocket/hTTP fallback', () => {
  it('pauses 250ms HTTP polling after the first WS snapshot and resumes polling on disconnect', async () => {
    const sockets: FakeSocket[] = [];
    class MockWebSocket extends FakeSocket {
      constructor(url: string) {
        super(url);
        sockets.push(this);
      }
    }
    vi.stubGlobal('WebSocket', MockWebSocket);

    const snap = makeSnapshot();
    const getRound = vi.fn().mockResolvedValue(snap);
    const client = {
      baseUrl: '',
      startRound: vi.fn().mockResolvedValue(snap),
      getRound,
      submitAction: vi.fn().mockResolvedValue(snap),
    } as unknown as ArenaApiClient;

    render(
      createElement(PerpetualArena, {
        client,
        accessToken: 'tok-ws',
        symbol: 'ETH-USDT',
        onUnauthorized: vi.fn(),
      }),
    );

    await waitFor(() => {
      expect(sockets.length).toBeGreaterThan(0);
    });
    expect(sockets[0].url).toContain('/api/v1/arena/stream?');
    expect(sockets[0].url).toContain('token=tok-ws');
    expect(sockets[0].url).toContain('symbol=ETH-USDT');
    expect(sockets[0].url).not.toContain('round_id=');

    act(() => {
      sockets[0].open();
      sockets[0].receive({ type: 'snapshot', round: snap });
    });

    // Let any in-flight poll settle, then confirm WS suppresses the 250ms poll.
    await new Promise((resolve) => setTimeout(resolve, 60));
    const callsAfterSnapshot = getRound.mock.calls.length;
    await new Promise((resolve) => setTimeout(resolve, 360));
    expect(getRound.mock.calls.length).toBe(callsAfterSnapshot);

    act(() => {
      sockets[0].closeFromServer();
    });

    await waitFor(
      () => {
        expect(getRound.mock.calls.length).toBeGreaterThan(callsAfterSnapshot);
      },
      { timeout: 1500 },
    );
  });
});
