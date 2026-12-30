import { resolveRealtimeBaseUrl } from './runtime-config.ts';
import type {
  ArenaEventItem,
  ArenaRoundSnapshot,
  ArenaTickPoint,
} from './arena-client.ts';

export const MAX_ARENA_HISTORY_BARS = 300;
export const MAX_ARENA_EVENTS = 100;
export const ARENA_STREAM_HEARTBEAT_MS = 15_000;

export interface ArenaStreamDeltaState
  extends Partial<Omit<ArenaRoundSnapshot, 'history' | 'events'>> {
  readonly new_events?: readonly ArenaEventItem[];
}

export interface ArenaStreamSnapshotFrame {
  readonly type: 'snapshot';
  readonly round: ArenaRoundSnapshot;
}

export interface ArenaStreamDeltaFrame {
  readonly type: 'delta';
  readonly round_id: string;
  readonly bar: ArenaTickPoint | null;
  readonly prev_bar: ArenaTickPoint | null;
  readonly state: ArenaStreamDeltaState;
}

export interface ArenaStreamPongFrame {
  readonly type: 'pong';
}

export type ArenaStreamServerFrame =
  | ArenaStreamSnapshotFrame
  | ArenaStreamDeltaFrame
  | ArenaStreamPongFrame;

/**
 * Apply one M2 incremental frame (`delta`) to the last authoritative snapshot.
 *
 * - `prev_bar` finalizes/overwrites the previous 1s bar matched by timestamp.
 * - `bar` upserts the current 1s bar at the tail, trimming history to 300 bars.
 * - `state` merges position/timer/equity/skills/dimensions/stats fields.
 * - `state.new_events` is deduplicated by event id and appended to `events`,
 *   trimming the oldest entries so the newest tail stays within 100 events.
 */
export function applyArenaStreamDelta(
  prev: ArenaRoundSnapshot,
  delta: ArenaStreamDeltaFrame,
): ArenaRoundSnapshot {
  if (delta.round_id && prev.round_id !== delta.round_id) {
    return prev;
  }

  let history = prev.history.slice();

  if (delta.prev_bar) {
    const prevIndex = history.findIndex(
      (point) => point.timestamp === delta.prev_bar?.timestamp,
    );
    if (prevIndex >= 0) {
      history[prevIndex] = delta.prev_bar;
    }
  }

  if (delta.bar) {
    const barIndex = history.findIndex((point) => point.timestamp === delta.bar?.timestamp);
    if (barIndex >= 0) {
      history[barIndex] = delta.bar;
    } else {
      history.push(delta.bar);
    }
  }

  if (history.length > MAX_ARENA_HISTORY_BARS) {
    history = history.slice(history.length - MAX_ARENA_HISTORY_BARS);
  }

  let events = prev.events.slice();
  const seenEvents = new Set(events.map((event) => event.id));
  for (const event of delta.state.new_events ?? []) {
    if (seenEvents.has(event.id)) continue;
    seenEvents.add(event.id);
    events.push(event);
  }
  if (events.length > MAX_ARENA_EVENTS) {
    events = events.slice(events.length - MAX_ARENA_EVENTS);
  }

  const merged: Record<string, unknown> = { ...prev };
  for (const [key, value] of Object.entries(delta.state)) {
    if (key === 'new_events' || value === undefined) continue;
    merged[key] = value;
  }
  merged.history = history;
  merged.events = events;
  return merged as unknown as ArenaRoundSnapshot;
}

export interface ArenaStreamUrlOptions {
  readonly accessToken: string;
  readonly symbol?: string | null;
  readonly roundId?: string | null;
}

export function createArenaStreamUrl(
  realtimeBaseUrl: string,
  options: ArenaStreamUrlOptions,
): string {
  const raw = realtimeBaseUrl.trim().replace(/\/+$/, '');
  const base = raw.length === 0 || raw === '/' ? resolveRealtimeBaseUrl() : raw;
  if (base.length === 0) {
    throw new Error('Realtime base URL is required.');
  }
  const normalizedBase = base.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:');
  if (!/^wss?:\/\//i.test(normalizedBase)) {
    throw new Error('Realtime base URL must use ws, wss, http, or https.');
  }
  const params = new URLSearchParams();
  params.set('token', options.accessToken);
  const symbol = options.symbol?.trim();
  if (symbol) params.set('symbol', symbol);
  const roundId = options.roundId?.trim();
  if (roundId) params.set('round_id', roundId);
  return `${normalizedBase}/api/v1/arena/stream?${params.toString()}`;
}

export interface ArenaStreamSocketMessageEvent {
  readonly data: unknown;
}

export interface ArenaStreamSocketCloseEvent {
  readonly code: number;
  readonly reason: string;
}

export interface ArenaStreamSocket {
  onopen: (() => void) | null;
  onmessage: ((event: ArenaStreamSocketMessageEvent) => void) | null;
  onerror: (() => void) | null;
  onclose: ((event: ArenaStreamSocketCloseEvent) => void) | null;
  send(data: string): void;
  close(code?: number, reason?: string): void;
}

export type ArenaStreamSocketFactory = (url: string) => ArenaStreamSocket;

export type ArenaStreamConnectionState =
  | 'CONNECTING'
  | 'CONNECTED'
  | 'RECONNECTING'
  | 'DISCONNECTED';

export interface ArenaStreamClientConfig {
  readonly realtimeBaseUrl: string;
  readonly accessToken: string;
  readonly symbol?: string | null;
  readonly roundId?: string | null;
  readonly heartbeatIntervalMs?: number;
  readonly connectTimeoutMs?: number;
  readonly reconnectInitialDelayMs?: number;
  readonly reconnectMaximumDelayMs?: number;
  readonly socketFactory?: ArenaStreamSocketFactory;
}

export interface ArenaStreamHandlers {
  readonly onSnapshot?: (round: ArenaRoundSnapshot) => void;
  readonly onDelta?: (delta: ArenaStreamDeltaFrame) => void;
  readonly onPong?: () => void;
  readonly onConnectionState?: (state: ArenaStreamConnectionState) => void;
  readonly onError?: (message: string) => void;
}

export interface ArenaStreamConnection {
  disconnect(): void;
}

export function createBrowserArenaStreamSocketFactory(): ArenaStreamSocketFactory {
  return (url) => new WebSocket(url) as unknown as ArenaStreamSocket;
}

function parseSocketPayload(data: unknown): unknown {
  if (typeof data === 'string') {
    return JSON.parse(data);
  }
  if (data instanceof ArrayBuffer) {
    const text = new TextDecoder().decode(data);
    return JSON.parse(text);
  }
  if (ArrayBuffer.isView(data)) {
    const text = new TextDecoder().decode(data);
    return JSON.parse(text);
  }
  if (typeof data === 'object' && data !== null) {
    return data;
  }
  throw new Error('Unsupported arena stream payload.');
}

export function parseArenaStreamFrame(value: unknown): ArenaStreamServerFrame | null {
  if (typeof value !== 'object' || value === null) return null;
  const record = value as Record<string, unknown>;
  const type = record.type;
  if (type === 'snapshot') {
    const round = record.round;
    if (typeof round !== 'object' || round === null) return null;
    if (typeof (round as Record<string, unknown>).round_id !== 'string') return null;
    return record as unknown as ArenaStreamSnapshotFrame;
  }
  if (type === 'delta') {
    if (typeof record.round_id !== 'string') return null;
    if (typeof record.state !== 'object' || record.state === null) return null;
    return record as unknown as ArenaStreamDeltaFrame;
  }
  if (type === 'pong') {
    return { type: 'pong' };
  }
  return null;
}

export function createArenaStreamClient(
  config: ArenaStreamClientConfig,
  socketFactory?: ArenaStreamSocketFactory,
): ArenaStreamClient {
  return new ArenaStreamClient(config, socketFactory);
}

export class ArenaStreamClient {
  private readonly heartbeatIntervalMs: number;
  private readonly connectTimeoutMs: number;
  private readonly reconnectInitialDelayMs: number;
  private readonly reconnectMaximumDelayMs: number;
  private readonly socketFactory: ArenaStreamSocketFactory;

  constructor(
    private readonly config: ArenaStreamClientConfig,
    socketFactory?: ArenaStreamSocketFactory,
  ) {
    this.heartbeatIntervalMs = config.heartbeatIntervalMs ?? ARENA_STREAM_HEARTBEAT_MS;
    this.connectTimeoutMs =
      config.connectTimeoutMs ?? Math.max(this.heartbeatIntervalMs, 8_000);
    this.reconnectInitialDelayMs = config.reconnectInitialDelayMs ?? 500;
    this.reconnectMaximumDelayMs = config.reconnectMaximumDelayMs ?? 8_000;
    this.socketFactory =
      socketFactory ??
      config.socketFactory ??
      createBrowserArenaStreamSocketFactory();
  }

  connect(handlers: ArenaStreamHandlers): ArenaStreamConnection {
    return new ManagedArenaStreamConnection(
      createArenaStreamUrl(this.config.realtimeBaseUrl, {
        accessToken: this.config.accessToken,
        symbol: this.config.symbol,
        roundId: this.config.roundId,
      }),
      this.socketFactory,
      handlers,
      this.heartbeatIntervalMs,
      this.connectTimeoutMs,
      this.reconnectInitialDelayMs,
      this.reconnectMaximumDelayMs,
    );
  }
}

class ManagedArenaStreamConnection implements ArenaStreamConnection {
  private socket: ArenaStreamSocket | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private connectTimeoutTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private heartbeatWatchdogTimer: ReturnType<typeof setTimeout> | null = null;
  private reconnectAttempt = 0;
  private disconnected = false;

  constructor(
    private readonly url: string,
    private readonly socketFactory: ArenaStreamSocketFactory,
    private readonly handlers: ArenaStreamHandlers,
    private readonly heartbeatIntervalMs: number,
    private readonly connectTimeoutMs: number,
    private readonly reconnectInitialDelayMs: number,
    private readonly reconnectMaximumDelayMs: number,
  ) {
    this.open('CONNECTING');
  }

  disconnect(): void {
    this.disconnected = true;
    this.clearReconnectTimer();
    this.clearConnectTimeoutTimer();
    this.clearHeartbeatTimer();
    this.clearHeartbeatWatchdog();
    const socket = this.socket;
    this.socket = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      try {
        socket.close(1000, 'Client disconnected.');
      } catch {
        // Socket may already be closed.
      }
    }
    this.handlers.onConnectionState?.('DISCONNECTED');
  }

  private open(state: ArenaStreamConnectionState): void {
    if (this.disconnected) return;
    this.clearConnectTimeoutTimer();
    this.handlers.onConnectionState?.(state);
    let socket: ArenaStreamSocket;
    try {
      socket = this.socketFactory(this.url);
    } catch (error) {
      this.handlers.onError?.(
        error instanceof Error ? error.message : 'Arena stream connection failed.',
      );
      this.scheduleReconnect();
      return;
    }
    this.socket = socket;
    this.armConnectTimeout(socket);

    socket.onopen = () => {
      if (this.disconnected || socket !== this.socket) return;
      this.clearConnectTimeoutTimer();
      this.reconnectAttempt = 0;
      this.handlers.onConnectionState?.('CONNECTED');
      this.startHeartbeat();
    };

    socket.onmessage = (event) => {
      if (this.disconnected || socket !== this.socket) return;
      this.armHeartbeatWatchdog();
      this.handleMessage(event.data);
    };

    socket.onerror = () => {
      if (this.disconnected || socket !== this.socket) return;
      this.handlers.onError?.('Arena stream connection error.');
    };

    socket.onclose = () => {
      if (this.disconnected || socket !== this.socket) return;
      this.socket = null;
      this.clearConnectTimeoutTimer();
      this.clearHeartbeatTimer();
      this.clearHeartbeatWatchdog();
      this.scheduleReconnect();
    };
  }

  private handleMessage(raw: unknown): void {
    let frame: ArenaStreamServerFrame | null;
    try {
      frame = parseArenaStreamFrame(parseSocketPayload(raw));
    } catch {
      this.handlers.onError?.('Invalid arena stream frame.');
      return;
    }
    if (!frame) return;
    if (frame.type === 'snapshot') {
      this.handlers.onSnapshot?.(frame.round);
      return;
    }
    if (frame.type === 'delta') {
      this.handlers.onDelta?.(frame);
      return;
    }
    this.handlers.onPong?.();
  }

  private armConnectTimeout(socket: ArenaStreamSocket): void {
    this.clearConnectTimeoutTimer();
    if (this.disconnected || this.connectTimeoutMs <= 0) return;
    this.connectTimeoutTimer = setTimeout(() => {
      this.connectTimeoutTimer = null;
      if (this.disconnected || socket !== this.socket) return;
      this.socket = null;
      this.clearHeartbeatTimer();
      this.clearHeartbeatWatchdog();
      this.detachAndCloseSocket(socket, 'Connection timeout.');
      this.scheduleReconnect();
    }, this.connectTimeoutMs);
  }

  private startHeartbeat(): void {
    this.clearHeartbeatTimer();
    this.clearHeartbeatWatchdog();
    if (this.heartbeatIntervalMs <= 0) return;
    this.armHeartbeatWatchdog();
    this.heartbeatTimer = setInterval(() => {
      if (this.disconnected || !this.socket) return;
      try {
        this.socket.send(JSON.stringify({ type: 'ping' }));
      } catch {
        // onclose/onerror will advance reconnection.
      }
    }, this.heartbeatIntervalMs);
  }

  private armHeartbeatWatchdog(): void {
    this.clearHeartbeatWatchdog();
    if (
      this.disconnected ||
      !this.socket ||
      this.heartbeatIntervalMs <= 0
    ) {
      return;
    }
    this.heartbeatWatchdogTimer = setTimeout(() => {
      this.heartbeatWatchdogTimer = null;
      if (this.disconnected || !this.socket) return;
      const staleSocket = this.socket;
      this.socket = null;
      this.clearHeartbeatTimer();
      this.detachAndCloseSocket(staleSocket, 'Heartbeat timeout.');
      this.scheduleReconnect();
    }, this.heartbeatIntervalMs * 2);
  }

  private detachAndCloseSocket(socket: ArenaStreamSocket, reason: string): void {
    socket.onopen = null;
    socket.onmessage = null;
    socket.onerror = null;
    socket.onclose = null;
    try {
      socket.close(4000, reason);
    } catch {
      // Socket may already be closed.
    }
  }

  private clearConnectTimeoutTimer(): void {
    if (this.connectTimeoutTimer !== null) {
      clearTimeout(this.connectTimeoutTimer);
      this.connectTimeoutTimer = null;
    }
  }

  private clearHeartbeatTimer(): void {
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private clearHeartbeatWatchdog(): void {
    if (this.heartbeatWatchdogTimer !== null) {
      clearTimeout(this.heartbeatWatchdogTimer);
      this.heartbeatWatchdogTimer = null;
    }
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private scheduleReconnect(): void {
    if (this.disconnected) return;
    this.clearReconnectTimer();
    const delay = Math.min(
      this.reconnectInitialDelayMs * 2 ** this.reconnectAttempt,
      this.reconnectMaximumDelayMs,
    );
    this.reconnectAttempt += 1;
    this.handlers.onConnectionState?.('RECONNECTING');
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.disconnected) {
        this.open('RECONNECTING');
      }
    }, delay);
  }
}
