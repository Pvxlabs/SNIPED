import { normalizeApiBaseUrl, resolveApiBaseUrl } from './runtime-config.ts';

export type ArenaActionType =
  | 'LONG'
  | 'SHORT'
  | 'CLOSE'
  | 'EXTEND'
  | 'OVERDRIVE'
  | 'AEGIS'
  | 'FLIP'
  | 'LOCK';

export type ArenaRoundStatus = 'RUNNING' | 'WIN' | 'LOSS';
export type ArenaEndReason = 'TARGET_HIT' | 'LIQUIDATED' | 'TIME_UP' | null;
export type ArenaPositionSide = 'FLAT' | 'LONG' | 'SHORT';
export type ArenaSkillState = 'READY' | 'ACTIVE' | 'USED';
export type ArenaAgentMode = 'MANUAL' | 'S1_MICROFM' | 'S2_STRATEGIST' | 'DUAL';
export type ArenaDirectionalBias = 'BOTH' | 'LONG_ONLY' | 'SHORT_ONLY';
export type ArenaSmcZoneGate = 'ANY' | 'DISCOUNT_PREMIUM' | 'OB_OR_FVG';

export interface ArenaSkillSnapshot {
  readonly code: ArenaActionType;
  readonly name: string;
  readonly hotkey: string;
  readonly description: string;
  readonly status: ArenaSkillState;
  readonly remaining_seconds: number;
}

export interface ArenaTickPoint {
  readonly price: number;
  readonly open?: number;
  readonly high?: number;
  readonly low?: number;
  readonly close?: number;
  readonly flow: number;
  readonly volume?: number;
  readonly timestamp: string;
}

export interface ArenaEventItem {
  readonly id: string;
  readonly timestamp: string;
  readonly message: string;
  readonly tone: string;
}

export interface ArenaPlayerStats {
  readonly rounds_played: number;
  readonly wins: number;
  readonly losses: number;
  readonly win_streak: number;
  readonly cumulative_pnl: number;
  readonly cumulative_fees?: number;
}

export interface ArenaCandle {
  readonly open: number;
  readonly high: number;
  readonly low: number;
  readonly close: number;
  readonly volume: number;
  readonly flow: number;
  readonly timestamp: string;
  readonly ts_ns?: number;
  readonly bid?: number | null;
  readonly ask?: number | null;
  readonly bid_qty?: number | null;
  readonly ask_qty?: number | null;
}

export interface ArenaMarketDimensions {
  readonly trend: string;
  readonly volatility: string;
  readonly condition: string;
  readonly regime: string;
  readonly pressure: string;
}

export interface ArenaAgentIndicatorPoint {
  readonly timestamp: string;
  readonly value: number;
}

export interface ArenaAgentIndicatorSeries {
  readonly name: string;
  readonly actor: string;
  readonly color: string;
  readonly overlay: boolean;
  readonly latest: number;
  readonly points: readonly ArenaAgentIndicatorPoint[];
}

export interface ArenaRoundSnapshot {
  readonly round_id: string;
  readonly round_number: number;
  readonly symbol: string;
  readonly status: ArenaRoundStatus;
  readonly end_reason: ArenaEndReason;
  readonly initial_margin: number;
  readonly target_profit: number;
  readonly base_leverage: number;
  readonly effective_leverage: number;
  readonly duration_seconds: number;
  readonly remaining_seconds: number;
  readonly timer_active?: boolean;
  readonly balance: number;
  readonly unrealized_pnl: number;
  readonly equity: number;
  readonly net_pnl: number;
  readonly peak_pnl: number;
  readonly fee_group?: string;
  readonly taker_fee_rate?: number;
  readonly fees_paid?: number;
  readonly trade_count: number;
  readonly position_side: ArenaPositionSide;
  readonly position_stacks?: number;
  readonly entry_price: number | null;
  readonly liquidation_price: number | null;
  readonly target_price: number | null;
  readonly mark_price: number;
  readonly flow: number;
  readonly market_dimensions: ArenaMarketDimensions;
  readonly trailing_lock_armed: boolean;
  readonly trailing_peak_pnl: number | null;
  readonly skills: readonly ArenaSkillSnapshot[];
  readonly history: readonly ArenaTickPoint[];
  readonly events: readonly ArenaEventItem[];
  readonly stats: ArenaPlayerStats;
  readonly agent_indicators?: readonly ArenaAgentIndicatorSeries[];
}

export interface ArenaAgentPolicy {
  readonly policy_version: number;
  readonly updated_at: string;
  readonly updated_by: string;
  readonly note: string;
  readonly mode: ArenaAgentMode;
  readonly paused: boolean;
  readonly symbol: string;
  readonly initial_margin: 1 | 5 | 10;
  readonly base_leverage: 50 | 100 | 200;
  readonly directional_bias: ArenaDirectionalBias;
  readonly microfm_threshold: number;
  readonly min_fire_score: number;
  readonly smc_zone_gate: ArenaSmcZoneGate;
  readonly max_vol_bps: number;
  readonly combo_max_stacks: number;
  readonly tp_roe_pct: number;
  readonly sl_roe_pct: number;
  readonly aegis_roe_pct: number;
  readonly lock_arm_roe_pct: number;
  readonly overdrive_on_bos: boolean;
  readonly flip_on_choch: boolean;
  readonly auto_next_round: boolean;
}

export interface ArenaConditionalTriggers {
  readonly enabled: boolean;
  readonly actor: string;
  readonly note: string;
  readonly long_when: string | null;
  readonly short_when: string | null;
  readonly close_when: string | null;
  readonly flip_when: string | null;
  readonly overdrive_roe_pct: number | null;
  readonly lock_roe_pct: number | null;
  readonly aegis_roe_pct: number | null;
  readonly tp_roe_pct: number | null;
  readonly sl_roe_pct: number | null;
  readonly min_remaining_sec: number;
  readonly cooldown_sec: number;
  readonly auto_next_round: boolean;
  readonly indicator_formulas: Record<string, string>;
  readonly version: number;
  readonly updated_at: string | null;
  readonly last_fired_action: string | null;
  readonly last_fired_at: string | null;
}

export interface ArenaActiveRoundResponse {
  readonly round: ArenaRoundSnapshot | null;
  readonly policy: ArenaAgentPolicy;
  readonly triggers?: ArenaConditionalTriggers;
}

export interface MintArenaAgentKeyResponse {
  readonly api_key: string;
  readonly label: string;
  readonly expires_at: string;
  readonly scope: string;
}

export interface ArenaScoreboardGates {
  readonly samples_200: boolean;
  readonly days_3: boolean;
  readonly positive_ev: boolean;
  readonly positive_p05: boolean;
}

export interface ArenaScoreboardSymbolRow {
  readonly symbol: string;
  readonly fee_group?: string;
  readonly samples?: number;
  readonly target_samples?: number;
  readonly rounds: number;
  readonly wins: number;
  readonly losses: number;
  readonly trading_days?: number;
  readonly target_trading_days?: number;
  readonly win_rate_pct: number;
  readonly net_ev_usdt?: number;
  readonly net_ev_bp?: number;
  readonly bootstrap_p05_usdt?: number | null;
  readonly max_drawdown_pct?: number;
  readonly net_pnl_usdt: number;
  readonly avg_pnl_usdt: number;
  readonly best_trade_usdt: number;
  readonly worst_trade_usdt: number;
  readonly gates?: ArenaScoreboardGates | Record<string, unknown> | null;
  readonly status?: string;
}

export interface ArenaTradeHistoryRow {
  readonly round_number: number;
  readonly settled_at: string;
  readonly symbol: string;
  readonly direction: string;
  readonly outcome?: string;
  readonly end_reason: string;
  readonly hold_seconds: number;
  readonly mfe_pct: number;
  readonly mae_pct: number;
  readonly net_pnl_usdt: number;
  readonly actor: string;
}

export interface ArenaScoreboardResponse {
  readonly starting_bankroll_usdt: number;
  readonly account_equity_usdt: number;
  readonly cumulative_pnl_usdt: number;
  readonly roi_pct: number;
  readonly rounds_played: number;
  readonly wins: number;
  readonly losses: number;
  readonly win_rate_pct: number;
  readonly win_streak: number;
  readonly payoff_ratio?: number | null;
  readonly profit_factor?: number | null;
  readonly max_dd_pct?: number;
  readonly net_ev_usd?: number;
  readonly arenas: readonly ArenaScoreboardSymbolRow[];
  readonly trade_history: readonly ArenaTradeHistoryRow[];
}

export interface ArenaLeaderboardEntry {
  readonly rank: number;
  readonly user_id: string;
  readonly username: string;
  readonly display_name: string;
  readonly is_self: boolean;
  readonly initial_capital: number;
  readonly current_equity: number;
  readonly cumulative_net_pnl: number;
  readonly roi_pct: number;
  readonly total_rounds: number;
  readonly wins: number;
  readonly losses: number;
  readonly win_rate_pct: number;
  readonly payoff_ratio: number | null;
  readonly profit_factor: number | null;
  readonly max_dd_pct: number;
  readonly net_ev_usd: number;
  readonly active_arenas: number;
  readonly actor_tags: readonly string[];
  readonly last_settled_at: string | null;
}

export interface ArenaLeaderboardResponse {
  readonly updated_at: string;
  readonly total_players: number;
  readonly active_players: number;
  readonly entries: readonly ArenaLeaderboardEntry[];
}

export interface ArenaPlayerScoreboardResponse extends ArenaScoreboardResponse {
  readonly user_id: string;
  readonly username: string;
  readonly display_name: string;
  readonly is_self: boolean;
  readonly active_arenas: number;
  readonly actor_tags: readonly string[];
  readonly last_settled_at: string | null;
}

export interface ArenaAgentPolicyUpdateInput {
  readonly actor?: string;
  readonly reason?: string;
  readonly mode?: ArenaAgentMode;
  readonly paused?: boolean;
  readonly directional_bias?: ArenaDirectionalBias;
  readonly microfm_threshold?: number;
  readonly min_fire_score?: number;
  readonly smc_zone_gate?: ArenaSmcZoneGate;
  readonly tp_roe_pct?: number;
  readonly sl_roe_pct?: number;
  readonly aegis_roe_pct?: number;
  readonly lock_arm_roe_pct?: number;
  readonly overdrive_on_bos?: boolean;
  readonly flip_on_choch?: boolean;
  readonly auto_next_round?: boolean;
}

export class ArenaApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ArenaApiError';
    this.status = status;
  }
}

export class ArenaApiClient {
  readonly baseUrl: string;

  constructor(baseUrl: string) {
    this.baseUrl = normalizeApiBaseUrl(baseUrl);
  }

  private async request<T>(path: string, accessToken: string, init?: RequestInit): Promise<T> {
    return this.requestOptionalAuth<T>(path, accessToken, init);
  }

  private async requestOptionalAuth<T>(
    path: string,
    accessToken?: string | null,
    init?: RequestInit,
  ): Promise<T> {
    const cleanToken = accessToken?.trim();
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(cleanToken ? { Authorization: `Bearer ${cleanToken}` } : {}),
        ...(init?.headers ?? {}),
      },
    });
    if (!response.ok) {
      let detail = `Arena API failed with status ${response.status}.`;
      try {
        const body = (await response.json()) as { detail?: string };
        if (typeof body.detail === 'string' && body.detail.length > 0) {
          detail = body.detail;
        }
      } catch {
        // ignore JSON parse error
      }
      throw new ArenaApiError(response.status, detail);
    }
    return (await response.json()) as T;
  }

  startRound(
    symbol: string,
    accessToken: string,
    options?: { readonly initialMargin?: 1 | 5 | 10; readonly baseLeverage?: 50 | 100 | 200 },
  ): Promise<ArenaRoundSnapshot> {
    return this.request<ArenaRoundSnapshot>('/api/v1/arena/rounds', accessToken, {
      method: 'POST',
      body: JSON.stringify({
        symbol,
        initial_margin: options?.initialMargin ?? 10,
        base_leverage: options?.baseLeverage ?? 100,
      }),
    });
  }

  getRound(roundId: string, accessToken: string): Promise<ArenaRoundSnapshot> {
    return this.request<ArenaRoundSnapshot>(`/api/v1/arena/rounds/${roundId}`, accessToken);
  }

  getActiveRound(
    accessToken: string,
    autoStart = false,
    symbol?: string,
  ): Promise<ArenaActiveRoundResponse> {
    const params = new URLSearchParams({
      auto_start: autoStart ? 'true' : 'false',
    });
    const cleanSymbol = symbol?.trim();
    if (cleanSymbol) {
      params.set('symbol', cleanSymbol);
    }
    return this.request<ArenaActiveRoundResponse>(
      `/api/v1/arena/rounds/active?${params.toString()}`,
      accessToken,
    );
  }

  submitAction(
    roundId: string,
    actionType: ArenaActionType,
    accessToken: string,
  ): Promise<ArenaRoundSnapshot> {
    return this.request<ArenaRoundSnapshot>(
      `/api/v1/arena/rounds/${roundId}/action`,
      accessToken,
      {
        method: 'POST',
        body: JSON.stringify({ action_type: actionType }),
      },
    );
  }

  getStats(accessToken: string): Promise<ArenaPlayerStats> {
    return this.request<ArenaPlayerStats>('/api/v1/arena/stats', accessToken);
  }

  getScoreboard(accessToken: string, limit = 500): Promise<ArenaScoreboardResponse> {
    return this.request<ArenaScoreboardResponse>(
      `/api/v1/arena/scoreboard?limit=${limit}`,
      accessToken,
    );
  }

  getLeaderboard(accessToken?: string | null): Promise<ArenaLeaderboardResponse> {
    return this.requestOptionalAuth<ArenaLeaderboardResponse>(
      '/api/v1/arena/leaderboard',
      accessToken,
    );
  }

  getPlayerScoreboard(
    userId: string,
    accessToken?: string | null,
    limit = 500,
  ): Promise<ArenaPlayerScoreboardResponse> {
    const encodedId = encodeURIComponent(userId.trim());
    return this.requestOptionalAuth<ArenaPlayerScoreboardResponse>(
      `/api/v1/arena/leaderboard/${encodedId}/scoreboard?limit=${limit}`,
      accessToken,
    );
  }

  getCandles(
    symbol: string,
    tf: '1s' | '1m' | string = '1m',
    limit = 120,
  ): Promise<ArenaCandle[]> {
    const params = new URLSearchParams({
      symbol,
      tf,
      limit: String(limit),
    });
    return fetch(`${this.baseUrl}/api/v1/arena/candles?${params.toString()}`, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    }).then(async (response) => {
      if (!response.ok) {
        throw new ArenaApiError(response.status, `Candles fetch failed (${response.status})`);
      }
      const data = (await response.json()) as { candles?: ArenaCandle[] };
      return data.candles ?? [];
    });
  }

  getAgentPolicy(accessToken: string): Promise<ArenaAgentPolicy> {
    return this.request<ArenaAgentPolicy>('/api/v1/arena/agent/policy', accessToken);
  }

  updateAgentPolicy(
    patch: ArenaAgentPolicyUpdateInput,
    accessToken: string,
  ): Promise<ArenaAgentPolicy> {
    return this.request<ArenaAgentPolicy>('/api/v1/arena/agent/policy', accessToken, {
      method: 'PUT',
      body: JSON.stringify(patch),
    });
  }

  issueAgentKey(
    accessToken: string,
    label = 'ARENA_DUAL_AGENT',
    ttlDays = 30,
  ): Promise<MintArenaAgentKeyResponse> {
    return this.request<MintArenaAgentKeyResponse>('/api/v1/arena/agent/key', accessToken, {
      method: 'POST',
      body: JSON.stringify({ label, ttl_days: ttlDays }),
    });
  }

  clearAgentTriggers(accessToken: string): Promise<ArenaConditionalTriggers> {
    return this.request<ArenaConditionalTriggers>('/api/v1/arena/agent/triggers', accessToken, {
      method: 'DELETE',
    });
  }
}

export function createArenaApiClient(baseUrl: string): ArenaApiClient {
  return new ArenaApiClient(baseUrl);
}

export interface ArenaMarketSummary {
  readonly symbol: string;
  readonly category: 'CRYPTO' | 'RWA';
  readonly fee_group: string;
  readonly taker_fee_rate: number;
  readonly taker_fee_bps: number;
  readonly round_trip_fee_bps: number;
  readonly mark_price: number | null;
  readonly change_60s_pct: number | null;
  readonly vol_60s_bps: number | null;
  readonly vol_5m_bps?: number | null;
  readonly volume_60s_usdt: number | null;
  readonly available: boolean;
}

export async function fetchArenaMarkets(
  accessToken: string,
  baseUrl?: string,
): Promise<ArenaMarketSummary[]> {
  const base =
    baseUrl !== undefined ? normalizeApiBaseUrl(baseUrl) : resolveApiBaseUrl();
  const res = await fetch(`${base}/api/v1/arena/markets`, {
    method: 'GET',
    headers: { Authorization: `Bearer ${accessToken}` },
  });
  if (!res.ok) {
    throw new Error(`Markets fetch failed (${res.status})`);
  }
  const data = (await res.json()) as { markets?: ArenaMarketSummary[] };
  return data.markets ?? [];
}

export async function getCandles(
  symbol: string,
  tf: '1s' | '1m' | string = '1m',
  limit = 120,
  options?: { readonly accessToken?: string | null; readonly baseUrl?: string },
): Promise<ArenaCandle[]> {
  const base =
    options?.baseUrl !== undefined
      ? normalizeApiBaseUrl(options.baseUrl)
      : resolveApiBaseUrl();
  const params = new URLSearchParams({ symbol, tf, limit: String(limit) });
  const res = await fetch(`${base}/api/v1/arena/candles?${params.toString()}`, {
    method: 'GET',
    headers: {
      Accept: 'application/json',
      ...(options?.accessToken ? { Authorization: `Bearer ${options.accessToken}` } : {}),
    },
  });
  if (!res.ok) {
    throw new Error(`Candles fetch failed (${res.status})`);
  }
  const data = (await res.json()) as { candles?: ArenaCandle[] };
  return data.candles ?? [];
}

export async function fetchArenaCandles(
  symbol: string,
  tf: '1s' | '1m' | string = '1m',
  limit = 120,
  accessToken?: string | null,
): Promise<ArenaCandle[]> {
  return getCandles(symbol, tf, limit, { accessToken });
}
