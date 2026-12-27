export const DEFAULT_FEE_GROUP = 'A';
export const FEE_GROUP_TAKER_RATES: Readonly<Record<string, number>> = {
  A: 0.00015,
  B: 0.0002,
  C: 0.000065,
};
export const DEFAULT_TAKER_FEE_RATE = FEE_GROUP_TAKER_RATES[DEFAULT_FEE_GROUP];

export interface ArenaFeeMarketLike {
  readonly symbol: string;
  readonly fee_group?: string | null;
  readonly taker_fee_rate?: number | null;
}

export interface ArenaFeeRoundLike {
  readonly symbol?: string | null;
  readonly fee_group?: string | null;
  readonly taker_fee_rate?: number | null;
}

export interface ResolvedArenaFee {
  readonly feeGroup: string;
  readonly takerFeeRate: number;
  readonly feeBp: string;
}

function isFiniteRate(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value);
}

export function feeRateForGroup(group?: string | null): number {
  if (!group) return DEFAULT_TAKER_FEE_RATE;
  const normalized = group.trim().toUpperCase();
  return FEE_GROUP_TAKER_RATES[normalized] ?? DEFAULT_TAKER_FEE_RATE;
}

export function formatTakerFeeBp(rate: number): string {
  return (rate * 10000).toFixed(2).replace(/0+$/, '').replace(/\.$/, '');
}

/**
 * Resolve the active symbol fee from the displayed market roster first, then
 * from the authoritative round snapshot, and finally fall back to Group A.
 */
export function resolveActiveFee(
  symbol: string | null | undefined,
  round: ArenaFeeRoundLike | null | undefined,
  markets: readonly ArenaFeeMarketLike[],
): ResolvedArenaFee {
  const normalizedSymbol = (symbol ?? round?.symbol ?? '').trim().toUpperCase();
  const market = normalizedSymbol
    ? markets.find((item) => item.symbol.trim().toUpperCase() === normalizedSymbol)
    : undefined;
  const marketGroup = market?.fee_group?.trim().toUpperCase();
  const roundGroup = round?.fee_group?.trim().toUpperCase();
  const feeGroup = marketGroup || roundGroup || DEFAULT_FEE_GROUP;

  let takerFeeRate: number;
  if (market && isFiniteRate(market.taker_fee_rate)) {
    takerFeeRate = market.taker_fee_rate;
  } else if (round && isFiniteRate(round.taker_fee_rate)) {
    takerFeeRate = round.taker_fee_rate;
  } else {
    takerFeeRate = feeRateForGroup(feeGroup);
  }

  return {
    feeGroup,
    takerFeeRate,
    feeBp: formatTakerFeeBp(takerFeeRate),
  };
}

/**
 * Resolve taker fee for chart/fire-control consumers. Explicit overrides from
 * the parent (which already consulted the live market roster) win first.
 */
export function resolveTakerFeeRate(
  round: ArenaFeeRoundLike | null | undefined,
  override?: number | null,
): number {
  if (isFiniteRate(override)) return override;
  if (round && isFiniteRate(round.taker_fee_rate)) return round.taker_fee_rate;
  return feeRateForGroup(round?.fee_group ?? DEFAULT_FEE_GROUP);
}
