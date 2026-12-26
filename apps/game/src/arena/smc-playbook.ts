import type {
  SmcComputationResult,
  SmcEqualHighLow,
  SmcFairValueGapBox,
  SmcInputBar,
  SmcOrderBlockBox,
  SmcStructureLine,
  SmcSwingPointLabel,
  SmcTrailingSwingLevel,
  SmcZoneBox,
} from './smart-money-concepts.ts';

/** Zones with fillPct >= 0.35 are treated as MITIGATED (consumed) for scalping. */
export const SMC_MITIGATED_FILL_PCT = 0.35;

/** Extreme Dealing Range quantile thresholds for chasing / passive risk alerts. */
export const SMC_EXTREME_DISCOUNT_PCT = 22;
export const SMC_EXTREME_PREMIUM_PCT = 78;

export type SmcPlaybookBias = 'bullish' | 'bearish' | 'neutral';
export type SmcTone = 'bullish' | 'bearish' | 'warning' | 'neutral';

export interface SmcPlaybookStep {
  readonly index: 1 | 2 | 3 | 4;
  readonly key: 'SWEEP_TREND' | 'DISPLACEMENT' | 'POI_RETEST' | 'FLOW_TRIGGER';
  readonly label:
    | '① SWEEP / TREND'
    | '② DISPLACEMENT'
    | '③ POI RETEST'
    | '④ FLOW TRIGGER';
  readonly active: boolean;
  readonly detail: string;
}

export interface SmcPlaybookEvaluation {
  readonly isCompression: boolean;
  readonly bias: SmcPlaybookBias;
  readonly statusLabel: string;
  readonly summary: string;
  readonly activeStepCount: 0 | 1 | 2 | 3 | 4;
  readonly dealingRangePct: number | null;
  readonly equilibriumPrice: number | null;
  readonly steps: readonly [
    SmcPlaybookStep,
    SmcPlaybookStep,
    SmcPlaybookStep,
    SmcPlaybookStep,
  ];
}

export interface SmcPlaybookInput {
  readonly smcResult: SmcComputationResult | null;
  readonly bars?: readonly SmcInputBar[];
  readonly markPrice: number;
  readonly flow1s?: number;
  readonly delta15s?: number;
  readonly tickSize?: number;
}

export type SmcInspectorTargetKind =
  | 'SWEEP'
  | 'EQH'
  | 'EQL'
  | 'BOS'
  | 'CHOCH'
  | 'STRONG_HIGH'
  | 'STRONG_LOW'
  | 'WEAK_HIGH'
  | 'WEAK_LOW'
  | 'OB_FRESH'
  | 'OB_MITIGATED'
  | 'FVG_FRESH'
  | 'FVG_MITIGATED'
  | 'RANGE_PREMIUM'
  | 'RANGE_EQUILIBRIUM'
  | 'RANGE_DISCOUNT'
  | 'RANGE_COMPRESSION';

export interface SmcHoverInspection {
  readonly kind: SmcInspectorTargetKind;
  readonly badge: string;
  readonly title: string;
  readonly logic: string;
  readonly invalidation: string;
  readonly tone: SmcTone;
}

export interface SmcHoverInspectQuery {
  readonly smcResult: SmcComputationResult | null;
  readonly bars?: readonly SmcInputBar[];
  readonly candleIndex: number;
  readonly price: number;
  readonly priceTolerance: number;
  readonly indexTolerance?: number;
  readonly visibleStart?: number;
  readonly lastCandleIndex?: number;
  readonly combatFxEnabled?: boolean;
}

export type SmcGuardTone = 'favorable' | 'warning' | 'danger' | 'neutral';

export interface SmcPreTradeGuard {
  readonly badge: string;
  readonly summary: string;
  readonly tone: SmcGuardTone;
  readonly dealingRangePct: number | null;
  readonly equilibriumPrice: number | null;
  readonly referencePoiPrice: number | null;
  readonly protectionPrice: number | null;
}

export interface SmcPreTradeGuardInput {
  readonly status: 'RUNNING' | 'WIN' | 'LOSS' | string;
  readonly positionSide: 'FLAT' | 'LONG' | 'SHORT';
  readonly hoveredSide: 'LONG' | 'SHORT' | null;
  readonly smcResult: SmcComputationResult | null;
  readonly bars?: readonly SmcInputBar[];
  readonly markPrice: number;
  readonly tickSize?: number;
}

export interface SmcEntrySnapshot {
  readonly roundId: string;
  readonly side: 'LONG' | 'SHORT';
  readonly entryPrice: number;
  readonly isCompression: boolean;
  readonly dealingRangePct: number | null;
  readonly equilibriumPrice: number | null;
  readonly inFavorableHalf: boolean;
  readonly touchingFreshPoi: boolean;
  readonly nearestFreshPoiPrice: number | null;
  readonly isStructureAligned: boolean;
  readonly isCounterTrendKnife: boolean;
  readonly hasRecentSweep: boolean;
  readonly hasConfirmedStructure: boolean;
  readonly flow1s: number;
  readonly delta15s: number;
  readonly isFlowDivergent: boolean;
}

export type SmcExecutionGradeCode = 'A' | 'B' | 'C' | 'NO_FIRE';

export interface SmcExecutionGrade {
  readonly grade: SmcExecutionGradeCode;
  readonly label:
    | 'GRADE A · 教科书狙击'
    | 'GRADE B · 动量追击'
    | 'GRADE C · 流动性燃料'
    | 'NO FIRE · 纪律观望';
  readonly summary: string;
  readonly tone: 'grade-a' | 'grade-b' | 'grade-c' | 'no-fire';
}

export interface SmcRoundGradeInput {
  readonly status: 'WIN' | 'LOSS' | string;
  readonly tradeCount: number;
  readonly netPnl?: number;
  readonly firstEntry: SmcEntrySnapshot | null;
  readonly wasMostlyCompression?: boolean;
  readonly fallbackSmcResult?: SmcComputationResult | null;
}

export function fmtSmcPrice(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '--';
  const abs = Math.abs(value);
  if (abs >= 1000) {
    return `$${value.toLocaleString('en-US', {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    })}`;
  }
  if (abs >= 10) return `$${value.toFixed(2)}`;
  return `$${value.toFixed(4)}`;
}

export function inferSmcTickSize(
  bars: readonly SmcInputBar[] | undefined,
  refPrice: number,
): number {
  let minStep = Infinity;
  const consider = (a: number, b: number) => {
    if (!Number.isFinite(a) || !Number.isFinite(b)) return;
    const d = Math.abs(a - b);
    if (d > 1e-6 && d < minStep) minStep = d;
  };
  if (bars && bars.length > 0) {
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const levels = [b.open, b.high, b.low, b.close];
      for (let x = 0; x < levels.length; x++) {
        for (let y = x + 1; y < levels.length; y++) {
          consider(levels[x], levels[y]);
        }
      }
      if (i > 0) {
        const prev = bars[i - 1];
        consider(b.close, prev.close);
        consider(b.high, prev.high);
        consider(b.low, prev.low);
      }
    }
  }
  if (Number.isFinite(minStep)) return minStep;
  const fallback = Math.abs(refPrice) * 0.0001;
  return Number.isFinite(fallback) && fallback > 0 ? fallback : 1e-4;
}

interface DealingRangeSnapshot {
  readonly top: number;
  readonly bottom: number;
  readonly equilibrium: number;
  readonly pct: number;
}

function resolveDealingRange(
  smcResult: SmcComputationResult,
  bars: readonly SmcInputBar[] | undefined,
  price: number,
): DealingRangeSnapshot | null {
  let top: number | null = null;
  let bottom: number | null = null;

  const topSwing = smcResult.trailingSwings.find((sw) => sw.kind === 'top');
  const botSwing = smcResult.trailingSwings.find((sw) => sw.kind === 'bottom');
  if (topSwing && botSwing && topSwing.price > botSwing.price) {
    top = topSwing.price;
    bottom = botSwing.price;
  }

  if (top === null || bottom === null) {
    const prem = smcResult.premiumDiscountZones.find((z) => z.kind === 'Premium');
    const disc = smcResult.premiumDiscountZones.find((z) => z.kind === 'Discount');
    if (prem && disc && prem.top > disc.bottom) {
      top = prem.top;
      bottom = disc.bottom;
    }
  }

  if ((top === null || bottom === null) && bars && bars.length >= 2) {
    const windowBars = bars.slice(-36);
    let hi = -Infinity;
    let lo = Infinity;
    for (const b of windowBars) {
      if (b.high > hi) hi = b.high;
      if (b.low < lo) lo = b.low;
    }
    if (Number.isFinite(hi) && Number.isFinite(lo) && hi > lo) {
      top = hi;
      bottom = lo;
    }
  }

  if (top === null || bottom === null || top <= bottom) {
    return null;
  }

  const span = top - bottom;
  const equilibrium = 0.5 * (top + bottom);
  const rawPct = ((price - bottom) / span) * 100;
  const pct = Math.max(0, Math.min(100, rawPct));
  return { top, bottom, equilibrium, pct };
}

function isEffectiveCompression(
  smcResult: SmcComputationResult,
  range: DealingRangeSnapshot | null,
): boolean {
  if (smcResult.isCompression) return true;
  const minSpan = smcResult.minStructSpan ?? 0;
  return Boolean(minSpan > 0 && range !== null && range.top - range.bottom < minSpan);
}

function computeRollingFlow(
  bars: readonly SmcInputBar[] | undefined,
  flow1sOverride?: number,
  delta15sOverride?: number,
): { readonly flow1s: number; readonly delta15s: number } {
  const latestBarFlow =
    bars && bars.length > 0 ? (bars[bars.length - 1]?.flow ?? 0) : 0;
  const flow1s =
    flow1sOverride !== undefined && Number.isFinite(flow1sOverride)
      ? flow1sOverride
      : latestBarFlow;

  if (delta15sOverride !== undefined && Number.isFinite(delta15sOverride)) {
    return { flow1s, delta15s: delta15sOverride };
  }

  if (!bars || bars.length === 0) {
    return { flow1s, delta15s: flow1s };
  }

  const win15 = bars.slice(-15);
  let weighted = 0;
  let totalVol = 0;
  for (const b of win15) {
    const f = b.flow ?? 0;
    const v = b.volume !== undefined ? Math.max(0, b.volume) : Math.max(0.05, Math.abs(f) * 10);
    weighted += f * v;
    totalVol += v;
  }
  const delta15s = totalVol > 0 ? weighted / totalVol : flow1s;
  return { flow1s, delta15s };
}

function collectSweeps(smcResult: SmcComputationResult): readonly SmcSwingPointLabel[] {
  if (smcResult.sweepPoints && smcResult.sweepPoints.length > 0) {
    return smcResult.sweepPoints;
  }
  return smcResult.swingPoints.filter((sp) => sp.tag === 'SWEEP');
}

/**
 * Verify that a structure break is backed by a real candle body close beyond
 * the broken pivot level (never a pure wick pierce) and meets minimum displacement.
 */
function isBodyCloseConfirmedStructure(
  st: SmcStructureLine,
  bars: readonly SmcInputBar[] | undefined,
  minStructSpan: number | undefined,
): boolean {
  if (!bars || bars.length === 0) {
    return true;
  }
  if (st.x2Index < 0 || st.x2Index >= bars.length) {
    return false;
  }
  const breakBar = bars[st.x2Index];
  if (!breakBar) return false;

  if (st.bias === 'bullish') {
    if (!(breakBar.close > st.price)) return false;
  } else {
    if (!(breakBar.close < st.price)) return false;
  }

  const reqSpan = minStructSpan && minStructSpan > 0 ? minStructSpan * 0.6 : 0;
  if (reqSpan > 0) {
    const startIdx = Math.max(0, Math.min(st.x1Index, st.x2Index));
    let reverseExtreme = st.bias === 'bullish' ? Infinity : -Infinity;
    for (let k = startIdx; k <= st.x2Index; k++) {
      const b = bars[k];
      if (!b) continue;
      if (st.bias === 'bullish') {
        reverseExtreme = Math.min(reverseExtreme, b.low);
      } else {
        reverseExtreme = Math.max(reverseExtreme, b.high);
      }
    }
    const bodyDisplacement =
      st.bias === 'bullish'
        ? breakBar.close - reverseExtreme
        : reverseExtreme - breakBar.close;
    if (bodyDisplacement < reqSpan - 1e-9) {
      return false;
    }
  }
  return true;
}

function distanceToZone(price: number, bottom: number, top: number): number {
  const lo = Math.min(bottom, top);
  const hi = Math.max(bottom, top);
  if (price >= lo && price <= hi) return 0;
  return Math.min(Math.abs(price - lo), Math.abs(price - hi));
}

interface FreshPoiMatch {
  readonly kind: 'OB' | 'FVG';
  readonly refPrice: number;
  readonly distance: number;
}

function findFreshPoiForDirection(
  smcResult: SmcComputationResult,
  dir: 'bullish' | 'bearish',
  price: number,
  maxProximity: number,
): { readonly touching: FreshPoiMatch | null; readonly nearestPrice: number | null } {
  let bestTouching: FreshPoiMatch | null = null;
  let nearestPrice: number | null = null;
  let nearestDist = Infinity;

  const allObs = [...smcResult.swingOrderBlocks, ...smcResult.internalOrderBlocks];
  for (const ob of allObs) {
    if (ob.bias !== dir || ob.fillPct >= SMC_MITIGATED_FILL_PCT) continue;
    const dist = distanceToZone(price, ob.bottom, ob.top);
    const refEdge = dir === 'bullish' ? ob.top : ob.bottom;
    if (dist < nearestDist) {
      nearestDist = dist;
      nearestPrice = price >= ob.bottom && price <= ob.top ? price : refEdge;
    }
    if (dist <= maxProximity && (!bestTouching || dist < bestTouching.distance)) {
      bestTouching = { kind: 'OB', refPrice: refEdge, distance: dist };
    }
  }

  for (const fvg of smcResult.fairValueGaps) {
    if (fvg.bias !== dir || fvg.fillPct >= SMC_MITIGATED_FILL_PCT) continue;
    const zoneDist = distanceToZone(price, fvg.bottom, fvg.top);
    const ceDist = Math.abs(price - fvg.mid);
    const dist = Math.min(zoneDist, ceDist);
    if (dist < nearestDist) {
      nearestDist = dist;
      nearestPrice = fvg.mid;
    }
    if (dist <= maxProximity && (!bestTouching || dist < bestTouching.distance)) {
      bestTouching = { kind: 'FVG', refPrice: fvg.mid, distance: dist };
    }
  }

  return { touching: bestTouching, nearestPrice };
}

interface DirectionalChainResult {
  readonly dir: 'bullish' | 'bearish';
  readonly step1: boolean;
  readonly step2: boolean;
  readonly step3: boolean;
  readonly step4: boolean;
  readonly count: 0 | 1 | 2 | 3 | 4;
  readonly step1Detail: string;
  readonly step2Detail: string;
  readonly step3Detail: string;
  readonly step4Detail: string;
  readonly latestSignalBar: number;
  readonly hasRecentSweep: boolean;
  readonly hasConfirmedStructure: boolean;
}

function evaluateDirectionalChain(
  dir: 'bullish' | 'bearish',
  smcResult: SmcComputationResult,
  bars: readonly SmcInputBar[] | undefined,
  markPrice: number,
  range: DealingRangeSnapshot | null,
  maxProximity: number,
  flow1s: number,
  delta15s: number,
): DirectionalChainResult {
  const dirSign = dir === 'bullish' ? 1 : -1;
  const oppSign = dir === 'bullish' ? -1 : 1;
  const lastIdx = bars && bars.length > 0 ? bars.length - 1 : -1;
  const sweepLookback = 45;
  const structLookback = 60;

  const sweeps = collectSweeps(smcResult).filter(
    (sp) =>
      sp.bias === dir &&
      (lastIdx < 0 || lastIdx - sp.barIndex <= sweepLookback),
  );
  const latestSweep = sweeps.length > 0 ? sweeps[sweeps.length - 1] : null;
  const hasTrendBias =
    smcResult.swingTrendBias === dirSign || smcResult.internalTrendBias === dirSign;

  const confirmedAll = smcResult.structures.filter((st) =>
    isBodyCloseConfirmedStructure(st, bars, smcResult.minStructSpan),
  );
  const latestAnyConfirmed =
    confirmedAll.length > 0
      ? confirmedAll.reduce((a, b) => (b.x2Index >= a.x2Index ? b : a))
      : null;

  const dirConfirmed = confirmedAll.filter(
    (st) =>
      st.bias === dir &&
      (lastIdx < 0 || lastIdx - st.x2Index <= structLookback),
  );
  const latestDirStruct =
    dirConfirmed.length > 0
      ? dirConfirmed.reduce((a, b) => (b.x2Index >= a.x2Index ? b : a))
      : null;

  // A structure is invalidated if both trend biases flipped opposite and a newer opposite break confirmed.
  const invalidatedByFlip =
    latestDirStruct !== null &&
    latestAnyConfirmed !== null &&
    latestAnyConfirmed.bias !== dir &&
    latestAnyConfirmed.x2Index > latestDirStruct.x2Index &&
    smcResult.internalTrendBias === oppSign &&
    smcResult.swingTrendBias === oppSign;

  const validStructure = !invalidatedByFlip ? latestDirStruct : null;

  const rawStep1 = Boolean(latestSweep || hasTrendBias);
  const rawStep2 = validStructure !== null;

  const poiInfo = findFreshPoiForDirection(smcResult, dir, markPrice, maxProximity);
  const inFavorableDealingRange =
    range !== null &&
    (dir === 'bullish' ? range.pct < 50 : range.pct > 50);
  const rawStep3 = Boolean(inFavorableDealingRange || poiInfo.touching !== null);

  const rawStep4 =
    dir === 'bullish'
      ? flow1s > 0.02 && delta15s > 0.02
      : flow1s < -0.02 && delta15s < -0.02;

  // Strict causal progression: ① -> ② -> ③ -> ④
  const step1 = rawStep1;
  const step2 = step1 && rawStep2;
  const step3 = step2 && rawStep3;
  const step4 = step3 && rawStep4;

  const count = (step4 ? 4 : step3 ? 3 : step2 ? 2 : step1 ? 1 : 0) as 0 | 1 | 2 | 3 | 4;

  const step1Detail = latestSweep
    ? `${dir === 'bullish' ? 'SSL' : 'BSL'} SWEEP @ ${fmtSmcPrice(latestSweep.price)}`
    : hasTrendBias
      ? `${dir === 'bullish' ? 'BULL' : 'BEAR'} TREND`
      : 'AWAIT SWEEP / TREND';

  const step2Detail =
    step2 && validStructure
      ? `${validStructure.tag} CLOSE @ ${fmtSmcPrice(validStructure.price)}`
      : 'AWAIT BODY CLOSE';

  const step3Detail = step3
    ? poiInfo.touching
      ? `FRESH ${poiInfo.touching.kind} ${fmtSmcPrice(poiInfo.touching.refPrice)}`
      : dir === 'bullish'
        ? `DISCOUNT ${Math.round(range?.pct ?? 0)}%`
        : `PREMIUM ${Math.round(range?.pct ?? 100)}%`
    : 'AWAIT FRESH POI / EQ';

  const step4Detail = step4
    ? `DELTA ${flow1s >= 0 ? '+' : ''}${Math.round(flow1s * 100)}%`
    : 'AWAIT FLOW ALIGN';

  const latestSignalBar = Math.max(
    latestSweep?.barIndex ?? -1,
    validStructure?.x2Index ?? -1,
  );

  return {
    dir,
    step1,
    step2,
    step3,
    step4,
    count,
    step1Detail,
    step2Detail,
    step3Detail,
    step4Detail,
    latestSignalBar,
    hasRecentSweep: latestSweep !== null,
    hasConfirmedStructure: validStructure !== null,
  };
}

/**
 * 1) 顶部 4 步剥头皮连招评估
 */
export function evaluateSmcPlaybook(input: SmcPlaybookInput): SmcPlaybookEvaluation {
  const { smcResult, bars, markPrice } = input;

  const makeOffSteps = (reason: string): readonly [
    SmcPlaybookStep,
    SmcPlaybookStep,
    SmcPlaybookStep,
    SmcPlaybookStep,
  ] => [
    { index: 1, key: 'SWEEP_TREND', label: '① SWEEP / TREND', active: false, detail: reason },
    { index: 2, key: 'DISPLACEMENT', label: '② DISPLACEMENT', active: false, detail: reason },
    { index: 3, key: 'POI_RETEST', label: '③ POI RETEST', active: false, detail: reason },
    { index: 4, key: 'FLOW_TRIGGER', label: '④ FLOW TRIGGER', active: false, detail: reason },
  ];

  if (!smcResult) {
    return {
      isCompression: false,
      bias: 'neutral',
      statusLabel: 'STANDBY · NO DATA',
      summary: '等待实时 K 线与微观结构数据就绪',
      activeStepCount: 0,
      dealingRangePct: null,
      equilibriumPrice: null,
      steps: makeOffSteps('STANDBY'),
    };
  }

  const range = resolveDealingRange(smcResult, bars, markPrice);

  if (isEffectiveCompression(smcResult, range)) {
    return {
      isCompression: true,
      bias: 'neutral',
      statusLabel: 'COMPRESSION · NO EDGE',
      summary: '区间振幅 < 2.5× 往返成本，属 Real-BBO 点差与费率磨损期，严禁开火',
      activeStepCount: 0,
      dealingRangePct: range?.pct ?? null,
      equilibriumPrice: range?.equilibrium ?? null,
      steps: makeOffSteps('COMPRESSION · <2.5× RT COST'),
    };
  }

  const tickSize =
    input.tickSize && input.tickSize > 0
      ? input.tickSize
      : inferSmcTickSize(bars, markPrice);
  const maxProximity = Math.max(Math.abs(markPrice) * 0.0004, 2 * tickSize);
  const { flow1s, delta15s } = computeRollingFlow(bars, input.flow1s, input.delta15s);

  const bullChain = evaluateDirectionalChain(
    'bullish',
    smcResult,
    bars,
    markPrice,
    range,
    maxProximity,
    flow1s,
    delta15s,
  );
  const bearChain = evaluateDirectionalChain(
    'bearish',
    smcResult,
    bars,
    markPrice,
    range,
    maxProximity,
    flow1s,
    delta15s,
  );

  let chosen: DirectionalChainResult | null = null;
  if (bullChain.count > bearChain.count) {
    chosen = bullChain;
  } else if (bearChain.count > bullChain.count) {
    chosen = bearChain;
  } else if (bullChain.count > 0) {
    if (bullChain.latestSignalBar !== bearChain.latestSignalBar) {
      chosen = bullChain.latestSignalBar > bearChain.latestSignalBar ? bullChain : bearChain;
    } else if (smcResult.internalTrendBias !== 0) {
      chosen = smcResult.internalTrendBias > 0 ? bullChain : bearChain;
    } else {
      chosen = smcResult.swingTrendBias >= 0 ? bullChain : bearChain;
    }
  }

  if (!chosen) {
    return {
      isCompression: false,
      bias: 'neutral',
      statusLabel: 'STANDBY · NO STRUCTURE',
      summary: '尚未出现流动性猎杀（SWEEP）或明确趋势结构，保持耐心观望',
      activeStepCount: 0,
      dealingRangePct: range?.pct ?? null,
      equilibriumPrice: range?.equilibrium ?? null,
      steps: makeOffSteps('AWAIT SIGNAL'),
    };
  }

  const sideTag = chosen.dir === 'bullish' ? 'LONG' : 'SHORT';
  const statusLabel =
    chosen.count === 4
      ? `${sideTag} SNIPE · 4/4 READY`
      : chosen.count === 3
        ? `${sideTag} · AWAIT ④ FLOW`
        : chosen.count === 2
          ? `${sideTag} · AWAIT ③ POI`
          : `${sideTag} · AWAIT ② CLOSE`;

  const summary =
    chosen.count === 4
      ? `${sideTag} 4 步连招齐备：顺结构回踩有利区且 1s/15s 主动流同向共振`
      : chosen.count === 3
        ? `已回踩有利折溢价 / Fresh POI，等待 1s/15s 主动买卖流同向触发`
        : chosen.count === 2
          ? `实体收盘确认破位，切忌末端追单，等待回抽有利折溢价或 Fresh POI`
          : `已捕捉前导偏向，等待伴随有效位移的 K 线实体收盘确认 BOS/CHoCH`;

  return {
    isCompression: false,
    bias: chosen.dir,
    statusLabel,
    summary,
    activeStepCount: chosen.count,
    dealingRangePct: range?.pct ?? null,
    equilibriumPrice: range?.equilibrium ?? null,
    steps: [
      {
        index: 1,
        key: 'SWEEP_TREND',
        label: '① SWEEP / TREND',
        active: chosen.step1,
        detail: chosen.step1Detail,
      },
      {
        index: 2,
        key: 'DISPLACEMENT',
        label: '② DISPLACEMENT',
        active: chosen.step2,
        detail: chosen.step2Detail,
      },
      {
        index: 3,
        key: 'POI_RETEST',
        label: '③ POI RETEST',
        active: chosen.step3,
        detail: chosen.step3Detail,
      },
      {
        index: 4,
        key: 'FLOW_TRIGGER',
        label: '④ FLOW TRIGGER',
        active: chosen.step4,
        detail: chosen.step4Detail,
      },
    ],
  };
}

function findProtectiveOriginForStructure(
  st: SmcStructureLine,
  smcResult: SmcComputationResult,
  bars: readonly SmcInputBar[] | undefined,
): number {
  if (st.bias === 'bullish') {
    const strongLow = smcResult.trailingSwings.find((sw) => sw.tag === 'Strong Low');
    if (strongLow) return strongLow.price;
    if (bars && bars.length > 0) {
      const s = Math.max(0, Math.min(st.x1Index, st.x2Index));
      const e = Math.min(bars.length - 1, Math.max(st.x1Index, st.x2Index));
      let minLow = Infinity;
      for (let k = s; k <= e; k++) {
        if (bars[k] && bars[k].low < minLow) minLow = bars[k].low;
      }
      if (Number.isFinite(minLow)) return minLow;
    }
    return st.price;
  }

  const strongHigh = smcResult.trailingSwings.find((sw) => sw.tag === 'Strong High');
  if (strongHigh) return strongHigh.price;
  if (bars && bars.length > 0) {
    const s = Math.max(0, Math.min(st.x1Index, st.x2Index));
    const e = Math.min(bars.length - 1, Math.max(st.x1Index, st.x2Index));
    let maxHigh = -Infinity;
    for (let k = s; k <= e; k++) {
      if (bars[k] && bars[k].high > maxHigh) maxHigh = bars[k].high;
    }
    if (Number.isFinite(maxHigh)) return maxHigh;
  }
  return st.price;
}

/**
 * 2) 图表区块悬停精准命中与三段式解读
 * Priority: SWEEP -> EQH/EQL -> BOS/CHoCH -> Strong/Weak High & Low -> OB -> FVG -> Dealing Range.
 * Returns null when cursor hovers blank background so the UI hides immediately.
 */
export function inspectSmcAtPoint(query: SmcHoverInspectQuery): SmcHoverInspection | null {
  const { smcResult, bars, candleIndex, price } = query;
  if (!smcResult || !Number.isFinite(candleIndex) || !Number.isFinite(price)) {
    return null;
  }

  const priceTol = Math.max(1e-8, Math.abs(query.priceTolerance));
  const indexTol = Math.max(0.75, query.indexTolerance ?? 1.5);
  const visibleStart = query.visibleStart ?? 0;
  const lastIdx =
    query.lastCandleIndex ??
    (bars && bars.length > 0 ? bars.length - 1 : Math.max(candleIndex, visibleStart + 60));
  const combatFxEnabled = query.combatFxEnabled ?? true;

  // 1. SWEEP markers
  const sweeps = collectSweeps(smcResult).filter((sp) => sp.barIndex >= visibleStart);
  let bestSweep: { sp: SmcSwingPointLabel; score: number } | null = null;
  for (const sp of sweeps) {
    const dx = Math.abs(candleIndex - sp.barIndex);
    const dy = Math.abs(price - sp.price);
    if (dx <= indexTol * 1.15 && dy <= priceTol * 1.2) {
      const score = dx / indexTol + dy / priceTol;
      if (!bestSweep || score < bestSweep.score) {
        bestSweep = { sp, score };
      }
    }
  }
  if (bestSweep) {
    const { sp } = bestSweep;
    const sweepBar = bars && bars[sp.barIndex] ? bars[sp.barIndex] : null;
    if (sp.bias === 'bullish') {
      const wickLow = sweepBar ? Math.min(sweepBar.low, sp.price) : sp.price;
      return {
        kind: 'SWEEP',
        badge: 'LIQUIDITY SWEEP · SSL',
        title: `SSL 卖方流动性猎杀收回 @ ${fmtSmcPrice(sp.price)}`,
        logic:
          '影线刺穿前低止损池（SSL）掠夺恐慌卖单与破位追空单后迅速收回区间，机构完成被动吸筹；等待实体收盘 CHoCH 确认后顺回踩做多。',
        invalidation: `失效边界：实体收盘跌破 ${fmtSmcPrice(wickLow)}（猎杀针尖外沿）即猎杀吸筹证伪止损。`,
        tone: 'bullish',
      };
    }
    const wickHigh = sweepBar ? Math.max(sweepBar.high, sp.price) : sp.price;
    return {
      kind: 'SWEEP',
      badge: 'LIQUIDITY SWEEP · BSL',
      title: `BSL 买方流动性猎杀收回 @ ${fmtSmcPrice(sp.price)}`,
      logic:
        '影线刺穿前高止损池（BSL）诱多扫损后迅速收回区间，机构完成高位派发换手；等待实体收盘 CHoCH 确认后顺回踩做空。',
      invalidation: `失效边界：实体收盘突破 ${fmtSmcPrice(wickHigh)}（猎杀针尖外沿）即诱多派发证伪止损。`,
      tone: 'bearish',
    };
  }

  // 2. EQH / EQL (BSL / SSL Liquidity Pools)
  let bestEq: { eq: SmcEqualHighLow; dist: number } | null = null;
  for (const eq of smcResult.equalHighsLows) {
    if (eq.x2Index < visibleStart) continue;
    const minX = Math.min(eq.x1Index, eq.x2Index) - indexTol;
    const maxX = Math.max(eq.x1Index, eq.x2Index) + indexTol;
    if (candleIndex < minX || candleIndex > maxX) continue;
    const spanX = Math.max(1e-6, eq.x2Index - eq.x1Index);
    const t = Math.max(0, Math.min(1, (candleIndex - eq.x1Index) / spanX));
    const linePrice = eq.y1 + (eq.y2 - eq.y1) * t;
    const dist = Math.abs(price - linePrice);
    if (dist <= priceTol && (!bestEq || dist < bestEq.dist)) {
      bestEq = { eq, dist };
    }
  }
  if (bestEq) {
    const { eq } = bestEq;
    const avgLevel = 0.5 * (eq.y1 + eq.y2);
    if (eq.tag === 'EQH') {
      const outer = Math.max(eq.y1, eq.y2);
      return {
        kind: 'EQH',
        badge: 'EQH · BSL LIQUIDITY',
        title: `等高点买方流动性池（BSL） @ ${fmtSmcPrice(avgLevel)}`,
        logic:
          '等高点外侧密集聚集空头止损与散户突破追多单（BSL）；切勿紧贴其外设空单止损充当燃料，应等待刺穿收回 SWEEP 后反向狙击。',
        invalidation: `失效边界：实体收盘带位移站稳 ${fmtSmcPrice(outer)}（EQH 外沿）上方即转为真突破 BOS，放弃反向做空。`,
        tone: 'warning',
      };
    }
    const outer = Math.min(eq.y1, eq.y2);
    return {
      kind: 'EQL',
      badge: 'EQL · SSL LIQUIDITY',
      title: `等低点卖方流动性池（SSL） @ ${fmtSmcPrice(avgLevel)}`,
      logic:
        '等低点外侧密集聚集多头止损与散户破位追空单（SSL）；切勿紧贴其外设多单止损充当燃料，应等待刺穿收回 SWEEP 后反向狙击。',
      invalidation: `失效边界：实体收盘带位移跌破 ${fmtSmcPrice(outer)}（EQL 外沿）下方即转为真破位 BOS，放弃反向做多。`,
      tone: 'warning',
    };
  }

  // 3. BOS / CHoCH structure lines
  let bestStruct: { st: SmcStructureLine; dist: number } | null = null;
  for (const st of smcResult.structures) {
    if (st.x2Index < visibleStart) continue;
    const minX = Math.min(st.x1Index, st.x2Index) - indexTol * 0.8;
    const maxX = Math.max(st.x1Index, st.x2Index) + indexTol * 0.8;
    if (candleIndex < minX || candleIndex > maxX) continue;
    const dist = Math.abs(price - st.price);
    if (dist <= priceTol && (!bestStruct || dist < bestStruct.dist)) {
      bestStruct = { st, dist };
    }
  }
  if (bestStruct) {
    const { st } = bestStruct;
    const scopeLbl = st.internal ? '内部' : '波段';
    const scopeBadge = st.internal ? 'INTERNAL' : 'SWING';
    const dirLbl = st.bias === 'bullish' ? '多头' : '空头';
    const originPrice = findProtectiveOriginForStructure(st, smcResult, bars);
    if (st.tag === 'CHoCH') {
      return {
        kind: 'CHOCH',
        badge: `${scopeBadge} CHoCH · ${st.bias === 'bullish' ? 'BULL' : 'BEAR'}`,
        title: `结构特征改变（${scopeLbl}${dirLbl} CHoCH） @ ${fmtSmcPrice(st.price)}`,
        logic:
          '必须由 K 线实体收盘（Body Close）伴随有效位移确认，纯影线刺穿无效；CHoCH 是结构反转准备信号而非 Real-BBO 点差下直接市价追单点，应等回抽折溢价 Fresh POI 入场。',
        invalidation:
          st.bias === 'bullish'
            ? `失效边界：实体收盘跌破起点保护位 ${fmtSmcPrice(originPrice)}（Strong Low）即多头反转结构证伪止损。`
            : `失效边界：实体收盘突破起点保护位 ${fmtSmcPrice(originPrice)}（Strong High）即空头反转结构证伪止损。`,
        tone: st.bias === 'bullish' ? 'bullish' : 'bearish',
      };
    }
    return {
      kind: 'BOS',
      badge: `${scopeBadge} BOS · ${st.bias === 'bullish' ? 'BULL' : 'BEAR'}`,
      title: `顺势结构破位（${scopeLbl}${dirLbl} BOS） @ ${fmtSmcPrice(st.price)}`,
      logic:
        '必须由 K 线实体收盘（Body Close）确认顺势位移破位；切忌在破位极值末端市价追涨杀跌承受点差磨损，应耐心等待价格回抽有利折溢价 Fresh OB / FVG。',
      invalidation:
        st.bias === 'bullish'
          ? `失效边界：实体收盘跌破波段起点防线 ${fmtSmcPrice(originPrice)}（Strong Low）即顺势多头结构证伪止损。`
          : `失效边界：实体收盘突破波段起点防线 ${fmtSmcPrice(originPrice)}（Strong High）即顺势空头结构证伪止损。`,
      tone: st.bias === 'bullish' ? 'bullish' : 'bearish',
    };
  }

  // 4. Strong / Weak High & Low trailing extreme lines
  let bestTrail: { sw: SmcTrailingSwingLevel; dist: number } | null = null;
  for (const sw of smcResult.trailingSwings) {
    if (candleIndex < sw.startIndex - indexTol || candleIndex > lastIdx + 3) continue;
    const dist = Math.abs(price - sw.price);
    if (dist <= priceTol && (!bestTrail || dist < bestTrail.dist)) {
      bestTrail = { sw, dist };
    }
  }
  if (bestTrail) {
    const { sw } = bestTrail;
    if (sw.tag === 'Strong High') {
      return {
        kind: 'STRONG_HIGH',
        badge: 'STRONG HIGH · PROTECTED',
        title: `受保护强高点防线（Strong High） @ ${fmtSmcPrice(sw.price)}`,
        logic:
          '创造有效向下 BOS 破位的机构派发起点，属空头受保护防线与严谨空单止损锚点；价格反抽靠近此位下方属高盈亏比 Premium 溢价区。',
        invalidation: `失效边界：实体收盘突破 ${fmtSmcPrice(sw.price)}（Strong High）即触发多头 CHoCH 结构反转，空单无条件止损。`,
        tone: 'bearish',
      };
    }
    if (sw.tag === 'Strong Low') {
      return {
        kind: 'STRONG_LOW',
        badge: 'STRONG LOW · PROTECTED',
        title: `受保护强低点防线（Strong Low） @ ${fmtSmcPrice(sw.price)}`,
        logic:
          '创造有效向上 BOS 破位的机构建仓起点，属多头受保护防线与严谨多单止损锚点；价格回抽靠近此位上方属高盈亏比 Discount 折价区。',
        invalidation: `失效边界：实体收盘跌破 ${fmtSmcPrice(sw.price)}（Strong Low）即触发空头 CHoCH 结构反转，多单无条件止损。`,
        tone: 'bullish',
      };
    }
    if (sw.tag === 'Weak High') {
      return {
        kind: 'WEAK_HIGH',
        badge: 'WEAK HIGH · TARGET POOL',
        title: `弱高点流动性目标池（Weak High） @ ${fmtSmcPrice(sw.price)}`,
        logic:
          '顺多头趋势末端的暂时高点，未能破坏下方 Strong Low，属待被攻破的流动性目标池（多单止盈目标）；勿朝 Weak High 末端追多或盲目逆势摸顶。',
        invalidation: `失效边界：仅当刺穿 ${fmtSmcPrice(sw.price)} 迅速收回形成 SWEEP 且随后出现实体空头 CHoCH，才可确认见顶反转。`,
        tone: 'warning',
      };
    }
    return {
      kind: 'WEAK_LOW',
      badge: 'WEAK LOW · TARGET POOL',
      title: `弱低点流动性目标池（Weak Low） @ ${fmtSmcPrice(sw.price)}`,
      logic:
        '顺空头趋势末端的暂时低点，未能突破上方 Strong High，属待被攻破的流动性目标池（空单止盈目标）；勿朝 Weak Low 末端追空或逆势抄底接飞刀。',
      invalidation: `失效边界：仅当刺穿 ${fmtSmcPrice(sw.price)} 迅速收回形成 SWEEP 且随后出现实体多头 CHoCH，才可确认见底反转。`,
      tone: 'warning',
    };
  }

  // 5. Order Blocks (FRESH fillPct < 0.35 vs MITIGATED fillPct >= 0.35)
  const allObs = [...smcResult.swingOrderBlocks, ...smcResult.internalOrderBlocks];
  let bestOb: { ob: SmcOrderBlockBox; mitigated: boolean; span: number } | null = null;
  for (const ob of allObs) {
    if (ob.startIndex < visibleStart - 2) continue;
    if (candleIndex < ob.startIndex - 0.6 || candleIndex > lastIdx + 2.5) continue;
    const edgePad = priceTol * 0.35;
    if (price < ob.bottom - edgePad || price > ob.top + edgePad) continue;
    const mitigated = ob.fillPct >= SMC_MITIGATED_FILL_PCT;
    const span = Math.max(1e-8, ob.top - ob.bottom);
    if (
      !bestOb ||
      (!mitigated && bestOb.mitigated) ||
      (mitigated === bestOb.mitigated && span < bestOb.span)
    ) {
      bestOb = { ob, mitigated, span };
    }
  }
  if (bestOb) {
    const { ob, mitigated } = bestOb;
    const fillPctInt = Math.round(ob.fillPct * 100);
    const scopeBadge = ob.internal ? 'INT' : 'SWING';
    const dirLbl = ob.bias === 'bullish' ? '多头' : '空头';
    const outerBoundary = ob.bias === 'bullish' ? ob.bottom : ob.top;
    if (!mitigated) {
      return {
        kind: 'OB_FRESH',
        badge: `FRESH · ${scopeBadge} ${ob.bias === 'bullish' ? 'BULL' : 'BEAR'} OB`,
        title: `未消耗${dirLbl}订单块（FRESH OB · 回补 ${fillPctInt}%） ${fmtSmcPrice(ob.bottom)}–${fmtSmcPrice(ob.top)}`,
        logic:
          'OB 是引发有效位移破位前的最后真实机构换手区；剥头皮只做 FRESH（回补 <35%）首次回踩并配合主动流同向共振狙击。',
        invalidation:
          ob.bias === 'bullish'
            ? `失效边界：实体收盘跌破 ${fmtSmcPrice(outerBoundary)}（OB 下沿外侧）即买盘换手区证伪止损。`
            : `失效边界：实体收盘突破 ${fmtSmcPrice(outerBoundary)}（OB 上沿外侧）即卖盘换手区证伪止损。`,
        tone: ob.bias === 'bullish' ? 'bullish' : 'bearish',
      };
    }
    return {
      kind: 'OB_MITIGATED',
      badge: `MITIGATED · ${scopeBadge} ${ob.bias === 'bullish' ? 'BULL' : 'BEAR'} OB`,
      title: `MITIGATED（已消耗，防二次击穿 · 已回补 ${fillPctInt}%） ${fmtSmcPrice(ob.bottom)}–${fmtSmcPrice(ob.top)}`,
      logic:
        'OB 是引发有效位移破位前最后真实换手区，但该区块挂单已消耗 ≥35%；剥头皮只做 FRESH 首次回踩，已测试旧区块极易被二次击穿。',
      invalidation:
        ob.bias === 'bullish'
          ? `失效边界：实体收盘跌破 ${fmtSmcPrice(outerBoundary)}（OB 外沿）即确认彻底击穿转为空头加速。`
          : `失效边界：实体收盘突破 ${fmtSmcPrice(outerBoundary)}（OB 外沿）即确认彻底击穿转为多头加速。`,
      tone: 'neutral',
    };
  }

  // 6. Fair Value Gaps (Bullish BISI / Bearish SIBI, FRESH vs MITIGATED + 50% C.E.)
  let bestFvg: { fvg: SmcFairValueGapBox; mitigated: boolean; span: number } | null = null;
  for (const fvg of smcResult.fairValueGaps) {
    if (fvg.startIndex < visibleStart - 2) continue;
    const maxFvgX = combatFxEnabled ? lastIdx + 2.5 : fvg.endIndex + 0.6;
    if (candleIndex < fvg.startIndex - 0.6 || candleIndex > maxFvgX) continue;
    const edgePad = priceTol * 0.35;
    if (price < fvg.bottom - edgePad || price > fvg.top + edgePad) continue;
    const mitigated = fvg.fillPct >= SMC_MITIGATED_FILL_PCT;
    const span = Math.max(1e-8, fvg.top - fvg.bottom);
    if (
      !bestFvg ||
      (!mitigated && bestFvg.mitigated) ||
      (mitigated === bestFvg.mitigated && span < bestFvg.span)
    ) {
      bestFvg = { fvg, mitigated, span };
    }
  }
  if (bestFvg) {
    const { fvg, mitigated } = bestFvg;
    const code = fvg.bias === 'bullish' ? 'BISI' : 'SIBI';
    const fillPctInt = Math.round(fvg.fillPct * 100);
    const outerBoundary = fvg.bias === 'bullish' ? fvg.bottom : fvg.top;
    if (!mitigated) {
      return {
        kind: 'FVG_FRESH',
        badge: `FRESH · ${code} FVG`,
        title: `未消耗失衡真空带（FRESH ${code} · 50% C.E. ${fmtSmcPrice(fvg.mid)}）`,
        logic: `FVG 是单边有效位移留下的未充分换手真空带（${code}）；剥头皮只做 FRESH 首次回踩，重点观察价格回抽至前沿及 50% C.E. 均衡价（${fmtSmcPrice(fvg.mid)}）的止跌/受阻反应。`,
        invalidation:
          fvg.bias === 'bullish'
            ? `失效边界：实体收盘完全击穿 ${fmtSmcPrice(outerBoundary)}（FVG 底沿，失守 50% C.E. ${fmtSmcPrice(fvg.mid)} 需警惕）即失衡支撑证伪止损。`
            : `失效边界：实体收盘完全突破 ${fmtSmcPrice(outerBoundary)}（FVG 顶沿，突破 50% C.E. ${fmtSmcPrice(fvg.mid)} 需警惕）即失衡压制证伪止损。`,
        tone: fvg.bias === 'bullish' ? 'bullish' : 'bearish',
      };
    }
    return {
      kind: 'FVG_MITIGATED',
      badge: `MITIGATED · ${code} FVG`,
      title: `MITIGATED（已消耗，防二次击穿 · ${code} 回补 ${fillPctInt}% · 50% C.E. ${fmtSmcPrice(fvg.mid)}）`,
      logic:
        'FVG 是单边位移未充分换手真空带，但该区块已被回补 ≥35% 丧失真空定价优势；剥头皮严禁在已消耗 FVG 二次接单。',
      invalidation:
        fvg.bias === 'bullish'
          ? `失效边界：实体收盘跌破 ${fmtSmcPrice(outerBoundary)}（FVG 外沿）即失衡带彻底失效。`
          : `失效边界：实体收盘突破 ${fmtSmcPrice(outerBoundary)}（FVG 外沿）即失衡带彻底失效。`,
      tone: 'neutral',
    };
  }

  // 7. Dealing Range rendered bands (Premium / Equilibrium / Discount / Compression)
  const range = resolveDealingRange(smcResult, bars, price);
  let matchedZone: SmcZoneBox | null = null;
  for (const zone of smcResult.premiumDiscountZones) {
    if (candleIndex < zone.startIndex - indexTol || candleIndex > lastIdx + 2.5) continue;
    if (zone.kind === 'Compression') {
      if (Math.abs(price - zone.labelPrice) <= priceTol * 1.1) {
        matchedZone = zone;
        break;
      }
    } else {
      const pad = priceTol * 0.5;
      if (price >= zone.bottom - pad && price <= zone.top + pad) {
        matchedZone = zone;
        break;
      }
    }
  }
  if (matchedZone) {
    const rTop = range?.top ?? matchedZone.top;
    const rBot = range?.bottom ?? matchedZone.bottom;
    const rEq = range?.equilibrium ?? 0.5 * (rTop + rBot);
    if (matchedZone.kind === 'Compression') {
      const reqSpan = smcResult.minStructSpan ?? Math.max(1e-4, matchedZone.labelPrice * 0.0008);
      return {
        kind: 'RANGE_COMPRESSION',
        badge: 'DEALING RANGE · COMPRESSION',
        title: `窄幅压缩磨损带（COMPRESSION） @ ${fmtSmcPrice(matchedZone.labelPrice)}`,
        logic:
          '波段总振幅低于往返手续费与 Real-BBO 点差的 2.5 倍门槛，内部无有效折溢价空间，强行剥头皮期望值为负。',
        invalidation: `失效边界：等待带量实体收盘突破区间极值且波段振幅扩张至 ≥ ${fmtSmcPrice(reqSpan)} 后再寻回踩。`,
        tone: 'warning',
      };
    }
    if (matchedZone.kind === 'Premium') {
      return {
        kind: 'RANGE_PREMIUM',
        badge: 'DEALING RANGE · PREMIUM',
        title: `波段溢价区（PREMIUM > 50% EQ ${fmtSmcPrice(rEq)}）`,
        logic:
          '仅在空头结构下作为顺势做空高盈亏比回抽区，或多头分批止盈区；绝不可把溢价当成无结构逆势摸顶信号，更严禁在此天花板追多。',
        invalidation: `失效边界：实体收盘突破区间上沿 ${fmtSmcPrice(rTop)} 将向上重构新波段 Dealing Range。`,
        tone: 'bearish',
      };
    }
    if (matchedZone.kind === 'Discount') {
      return {
        kind: 'RANGE_DISCOUNT',
        badge: 'DEALING RANGE · DISCOUNT',
        title: `波段折价区（DISCOUNT < 50% EQ ${fmtSmcPrice(rEq)}）`,
        logic:
          '仅在多头结构下作为顺势做多高盈亏比回踩区，或空头分批止盈区；绝不可在空头下跌中把折价当成逆势接飞刀信号，更严禁在此地板追空。',
        invalidation: `失效边界：实体收盘跌破区间下沿 ${fmtSmcPrice(rBot)} 将向下重构新波段 Dealing Range。`,
        tone: 'bullish',
      };
    }
    return {
      kind: 'RANGE_EQUILIBRIUM',
      badge: 'DEALING RANGE · 50% EQ',
      title: `波段公允均衡中轴（50% Equilibrium） @ ${fmtSmcPrice(rEq)}`,
      logic: `连接当前 Dealing Range（${fmtSmcPrice(rBot)}–${fmtSmcPrice(rTop)}）的 50% 盈亏比分水岭：顺多头只取 <50% Discount，顺空头只取 >50% Premium。`,
      invalidation: `失效边界：实体收盘突破 ${fmtSmcPrice(rTop)} 或跌破 ${fmtSmcPrice(rBot)} 后均衡价将随新极值重算。`,
      tone: 'neutral',
    };
  }

  return null;
}

/**
 * 3) 下单前瞻盈亏比风控（非阻塞式一行摘要）
 */
export function evaluatePreTradeGuard(input: SmcPreTradeGuardInput): SmcPreTradeGuard | null {
  if (input.status !== 'RUNNING' || input.positionSide !== 'FLAT' || !input.smcResult) {
    return null;
  }

  const { smcResult, bars, markPrice, hoveredSide } = input;
  const range = resolveDealingRange(smcResult, bars, markPrice);
  const tickSize =
    input.tickSize && input.tickSize > 0
      ? input.tickSize
      : inferSmcTickSize(bars, markPrice);
  const maxProximity = Math.max(Math.abs(markPrice) * 0.0004, 2 * tickSize);

  const bullPoi = findFreshPoiForDirection(smcResult, 'bullish', markPrice, maxProximity);
  const bearPoi = findFreshPoiForDirection(smcResult, 'bearish', markPrice, maxProximity);
  const strongLow = smcResult.trailingSwings.find((sw) => sw.tag === 'Strong Low')?.price ?? null;
  const strongHigh = smcResult.trailingSwings.find((sw) => sw.tag === 'Strong High')?.price ?? null;

  if (isEffectiveCompression(smcResult, range)) {
    const eqText = range ? `50% EQ ${fmtSmcPrice(range.equilibrium)}` : `MARK ${fmtSmcPrice(markPrice)}`;
    const minSpan = smcResult.minStructSpan ?? 0;
    const spanHint = minSpan > 0 ? ` · 待振幅 ≥${fmtSmcPrice(minSpan)} 破位` : '';
    return {
      badge: hoveredSide ? `COMPRESSION · ${hoveredSide} RISK` : 'COMPRESSION · NO EDGE',
      summary: hoveredSide
        ? `窄幅压缩（${eqText}）：<2.5× 往返费率门槛，此时 ${hoveredSide} 属点差磨损${spanHint}`
        : `窄幅压缩（${eqText}）：振幅不足覆盖 Real-BBO 点差与双边费率，建议观望${spanHint}`,
      tone: hoveredSide ? 'danger' : 'warning',
      dealingRangePct: range?.pct ?? null,
      equilibriumPrice: range?.equilibrium ?? null,
      referencePoiPrice: null,
      protectionPrice: hoveredSide === 'LONG' ? strongLow : hoveredSide === 'SHORT' ? strongHigh : null,
    };
  }

  if (!range) {
    return null;
  }

  const pctInt = Math.round(range.pct);
  const eqFmt = fmtSmcPrice(range.equilibrium);
  const sweeps = collectSweeps(smcResult);
  const lastIdx = bars && bars.length > 0 ? bars.length - 1 : -1;

  const hasBullSweep = sweeps.some(
    (s) => s.bias === 'bullish' && (lastIdx < 0 || lastIdx - s.barIndex <= 45),
  );
  const hasBearSweep = sweeps.some(
    (s) => s.bias === 'bearish' && (lastIdx < 0 || lastIdx - s.barIndex <= 45),
  );
  const hasBullStruct = smcResult.structures.some(
    (st) => st.bias === 'bullish' && isBodyCloseConfirmedStructure(st, bars, smcResult.minStructSpan),
  );
  const hasBearStruct = smcResult.structures.some(
    (st) => st.bias === 'bearish' && isBodyCloseConfirmedStructure(st, bars, smcResult.minStructSpan),
  );

  const bullAligned =
    smcResult.swingTrendBias === 1 ||
    smcResult.internalTrendBias === 1 ||
    (hasBullSweep && hasBullStruct);
  const bearAligned =
    smcResult.swingTrendBias === -1 ||
    smcResult.internalTrendBias === -1 ||
    (hasBearSweep && hasBearStruct);

  // Passive mode when no button is hovered: only surface in <=22% or >=78% extremes
  if (hoveredSide === null) {
    if (range.pct >= SMC_EXTREME_PREMIUM_PCT) {
      const refPoi = bullPoi.nearestPrice ?? range.equilibrium;
      const prot = strongHigh ?? range.top;
      return {
        badge: `PREMIUM ${pctInt}% · R:R ALERT`,
        summary: `位于 ${pctInt}% 溢价极值（>50% EQ ${eqFmt}）· 忌天花板追多，多单参考 Fresh POI ${fmtSmcPrice(refPoi)} · 顶部参考 ${fmtSmcPrice(prot)}`,
        tone: 'warning',
        dealingRangePct: range.pct,
        equilibriumPrice: range.equilibrium,
        referencePoiPrice: refPoi,
        protectionPrice: prot,
      };
    }
    if (range.pct <= SMC_EXTREME_DISCOUNT_PCT) {
      const refPoi = bearPoi.nearestPrice ?? range.equilibrium;
      const prot = strongLow ?? range.bottom;
      return {
        badge: `DISCOUNT ${pctInt}% · R:R ALERT`,
        summary: `位于 ${pctInt}% 折价极值（<50% EQ ${eqFmt}）· 忌地板追空，空单参考 Fresh POI ${fmtSmcPrice(refPoi)} · 底部参考 ${fmtSmcPrice(prot)}`,
        tone: 'warning',
        dealingRangePct: range.pct,
        equilibriumPrice: range.equilibrium,
        referencePoiPrice: refPoi,
        protectionPrice: prot,
      };
    }
    return null;
  }

  if (hoveredSide === 'LONG') {
    const refPoi = bullPoi.nearestPrice;
    const prot = strongLow ?? range.bottom;

    if (range.pct >= SMC_EXTREME_PREMIUM_PCT) {
      return {
        badge: `LONG · ${pctInt}% PREMIUM`,
        summary: `天花板 ${pctInt}% 溢价追多（>50% EQ ${eqFmt}）· 盈亏比极差，建议等回踩 ${refPoi ? `Fresh POI ${fmtSmcPrice(refPoi)}` : `50% EQ ${eqFmt}`} · 保护位 ${fmtSmcPrice(prot)}`,
        tone: 'danger',
        dealingRangePct: range.pct,
        equilibriumPrice: range.equilibrium,
        referencePoiPrice: refPoi,
        protectionPrice: prot,
      };
    }

    if (!bullAligned && bearAligned) {
      const bearProt = strongHigh ?? range.top;
      return {
        badge: `LONG · COUNTER-TREND`,
        summary: `空头结构未现 SWEEP+CHoCH（分位 ${pctInt}% vs 50% EQ ${eqFmt}）· 忌逆势接飞刀 · 空头保护 Strong High ${fmtSmcPrice(bearProt)}`,
        tone: 'danger',
        dealingRangePct: range.pct,
        equilibriumPrice: range.equilibrium,
        referencePoiPrice: refPoi,
        protectionPrice: bearProt,
      };
    }

    if (range.pct > 50 && bullPoi.touching === null) {
      return {
        badge: `LONG · ${pctInt}% ABOVE EQ`,
        summary: `位于 ${pctInt}% 溢价侧（>50% EQ ${eqFmt}）· 追单磨损偏高，回踩参考 ${refPoi ? `Fresh POI ${fmtSmcPrice(refPoi)}` : `50% EQ ${eqFmt}`} · 保护位 ${fmtSmcPrice(prot)}`,
        tone: 'warning',
        dealingRangePct: range.pct,
        equilibriumPrice: range.equilibrium,
        referencePoiPrice: refPoi,
        protectionPrice: prot,
      };
    }

    return {
      badge: `LONG · ${pctInt}% FAVORABLE`,
      summary: `顺结构 ${pctInt}% 折价有利区（≤50% EQ ${eqFmt}）${bullPoi.touching ? ` · 命中 Fresh ${bullPoi.touching.kind} ${fmtSmcPrice(bullPoi.touching.refPrice)}` : refPoi ? ` · Fresh POI ${fmtSmcPrice(refPoi)}` : ''} · 结构保护 ${fmtSmcPrice(prot)}`,
      tone: 'favorable',
      dealingRangePct: range.pct,
      equilibriumPrice: range.equilibrium,
      referencePoiPrice: bullPoi.touching?.refPrice ?? refPoi,
      protectionPrice: prot,
    };
  }

  // hoveredSide === 'SHORT'
  const refPoi = bearPoi.nearestPrice;
  const prot = strongHigh ?? range.top;

  if (range.pct <= SMC_EXTREME_DISCOUNT_PCT) {
    return {
      badge: `SHORT · ${pctInt}% DISCOUNT`,
      summary: `地板 ${pctInt}% 折价追空（<50% EQ ${eqFmt}）· 极易遭扫损反抽，建议等回抽 ${refPoi ? `Fresh POI ${fmtSmcPrice(refPoi)}` : `50% EQ ${eqFmt}`} · 保护位 ${fmtSmcPrice(prot)}`,
      tone: 'danger',
      dealingRangePct: range.pct,
      equilibriumPrice: range.equilibrium,
      referencePoiPrice: refPoi,
      protectionPrice: prot,
    };
  }

  if (!bearAligned && bullAligned) {
    const bullProt = strongLow ?? range.bottom;
    return {
      badge: `SHORT · COUNTER-TREND`,
      summary: `多头结构未现 SWEEP+CHoCH（分位 ${pctInt}% vs 50% EQ ${eqFmt}）· 忌逆势摸顶 · 多头保护 Strong Low ${fmtSmcPrice(bullProt)}`,
      tone: 'danger',
      dealingRangePct: range.pct,
      equilibriumPrice: range.equilibrium,
      referencePoiPrice: refPoi,
      protectionPrice: bullProt,
    };
  }

  if (range.pct < 50 && bearPoi.touching === null) {
    return {
      badge: `SHORT · ${pctInt}% BELOW EQ`,
      summary: `位于 ${pctInt}% 折价侧（<50% EQ ${eqFmt}）· 追空磨损偏高，回抽参考 ${refPoi ? `Fresh POI ${fmtSmcPrice(refPoi)}` : `50% EQ ${eqFmt}`} · 保护位 ${fmtSmcPrice(prot)}`,
      tone: 'warning',
      dealingRangePct: range.pct,
      equilibriumPrice: range.equilibrium,
      referencePoiPrice: refPoi,
      protectionPrice: prot,
    };
  }

  return {
    badge: `SHORT · ${pctInt}% FAVORABLE`,
    summary: `顺结构 ${pctInt}% 溢价有利区（≥50% EQ ${eqFmt}）${bearPoi.touching ? ` · 命中 Fresh ${bearPoi.touching.kind} ${fmtSmcPrice(bearPoi.touching.refPrice)}` : refPoi ? ` · Fresh POI ${fmtSmcPrice(refPoi)}` : ''} · 结构保护 ${fmtSmcPrice(prot)}`,
    tone: 'favorable',
    dealingRangePct: range.pct,
    equilibriumPrice: range.equilibrium,
    referencePoiPrice: bearPoi.touching?.refPrice ?? refPoi,
    protectionPrice: prot,
  };
}

/**
 * Capture an immutable first-entry SMC snapshot at the moment position_side transitions
 * from FLAT to LONG | SHORT (supports both manual clicks and remote Agent WS pushes).
 */
export function captureSmcEntrySnapshot(params: {
  readonly roundId: string;
  readonly side: 'LONG' | 'SHORT';
  readonly entryPrice: number;
  readonly smcResult: SmcComputationResult | null;
  readonly bars?: readonly SmcInputBar[];
  readonly flow1s?: number;
  readonly delta15s?: number;
  readonly tickSize?: number;
}): SmcEntrySnapshot {
  const { roundId, side, entryPrice, smcResult, bars } = params;
  const dir = side === 'LONG' ? 'bullish' : 'bearish';
  const dirSign = side === 'LONG' ? 1 : -1;
  const oppSign = side === 'LONG' ? -1 : 1;
  const { flow1s, delta15s } = computeRollingFlow(bars, params.flow1s, params.delta15s);

  const isFlowDivergent =
    side === 'LONG'
      ? (flow1s <= -0.1 && delta15s < 0) || delta15s <= -0.12
      : (flow1s >= 0.1 && delta15s > 0) || delta15s >= 0.12;

  if (!smcResult) {
    return {
      roundId,
      side,
      entryPrice,
      isCompression: false,
      dealingRangePct: null,
      equilibriumPrice: null,
      inFavorableHalf: false,
      touchingFreshPoi: false,
      nearestFreshPoiPrice: null,
      isStructureAligned: false,
      isCounterTrendKnife: false,
      hasRecentSweep: false,
      hasConfirmedStructure: false,
      flow1s,
      delta15s,
      isFlowDivergent,
    };
  }

  const range = resolveDealingRange(smcResult, bars, entryPrice);
  const isCompression = isEffectiveCompression(smcResult, range);
  const tickSize =
    params.tickSize && params.tickSize > 0
      ? params.tickSize
      : inferSmcTickSize(bars, entryPrice);
  const maxProximity = Math.max(Math.abs(entryPrice) * 0.0004, 2 * tickSize);
  const poi = findFreshPoiForDirection(smcResult, dir, entryPrice, maxProximity);

  const lastIdx = bars && bars.length > 0 ? bars.length - 1 : -1;
  const sweeps = collectSweeps(smcResult);
  const hasRecentSweep = sweeps.some(
    (sp) => sp.bias === dir && (lastIdx < 0 || lastIdx - sp.barIndex <= 45),
  );

  const confirmedAll = smcResult.structures.filter((st) =>
    isBodyCloseConfirmedStructure(st, bars, smcResult.minStructSpan),
  );
  const latestAnyConfirmed =
    confirmedAll.length > 0
      ? confirmedAll.reduce((a, b) => (b.x2Index >= a.x2Index ? b : a))
      : null;
  const dirConfirmed = confirmedAll.filter(
    (st) => st.bias === dir && (lastIdx < 0 || lastIdx - st.x2Index <= 60),
  );
  const latestDirConfirmed =
    dirConfirmed.length > 0
      ? dirConfirmed.reduce((a, b) => (b.x2Index >= a.x2Index ? b : a))
      : null;

  const invalidatedByFlip =
    latestDirConfirmed !== null &&
    latestAnyConfirmed !== null &&
    latestAnyConfirmed.bias !== dir &&
    latestAnyConfirmed.x2Index > latestDirConfirmed.x2Index &&
    smcResult.internalTrendBias === oppSign &&
    smcResult.swingTrendBias === oppSign;

  const hasConfirmedStructure = latestDirConfirmed !== null && !invalidatedByFlip;
  const hasChoch = dirConfirmed.some((st) => st.tag === 'CHoCH') && !invalidatedByFlip;

  const hasDirTrendBias =
    smcResult.swingTrendBias === dirSign || smcResult.internalTrendBias === dirSign;
  const hasOppTrendBias =
    smcResult.swingTrendBias === oppSign || smcResult.internalTrendBias === oppSign;

  const isStructureAligned = Boolean(
    hasConfirmedStructure ||
      hasDirTrendBias ||
      (hasRecentSweep && (hasChoch || !hasOppTrendBias)),
  );

  // Counter-trend knife: firing directly against established opposite trend/structure without SWEEP + CHoCH confirmation
  const isCounterTrendKnife = Boolean(
    !isStructureAligned &&
      (hasOppTrendBias || (latestAnyConfirmed !== null && latestAnyConfirmed.bias !== dir)) &&
      !(hasRecentSweep && hasChoch),
  );

  const inFavorableHalf =
    range !== null && (side === 'LONG' ? range.pct < 50 : range.pct > 50);

  return {
    roundId,
    side,
    entryPrice,
    isCompression,
    dealingRangePct: range?.pct ?? null,
    equilibriumPrice: range?.equilibrium ?? null,
    inFavorableHalf,
    touchingFreshPoi: poi.touching !== null,
    nearestFreshPoiPrice: poi.touching?.refPrice ?? poi.nearestPrice,
    isStructureAligned,
    isCounterTrendKnife,
    hasRecentSweep,
    hasConfirmedStructure,
    flow1s,
    delta15s,
    isFlowDivergent,
  };
}

/**
 * 4) 局后动作期望值评级（严格解耦“动作纪律期望值”与“单局运气盈亏”）
 */
export function gradeRoundSmcExecution(input: SmcRoundGradeInput): SmcExecutionGrade {
  const isWin = input.status === 'WIN';

  if (input.tradeCount === 0) {
    if (input.wasMostlyCompression || input.fallbackSmcResult?.isCompression) {
      return {
        grade: 'NO_FIRE',
        label: 'NO FIRE · 纪律观望',
        summary:
          '本局主要处于窄幅压缩/无优势磨损态，全程保持空仓耐心规避 Real-BBO 点差与费率损耗，属正期望交易纪律。',
        tone: 'no-fire',
      };
    }
    return {
      grade: 'NO_FIRE',
      label: 'NO FIRE · 纪律观望',
      summary:
        '本局零开火空仓观望；拒绝无把握模糊单守住本金，下一局等待结构实体破位回踩 Fresh POI 时果断狙击。',
      tone: 'no-fire',
    };
  }

  const snap = input.firstEntry;
  if (!snap) {
    if (input.fallbackSmcResult?.isCompression) {
      return {
        grade: 'C',
        label: 'GRADE C · 流动性燃料',
        summary: isWin
          ? '在 COMPRESSION 窄幅磨损带强行开火；单局微盈属随机波动，此类负期望磨损单在 Real-BBO 点差与费率下长期必亏。'
          : '在 COMPRESSION 窄幅磨损带强行开火，振幅不足覆盖往返费率与点差成本，本金沦为盘口流动性燃料。',
        tone: 'grade-c',
      };
    }
    return {
      grade: 'B',
      label: 'GRADE B · 动量追击',
      summary:
        '顺势动量开火执行，但在 Real-BBO 点差与双边手续费机制下，等待回踩折溢价 Fresh OB / FVG 入场可显著提升长期盈亏比。',
      tone: 'grade-b',
    };
  }

  const pct = snap.dealingRangePct;
  const pctInt = pct !== null ? Math.round(pct) : null;
  const isCeilingLongChase = snap.side === 'LONG' && pct !== null && pct >= SMC_EXTREME_PREMIUM_PCT;
  const isFloorShortChase = snap.side === 'SHORT' && pct !== null && pct <= SMC_EXTREME_DISCOUNT_PCT;

  // GRADE C: Compression fire, ceiling/floor extreme chase, or counter-trend knife catch without SWEEP+CHoCH
  if (snap.isCompression || isCeilingLongChase || isFloorShortChase || snap.isCounterTrendKnife) {
    let flawReason: string;
    if (snap.isCompression) {
      flawReason = '在 COMPRESSION 窄幅压缩磨损带（<2.5× 往返费率成本）强行开火';
    } else if (isCeilingLongChase) {
      flawReason = `在 ${pctInt}% 天花板 PREMIUM 溢价极值端追多（>50% EQ ${fmtSmcPrice(snap.equilibriumPrice)}）`;
    } else if (isFloorShortChase) {
      flawReason = `在 ${pctInt}% 地板 DISCOUNT 折价极值端追空（<50% EQ ${fmtSmcPrice(snap.equilibriumPrice)}）`;
    } else {
      flawReason = `未见 SWEEP + 实体 CHoCH 反转确认便逆势硬接飞刀（首枪 ${snap.side} @ ${fmtSmcPrice(snap.entryPrice)}）`;
    }

    const outcomeTail = isWin
      ? '虽本局收盈，但单局微盈属随机波动，负期望追单/逆势操作在 Real-BBO 点差与手续费下长期必亏。'
      : '违背机构订单流盈亏比边界，直接沦为对手盘止盈与扫损的流动性燃料。';

    return {
      grade: 'C',
      label: 'GRADE C · 流动性燃料',
      summary: `${flawReason}；${outcomeTail}`,
      tone: 'grade-c',
    };
  }

  // GRADE A: Non-compression + Structure aligned + (Favorable Discount/Premium OR Fresh OB/FVG retest) + No opposing flow divergence
  if (
    snap.isStructureAligned &&
    (snap.inFavorableHalf || snap.touchingFreshPoi) &&
    !snap.isFlowDivergent
  ) {
    const locTag = snap.touchingFreshPoi
      ? '精准回踩未消耗 Fresh OB/FVG'
      : snap.side === 'LONG'
        ? `顺势回踩 ${pctInt ?? '<50'}% Discount 折价区`
        : `顺势回抽 ${pctInt ?? '>50'}% Premium 溢价区`;
    const outcomeTail = isWin
      ? '动作期望值与结果高度合一，长期坚持此纪律可稳定战胜点差与费率。'
      : '单局止损属正常概率分布成本，该笔入场具备严谨正期望盈亏比，切勿因单次波动动摇纪律。';

    return {
      grade: 'A',
      label: 'GRADE A · 教科书狙击',
      summary: `顺结构确认后${locTag}狙击（${snap.side} @ ${fmtSmcPrice(snap.entryPrice)}），主动流同向无背离；${outcomeTail}`,
      tone: 'grade-a',
    };
  }

  // GRADE B: Non-compression & trend-following / non-extreme, but chased breakout without pullback or entered with mild flow drag
  const chaseNote = !snap.inFavorableHalf && !snap.touchingFreshPoi
    ? `顺结构方向开火（${snap.side} @ ${fmtSmcPrice(snap.entryPrice)}${pctInt !== null ? ` · 分位 ${pctInt}%` : ''}），但未等回踩折溢价 Fresh POI 直接追破位`
    : snap.isFlowDivergent
      ? `位置尚可（${snap.side} @ ${fmtSmcPrice(snap.entryPrice)}），但扣扳机瞬间实时主动流存在逆向分歧`
      : `方向未逆大势（${snap.side} @ ${fmtSmcPrice(snap.entryPrice)}），但缺乏明确实体破位后的 Fresh POI 回踩确认`;

  return {
    grade: 'B',
    label: 'GRADE B · 动量追击',
    summary: `${chaseNote}；Real-BBO 点差与双边手续费磨损偏高，等回抽 50% EQ 有利侧再扣扳机盈亏比更优。`,
    tone: 'grade-b',
  };
}
