import { describe, expect, it } from 'vitest';

import {
  drawChartCanvas,
  type ChartCanvasCandle,
  type ChartCanvasScene,
} from '../arena/chart-canvas.ts';
import {
  SMC_MITIGATED_FILL_PCT,
  captureSmcEntrySnapshot,
  evaluatePreTradeGuard,
  evaluateSmcPlaybook,
  fmtSmcPrice,
  gradeRoundSmcExecution,
  inspectSmcAtPoint,
} from '../arena/smc-playbook.ts';
import type {
  SmcComputationResult,
  SmcInputBar,
} from '../arena/smart-money-concepts.ts';
import { RecordingCanvasContext } from './canvas-mock.ts';

function makeBar(
  idx: number,
  open: number,
  high: number,
  low: number,
  close: number,
  flow = 0.2,
  volume = 10,
): SmcInputBar {
  return {
    open,
    high,
    low,
    close,
    flow,
    volume,
    timestamp: new Date(Date.UTC(2026, 11, 26, 10, 0, idx)).toISOString(),
  };
}

function makeBaseSmc(overrides: Partial<SmcComputationResult> = {}): SmcComputationResult {
  return {
    structures: [],
    swingPoints: [],
    equalHighsLows: [],
    internalOrderBlocks: [],
    swingOrderBlocks: [],
    fairValueGaps: [],
    trailingSwings: [
      {
        kind: 'top',
        tag: 'Weak High',
        startIndex: 4,
        price: 110,
        color: '#ff5d45',
      },
      {
        kind: 'bottom',
        tag: 'Strong Low',
        startIndex: 1,
        price: 100,
        color: '#c8ff3d',
      },
    ],
    premiumDiscountZones: [
      {
        kind: 'Premium',
        startIndex: 1,
        endIndex: 12,
        top: 110,
        bottom: 109.5,
        labelIndex: 6,
        labelPrice: 110,
        color: '#ff5d45',
      },
      {
        kind: 'Equilibrium',
        startIndex: 1,
        endIndex: 12,
        top: 105.25,
        bottom: 104.75,
        labelIndex: 12,
        labelPrice: 105,
        color: '#899194',
      },
      {
        kind: 'Discount',
        startIndex: 1,
        endIndex: 12,
        top: 100.5,
        bottom: 100,
        labelIndex: 6,
        labelPrice: 100,
        color: '#c8ff3d',
      },
    ],
    mtfLevels: [],
    candleColors: [],
    internalTrendBias: 1,
    swingTrendBias: 1,
    combatEvents: [],
    isCompression: false,
    minStructSpan: 0.5,
    sweepPoints: [],
    ...overrides,
  };
}

describe('SMC 2.0 Phase 2 — evaluateSmcPlaybook', () => {
  it('extinguishes all 4 step lamps and reports COMPRESSION · NO EDGE in compression regime', () => {
    const smc = makeBaseSmc({
      isCompression: true,
      sweepPoints: [
        {
          id: 'sw-1',
          tag: 'SWEEP',
          bias: 'bullish',
          barIndex: 5,
          price: 100,
          color: '#c8ff3d',
        },
      ],
      structures: [
        {
          id: 'st-1',
          internal: false,
          bias: 'bullish',
          tag: 'BOS',
          x1Index: 2,
          x2Index: 6,
          labelIndex: 4,
          price: 105,
          color: '#c8ff3d',
          lineStyle: 'Solid',
          labelSize: 'Small',
        },
      ],
    });

    const evalRes = evaluateSmcPlaybook({
      smcResult: smc,
      markPrice: 102,
      flow1s: 0.35,
      delta15s: 0.25,
    });

    expect(evalRes.isCompression).toBe(true);
    expect(evalRes.statusLabel).toBe('COMPRESSION · NO EDGE');
    expect(evalRes.summary).toContain('2.5×');
    expect(evalRes.activeStepCount).toBe(0);
    expect(evalRes.steps.every((step) => step.active === false)).toBe(true);
  });

  it('enforces strict causal 4-step order, requires Body Close on BOS/CHoCH, and distinguishes FRESH vs MITIGATED POI', () => {
    const bars: SmcInputBar[] = [
      makeBar(0, 100.5, 101.0, 100.0, 100.4),
      makeBar(1, 100.4, 100.8, 99.8, 100.2), // SSL sweep bar
      makeBar(2, 100.2, 103.2, 100.1, 102.9),
      // Bar 3: pure upper wick above 105.00, closes back at 104.70 (NOT a body-close break!)
      makeBar(3, 102.9, 105.4, 102.8, 104.7),
      // Bar 4: genuine body-close BOS above 105.00 with displacement
      makeBar(4, 104.7, 108.5, 104.6, 108.2, 0.3, 25),
      makeBar(5, 108.2, 110.0, 107.8, 107.9, 0.25, 18),
    ];

    // 1) Pure wick pierce at bar 3 must NOT light up Step ② even if structure line exists
    const wickOnlySmc = makeBaseSmc({
      structures: [
        {
          id: 'fake-wick-bos',
          internal: true,
          bias: 'bullish',
          tag: 'CHoCH',
          x1Index: 1,
          x2Index: 3,
          labelIndex: 2,
          price: 105.0,
          color: '#c8ff3d',
          lineStyle: 'Dashed',
          labelSize: 'Tiny',
        },
      ],
    });
    const wickEval = evaluateSmcPlaybook({
      smcResult: wickOnlySmc,
      bars,
      markPrice: 102.0, // Even in Discount + aligned flow, Step ② blocks ③ and ④
      flow1s: 0.35,
      delta15s: 0.3,
    });
    expect(wickEval.steps.map((s) => s.active)).toEqual([true, false, false, false]);
    expect(wickEval.activeStepCount).toBe(1);

    // 2) Body-close BOS at bar 4 lights Step ②, but price in >50% Premium touching ONLY a MITIGATED FVG (fillPct=0.42 >= 0.35) keeps Step ③ off
    const bodyCloseSmc = makeBaseSmc({
      structures: [
        {
          id: 'real-body-bos',
          internal: false,
          bias: 'bullish',
          tag: 'BOS',
          x1Index: 1,
          x2Index: 4,
          labelIndex: 3,
          price: 105.0,
          color: '#c8ff3d',
          lineStyle: 'Solid',
          labelSize: 'Small',
        },
      ],
      fairValueGaps: [
        {
          id: 'fvg-mitigated',
          bias: 'bullish',
          startIndex: 4,
          endIndex: 10,
          top: 107.2,
          mid: 106.8,
          bottom: 106.4,
          color: '#c8ff3d',
          impulseUsd: 15000,
          eatenUsd: 8000,
          fillPct: 0.42, // >= 0.35 MITIGATED
          eatenEdge: 106.86,
        },
      ],
    });
    const mitigatedHighEval = evaluateSmcPlaybook({
      smcResult: bodyCloseSmc,
      bars,
      markPrice: 106.8, // Above 50% EQ (105.0) and FVG is MITIGATED
      flow1s: 0.3,
      delta15s: 0.25,
    });
    expect(mitigatedHighEval.steps.map((s) => s.active)).toEqual([true, true, false, false]);

    // 3) Replacing with FRESH FVG (fillPct = 0.20 < 0.35) at 106.8 (50% C.E.) lights Step ③, and opposing flow keeps Step ④ off
    const freshPoiSmc = makeBaseSmc({
      ...bodyCloseSmc,
      fairValueGaps: [
        {
          ...bodyCloseSmc.fairValueGaps[0],
          id: 'fvg-fresh',
          fillPct: 0.2,
        },
      ],
    });
    const awaitFlowEval = evaluateSmcPlaybook({
      smcResult: freshPoiSmc,
      bars,
      markPrice: 106.8,
      flow1s: -0.15,
      delta15s: 0.12,
    });
    expect(awaitFlowEval.steps.map((s) => s.active)).toEqual([true, true, true, false]);

    // 4) Resonant 1s + 15s bullish flow lights all 4 steps
    const fullReadyEval = evaluateSmcPlaybook({
      smcResult: freshPoiSmc,
      bars,
      markPrice: 103.5, // < 50% Discount
      flow1s: 0.28,
      delta15s: 0.22,
    });
    expect(fullReadyEval.steps.map((s) => s.active)).toEqual([true, true, true, true]);
    expect(fullReadyEval.statusLabel).toBe('LONG SNIPE · 4/4 READY');
  });

  it('never treats Discount (<50%) as a counter-trend long signal during a bearish trend', () => {
    const bars = [
      makeBar(0, 110, 110.2, 108.0, 108.5, -0.3),
      makeBar(1, 108.5, 108.8, 104.0, 104.2, -0.4),
      makeBar(2, 104.2, 104.5, 100.0, 101.0, -0.35),
    ];
    const bearSmc = makeBaseSmc({
      internalTrendBias: -1,
      swingTrendBias: -1,
      trailingSwings: [
        { kind: 'top', tag: 'Strong High', startIndex: 0, price: 110, color: '#ff5d45' },
        { kind: 'bottom', tag: 'Weak Low', startIndex: 2, price: 100, color: '#c8ff3d' },
      ],
      structures: [
        {
          id: 'bear-bos',
          internal: false,
          bias: 'bearish',
          tag: 'BOS',
          x1Index: 0,
          x2Index: 1,
          labelIndex: 1,
          price: 106,
          color: '#ff5d45',
          lineStyle: 'Solid',
          labelSize: 'Small',
        },
      ],
    });

    const res = evaluateSmcPlaybook({
      smcResult: bearSmc,
      bars,
      markPrice: 101.2, // 12% Discount in a bearish trend
      flow1s: -0.3,
      delta15s: -0.25,
    });

    expect(res.bias).toBe('bearish');
    // Step ③ stays OFF because 12% Discount is poor R:R for shorts and counter-trend for longs!
    expect(res.steps.map((s) => s.active)).toEqual([true, true, false, false]);
    expect(res.statusLabel).toBe('SHORT · AWAIT ③ POI');
  });
});

describe('SMC 2.0 Phase 2 — inspectSmcAtPoint', () => {
  it('hits elements in strict priority order, distinguishes FRESH vs MITIGATED OB/FVG + 50% C.E., and returns null on blank background', () => {
    const smc = makeBaseSmc({
      sweepPoints: [
        {
          id: 'sw-ssl',
          tag: 'SWEEP',
          bias: 'bullish',
          barIndex: 5,
          price: 100.2,
          color: '#c8ff3d',
        },
      ],
      equalHighsLows: [
        {
          id: 'eqh-1',
          tag: 'EQH',
          bias: 'bearish',
          x1Index: 4,
          y1: 109.2,
          x2Index: 9,
          y2: 109.2,
          labelIndex: 6,
          color: '#ff5d45',
          labelSize: 'Tiny',
        },
      ],
      structures: [
        {
          id: 'choch-1',
          internal: true,
          bias: 'bullish',
          tag: 'CHoCH',
          x1Index: 3,
          x2Index: 8,
          labelIndex: 5,
          price: 106.0,
          color: '#c8ff3d',
          lineStyle: 'Dashed',
          labelSize: 'Tiny',
        },
      ],
      swingOrderBlocks: [
        {
          id: 'ob-fresh',
          internal: false,
          bias: 'bullish',
          startIndex: 2,
          top: 102.0,
          bottom: 101.2,
          color: '#c8ff3d',
          bordered: true,
          impulseUsd: 25000,
          eatenUsd: 2000,
          fillPct: 0.12,
          eatenEdge: 101.9,
        },
        {
          id: 'ob-mit',
          internal: true,
          bias: 'bearish',
          startIndex: 2,
          top: 108.4,
          bottom: 107.6,
          color: '#ff5d45',
          bordered: false,
          impulseUsd: 18000,
          eatenUsd: 11000,
          fillPct: 0.55,
          eatenEdge: 108.04,
        },
      ],
      fairValueGaps: [
        {
          id: 'fvg-bisi',
          bias: 'bullish',
          startIndex: 4,
          endIndex: 12,
          top: 104.2,
          mid: 103.6,
          bottom: 103.0,
          color: '#c8ff3d',
          impulseUsd: 20000,
          eatenUsd: 0,
          fillPct: 0.05,
          eatenEdge: 104.14,
        },
        {
          id: 'fvg-sibi-mit',
          bias: 'bearish',
          startIndex: 4,
          endIndex: 12,
          top: 107.2,
          mid: 106.9,
          bottom: 106.6,
          color: '#ff5d45',
          impulseUsd: 14000,
          eatenUsd: 9000,
          fillPct: 0.4,
          eatenEdge: 106.84,
        },
      ],
    });

    // 1. SWEEP takes top priority even near Discount / Strong Low
    const sweepHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 5,
      price: 100.2,
      priceTolerance: 0.35,
      indexTolerance: 1.2,
      lastCandleIndex: 12,
    });
    expect(sweepHit?.kind).toBe('SWEEP');
    expect(sweepHit?.invalidation).toContain('$100.20');

    // 2. EQH explains BSL liquidity fuel trap & waiting for SWEEP
    const eqhHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 7,
      price: 109.2,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(eqhHit?.kind).toBe('EQH');
    expect(eqhHit?.logic).toContain('BSL');
    expect(eqhHit?.logic).toContain('SWEEP');
    expect(eqhHit?.invalidation).toContain('$109.20');

    // 3. CHoCH explains Body Close requirement and waiting for Fresh POI instead of market chasing
    const chochHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 6,
      price: 106.0,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(chochHit?.kind).toBe('CHOCH');
    expect(chochHit?.logic).toContain('实体收盘');
    expect(chochHit?.logic).toContain('Real-BBO');
    expect(chochHit?.invalidation).toContain('$100.00'); // Strong Low origin

    // 4. Strong Low vs Weak High
    const strongLowHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 10,
      price: 100.0,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(strongLowHit?.kind).toBe('STRONG_LOW');
    expect(strongLowHit?.logic).toContain('止损锚点');

    const weakHighHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 10,
      price: 110.0,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(weakHighHit?.kind).toBe('WEAK_HIGH');
    expect(weakHighHit?.logic).toContain('流动性目标池');

    // 5. FRESH OB (<0.35) vs MITIGATED OB (>=0.35)
    const freshObHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 8,
      price: 101.6,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(freshObHit?.kind).toBe('OB_FRESH');
    expect(freshObHit?.badge).toContain('FRESH');
    expect(freshObHit?.invalidation).toContain('$101.20');

    const mitObHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 8,
      price: 108.0,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(mitObHit?.kind).toBe('OB_MITIGATED');
    expect(mitObHit?.title).toContain('MITIGATED（已消耗，防二次击穿');

    // 6. FRESH BISI FVG vs MITIGATED SIBI FVG (both citing 50% C.E.)
    const freshFvgHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 9,
      price: 103.6,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(freshFvgHit?.kind).toBe('FVG_FRESH');
    expect(freshFvgHit?.badge).toContain('BISI');
    expect(freshFvgHit?.title).toContain('50% C.E. $103.60');

    const mitFvgHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 9,
      price: 106.9,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(mitFvgHit?.kind).toBe('FVG_MITIGATED');
    expect(mitFvgHit?.badge).toContain('SIBI');
    expect(mitFvgHit?.title).toContain('50% C.E. $106.90');

    // 7. Equilibrium band hit vs blank background miss
    const eqBandHit = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 10,
      price: 105.0,
      priceTolerance: 0.2,
      lastCandleIndex: 12,
    });
    expect(eqBandHit?.kind).toBe('RANGE_EQUILIBRIUM');

    // Blank space at price=102.55 (between OB top 102.0 and FVG bottom 103.0) returns null immediately
    const blankMiss = inspectSmcAtPoint({
      smcResult: smc,
      candleIndex: 10,
      price: 102.55,
      priceTolerance: 0.15,
      lastCandleIndex: 12,
    });
    expect(blankMiss).toBeNull();
  });
});

describe('SMC 2.0 Phase 2 — evaluatePreTradeGuard & gradeRoundSmcExecution', () => {
  it('surfaces passive & directional Pre-Trade R:R Guard alerts only when FLAT & RUNNING', () => {
    const smc = makeBaseSmc({
      swingOrderBlocks: [
        {
          id: 'ob-1',
          internal: false,
          bias: 'bullish',
          startIndex: 2,
          top: 102.5,
          bottom: 101.8,
          color: '#c8ff3d',
          bordered: true,
          impulseUsd: 20000,
          eatenUsd: 0,
          fillPct: 0,
          eatenEdge: 102.5,
        },
      ],
    });

    // Hidden when position is open
    expect(
      evaluatePreTradeGuard({
        status: 'RUNNING',
        positionSide: 'LONG',
        hoveredSide: 'LONG',
        smcResult: smc,
        markPrice: 103,
      }),
    ).toBeNull();

    // Hidden when unhovered in mid-range (55%)
    expect(
      evaluatePreTradeGuard({
        status: 'RUNNING',
        positionSide: 'FLAT',
        hoveredSide: null,
        smcResult: smc,
        markPrice: 105.5,
      }),
    ).toBeNull();

    // Passively alerts when unhovered in >=78% ceiling extreme
    const passiveCeiling = evaluatePreTradeGuard({
      status: 'RUNNING',
      positionSide: 'FLAT',
      hoveredSide: null,
      smcResult: smc,
      markPrice: 108.5, // 85%
    });
    expect(passiveCeiling?.tone).toBe('warning');
    expect(passiveCeiling?.summary).toContain('85%');
    expect(passiveCeiling?.summary).toContain('$105.00'); // 50% EQ

    // Hovering LONG at 85% ceiling flags danger R:R and points to Fresh POI $102.50
    const hoverLongCeiling = evaluatePreTradeGuard({
      status: 'RUNNING',
      positionSide: 'FLAT',
      hoveredSide: 'LONG',
      smcResult: smc,
      markPrice: 108.5,
    });
    expect(hoverLongCeiling?.tone).toBe('danger');
    expect(hoverLongCeiling?.summary).toContain('$102.50');

    // Hovering LONG at 24% Discount near Fresh OB flags favorable R:R + Strong Low $100.00
    const hoverLongFavorable = evaluatePreTradeGuard({
      status: 'RUNNING',
      positionSide: 'FLAT',
      hoveredSide: 'LONG',
      smcResult: smc,
      markPrice: 102.4,
    });
    expect(hoverLongFavorable?.tone).toBe('favorable');
    expect(hoverLongFavorable?.summary).toContain('$100.00');
  });

  it('decouples execution EV grade (A / B / C / NO FIRE) from single-round luck WIN/LOSS', () => {
    const bullSmc = makeBaseSmc({
      structures: [
        {
          id: 'bos-1',
          internal: false,
          bias: 'bullish',
          tag: 'BOS',
          x1Index: 1,
          x2Index: 4,
          labelIndex: 3,
          price: 105,
          color: '#c8ff3d',
          lineStyle: 'Solid',
          labelSize: 'Small',
        },
      ],
    });

    // GRADE A even on a single-round LOSS when entry followed structure + Discount + aligned flow
    const snapA = captureSmcEntrySnapshot({
      roundId: 'r-a',
      side: 'LONG',
      entryPrice: 103.0, // 30% Discount
      smcResult: bullSmc,
      flow1s: 0.25,
      delta15s: 0.18,
    });
    const gradeA = gradeRoundSmcExecution({
      status: 'LOSS',
      tradeCount: 1,
      firstEntry: snapA,
    });
    expect(gradeA.grade).toBe('A');
    expect(gradeA.label).toBe('GRADE A · 教科书狙击');
    expect(gradeA.summary).toContain('正期望');

    // GRADE B when trend-aligned LONG chases 68% above Equilibrium without Fresh POI retest
    const snapB = captureSmcEntrySnapshot({
      roundId: 'r-b',
      side: 'LONG',
      entryPrice: 106.8, // 68%
      smcResult: bullSmc,
      flow1s: 0.25,
      delta15s: 0.18,
    });
    const gradeB = gradeRoundSmcExecution({
      status: 'WIN',
      tradeCount: 1,
      firstEntry: snapB,
    });
    expect(gradeB.grade).toBe('B');
    expect(gradeB.label).toBe('GRADE B · 动量追击');
    expect(gradeB.summary).toContain('Real-BBO');

    // GRADE C on lucky WIN when chasing >=78% ceiling Premium (explicitly warns lucky micro-win is random variance & negative EV long-term)
    const snapC = captureSmcEntrySnapshot({
      roundId: 'r-c',
      side: 'LONG',
      entryPrice: 108.8, // 88% Premium ceiling
      smcResult: bullSmc,
      flow1s: 0.2,
      delta15s: 0.1,
    });
    const gradeCLuckyWin = gradeRoundSmcExecution({
      status: 'WIN',
      tradeCount: 1,
      netPnl: 0.45,
      firstEntry: snapC,
    });
    expect(gradeCLuckyWin.grade).toBe('C');
    expect(gradeCLuckyWin.label).toBe('GRADE C · 流动性燃料');
    expect(gradeCLuckyWin.summary).toContain('随机波动');
    expect(gradeCLuckyWin.summary).toContain('长期必亏');

    // GRADE C on counter-trend SHORT knife-catching without SWEEP + CHoCH
    const snapCounter = captureSmcEntrySnapshot({
      roundId: 'r-counter',
      side: 'SHORT',
      entryPrice: 107.0,
      smcResult: bullSmc,
      flow1s: -0.1,
      delta15s: -0.05,
    });
    expect(snapCounter.isCounterTrendKnife).toBe(true);
    expect(
      gradeRoundSmcExecution({
        status: 'LOSS',
        tradeCount: 1,
        firstEntry: snapCounter,
      }).grade,
    ).toBe('C');

    // NO FIRE affirms discipline when trade_count === 0 in compression
    const noFire = gradeRoundSmcExecution({
      status: 'LOSS',
      tradeCount: 0,
      firstEntry: null,
      wasMostlyCompression: true,
    });
    expect(noFire.grade).toBe('NO_FIRE');
    expect(noFire.label).toBe('NO FIRE · 纪律观望');
    expect(noFire.summary).toContain('空仓耐心');
  });

  it('degrades canvas opacity and switches border to dashed for MITIGATED (fillPct >= 0.35) OB and FVG', () => {
    expect(SMC_MITIGATED_FILL_PCT).toBe(0.35);
    const candles: ChartCanvasCandle[] = [
      {
        open: 101,
        high: 109,
        low: 100,
        close: 105,
        flow: 0.2,
        volume: 10,
        timestamp: '2026-12-26T10:00:00Z',
        isBull: true,
      },
    ];
    const minP = 99;
    const maxP = 111;
    const rangeP = maxP - minP;
    const smc = makeBaseSmc({
      premiumDiscountZones: [],
      trailingSwings: [],
      swingOrderBlocks: [
        {
          id: 'ob-fresh',
          internal: false,
          bias: 'bullish',
          startIndex: 0,
          top: 102.0,
          bottom: 100.5,
          color: '#11aa44',
          bordered: true,
          impulseUsd: 10000,
          eatenUsd: 1000,
          fillPct: 0.1,
          eatenEdge: 101.85,
        },
        {
          id: 'ob-mit',
          internal: false,
          bias: 'bearish',
          startIndex: 0,
          top: 108.5,
          bottom: 107.0,
          color: '#dd3344',
          bordered: true,
          impulseUsd: 10000,
          eatenUsd: 5000,
          fillPct: 0.5,
          eatenEdge: 107.75,
        },
      ],
    });

    const scene: ChartCanvasScene = {
      width: 900,
      height: 500,
      cssWidth: 900,
      cssHeight: 500,
      dpr: 1,
      visibleStart: 0,
      minP,
      maxP,
      rangeP,
      startOffset: 0,
      slotW: 40,
      candleW: 20,
      yForPrice: (p) => 18 + (1 - (p - minP) / rangeP) * 474,
      priceTicks: [],
      candles,
      heatmap: null,
      showVolume: false,
      showVwap: false,
      maxVol: 10,
      volBaseY: 500,
      volMaxH: 96,
      volMaPoints: [],
      vwapPoints: [],
      smc: { result: smc, combatFxEnabled: true },
      candleColors: null,
      overlays: [],
      latestX: 60,
    };

    const ctx = new RecordingCanvasContext();
    drawChartCanvas(ctx as unknown as CanvasRenderingContext2D, scene);

    const freshFill = ctx.fillRects.find((r) => r.fillStyle === '#11aa44');
    const mitFill = ctx.fillRects.find((r) => r.fillStyle === '#dd3344');
    expect(freshFill?.alpha).toBeCloseTo(0.09, 3);
    expect(mitFill?.alpha).toBeCloseTo(0.028, 3);

    const freshIntactBorder = ctx.strokeRects.find(
      (r) => r.strokeStyle === '#11aa44' && r.dash.length === 0,
    );
    const mitIntactBorder = ctx.strokeRects.find(
      (r) => r.strokeStyle === '#dd3344' && r.dash.join(',') === '4,3',
    );
    expect(freshIntactBorder).toBeTruthy();
    expect(mitIntactBorder).toBeTruthy();
  });
});

describe('SMC 2.0 Phase 2 — BTC/ZEC price formatting precision', () => {
  it('formats BTC high prices and ZEC mid prices clearly in SMC hover invalidation levels', () => {
    expect(fmtSmcPrice(104500.25)).toBe('$104,500.25');
    expect(fmtSmcPrice(512.34)).toBe('$512.34');

    const btcSmc = makeBaseSmc({
      sweepPoints: [
        {
          id: 'sw-btc-ssl',
          tag: 'SWEEP',
          bias: 'bullish',
          barIndex: 5,
          price: 104500.25,
          color: '#c8ff3d',
        },
      ],
    });
    const btcHit = inspectSmcAtPoint({
      smcResult: btcSmc,
      candleIndex: 5,
      price: 104500.25,
      priceTolerance: 0.5,
      indexTolerance: 1.2,
      lastCandleIndex: 12,
    });
    expect(btcHit?.kind).toBe('SWEEP');
    expect(btcHit?.title).toContain('$104,500.25');
    expect(btcHit?.invalidation).toContain('$104,500.25');

    const zecSmc = makeBaseSmc({
      sweepPoints: [
        {
          id: 'sw-zec-ssl',
          tag: 'SWEEP',
          bias: 'bullish',
          barIndex: 5,
          price: 512.34,
          color: '#c8ff3d',
        },
      ],
    });
    const zecHit = inspectSmcAtPoint({
      smcResult: zecSmc,
      candleIndex: 5,
      price: 512.34,
      priceTolerance: 0.2,
      indexTolerance: 1.2,
      lastCandleIndex: 12,
    });
    expect(zecHit?.kind).toBe('SWEEP');
    expect(zecHit?.title).toContain('$512.34');
    expect(zecHit?.invalidation).toContain('$512.34');
  });
});
