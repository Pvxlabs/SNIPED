import { describe, expect, it } from 'vitest';
import {
  computeSmartMoneyConcepts,
  DEFAULT_SMC_CONFIG,
  LUXALGO_ORIGINAL_SMC_CONFIG,
  MONO_BULLISH,
  MONO_BEARISH,
  type SmcInputBar,
} from '../arena/smart-money-concepts.ts';

function buildWaveBars(count = 160): SmcInputBar[] {
  const bars: SmcInputBar[] = [];
  let prevClose = 1500;
  const baseMs = Date.parse('2026-12-23T00:00:00Z');
  for (let i = 0; i < count; i++) {
    // Multi-frequency wave with trend upward so BOS, CHoCH, OB, FVG, Swings, and Zones all trigger
    const wave = Math.sin(i * 0.22) * 3.2 + Math.sin(i * 0.07) * 5.5 + i * 0.045;
    let close = Number((1500 + wave).toFixed(2));
    // Inject clean impulsive bullish FVG around bar 142
    if (i === 141) close = prevClose + 2.8;
    if (i === 142) close = prevClose + 1.4;
    const open = prevClose;
    const high = i === 140 ? Math.max(open, close) + 0.05 : Math.max(open, close) + 0.35;
    const low = i === 142 ? Math.min(open, close) - 0.02 : Math.min(open, close) - 0.35;
    bars.push({
      open,
      high,
      low,
      close,
      timestamp: new Date(baseMs + i * 1000).toISOString(),
    });
    prevClose = close;
  }
  return bars;
}

describe('Smart Money Concepts [LuxAlgo] engine', () => {
  it('computes Internal/Swing BOS & CHoCH, Order Blocks, FVG, Trailing Swings, MTF & Premium/Discount Zones', () => {
    const bars = buildWaveBars(180);
    const res = computeSmartMoneyConcepts(bars, {
      ...DEFAULT_SMC_CONFIG,
      swingsLength: 12,
      equalHighsLowsThreshold: 0.45,
      showTrend: true,
    });

    expect(res.structures.length).toBeGreaterThan(0);
    expect(res.structures.some((s) => s.internal)).toBe(true);
    expect(res.structures.some((s) => !s.internal)).toBe(true);
    expect(res.swingPoints.length).toBeGreaterThan(0);
    expect(res.internalOrderBlocks.length + res.swingOrderBlocks.length).toBeGreaterThan(0);
    expect(res.fairValueGaps.length).toBeGreaterThan(0);
    expect(res.trailingSwings.length).toBe(2);
    expect(res.premiumDiscountZones.map((z) => z.kind)).toEqual(['Premium', 'Equilibrium', 'Discount']);
    expect(res.mtfLevels.map((m) => m.tag)).toContain('P1MH');
    expect(res.mtfLevels.map((m) => m.tag)).toContain('P1ML');
    expect(res.candleColors.every((c) => c !== null)).toBe(true);
  });

  it('respects Present mode and Monochrome style accurately', () => {
    const bars = buildWaveBars(180);
    const res = computeSmartMoneyConcepts(bars, {
      ...LUXALGO_ORIGINAL_SMC_CONFIG,
      mode: 'Present',
      style: 'Monochrome',
      swingsLength: 12,
      showSwings: true,
      showPremiumDiscountZones: true,
    });

    // Present mode caps structure lines to at most 4 (1 per call site: ibull, ibear, sbull, sbear)
    expect(res.structures.length).toBeLessThanOrEqual(4);
    expect(res.swingPoints.length).toBeLessThanOrEqual(1);
    for (const s of res.structures) {
      expect([MONO_BULLISH, MONO_BEARISH]).toContain(s.color);
    }
    const prem = res.premiumDiscountZones.find((z) => z.kind === 'Premium');
    const disc = res.premiumDiscountZones.find((z) => z.kind === 'Discount');
    expect(prem?.color).toBe(MONO_BEARISH);
    expect(disc?.color).toBe(MONO_BULLISH);
  });

  it('tracks live FVG HP depletion and emits FVG_CLEARED combat notional on full breach', () => {
    const baseTime = Date.parse('2026-12-25T00:00:00Z');
    const mkBar = (idx: number, open: number, high: number, low: number, close: number, volume: number, flow: number) => ({
      open,
      high,
      low,
      close,
      volume,
      flow,
      timestamp: new Date(baseTime + idx * 1000).toISOString(),
    });
    // Bar 0..2 creates a clean Bearish FVG between bottom=2000 and top=2010
    const partialBars = [
      mkBar(0, 2012, 2014, 2010, 2011, 2.0, -0.5),
      mkBar(1, 2011, 2011, 1998, 1999, 8.0, -6.0),
      mkBar(2, 1999, 2000, 1995, 1996, 3.0, -1.5),
      // Bar 3 rallies halfway into the Bearish FVG (high=2005 -> 50% filled)
      mkBar(3, 1996, 2005, 1996, 2004, 5.0, 4.0),
    ];
    const partialRes = computeSmartMoneyConcepts(partialBars, {
      ...LUXALGO_ORIGINAL_SMC_CONFIG,
      showFairValueGaps: true,
      fairValueGapsThreshold: false,
    });
    expect(partialRes.fairValueGaps.length).toBe(1);
    expect(partialRes.fairValueGaps[0].bias).toBe('bearish');
    expect(partialRes.fairValueGaps[0].fillPct).toBeCloseTo(0.5, 2);
    expect(partialRes.fairValueGaps[0].eatenUsd).toBeGreaterThan(5000);

    // Bar 4 blasts completely through the top (2010) -> Bearish FVG wiped by bulls!
    const clearedBars = [
      ...partialBars,
      mkBar(4, 2004, 2013, 2003, 2012, 6.0, 5.0),
    ];
    const clearedRes = computeSmartMoneyConcepts(clearedBars, {
      ...LUXALGO_ORIGINAL_SMC_CONFIG,
      showFairValueGaps: true,
      fairValueGapsThreshold: false,
    });
    expect(clearedRes.fairValueGaps.filter((f) => f.bias === 'bearish').length).toBe(0);
    const clearEv = clearedRes.combatEvents.find((e) => e.kind === 'FVG_CLEARED');
    expect(clearEv).toBeDefined();
    expect(clearEv?.bias).toBe('bullish');
    expect(clearEv?.barIndex).toBe(4);
    expect(clearEv?.notionalUsd).toBeGreaterThan(15000);
  });

  it('recovers 1s flat-top plateau pivots, expands zero-range 1s OB thickness, and starts TTL at confirmation bar', () => {
    const baseTime = Date.parse('2026-12-25T01:00:00Z');
    const mk = (idx: number, o: number, h: number, l: number, c: number, v = 3.0) => ({
      open: o,
      high: h,
      low: l,
      close: c,
      volume: v,
      flow: c >= o ? 1.2 : -1.2,
      timestamp: new Date(baseTime + idx * 1000).toISOString(),
    });

    const bars: SmcInputBar[] = [];
    // Bars 0..5: establish initial low at 1500, rally to ask-wall plateau 1505.00 held across two consecutive 1s bars (5 and 6)
    bars.push(mk(0, 1501, 1501.2, 1500.0, 1500.4));
    bars.push(mk(1, 1500.4, 1501.5, 1500.3, 1501.4));
    bars.push(mk(2, 1501.4, 1502.8, 1501.3, 1502.6));
    bars.push(mk(3, 1502.6, 1503.9, 1502.5, 1503.7));
    bars.push(mk(4, 1503.7, 1504.6, 1503.6, 1504.5));
    bars.push(mk(5, 1504.5, 1505.0, 1504.4, 1505.0)); // Plateau top bar 1
    bars.push(mk(6, 1505.0, 1505.0, 1504.6, 1504.7)); // Plateau top bar 2 (exact tie high === 1505.0)
    // Pull back and consolidate for 48 seconds (including a zero-range flat 1s low bar at 1502.0)
    for (let k = 7; k <= 54; k++) {
      if (k === 48) {
        // Zero-range flat 1s bar (open=high=low=close=1502.0)
        bars.push(mk(k, 1502.0, 1502.0, 1502.0, 1502.0, 4.0));
      } else {
        bars.push(mk(k, 1503.0, 1503.4, 1502.6, 1503.1, 2.0));
      }
    }
    // Bar 55: strong bullish breakout above 1505.00 plateau (after 49s consolidation > 45s TTL!)
    bars.push(mk(55, 1503.2, 1506.4, 1503.1, 1506.1, 12.0));

    const res = computeSmartMoneyConcepts(bars, {
      ...DEFAULT_SMC_CONFIG,
      orderBlockMaxAgeBars: 45,
    });

    // 1. Flat-top plateau pivot at 1505.0 was detected (not overwritten by flat sideways chop) and broken at bar 55
    expect(res.structures.some((s) => s.bias === 'bullish' && s.price === 1505.0)).toBe(true);
    // 2. Newly confirmed Bullish OB survives even though consolidation took >45s (TTL starts at createdAtBar=55)
    const bullObs = [...res.internalOrderBlocks, ...res.swingOrderBlocks].filter((o) => o.bias === 'bullish');
    expect(bullObs.length).toBeGreaterThan(0);
    // 3. Zero-range 1s flat bar at 1502.0 was expanded to non-zero microstructure thickness
    for (const ob of bullObs) {
      expect(ob.top - ob.bottom).toBeGreaterThan(0.1);
      expect(ob.impulseUsd).toBeGreaterThan(1000);
    }
  });

  it('spawns a non-overlapping launchpad Internal OB beneath an impulsive 1s FVG after a short 2-bar pause', () => {
    const baseTime = Date.parse('2026-12-25T02:00:00Z');
    const mk = (idx: number, o: number, h: number, l: number, c: number, v = 4.0) => ({
      open: o,
      high: h,
      low: l,
      close: c,
      volume: v,
      flow: c >= o ? 2.0 : -1.0,
      timestamp: new Date(baseTime + idx * 1000).toISOString(),
    });

    // Smooth uptrend with only a 2-second pause (too short for 5-bar pivot) followed by violent displacement + FVG
    const bars: SmcInputBar[] = [
      mk(0, 1500.0, 1500.5, 1499.9, 1500.4),
      mk(1, 1500.4, 1500.9, 1500.3, 1500.8),
      mk(2, 1500.8, 1501.2, 1500.7, 1501.1),
      mk(3, 1501.1, 1501.2, 1500.8, 1500.9), // 2s micro-pause bar 1
      mk(4, 1500.9, 1501.0, 1500.75, 1500.85), // 2s micro-pause bar 2 (pre-displacement base, high=1501.0)
      mk(5, 1500.85, 1503.4, 1500.85, 1503.2, 15.0), // Violent bullish displacement candle
      mk(6, 1503.2, 1503.9, 1502.4, 1503.7, 10.0), // Completes FVG (low 1502.4 > bar4.high 1501.0)
    ];

    const res = computeSmartMoneyConcepts(bars, DEFAULT_SMC_CONFIG);
    const bullFvg = res.fairValueGaps.find((f) => f.bias === 'bullish');
    const bullOb = res.internalOrderBlocks.find((o) => o.bias === 'bullish');
    expect(bullFvg).toBeDefined();
    expect(bullOb).toBeDefined();
    // Launchpad OB sits cleanly at or below FVG bottom (no ugly overlap)
    expect(bullOb!.top).toBeLessThanOrEqual(bullFvg!.bottom + 1e-6);
    expect(bullOb!.top).toBeGreaterThan(bullOb!.bottom);
  });
  it('suppresses PREMIUM/DISCOUNT zones and 1-tick fake BOS/CHoCH in 2-tick 1s compression', () => {
    const baseTime = Date.parse('2026-12-25T03:00:00Z');
    const mk = (idx: number, o: number, h: number, l: number, c: number) => ({
      open: o,
      high: h,
      low: l,
      close: c,
      volume: 4.0,
      flow: idx % 2 === 0 ? 0.2 : -0.2,
      timestamp: new Date(baseTime + idx * 1000).toISOString(),
    });
    const bars: SmcInputBar[] = [];
    for (let i = 0; i < 60; i++) {
      const mid = i % 2 === 0 ? 65.79 : 65.8;
      const close = i % 3 === 0 ? 65.78 : i % 3 === 1 ? 65.8 : 65.79;
      const high = Math.max(openHigh(i), close, mid);
      const low = Math.min(openLow(i), close);
      const open = i === 0 ? 65.79 : bars[i - 1].close;
      bars.push(mk(i, open, Math.min(65.8, Math.max(high, 65.78)), Math.min(65.8, Math.max(low, 65.78)), close));
    }
    function openHigh(i: number): number {
      return i % 4 === 0 ? 65.8 : 65.79;
    }
    function openLow(i: number): number {
      return i % 4 === 0 ? 65.78 : 65.79;
    }
    const res = computeSmartMoneyConcepts(bars, {
      ...DEFAULT_SMC_CONFIG,
      swingsLength: 5,
      equalHighsLowsLength: 3,
      roundTripFeeBps: 3,
    });
    expect(res.isCompression).toBe(true);
    expect(res.minStructSpan ?? 0).toBeGreaterThanOrEqual((65.79 * 2.5 * 3) / 10_000);
    expect(res.premiumDiscountZones.some((z) => z.kind === 'Premium')).toBe(false);
    expect(res.premiumDiscountZones.some((z) => z.kind === 'Discount')).toBe(false);
    expect(res.premiumDiscountZones.some((z) => z.kind === 'Compression')).toBe(true);
    // Every BOS/CHoCH in a 2-tick range must be filtered out by displacement gate
    expect(res.structures.length).toBe(0);
    expect(res.sweepPoints?.length ?? 0).toBe(0);
  });

  it('requires real orderflow for 1s OB/FVG and detects volume-backed BOS plus liquidity SWEEP', () => {
    const baseTime = Date.parse('2026-12-25T04:00:00Z');
    const mk = (idx: number, o: number, h: number, l: number, c: number, v: number, flow = 0) => ({
      open: o,
      high: h,
      low: l,
      close: c,
      volume: v,
      flow,
      timestamp: new Date(baseTime + idx * 1000).toISOString(),
    });
    const base = [
      mk(0, 99.0, 99.5, 98.5, 99.0, 4, 0.1),
      mk(1, 99.0, 99.2, 98.2, 98.4, 4, -0.1),
      mk(2, 98.4, 98.6, 98.0, 98.2, 4, -0.2),
      mk(3, 98.2, 99.0, 98.1, 98.9, 4, 0.2),
      mk(4, 98.9, 99.8, 98.8, 99.7, 4, 0.3),
      mk(5, 99.7, 100.4, 99.6, 100.3, 4, 0.3),
      mk(6, 100.3, 100.8, 100.2, 100.7, 4, 0.3),
      mk(7, 100.7, 101.0, 100.5, 100.8, 4, 0.2),
      mk(8, 100.8, 100.9, 100.3, 100.4, 4, -0.1),
      mk(9, 100.4, 100.6, 99.9, 100.0, 4, -0.2),
      mk(10, 100.0, 100.3, 99.4, 99.5, 4, -0.2),
      mk(11, 99.5, 99.8, 99.2, 99.4, 4, -0.1),
      mk(12, 99.4, 99.9, 99.3, 99.8, 4, 0.1),
      mk(13, 99.8, 100.1, 99.5, 99.9, 4, 0.1),
      mk(14, 99.9, 100.2, 99.4, 99.6, 4, -0.1),
      mk(15, 99.6, 100.0, 99.3, 99.8, 4, 0.1),
      mk(16, 99.8, 100.2, 99.4, 99.7, 4, 0.0),
      mk(17, 99.7, 100.1, 99.3, 99.9, 4, 0.1),
      mk(18, 99.9, 100.2, 99.4, 99.6, 4, -0.1),
      mk(19, 99.6, 100.1, 99.3, 100.0, 4, 0.1),
    ];
    const cfg = {
      ...DEFAULT_SMC_CONFIG,
      swingsLength: 5,
      equalHighsLowsLength: 3,
      roundTripFeeBps: 3,
      fairValueGapsThreshold: false,
    };

    // Bar 20 sweeps swing high 101.00 with upper wick and closes back below
    const sweepBar = mk(20, 100.0, 101.15, 99.4, 100.2, 6, -0.2);
    // Bar 21 bullish displacement with strong real volume and aligned flow
    const impulse = mk(21, 100.2, 103.0, 100.1, 102.8, 60, 0.9);
    const follow = mk(22, 102.8, 103.6, 102.0, 103.2, 40, 0.7);
    const backed = computeSmartMoneyConcepts([...base, sweepBar, impulse, follow], cfg);
    expect(backed.swingPoints.some((sp) => sp.tag === 'SWEEP')).toBe(true);
    expect(backed.sweepPoints?.some((sp) => sp.tag === 'SWEEP')).toBe(true);
    expect(backed.structures.some((st) => st.bias === 'bullish' && (st.tag === 'BOS' || st.tag === 'CHoCH'))).toBe(true);
    expect(backed.internalOrderBlocks.length + backed.swingOrderBlocks.length).toBeGreaterThan(0);
    expect(backed.fairValueGaps.some((fvg) => fvg.bias === 'bullish' && fvg.startIndex >= 21)).toBe(true);

    // Same impulse on a completely zero-volume gap frame (prev 2 bars also zero) must not create fake OB
    const zeroGap = [
      ...base.slice(0, 19),
      mk(19, 99.6, 100.1, 99.3, 100.0, 0, 0),
      mk(20, 100.0, 101.15, 99.4, 100.2, 0, 0),
      mk(21, 100.2, 103.0, 100.1, 102.8, 0, 0),
      mk(22, 102.8, 103.6, 102.0, 103.2, 0, 0),
    ];
    const unbacked = computeSmartMoneyConcepts(zeroGap, cfg);
    expect(unbacked.internalOrderBlocks.length + unbacked.swingOrderBlocks.length).toBe(0);
    expect(unbacked.fairValueGaps.some((fvg) => fvg.startIndex >= 21)).toBe(false);
  });

});
