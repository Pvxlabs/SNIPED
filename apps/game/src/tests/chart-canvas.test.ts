import { describe, expect, it, vi } from 'vitest';

import {
  alignLineToDevicePixel,
  alignToDevicePixel,
  buildIndicatorSegments,
  computePriceAxisRange,
  drawChartCanvas,
  drawCvdCanvas,
  prepareCanvasContext,
  type ChartCanvasCandle,
  type ChartCanvasScene,
} from '../arena/chart-canvas.ts';
import type { SmcComputationResult } from '../arena/smart-money-concepts.ts';
import {
  CANDLE_COLORS,
  RecordingCanvasContext,
  recordedWickYs,
} from './canvas-mock.ts';

function makeCandles(): ChartCanvasCandle[] {
  return [
    {
      open: 100,
      high: 102,
      low: 99,
      close: 101,
      flow: 0.2,
      volume: 10,
      timestamp: '2026-12-25T10:00:00Z',
      isBull: true,
    },
    {
      open: 101,
      high: 101.5,
      low: 98,
      close: 99,
      flow: -0.2,
      volume: 20,
      timestamp: '2026-12-25T10:00:01Z',
      isBull: false,
    },
    {
      open: 99,
      high: 100,
      low: 98,
      close: 99,
      flow: 0,
      volume: 5,
      timestamp: '2026-12-25T10:00:02Z',
      isBull: true,
    },
  ];
}

function makeScene(overrides: Partial<ChartCanvasScene> = {}): ChartCanvasScene {
  const minP = 98;
  const maxP = 104;
  const rangeP = maxP - minP;
  const yForPrice = (price: number) => 18 + (1 - (price - minP) / rangeP) * 474;
  return {
    width: 900,
    height: 500,
    cssWidth: 900,
    cssHeight: 500,
    dpr: 1,
    visibleStart: 2,
    minP,
    maxP,
    rangeP,
    startOffset: 0,
    slotW: 40,
    candleW: 20,
    yForPrice,
    priceTicks: [{ y: 100 }, { y: 220 }],
    candles: makeCandles(),
    heatmap: null,
    showVolume: true,
    showVwap: true,
    maxVol: 20,
    volBaseY: 500,
    volMaxH: 96,
    volMaPoints: [
      { x: 20, y: 420 },
      { x: 60, y: 400 },
    ],
    vwapPoints: [
      { x: 20, y: 300 },
      { x: 60, y: 280 },
    ],
    smc: null,
    candleColors: null,
    overlays: [],
    latestX: 100,
    ...overrides,
  };
}

describe('chart-canvas geometry & DPR', () => {
  it('auto-fits price range only from visible candle high/low and supports Y zoom', () => {
    const candles = [
      { high: 2500.12, low: 2499.88 },
      { high: 2500.2, low: 2499.8 },
    ];
    const range = computePriceAxisRange(candles, 2500, 1);
    expect(range.minP).toBeLessThan(2499.8);
    expect(range.maxP).toBeGreaterThan(2500.2);
    expect(range.rangeP).toBeCloseTo(range.maxP - range.minP, 9);

    const zoomed = computePriceAxisRange(candles, 2500, 2);
    expect(zoomed.rangeP).toBeCloseTo(range.rangeP / 2, 6);
    expect(zoomed.minP).toBeGreaterThan(range.minP);
    expect(zoomed.maxP).toBeLessThan(range.maxP);

    const emptyRange = computePriceAxisRange([], 123.45, 1);
    expect(emptyRange.maxP).toBeGreaterThan(123.45);
    expect(emptyRange.minP).toBeLessThan(123.45);
  });

  it('snaps fill edges and stroked lines to device pixels for crisp rendering', () => {
    expect(alignToDevicePixel(10.3, 2)).toBe(10.5);
    expect(alignToDevicePixel(10.2, 1)).toBe(10);
    expect(alignLineToDevicePixel(10.2, 1, 1)).toBe(10.5);
    expect(alignLineToDevicePixel(10.2, 2, 1)).toBe(10);
  });

  it('prepares a DPR-aware backing store and guards null 2D contexts', () => {
    const ctx = new RecordingCanvasContext();
    const canvas = {
      width: 0,
      height: 0,
      getContext: vi.fn(() => ctx),
    } as unknown as HTMLCanvasElement;
    const prepared = prepareCanvasContext(canvas, 800, 400, 2);
    expect(prepared).not.toBeNull();
    expect(canvas.width).toBe(1600);
    expect(canvas.height).toBe(800);
    expect(prepared?.dpr).toBe(2);
    expect(ctx.transforms[0]).toEqual([2, 0, 0, 2, 0, 0]);
    expect(ctx.clears[0]).toEqual({ x: 0, y: 0, width: 800, height: 400 });

    const unsupported = {
      width: 0,
      height: 0,
      getContext: vi.fn(() => null),
    } as unknown as HTMLCanvasElement;
    expect(prepareCanvasContext(unsupported, 800, 400, 2)).toBeNull();
  });
});

describe('drawChartCanvas', () => {
  it('draws grid, aligned candles, volume bars, MA/VWAP and custom overlays', () => {
    const ctx = new RecordingCanvasContext();
    drawChartCanvas(
      ctx as unknown as CanvasRenderingContext2D,
      makeScene({
        overlays: [
          {
            color: '#f472b6',
            width: 1.5,
            alpha: 0.9,
            dash: [3, 3],
            segments: [
              [
                { x: 20, y: 150 },
                { x: 60, y: 130 },
              ],
            ],
            dots: [{ x: 60, y: 130 }],
          },
        ],
      }),
    );

    // Price grid: one path containing a move/line pair per tick.
    const gridStroke = ctx.strokes.find(
      (stroke) => stroke.strokeStyle === 'rgba(50, 59, 63, 0.38)',
    );
    expect(gridStroke).toBeTruthy();
    expect(gridStroke?.path.filter((op) => op.op === 'M')).toHaveLength(2);

    // Three wicks: bull green, bear red, flat inherits previous non-flat red.
    const wickYs = recordedWickYs(ctx);
    expect(wickYs).toHaveLength(6);
    expect(Math.max(...wickYs) - Math.min(...wickYs)).toBeGreaterThan(100);
    const wickColors = ctx.strokes
      .filter(
        (stroke) =>
          stroke.lineWidth === 1.2 &&
          CANDLE_COLORS.has(stroke.strokeStyle) &&
          stroke.path.length === 2,
      )
      .map((stroke) => stroke.strokeStyle);
    expect(wickColors).toEqual(['#c8ff3d', '#ff5d45', '#ff5d45']);
    expect(wickColors).not.toContain('#899194');

    // Candle bodies are pixel-aligned fill rects in matching colors.
    const bodies = ctx.fillRects.filter(
      (rect) => CANDLE_COLORS.has(rect.fillStyle) && rect.alpha === 1,
    );
    expect(bodies).toHaveLength(3);
    expect(bodies[0].width).toBe(20);

    // Volume bars + MA (yellow) + VWAP (dashed yellow) + custom overlay/dot.
    const volumeBars = ctx.fillRects.filter((rect) => rect.fillStyle.startsWith('rgba('));
    expect(volumeBars).toHaveLength(3);
    expect(
      ctx.strokes.some((stroke) => stroke.strokeStyle === '#ffd74a' && stroke.dash.length === 0),
    ).toBe(true);
    expect(
      ctx.strokes.some(
        (stroke) =>
          stroke.strokeStyle === '#ffd74a' && stroke.dash.join(',') === '4,3',
      ),
    ).toBe(true);
    const overlayStroke = ctx.strokes.find((stroke) => stroke.strokeStyle === '#f472b6');
    expect(overlayStroke).toBeTruthy();
    expect(overlayStroke?.dash).toEqual([3, 3]);
    expect(ctx.strokes.some((stroke) => stroke.path.some((op) => op.op === 'A'))).toBe(true);
  });


  it('inherits last non-flat direction for flat candles and volume bars (default bull)', () => {
    const flat = (open: number, volume: number): ChartCanvasCandle => ({
      open,
      high: open + 0.5,
      low: open - 0.5,
      close: open,
      flow: 0,
      volume,
      timestamp: '2026-12-25T10:00:00Z',
      isBull: true,
    });
    const candles: ChartCanvasCandle[] = [
      flat(100, 10),
      flat(100, 11),
      { ...flat(100, 12), close: 101, high: 101.5, isBull: true },
      flat(101, 13),
      { ...flat(101, 14), close: 100, low: 99.5, isBull: false },
      flat(100, 15),
    ];
    const ctx = new RecordingCanvasContext();
    drawChartCanvas(
      ctx as unknown as CanvasRenderingContext2D,
      makeScene({ candles, visibleStart: 0 }),
    );

    const wickColors = ctx.strokes
      .filter(
        (stroke) =>
          stroke.lineWidth === 1.2 &&
          CANDLE_COLORS.has(stroke.strokeStyle) &&
          stroke.path.length === 2,
      )
      .map((stroke) => stroke.strokeStyle);
    expect(wickColors).toEqual([
      '#c8ff3d',
      '#c8ff3d',
      '#c8ff3d',
      '#c8ff3d',
      '#ff5d45',
      '#ff5d45',
    ]);
    expect(wickColors).not.toContain('#899194');

    const volumeColors = ctx.fillRects
      .filter((rect) => rect.fillStyle.startsWith('rgba(') && rect.alpha === 1)
      .map((rect) => rect.fillStyle);
    expect(volumeColors).toEqual([
      'rgba(200, 255, 61, 0.26)',
      'rgba(200, 255, 61, 0.26)',
      'rgba(200, 255, 61, 0.26)',
      'rgba(200, 255, 61, 0.26)',
      'rgba(255, 93, 69, 0.28)',
      'rgba(255, 93, 69, 0.28)',
    ]);
  });

  it('draws SMC zones, blocks and BOS structure lines on the canvas', () => {
    const smcResult = {
      structures: [
        {
          id: 'st-1',
          internal: false,
          bias: 'bullish',
          tag: 'BOS',
          x1Index: 2,
          x2Index: 3,
          labelIndex: 3,
          price: 101,
          color: '#089981',
          lineStyle: 'Dashed',
          labelSize: 'Small',
        },
      ],
      swingPoints: [],
      equalHighsLows: [],
      internalOrderBlocks: [],
      swingOrderBlocks: [],
      fairValueGaps: [],
      trailingSwings: [],
      premiumDiscountZones: [
        {
          kind: 'Premium',
          startIndex: 2,
          endIndex: 3,
          top: 103,
          bottom: 102,
          labelIndex: 3,
          labelPrice: 102.5,
          color: '#ff5d45',
        },
      ],
      mtfLevels: [],
      candleColors: [],
      internalTrendBias: 1,
      swingTrendBias: 1,
      combatEvents: [],
    } as unknown as SmcComputationResult;

    const ctx = new RecordingCanvasContext();
    drawChartCanvas(
      ctx as unknown as CanvasRenderingContext2D,
      makeScene({ smc: { result: smcResult, combatFxEnabled: true } }),
    );

    expect(
      ctx.fillRects.some(
        (rect) => rect.fillStyle === '#ff5d45' && Math.abs(rect.alpha - 0.14) < 1e-6,
      ),
    ).toBe(true);
    const structureStroke = ctx.strokes.find((stroke) => stroke.strokeStyle === '#089981');
    expect(structureStroke).toBeTruthy();
    expect(structureStroke?.dash).toEqual([5, 3]);
    expect(structureStroke?.lineWidth).toBe(1.45);
  });
});

describe('drawCvdCanvas', () => {
  it('draws zero baseline, EMA, clipped gradient areas and dual-color waveform', () => {
    const ctx = new RecordingCanvasContext();
    drawCvdCanvas(ctx as unknown as CanvasRenderingContext2D, {
      width: 900,
      height: 120,
      cssWidth: 900,
      cssHeight: 120,
      dpr: 1,
      zeroY: 60,
      cvdPoints: [
        { x: 0, y: 80 },
        { x: 450, y: 30 },
        { x: 900, y: 70 },
      ],
      emaPoints: [
        { x: 0, y: 60 },
        { x: 450, y: 60 },
        { x: 900, y: 60 },
      ],
    });

    expect(ctx.clipCount).toBe(2);
    expect(ctx.fills.some((fill) => fill.fillStyle === 'gradient')).toBe(true);
    expect(
      ctx.strokes.some(
        (stroke) => stroke.strokeStyle === 'rgba(137, 145, 148, 0.28)' && stroke.dash.join(',') === '3,3',
      ),
    ).toBe(true);
    expect(
      ctx.strokes.some(
        (stroke) => stroke.strokeStyle === 'rgba(233, 231, 222, 0.28)' && stroke.dash.join(',') === '3,3',
      ),
    ).toBe(true);
    expect(ctx.strokes.some((stroke) => stroke.strokeStyle === '#c8ff3d' && stroke.lineWidth === 1.75)).toBe(
      true,
    );
    expect(ctx.strokes.some((stroke) => stroke.strokeStyle === '#ff5d45' && stroke.lineWidth === 1.75)).toBe(
      true,
    );
  });
});

describe('buildIndicatorSegments', () => {
  it('splits null gaps into separate canvas polyline segments', () => {
    const segments = buildIndicatorSegments(
      [1, 2, null, 4, 5],
      5,
      10,
      20,
      (value) => 100 - value,
    );
    expect(segments).toHaveLength(2);
    expect(segments[0]).toEqual([
      { x: 20, y: 99 },
      { x: 40, y: 98 },
    ]);
    expect(segments[1]).toEqual([
      { x: 80, y: 96 },
      { x: 100, y: 95 },
    ]);
  });
});
