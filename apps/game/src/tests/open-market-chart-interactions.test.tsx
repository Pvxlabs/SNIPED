import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import type { ArenaRoundSnapshot } from '../api/arena-client.ts';
import { fmtPrice, OpenMarketChart } from '../arena/OpenMarketChart.tsx';
import type { SmcComputationResult } from '../arena/smart-money-concepts.ts';
import {
  installRecordingCanvasContext,
  recordedWickYs,
  type RecordingCanvasContext,
} from './canvas-mock.ts';

function makeSnapshot(count = 200): ArenaRoundSnapshot {
  const history = Array.from({ length: count }, (_, idx) => {
    const base = 2400 + idx;
    return {
      price: base,
      open: base - 0.5,
      high: base + 1,
      low: base - 1,
      close: base,
      flow: idx % 2 === 0 ? 0.2 : -0.2,
      volume: 10 + (idx % 5),
      timestamp: new Date(Date.UTC(2026, 11, 25, 10, 0, idx)).toISOString(),
    };
  });
  return {
    round_id: 'round-chart-1',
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
    trade_count: 0,
    position_side: 'FLAT',
    entry_price: null,
    liquidation_price: null,
    target_price: null,
    mark_price: history[history.length - 1].close,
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
    skills: [],
    history,
    events: [],
    stats: {
      rounds_played: 0,
      wins: 0,
      losses: 0,
      win_streak: 0,
      cumulative_pnl: 0,
    },
  } as ArenaRoundSnapshot;
}

function renderChart(count = 200, timeframe: '1s' | '1m' = '1s') {
  return render(
    <OpenMarketChart
      round={makeSnapshot(count)}
      laserShot={null}
      hitCallouts={[]}
      timeframe={timeframe}
    />,
  );
}

describe('OpenMarketChart interactions', () => {
  let canvasCtx: RecordingCanvasContext;

  beforeEach(() => {
    canvasCtx = installRecordingCanvasContext();
    vi.stubGlobal('requestAnimationFrame', (cb: FrameRequestCallback) => {
      cb(0);
      return 1;
    });
    vi.stubGlobal('cancelAnimationFrame', () => undefined);
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    vi.restoreAllMocks();
  });

  it('formats high-price BTC and mid-price ZEC levels cleanly across chart labels and axis ticks', () => {
    expect(fmtPrice(104500.25)).toBe('104,500.25');
    expect(fmtPrice(512.34)).toBe('512.34');
    expect(fmtPrice(2.3456)).toBe('2.3456');
    expect(fmtPrice(999.99)).toBe('999.99');

    const base = makeSnapshot(60);
    const history = Array.from({ length: 60 }, (_, idx) => {
      const price = 104400 + idx * 2;
      return {
        price,
        open: price - 0.5,
        high: price + 1.5,
        low: price - 1.5,
        close: price,
        flow: idx % 2 === 0 ? 0.2 : -0.2,
        volume: 12,
        timestamp: new Date(Date.UTC(2026, 11, 26, 10, 0, idx)).toISOString(),
      };
    });
    const btcSnapshot = {
      ...base,
      symbol: 'BTC-USDT',
      mark_price: history[history.length - 1].close,
      history,
    };
    render(
      <OpenMarketChart
        round={btcSnapshot}
        laserShot={null}
        hitCallouts={[]}
        timeframe="1s"
      />,
    );
    const axis = screen.getByTestId('chart-price-axis');
    expect(document.querySelector('.om-legend-ohlc')?.textContent).toContain('104,518.00');
    expect(axis.textContent).toMatch(/104,\d{3}\.\d{2}/);
    expect(axis.textContent).not.toContain('NaN');
  });

  it('zooms with wheel, shows LIVE button, and returns live when clicked', () => {
    renderChart(300);
    const plot = screen.getByTestId('arena-plot-area');
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');

    fireEvent.wheel(plot, { deltaY: -100, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(Number(plot.getAttribute('data-visible-count'))).toBeLessThan(60);
    const liveBtn = screen.getByTestId('chart-live-btn');
    expect(liveBtn.textContent).toContain('LIVE');

    fireEvent.click(liveBtn);
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');
    expect(screen.queryByTestId('chart-live-btn')).toBeNull();
  });

  it('pans with trackpad horizontal wheel (deltaX) without changing zoom and snaps back to live', () => {
    renderChart(300);
    const plot = screen.getByTestId('arena-plot-area');
    const liveLeft = Number(plot.getAttribute('data-left-edge'));
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');

    // Natural-scroll swipe right produces negative deltaX -> older history.
    fireEvent.wheel(plot, { deltaX: -120, deltaY: 0, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');
    expect(Number(plot.getAttribute('data-left-edge'))).toBeLessThan(liveLeft);
    expect(screen.getByTestId('chart-live-btn')).toBeTruthy();

    // Swipe back past the live edge restores live mode without zoom drift.
    fireEvent.wheel(plot, { deltaX: 300, deltaY: 0, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');

    // Shift + vertical wheel is treated as horizontal panning as well.
    fireEvent.wheel(plot, { deltaY: -90, shiftKey: true, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');
    expect(Number(plot.getAttribute('data-left-edge'))).toBeLessThan(liveLeft);
  });

  it('keeps vertical wheel and pinch zoom isolated from horizontal panning', () => {
    renderChart(300);
    const plot = screen.getByTestId('arena-plot-area');

    fireEvent.wheel(plot, { deltaX: 4, deltaY: -100, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(Number(plot.getAttribute('data-visible-count'))).toBeLessThan(60);

    fireEvent.doubleClick(plot);
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(plot.getAttribute('data-visible-count')).toBe('60.00');

    // Pinch gestures carry ctrlKey and must zoom even when deltaX dominates.
    fireEvent.wheel(plot, { ctrlKey: true, deltaX: -200, deltaY: -100, clientX: 450 });
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(Number(plot.getAttribute('data-visible-count'))).toBeLessThan(60);
  });

  it('pans by dragging, keeps manual mode, and double click resets live view', () => {
    renderChart(300);
    const plot = screen.getByTestId('arena-plot-area');
    const liveLeft = Number(plot.getAttribute('data-left-edge'));

    fireEvent.mouseDown(plot, { button: 0, clientX: 400 });
    fireEvent.mouseMove(window, { clientX: 520 });
    fireEvent.mouseUp(window);
    expect(plot.getAttribute('data-viewport-mode')).toBe('manual');
    expect(Number(plot.getAttribute('data-left-edge'))).toBeLessThan(liveLeft);
    expect(screen.getByTestId('chart-live-btn')).toBeTruthy();

    fireEvent.doubleClick(plot);
    expect(plot.getAttribute('data-viewport-mode')).toBe('live');
    expect(Number(plot.getAttribute('data-left-edge'))).toBeCloseTo(liveLeft, 2);
  });

  it('zooms y-axis by dragging price axis and auto-fits on double click', () => {
    renderChart(120);
    const axis = screen.getByTestId('chart-price-axis');
    expect(axis.getAttribute('data-y-zoom')).toBe('1.000');

    fireEvent.mouseDown(axis, { button: 0, clientY: 100 });
    fireEvent.mouseMove(window, { clientY: 180 });
    fireEvent.mouseUp(window);
    expect(Number(axis.getAttribute('data-y-zoom'))).not.toBeCloseTo(1, 3);

    fireEvent.doubleClick(axis);
    expect(axis.getAttribute('data-y-zoom')).toBe('1.000');
  });

  it('shows crosshair labels and linked OHLC on hover, restoring latest on leave', () => {
    renderChart(200);
    const plot = screen.getByTestId('arena-plot-area');
    const legend = document.querySelector('.om-legend-ohlc');
    expect(legend?.textContent).toContain('2,599.00');

    fireEvent.mouseMove(plot, { clientX: 300, clientY: 220 });
    expect(screen.getByTestId('chart-crosshair')).toBeTruthy();
    expect(screen.getByTestId('chart-crosshair-price')).toBeTruthy();
    expect(screen.getByTestId('chart-crosshair-time')).toBeTruthy();
    expect(legend?.textContent).not.toContain('2,599.00');

    fireEvent.mouseLeave(plot);
    expect(screen.queryByTestId('chart-crosshair')).toBeNull();
    expect(legend?.textContent).toContain('2,599.00');
  });

  it('renders timeframe in the axis corner and avoids left blank on short history', () => {
    renderChart(2, '1m');
    expect(document.querySelector('.om-axis-corner')?.textContent).toBe('1m');
    expect(screen.getByTestId('arena-plot-area').getAttribute('data-left-edge')).toBe('0.000');
    cleanup();
    renderChart(2, '1s');
    expect(document.querySelector('.om-axis-corner')?.textContent).toBe('1s');
  });

  it('removes TP/LIQ chart lines and keeps auto-fit anchored to candles after firing', () => {
    const base = makeSnapshot(60);
    const history = Array.from({ length: 60 }, (_, idx) => {
      const price = 2500 + Math.sin(idx / 4) * 2;
      return {
        price,
        open: price - 0.4,
        high: price + 0.8,
        low: price - 0.8,
        close: price,
        flow: idx % 2 === 0 ? 0.2 : -0.2,
        volume: 10,
        timestamp: new Date(Date.UTC(2026, 11, 25, 10, 0, idx)).toISOString(),
      };
    });
    const snap = {
      ...base,
      history,
      position_side: 'LONG' as const,
      entry_price: 2500,
      liquidation_price: 1800,
      target_price: 3200,
      mark_price: history[history.length - 1].close,
    };
    render(
      <OpenMarketChart
        round={snap}
        laserShot={null}
        hitCallouts={[]}
        timeframe="1s"
      />,
    );

    expect(screen.getByTestId('arena-entry-tag')).toBeTruthy();
    expect(document.querySelector('.tag-tp')).toBeNull();
    expect(document.querySelector('.tag-liq')).toBeNull();

    const plot = screen.getByTestId('arena-plot-area');
    expect(screen.getByTestId('arena-chart-canvas')).toBeTruthy();
    expect(plot.querySelectorAll('g[data-candle]')).toHaveLength(0);
    const ys = recordedWickYs(canvasCtx);
    expect(ys.length).toBeGreaterThan(0);
    expect(Math.max(...ys) - Math.min(...ys)).toBeGreaterThan(100);

    const tpLiqLines = Array.from(plot.querySelectorAll('svg.om-chart-svg line')).filter((line) => {
      const stroke = line.getAttribute('stroke');
      const dash = line.getAttribute('stroke-dasharray');
      return dash === '4 3' && (stroke === '#c8ff3d' || stroke === '#ff5d45');
    });
    expect(tpLiqLines).toHaveLength(0);
  });

  it('keeps translucent level tags above SVG and stops dashed lines outside tag rects', () => {
    const base = makeSnapshot(60);
    const history = Array.from({ length: 60 }, (_, idx) => {
      const price = 2500 + Math.sin(idx / 5) * 20;
      return {
        price,
        open: price - 0.5,
        high: price + 1,
        low: price - 1,
        close: price,
        flow: idx % 2 === 0 ? 0.2 : -0.2,
        volume: 10,
        timestamp: new Date(Date.UTC(2026, 11, 25, 10, 0, idx)).toISOString(),
      };
    });
    const snap = {
      ...base,
      history,
      position_side: 'LONG' as const,
      entry_price: 2500,
      liquidation_price: 1800,
      target_price: 3200,
      mark_price: history[history.length - 1].close,
    };
    render(
      <OpenMarketChart
        round={snap}
        laserShot={null}
        hitCallouts={[]}
        timeframe="1s"
        snipeTarget={{
          mode: 'QUICK',
          tpPrice: 2503.75,
          slPrice: 2496.25,
          tpRoePct: 15,
          slRoePct: -15,
        }}
      />,
    );

    const plot = screen.getByTestId('arena-plot-area');
    const mainSvg = plot.querySelector('svg.om-chart-svg');
    const layer = screen.getByTestId('arena-level-tags-layer');
    expect(mainSvg).toBeTruthy();
    expect(mainSvg!.compareDocumentPosition(layer) & Node.DOCUMENT_POSITION_FOLLOWING).not.toBe(0);

    const tags = Array.from(layer.querySelectorAll('.arena-level-tag'));
    expect(tags.length).toBeGreaterThanOrEqual(4);
    expect(tags).toContain(screen.getByTestId('arena-entry-tag'));
    expect(tags).toContain(screen.getByTestId('arena-breakeven-tag'));
    expect(tags).toContain(screen.getByTestId('arena-snipe-tp-tag'));
    expect(tags).toContain(screen.getByTestId('arena-snipe-sl-tag'));

    expect(screen.getByTestId('arena-breakeven-tag')).toHaveClass('is-offset-right');

    const lineXRange = (testId: string) => {
      const line = screen.getByTestId(testId);
      return [Number(line.getAttribute('x1')), Number(line.getAttribute('x2'))] as const;
    };
    const tagBounds = (testId: string) => {
      const tag = screen.getByTestId(testId);
      const x = Number(tag.getAttribute('data-label-x'));
      const width = Number(tag.getAttribute('data-label-width'));
      return { left: x, right: x + width };
    };
    for (const [tagId, lineId] of [
      ['arena-entry-tag', 'arena-entry-line'],
      ['arena-snipe-tp-tag', 'arena-snipe-tp-line'],
      ['arena-snipe-sl-tag', 'arena-snipe-sl-line'],
    ] as const) {
      const bounds = tagBounds(tagId);
      const [x1, x2] = lineXRange(lineId);
      expect(Math.abs(x1 - bounds.right)).toBeLessThanOrEqual(0.15);
      expect(x1).toBeLessThan(x2);
      expect(x2).toBe(900);
    }
    const beBounds = tagBounds('arena-breakeven-tag');
    const [beX1, beX2] = lineXRange('arena-breakeven-line');
    expect(beX1).toBe(0);
    expect(Math.abs(beX2 - beBounds.left)).toBeLessThanOrEqual(0.15);
    expect(beX2).toBeGreaterThan(beX1);

    const css = readFileSync(resolve(process.cwd(), 'src/styles.css'), 'utf8');
    expect(css).toContain('.arena-level-tags-layer');
    expect(css).toContain('.arena-level-tag.is-offset-right');
    const tagRuleBodies = [...css.matchAll(/\.arena-level-tag(?![\w-])[^{}]*\{([^}]*)\}/g)].map(
      (match) => match[1],
    );
    expect(tagRuleBodies.length).toBeGreaterThan(0);
    for (const body of tagRuleBodies) {
      const bg = /background:\s*([^;]+);/.exec(body)?.[1]?.trim();
      if (bg) {
        expect(bg).toBe('rgba(11, 16, 19, 0.72)');
      }
    }
  });

  it('does not compress candle Y-axis when QUICK TP/SL fall outside visible candle range', () => {
    const base = makeSnapshot(30);
    const tightHistory = Array.from({ length: 30 }, (_, idx) => {
      const price = 2500 + Math.sin(idx / 4) * 0.35;
      return {
        price,
        open: price - 0.08,
        high: price + 0.12,
        low: price - 0.12,
        close: price,
        flow: idx % 2 === 0 ? 0.1 : -0.1,
        volume: 10,
        timestamp: new Date(Date.UTC(2026, 11, 25, 10, 0, idx)).toISOString(),
      };
    });

    const flatSnap = {
      ...base,
      history: tightHistory,
      position_side: 'FLAT' as const,
      entry_price: null,
      liquidation_price: null,
      target_price: null,
      mark_price: tightHistory[tightHistory.length - 1].close,
    };

    const { rerender } = render(
      <OpenMarketChart round={flatSnap} laserShot={null} hitCallouts={[]} timeframe="1s" />,
    );
    const getWickSpan = () => {
      const ys = recordedWickYs(canvasCtx);
      expect(ys.length).toBeGreaterThan(0);
      return Math.max(...ys) - Math.min(...ys);
    };
    const flatSpan = getWickSpan();

    const activeSnap = {
      ...flatSnap,
      history: tightHistory.map((bar) => ({ ...bar })),
      position_side: 'LONG' as const,
      entry_price: 2500,
      liquidation_price: 2475,
      target_price: 2525,
    };
    canvasCtx.reset();
    rerender(
      <OpenMarketChart
        round={activeSnap}
        laserShot={null}
        hitCallouts={[]}
        timeframe="1s"
        snipeTarget={{
          mode: 'QUICK',
          tpPrice: 2503.75,
          slPrice: 2496.25,
          tpRoePct: 15,
          slRoePct: -15,
        }}
      />,
    );

    const activeSpan = getWickSpan();
    expect(Math.abs(activeSpan - flatSpan)).toBeLessThan(0.01);
    expect(screen.getByTestId('arena-entry-tag')).toBeTruthy();
    expect(screen.queryByTestId('arena-snipe-tp-line')).toBeNull();
    expect(screen.queryByTestId('arena-snipe-sl-line')).toBeNull();
  });

  it('renders SMC Playbook 4-step HUD and reveals/hides Tactical Hover Inspector on SMC targets vs blank background', () => {
    const base = makeSnapshot(30);
    const history = Array.from({ length: 30 }, (_, idx) => {
      const price = 2500 + idx * 0.5;
      return {
        price,
        open: price - 0.2,
        high: price + 0.6,
        low: price - 0.6,
        close: price,
        flow: 0.25,
        volume: 12,
        timestamp: new Date(Date.UTC(2026, 11, 26, 10, 0, idx)).toISOString(),
      };
    });
    const snap: ArenaRoundSnapshot = {
      ...base,
      history,
      mark_price: 2504,
      flow: 0.28,
    };
    const injectedSmc: SmcComputationResult = {
      structures: [
        {
          id: 'bos-ui-1',
          internal: false,
          bias: 'bullish',
          tag: 'BOS',
          x1Index: 2,
          x2Index: 20,
          labelIndex: 11,
          price: 2505,
          color: '#c8ff3d',
          lineStyle: 'Solid',
          labelSize: 'Small',
        },
      ],
      swingPoints: [],
      equalHighsLows: [],
      internalOrderBlocks: [],
      swingOrderBlocks: [
        {
          id: 'ob-ui-fresh',
          internal: false,
          bias: 'bullish',
          startIndex: 4,
          top: 2504.4,
          bottom: 2503.2,
          color: '#c8ff3d',
          bordered: true,
          impulseUsd: 30000,
          eatenUsd: 1000,
          fillPct: 0.08,
          eatenEdge: 2504.3,
        },
      ],
      fairValueGaps: [],
      trailingSwings: [
        { kind: 'top', tag: 'Weak High', startIndex: 28, price: 2515, color: '#ff5d45' },
        { kind: 'bottom', tag: 'Strong Low', startIndex: 0, price: 2499.4, color: '#c8ff3d' },
      ],
      premiumDiscountZones: [],
      mtfLevels: [],
      candleColors: [],
      internalTrendBias: 1,
      swingTrendBias: 1,
      combatEvents: [],
      isCompression: false,
      minStructSpan: 1.5,
      sweepPoints: [],
    };

    render(
      <OpenMarketChart
        round={snap}
        laserShot={null}
        hitCallouts={[]}
        smcResult={injectedSmc}
        timeframe="1s"
      />,
    );

    const hud = screen.getByTestId('smc-playbook-hud');
    expect(hud.getAttribute('data-active-steps')).toBe('4');
    expect(hud.textContent).toContain('LONG SNIPE · 4/4 READY');
    expect(screen.getByTestId('smc-playbook-step-1').getAttribute('data-active')).toBe('true');
    expect(screen.getByTestId('smc-playbook-step-4').getAttribute('data-active')).toBe('true');

    const plot = screen.getByTestId('arena-plot-area');
    vi.spyOn(plot, 'getBoundingClientRect').mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      right: 900,
      bottom: 500,
      width: 900,
      height: 500,
      toJSON: () => ({}),
    });

    // Hover over the Fresh Bullish OB around candleIndex ~15, price ~2503.8
    // Visible candles range: low min=2499.4, high max=2515.1 -> auto range ~[2495.6, 2518.9]
    const yFor2503_8 = 18 + (1 - (2503.8 - 2495.632) / (2518.868 - 2495.632)) * 474;
    fireEvent.mouseMove(plot, { clientX: 450, clientY: yFor2503_8 });
    const inspector = screen.getByTestId('smc-hover-inspector');
    expect(inspector.getAttribute('data-inspector-kind')).toBe('OB_FRESH');
    expect(inspector.textContent).toContain('FRESH');
    expect(inspector.textContent).toContain('失效边界');

    // Move cursor to blank background around price ~2510 (no OB, no BOS, no trailing swing) -> hides immediately
    const yFor2510 = 18 + (1 - (2510.0 - 2495.632) / (2518.868 - 2495.632)) * 474;
    fireEvent.mouseMove(plot, { clientX: 450, clientY: yFor2510 });
    expect(screen.queryByTestId('smc-hover-inspector')).toBeNull();
  });
});
