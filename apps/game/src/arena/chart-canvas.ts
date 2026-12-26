import { clampYAxisZoom } from './chart-viewport.ts';
import { SMC_MITIGATED_FILL_PCT } from './smc-playbook.ts';
import type {
  SmcComputationResult,
  SmcLineStyle,
} from './smart-money-concepts.ts';

export interface CanvasPoint {
  readonly x: number;
  readonly y: number;
}

export interface ChartCanvasCandle {
  readonly open: number;
  readonly high: number;
  readonly low: number;
  readonly close: number;
  readonly flow: number;
  readonly volume: number;
  readonly timestamp: string;
  readonly isBull: boolean;
}

export interface ChartCanvasHeatmapBand {
  readonly y: number;
  readonly cells: readonly {
    readonly x: number;
    readonly fill: string;
    readonly opacity: number;
  }[];
}

export interface ChartCanvasLineSeries {
  readonly color: string;
  readonly width: number;
  readonly alpha: number;
  readonly dash?: readonly number[];
  readonly segments: readonly (readonly CanvasPoint[])[];
  readonly dots?: readonly CanvasPoint[];
}

export interface ChartCanvasSmcScene {
  readonly result: SmcComputationResult;
  readonly combatFxEnabled: boolean;
}

export interface ChartCanvasScene {
  readonly width: number;
  readonly height: number;
  readonly cssWidth: number;
  readonly cssHeight: number;
  readonly dpr: number;
  readonly visibleStart: number;
  readonly minP: number;
  readonly maxP: number;
  readonly rangeP: number;
  readonly startOffset: number;
  readonly slotW: number;
  readonly candleW: number;
  readonly yForPrice: (price: number) => number;
  readonly priceTicks: readonly { readonly y: number }[];
  readonly candles: readonly ChartCanvasCandle[];
  readonly heatmap?: readonly ChartCanvasHeatmapBand[] | null;
  readonly showVolume: boolean;
  readonly showVwap: boolean;
  readonly maxVol: number;
  readonly volBaseY: number;
  readonly volMaxH: number;
  readonly volMaPoints: readonly CanvasPoint[];
  readonly vwapPoints: readonly CanvasPoint[];
  readonly smc?: ChartCanvasSmcScene | null;
  readonly candleColors?: readonly (string | null)[] | null;
  readonly overlays: readonly ChartCanvasLineSeries[];
  readonly latestX: number;
}

export interface ChartCanvasCvdScene {
  readonly width: number;
  readonly height: number;
  readonly cssWidth: number;
  readonly cssHeight: number;
  readonly dpr: number;
  readonly zeroY: number;
  readonly cvdPoints: readonly CanvasPoint[];
  readonly emaPoints: readonly CanvasPoint[];
}

export interface PriceAxisRange {
  readonly minP: number;
  readonly maxP: number;
  readonly autoMinP: number;
  readonly autoMaxP: number;
  readonly rangeP: number;
}

/**
 * Auto-fit price range strictly from visible candle high/low values.
 * Entry/TP/SL/LIQ levels never participate, so firing a shot cannot compress
 * the candle Y-axis; out-of-view tactical levels simply clip naturally.
 */
export function computePriceAxisRange(
  candles: readonly { readonly high: number; readonly low: number }[],
  lastPrice: number,
  yAxisZoom = 1,
): PriceAxisRange {
  const scaleValues = candles.flatMap((c) => [c.high, c.low]);
  if (scaleValues.length === 0) scaleValues.push(lastPrice);
  const sMin = Math.min(...scaleValues);
  const sMax = Math.max(...scaleValues);
  const spread = sMax - sMin;
  const padPrice = spread > 0 ? spread * 0.24 : Math.max(0.1, lastPrice * 0.0008);
  const autoMinP = sMin - padPrice;
  const autoMaxP = sMax + padPrice;
  const effectiveZoom = clampYAxisZoom(yAxisZoom);
  const autoCenterP = (autoMinP + autoMaxP) / 2;
  const autoHalfP = Math.max(1e-9, (autoMaxP - autoMinP) / 2);
  const minP = autoCenterP - autoHalfP / effectiveZoom;
  const maxP = autoCenterP + autoHalfP / effectiveZoom;
  const rangeP = Math.max(1e-9, maxP - minP);
  return { minP, maxP, autoMinP, autoMaxP, rangeP };
}

export function alignToDevicePixel(value: number, dpr: number): number {
  const ratio = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  return Math.round(value * ratio) / ratio;
}

/**
 * Snap a stroked line center so its effective device-pixel width lands on the
 * pixel grid (odd widths center on half-pixels, even widths on integers).
 */
export function alignLineToDevicePixel(
  value: number,
  dpr: number,
  lineWidthCss = 1,
): number {
  const ratio = Number.isFinite(dpr) && dpr > 0 ? dpr : 1;
  const widthDevice = Math.max(1, Math.round(lineWidthCss * ratio));
  const offset = widthDevice % 2 === 1 ? 0.5 : 0;
  return (Math.round(value * ratio - offset) + offset) / ratio;
}

export interface PreparedCanvas {
  readonly ctx: CanvasRenderingContext2D;
  readonly dpr: number;
  readonly cssWidth: number;
  readonly cssHeight: number;
  readonly pixelWidth: number;
  readonly pixelHeight: number;
}

/**
 * Size a canvas backing store for the current DPR and return a CSS-pixel 2d
 * context. Returns null when the environment has no real 2D context (jsdom).
 */
export function prepareCanvasContext(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  cssHeight: number,
  dpr: number,
): PreparedCanvas | null {
  const safeDpr = Number.isFinite(dpr) && dpr > 0 ? Math.min(4, Math.max(1, dpr)) : 1;
  const safeCssWidth = Number.isFinite(cssWidth) && cssWidth > 0 ? cssWidth : 900;
  const safeCssHeight = Number.isFinite(cssHeight) && cssHeight > 0 ? cssHeight : 500;
  const pixelWidth = Math.max(1, Math.round(safeCssWidth * safeDpr));
  const pixelHeight = Math.max(1, Math.round(safeCssHeight * safeDpr));
  if (canvas.width !== pixelWidth) canvas.width = pixelWidth;
  if (canvas.height !== pixelHeight) canvas.height = pixelHeight;
  const ctx = canvas.getContext('2d');
  if (ctx === null) return null;
  if (typeof ctx.setTransform === 'function') {
    ctx.setTransform(safeDpr, 0, 0, safeDpr, 0, 0);
  }
  if (typeof ctx.clearRect === 'function') {
    ctx.clearRect(0, 0, safeCssWidth, safeCssHeight);
  }
  return {
    ctx,
    dpr: safeDpr,
    cssWidth: safeCssWidth,
    cssHeight: safeCssHeight,
    pixelWidth,
    pixelHeight,
  };
}

function dashForStyle(style: SmcLineStyle): number[] {
  if (style === 'Dashed') return [5, 3];
  if (style === 'Dotted') return [2, 3];
  return [];
}

function setDash(ctx: CanvasRenderingContext2D, dash?: readonly number[]): void {
  if (typeof ctx.setLineDash !== 'function') return;
  ctx.setLineDash(dash && dash.length > 0 ? [...dash] : []);
}

function drawSeries(
  ctx: CanvasRenderingContext2D,
  series: ChartCanvasLineSeries,
  X: (value: number) => number,
  Y: (value: number) => number,
): void {
  ctx.save();
  ctx.strokeStyle = series.color;
  ctx.lineWidth = series.width;
  ctx.globalAlpha = series.alpha;
  setDash(ctx, series.dash);
  ctx.lineJoin = 'round';
  ctx.lineCap = 'butt';
  ctx.beginPath();
  for (const segment of series.segments) {
    if (segment.length === 0) continue;
    ctx.moveTo(X(segment[0].x), Y(segment[0].y));
    for (let i = 1; i < segment.length; i++) {
      ctx.lineTo(X(segment[i].x), Y(segment[i].y));
    }
  }
  ctx.stroke();
  if (series.dots && series.dots.length > 0) {
    ctx.globalAlpha = 1;
    for (const dot of series.dots) {
      ctx.beginPath();
      ctx.arc(X(dot.x), Y(dot.y), 3, 0, Math.PI * 2);
      ctx.fillStyle = series.color;
      ctx.fill();
      ctx.lineWidth = 1;
      ctx.strokeStyle = '#090d12';
      ctx.stroke();
    }
  }
  ctx.restore();
}

/**
 * Draw the high-frequency plot geometry into the DPR-scaled canvas:
 * grid, heatmap, SMC blocks/structures, volume + MA, VWAP, custom/agent lines,
 * and pixel-aligned candlesticks.
 */
export function drawChartCanvas(
  ctx: CanvasRenderingContext2D,
  scene: ChartCanvasScene,
): void {
  const sx = scene.cssWidth / Math.max(1e-6, scene.width);
  const sy = scene.cssHeight / Math.max(1e-6, scene.height);
  const X = (value: number) => value * sx;
  const Y = (value: number) => value * sy;
  const snap = (value: number) => alignToDevicePixel(value, scene.dpr);
  const snapLine = (value: number, width = 1) =>
    alignLineToDevicePixel(value, scene.dpr, width);
  const fillRectLogical = (x: number, y: number, w: number, h: number) => {
    const left = snap(X(x));
    const top = snap(Y(y));
    const right = snap(X(x + w));
    const bottom = snap(Y(y + h));
    const minPx = 1 / scene.dpr;
    ctx.fillRect(left, top, Math.max(minPx, right - left), Math.max(minPx, bottom - top));
  };
  const strokeRectLogical = (x: number, y: number, w: number, h: number) => {
    const left = snapLine(X(x), ctx.lineWidth);
    const top = snapLine(Y(y), ctx.lineWidth);
    const right = snapLine(X(x + w), ctx.lineWidth);
    const bottom = snapLine(Y(y + h), ctx.lineWidth);
    const minPx = 1 / scene.dpr;
    ctx.strokeRect(
      left,
      top,
      Math.max(minPx, right - left),
      Math.max(minPx, bottom - top),
    );
  };
  const xForGlobalIdx = (gIdx: number) =>
    scene.startOffset + (gIdx - scene.visibleStart + 0.5) * scene.slotW;

  ctx.save();
  ctx.clearRect(0, 0, scene.cssWidth, scene.cssHeight);

  // 1) Price grid lines
  ctx.strokeStyle = 'rgba(50, 59, 63, 0.38)';
  ctx.lineWidth = 1;
  setDash(ctx);
  ctx.beginPath();
  for (const tick of scene.priceTicks) {
    const y = snapLine(Y(tick.y), 1);
    ctx.moveTo(0, y);
    ctx.lineTo(scene.cssWidth, y);
  }
  ctx.stroke();

  // 2) Decorative heatmap
  if (scene.heatmap && scene.heatmap.length > 0) {
    ctx.save();
    const cellWidth = X(Math.max(3.5, (scene.width / 72) * 0.62));
    const cellHeight = Y(4.4);
    for (const band of scene.heatmap) {
      for (const cell of band.cells) {
        ctx.globalAlpha = cell.opacity;
        ctx.fillStyle = cell.fill;
        ctx.fillRect(snap(X(cell.x)), snap(Y(band.y - 2.2)), cellWidth, cellHeight);
      }
    }
    ctx.restore();
  }

  // 3) SMC blocks & structure geometry
  if (scene.smc) {
    const smc = scene.smc;
    const result = smc.result;
    const combatFxEnabled = smc.combatFxEnabled;
    const latestX = scene.latestX;

    for (const zone of result.premiumDiscountZones) {
      if (zone.top < scene.minP || zone.bottom > scene.maxP) continue;
      const x1 = Math.max(0, xForGlobalIdx(zone.startIndex) - scene.candleW * 0.5);
      const x2 = Math.min(
        scene.width - 4,
        Math.max(x1 + 8, latestX + scene.slotW * 2),
      );
      const yTop = Math.max(0, Math.min(scene.height, scene.yForPrice(zone.top)));
      const yBot = Math.max(0, Math.min(scene.height, scene.yForPrice(zone.bottom)));
      const h = Math.max(1.5, Math.abs(yBot - yTop));
      if (zone.kind !== 'Compression') {
        ctx.save();
        ctx.globalAlpha = 0.14;
        ctx.fillStyle = zone.color;
        fillRectLogical(x1, Math.min(yTop, yBot), Math.max(4, x2 - x1), h);
        ctx.restore();
      }
      if (zone.kind === 'Equilibrium') {
        ctx.save();
        ctx.globalAlpha = 0.5;
        ctx.strokeStyle = zone.color;
        ctx.lineWidth = 1;
        setDash(ctx, [3, 3]);
        const yMid = snapLine(Y((yTop + yBot) * 0.5), 1);
        ctx.beginPath();
        ctx.moveTo(X(x1), yMid);
        ctx.lineTo(X(x2), yMid);
        ctx.stroke();
        ctx.restore();
      }
    }

    for (const ob of [...result.swingOrderBlocks, ...result.internalOrderBlocks]) {
      if (ob.startIndex < scene.visibleStart - 2 || ob.top < scene.minP || ob.bottom > scene.maxP) {
        continue;
      }
      const x1 = Math.max(0, xForGlobalIdx(ob.startIndex) - scene.candleW * 0.5);
      const x2 = Math.min(
        scene.width - 4,
        Math.max(x1 + scene.slotW, latestX + scene.slotW * 1.25),
      );
      if (x2 <= x1) continue;
      const yTop = Math.max(0, Math.min(scene.height, scene.yForPrice(ob.top)));
      const yBot = Math.max(0, Math.min(scene.height, scene.yForPrice(ob.bottom)));
      if (Math.abs(yBot - yTop) < 4) continue;
      const w = x2 - x1;
      const isMitigated = ob.fillPct >= SMC_MITIGATED_FILL_PCT;

      if (combatFxEnabled && ob.fillPct > 0.03) {
        const yCut = Math.max(0, Math.min(scene.height, scene.yForPrice(ob.eatenEdge)));
        const intactY = ob.bias === 'bearish' ? Math.min(yTop, yCut) : Math.min(yCut, yBot);
        const intactH = ob.bias === 'bearish' ? Math.abs(yCut - yTop) : Math.abs(yBot - yCut);
        const eatenY = ob.bias === 'bearish' ? Math.min(yCut, yBot) : Math.min(yTop, yCut);
        const eatenH = ob.bias === 'bearish' ? Math.abs(yBot - yCut) : Math.abs(yCut - yTop);
        const cutColor = ob.bias === 'bearish' ? '#c8ff3d' : '#ff5d45';

        ctx.save();
        ctx.strokeStyle = ob.color;
        ctx.lineWidth = 0.6;
        ctx.globalAlpha = isMitigated ? 0.1 : 0.16;
        setDash(ctx, isMitigated ? [2, 3] : [2, 2]);
        strokeRectLogical(x1, eatenY, w, Math.max(1, eatenH));
        ctx.restore();

        ctx.save();
        ctx.fillStyle = ob.color;
        ctx.globalAlpha = isMitigated ? 0.028 : ob.bordered ? 0.09 : 0.07;
        fillRectLogical(x1, intactY, w, Math.max(1.5, intactH));
        ctx.restore();

        if (ob.bordered || isMitigated) {
          ctx.save();
          ctx.strokeStyle = ob.color;
          ctx.lineWidth = isMitigated ? 0.75 : 1;
          ctx.globalAlpha = isMitigated ? (ob.bordered ? 0.2 : 0.15) : 0.38;
          setDash(ctx, isMitigated ? [4, 3] : undefined);
          strokeRectLogical(x1, intactY, w, Math.max(1.5, intactH));
          ctx.restore();
        }

        ctx.save();
        ctx.strokeStyle = cutColor;
        ctx.lineWidth = isMitigated ? 0.85 : 1;
        ctx.globalAlpha = isMitigated ? 0.28 : 0.58;
        setDash(ctx, isMitigated ? [3, 3] : undefined);
        ctx.beginPath();
        const yCutCss = snapLine(Y(yCut), 1);
        ctx.moveTo(X(x1), yCutCss);
        ctx.lineTo(X(x2), yCutCss);
        ctx.stroke();
        ctx.restore();
      } else {
        ctx.save();
        ctx.fillStyle = ob.color;
        ctx.globalAlpha = isMitigated ? 0.028 : ob.bordered ? 0.09 : 0.06;
        fillRectLogical(x1, Math.min(yTop, yBot), w, Math.max(2.2, Math.abs(yBot - yTop)));
        ctx.restore();
        ctx.save();
        ctx.strokeStyle = ob.color;
        ctx.lineWidth = isMitigated ? 0.75 : ob.bordered ? 1 : 0.75;
        ctx.globalAlpha = isMitigated ? (ob.bordered ? 0.2 : 0.15) : ob.bordered ? 0.46 : 0.28;
        setDash(ctx, isMitigated ? [4, 3] : undefined);
        strokeRectLogical(x1, Math.min(yTop, yBot), w, Math.max(2.2, Math.abs(yBot - yTop)));
        ctx.restore();
      }
    }

    for (const fvg of result.fairValueGaps) {
      if (
        fvg.startIndex < scene.visibleStart - 2 ||
        fvg.top < scene.minP ||
        fvg.bottom > scene.maxP
      ) {
        continue;
      }
      const rawX1 = xForGlobalIdx(fvg.startIndex) - scene.candleW * 0.5;
      const rawX2 = combatFxEnabled
        ? latestX + scene.slotW * 1.25
        : xForGlobalIdx(fvg.endIndex) + scene.candleW * 0.5;
      if (rawX2 < 0 || rawX1 > scene.width) continue;
      const x1 = Math.max(0, rawX1);
      const x2 = Math.min(scene.width - 4, Math.max(x1 + scene.slotW, rawX2));
      const yTop = Math.max(0, Math.min(scene.height, scene.yForPrice(fvg.top)));
      const yMid = Math.max(0, Math.min(scene.height, scene.yForPrice(fvg.mid)));
      const yBot = Math.max(0, Math.min(scene.height, scene.yForPrice(fvg.bottom)));
      if (Math.abs(yBot - yTop) < 4) continue;
      const w = Math.max(4, x2 - x1);
      const isMitigated = fvg.fillPct >= SMC_MITIGATED_FILL_PCT;

      if (combatFxEnabled && fvg.fillPct > 0.03) {
        const yCut = Math.max(0, Math.min(scene.height, scene.yForPrice(fvg.eatenEdge)));
        const intactY = fvg.bias === 'bearish' ? Math.min(yTop, yCut) : Math.min(yCut, yBot);
        const intactH = fvg.bias === 'bearish' ? Math.abs(yCut - yTop) : Math.abs(yBot - yCut);
        const eatenY = fvg.bias === 'bearish' ? Math.min(yCut, yBot) : Math.min(yTop, yCut);
        const eatenH = fvg.bias === 'bearish' ? Math.abs(yBot - yCut) : Math.abs(yCut - yTop);
        const cutColor = fvg.bias === 'bearish' ? '#c8ff3d' : '#ff5d45';

        ctx.save();
        ctx.strokeStyle = fvg.color;
        ctx.lineWidth = 0.6;
        ctx.globalAlpha = isMitigated ? 0.1 : 0.16;
        setDash(ctx, isMitigated ? [2, 3] : [2, 2]);
        strokeRectLogical(x1, eatenY, w, Math.max(1, eatenH));
        ctx.restore();

        ctx.save();
        ctx.fillStyle = fvg.color;
        ctx.globalAlpha = isMitigated ? 0.028 : 0.09;
        fillRectLogical(x1, intactY, w, Math.max(1.5, intactH));
        ctx.restore();

        ctx.save();
        ctx.strokeStyle = fvg.color;
        ctx.lineWidth = isMitigated ? 0.75 : 0.8;
        ctx.globalAlpha = isMitigated ? 0.18 : 0.36;
        setDash(ctx, isMitigated ? [4, 3] : undefined);
        strokeRectLogical(x1, intactY, w, Math.max(1.5, intactH));
        ctx.restore();

        ctx.save();
        ctx.strokeStyle = cutColor;
        ctx.lineWidth = isMitigated ? 0.85 : 1;
        ctx.globalAlpha = isMitigated ? 0.28 : 0.62;
        setDash(ctx, isMitigated ? [3, 3] : undefined);
        ctx.beginPath();
        const yCutCss = snapLine(Y(yCut), 1);
        ctx.moveTo(X(x1), yCutCss);
        ctx.lineTo(X(x2), yCutCss);
        ctx.stroke();
        ctx.restore();
      } else {
        const topH = Math.max(1, Math.abs(yMid - yTop));
        const botH = Math.max(1, Math.abs(yBot - yMid));
        ctx.save();
        ctx.fillStyle = fvg.color;
        ctx.globalAlpha = isMitigated ? 0.028 : 0.08;
        fillRectLogical(x1, Math.min(yTop, yMid), w, topH);
        fillRectLogical(x1, Math.min(yMid, yBot), w, botH);
        ctx.restore();
        ctx.save();
        ctx.strokeStyle = fvg.color;
        ctx.lineWidth = isMitigated ? 0.75 : 0.8;
        ctx.globalAlpha = isMitigated ? 0.18 : 0.32;
        setDash(ctx, isMitigated ? [4, 3] : undefined);
        strokeRectLogical(x1, Math.min(yTop, yMid), w, topH);
        strokeRectLogical(x1, Math.min(yMid, yBot), w, botH);
        ctx.restore();
      }
    }

    for (const lvl of result.mtfLevels) {
      if (lvl.price < scene.minP || lvl.price > scene.maxP) continue;
      const x1 = Math.max(0, xForGlobalIdx(lvl.startIndex));
      const y = snapLine(Y(scene.yForPrice(lvl.price)), 1.15);
      ctx.save();
      ctx.strokeStyle = lvl.color;
      ctx.lineWidth = 1.15;
      ctx.globalAlpha = 0.78;
      setDash(ctx, dashForStyle(lvl.style));
      ctx.beginPath();
      ctx.moveTo(X(x1), y);
      ctx.lineTo(X(scene.width - 4), y);
      ctx.stroke();
      ctx.restore();
    }

    for (const sw of result.trailingSwings) {
      if (sw.price < scene.minP || sw.price > scene.maxP) continue;
      const x1 = Math.max(0, xForGlobalIdx(sw.startIndex));
      const y = snapLine(Y(scene.yForPrice(sw.price)), 1.2);
      ctx.save();
      ctx.strokeStyle = sw.color;
      ctx.lineWidth = 1.2;
      ctx.globalAlpha = 0.82;
      setDash(ctx);
      ctx.beginPath();
      ctx.moveTo(X(x1), y);
      ctx.lineTo(X(scene.width - 4), y);
      ctx.stroke();
      ctx.restore();
    }

    for (const st of result.structures) {
      if (st.x2Index < scene.visibleStart || st.price < scene.minP || st.price > scene.maxP) {
        continue;
      }
      const x1 = Math.max(0, xForGlobalIdx(st.x1Index));
      const x2 = Math.min(scene.width, xForGlobalIdx(st.x2Index));
      if (x2 <= x1) continue;
      const y = snapLine(Y(scene.yForPrice(st.price)), st.internal ? 1.1 : 1.45);
      ctx.save();
      ctx.strokeStyle = st.color;
      ctx.lineWidth = st.internal ? 1.1 : 1.45;
      ctx.globalAlpha = st.internal ? 0.84 : 0.95;
      setDash(ctx, dashForStyle(st.lineStyle));
      ctx.beginPath();
      ctx.moveTo(X(x1), y);
      ctx.lineTo(X(x2), y);
      ctx.stroke();
      ctx.restore();
    }

    for (const eq of result.equalHighsLows) {
      if (eq.x2Index < scene.visibleStart) continue;
      if ((eq.y1 < scene.minP && eq.y2 < scene.minP) || (eq.y1 > scene.maxP && eq.y2 > scene.maxP)) {
        continue;
      }
      const x1 = Math.max(0, xForGlobalIdx(eq.x1Index));
      const x2 = Math.min(scene.width, xForGlobalIdx(eq.x2Index));
      if (x2 <= x1) continue;
      ctx.save();
      ctx.strokeStyle = eq.color;
      ctx.lineWidth = 1.2;
      setDash(ctx, [2, 3]);
      ctx.beginPath();
      ctx.moveTo(X(x1), Y(scene.yForPrice(eq.y1)));
      ctx.lineTo(X(x2), Y(scene.yForPrice(eq.y2)));
      ctx.stroke();
      ctx.restore();
    }
  }

  // Flat bars inherit the last non-flat bar direction so low-volatility
  // 1s updates never produce neutral grey streaks; all-flat windows default bull.
  const candleBull: boolean[] = [];
  let lastNonFlatBull: boolean | null = null;
  for (const c of scene.candles) {
    if (c.close > c.open) {
      lastNonFlatBull = true;
      candleBull.push(true);
    } else if (c.close < c.open) {
      lastNonFlatBull = false;
      candleBull.push(false);
    } else {
      candleBull.push(lastNonFlatBull ?? true);
    }
  }

  // 4) Volume bars + MA
  if (scene.showVolume) {
    for (let idx = 0; idx < scene.candles.length; idx++) {
      const c = scene.candles[idx];
      if (c.volume <= 0) continue;
      const cx = scene.startOffset + (idx + 0.5) * scene.slotW;
      const vh = Math.max(2, (c.volume / scene.maxVol) * scene.volMaxH);
      ctx.save();
      ctx.fillStyle = candleBull[idx]
        ? 'rgba(200, 255, 61, 0.26)'
        : 'rgba(255, 93, 69, 0.28)';
      fillRectLogical(cx - scene.candleW / 2, scene.volBaseY - vh, scene.candleW, vh);
      ctx.restore();
    }
    if (scene.volMaPoints.length > 0) {
      drawSeries(
        ctx,
        {
          color: '#ffd74a',
          width: 1.35,
          alpha: 0.88,
          segments: [scene.volMaPoints],
        },
        X,
        Y,
      );
    }
  }

  // 5) VWAP 60s
  if (scene.showVwap && scene.vwapPoints.length > 0) {
    drawSeries(
      ctx,
      {
        color: '#ffd74a',
        width: 1.35,
        alpha: 0.72,
        dash: [4, 3],
        segments: [scene.vwapPoints],
      },
      X,
      Y,
    );
  }

  // 6) Custom + Agent indicator overlays
  for (const series of scene.overlays) {
    drawSeries(ctx, series, X, Y);
  }

  // 7) Pixel-aligned candlesticks (wicks + bodies)
  for (let idx = 0; idx < scene.candles.length; idx++) {
    const c = scene.candles[idx];
    const cx = scene.startOffset + (idx + 0.5) * scene.slotW;
    const yHigh = scene.yForPrice(c.high);
    const yLow = scene.yForPrice(c.low);
    const yOpen = scene.yForPrice(c.open);
    const yClose = scene.yForPrice(c.close);
    const bodyTop = Math.min(yOpen, yClose);
    const bodyH = Math.max(1.8, Math.abs(yClose - yOpen));
    const smcColor = scene.candleColors?.[scene.visibleStart + idx] ?? null;
    const color = smcColor ?? (candleBull[idx] ? '#c8ff3d' : '#ff5d45');

    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.2;
    setDash(ctx);
    const wickX = snapLine(X(cx), 1.2);
    ctx.beginPath();
    ctx.moveTo(wickX, snap(Y(yHigh)));
    ctx.lineTo(wickX, snap(Y(yLow)));
    ctx.stroke();
    ctx.fillStyle = color;
    fillRectLogical(cx - scene.candleW / 2, bodyTop, scene.candleW, bodyH);
    ctx.restore();
  }

  ctx.restore();
}

function traceSmoothPathCss(
  ctx: CanvasRenderingContext2D,
  points: readonly CanvasPoint[],
  X: (value: number) => number,
  Y: (value: number) => number,
): void {
  if (points.length === 0) return;
  ctx.moveTo(X(points[0].x), Y(points[0].y));
  for (let i = 1; i < points.length; i++) {
    const prev = points[i - 1];
    const curr = points[i];
    const mx = (X(prev.x) + X(curr.x)) / 2;
    const my = (Y(prev.y) + Y(curr.y)) / 2;
    ctx.quadraticCurveTo(X(prev.x), Y(prev.y), mx, my);
  }
  const last = points[points.length - 1];
  ctx.lineTo(X(last.x), Y(last.y));
}

function createVerticalGradient(
  ctx: CanvasRenderingContext2D,
  height: number,
  stops: readonly (readonly [number, string])[],
): CanvasGradient | string {
  if (typeof ctx.createLinearGradient === 'function') {
    const gradient = ctx.createLinearGradient(0, 0, 0, height);
    if (gradient && typeof gradient.addColorStop === 'function') {
      for (const [offset, color] of stops) {
        gradient.addColorStop(offset, color);
      }
      return gradient;
    }
  }
  return stops[0][1];
}

/**
 * Draw the CVD sub-pane waveform, EMA baseline and above/below-EMA area fills.
 */
export function drawCvdCanvas(
  ctx: CanvasRenderingContext2D,
  scene: ChartCanvasCvdScene,
): void {
  const sx = scene.cssWidth / Math.max(1e-6, scene.width);
  const sy = scene.cssHeight / Math.max(1e-6, scene.height);
  const X = (value: number) => value * sx;
  const Y = (value: number) => value * sy;
  const snapLine = (value: number, width = 1) =>
    alignLineToDevicePixel(value, scene.dpr, width);

  ctx.save();
  ctx.clearRect(0, 0, scene.cssWidth, scene.cssHeight);

  // Zero baseline
  ctx.save();
  ctx.strokeStyle = 'rgba(137, 145, 148, 0.28)';
  ctx.lineWidth = 1;
  setDash(ctx, [3, 3]);
  const zeroY = snapLine(Y(scene.zeroY), 1);
  ctx.beginPath();
  ctx.moveTo(0, zeroY);
  ctx.lineTo(scene.cssWidth, zeroY);
  ctx.stroke();
  ctx.restore();

  const hasArea = scene.cvdPoints.length > 1 && scene.emaPoints.length > 1;
  const emaFirst = scene.emaPoints[0];
  const emaLast = scene.emaPoints[scene.emaPoints.length - 1];

  // EMA baseline
  if (scene.emaPoints.length > 0) {
    ctx.save();
    ctx.strokeStyle = 'rgba(233, 231, 222, 0.28)';
    ctx.lineWidth = 1;
    setDash(ctx, [3, 3]);
    ctx.beginPath();
    traceSmoothPathCss(ctx, scene.emaPoints, X, Y);
    ctx.stroke();
    ctx.restore();
  }

  if (hasArea && emaFirst && emaLast) {
    const traceArea = () => {
      ctx.beginPath();
      traceSmoothPathCss(ctx, scene.cvdPoints, X, Y);
      for (let i = scene.emaPoints.length - 1; i >= 0; i--) {
        const pt = scene.emaPoints[i];
        ctx.lineTo(X(pt.x), Y(pt.y));
      }
      ctx.closePath();
    };
    const traceClipAbove = () => {
      ctx.beginPath();
      ctx.moveTo(0, 0);
      ctx.lineTo(scene.cssWidth, 0);
      ctx.lineTo(scene.cssWidth, Y(emaLast.y));
      for (let i = scene.emaPoints.length - 1; i >= 0; i--) {
        const pt = scene.emaPoints[i];
        ctx.lineTo(X(pt.x), Y(pt.y));
      }
      ctx.lineTo(0, Y(emaFirst.y));
      ctx.closePath();
    };
    const traceClipBelow = () => {
      ctx.beginPath();
      ctx.moveTo(0, scene.cssHeight);
      ctx.lineTo(scene.cssWidth, scene.cssHeight);
      ctx.lineTo(scene.cssWidth, Y(emaLast.y));
      for (let i = scene.emaPoints.length - 1; i >= 0; i--) {
        const pt = scene.emaPoints[i];
        ctx.lineTo(X(pt.x), Y(pt.y));
      }
      ctx.lineTo(0, Y(emaFirst.y));
      ctx.closePath();
    };

    // Above EMA -> bullish green
    ctx.save();
    traceClipAbove();
    ctx.clip();
    ctx.fillStyle = createVerticalGradient(ctx, scene.cssHeight, [
      [0, 'rgba(200, 255, 61, 0.32)'],
      [1, 'rgba(200, 255, 61, 0.03)'],
    ]);
    traceArea();
    ctx.fill();
    ctx.strokeStyle = '#c8ff3d';
    ctx.lineWidth = 1.75;
    setDash(ctx);
    ctx.beginPath();
    traceSmoothPathCss(ctx, scene.cvdPoints, X, Y);
    ctx.stroke();
    ctx.restore();

    // Below EMA -> bearish red
    ctx.save();
    traceClipBelow();
    ctx.clip();
    ctx.fillStyle = createVerticalGradient(ctx, scene.cssHeight, [
      [0, 'rgba(255, 93, 69, 0.04)'],
      [1, 'rgba(255, 93, 69, 0.34)'],
    ]);
    traceArea();
    ctx.fill();
    ctx.strokeStyle = '#ff5d45';
    ctx.lineWidth = 1.75;
    setDash(ctx);
    ctx.beginPath();
    traceSmoothPathCss(ctx, scene.cvdPoints, X, Y);
    ctx.stroke();
    ctx.restore();
  }

  ctx.restore();
}

export function buildIndicatorSegments(
  series: readonly (number | null)[] | undefined,
  candleCount: number,
  startOffset: number,
  slotW: number,
  yForPrice: (price: number) => number,
): CanvasPoint[][] {
  if (!series) return [];
  const segments: CanvasPoint[][] = [];
  let current: CanvasPoint[] = [];
  for (let idx = 0; idx < candleCount; idx++) {
    const value = series[idx];
    if (value === null || value === undefined || !Number.isFinite(value)) {
      if (current.length > 0) {
        segments.push(current);
        current = [];
      }
      continue;
    }
    current.push({
      x: startOffset + (idx + 0.5) * slotW,
      y: yForPrice(value),
    });
  }
  if (current.length > 0) segments.push(current);
  return segments;
}
