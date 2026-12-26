import { vi } from 'vitest';

export interface CanvasPathOp {
  readonly op: 'M' | 'L' | 'Q' | 'R' | 'Z' | 'A';
  readonly x?: number;
  readonly y?: number;
  readonly x2?: number;
  readonly y2?: number;
  readonly w?: number;
  readonly h?: number;
  readonly r?: number;
}

export interface CanvasStrokeCall {
  readonly path: readonly CanvasPathOp[];
  readonly strokeStyle: string;
  readonly lineWidth: number;
  readonly alpha: number;
  readonly dash: readonly number[];
}

export interface CanvasFillCall {
  readonly path: readonly CanvasPathOp[];
  readonly fillStyle: string;
  readonly alpha: number;
}

export interface CanvasFillRectCall {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly fillStyle: string;
  readonly alpha: number;
}

export interface CanvasStrokeRectCall {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
  readonly strokeStyle: string;
  readonly lineWidth: number;
  readonly alpha: number;
  readonly dash: readonly number[];
}

interface CanvasStateSnapshot {
  readonly strokeStyle: string;
  readonly fillStyle: string | CanvasGradient;
  readonly lineWidth: number;
  readonly globalAlpha: number;
  readonly lineJoin: string;
  readonly lineCap: string;
  readonly dash: readonly number[];
}

export class RecordingCanvasContext {
  strokeStyle = '#000000';
  fillStyle: string | CanvasGradient = '#000000';
  lineWidth = 1;
  globalAlpha = 1;
  lineJoin = 'miter';
  lineCap = 'butt';
  dash: number[] = [];

  strokes: CanvasStrokeCall[] = [];
  fills: CanvasFillCall[] = [];
  fillRects: CanvasFillRectCall[] = [];
  strokeRects: CanvasStrokeRectCall[] = [];
  clipCount = 0;
  transforms: number[][] = [];
  clears: { x: number; y: number; width: number; height: number }[] = [];

  private path: CanvasPathOp[] = [];
  private stateStack: CanvasStateSnapshot[] = [];

  reset(): void {
    this.strokes = [];
    this.fills = [];
    this.fillRects = [];
    this.strokeRects = [];
    this.clipCount = 0;
    this.transforms = [];
    this.clears = [];
    this.path = [];
    this.stateStack = [];
    this.globalAlpha = 1;
    this.lineWidth = 1;
    this.dash = [];
  }

  save(): void {
    this.stateStack.push({
      strokeStyle: this.strokeStyle,
      fillStyle: this.fillStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
      lineJoin: this.lineJoin,
      lineCap: this.lineCap,
      dash: [...this.dash],
    });
  }

  restore(): void {
    const prev = this.stateStack.pop();
    if (!prev) return;
    this.strokeStyle = prev.strokeStyle;
    this.fillStyle = prev.fillStyle;
    this.lineWidth = prev.lineWidth;
    this.globalAlpha = prev.globalAlpha;
    this.lineJoin = prev.lineJoin;
    this.lineCap = prev.lineCap;
    this.dash = [...prev.dash];
  }

  beginPath(): void {
    this.path = [];
  }

  moveTo(x: number, y: number): void {
    this.path.push({ op: 'M', x, y });
  }

  lineTo(x: number, y: number): void {
    this.path.push({ op: 'L', x, y });
  }

  quadraticCurveTo(cpx: number, cpy: number, x: number, y: number): void {
    this.path.push({ op: 'Q', x: cpx, y: cpy, x2: x, y2: y });
  }

  arc(x: number, y: number, r: number): void {
    this.path.push({ op: 'A', x, y, r });
  }

  closePath(): void {
    this.path.push({ op: 'Z' });
  }

  rect(x: number, y: number, w: number, h: number): void {
    this.path.push({ op: 'R', x, y, w, h });
  }

  stroke(): void {
    this.strokes.push({
      path: this.path.map((op) => ({ ...op })),
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      alpha: this.globalAlpha,
      dash: [...this.dash],
    });
  }

  fill(): void {
    this.fills.push({
      path: this.path.map((op) => ({ ...op })),
      fillStyle: typeof this.fillStyle === 'string' ? this.fillStyle : 'gradient',
      alpha: this.globalAlpha,
    });
  }

  fillRect(x: number, y: number, width: number, height: number): void {
    this.fillRects.push({
      x,
      y,
      width,
      height,
      fillStyle: typeof this.fillStyle === 'string' ? this.fillStyle : 'gradient',
      alpha: this.globalAlpha,
    });
  }

  strokeRect(x: number, y: number, width: number, height: number): void {
    this.strokeRects.push({
      x,
      y,
      width,
      height,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      alpha: this.globalAlpha,
      dash: [...this.dash],
    });
  }

  clip(): void {
    this.clipCount += 1;
  }

  setLineDash(values: readonly number[]): void {
    this.dash = [...values];
  }

  clearRect(x: number, y: number, width: number, height: number): void {
    this.clears.push({ x, y, width, height });
  }

  setTransform(a: number, b: number, c: number, d: number, e: number, f: number): void {
    this.transforms.push([a, b, c, d, e, f]);
  }

  createLinearGradient(): CanvasGradient {
    return {
      addColorStop: () => undefined,
    } as unknown as CanvasGradient;
  }
}

export function installRecordingCanvasContext(): RecordingCanvasContext {
  const ctx = new RecordingCanvasContext();
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockImplementation(
    () => ctx as unknown as CanvasRenderingContext2D,
  );
  return ctx;
}

export const CANDLE_COLORS = new Set(['#c8ff3d', '#ff5d45', '#899194']);

/** Vertical candle wick segments recorded by `drawChartCanvas`. */
export function recordedWickYs(ctx: RecordingCanvasContext): number[] {
  const ys: number[] = [];
  for (const stroke of ctx.strokes) {
    if (stroke.lineWidth !== 1.2 || !CANDLE_COLORS.has(stroke.strokeStyle)) continue;
    if (stroke.path.length !== 2) continue;
    const [first, second] = stroke.path;
    if (first.op !== 'M' || second.op !== 'L') continue;
    if (first.x === undefined || second.x === undefined) continue;
    if (Math.abs(first.x - second.x) > 1e-6) continue;
    if (first.y !== undefined) ys.push(first.y);
    if (second.y !== undefined) ys.push(second.y);
  }
  return ys;
}
