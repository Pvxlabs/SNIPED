import '@testing-library/jest-dom/vitest';

// jsdom ships without a real 2D canvas backend. Default every canvas to a null
// context (the production canvas code already guards `ctx !== null`); tests
// that assert Canvas draw calls install a recording mock explicitly.
if (typeof HTMLCanvasElement !== 'undefined') {
  HTMLCanvasElement.prototype.getContext = (() =>
    null) as unknown as typeof HTMLCanvasElement.prototype.getContext;
}
