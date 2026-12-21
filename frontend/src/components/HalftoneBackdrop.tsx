import { useEffect, useRef } from 'react';
import type { HalftonePalette } from '../themes/palettes';

export interface HalftoneDrawOptions {
  spacing?: number;
  minRadius?: number;
  maxRadius?: number;
  /** Dot fill opacity (0–1) for a lighter, airier micro-halftone grain */
  dotAlpha?: number;
  /** Optional overscan margin in CSS px so blurred edges sample real pattern without fading */
  overscan?: number;
}

const BLUR_OVERSCAN_PX = 10;
const RESIZE_DEBOUNCE_MS = 120;
const WARP_X_EXP = 1.28;
const WARP_Y_EXP = 1.22;

interface AxisSample {
  pos: number;
  norm: number;
  step: number;
}

/**
 * Renders a delicate micro-halftone circular dot gradient onto a 2D canvas context.
 * Uses a smooth warped spacing distribution that packs crisp dots tighter near the
 * bottom-left / left origin and smoothly opens up toward the top-right, with a local
 * cell-spacing radius cap so densely packed dots remain distinct and never bleed together.
 */
export function drawHalftonePattern(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  palette: Pick<HalftonePalette, 'base' | 'dotColor'> & { mode?: HalftonePalette['mode'] },
  options: HalftoneDrawOptions = {},
): void {
  if (width <= 0 || height <= 0) return;

  const spacing = options.spacing ?? 5.0;
  const minRadius = options.minRadius ?? 0.32;
  const maxRadius = options.maxRadius ?? 1.85;
  const dotAlpha = options.dotAlpha ?? (palette.mode === 'light' ? 0.92 : 0.68);
  const overscan = options.overscan ?? 0;

  ctx.save();

  // Clean luminous solid base fill (covering any overscan padding)
  ctx.globalAlpha = 1;
  ctx.fillStyle = palette.base;
  ctx.fillRect(-overscan, -overscan, width + overscan * 2, height + overscan * 2);

  ctx.globalAlpha = dotAlpha;
  ctx.fillStyle = palette.dotColor;
  ctx.beginPath();

  const numCols = Math.max(1, Math.ceil(width / spacing));
  const numRows = Math.max(1, Math.ceil(height / spacing));

  // Warped horizontal samples: u in (0, 1) -> nx = u^1.28 (tighter near left edge)
  const baseCols: AxisSample[] = new Array(numCols);
  for (let col = 0; col < numCols; col++) {
    const u = (col + 0.5) / numCols;
    const nx = Math.pow(u, WARP_X_EXP);
    baseCols[col] = { pos: nx * width, norm: nx, step: spacing };
  }
  for (let col = 0; col < numCols; col++) {
    if (numCols === 1) {
      baseCols[col].step = width;
    } else if (col === 0) {
      const firstCellSpan = Math.pow(1 / numCols, WARP_X_EXP) * width;
      baseCols[col].step = Math.min(firstCellSpan, baseCols[1].pos - baseCols[0].pos);
    } else if (col === numCols - 1) {
      baseCols[col].step = baseCols[col].pos - baseCols[col - 1].pos;
    } else {
      baseCols[col].step = Math.min(
        baseCols[col].pos - baseCols[col - 1].pos,
        baseCols[col + 1].pos - baseCols[col].pos,
      );
    }
  }

  // Warped vertical samples: v in (0, 1) -> ny = 1 - (1 - v)^1.22 (tighter near bottom edge)
  const baseRows: AxisSample[] = new Array(numRows);
  for (let row = 0; row < numRows; row++) {
    const v = (row + 0.5) / numRows;
    const ny = 1 - Math.pow(1 - v, WARP_Y_EXP);
    baseRows[row] = { pos: ny * height, norm: ny, step: spacing };
  }
  for (let row = 0; row < numRows; row++) {
    if (numRows === 1) {
      baseRows[row].step = height;
    } else if (row === 0) {
      baseRows[row].step = baseRows[1].pos - baseRows[0].pos;
    } else if (row === numRows - 1) {
      const lastCellSpan = Math.pow(1 / numRows, WARP_Y_EXP) * height;
      baseRows[row].step = Math.min(lastCellSpan, baseRows[row].pos - baseRows[row - 1].pos);
    } else {
      baseRows[row].step = Math.min(
        baseRows[row].pos - baseRows[row - 1].pos,
        baseRows[row + 1].pos - baseRows[row].pos,
      );
    }
  }

  // Extend into overscan margins using local edge spacing so blurred borders never fade
  const cols: AxisSample[] = [];
  if (overscan > 0) {
    const leftStep = Math.max(1.2, baseCols[0].step);
    const leftExtras: AxisSample[] = [];
    for (let x = baseCols[0].pos - leftStep; x >= -overscan - leftStep; x -= leftStep) {
      leftExtras.push({ pos: x, norm: 0, step: leftStep });
    }
    for (let i = leftExtras.length - 1; i >= 0; i--) {
      cols.push(leftExtras[i]);
    }
  }
  for (let i = 0; i < baseCols.length; i++) {
    cols.push(baseCols[i]);
  }
  if (overscan > 0) {
    const rightStep = Math.max(1.2, baseCols[numCols - 1].step);
    for (
      let x = baseCols[numCols - 1].pos + rightStep;
      x <= width + overscan + rightStep;
      x += rightStep
    ) {
      cols.push({ pos: x, norm: 1, step: rightStep });
    }
  }

  const rows: AxisSample[] = [];
  if (overscan > 0) {
    const topStep = Math.max(1.2, baseRows[0].step);
    const topExtras: AxisSample[] = [];
    for (let y = baseRows[0].pos - topStep; y >= -overscan - topStep; y -= topStep) {
      topExtras.push({ pos: y, norm: 0, step: topStep });
    }
    for (let i = topExtras.length - 1; i >= 0; i--) {
      rows.push(topExtras[i]);
    }
  }
  for (let i = 0; i < baseRows.length; i++) {
    rows.push(baseRows[i]);
  }
  if (overscan > 0) {
    const bottomStep = Math.max(1.2, baseRows[numRows - 1].step);
    for (
      let y = baseRows[numRows - 1].pos + bottomStep;
      y <= height + overscan + bottomStep;
      y += bottomStep
    ) {
      rows.push({ pos: y, norm: 1, step: bottomStep });
    }
  }

  const radiusSpan = maxRadius - minRadius;

  for (let rIdx = 0; rIdx < rows.length; rIdx++) {
    const row = rows[rIdx];
    const cy = row.pos;
    const ny = row.norm; // 0 = top, 1 = bottom
    const dy = row.step;
    const waveY = Math.sin(ny * Math.PI * 1.15 - 0.35) * 0.065;

    for (let cIdx = 0; cIdx < cols.length; cIdx++) {
      const col = cols[cIdx];
      const cx = col.pos;
      const nx = col.norm; // 0 = left, 1 = right
      const dx = col.step;

      // Left/bottom-left anchored density field sweeping richly across the center of the main workspace
      const horizFalloff = Math.max(0, 1 - nx * 0.92);
      const vertFalloff = Math.max(0, 1 - nx * 0.65);
      const leftEdgeBoost = Math.pow(Math.max(0, 1 - nx * 2.2), 1.6) * 0.08;
      const raw =
        (horizFalloff * 0.62 + ny * vertFalloff * 0.48 + waveY + leftEdgeBoost - 0.09) / 1.05;
      if (raw <= 0.025) continue;

      const t = raw >= 1 ? 1 : raw;
      const eased = Math.pow(t, 0.95);
      const computedRadius = minRadius + eased * radiusSpan;
      const localSpacing = Math.min(dx, dy);
      const r = Math.min(computedRadius, localSpacing * 0.42);
      if (r <= 0.05) continue;

      ctx.moveTo(cx + r, cy);
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
    }
  }

  ctx.fill();
  ctx.restore();
}

interface HalftoneBackdropProps {
  palette: HalftonePalette;
  /** Width of the visible sidebar in px (240 when expanded, 0 when collapsed) */
  sidebarWidthPx: number;
}

/**
 * Dual-layer continuous micro-halftone backdrop:
 * - Layer 1 (z-0, full viewport): gently softened (blur 0.6px) fine halftone dots behind the
 *   sidebar, paired with the light `--sidebar-scrim` veil on `.sidebar-surface`.
 * - Layer 2 (z-[1], clipped to x >= sidebarWidthPx): pixel-synced overscanned copy of the exact
 *   same halftone field with a crisp dot-preserving blur (blur 2.1px, saturate 0.95 light / 0.76 dark)
 *   and light `--canvas-veil` wash — preserving softly visible distinct dots with exact spatial continuity
 *   across the `--sidebar-divider` seam.
 */
export function HalftoneBackdrop({ palette, sidebarWidthPx }: HalftoneBackdropProps) {
  const sidebarCanvasRef = useRef<HTMLCanvasElement>(null);
  const blurredCanvasRef = useRef<HTMLCanvasElement>(null);
  const sidebarWidthRef = useRef(sidebarWidthPx);
  sidebarWidthRef.current = sidebarWidthPx;

  useEffect(() => {
    const blurredCanvas = blurredCanvasRef.current;
    if (!blurredCanvas) return;

    let rafId = 0;
    let resizeTimer: number | null = null;
    let dprMql: MediaQueryList | null = null;

    const syncSidebarStrip = (dpr: number, backingW: number, backingH: number) => {
      const sw = sidebarWidthRef.current;
      const sidebarCanvas = sidebarCanvasRef.current;
      if (sw <= 0 || !sidebarCanvas) return;

      const stripCssW = sw + BLUR_OVERSCAN_PX * 2;
      const stripBackingW = Math.min(backingW, Math.max(1, Math.floor(stripCssW * dpr)));
      if (sidebarCanvas.width !== stripBackingW || sidebarCanvas.height !== backingH) {
        sidebarCanvas.width = stripBackingW;
        sidebarCanvas.height = backingH;
      }

      const sidebarCtx = sidebarCanvas.getContext('2d');
      if (sidebarCtx) {
        sidebarCtx.setTransform(1, 0, 0, 1, 0, 0);
        sidebarCtx.drawImage(
          blurredCanvas,
          0,
          0,
          stripBackingW,
          backingH,
          0,
          0,
          stripBackingW,
          backingH,
        );
      }
    };

    const render = () => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      const backingW = Math.max(1, Math.floor((width + BLUR_OVERSCAN_PX * 2) * dpr));
      const backingH = Math.max(1, Math.floor((height + BLUR_OVERSCAN_PX * 2) * dpr));

      // 1. Render overscanned micro-halftone pattern once onto Layer 2 (main workspace)
      if (blurredCanvas.width !== backingW || blurredCanvas.height !== backingH) {
        blurredCanvas.width = backingW;
        blurredCanvas.height = backingH;
      }

      const blurCtx = blurredCanvas.getContext('2d');
      if (blurCtx) {
        blurCtx.setTransform(
          dpr,
          0,
          0,
          dpr,
          BLUR_OVERSCAN_PX * dpr,
          BLUR_OVERSCAN_PX * dpr,
        );
        drawHalftonePattern(blurCtx, width, height, palette, {
          spacing: 5.0,
          minRadius: 0.32,
          maxRadius: 1.85,
          dotAlpha: palette.mode === 'light' ? 0.92 : 0.68,
          overscan: BLUR_OVERSCAN_PX,
        });
      }

      // 2. Copy only the sidebar strip (when visible) to Layer 1 for exact seam continuity
      syncSidebarStrip(dpr, backingW, backingH);
    };

    const scheduleRender = () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(render);
    };

    const handleResize = () => {
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      resizeTimer = window.setTimeout(() => {
        resizeTimer = null;
        scheduleRender();
      }, RESIZE_DEBOUNCE_MS);
    };

    const subscribeDpr = () => {
      if (typeof window.matchMedia !== 'function') return;
      if (dprMql) {
        dprMql.removeEventListener('change', handleDprChange);
      }
      dprMql = window.matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
      dprMql.addEventListener('change', handleDprChange);
    };

    const handleDprChange = () => {
      scheduleRender();
      subscribeDpr();
    };

    render();
    subscribeDpr();
    window.addEventListener('resize', handleResize, { passive: true });
    return () => {
      if (resizeTimer !== null) window.clearTimeout(resizeTimer);
      if (rafId) window.cancelAnimationFrame(rafId);
      if (dprMql) dprMql.removeEventListener('change', handleDprChange);
      window.removeEventListener('resize', handleResize);
    };
  }, [palette]);

  // Populate Layer 1 strip immediately when sidebar expands from collapsed (0 -> 240)
  useEffect(() => {
    if (sidebarWidthPx <= 0) return;
    const blurredCanvas = blurredCanvasRef.current;
    const sidebarCanvas = sidebarCanvasRef.current;
    if (!blurredCanvas || !sidebarCanvas || blurredCanvas.width === 0 || blurredCanvas.height === 0) {
      return;
    }

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const stripCssW = sidebarWidthPx + BLUR_OVERSCAN_PX * 2;
    const stripBackingW = Math.min(
      blurredCanvas.width,
      Math.max(1, Math.floor(stripCssW * dpr)),
    );
    const backingH = blurredCanvas.height;

    if (sidebarCanvas.width !== stripBackingW || sidebarCanvas.height !== backingH) {
      sidebarCanvas.width = stripBackingW;
      sidebarCanvas.height = backingH;
    }

    const sidebarCtx = sidebarCanvas.getContext('2d');
    if (sidebarCtx) {
      sidebarCtx.setTransform(1, 0, 0, 1, 0, 0);
      sidebarCtx.drawImage(
        blurredCanvas,
        0,
        0,
        stripBackingW,
        backingH,
        0,
        0,
        stripBackingW,
        backingH,
      );
    }
  }, [sidebarWidthPx, palette]);

  return (
    <>
      {/* Layer 1: Gently softened fine micro-halftone dots strictly sized to sidebar width */}
      {sidebarWidthPx > 0 && (
        <div
          aria-hidden="true"
          className="fixed top-0 left-0 bottom-0 overflow-hidden pointer-events-none z-0"
          style={{
            width: `${sidebarWidthPx}px`,
            backgroundColor: palette.base,
          }}
        >
          <canvas
            ref={sidebarCanvasRef}
            className="absolute block pointer-events-none"
            style={{
              top: `-${BLUR_OVERSCAN_PX}px`,
              left: `-${BLUR_OVERSCAN_PX}px`,
              width: `${sidebarWidthPx + BLUR_OVERSCAN_PX * 2}px`,
              height: `calc(100vh + ${BLUR_OVERSCAN_PX * 2}px)`,
              filter: 'blur(0.6px)',
            }}
          />
        </div>
      )}

      {/* Layer 2: Dot-preserving softly blurred & lightly veiled continuous field behind main workspace */}
      <div
        aria-hidden="true"
        className="fixed top-0 right-0 bottom-0 overflow-hidden pointer-events-none z-[1]"
        style={{
          left: `${sidebarWidthPx}px`,
          backgroundColor: palette.base,
        }}
      >
        <canvas
          ref={blurredCanvasRef}
          className="absolute block pointer-events-none"
          style={{
            top: `-${BLUR_OVERSCAN_PX}px`,
            left: `-${sidebarWidthPx + BLUR_OVERSCAN_PX}px`,
            width: `calc(100vw + ${BLUR_OVERSCAN_PX * 2}px)`,
            height: `calc(100vh + ${BLUR_OVERSCAN_PX * 2}px)`,
            filter:
              palette.mode === 'light'
                ? 'blur(2.1px) saturate(0.95)'
                : 'blur(2.1px) saturate(0.76)',
            willChange: 'transform',
          }}
        />
        <div
          className="absolute inset-0"
          style={{ backgroundColor: 'var(--canvas-veil)' }}
        />
      </div>
    </>
  );
}
