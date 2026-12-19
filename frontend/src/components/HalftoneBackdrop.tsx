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

const BLUR_OVERSCAN_PX = 16;

/**
 * Renders a delicate micro-halftone circular dot gradient onto a 2D canvas context.
 * Fine dense circles anchor along the bottom-left / left sidebar edge with a gentle
 * organic diagonal wave curve, smoothly scaling down to pinpoint dots and clean open
 * solid space toward the top-right.
 */
export function drawHalftonePattern(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  palette: Pick<HalftonePalette, 'base' | 'dotColor'>,
  options: HalftoneDrawOptions = {},
): void {
  if (width <= 0 || height <= 0) return;

  const spacing = options.spacing ?? 6.5;
  const minRadius = options.minRadius ?? 0.35;
  const maxRadius = options.maxRadius ?? 2.0;
  const dotAlpha = options.dotAlpha ?? 0.68;
  const overscan = options.overscan ?? 0;

  ctx.save();

  // Clean luminous solid base fill (covering any overscan padding)
  ctx.globalAlpha = 1;
  ctx.fillStyle = palette.base;
  ctx.fillRect(-overscan, -overscan, width + overscan * 2, height + overscan * 2);

  ctx.globalAlpha = dotAlpha;
  ctx.fillStyle = palette.dotColor;
  ctx.beginPath();

  const startCol = Math.floor(-overscan / spacing);
  const endCol = Math.ceil((width + overscan) / spacing) + 1;
  const startRow = Math.floor(-overscan / spacing);
  const endRow = Math.ceil((height + overscan) / spacing) + 1;
  const offset = spacing * 0.5;
  const radiusSpan = maxRadius - minRadius;

  for (let row = startRow; row < endRow; row++) {
    const cy = row * spacing + offset;
    const ny = Math.max(0, Math.min(1, cy / height)); // 0 = top, 1 = bottom
    const waveY = Math.sin(ny * Math.PI * 1.15 - 0.35) * 0.085;

    for (let col = startCol; col < endCol; col++) {
      const cx = col * spacing + offset;
      const nx = Math.max(0, Math.min(1, cx / width)); // 0 = left, 1 = right

      // Diagonal density field strongest at bottom-left, tapering cleanly to top-right
      const diag = (1 - nx) * 0.68 + ny * 0.56;
      const waveX = Math.cos(nx * Math.PI * 0.9 + 0.4) * 0.06;
      const leftEdgeBoost = Math.pow(Math.max(0, 1 - nx * 2.5), 1.8) * 0.14;

      const raw = (diag + waveY + waveX + leftEdgeBoost - 0.34) / 0.88;
      if (raw <= 0.025) continue;

      const t = raw >= 1 ? 1 : raw;
      const eased = Math.pow(t, 1.32);
      const r = minRadius + eased * radiusSpan;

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
 * - Layer 1 (z-0, full viewport): gently softened (blur 1.1px) fine halftone dots behind the
 *   sidebar, paired with the subtle `--sidebar-scrim` veil on `.sidebar-surface`.
 * - Layer 2 (z-[1], clipped to x >= sidebarWidthPx): pixel-synced overscanned copy of the exact
 *   same halftone field with a gentle dot-preserving blur (blur 3px, saturate 0.75) and light
 *   `--canvas-veil` wash — preserving softly visible dots with exact spatial continuity across
 *   the `--sidebar-divider` seam.
 */
export function HalftoneBackdrop({ palette, sidebarWidthPx }: HalftoneBackdropProps) {
  const sidebarCanvasRef = useRef<HTMLCanvasElement>(null);
  const blurredCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const sidebarCanvas = sidebarCanvasRef.current;
    const blurredCanvas = blurredCanvasRef.current;
    if (!sidebarCanvas || !blurredCanvas) return;

    let rafId = 0;

    const render = () => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      const backingW = Math.max(1, Math.floor((width + BLUR_OVERSCAN_PX * 2) * dpr));
      const backingH = Math.max(1, Math.floor((height + BLUR_OVERSCAN_PX * 2) * dpr));

      // 1. Render overscanned micro-halftone pattern once for Layer 1 (sidebar)
      if (sidebarCanvas.width !== backingW || sidebarCanvas.height !== backingH) {
        sidebarCanvas.width = backingW;
        sidebarCanvas.height = backingH;
      }

      const sidebarCtx = sidebarCanvas.getContext('2d');
      if (sidebarCtx) {
        sidebarCtx.setTransform(
          dpr,
          0,
          0,
          dpr,
          BLUR_OVERSCAN_PX * dpr,
          BLUR_OVERSCAN_PX * dpr,
        );
        drawHalftonePattern(sidebarCtx, width, height, palette, {
          spacing: 6.5,
          minRadius: 0.35,
          maxRadius: 2.0,
          dotAlpha: 0.68,
          overscan: BLUR_OVERSCAN_PX,
        });
      }

      // 2. Copy bit-for-bit identical field to Layer 2 (main workspace) for exact seam continuity
      if (blurredCanvas.width !== backingW || blurredCanvas.height !== backingH) {
        blurredCanvas.width = backingW;
        blurredCanvas.height = backingH;
      }

      const blurCtx = blurredCanvas.getContext('2d');
      if (blurCtx) {
        blurCtx.setTransform(1, 0, 0, 1, 0, 0);
        blurCtx.drawImage(sidebarCanvas, 0, 0);
      }
    };

    const scheduleRender = () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      rafId = window.requestAnimationFrame(render);
    };

    render();
    window.addEventListener('resize', scheduleRender, { passive: true });
    return () => {
      if (rafId) window.cancelAnimationFrame(rafId);
      window.removeEventListener('resize', scheduleRender);
    };
  }, [palette]);

  return (
    <>
      {/* Layer 1: Gently blurred fine micro-halftone dots behind sidebar */}
      <div
        aria-hidden="true"
        className="fixed inset-0 overflow-hidden pointer-events-none z-0"
        style={{ backgroundColor: palette.base }}
      >
        <canvas
          ref={sidebarCanvasRef}
          className="absolute block pointer-events-none"
          style={{
            top: `-${BLUR_OVERSCAN_PX}px`,
            left: `-${BLUR_OVERSCAN_PX}px`,
            width: `calc(100vw + ${BLUR_OVERSCAN_PX * 2}px)`,
            height: `calc(100vh + ${BLUR_OVERSCAN_PX * 2}px)`,
            filter: 'blur(1.1px)',
          }}
        />
      </div>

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
            filter: 'blur(3px) saturate(0.75)',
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
