import { useEffect, useRef } from 'react';
import type { HalftonePalette } from '../themes/palettes';

export interface HalftoneDrawOptions {
  spacing?: number;
  minRadius?: number;
  maxRadius?: number;
  /** Optional overscan margin in CSS px so blurred edges sample real pattern without fading */
  overscan?: number;
}

const BLUR_OVERSCAN_PX = 40;

/**
 * Renders a crisp vector-like halftone circular dot gradient onto a 2D canvas context.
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

  const spacing = options.spacing ?? 9;
  const minRadius = options.minRadius ?? 0.42;
  const maxRadius = options.maxRadius ?? 2.9;
  const overscan = options.overscan ?? 0;

  // Clean luminous solid base fill (covering any overscan padding)
  ctx.fillStyle = palette.base;
  ctx.fillRect(-overscan, -overscan, width + overscan * 2, height + overscan * 2);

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
}

interface HalftoneBackdropProps {
  palette: HalftonePalette;
  /** Width of the visible sidebar in px (240 when expanded, 0 when collapsed) */
  sidebarWidthPx: number;
}

/**
 * Dual-layer continuous halftone backdrop:
 * - Layer 1 (z-0, full viewport): retina-sharp, unblurred fine halftone dots visible behind the sidebar.
 * - Layer 2 (z-[1], clipped to x >= sidebarWidthPx): synced overscanned copy of the exact same halftone
 *   field strongly blurred (22px) & gently desaturated with a soft luminous wash — 100% browser-proof
 *   (immune to Chromium scrolling backdrop-filter quirks) with exact spatial continuity across the seam.
 */
export function HalftoneBackdrop({ palette, sidebarWidthPx }: HalftoneBackdropProps) {
  const sharpCanvasRef = useRef<HTMLCanvasElement>(null);
  const blurredCanvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const sharpCanvas = sharpCanvasRef.current;
    const blurredCanvas = blurredCanvasRef.current;
    if (!sharpCanvas || !blurredCanvas) return;

    let rafId = 0;

    const render = () => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      // 1. Render retina-sharp full-viewport halftone canvas
      const sharpW = Math.max(1, Math.floor(width * dpr));
      const sharpH = Math.max(1, Math.floor(height * dpr));

      if (sharpCanvas.width !== sharpW || sharpCanvas.height !== sharpH) {
        sharpCanvas.width = sharpW;
        sharpCanvas.height = sharpH;
      }

      const sharpCtx = sharpCanvas.getContext('2d');
      if (sharpCtx) {
        sharpCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        drawHalftonePattern(sharpCtx, width, height, palette, {
          spacing: 9,
          minRadius: 0.42,
          maxRadius: 2.9,
        });
      }

      // 2. Render overscanned synced canvas for strongly-blurred main workspace layer
      const blurW = Math.max(1, width + BLUR_OVERSCAN_PX * 2);
      const blurH = Math.max(1, height + BLUR_OVERSCAN_PX * 2);

      if (blurredCanvas.width !== blurW || blurredCanvas.height !== blurH) {
        blurredCanvas.width = blurW;
        blurredCanvas.height = blurH;
      }

      const blurCtx = blurredCanvas.getContext('2d');
      if (blurCtx) {
        blurCtx.setTransform(1, 0, 0, 1, BLUR_OVERSCAN_PX, BLUR_OVERSCAN_PX);
        drawHalftonePattern(blurCtx, width, height, palette, {
          spacing: 9,
          minRadius: 0.42,
          maxRadius: 2.9,
          overscan: BLUR_OVERSCAN_PX,
        });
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
      {/* Layer 1: Crisp unblurred fine halftone dots behind sidebar */}
      <canvas
        ref={sharpCanvasRef}
        aria-hidden="true"
        className="fixed inset-0 w-screen h-screen pointer-events-none z-0 block"
      />

      {/* Layer 2: Strongly blurred & softly veiled continuous field behind main workspace */}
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
            filter: 'blur(22px) saturate(0.72)',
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
