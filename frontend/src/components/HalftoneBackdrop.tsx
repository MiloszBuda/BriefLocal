import { useEffect, useRef } from 'react';
import type { HalftonePalette } from '../themes/palettes';

export interface HalftoneDrawOptions {
  spacing?: number;
  minRadius?: number;
  maxRadius?: number;
}

/**
 * Renders a crisp vector-like halftone circular dot gradient onto a 2D canvas context.
 * Large dense circles anchor along the bottom-left / left sidebar edge with a gentle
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

  const spacing = options.spacing ?? 13;
  const minRadius = options.minRadius ?? 0.55;
  const maxRadius = options.maxRadius ?? 5.5;

  // Clean luminous solid base fill
  ctx.fillStyle = palette.base;
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = palette.dotColor;
  ctx.beginPath();

  const cols = Math.ceil(width / spacing) + 1;
  const rows = Math.ceil(height / spacing) + 1;
  const offset = spacing * 0.5;
  const radiusSpan = maxRadius - minRadius;

  for (let row = 0; row < rows; row++) {
    const cy = row * spacing + offset;
    const ny = cy / height; // 0 = top, 1 = bottom
    const waveY = Math.sin(ny * Math.PI * 1.15 - 0.35) * 0.085;

    for (let col = 0; col < cols; col++) {
      const cx = col * spacing + offset;
      const nx = cx / width; // 0 = left, 1 = right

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
}

/**
 * Full-viewport retina-sharp HTML <canvas> halftone dot gradient anchored behind both
 * the sidebar (crisp unblurred dots) and the main workspace (soft frosted veil).
 */
export function HalftoneBackdrop({ palette }: HalftoneBackdropProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    let rafId = 0;

    const render = () => {
      const width = window.innerWidth;
      const height = window.innerHeight;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      const targetW = Math.max(1, Math.floor(width * dpr));
      const targetH = Math.max(1, Math.floor(height * dpr));

      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      drawHalftonePattern(ctx, width, height, palette, {
        spacing: 13,
        minRadius: 0.6,
        maxRadius: 5.5,
      });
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
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="fixed inset-0 w-screen h-screen pointer-events-none z-0 block"
    />
  );
}
