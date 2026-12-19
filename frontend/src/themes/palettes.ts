export type ThemeMode = 'light' | 'dark';

export type LightPaletteId = 'apricot-red' | 'sand-sage' | 'cream-navy' | 'paper-mono';
export type DarkPaletteId =
  | 'graphite-violet'
  | 'anthracite-rust'
  | 'slate-steel'
  | 'graphite-mono';
export type PaletteId = LightPaletteId | DarkPaletteId;

export interface PointGradientPalette {
  id: PaletteId;
  mode: ThemeMode;
  name: string;
  subtitle: string;
  base: string;
  accent: string;
  accentRgb: string;
  swatches: string[];
  /** Full viewport multi-point radial-gradient background-image */
  gradient: string;
  /** Subtle translucent scrim over the sidebar so navigation stays razor-sharp */
  sidebarScrim: string;
  /** Soft light/dark wash over the blurred main workspace veil (~66-70%) */
  canvasVeil: string;
}

export const DEFAULT_LIGHT_PALETTE: LightPaletteId = 'apricot-red';
export const DEFAULT_DARK_PALETTE: DarkPaletteId = 'graphite-violet';

export const STORAGE_KEYS = {
  theme: 'brieflocal-theme',
  lightPalette: 'brieflocal-palette-light',
  darkPalette: 'brieflocal-palette-dark',
  sidebarCollapsed: 'brieflocal-sidebar-collapsed',
} as const;

export const LIGHT_PALETTES: PointGradientPalette[] = [
  {
    id: 'apricot-red',
    mode: 'light',
    name: 'Morela i Czerwień',
    subtitle: 'Kremowy beż morelowy i cynober',
    base: '#F7EFE2',
    accent: '#B93127',
    accentRgb: '185, 49, 39',
    swatches: ['#F7EFE2', '#F1DCA7', '#ECC78E', '#DF513B', '#C8372D'],
    gradient: [
      'radial-gradient(ellipse 46% 52% at 14% 18%, rgba(241, 220, 167, 0.96) 0%, rgba(241, 220, 167, 0) 70%)',
      'radial-gradient(ellipse 42% 48% at 16% 82%, rgba(200, 55, 45, 0.44) 0%, rgba(200, 55, 45, 0) 68%)',
      'radial-gradient(ellipse 38% 42% at 28% 52%, rgba(223, 81, 59, 0.30) 0%, rgba(223, 81, 59, 0) 66%)',
      'radial-gradient(ellipse 52% 54% at 62% 20%, rgba(236, 199, 142, 0.78) 0%, rgba(236, 199, 142, 0) 70%)',
      'radial-gradient(ellipse 46% 52% at 88% 76%, rgba(223, 81, 59, 0.36) 0%, rgba(223, 81, 59, 0) 68%)',
      'radial-gradient(ellipse 50% 48% at 84% 14%, rgba(200, 55, 45, 0.24) 0%, rgba(200, 55, 45, 0) 66%)',
    ].join(', '),
    sidebarScrim: 'rgba(247, 239, 226, 0.28)',
    canvasVeil: 'rgba(248, 244, 238, 0.68)',
  },
  {
    id: 'sand-sage',
    mode: 'light',
    name: 'Piasek i Szałwia',
    subtitle: 'Ciepły len i stonowana oliwka',
    base: '#F2ECE0',
    accent: '#4F6248',
    accentRgb: '79, 98, 72',
    swatches: ['#F2ECE0', '#E3D9C3', '#8B9E80', '#6B7E62'],
    gradient: [
      'radial-gradient(ellipse 48% 52% at 14% 20%, rgba(227, 217, 195, 0.95) 0%, rgba(227, 217, 195, 0) 70%)',
      'radial-gradient(ellipse 44% 50% at 18% 80%, rgba(107, 126, 98, 0.44) 0%, rgba(107, 126, 98, 0) 68%)',
      'radial-gradient(ellipse 40% 44% at 30% 44%, rgba(139, 158, 128, 0.36) 0%, rgba(139, 158, 128, 0) 66%)',
      'radial-gradient(ellipse 52% 54% at 64% 18%, rgba(227, 217, 195, 0.85) 0%, rgba(227, 217, 195, 0) 70%)',
      'radial-gradient(ellipse 48% 52% at 86% 74%, rgba(107, 126, 98, 0.38) 0%, rgba(107, 126, 98, 0) 68%)',
      'radial-gradient(ellipse 44% 46% at 82% 16%, rgba(139, 158, 128, 0.32) 0%, rgba(139, 158, 128, 0) 66%)',
    ].join(', '),
    sidebarScrim: 'rgba(242, 236, 224, 0.28)',
    canvasVeil: 'rgba(246, 243, 236, 0.68)',
  },
  {
    id: 'cream-navy',
    mode: 'light',
    name: 'Krem i Granat',
    subtitle: 'Pergamin kości słoniowej i kobalt',
    base: '#F4F0E6',
    accent: '#27436E',
    accentRgb: '39, 67, 110',
    swatches: ['#F4F0E6', '#E5DEC9', '#5474A4', '#2C4B7C'],
    gradient: [
      'radial-gradient(ellipse 48% 52% at 14% 18%, rgba(229, 222, 201, 0.96) 0%, rgba(229, 222, 201, 0) 70%)',
      'radial-gradient(ellipse 42% 48% at 16% 84%, rgba(44, 75, 124, 0.40) 0%, rgba(44, 75, 124, 0) 68%)',
      'radial-gradient(ellipse 40% 44% at 28% 48%, rgba(84, 116, 164, 0.32) 0%, rgba(84, 116, 164, 0) 66%)',
      'radial-gradient(ellipse 52% 52% at 62% 20%, rgba(229, 222, 201, 0.85) 0%, rgba(229, 222, 201, 0) 70%)',
      'radial-gradient(ellipse 46% 52% at 88% 76%, rgba(44, 75, 124, 0.34) 0%, rgba(44, 75, 124, 0) 68%)',
      'radial-gradient(ellipse 44% 46% at 84% 16%, rgba(84, 116, 164, 0.28) 0%, rgba(84, 116, 164, 0) 66%)',
    ].join(', '),
    sidebarScrim: 'rgba(244, 240, 230, 0.30)',
    canvasVeil: 'rgba(248, 246, 240, 0.69)',
  },
  {
    id: 'paper-mono',
    mode: 'light',
    name: 'Ciepły Papier',
    subtitle: 'Archiwalny papier monochromatyczny',
    base: '#F5F3EE',
    accent: '#27272A',
    accentRgb: '39, 39, 42',
    swatches: ['#F5F3EE', '#E8E3D9', '#D8D1C4', '#27272A'],
    gradient: [
      'radial-gradient(ellipse 48% 54% at 16% 22%, rgba(232, 227, 217, 0.96) 0%, rgba(232, 227, 217, 0) 70%)',
      'radial-gradient(ellipse 46% 52% at 16% 80%, rgba(216, 209, 196, 0.92) 0%, rgba(216, 209, 196, 0) 68%)',
      'radial-gradient(ellipse 44% 46% at 32% 48%, rgba(216, 209, 196, 0.62) 0%, rgba(216, 209, 196, 0) 66%)',
      'radial-gradient(ellipse 52% 54% at 66% 18%, rgba(232, 227, 217, 0.88) 0%, rgba(232, 227, 217, 0) 70%)',
      'radial-gradient(ellipse 50% 54% at 86% 78%, rgba(216, 209, 196, 0.85) 0%, rgba(216, 209, 196, 0) 68%)',
    ].join(', '),
    sidebarScrim: 'rgba(245, 243, 238, 0.24)',
    canvasVeil: 'rgba(248, 247, 244, 0.66)',
  },
];

export const DARK_PALETTES: PointGradientPalette[] = [
  {
    id: 'graphite-violet',
    mode: 'dark',
    name: 'Grafit i Fiolet',
    subtitle: 'Głęboki antracyt i przygaszony fiolet',
    base: '#151518',
    accent: '#A78BFA',
    accentRgb: '167, 139, 250',
    swatches: ['#151518', '#232329', '#5B21B6', '#7C3AED', '#9461F2'],
    gradient: [
      'radial-gradient(ellipse 46% 52% at 14% 18%, rgba(46, 46, 54, 0.92) 0%, rgba(46, 46, 54, 0) 70%)',
      'radial-gradient(ellipse 42% 50% at 16% 80%, rgba(124, 58, 237, 0.44) 0%, rgba(124, 58, 237, 0) 68%)',
      'radial-gradient(ellipse 38% 42% at 28% 48%, rgba(148, 97, 242, 0.26) 0%, rgba(148, 97, 242, 0) 66%)',
      'radial-gradient(ellipse 50% 52% at 64% 20%, rgba(91, 33, 182, 0.34) 0%, rgba(91, 33, 182, 0) 70%)',
      'radial-gradient(ellipse 48% 52% at 88% 76%, rgba(124, 58, 237, 0.36) 0%, rgba(124, 58, 237, 0) 68%)',
      'radial-gradient(ellipse 46% 48% at 50% 90%, rgba(35, 35, 41, 0.9) 0%, rgba(35, 35, 41, 0) 66%)',
    ].join(', '),
    sidebarScrim: 'rgba(18, 18, 22, 0.28)',
    canvasVeil: 'rgba(18, 18, 22, 0.70)',
  },
  {
    id: 'anthracite-rust',
    mode: 'dark',
    name: 'Antracyt i Rdza',
    subtitle: 'Ciepły antracyt i terakotowy bursztyn',
    base: '#161515',
    accent: '#E07A5F',
    accentRgb: '224, 122, 95',
    swatches: ['#161515', '#252220', '#C2412D', '#D97736'],
    gradient: [
      'radial-gradient(ellipse 48% 52% at 14% 20%, rgba(37, 34, 32, 0.95) 0%, rgba(37, 34, 32, 0) 70%)',
      'radial-gradient(ellipse 42% 50% at 16% 80%, rgba(194, 65, 45, 0.44) 0%, rgba(194, 65, 45, 0) 68%)',
      'radial-gradient(ellipse 38% 42% at 28% 48%, rgba(217, 119, 54, 0.30) 0%, rgba(217, 119, 54, 0) 66%)',
      'radial-gradient(ellipse 50% 52% at 64% 18%, rgba(217, 119, 54, 0.26) 0%, rgba(217, 119, 54, 0) 70%)',
      'radial-gradient(ellipse 48% 52% at 88% 76%, rgba(194, 65, 45, 0.36) 0%, rgba(194, 65, 45, 0) 68%)',
    ].join(', '),
    sidebarScrim: 'rgba(20, 18, 17, 0.28)',
    canvasVeil: 'rgba(20, 18, 18, 0.70)',
  },
  {
    id: 'slate-steel',
    mode: 'dark',
    name: 'Łupek i Stal',
    subtitle: 'Chłodny łupek i stalowy błękit',
    base: '#13161B',
    accent: '#7BA8D9',
    accentRgb: '123, 168, 217',
    swatches: ['#13161B', '#21262F', '#3B6EA5', '#608EC2'],
    gradient: [
      'radial-gradient(ellipse 48% 52% at 14% 18%, rgba(33, 38, 47, 0.96) 0%, rgba(33, 38, 47, 0) 70%)',
      'radial-gradient(ellipse 44% 50% at 16% 80%, rgba(59, 110, 165, 0.46) 0%, rgba(59, 110, 165, 0) 68%)',
      'radial-gradient(ellipse 38% 42% at 28% 48%, rgba(96, 142, 194, 0.28) 0%, rgba(96, 142, 194, 0) 66%)',
      'radial-gradient(ellipse 50% 52% at 64% 18%, rgba(59, 110, 165, 0.28) 0%, rgba(59, 110, 165, 0) 70%)',
      'radial-gradient(ellipse 48% 52% at 88% 76%, rgba(96, 142, 194, 0.32) 0%, rgba(96, 142, 194, 0) 68%)',
    ].join(', '),
    sidebarScrim: 'rgba(17, 20, 25, 0.28)',
    canvasVeil: 'rgba(17, 20, 26, 0.70)',
  },
  {
    id: 'graphite-mono',
    mode: 'dark',
    name: 'Czysty Grafit',
    subtitle: 'Neutralny ciemny monochrom',
    base: '#121214',
    accent: '#D4D4D8',
    accentRgb: '212, 212, 216',
    swatches: ['#121214', '#1E1E22', '#2C2C32', '#D4D4D8'],
    gradient: [
      'radial-gradient(ellipse 48% 52% at 16% 20%, rgba(44, 44, 50, 0.96) 0%, rgba(44, 44, 50, 0) 70%)',
      'radial-gradient(ellipse 46% 52% at 16% 80%, rgba(62, 62, 70, 0.65) 0%, rgba(62, 62, 70, 0) 68%)',
      'radial-gradient(ellipse 42% 44% at 32% 48%, rgba(44, 44, 50, 0.72) 0%, rgba(44, 44, 50, 0) 66%)',
      'radial-gradient(ellipse 52% 54% at 66% 18%, rgba(44, 44, 50, 0.80) 0%, rgba(44, 44, 50, 0) 70%)',
      'radial-gradient(ellipse 50% 54% at 86% 78%, rgba(56, 56, 64, 0.68) 0%, rgba(56, 56, 64, 0) 68%)',
    ].join(', '),
    sidebarScrim: 'rgba(18, 18, 20, 0.26)',
    canvasVeil: 'rgba(18, 18, 20, 0.68)',
  },
];

export function getLightPalette(id: string | null | undefined): PointGradientPalette {
  return LIGHT_PALETTES.find((p) => p.id === id) ?? LIGHT_PALETTES[0];
}

export function getDarkPalette(id: string | null | undefined): PointGradientPalette {
  return DARK_PALETTES.find((p) => p.id === id) ?? DARK_PALETTES[0];
}

export function applyPaletteToRoot(palette: PointGradientPalette): void {
  const root = document.documentElement;
  if (palette.mode === 'dark') {
    root.classList.add('dark');
  } else {
    root.classList.remove('dark');
  }
  root.dataset.palette = palette.id;
  root.style.setProperty('--bg-base', palette.base);
  root.style.setProperty('--bg-gradient', palette.gradient);
  root.style.setProperty('--accent', palette.accent);
  root.style.setProperty('--accent-rgb', palette.accentRgb);
  root.style.setProperty('--sidebar-scrim', palette.sidebarScrim);
  root.style.setProperty('--canvas-veil', palette.canvasVeil);
}
