export type ThemeMode = 'light' | 'dark';

export type LightPaletteId = 'apricot-red' | 'silver-crimson' | 'ice-teal' | 'sand-olive';
export type DarkPaletteId =
  | 'graphite-violet'
  | 'navy-cobalt'
  | 'anthracite-red'
  | 'graphite-mono';
export type PaletteId = LightPaletteId | DarkPaletteId;

export interface HalftonePalette {
  id: PaletteId;
  mode: ThemeMode;
  name: string;
  subtitle: string;
  /** Clean luminous solid background behind the halftone dots */
  base: string;
  /** Crisp halftone circle fill color */
  dotColor: string;
  /** Primary micro-accent (citation chips, active indicators) */
  accent: string;
  accentRgb: string;
  /** Subtle high-legibility translucent gradient scrim over the crisp sidebar dots */
  sidebarScrim: string;
  /** Luminous semi-transparent wash (~62-68%) over the blurred main workspace veil */
  canvasVeil: string;
}

export type PointGradientPalette = HalftonePalette;

export const DEFAULT_LIGHT_PALETTE: LightPaletteId = 'apricot-red';
export const DEFAULT_DARK_PALETTE: DarkPaletteId = 'graphite-violet';

export const STORAGE_KEYS = {
  theme: 'brieflocal-theme',
  lightPalette: 'brieflocal-palette-light',
  darkPalette: 'brieflocal-palette-dark',
  sidebarCollapsed: 'brieflocal-sidebar-collapsed',
} as const;

export const LIGHT_PALETTES: HalftonePalette[] = [
  {
    id: 'apricot-red',
    mode: 'light',
    name: 'Morela i Czerwień',
    subtitle: 'Jasny krem morelowy i cynober',
    base: '#FDF8EE',
    dotColor: '#D9382E',
    accent: '#C43026',
    accentRgb: '196, 48, 38',
    sidebarScrim:
      'linear-gradient(180deg, rgba(253, 248, 238, 0.78) 0%, rgba(253, 248, 238, 0.44) 48%, rgba(253, 248, 238, 0.72) 100%)',
    canvasVeil: 'rgba(253, 248, 238, 0.65)',
  },
  {
    id: 'silver-crimson',
    mode: 'light',
    name: 'Szary i Malinowy',
    subtitle: 'Chłodny srebrny i koralowa malina',
    base: '#E8EAEE',
    dotColor: '#F43F6E',
    accent: '#E11D48',
    accentRgb: '225, 29, 72',
    sidebarScrim:
      'linear-gradient(180deg, rgba(232, 234, 238, 0.78) 0%, rgba(232, 234, 238, 0.44) 48%, rgba(232, 234, 238, 0.72) 100%)',
    canvasVeil: 'rgba(232, 234, 238, 0.64)',
  },
  {
    id: 'ice-teal',
    mode: 'light',
    name: 'Lód i Morski',
    subtitle: 'Chłodny błękit lodowy i głęboki morski',
    base: '#EDF6F6',
    dotColor: '#1F5E66',
    accent: '#1A535C',
    accentRgb: '26, 83, 92',
    sidebarScrim:
      'linear-gradient(180deg, rgba(237, 246, 246, 0.78) 0%, rgba(237, 246, 246, 0.44) 48%, rgba(237, 246, 246, 0.72) 100%)',
    canvasVeil: 'rgba(237, 246, 246, 0.65)',
  },
  {
    id: 'sand-olive',
    mode: 'light',
    name: 'Piasek i Oliwka',
    subtitle: 'Jasny piasek i wyraźna oliwka',
    base: '#F7F5E8',
    dotColor: '#5C7428',
    accent: '#4D6222',
    accentRgb: '77, 98, 34',
    sidebarScrim:
      'linear-gradient(180deg, rgba(247, 245, 232, 0.78) 0%, rgba(247, 245, 232, 0.44) 48%, rgba(247, 245, 232, 0.72) 100%)',
    canvasVeil: 'rgba(247, 245, 232, 0.65)',
  },
];

export const DARK_PALETTES: HalftonePalette[] = [
  {
    id: 'graphite-violet',
    mode: 'dark',
    name: 'Grafit i Fiolet',
    subtitle: 'Głęboki grafit i żywy fiolet',
    base: '#17171C',
    dotColor: '#9D5CE6',
    accent: '#A78BFA',
    accentRgb: '167, 139, 250',
    sidebarScrim:
      'linear-gradient(180deg, rgba(23, 23, 28, 0.74) 0%, rgba(23, 23, 28, 0.42) 48%, rgba(23, 23, 28, 0.70) 100%)',
    canvasVeil: 'rgba(23, 23, 28, 0.66)',
  },
  {
    id: 'navy-cobalt',
    mode: 'dark',
    name: 'Granat i Błękit',
    subtitle: 'Ciemny granat i czysty kobalt',
    base: '#15192B',
    dotColor: '#4E80EE',
    accent: '#60A5FA',
    accentRgb: '96, 165, 250',
    sidebarScrim:
      'linear-gradient(180deg, rgba(21, 25, 43, 0.74) 0%, rgba(21, 25, 43, 0.42) 48%, rgba(21, 25, 43, 0.70) 100%)',
    canvasVeil: 'rgba(21, 25, 43, 0.66)',
  },
  {
    id: 'anthracite-red',
    mode: 'dark',
    name: 'Antracyt i Czerwień',
    subtitle: 'Neutralny antracyt i koralowa czerwień',
    base: '#181718',
    dotColor: '#DF4A3A',
    accent: '#F06454',
    accentRgb: '240, 100, 84',
    sidebarScrim:
      'linear-gradient(180deg, rgba(24, 23, 24, 0.74) 0%, rgba(24, 23, 24, 0.42) 48%, rgba(24, 23, 24, 0.70) 100%)',
    canvasVeil: 'rgba(24, 23, 24, 0.66)',
  },
  {
    id: 'graphite-mono',
    mode: 'dark',
    name: 'Czysty Grafit',
    subtitle: 'Głęboki grafit i subtelny monochrom',
    base: '#141417',
    dotColor: '#52525B',
    accent: '#D4D4D8',
    accentRgb: '212, 212, 216',
    sidebarScrim:
      'linear-gradient(180deg, rgba(20, 20, 23, 0.68) 0%, rgba(20, 20, 23, 0.36) 48%, rgba(20, 20, 23, 0.64) 100%)',
    canvasVeil: 'rgba(20, 20, 23, 0.64)',
  },
];

export function getLightPalette(id: string | null | undefined): HalftonePalette {
  return LIGHT_PALETTES.find((p) => p.id === id) ?? LIGHT_PALETTES[0];
}

export function getDarkPalette(id: string | null | undefined): HalftonePalette {
  return DARK_PALETTES.find((p) => p.id === id) ?? DARK_PALETTES[0];
}

export function applyPaletteToRoot(palette: HalftonePalette): void {
  const root = document.documentElement;
  if (palette.mode === 'dark') {
    root.classList.add('dark');
  } else {
    root.classList.remove('dark');
  }
  root.dataset.palette = palette.id;
  root.style.setProperty('--bg-base', palette.base);
  root.style.setProperty('--dot-color', palette.dotColor);
  root.style.setProperty('--accent', palette.accent);
  root.style.setProperty('--accent-rgb', palette.accentRgb);
  root.style.setProperty('--sidebar-scrim', palette.sidebarScrim);
  root.style.setProperty('--canvas-veil', palette.canvasVeil);
}
