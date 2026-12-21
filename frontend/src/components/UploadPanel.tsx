import { useEffect, useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  FileAudio,
  FileText,
  FileUp,
  Plus,
  SlidersHorizontal,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {
  ASRProfileId,
  ASRStatusResponse,
  AdhocGlossaryEntry,
  GenerateMinutesRequest,
  ModelProfile,
  OutputLanguage,
  RoleProfile,
  SpeedMode,
} from '../types/api';
import { getShortModelLabel } from '../utils/format';

export type { SpeedMode };

export const ASR_PROFILE_STORAGE_KEY = 'brieflocal-asr-profile';
export const SPEED_MODE_STORAGE_KEY = 'brieflocal-speed-mode';

export function normalizeSpeedMode(
  value: string | null | undefined,
  fallback: SpeedMode = 'fast',
): SpeedMode {
  if (value === 'fast') return 'fast';
  if (value === 'thorough' || value === 'accurate') return 'thorough';
  return fallback;
}

export function getSpeedModeConfig(mode: SpeedMode) {
  if (mode === 'thorough') {
    return {
      fastSynthesis: true,
      enableLlmScoring: true,
      enableLlmVerification: true,
      strictVerification: false,
      selectiveLlmVerification: true,
    };
  }
  return {
    fastSynthesis: true,
    enableLlmScoring: false,
    enableLlmVerification: false,
    strictVerification: false,
    selectiveLlmVerification: true,
  };
}

export function hasStoredSpeedModePreference(): boolean {
  try {
    const saved = localStorage.getItem(SPEED_MODE_STORAGE_KEY);
    return saved === 'fast' || saved === 'thorough' || saved === 'accurate';
  } catch {
    return false;
  }
}

export function getStoredSpeedMode(recommendedMode: SpeedMode = 'fast'): SpeedMode {
  try {
    const saved = localStorage.getItem(SPEED_MODE_STORAGE_KEY);
    if (saved) {
      return normalizeSpeedMode(saved, recommendedMode);
    }
  } catch {
    // ignore storage errors
  }
  return recommendedMode;
}

const TEXT_DOC_EXTENSIONS = new Set(['txt', 'vtt', 'srt', 'docx']);

const AUDIO_VIDEO_EXTENSIONS = new Set([
  'mp3',
  'wav',
  'm4a',
  'mp4',
  'webm',
  'ogg',
  'flac',
]);

const MAX_TEXT_FILE_BYTES = 25 * 1024 * 1024; // 25 MB
const MAX_AUDIO_FILE_BYTES = 1024 * 1024 * 1024; // 1 GB

const ACCEPTED_FILE_EXTENSIONS =
  '.txt,.vtt,.srt,.docx,.mp3,.wav,.m4a,.mp4,.webm,.ogg,.flac';

export function isAudioFile(file: Pick<File, 'name' | 'type'> | null): boolean {
  if (!file) return false;
  const parts = file.name.split('.');
  const ext = parts.length > 1 ? parts[parts.length - 1].toLowerCase() : '';
  if (AUDIO_VIDEO_EXTENSIONS.has(ext)) return true;
  if (TEXT_DOC_EXTENSIONS.has(ext)) return false;
  return file.type.startsWith('audio/') || file.type.startsWith('video/');
}

export interface FileValidationResult {
  valid: boolean;
  isAudio: boolean;
  error?: string;
}

export function validateUploadFile(
  file: Pick<File, 'name' | 'size' | 'type'>,
): FileValidationResult {
  const parts = file.name.trim().split('.');
  const ext = parts.length > 1 ? parts[parts.length - 1].toLowerCase() : '';
  const audio = AUDIO_VIDEO_EXTENSIONS.has(ext);
  const textDoc = TEXT_DOC_EXTENSIONS.has(ext);

  if (!audio && !textDoc) {
    return {
      valid: false,
      isAudio: false,
      error:
        'Nieobsługiwany format pliku. Dozwolone: .txt, .vtt, .srt, .docx, .mp3, .wav, .m4a, .mp4, .webm, .ogg, .flac.',
    };
  }

  if (!Number.isFinite(file.size) || file.size <= 0) {
    return {
      valid: false,
      isAudio: audio,
      error: 'Wybrany plik jest pusty (0 B). Wybierz plik z zawartością.',
    };
  }

  if (audio && file.size > MAX_AUDIO_FILE_BYTES) {
    return {
      valid: false,
      isAudio: true,
      error: 'Plik audio/wideo przekracza maksymalny rozmiar 1 GB.',
    };
  }

  if (textDoc && file.size > MAX_TEXT_FILE_BYTES) {
    return {
      valid: false,
      isAudio: false,
      error: 'Plik transkrypcji przekracza maksymalny rozmiar 25 MB.',
    };
  }

  return { valid: true, isAudio: audio };
}

export function getStoredAsrProfile(): ASRProfileId {
  try {
    const saved = localStorage.getItem(ASR_PROFILE_STORAGE_KEY);
    if (saved === 'small' || saved === 'large-v3-turbo') {
      return saved;
    }
  } catch {
    // ignore storage errors
  }
  return 'small';
}

function getAsrShortLabel(profile: ASRProfileId): string {
  return profile === 'large-v3-turbo' ? 'Whisper Turbo' : 'Whisper Small';
}

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 * 1024) {
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }
  return `${(bytes / 1024).toFixed(1)} KB`;
}

const FALLBACK_MODEL_PROFILES: ModelProfile[] = [
  {
    id: 'fast_4gb',
    label: 'Qwen3 4B · Szybki',
    model_name: 'qwen3:4b',
    description: 'Szybkie przetwarzanie lokalne.',
    vram_hint: '',
  },
  {
    id: 'polish_7b',
    label: 'Bielik 7B · Polski',
    model_name: 'bielik-7b',
    description: 'Model zoptymalizowany pod język polski.',
    vram_hint: '',
  },
  {
    id: 'quality_8b',
    label: 'Qwen3 8B · Dokładny',
    model_name: 'qwen3:8b',
    description: 'Wyższa dokładność syntezy i weryfikacji.',
    vram_hint: '',
  },
];

const SAMPLE_TRANSCRIPT = `[00:00:14] Anna: Cześć wszystkim, dzięki że dołączyliście punktualnie. Mamy dzisiaj 30 minut na podsumowanie trzeciego kwartału i zaplanowanie priorytetów na czwarty kwartał dla naszej platformy płatniczej PayFlow. Nagrywanie jest już włączone.
[00:00:42] Marek: Cześć. Od razu uprzedzę, że może mnie na minutę wyrzucić, bo w biurze coś grzebią przy switchu, ale jestem na LTE.
[00:01:05] Anna: Jasne, dzięki za info. Przejdźmy od razu do liczb za Q3. Kasia, jak to wyglądało po stronie sprzedaży i przychodów?
[00:01:28] Kasia: W Q3 zamknęliśmy 14 nowych klientów z segmentu mid-market i jednego dużego enterprise, czyli sieć sklepów NovaMart. Łączne MRR wzrosło o 18 procent w porównaniu do Q2, co daje nam dodatkowe 240 tysięcy złotych miesięcznie.
[00:02:10] Anna: Świetny wynik. Czy udało się utrzymać zakładany poziom churnu?
[00:02:26] Kasia: Prawie. Odeszło dwóch mniejszych klientów, co dało churn na poziomie 3,1 procenta. Głównym powodem, jaki podawali w exit interview, był brak natywnego wsparcia dla faktur zbiorczych i ręczne eksporty do systemów księgowych.
[00:03:04] Tomek: To pokrywa się z tym, co widzimy w badaniach UX i zgłoszeniach z supportu. W zeszłym kwartale mieliśmy 47 ticketów dotyczących eksportu CSV i problemów z mapowaniem VAT-u na fakturach.
[00:03:45] Anna: Zapiszmy to sobie jako jeden z głównych punktów do omówienia przy planowaniu Q4. Piotr, jak wyglądała stabilność platformy i realizacja roadmapy technicznej w Q3?
[00:04:18] Piotr: Mieliśmy dwa większe incydenty. Pierwszy w sierpniu — przez nieaktualny certyfikat SSL na bramce webhooków przez 19 minut nie wychodziły powiadomienia do sklepów. Drugi we wrześniu, kiedy po aktualizacji biblioteki do PDF-ów wzrosło zużycie pamięci na klastrze Kubernetes i mieliśmy OOMKilled na dwóch nodach.
[00:05:12] Marek: Jeśli chodzi o liczby, to ogólne SLA za Q3 wyszło nam na poziomie 99,91 procenta. Cel był 99,95, więc minimalnie zabrakło. Właśnie przez ten sierpniowy certyfikat.
[00:05:50] Piotr: Po tym incydencie wdrożyliśmy automatyczną rotację certyfikatów przez cert-manager i dodaliśmy alerty w Prometheusie na 14 dni przed wygaśnięciem. To już się nie powtórzy.
[00:06:28] Anna: Dobrze słyszeć. A jak z tematem wydajności bazy danych, który ciągnął się od lipca?
[00:06:51] Marek: Zrobiliśmy testy obciążeniowe dla modułu BLIK One-Click i przy 850 zapytaniach na sekundę PostgreSQL zaczyna nam puchnąć. Czas odpowiedzi rośnie z 35 milisekund do ponad 420. Jeśli w Q4 wejdzie Black Friday i ruch z NovaMart, to obecna konfiguracja tego nie wytrzyma.
[00:07:40] Piotr: Mamy na to plan. Wdrażamy PgBouncer do connection poolingu i dokładamy indeks złożony na tabeli transactions po kolumnach merchant_id i created_at. Dodatkowo chcemy przerzucić raporty historyczne na replikę read-only, żeby nie blokowały głównej bazy.
[00:08:25] Anna: Ile czasu potrzebujecie na wdrożenie tych zmian i jaki to jest koszt po stronie infrastruktury?
[00:08:48] Marek: Sama konfiguracja PgBouncer i indeksy to około 3 dni roboczych. Przeniesienie raportów na replikę to jakiś tydzień z testami. Dodatkowa replika na AWS RDS to koszt około 1100 dolarów miesięcznie.
[00:09:32] Anna: Akceptujemy ten koszt, mamy na to bufor w budżecie infrastrukturalnym na Q4. Decyzja: robimy zarówno PgBouncer, jak i replikę read-only przed końcem października. Marek, wpiszesz to do sprintu?
[00:10:05] Marek: Tak, biorę to na siebie, jutro rozpiszę zadania na Jirze.
[00:10:34] Kasia: Świetnie, bo mam ważną informację od NovaMart. Oni są w trakcie testów i zapowiedzieli, że jeśli na Black Friday utrzymamy SLA 99,95 i dowieziemy BLIK One-Click do 25 października, to podpisują aneks rozszerzający na wszystkie swoje oddziały w Polsce i Czechach. Wartość tego aneksu to 320 tysięcy złotych rocznie.
[00:11:22] Anna: Czekaj, Czechy? To znaczy, że potrzebujemy tam rozliczeń w CZK?
[00:11:40] Kasia: Tak, na start wystarczą płatności kartowe w koronach czeskich i przewalutowanie po stronie operatora, ale faktury muszą być zgodne z ich lokalnymi wymogami.
[00:12:15] Tomek: Jeśli chodzi o UX i frontend, to panel administracyjny jest już gotowy na wielowalutowość, bo projektowaliśmy to w Q2. Trzeba tylko dorobić tłumaczenia na język czeski i sprawdzić formatowanie dat oraz separatorów dziesiętnych.
[00:12:56] Marek: Po stronie backendu obsługa CZK przez nasz gateway to nie jest duży problem, ale nie wiem, jak wygląda kwestia księgowa i podatkowa. Nie mamy jeszcze nikogo, kto potwierdziłby nam format faktur dla Czech.
[00:13:38] Anna: Okej, to jest ryzyko. Kasia, czy możesz poprosić dział prawny albo finansowy z NovaMart o przykładową fakturę i listę wymogów do piątku? Ja w międzyczasie skonsultuję to z naszą księgowością zewnętrzną i działem prawnym.
[00:14:16] Kasia: Jasne, napiszę do ich CFO zaraz po spotkaniu.
[00:14:44] Anna: Przejdźmy teraz do priorytetów produktowych na Q4. Na stole mamy trzy duże tematy: dokończenie BLIK One-Click, faktury zbiorcze dla B2B oraz nowy onboarding dla mniejszych sklepów. Tomek, jak wyglądają badania dla nowego onboardingu?
[00:15:25] Tomek: Zrobiliśmy wywiady z ośmioma nowymi użytkownikami i nagraliśmy sesje w Hotjarze. Największy drop-off jest na kroku trzecim, gdzie prosimy o wgranie dokumentów KYC i podanie kluczy API sklepu jednocześnie. Ponad 42 procent osób przerywa proces w tym miejscu i wraca dopiero po kontakcie z naszym wsparciem.
[00:16:18] Kasia: Potwierdzam, moi handlowcy spędzają godziny na prowadzeniu klientów za rękę przez ten formularz. Gdybyśmy to uprościli, cykl sprzedaży skróciłby się pewnie o 4-5 dni.
[00:16:52] Tomek: Mam już gotowe makiety w Figmie dla rozbicia tego na prosty wizard. Weryfikacja KYC idzie na początek, a integrację techniczną można wysłać linkiem bezpośrednio do programisty klienta. Przetestowaliśmy ten prototyp na pięciu osobach i średni czas przejścia spadł z 14 minut do niecałych 4.
[00:17:45] Anna: Wygląda bardzo obiecująco. Ile pracy developerskiej to wymaga?
[00:18:04] Piotr: Po stronie frontendu i API potrzebujemy na to dwóch pełnych sprintów, czyli około czterech tygodni. Jeśli weźmiemy na tapet i faktury zbiorcze, i onboarding, i BLIK, i jeszcze optymalizację bazy, to nie zmieścimy się w Q4 z obecnym zespołem.
[00:18:52] Anna: Zgadzam się, musimy uciąć zakres. Co dajemy jako absolutny priorytet?
[00:19:15] Kasia: Dla mnie absolutnym numerem jeden jest stabilność na Black Friday i BLIK One-Click, bo tu leżą pieniądze z NovaMart. Na drugim miejscu postawiłabym faktury zbiorcze, bo to nam obniży churn. Onboarding jest super ważny, ale możemy z nim wystartować w grudniu albo w styczniu.
[00:19:58] Tomek: Jako kompromis mogę zaproponować, że w Q4 wypuścimy tylko małą zmianę w obecnym onboardingu — poprawimy copy, dodamy tooltipy i przycisk „Wyślij instrukcję do developera”. To zajmie może dwa dni pracy frontendu, a rozwiąże połowę bólu bez robienia całego nowego wizarda.
[00:20:45] Piotr: To brzmi bardzo rozsądnie. Takie quick-winy damy radę wcisnąć w listopadzie.
[00:21:12] Anna: Dobrze, czyli decydujemy tak: priorytet 1 to wydajność bazy i BLIK One-Click na 25 października. Priorytet 2 to faktury zbiorcze w listopadzie. Priorytet 3 to quick-winy w onboardingu. Pełny redesign wizarda przesuwamy na Q1 przyszłego roku.
[00:21:54] Marek: Małe pytanie o te faktury zbiorcze. Czy musimy też obsłużyć KSeF w tej samej iteracji, czy robimy to jako osobny etap?
[00:22:22] Anna: Na ten moment robimy eksport zbiorczy do PDF i CSV oraz wysyłkę mailem. Temat KSeF zostawiamy jako osobny projekt po nowym roku, chyba że dział prawny powie nam inaczej. Ja to jeszcze potwierdzę na syncu z zarządem w przyszłym tygodniu.
[00:23:05] Piotr: Jest jeszcze jedna rzecz operacyjna. W weekend 26-27 października, zaraz po wdrożeniu BLIK One-Click, mamy zaplanowany on-call. Problem w tym, że Michał bierze wtedy urlop, a Kuba ma wesele w rodzinie. Zostaje tylko jeden inżynier SRE na całym dyżurze.
[00:23:54] Marek: Ja mogę wziąć rezerwowy dyżur na sobotę, ale w niedzielę nie będę miał dostępu do komputera.
[00:24:18] Anna: Piotr, to jest otwarte ryzyko przed kluczowym wdrożeniem. Musisz do przyszłego wtorku ustalić grafik zastępstw, ewentualnie dogadać się z zespołem DevOps z innego działu, żeby ktoś był pod telefonem na poziomie L2 w niedzielę.
[00:24:55] Piotr: Przyjąłem, ogarnę to do wtorku i dam znać na Slacku na kanale release-ops.
[00:25:28] Anna: A propos budżetu na Q4 i zasobów. Czy potrzebujemy dodatkowych rekrutacji? W Q3 planowaliśmy zatrudnić jeszcze jednego senior backend developera, ale proces stanął w miejscu.
[00:26:02] Piotr: Tak, mieliśmy trzech kandydatów na etapie technicznym, ale dwóch odpadło z powodu oczekiwań finansowych powyżej naszych widełek, a trzeci wybrał ofertę z innej firmy. Potrzebujemy uaktualnić widełki o jakieś 10-12 procent, inaczej przed końcem roku nikogo nie znajdziemy.
[00:26:49] Anna: Rozumiem. Przygotuj proszę krótkie uzasadnienie z danymi z rynku i stawkami tych kandydatów, przedstawię to w czwartek dyrektorowi finansowemu i HR.
[00:27:22] Kasia: Ja mam jeszcze jedną rzecz z działu marketingu. Zrobiliśmy w Q3 kampanię na LinkedIn i wygenerowała 60 leadów, z czego 8 przeszło do etapu demo. Koszt pozyskania leada wyszedł jednak za wysoko — prawie 900 złotych. W Q4 chcemy przenieść część budżetu na webinary branżowe i case study z NovaMart, jeśli zgodzą się na publikację.
[00:28:14] Tomek: Jeśli będziecie potrzebować pomocy przy slajdach albo grafice do tego case study, to dajcie znać z tygodniowym wyprzedzeniem, bo listopad będę miał dość napięty przy makietach faktur zbiorczych.
[00:28:46] Kasia: Dzięki, na pewno się odezwę.
[00:29:08] Anna: Zbliżamy się do końca czasu. Podsumujmy na szybko nasze action itemy, żeby każdy wiedział co dalej. Marek rozpisuje jutro zadania na PgBouncer, indeksy i replikę bazy. Piotr do wtorku zamyka kwestię dyżuru on-call na koniec października i wysyła mi dane do rewizji widełek płacowych. Kasia wysyła dziś prośbę do NovaMart o wymogi prawne faktur w Czechach i rozmawia z nimi o case study. Tomek przygotowuje listę quick-winów dla onboardingu do końca tygodnia. Ja biorę na siebie potwierdzenie budżetu na replikę, konsultację prawną w sprawie Czech i KSeF oraz rozmowę z CFO o widełkach.
[00:30:12] Marek: Wszystko jasne.
[00:30:20] Kasia: Potwierdzam, działam zaraz po callu.
[00:30:28] Piotr: Dla mnie też wszystko jasne.
[00:30:35] Anna: Super, dzięki wszystkim za konkretną rozmowę. Kolejny duży sync robimy w przyszły piątek o tej samej porze. Miłego dnia!
[00:30:52] Tomek: Dzięki, cześć!`;

export interface UploadAndGenerateData {
  mode: 'file' | 'paste';
  file: File | null;
  text: string;
  title: string;
  isAudio: boolean;
  asrProfile: ASRProfileId;
  adhocGlossary: AdhocGlossaryEntry[];
  generateConfig: GenerateMinutesRequest;
}

interface UploadPanelProps {
  roles: RoleProfile[];
  modelProfiles: ModelProfile[];
  backendReachable?: boolean;
  ollamaReachable: boolean;
  submitting: boolean;
  sidebarCollapsed: boolean;
  defaultAsrProfile?: ASRProfileId;
  recommendedSpeedMode?: SpeedMode;
  asrStatus?: ASRStatusResponse | null;
  onOpenSettings: () => void;
  onNotify?: (type: 'success' | 'error' | 'info', title: string, description?: string) => void;
  onSubmit: (data: UploadAndGenerateData) => void;
}

export function UploadPanel({
  roles,
  modelProfiles,
  backendReachable = true,
  ollamaReachable,
  submitting,
  sidebarCollapsed,
  defaultAsrProfile,
  recommendedSpeedMode,
  asrStatus,
  onOpenSettings,
  onNotify,
  onSubmit,
}: UploadPanelProps) {
  const resolvedDefaultAsr = defaultAsrProfile ?? getStoredAsrProfile();
  const resolvedRecommendedSpeed: SpeedMode = recommendedSpeedMode ?? 'fast';
  const [inputMode, setInputMode] = useState<'file' | 'paste'>('file');
  const [file, setFile] = useState<File | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [text, setText] = useState('');
  const [title, setTitle] = useState('');
  const [dragActive, setDragActive] = useState(false);

  const [roleId, setRoleId] = useState<string>('');
  const [modelProfile, setModelProfile] = useState<string>('fast_4gb');

  // Options popup state
  const [initialSpeedMode] = useState<SpeedMode>(() =>
    getStoredSpeedMode(resolvedRecommendedSpeed),
  );
  const initialSpeedCfg = getSpeedModeConfig(initialSpeedMode);
  const [optionsOpen, setOptionsOpen] = useState(false);
  const [outputLanguage, setOutputLanguage] = useState<OutputLanguage>('auto');
  const [asrProfile, setAsrProfile] = useState<ASRProfileId>(resolvedDefaultAsr);
  const [fastSynthesis, setFastSynthesis] = useState(initialSpeedCfg.fastSynthesis);
  const [selectiveLlmVerification, setSelectiveLlmVerification] = useState(
    initialSpeedCfg.selectiveLlmVerification,
  );
  const [enableDeepScan, setEnableDeepScan] = useState(false);
  const [enableLlmVerification, setEnableLlmVerification] = useState(
    initialSpeedCfg.enableLlmVerification,
  );
  const [strictVerification, setStrictVerification] = useState(initialSpeedCfg.strictVerification);

  useEffect(() => {
    setAsrProfile(resolvedDefaultAsr);
  }, [resolvedDefaultAsr]);

  // Apply hardware-recommended speed mode when user has not explicitly picked one
  const userTouchedSpeedRef = useRef<boolean>(hasStoredSpeedModePreference());
  useEffect(() => {
    if (!recommendedSpeedMode || userTouchedSpeedRef.current) return;
    const cfg = getSpeedModeConfig(recommendedSpeedMode);
    setFastSynthesis(cfg.fastSynthesis);
    setEnableLlmScoring(cfg.enableLlmScoring);
    setEnableLlmVerification(cfg.enableLlmVerification);
    setStrictVerification(cfg.strictVerification);
    setSelectiveLlmVerification(cfg.selectiveLlmVerification);
  }, [recommendedSpeedMode]);

  // Close Options modal on Escape key
  useEffect(() => {
    if (!optionsOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        setOptionsOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [optionsOpen]);

  // Ad-hoc glossary inside options popup
  const [showGlossary, setShowGlossary] = useState(false);
  const [adhocGlossary, setAdhocGlossary] = useState<AdhocGlossaryEntry[]>([]);

  // Collapsed Advanced section inside options popup
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [isBaseline, setIsBaseline] = useState(false);
  const [enableEmbeddings, setEnableEmbeddings] = useState(true);
  const [enableLlmScoring, setEnableLlmScoring] = useState(initialSpeedCfg.enableLlmScoring);
  const [forceReextract, setForceReextract] = useState(false);

  const fileInputRef = useRef<HTMLInputElement>(null);

  const profiles = modelProfiles.length > 0 ? modelProfiles : FALLBACK_MODEL_PROFILES;
  const effectiveRoleId = roleId || roles[0]?.id || 'preset-pm';
  const selectedIsAudio = inputMode === 'file' && isAudioFile(file);

  const selectedAsrInfo = useMemo(
    () => asrStatus?.profiles.find((p) => p.id === asrProfile) ?? null,
    [asrStatus, asrProfile],
  );
  const showMissingWhisperWarning =
    selectedIsAudio &&
    asrStatus !== null &&
    asrStatus !== undefined &&
    (!asrStatus.available || (selectedAsrInfo !== null && !selectedAsrInfo.downloaded));

  const activePreset = useMemo<SpeedMode | null>(() => {
    if (
      fastSynthesis &&
      !enableLlmScoring &&
      !enableLlmVerification &&
      !strictVerification &&
      selectiveLlmVerification
    ) {
      return 'fast';
    }
    if (
      fastSynthesis &&
      enableLlmScoring &&
      enableLlmVerification &&
      selectiveLlmVerification
    ) {
      return 'thorough';
    }
    return null;
  }, [
    fastSynthesis,
    enableLlmScoring,
    enableLlmVerification,
    strictVerification,
    selectiveLlmVerification,
  ]);

  const applySpeedMode = (mode: SpeedMode) => {
    userTouchedSpeedRef.current = true;
    try {
      localStorage.setItem(SPEED_MODE_STORAGE_KEY, mode);
    } catch {
      // ignore storage errors
    }
    const cfg = getSpeedModeConfig(mode);
    setFastSynthesis(cfg.fastSynthesis);
    setEnableLlmScoring(cfg.enableLlmScoring);
    setEnableLlmVerification(cfg.enableLlmVerification);
    if (mode === 'fast') {
      setStrictVerification(cfg.strictVerification);
    }
    setSelectiveLlmVerification(cfg.selectiveLlmVerification);
  };

  const activeOptionsCount = useMemo(() => {
    let count = 0;
    if (outputLanguage !== 'auto') count++;
    if (asrProfile !== resolvedDefaultAsr) count++;
    if (activePreset === 'thorough' && resolvedRecommendedSpeed !== 'thorough') {
      count++;
    } else if (activePreset === 'fast' && resolvedRecommendedSpeed !== 'fast') {
      count++;
    } else if (activePreset === null) {
      if (!fastSynthesis) count++;
      if (enableLlmScoring) count++;
      if (enableLlmVerification) count++;
      if (!selectiveLlmVerification) count++;
    }
    if (enableDeepScan) count++;
    if (strictVerification) count++;
    if (isBaseline) count++;
    if (!enableEmbeddings) count++;
    if (forceReextract) count++;
    const validTerms = adhocGlossary.filter((g) => g.term.trim() && g.expansion.trim()).length;
    if (validTerms > 0) count++;
    return count;
  }, [
    outputLanguage,
    asrProfile,
    resolvedDefaultAsr,
    resolvedRecommendedSpeed,
    activePreset,
    fastSynthesis,
    enableLlmScoring,
    enableLlmVerification,
    selectiveLlmVerification,
    enableDeepScan,
    strictVerification,
    isBaseline,
    enableEmbeddings,
    forceReextract,
    adhocGlossary,
  ]);

  const handleFileSelect = (picked: File | null) => {
    if (!picked) return;
    const check = validateUploadFile(picked);
    if (!check.valid) {
      setFileError(check.error ?? 'Nieprawidłowy plik.');
      onNotify?.('error', 'Nieprawidłowy plik', check.error);
      return;
    }
    setFileError(null);
    setFile(picked);
    if (!title.trim()) {
      const stripped = picked.name.replace(
        /\.(txt|vtt|srt|docx|mp3|wav|m4a|mp4|webm|ogg|flac)$/i,
        '',
      );
      setTitle(stripped);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped) {
      handleFileSelect(dropped);
    }
  };

  const addGlossaryRow = () => {
    setShowGlossary(true);
    setAdhocGlossary((prev) => [...prev, { term: '', expansion: '', notes: '' }]);
  };

  const updateGlossaryRow = (
    idx: number,
    field: keyof AdhocGlossaryEntry,
    value: string,
  ) => {
    setAdhocGlossary((prev) =>
      prev.map((row, i) => (i === idx ? { ...row, [field]: value } : row)),
    );
  };

  const removeGlossaryRow = (idx: number) => {
    setAdhocGlossary((prev) => prev.filter((_, i) => i !== idx));
  };

  const loadSampleTranscript = () => {
    setInputMode('paste');
    setText(SAMPLE_TRANSCRIPT);
    setTitle('Podsumowanie Q3 i planowanie Q4 — PayFlow');
    setAdhocGlossary([
      { term: 'PayFlow', expansion: 'Platforma płatnicza firmy (moduł BLIK One-Click)' },
      { term: 'NovaMart', expansion: 'Kluczowy klient enterprise — sieć sklepów (Polska i Czechy)' },
      { term: 'PgBouncer', expansion: 'Lekki connection pooler dla PostgreSQL' },
      { term: 'KSeF', expansion: 'Krajowy System e-Faktur' },
      { term: 'KYC', expansion: 'Know Your Customer — weryfikacja dokumentów klienta' },
    ]);
  };

  const canSubmit =
    !submitting &&
    ((inputMode === 'file' && file !== null) ||
      (inputMode === 'paste' && text.trim().length >= 20));

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!canSubmit) return;
    onSubmit({
      mode: inputMode,
      file,
      text,
      title: title.trim() || file?.name.replace(/\.[^.]+$/, '') || 'Nowe spotkanie',
      isAudio: inputMode === 'file' && isAudioFile(file),
      asrProfile,
      adhocGlossary,
      generateConfig: {
        role_profile_id: effectiveRoleId,
        model_profile: modelProfile,
        output_language: outputLanguage,
        enable_deep_scan: isBaseline ? false : enableDeepScan,
        enable_llm_verification: isBaseline ? false : enableLlmVerification,
        strict_verification: isBaseline ? false : strictVerification,
        enable_llm_scoring: enableLlmScoring,
        enable_embeddings: enableEmbeddings,
        force_reextract: forceReextract,
        fast_synthesis: isBaseline ? false : fastSynthesis,
        selective_llm_verification: isBaseline ? false : selectiveLlmVerification,
        mode: isBaseline ? 'baseline' : 'pipeline',
      },
    });
  };

  return (
    <div className={`page-shell py-9 ${sidebarCollapsed ? 'pt-14' : ''}`}>
      {/* Minimalist Editorial Header */}
      <div className="flex items-baseline justify-between gap-4 mb-6">
        <h2 className="text-2xl font-semibold tracking-tight text-[var(--ink)]">
          Nowe spotkanie
        </h2>
        <button
          type="button"
          onClick={loadSampleTranscript}
          className="text-xs font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)] underline underline-offset-4 decoration-[var(--border-strong)] hover:decoration-[var(--ink)] transition cursor-pointer"
        >
          Wczytaj przykład
        </button>
      </div>

      {/* Discreet Offline Notice (distinguishes Backend unreachable vs Ollama 11434 unreachable) */}
      {!backendReachable ? (
        <div
          className="mb-5 editorial-card border-l-2 px-4 py-3 flex items-center justify-between gap-4"
          style={{ borderLeftColor: 'var(--danger)' }}
        >
          <div className="flex items-center gap-2.5 text-xs text-[var(--ink)] min-w-0">
            <AlertTriangle className="h-4 w-4 shrink-0" style={{ color: 'var(--danger)' }} />
            <span className="truncate">
              Lokalny serwer aplikacji BriefLocal (backend) nie odpowiada. Sprawdź, czy serwer jest uruchomiony.
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="btn-editorial-secondary px-2.5 py-1 text-xs font-medium shrink-0 cursor-pointer"
          >
            Ustawienia
          </button>
        </div>
      ) : !ollamaReachable ? (
        <div className="mb-5 editorial-card border-l-2 border-l-amber-600 px-4 py-3 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5 text-xs text-[var(--ink)] min-w-0">
            <AlertTriangle className="h-4 w-4 text-amber-600 dark:text-amber-400 shrink-0" />
            <span className="truncate">
              Lokalna usługa Ollama nie odpowiada na porcie <span className="font-mono">11434</span>.
            </span>
          </div>
          <button
            type="button"
            onClick={onOpenSettings}
            className="btn-editorial-secondary px-2.5 py-1 text-xs font-medium shrink-0 cursor-pointer"
          >
            Ustawienia
          </button>
        </div>
      ) : null}

      {/* Single Opaque Matte Composer Panel */}
      <form onSubmit={handleSubmit} className="editorial-card">
        <div className="p-7 sm:p-8 space-y-6">
          {/* Meeting Title */}
          <div>
            <label
              htmlFor="meeting-title"
              className="block font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-1.5"
            >
              Tytuł spotkania
            </label>
            <input
              id="meeting-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="np. Weekly Product Sync — Wydanie Q3"
              className="editorial-input w-full px-3 py-2 text-sm"
            />
          </div>

          {/* Minimal Hairline Tabs */}
          <div>
            <div className="flex items-center gap-5 border-b border-[var(--border-subtle)] mb-4">
              <button
                type="button"
                onClick={() => setInputMode('file')}
                className={`inline-flex items-center gap-1.5 pb-2.5 text-xs font-medium border-b-2 -mb-px transition cursor-pointer ${
                  inputMode === 'file'
                    ? 'border-[var(--accent)] text-[var(--ink)] font-semibold'
                    : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                <FileUp className="h-3.5 w-3.5" />
                Wgraj plik
              </button>
              <button
                type="button"
                onClick={() => setInputMode('paste')}
                className={`inline-flex items-center gap-1.5 pb-2.5 text-xs font-medium border-b-2 -mb-px transition cursor-pointer ${
                  inputMode === 'paste'
                    ? 'border-[var(--accent)] text-[var(--ink)] font-semibold'
                    : 'border-transparent text-[var(--ink-muted)] hover:text-[var(--ink)]'
                }`}
              >
                <FileText className="h-3.5 w-3.5" />
                Wklej tekst
              </button>
            </div>

            {inputMode === 'file' ? (
              <div className="space-y-2.5">
                <div
                  role="button"
                  tabIndex={0}
                  aria-label="Wybierz lub upuść plik transkrypcji albo nagrania audio/wideo"
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragActive(true);
                  }}
                  onDragLeave={() => setDragActive(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      fileInputRef.current?.click();
                    }
                  }}
                  className="flex flex-col items-center justify-center rounded-[4px] border border-dashed px-6 py-14 min-h-[260px] text-center transition cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                  style={{
                    borderColor: dragActive
                      ? 'var(--accent)'
                      : fileError
                        ? 'var(--danger)'
                        : file
                          ? 'var(--ink)'
                          : 'var(--border-strong)',
                    backgroundColor: dragActive
                      ? 'rgba(var(--accent-rgb), 0.05)'
                      : 'var(--surface-subtle)',
                  }}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept={ACCEPTED_FILE_EXTENSIONS}
                    onChange={(e) => {
                      const picked = e.target.files?.[0] ?? null;
                      e.target.value = '';
                      handleFileSelect(picked);
                    }}
                    className="hidden"
                  />
                  {selectedIsAudio ? (
                    <FileAudio className="h-5 w-5 text-[var(--ink-secondary)] mb-3" />
                  ) : (
                    <Upload className="h-5 w-5 text-[var(--ink-secondary)] mb-3" />
                  )}
                  {file ? (
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-center gap-2 flex-wrap">
                        <p className="text-sm font-semibold text-[var(--ink)]">{file.name}</p>
                        {selectedIsAudio && (
                          <span className="rounded-[4px] border border-[var(--border-strong)] bg-[var(--surface)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--ink-secondary)]">
                            Audio · {getAsrShortLabel(asrProfile)}
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-[var(--ink-muted)]">
                        {formatFileSize(file.size)} · Kliknij lub upuść inny plik, aby zmienić
                      </p>
                    </div>
                  ) : (
                    <div className="space-y-1.5">
                      <p className="text-sm font-medium text-[var(--ink)]">
                        Upuść plik transkrypcji lub nagrania audio/wideo, albo kliknij, aby wybrać
                      </p>
                      <p className="font-mono text-[11px] text-[var(--ink-muted)]">
                        .txt · .vtt · .srt · .docx · .mp3 · .wav · .m4a · .mp4 · .webm · .ogg · .flac
                      </p>
                    </div>
                  )}
                </div>

                {fileError && (
                  <p className="text-xs font-medium" style={{ color: 'var(--danger)' }}>
                    {fileError}
                  </p>
                )}

                {showMissingWhisperWarning && (
                  <div className="rounded-[4px] border border-amber-600/40 bg-amber-500/10 px-3.5 py-2.5 flex items-center justify-between gap-3">
                    <div className="flex items-start gap-2 text-xs text-amber-900 dark:text-amber-200 min-w-0">
                      <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
                      <span>
                        {asrStatus && !asrStatus.available
                          ? 'Silnik transkrypcji Whisper (faster-whisper) nie jest dostępny na tym urządzeniu.'
                          : `Wybrany model ${getAsrShortLabel(asrProfile)} nie jest jeszcze pobrany lokalnie. Pobierz go w Ustawieniach przed transkrypcją offline.`}
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={onOpenSettings}
                      className="btn-editorial-secondary px-2.5 py-1 text-xs font-medium shrink-0 cursor-pointer"
                    >
                      Ustawienia
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <div>
                <textarea
                  rows={13}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder={`[00:00:15] Anna: Zaczynamy przegląd sprintu...\n[00:00:42] Marek: Wdrożyliśmy nową wersję API...`}
                  className="editorial-input w-full p-3.5 font-mono text-xs leading-relaxed resize-y"
                />
                <div className="mt-1.5 flex items-center justify-between text-[11px] text-[var(--ink-muted)]">
                  <span>Obsługiwane znaczniki czasu i mówcy</span>
                  <span className="font-mono">{text.trim().length} znaków</span>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Unified Bottom Control Bar */}
        <div className="px-7 sm:px-8 py-4 border-t border-[var(--border-strong)] bg-[var(--surface-subtle)] flex items-center justify-between gap-2.5 flex-wrap">
          <div className="flex items-center gap-2 flex-wrap flex-1 min-w-0">
            {/* Role Select — ONLY role names */}
            <select
              id="role-select"
              aria-label="Rola"
              value={effectiveRoleId}
              onChange={(e) => setRoleId(e.target.value)}
              className="editorial-input px-2.5 py-1.5 text-xs font-medium max-w-[200px] truncate cursor-pointer"
            >
              {roles.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.name}
                </option>
              ))}
            </select>

            {/* Model Select — ONLY clean short human labels */}
            <select
              id="model-select"
              aria-label="Model"
              value={modelProfile}
              onChange={(e) => setModelProfile(e.target.value)}
              className="editorial-input px-2.5 py-1.5 text-xs font-medium max-w-[200px] truncate cursor-pointer"
            >
              {profiles.map((p) => (
                <option key={p.id} value={p.id}>
                  {getShortModelLabel(p)}
                </option>
              ))}
            </select>

            {/* Options Popup Trigger */}
            <button
              type="button"
              onClick={() => setOptionsOpen(true)}
              className="btn-editorial-secondary inline-flex items-center gap-1.5 px-2.5 py-1.5 text-xs font-medium cursor-pointer"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-[var(--ink-secondary)]" />
              <span>Opcje</span>
              {activeOptionsCount > 0 && (
                <span
                  className="inline-flex items-center justify-center min-w-[16px] h-4 px-1 rounded-[4px] font-mono text-[10px] font-semibold"
                  style={{
                    backgroundColor: 'rgba(var(--accent-rgb), 0.14)',
                    color: 'var(--accent)',
                  }}
                >
                  {activeOptionsCount}
                </span>
              )}
            </button>
          </div>

          {/* Neutral Editorial Ink Primary CTA */}
          <button
            type="submit"
            disabled={!canSubmit}
            className="btn-editorial-primary inline-flex items-center justify-center px-5 py-1.5 text-xs font-semibold tracking-wide cursor-pointer shrink-0"
          >
            {submitting ? 'Przesyłanie...' : 'Generuj'}
          </button>
        </div>
      </form>

      {/* Crisp Sharp-Edged Options Popup Modal */}
      {optionsOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
          role="dialog"
          aria-modal="true"
          aria-label="Opcje generowania"
          onClick={() => setOptionsOpen(false)}
        >
          <div
            className="editorial-card w-full max-w-lg max-h-[85vh] flex flex-col overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            {/* Modal Header */}
            <div className="px-5 py-3.5 border-b border-[var(--border-strong)] flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[var(--ink)]">Opcje generowania</h3>
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                aria-label="Zamknij opcje"
                className="p-1 text-[var(--ink-muted)] hover:text-[var(--ink)] cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {/* Modal Body */}
            <div className="p-5 overflow-y-auto space-y-6">
              {/* 0. Speed Preset Selector */}
              <div>
                <div className="flex items-center justify-between gap-2 mb-2">
                  <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
                    Tryb szybkości
                  </p>
                  {activePreset === null && (
                    <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                      Własny
                    </span>
                  )}
                </div>
                <div
                  role="group"
                  aria-label="Tryb szybkości"
                  className="grid grid-cols-1 sm:grid-cols-2 gap-1.5"
                >
                  {(
                    [
                      {
                        id: 'fast',
                        label: 'Szybki',
                        badge: resolvedRecommendedSpeed === 'fast' ? 'zalecany' : null,
                        subtitle: 'Zalecany dla CPU / 4–8 GB VRAM',
                      },
                      {
                        id: 'thorough',
                        label: 'Dokładny',
                        badge: resolvedRecommendedSpeed === 'thorough' ? 'zalecany' : null,
                        subtitle: 'Scoring LLM i selektywna weryfikacja faktów',
                      },
                    ] as const
                  ).map((opt) => {
                    const isSelected = activePreset === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        aria-pressed={isSelected}
                        onClick={() => applySpeedMode(opt.id)}
                        className={`rounded-[4px] border px-3 py-2 text-left transition cursor-pointer ${
                          isSelected
                            ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)] border-[var(--cta-bg)]'
                            : 'bg-[var(--surface)] text-[var(--ink-secondary)] border-[var(--border-strong)] hover:bg-[var(--surface-hover)]'
                        }`}
                      >
                        <div className="flex items-baseline gap-1.5">
                          <span className="text-xs font-semibold">{opt.label}</span>
                          {opt.badge && (
                            <span
                              className={`font-mono text-[10px] ${
                                isSelected ? 'opacity-75' : 'text-[var(--ink-muted)]'
                              }`}
                            >
                              ({opt.badge})
                            </span>
                          )}
                        </div>
                        <p
                          className={`mt-0.5 text-[11px] leading-snug ${
                            isSelected ? 'opacity-80' : 'text-[var(--ink-muted)]'
                          }`}
                        >
                          {opt.subtitle}
                        </p>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* 1. Output Language */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-2">
                  Język wynikowy
                </p>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      { id: 'auto', label: 'Auto' },
                      { id: 'pl', label: 'Polski' },
                      { id: 'en', label: 'English' },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setOutputLanguage(opt.id)}
                      className={`rounded-[4px] border px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                        outputLanguage === opt.id
                          ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)] border-[var(--cta-bg)]'
                          : 'bg-[var(--surface)] text-[var(--ink-secondary)] border-[var(--border-strong)] hover:bg-[var(--surface-hover)]'
                      }`}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* 1b. Audio Transcription Model (Whisper) */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)] mb-2">
                  Model transkrypcji audio
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5">
                  {(
                    [
                      {
                        id: 'small',
                        label: 'Whisper Small · Szybki',
                        hint: '~500 MB · szybki PL/EN',
                      },
                      {
                        id: 'large-v3-turbo',
                        label: 'Whisper Turbo · Dokładny',
                        hint: '~1.6 GB · wysoka dokładność',
                      },
                    ] as const
                  ).map((opt) => (
                    <button
                      key={opt.id}
                      type="button"
                      onClick={() => setAsrProfile(opt.id)}
                      className={`rounded-[4px] border px-3 py-2 text-left transition cursor-pointer ${
                        asrProfile === opt.id
                          ? 'bg-[var(--cta-bg)] text-[var(--cta-fg)] border-[var(--cta-bg)]'
                          : 'bg-[var(--surface)] text-[var(--ink-secondary)] border-[var(--border-strong)] hover:bg-[var(--surface-hover)]'
                      }`}
                    >
                      <p className="text-xs font-medium">{opt.label}</p>
                      <p
                        className={`mt-0.5 font-mono text-[10px] ${
                          asrProfile === opt.id ? 'opacity-80' : 'text-[var(--ink-muted)]'
                        }`}
                      >
                        {opt.hint}
                      </p>
                    </button>
                  ))}
                </div>
                <p className="mt-1.5 text-[11px] text-[var(--ink-muted)]">
                  Stosowany lokalnie dla plików audio/wideo przed ekstrakcją faktów.
                </p>
              </div>

              {/* 2. Analysis Mode */}
              <div className="space-y-2.5 pt-4 border-t border-[var(--border-subtle)]">
                <p className="font-mono text-[10px] font-semibold uppercase tracking-widest text-[var(--ink-muted)]">
                  Tryb analizy
                </p>
                <OptionCheckbox
                  title="Głębokie wyszukiwanie pod rolę"
                  description="Dodatkowe przeszukanie fragmentów pod kątem wątków kluczowych dla wybranej roli."
                  checked={enableDeepScan}
                  disabled={isBaseline}
                  onChange={setEnableDeepScan}
                />
                <OptionCheckbox
                  title="Weryfikacja faktów"
                  description="Sprawdza zgodność każdego punktu z cytowanymi wypowiedziami."
                  checked={enableLlmVerification}
                  disabled={isBaseline}
                  onChange={(v) => {
                    setEnableLlmVerification(v);
                    if (!v) setStrictVerification(false);
                  }}
                />
                <OptionCheckbox
                  title="Odrzucaj niepotwierdzone punkty"
                  description="Automatycznie usuwa punkty bez pokrycia w transkrypcji."
                  checked={strictVerification}
                  disabled={isBaseline || !enableLlmVerification}
                  onChange={setStrictVerification}
                />
              </div>

              {/* 3. Ad-hoc Meeting Glossary (collapsible) */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <div className="flex items-center justify-between">
                  <button
                    type="button"
                    onClick={() => setShowGlossary((v) => !v)}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink)] cursor-pointer"
                  >
                    <span>Słowniczek spotkania</span>
                    {adhocGlossary.length > 0 && (
                      <span className="font-mono text-[10px] text-[var(--ink-muted)]">
                        ({adhocGlossary.length})
                      </span>
                    )}
                    {showGlossary ? (
                      <ChevronUp className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                    ) : (
                      <ChevronDown className="h-3.5 w-3.5 text-[var(--ink-muted)]" />
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={addGlossaryRow}
                    className="btn-editorial-secondary inline-flex items-center gap-1 px-2 py-1 text-[11px] font-medium cursor-pointer"
                  >
                    <Plus className="h-3 w-3" />
                    Dodaj termin
                  </button>
                </div>

                {showGlossary && (
                  <div className="mt-3 space-y-2">
                    {adhocGlossary.length === 0 ? (
                      <p className="text-xs text-[var(--ink-muted)]">
                        Brak terminów spotkania — używany będzie słowniczek globalny.
                      </p>
                    ) : (
                      adhocGlossary.map((row, idx) => (
                        <div key={idx} className="grid grid-cols-12 gap-1.5 items-center">
                          <input
                            type="text"
                            value={row.term}
                            onChange={(e) => updateGlossaryRow(idx, 'term', e.target.value)}
                            placeholder="Termin"
                            className="editorial-input col-span-4 px-2 py-1 text-xs"
                          />
                          <input
                            type="text"
                            value={row.expansion}
                            onChange={(e) => updateGlossaryRow(idx, 'expansion', e.target.value)}
                            placeholder="Znaczenie / kontekst"
                            className="editorial-input col-span-7 px-2 py-1 text-xs"
                          />
                          <button
                            type="button"
                            onClick={() => removeGlossaryRow(idx)}
                            aria-label="Usuń termin"
                            className="col-span-1 flex items-center justify-center p-1 text-[var(--ink-muted)] hover:text-[var(--danger)] cursor-pointer"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      ))
                    )}
                  </div>
                )}
              </div>

              {/* 4. Collapsed Advanced Section */}
              <div className="pt-4 border-t border-[var(--border-subtle)]">
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="inline-flex items-center gap-1.5 text-xs font-semibold text-[var(--ink-secondary)] hover:text-[var(--ink)] cursor-pointer"
                >
                  <span>Zaawansowane</span>
                  {showAdvanced ? (
                    <ChevronUp className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronDown className="h-3.5 w-3.5" />
                  )}
                </button>

                {showAdvanced && (
                  <div className="mt-3 space-y-2.5 rounded-[4px] border border-[var(--border-subtle)] bg-[var(--surface-subtle)] p-3">
                    <OptionCheckbox
                      title="Tryb Baseline (1 prompt)"
                      description="Pojedyncze zapytanie bez podziału na etapy — do porównań."
                      checked={isBaseline}
                      onChange={setIsBaseline}
                    />
                    <OptionCheckbox
                      title="Embeddingi semantyczne"
                      description="Dopasowanie semantyczne fragmentów do profilu roli."
                      checked={enableEmbeddings}
                      disabled={isBaseline}
                      onChange={setEnableEmbeddings}
                    />
                    <OptionCheckbox
                      title="Szybka synteza (1 wywołanie LLM)"
                      description="Składa sekcje deterministycznie z faktów i generuje krótkie podsumowanie przez LLM."
                      checked={fastSynthesis}
                      disabled={isBaseline}
                      onChange={setFastSynthesis}
                    />
                    <OptionCheckbox
                      title="Selektywna weryfikacja LLM"
                      description="Uruchamia weryfikację LLM tylko dla punktów niepewnych heurystycznie."
                      checked={selectiveLlmVerification}
                      disabled={isBaseline || !enableLlmVerification}
                      onChange={setSelectiveLlmVerification}
                    />
                    <OptionCheckbox
                      title="Scoring LLM"
                      description="Ocena istotności faktów względem roli za pomocą modelu."
                      checked={enableLlmScoring}
                      disabled={isBaseline}
                      onChange={setEnableLlmScoring}
                    />
                    <OptionCheckbox
                      title="Pomiń cache ekstrakcji"
                      description="Wymusza ponowne przetworzenie całej transkrypcji."
                      checked={forceReextract}
                      disabled={isBaseline}
                      onChange={setForceReextract}
                    />
                  </div>
                )}
              </div>
            </div>

            {/* Modal Footer */}
            <div className="px-5 py-3 border-t border-[var(--border-strong)] bg-[var(--surface-subtle)] flex justify-end">
              <button
                type="button"
                onClick={() => setOptionsOpen(false)}
                className="btn-editorial-primary px-4 py-1.5 text-xs font-semibold cursor-pointer"
              >
                Gotowe
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

interface OptionCheckboxProps {
  title: string;
  description: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (value: boolean) => void;
}

function OptionCheckbox({
  title,
  description,
  checked,
  disabled,
  onChange,
}: OptionCheckboxProps) {
  return (
    <label
      className={`flex items-start gap-2.5 ${
        disabled ? 'opacity-45 cursor-not-allowed' : 'cursor-pointer'
      }`}
    >
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => !disabled && onChange(e.target.checked)}
        className="mt-0.5 h-3.5 w-3.5 rounded-[1px] cursor-pointer"
        style={{ accentColor: 'var(--accent)' }}
      />
      <div className="min-w-0">
        <p className="text-xs font-medium text-[var(--ink)]">{title}</p>
        <p className="text-[11px] text-[var(--ink-muted)] leading-snug">{description}</p>
      </div>
    </label>
  );
}
