export type FactType =
  | 'decision'
  | 'action_item'
  | 'risk'
  | 'open_question'
  | 'metric'
  | 'discussion_point';

export type VerificationStatus =
  | 'supported'
  | 'partial'
  | 'unsupported'
  | 'unverified';

export type SourceFormat = 'txt' | 'vtt' | 'srt' | 'docx' | 'paste' | 'audio';
export type DetectedLanguage = 'pl' | 'en' | 'mixed';
export type OutputLanguage = 'auto' | 'pl' | 'en';
export type DetailLevel = 'low' | 'medium' | 'high';
export type InclusionReason = 'global_quota' | 'role_quota' | 'both' | 'manual';
export type GenerationMode = 'pipeline' | 'baseline';
export type SpeedMode = 'fast' | 'thorough';

export interface HealthResponse {
  status: string;
  ollama_reachable: boolean;
  installed_models: string[];
  default_model: string;
  embedding_model: string;
}

export interface ModelProfile {
  id: string;
  label: string;
  model_name: string;
  description: string;
  vram_hint: string;
  num_ctx?: number;
}

export interface ModelsConfigResponse {
  profiles: ModelProfile[];
  installed_models: string[];
  embedding_model: string;
}

export interface Utterance {
  utterance_code: string;
  seq_index: number;
  speaker: string;
  start_sec: number | null;
  end_sec: number | null;
  start_char: number;
  end_char: number;
  text: string;
}

export interface SourceSpan {
  utterance_code: string;
  speaker: string;
  start_sec: number | null;
  end_sec: number | null;
  start_char: number;
  end_char: number;
  quote: string;
}

export interface BulletItem {
  id: string;
  text: string;
  fact_type: FactType;
  topic_tags: string[];
  utterance_codes: string[];
  source_spans: SourceSpan[];
  global_importance: number;
  role_relevance: number;
  inclusion_reason: InclusionReason;
  verification_status: VerificationStatus;
  verification_note: string | null;
  is_deep_scan: boolean;
}

export interface ActionItem extends BulletItem {
  owner: string | null;
  task: string;
  deadline: string | null;
}

export interface MinutesDocument {
  meeting_title: string;
  role_name: string;
  output_language: 'pl' | 'en';
  executive_summary: string;
  for_you: BulletItem[];
  decisions: BulletItem[];
  action_items: ActionItem[];
  risks_and_questions: BulletItem[];
  other_topics: BulletItem[];
}

export interface RoleProfile {
  id: string;
  name: string;
  is_preset: boolean;
  focus_topics: string[];
  deprioritize: string[];
  always_include: FactType[];
  detail_level: DetailLevel;
  max_bullets: number;
  updated_at: string | null;
}

export interface RoleProfilePayload {
  name: string;
  focus_topics: string[];
  deprioritize: string[];
  always_include: FactType[];
  detail_level: DetailLevel;
  max_bullets: number;
}

export interface GlossaryTerm {
  id: string;
  term: string;
  expansion: string;
  category: string;
  notes: string;
}

export interface GlossaryTermPayload {
  term: string;
  expansion: string;
  category: string;
  notes: string;
}

export interface AdhocGlossaryEntry {
  term: string;
  expansion: string;
  notes?: string;
}

export interface PipelineConfig {
  model_profile: string;
  model_name?: string | null;
  output_language: OutputLanguage;
  enable_deep_scan: boolean;
  enable_llm_verification: boolean;
  strict_verification: boolean;
  enable_llm_scoring: boolean;
  enable_embeddings: boolean;
  force_reextract: boolean;
  fast_synthesis?: boolean;
  selective_llm_verification?: boolean;
  mode: GenerationMode;
}

export interface GenerateMinutesRequest extends PipelineConfig {
  role_profile_id: string;
  fast_synthesis?: boolean;
  selective_llm_verification?: boolean;
}

export interface GenerateJobResponse {
  job_id: string;
}

export interface CancelJobResponse {
  job_id: string;
  status: string;
}

export interface ProgressEvent {
  stage: string;
  message: string;
  current: number;
  total: number;
  percent: number;
  status: 'running' | 'completed' | 'failed' | 'cancelled';
  run_id?: string | null;
  meeting_id?: string | null;
  error?: string | null;
}

export type ASRProfileId = 'small' | 'large-v3-turbo';

export interface ASRProfileInfo {
  id: ASRProfileId;
  label: string;
  model_name: string;
  size_hint: string;
  downloaded: boolean;
  description?: string;
}

export interface ASRStatusResponse {
  available: boolean;
  active_device: string;
  default_profile: ASRProfileId;
  cache_dir: string;
  profiles: ASRProfileInfo[];
  downloading_profile: ASRProfileId | null;
  download_error: string | null;
}

export interface ASRDownloadResponse {
  status: string;
  profile: ASRProfileId;
  downloaded: boolean;
}

export type HardwareTier = 'cpu_igpu' | 'gpu_4gb' | 'gpu_6_8gb' | 'gpu_12gb_plus';
export type HardwareOverride = 'auto' | HardwareTier;

export interface DetectedHardware {
  tier: HardwareTier;
  gpu_name: string | null;
  gpu_vendor: string | null;
  is_integrated: boolean;
  is_apple_silicon: boolean;
  vram_total_mb: number | null;
  vram_free_mb: number | null;
  ram_total_gb: number;
  cpu_cores: number;
}

export interface HardwareTuning {
  tier: HardwareTier;
  label: string;
  chat_num_ctx: number;
  chunk_target_tokens: number;
  embed_num_gpu: number | null;
  chat_num_thread: number | null;
  recommended_model_profile: string;
  recommended_speed_mode: SpeedMode;
  recommended_asr_profile: ASRProfileId;
}

export interface HardwareStatusResponse {
  detected: DetectedHardware;
  override: HardwareOverride;
  effective_tier: HardwareTier;
  tuning: HardwareTuning;
}

export interface MinutesRunSummary {
  id: string;
  meeting_id?: string;
  role_profile_id: string;
  role_name: string;
  model_name?: string | null;
  mode?: GenerationMode;
  has_edits?: boolean;
  created_at: string;
  updated_at?: string | null;
}

export interface RunMetrics {
  total_seconds?: number;
  stage_timings?: Record<string, number>;
  llm_calls?: number;
  chunks_count?: number;
  facts_extracted?: number;
  facts_after_dedup?: number;
  deep_scan_facts?: number;
  cache_hit?: boolean;
  verified_supported?: number;
  verified_partial?: number;
  verified_unsupported?: number;
  removed_strict?: number;
  [key: string]: unknown;
}

export interface MinutesRunDetail {
  id: string;
  meeting_id: string;
  role_profile_id: string;
  role_name: string;
  config: PipelineConfig;
  generated_minutes: MinutesDocument;
  edited_minutes: MinutesDocument | null;
  metrics: RunMetrics;
  created_at: string;
  updated_at: string | null;
}

export interface MeetingSummary {
  id: string;
  title: string;
  source_filename: string | null;
  source_format: SourceFormat;
  detected_language: DetectedLanguage;
  utterance_count?: number;
  run_count?: number;
  extraction_model?: string | null;
  created_at: string;
  runs?: MinutesRunSummary[];
}

export interface MeetingDetail {
  id: string;
  title: string;
  source_filename: string | null;
  source_format: SourceFormat;
  detected_language: DetectedLanguage;
  canonical_text: string;
  utterances: Utterance[];
  adhoc_glossary: AdhocGlossaryEntry[] | Record<string, string>;
  extraction_model?: string | null;
  created_at: string;
  runs: MinutesRunSummary[];
}

export interface RoleComparisonResponse {
  run_a: MinutesRunDetail;
  run_b: MinutesRunDetail;
  shared_utterance_codes: string[];
  only_a_bullets: BulletItem[];
  only_b_bullets: BulletItem[];
}
