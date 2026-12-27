export type Competidor = 'CHUNG' | 'HONG';
export type ScoreboardProfile = 'AUTO' | 'WT_VERTICAL' | 'HORIZONTAL_CHILE' | 'POSE_ONLY';
export type ActionClassLabel =
  | 'DIRECT_BODY'
  | 'DIRECT_HEAD'
  | 'SPIN_BODY'
  | 'SPIN_HEAD'
  | 'COMBO'
  | 'PUNCH';

export interface EventoTecnica {
  timestampVideo: number;
  competidor: Competidor;
  tecnica: string;
  puntos: number;
  explicacion: string;
  marcadorChung?: number;
  marcadorHong?: number;
}

export interface EventoHistorial extends EventoTecnica {
  id: number;
  recibidoEn: string;
  origen: 'LIVE/TEST' | 'SYNC VOD';
  corregido?: boolean;
}

export interface FeedbackEntry {
  id?: number;
  timestamp?: string;
  videoId: string;
  timestampVideo: number;
  competidor: Competidor;
  tecnicaOriginal: string;
  tecnicaCorregida: string;
  actionLabel: ActionClassLabel | 'GAMJEOM';
  puntos?: number;
  marcadorChungReal?: number;
  marcadorHongReal?: number;
  triggerRetrain?: boolean;
}

export interface SesionVideo {
  url: string;
  videoId: string;
  startSeconds: number;
  revision?: number;
  scoreboardProfile?: ScoreboardProfile;
  forceReanalyze?: boolean;
}

export interface WorkerStatus {
  status: 'IDLE' | 'LOCAL' | 'STARTING_GPU' | 'ANALYZING' | 'CACHED' | 'DONE' | 'ERROR' | string;
  message: string;
  videoId: string;
  revision: number;
}

export interface CloudVideoItem {
  videoId: string;
  filename: string;
  sizeBytes: number;
  updatedAt: number;
  streamUrl: string;
  volumeUrl: string;
}

export interface SystemLogEntry {
  id: number;
  timestamp: string;
  layer: 'HUD' | 'BROKER' | 'WORKER' | 'AI' | 'STORAGE' | 'CACHE' | 'SSE' | string;
  level: 'INFO' | 'OK' | 'WARN' | 'ERROR' | string;
  message: string;
  detail?: string;
}

export interface BrokerTelemetry {
  status: string;
  engine: string;
  uptimeSeconds: number;
  cloudWorkerConfigured: boolean;
  activeSseClients: number;
  activeLogClients?: number;
  replayBufferSize: number;
  totalEventsIngested: number;
  cachedVideos: Record<string, number>;
  cachedVideoProfiles?: Record<string, string>;
  cacheTtlMinutes?: number;
  currentSession: SesionVideo | null;
  workerStatus: WorkerStatus | null;
}

export interface StorageHealth {
  status: string;
  storage: string;
}

export interface DatasetClipItem {
  clipId: string;
  npzUrl: string;
  thumbUrl: string | null;
  sizeBytes: number;
  savedLabel?: ActionClassLabel | null;
}

export interface DatasetModelMeta {
  trainedAt: string;
  valAcc: number;
  labeledClips: number;
  totalClips: number;
  modelSizeBytes: number;
}

export interface AutoLearnState {
  enabled: boolean;
  pendingHuman: number;
  pendingAuto: number;
  humanThreshold: number;
  autoThreshold: number;
  autoTrainRuns: number;
}

export interface DatasetResponse {
  count: number;
  labeledCount?: number;
  modelMeta?: DatasetModelMeta | null;
  autoLearn?: AutoLearnState | null;
  clips: DatasetClipItem[];
}

export interface SupabaseDatasetStats {
  id: number;
  total_clips: number;
  labeled_clips: number;
  skipped_clips: number;
  unlabeled_clips: number;
  class_counts: Record<string, number>;
  updated_at: string;
}

export interface SupabaseModelRun {
  id: number;
  trained_at: string;
  val_acc: number;
  human_clips: number;
  auto_clips: number;
  total_clips: number;
  model_size_bytes: number;
  sha256: string;
  source: string;
  epochs: number;
}

export interface SupabaseAiSummary {
  online: boolean;
  stats: SupabaseDatasetStats | null;
  runs: SupabaseModelRun[];
}

export interface YtPlayerInstance {
  loadVideoById(videoId: string | { videoId: string; startSeconds?: number }): void;
  getCurrentTime(): number;
  getPlayerState(): number;
  destroy(): void;
}

export interface YtNamespace {
  Player: new (
    elementId: string | HTMLElement,
    options: {
      videoId: string;
      width?: string | number;
      height?: string | number;
      playerVars?: Record<string, number | string>;
      events?: {
        onReady?: (event: { target: YtPlayerInstance }) => void;
        onStateChange?: (event: { data: number }) => void;
      };
    }
  ) => YtPlayerInstance;
}

declare global {
  interface Window {
    YT?: YtNamespace;
    onYouTubeIframeAPIReady?: () => void;
  }
}
