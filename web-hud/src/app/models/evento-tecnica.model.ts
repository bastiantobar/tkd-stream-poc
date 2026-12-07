export type Competidor = 'CHUNG' | 'HONG';

export interface EventoTecnica {
  timestampVideo: number;
  competidor: Competidor;
  tecnica: string;
  puntos: number;
  explicacion: string;
}

export interface EventoHistorial extends EventoTecnica {
  id: number;
  recibidoEn: string;
  origen: 'LIVE/TEST' | 'SYNC VOD';
}

export interface SesionVideo {
  url: string;
  videoId: string;
  startSeconds: number;
  revision?: number;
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
