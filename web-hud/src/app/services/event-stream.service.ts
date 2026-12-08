import { Injectable, NgZone, inject } from '@angular/core';
import { HttpClient, HttpEvent } from '@angular/common/http';
import { BehaviorSubject, Observable, Subject } from 'rxjs';
import { environment } from '../../environments/environment';
import {
  CloudVideoItem,
  EventoTecnica,
  SesionVideo,
  WorkerStatus,
} from '../models/evento-tecnica.model';

export type SseConnectionState = 'connecting' | 'connected' | 'error';

@Injectable({
  providedIn: 'root',
})
export class EventStreamService {
  private readonly http = inject(HttpClient);
  private readonly ngZone = inject(NgZone);

  private readonly brokerBaseUrl = `${environment.apiUrl.replace(/\/+$/, '')}/api/eventos`;
  private readonly videoApiBaseUrl = environment.videoApiUrl.replace(/\/+$/, '');
  private eventSource: EventSource | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  private readonly eventosSubject = new Subject<EventoTecnica>();
  private readonly statusSubject = new BehaviorSubject<SseConnectionState>('connecting');
  private readonly workerStatusSubject = new BehaviorSubject<WorkerStatus | null>(null);

  readonly eventos$: Observable<EventoTecnica> = this.eventosSubject.asObservable();
  readonly status$: Observable<SseConnectionState> = this.statusSubject.asObservable();
  readonly workerStatus$: Observable<WorkerStatus | null> = this.workerStatusSubject.asObservable();

  connect(): void {
    this.disconnect();
    this.statusSubject.next('connecting');

    const source = new EventSource(`${this.brokerBaseUrl}/stream`);
    this.eventSource = source;

    source.onopen = () => {
      this.ngZone.run(() => {
        this.statusSubject.next('connected');
      });
    };

    source.addEventListener('connected', () => {
      this.ngZone.run(() => {
        this.statusSubject.next('connected');
      });
    });

    source.addEventListener('tecnica', (event: MessageEvent<string>) => {
      this.ngZone.run(() => {
        try {
          const parsed = JSON.parse(event.data) as EventoTecnica;
          this.eventosSubject.next(parsed);
        } catch (err) {
          console.error('[SSE] Error parseando evento tecnica:', err);
        }
      });
    });

    source.addEventListener('worker_status', (event: MessageEvent<string>) => {
      this.ngZone.run(() => {
        try {
          const parsed = JSON.parse(event.data) as WorkerStatus;
          this.workerStatusSubject.next(parsed);
        } catch (err) {
          console.error('[SSE] Error parseando worker_status:', err);
        }
      });
    });

    source.onerror = () => {
      this.ngZone.run(() => {
        this.statusSubject.next('error');
        if (source.readyState === EventSource.CLOSED) {
          this.scheduleReconnect();
        }
      });
    };
  }

  disconnect(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
  }

  triggerTestEvent(timestampVideo = 0): Observable<EventoTecnica> {
    return this.http.post<EventoTecnica>(
      `${this.brokerBaseUrl}/test?timestampVideo=${encodeURIComponent(timestampVideo)}`,
      {}
    );
  }

  syncSession(url: string, videoId: string, startSeconds: number): Observable<SesionVideo> {
    return this.http.post<SesionVideo>(`${this.brokerBaseUrl}/sesion`, {
      url,
      videoId,
      startSeconds,
    });
  }

  getCachedEvents(videoId: string): Observable<EventoTecnica[]> {
    return this.http.get<EventoTecnica[]>(
      `${this.brokerBaseUrl}/cache/${encodeURIComponent(videoId)}`
    );
  }

  clearCachedEvents(videoId: string): Observable<{ cleared: boolean; videoId: string }> {
    return this.http.delete<{ cleared: boolean; videoId: string }>(
      `${this.brokerBaseUrl}/cache/${encodeURIComponent(videoId)}`
    );
  }

  listCloudVideos(): Observable<CloudVideoItem[]> {
    return this.http.get<CloudVideoItem[]>(`${this.videoApiBaseUrl}/videos`);
  }

  uploadCloudVideo(file: File): Observable<HttpEvent<CloudVideoItem>> {
    const formData = new FormData();
    formData.append('file', file, file.name);
    return this.http.post<CloudVideoItem>(`${this.videoApiBaseUrl}/videos/upload`, formData, {
      reportProgress: true,
      observe: 'events',
    });
  }

  async uploadCloudVideoChunked(
    file: File,
    onProgress: (percent: number, uploadedBytes: number, totalBytes: number) => void
  ): Promise<CloudVideoItem> {
    const chunkSize = 4 * 1024 * 1024; // 4 MB por petición (evita timeouts del proxy cloud)
    const initResp = await fetch(`${this.videoApiBaseUrl}/videos/upload/init`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, totalSize: file.size }),
    });
    if (!initResp.ok) {
      const errBody = await initResp.json().catch(() => null);
      throw new Error(errBody?.detail || `Error iniciando subida (HTTP ${initResp.status})`);
    }
    const { uploadId } = (await initResp.json()) as { uploadId: string };

    let offset = 0;
    while (offset < file.size) {
      const end = Math.min(offset + chunkSize, file.size);
      const blob = file.slice(offset, end);

      let attempt = 0;
      let chunkOk = false;
      let lastErr = '';
      while (attempt < 3 && !chunkOk) {
        attempt++;
        try {
          const res = await fetch(
            `${this.videoApiBaseUrl}/videos/upload/chunk/${encodeURIComponent(uploadId)}?offset=${offset}`,
            {
              method: 'POST',
              headers: { 'Content-Type': 'application/octet-stream' },
              body: blob,
            }
          );
          if (res.ok) {
            chunkOk = true;
          } else {
            const errBody = await res.json().catch(() => null);
            lastErr = errBody?.detail || `HTTP ${res.status}`;
          }
        } catch (err) {
          lastErr = err instanceof Error ? err.message : 'Error de red';
        }
        if (!chunkOk && attempt < 3) {
          await new Promise((r) => setTimeout(r, 1000 * attempt));
        }
      }

      if (!chunkOk) {
        throw new Error(`Fallo subiendo bloque en ${Math.round((offset / file.size) * 100)}%: ${lastErr}`);
      }

      offset = end;
      const pct = Math.min(99, Math.round((offset / file.size) * 100));
      onProgress(pct, offset, file.size);
    }

    const doneResp = await fetch(
      `${this.videoApiBaseUrl}/videos/upload/complete/${encodeURIComponent(uploadId)}`,
      { method: 'POST' }
    );
    if (!doneResp.ok) {
      const errBody = await doneResp.json().catch(() => null);
      throw new Error(errBody?.detail || `Error finalizando subida (HTTP ${doneResp.status})`);
    }
    onProgress(100, file.size, file.size);
    return (await doneResp.json()) as CloudVideoItem;
  }

  deleteCloudVideo(videoId: string): Observable<{ deleted: boolean; videoId: string }> {
    return this.http.delete<{ deleted: boolean; videoId: string }>(
      `${this.videoApiBaseUrl}/videos/${encodeURIComponent(videoId)}`
    );
  }

  private scheduleReconnect(): void {
    if (this.reconnectTimer !== null) {
      return;
    }
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, 3000);
  }
}
