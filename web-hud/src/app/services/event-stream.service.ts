import { Injectable, NgZone, inject } from '@angular/core';
import { HttpClient, HttpEvent, HttpHeaders } from '@angular/common/http';
import { BehaviorSubject, Observable, Subject, catchError, forkJoin, map, of } from 'rxjs';
import { environment } from '../../environments/environment';
import {
  ActionClassLabel,
  BrokerTelemetry,
  CloudVideoItem,
  DatasetResponse,
  EventoTecnica,
  FeedbackEntry,
  ScoreboardProfile,
  SesionVideo,
  StorageHealth,
  SupabaseAiSummary,
  SupabaseDatasetStats,
  SupabaseModelRun,
  SystemLogEntry,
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
  private reconnectAttempts = 0;
  private hadConnectedOnce = false;
  private disconnectedSinceLastOpen = false;
  private includeLogsStream = false;

  private readonly eventosSubject = new Subject<EventoTecnica>();
  private readonly statusSubject = new BehaviorSubject<SseConnectionState>('connecting');
  private readonly workerStatusSubject = new BehaviorSubject<WorkerStatus | null>(null);
  private readonly reconnectedSubject = new Subject<void>();
  private readonly sysLogSubject = new Subject<SystemLogEntry>();
  private localLogSeq = 1_000_000;

  readonly eventos$: Observable<EventoTecnica> = this.eventosSubject.asObservable();
  readonly status$: Observable<SseConnectionState> = this.statusSubject.asObservable();
  readonly workerStatus$: Observable<WorkerStatus | null> = this.workerStatusSubject.asObservable();
  readonly reconnected$: Observable<void> = this.reconnectedSubject.asObservable();
  readonly sysLog$: Observable<SystemLogEntry> = this.sysLogSubject.asObservable();

  connect(options?: { includeLogs?: boolean }): void {
    if (options && typeof options.includeLogs === 'boolean') {
      this.includeLogsStream = options.includeLogs;
    }
    this.clearReconnectTimer();
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
    this.statusSubject.next('connecting');

    const streamUrl = this.includeLogsStream
      ? `${this.brokerBaseUrl}/stream?includeLogs=true`
      : `${this.brokerBaseUrl}/stream`;
    const source = new EventSource(streamUrl);
    this.eventSource = source;

    const markConnected = () => {
      const wasReconnect = this.hadConnectedOnce && this.disconnectedSinceLastOpen;
      this.hadConnectedOnce = true;
      this.disconnectedSinceLastOpen = false;
      this.reconnectAttempts = 0;
      this.statusSubject.next('connected');
      if (wasReconnect) {
        this.reconnectedSubject.next();
      }
    };

    source.onopen = () => {
      this.ngZone.run(markConnected);
    };

    source.addEventListener('connected', () => {
      this.ngZone.run(markConnected);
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

    if (this.includeLogsStream) {
      source.addEventListener('sys_log', (event: MessageEvent<string>) => {
        this.ngZone.run(() => {
          try {
            const parsed = JSON.parse(event.data) as SystemLogEntry;
            this.sysLogSubject.next(parsed);
          } catch (err) {
            console.error('[SSE] Error parseando sys_log:', err);
          }
        });
      });
    }

    source.onerror = () => {
      this.ngZone.run(() => {
        this.disconnectedSinceLastOpen = true;
        this.statusSubject.next('error');
        this.emitLocalLog('SSE', 'WARN', 'Conexión SSE interrumpida; reintentando con backoff exponencial');
        if (source.readyState === EventSource.CLOSED) {
          this.scheduleReconnectWithBackoff();
        }
      });
    };
  }

  disconnect(): void {
    this.clearReconnectTimer();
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

  syncSession(
    url: string,
    videoId: string,
    startSeconds: number,
    scoreboardProfile: ScoreboardProfile = 'AUTO',
    forceReanalyze = false
  ): Observable<SesionVideo> {
    return this.http.post<SesionVideo>(`${this.brokerBaseUrl}/sesion`, {
      url,
      videoId,
      startSeconds,
      scoreboardProfile,
      ...(forceReanalyze ? { forceReanalyze: true } : {}),
    });
  }

  getCachedEvents(videoId: string, sinceSeconds = 0): Observable<EventoTecnica[]> {
    const sinceQuery = sinceSeconds > 0 ? `?since=${encodeURIComponent(Math.max(0, sinceSeconds).toFixed(2))}` : '';
    return this.http.get<EventoTecnica[]>(
      `${this.brokerBaseUrl}/cache/${encodeURIComponent(videoId)}${sinceQuery}`
    );
  }

  clearCachedEvents(videoId: string): Observable<{ cleared: boolean; videoId: string }> {
    return this.http.delete<{ cleared: boolean; videoId: string }>(
      `${this.brokerBaseUrl}/cache/${encodeURIComponent(videoId)}`,
      { headers: this.buildAdminHeaders() }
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
    onProgress: (percent: number, uploadedBytes: number, totalBytes: number) => void,
    signal?: AbortSignal
  ): Promise<CloudVideoItem> {
    const chunkSize = 4 * 1024 * 1024; // 4 MB por bloque
    const concurrency = 3; // 3 bloques en paralelo (~2-3x más rápido con os.pwrite en Modal)

    const initResp = await fetch(`${this.videoApiBaseUrl}/videos/upload/init`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ filename: file.name, totalSize: file.size }),
      signal,
    });
    if (!initResp.ok) {
      const errBody = await initResp.json().catch(() => null);
      throw new Error(errBody?.detail || `Error iniciando subida (HTTP ${initResp.status})`);
    }
    const { uploadId } = (await initResp.json()) as { uploadId: string };

    const chunks: Array<{ offset: number; end: number }> = [];
    for (let offset = 0; offset < file.size; offset += chunkSize) {
      chunks.push({ offset, end: Math.min(offset + chunkSize, file.size) });
    }

    let nextIdx = 0;
    let uploadedBytes = 0;

    const uploadWorker = async (): Promise<void> => {
      while (true) {
        if (signal?.aborted) {
          throw new DOMException('Subida cancelada por el usuario', 'AbortError');
        }
        const currentIdx = nextIdx++;
        if (currentIdx >= chunks.length) {
          return;
        }
        const { offset, end } = chunks[currentIdx];
        const blob = file.slice(offset, end);

        let attempt = 0;
        let chunkOk = false;
        let lastErr = '';
        while (attempt < 3 && !chunkOk) {
          if (signal?.aborted) {
            throw new DOMException('Subida cancelada por el usuario', 'AbortError');
          }
          attempt++;
          try {
            const res = await fetch(
              `${this.videoApiBaseUrl}/videos/upload/chunk/${encodeURIComponent(uploadId)}?offset=${offset}`,
              {
                method: 'POST',
                headers: { 'Content-Type': 'application/octet-stream' },
                body: blob,
                signal,
              }
            );
            if (res.ok) {
              chunkOk = true;
            } else {
              const errBody = await res.json().catch(() => null);
              lastErr = errBody?.detail || `HTTP ${res.status}`;
            }
          } catch (err) {
            if (err instanceof DOMException && err.name === 'AbortError') {
              throw err;
            }
            lastErr = err instanceof Error ? err.message : 'Error de red';
          }
          if (!chunkOk && attempt < 3) {
            await new Promise((r) => setTimeout(r, 1000 * attempt));
          }
        }

        if (!chunkOk) {
          throw new Error(
            `Fallo subiendo bloque ${currentIdx + 1}/${chunks.length}: ${lastErr}`
          );
        }

        uploadedBytes += end - offset;
        const pct = Math.min(99, Math.round((uploadedBytes / file.size) * 100));
        onProgress(pct, uploadedBytes, file.size);
      }
    };

    const workers = Array.from({ length: Math.min(concurrency, chunks.length) }, () =>
      uploadWorker()
    );
    await Promise.all(workers);

    const doneResp = await fetch(
      `${this.videoApiBaseUrl}/videos/upload/complete/${encodeURIComponent(uploadId)}`,
      { method: 'POST', signal }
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
      `${this.videoApiBaseUrl}/videos/${encodeURIComponent(videoId)}`,
      { headers: this.buildAdminHeaders() }
    );
  }

  saveDatasetLabel(
    clipId: string,
    label: ActionClassLabel
  ): Observable<{ saved: boolean; clipId: string; label: string; labeledCount: number }> {
    return this.http.post<{ saved: boolean; clipId: string; label: string; labeledCount: number }>(
      `${this.videoApiBaseUrl}/dataset/label`,
      { clipId, label },
      { headers: this.buildAdminHeaders() }
    );
  }

  deleteDatasetClip(clipId: string): Observable<{ deleted: boolean; clipId: string }> {
    return this.http.delete<{ deleted: boolean; clipId: string }>(
      `${this.videoApiBaseUrl}/dataset/${encodeURIComponent(clipId)}`,
      { headers: this.buildAdminHeaders() }
    );
  }

  triggerRetrainActionNet(): Observable<{ status: string; callId: string; labeledCount: number }> {
    return this.http.post<{ status: string; callId: string; labeledCount: number }>(
      `${this.videoApiBaseUrl}/dataset/retrain`,
      {},
      { headers: this.buildAdminHeaders() }
    );
  }

  submitFeedback(payload: FeedbackEntry): Observable<FeedbackEntry> {
    return this.http.post<FeedbackEntry>(`${this.brokerBaseUrl}/feedback`, payload);
  }

  getFeedbackList(): Observable<FeedbackEntry[]> {
    return this.http.get<FeedbackEntry[]>(`${this.brokerBaseUrl}/feedback`);
  }

  getAdminKey(): string {
    try {
      return typeof localStorage !== 'undefined' ? localStorage.getItem('tkd_admin_key') || '' : '';
    } catch {
      return '';
    }
  }

  setAdminKey(key: string): void {
    try {
      if (typeof localStorage !== 'undefined') {
        const clean = key.trim();
        if (clean) {
          localStorage.setItem('tkd_admin_key', clean);
        } else {
          localStorage.removeItem('tkd_admin_key');
        }
      }
    } catch {
      // ignore storage errors
    }
  }

  private buildAdminHeaders(): HttpHeaders {
    const key = this.getAdminKey();
    return key ? new HttpHeaders({ 'X-Admin-Key': key }) : new HttpHeaders();
  }

  getBrokerTelemetry(): Observable<BrokerTelemetry> {
    return this.http.get<BrokerTelemetry>(`${this.brokerBaseUrl}/telemetry`);
  }

  getBrokerHealth(): Observable<Record<string, string>> {
    return this.http.get<Record<string, string>>(`${this.brokerBaseUrl}/health`);
  }

  getBrokerLogs(limit = 100): Observable<SystemLogEntry[]> {
    return this.http.get<SystemLogEntry[]>(
      `${this.brokerBaseUrl}/logs?limit=${encodeURIComponent(limit)}`
    );
  }

  getStorageHealth(): Observable<StorageHealth> {
    return this.http.get<StorageHealth>(`${this.videoApiBaseUrl}/health`);
  }

  getDatasetClips(limit = 24): Observable<DatasetResponse> {
    return this.http.get<DatasetResponse>(
      `${this.videoApiBaseUrl}/dataset?limit=${encodeURIComponent(limit)}`
    );
  }

  getSupabaseAiSummary(): Observable<SupabaseAiSummary> {
    const baseUrl = (environment.supabaseUrl || '').replace(/\/+$/, '');
    const key = (environment.supabasePublishableKey || '').trim();
    if (!baseUrl || !key) {
      return of({ online: false, stats: null, runs: [] });
    }
    const headers = new HttpHeaders({ apikey: key });
    const stats$ = this.http
      .get<SupabaseDatasetStats[]>(`${baseUrl}/rest/v1/tkd_dataset_stats?id=eq.1&select=*`, {
        headers,
      })
      .pipe(catchError(() => of(null)));
    const runs$ = this.http
      .get<SupabaseModelRun[]>(
        `${baseUrl}/rest/v1/tkd_model_runs?select=*&order=trained_at.desc&limit=8`,
        { headers }
      )
      .pipe(catchError(() => of(null)));

    return forkJoin({ stats: stats$, runs: runs$ }).pipe(
      map(({ stats, runs }) => ({
        online: stats !== null || runs !== null,
        stats: stats && stats.length > 0 ? stats[0] : null,
        runs: runs || [],
      }))
    );
  }

  getEndpointsInfo(): {
    brokerUrl: string;
    storageUrl: string;
    supabaseUrl: string;
    githubTrainWorkflowUrl: string;
  } {
    return {
      brokerUrl: this.brokerBaseUrl,
      storageUrl: this.videoApiBaseUrl,
      supabaseUrl: environment.supabaseUrl,
      githubTrainWorkflowUrl: environment.githubTrainWorkflowUrl,
    };
  }

  emitLocalLog(
    layer: SystemLogEntry['layer'],
    level: SystemLogEntry['level'],
    message: string,
    detail = ''
  ): void {
    this.sysLogSubject.next({
      id: ++this.localLogSeq,
      timestamp: new Date().toISOString(),
      layer,
      level,
      message,
      detail,
    });
  }

  private scheduleReconnectWithBackoff(): void {
    if (this.reconnectTimer !== null) {
      return;
    }
    // Backoff exponencial: 1.5s -> 3s -> 6s -> 12s -> 25s máx
    const delayMs = Math.min(25000, 1500 * Math.pow(2, this.reconnectAttempts));
    this.reconnectAttempts = Math.min(this.reconnectAttempts + 1, 5);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delayMs);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }
}
