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
