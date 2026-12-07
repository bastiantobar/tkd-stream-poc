import { Injectable, NgZone, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { BehaviorSubject, Observable, Subject } from 'rxjs';
import { environment } from '../../environments/environment';
import { EventoTecnica, SesionVideo } from '../models/evento-tecnica.model';

export type SseConnectionState = 'connecting' | 'connected' | 'error';

@Injectable({
  providedIn: 'root',
})
export class EventStreamService {
  private readonly http = inject(HttpClient);
  private readonly ngZone = inject(NgZone);

  private readonly brokerBaseUrl = `${environment.apiUrl.replace(/\/+$/, '')}/api/eventos`;
  private eventSource: EventSource | null = null;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;

  private readonly eventosSubject = new Subject<EventoTecnica>();
  private readonly statusSubject = new BehaviorSubject<SseConnectionState>('connecting');

  readonly eventos$: Observable<EventoTecnica> = this.eventosSubject.asObservable();
  readonly status$: Observable<SseConnectionState> = this.statusSubject.asObservable();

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
