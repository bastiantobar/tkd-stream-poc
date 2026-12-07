import { CommonModule } from '@angular/common';
import {
  Component,
  ElementRef,
  NgZone,
  OnDestroy,
  OnInit,
  ViewChild,
  computed,
  inject,
  signal,
} from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import {
  EventoHistorial,
  EventoTecnica,
  WorkerStatus,
  YtPlayerInstance,
} from './models/evento-tecnica.model';
import {
  EventStreamService,
  SseConnectionState,
} from './services/event-stream.service';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit, OnDestroy {
  private readonly eventStream = inject(EventStreamService);
  private readonly ngZone = inject(NgZone);

  @ViewChild('ytPlayerContainer', { static: true })
  ytPlayerContainer!: ElementRef<HTMLDivElement>;

  videoInput = 'https://www.youtube.com/watch?v=BrAVR_Zo3sQ&t=7508s';
  readonly inputError = signal<string | null>(null);
  readonly currentVideoId = signal<string | null>(null);
  readonly playerReady = signal<boolean>(false);
  readonly currentTime = signal<number>(0);

  readonly sseStatus = signal<SseConnectionState>('connecting');
  readonly workerStatus = signal<WorkerStatus | null>(null);
  readonly liveTestMode = signal<boolean>(false);

  readonly activeHudEvent = signal<EventoTecnica | null>(null);
  readonly hudFadingOut = signal<boolean>(false);
  readonly hudRenderKey = signal<number>(0);

  readonly pendingQueue = signal<EventoTecnica[]>([]);
  readonly history = signal<EventoHistorial[]>([]);

  readonly chungScore = computed(() =>
    this.history()
      .filter((e) => e.competidor === 'CHUNG')
      .reduce((acc, e) => acc + (e.puntos || 0), 0)
  );

  readonly hongScore = computed(() =>
    this.history()
      .filter((e) => e.competidor === 'HONG')
      .reduce((acc, e) => acc + (e.puntos || 0), 0)
  );

  private ytPlayer: YtPlayerInstance | null = null;
  private ytApiPromise: Promise<void> | null = null;
  private syncIntervalId: ReturnType<typeof setInterval> | null = null;
  private fadeTimerId: ReturnType<typeof setTimeout> | null = null;
  private hideTimerId: ReturnType<typeof setTimeout> | null = null;
  private seekSyncTimerId: ReturnType<typeof setTimeout> | null = null;
  private lastObservedTime = 0;
  private ignoreSeekUntil = 0;
  private subscriptions = new Subscription();
  private historySeq = 1;

  ngOnInit(): void {
    this.subscriptions.add(
      this.eventStream.status$.subscribe((status) => this.sseStatus.set(status))
    );

    this.subscriptions.add(
      this.eventStream.eventos$.subscribe((evento) => this.handleIncomingEvent(evento))
    );

    this.subscriptions.add(
      this.eventStream.workerStatus$.subscribe((ws) => this.workerStatus.set(ws))
    );

    this.eventStream.connect();
    this.startSyncLoop();
  }

  ngOnDestroy(): void {
    this.subscriptions.unsubscribe();
    this.eventStream.disconnect();
    if (this.syncIntervalId !== null) {
      clearInterval(this.syncIntervalId);
    }
    if (this.seekSyncTimerId !== null) {
      clearTimeout(this.seekSyncTimerId);
    }
    this.clearHudTimers();
    this.ytPlayer?.destroy();
  }

  loadBroadcast(): void {
    const parsed = this.extractYouTubeTarget(this.videoInput);
    if (!parsed) {
      this.inputError.set(
        'Ingresa una URL válida de YouTube o un ID de video de 11 caracteres.'
      );
      return;
    }

    const { videoId, startSeconds } = parsed;
    const previousVideoId = this.currentVideoId();
    this.inputError.set(null);
    this.currentVideoId.set(videoId);
    this.currentTime.set(startSeconds);
    this.pendingQueue.set([]);
    if (previousVideoId && previousVideoId !== videoId) {
      this.history.set([]);
      this.clearHudTimers();
      this.activeHudEvent.set(null);
      this.hudFadingOut.set(false);
    }
    this.lastObservedTime = startSeconds;
    this.ignoreSeekUntil = Date.now() + 2500;
    this.notifyWorkerSession(videoId, startSeconds);

    this.loadYouTubeIframeApi()
      .then(() => {
        if (this.ytPlayer && this.playerReady()) {
          this.ytPlayer.loadVideoById({ videoId, startSeconds });
          return;
        }

        this.ytPlayer?.destroy();
        this.playerReady.set(false);

        const hostEl = this.ytPlayerContainer.nativeElement;
        hostEl.innerHTML = '';
        const mountDiv = document.createElement('div');
        mountDiv.id = 'yt-iframe-mount';
        hostEl.appendChild(mountDiv);

        if (!window.YT?.Player) {
          this.inputError.set('No se pudo inicializar la YouTube IFrame Player API.');
          return;
        }

        this.ytPlayer = new window.YT.Player(mountDiv, {
          videoId,
          width: '100%',
          height: '100%',
          playerVars: {
            autoplay: 1,
            rel: 0,
            modestbranding: 1,
            playsinline: 1,
            start: Math.floor(startSeconds),
          },
          events: {
            onReady: () => {
              this.ngZone.run(() => {
                this.playerReady.set(true);
              });
            },
          },
        });
      })
      .catch(() => {
        this.inputError.set(
          'No fue posible cargar la API de YouTube. Revisa tu conexión a internet.'
        );
      });
  }

  toggleSyncMode(): void {
    const next = !this.liveTestMode();
    this.liveTestMode.set(next);
    if (next && this.pendingQueue().length > 0) {
      const flushed = [...this.pendingQueue()];
      this.pendingQueue.set([]);
      for (const ev of flushed) {
        this.displayEvent(ev, 'LIVE/TEST');
      }
    }
  }

  simulateEvent(): void {
    this.eventStream.triggerTestEvent(0).subscribe({
      error: (err) => {
        console.error('[HUD] Error llamando a /api/eventos/test:', err);
      },
    });
  }

  clearHistory(): void {
    this.history.set([]);
    this.pendingQueue.set([]);
  }

  formatSeconds(seconds: number | null | undefined): string {
    if (seconds === null || seconds === undefined || Number.isNaN(seconds) || seconds < 0) {
      return '00:00.00';
    }
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    const minStr = String(mins).padStart(2, '0');
    const secStr = secs.toFixed(2).padStart(5, '0');
    return `${minStr}:${secStr}`;
  }

  private handleIncomingEvent(evento: EventoTecnica): void {
    const isImmediate =
      this.liveTestMode() ||
      !this.playerReady() ||
      !this.currentVideoId() ||
      evento.timestampVideo === null ||
      evento.timestampVideo === undefined ||
      evento.timestampVideo <= 0;

    if (isImmediate) {
      this.displayEvent(evento, 'LIVE/TEST');
      return;
    }

    const nowTime = this.safeGetPlayerTime();
    if (nowTime >= evento.timestampVideo) {
      this.displayEvent(evento, 'SYNC VOD');
      return;
    }

    const existing = this.pendingQueue();
    const isDup = existing.some(
      (e) =>
        e.competidor === evento.competidor &&
        e.tecnica === evento.tecnica &&
        Math.abs((e.timestampVideo ?? 0) - (evento.timestampVideo ?? 0)) < 0.75
    );
    if (isDup) {
      return;
    }

    const updated = [...existing, evento].sort(
      (a, b) => a.timestampVideo - b.timestampVideo
    );
    this.pendingQueue.set(updated);
  }

  private startSyncLoop(): void {
    this.syncIntervalId = setInterval(() => {
      if (!this.ytPlayer || !this.playerReady()) {
        return;
      }

      const t = this.safeGetPlayerTime();
      this.currentTime.set(t);

      // Detectar salto manual (adelantar o atrasar la barra de YouTube > 2.5s)
      const videoId = this.currentVideoId();
      if (
        videoId &&
        Date.now() > this.ignoreSeekUntil &&
        Math.abs(t - this.lastObservedTime) > 2.5
      ) {
        this.pendingQueue.set([]);
        this.scheduleSeekSessionSync(videoId, t);
      }
      this.lastObservedTime = t;

      const queue = this.pendingQueue();
      if (queue.length === 0) {
        return;
      }

      const due: EventoTecnica[] = [];
      const remaining: EventoTecnica[] = [];

      for (const ev of queue) {
        if (t >= ev.timestampVideo) {
          due.push(ev);
        } else {
          remaining.push(ev);
        }
      }

      if (due.length > 0) {
        this.pendingQueue.set(remaining);
        for (const ev of due) {
          this.displayEvent(ev, 'SYNC VOD');
        }
      }
    }, 100);
  }

  private displayEvent(evento: EventoTecnica, origen: 'LIVE/TEST' | 'SYNC VOD'): void {
    const entry: EventoHistorial = {
      ...evento,
      id: this.historySeq++,
      recibidoEn: new Date().toLocaleTimeString('es-ES', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      origen,
    };

    this.history.update((items) => [entry, ...items].slice(0, 50));

    this.clearHudTimers();
    this.hudFadingOut.set(false);
    this.activeHudEvent.set(evento);
    this.hudRenderKey.update((k) => k + 1);

    // Mostrar la tarjeta durante 5 segundos antes de desvanecerse por completo
    this.fadeTimerId = setTimeout(() => {
      this.hudFadingOut.set(true);
    }, 4500);

    this.hideTimerId = setTimeout(() => {
      this.activeHudEvent.set(null);
      this.hudFadingOut.set(false);
    }, 5000);
  }

  private notifyWorkerSession(videoId: string, startSeconds: number): void {
    const cleanStart = Math.max(0, Math.round(startSeconds * 100) / 100);
    const wholeSec = Math.floor(cleanStart);
    const canonicalUrl =
      wholeSec > 0
        ? `https://www.youtube.com/watch?v=${videoId}&t=${wholeSec}s`
        : `https://www.youtube.com/watch?v=${videoId}`;

    this.eventStream.syncSession(canonicalUrl, videoId, cleanStart).subscribe({
      error: (err) => {
        console.warn('[HUD] No se pudo sincronizar sesión con event-broker:', err);
      },
    });

    this.eventStream.getCachedEvents(videoId).subscribe({
      next: (cached) => {
        if (!cached || cached.length === 0 || this.currentVideoId() !== videoId) {
          return;
        }
        const upcoming = cached.filter((e) => (e.timestampVideo ?? 0) >= cleanStart);
        if (upcoming.length > 0) {
          const merged = [...this.pendingQueue()];
          for (const ev of upcoming) {
            const exists = merged.some(
              (m) =>
                m.competidor === ev.competidor &&
                m.tecnica === ev.tecnica &&
                Math.abs((m.timestampVideo ?? 0) - (ev.timestampVideo ?? 0)) < 0.75
            );
            if (!exists) {
              merged.push(ev);
            }
          }
          merged.sort((a, b) => a.timestampVideo - b.timestampVideo);
          this.pendingQueue.set(merged);
        }
      },
      error: () => {
        // Silencioso si aún no hay caché disponible
      },
    });
  }

  private scheduleSeekSessionSync(videoId: string, targetSeconds: number): void {
    if (this.seekSyncTimerId !== null) {
      clearTimeout(this.seekSyncTimerId);
    }
    this.seekSyncTimerId = setTimeout(() => {
      this.seekSyncTimerId = null;
      this.notifyWorkerSession(videoId, targetSeconds);
    }, 600);
  }

  private clearHudTimers(): void {
    if (this.fadeTimerId !== null) {
      clearTimeout(this.fadeTimerId);
      this.fadeTimerId = null;
    }
    if (this.hideTimerId !== null) {
      clearTimeout(this.hideTimerId);
      this.hideTimerId = null;
    }
  }

  private safeGetPlayerTime(): number {
    try {
      const t = this.ytPlayer?.getCurrentTime();
      return typeof t === 'number' && !Number.isNaN(t) ? t : 0;
    } catch {
      return 0;
    }
  }

  private extractYouTubeTarget(
    raw: string
  ): { videoId: string; startSeconds: number } | null {
    const trimmed = raw.trim();
    if (!trimmed) {
      return null;
    }

    if (/^[a-zA-Z0-9_-]{11}$/.test(trimmed)) {
      return { videoId: trimmed, startSeconds: 0 };
    }

    try {
      const normalized = /^https?:\/\//i.test(trimmed)
        ? trimmed
        : `https://${trimmed}`;
      const url = new URL(normalized);
      const startSeconds = this.parseStartParam(
        url.searchParams.get('t') ?? url.searchParams.get('start')
      );

      if (url.hostname.includes('youtu.be')) {
        const id = url.pathname.split('/').filter(Boolean)[0];
        return id && /^[a-zA-Z0-9_-]{11}$/.test(id)
          ? { videoId: id, startSeconds }
          : null;
      }

      const vParam = url.searchParams.get('v');
      if (vParam && /^[a-zA-Z0-9_-]{11}$/.test(vParam)) {
        return { videoId: vParam, startSeconds };
      }

      const parts = url.pathname.split('/').filter(Boolean);
      const markerIdx = parts.findIndex((p) =>
        ['embed', 'live', 'shorts', 'v'].includes(p)
      );
      if (markerIdx !== -1 && parts[markerIdx + 1]) {
        const candidate = parts[markerIdx + 1];
        return /^[a-zA-Z0-9_-]{11}$/.test(candidate)
          ? { videoId: candidate, startSeconds }
          : null;
      }
    } catch {
      return null;
    }

    return null;
  }

  private parseStartParam(raw: string | null): number {
    if (!raw) {
      return 0;
    }
    const clean = raw.trim().toLowerCase();
    if (/^\d+$/.test(clean)) {
      return Number(clean);
    }
    if (/^\d+s$/.test(clean)) {
      return Number(clean.slice(0, -1));
    }
    const match = /^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?$/.exec(clean);
    if (match && (match[1] || match[2] || match[3])) {
      const h = Number(match[1] || 0);
      const m = Number(match[2] || 0);
      const s = Number(match[3] || 0);
      return h * 3600 + m * 60 + s;
    }
    return 0;
  }

  private loadYouTubeIframeApi(): Promise<void> {
    if (window.YT?.Player) {
      return Promise.resolve();
    }
    if (this.ytApiPromise) {
      return this.ytApiPromise;
    }

    this.ytApiPromise = new Promise<void>((resolve, reject) => {
      const previousCallback = window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady = () => {
        previousCallback?.();
        resolve();
      };

      const existingScript = document.querySelector<HTMLScriptElement>(
        'script[src="https://www.youtube.com/iframe_api"]'
      );
      if (existingScript) {
        return;
      }

      const script = document.createElement('script');
      script.src = 'https://www.youtube.com/iframe_api';
      script.async = true;
      script.onerror = () => reject(new Error('YouTube IFrame API load error'));
      document.head.appendChild(script);
    });

    return this.ytApiPromise;
  }
}
