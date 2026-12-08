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
  CloudVideoItem,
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

  @ViewChild('mp4Player', { static: true })
  mp4PlayerRef!: ElementRef<HTMLVideoElement>;

  @ViewChild('mp4FileInput')
  mp4FileInputRef?: ElementRef<HTMLInputElement>;

  videoInput = 'https://www.youtube.com/watch?v=BrAVR_Zo3sQ&t=7508s';
  readonly inputError = signal<string | null>(null);
  readonly playerMode = signal<'youtube' | 'mp4'>('youtube');
  readonly mp4StreamUrl = signal<string | null>(null);
  readonly activeWorkerUrl = signal<string | null>(null);
  readonly currentVideoId = signal<string | null>(null);
  readonly playerReady = signal<boolean>(false);
  readonly currentTime = signal<number>(0);

  readonly cloudVideos = signal<CloudVideoItem[]>([]);
  readonly uploadingVideo = signal<boolean>(false);
  readonly uploadProgress = signal<number>(0);
  readonly uploadMessage = signal<string | null>(null);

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
  private pendingMp4StartSeconds = 0;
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
    this.refreshCloudVideos();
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

  refreshCloudVideos(): void {
    this.eventStream.listCloudVideos().subscribe({
      next: (videos) => this.cloudVideos.set(videos || []),
      error: () => {
        // Silencioso si el almacenamiento cloud aún está en arranque en frío
      },
    });
  }

  triggerMp4UploadPicker(): void {
    this.mp4FileInputRef?.nativeElement.click();
  }

  async onMp4FileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) {
      return;
    }

    this.inputError.set(null);
    this.uploadingVideo.set(true);
    this.uploadProgress.set(0);
    this.uploadMessage.set(
      `Subiendo ${file.name} (${this.formatFileSize(file.size)}) en bloques de 4 MB...`
    );

    try {
      const uploaded = await this.eventStream.uploadCloudVideoChunked(
        file,
        (pct, uploadedBytes, totalBytes) => {
          this.ngZone.run(() => {
            this.uploadProgress.set(pct);
            this.uploadMessage.set(
              `Subiendo ${file.name}: ${this.formatFileSize(uploadedBytes)} / ${this.formatFileSize(totalBytes)}`
            );
          });
        }
      );

      this.ngZone.run(() => {
        this.uploadingVideo.set(false);
        this.uploadProgress.set(100);
        this.uploadMessage.set(`Listo en nube: ${uploaded.filename}`);
        this.cloudVideos.update((list) => [
          uploaded,
          ...list.filter((item) => item.videoId !== uploaded.videoId),
        ]);
        this.selectCloudVideo(uploaded);
      });
    } catch (err) {
      this.ngZone.run(() => {
        this.uploadingVideo.set(false);
        this.uploadProgress.set(0);
        this.uploadMessage.set(null);
        const detail = err instanceof Error ? err.message : 'Error subiendo el archivo .mp4.';
        this.inputError.set(`No se pudo subir el video: ${detail}`);
      });
    }
  }

  selectCloudVideo(video: CloudVideoItem): void {
    this.videoInput = video.streamUrl;
    this.loadMp4Source(video.videoId, video.streamUrl, video.volumeUrl, 0);
  }

  removeCloudVideo(video: CloudVideoItem, event: Event): void {
    event.stopPropagation();
    this.eventStream.deleteCloudVideo(video.videoId).subscribe({
      next: () => {
        this.cloudVideos.update((list) => list.filter((v) => v.videoId !== video.videoId));
      },
      error: () => {
        this.inputError.set('No se pudo eliminar el video en la nube.');
      },
    });
  }

  onMp4LoadedMetadata(): void {
    const videoEl = this.mp4PlayerRef?.nativeElement;
    if (!videoEl) {
      return;
    }
    this.playerReady.set(true);
    if (this.pendingMp4StartSeconds > 0) {
      videoEl.currentTime = this.pendingMp4StartSeconds;
      this.pendingMp4StartSeconds = 0;
    }
    videoEl.play().catch(() => {
      // Autoplay puede ser bloqueado por el navegador hasta interacción
    });
  }

  loadBroadcast(): void {
    const raw = this.videoInput.trim();
    if (!raw) {
      this.inputError.set(
        'Ingresa una URL de YouTube, un enlace directo .mp4 o sube un video.'
      );
      return;
    }

    const directMp4 = this.extractDirectMp4Target(raw);
    if (directMp4) {
      this.loadMp4Source(
        directMp4.videoId,
        directMp4.streamUrl,
        directMp4.workerUrl,
        directMp4.startSeconds
      );
      return;
    }

    const parsed = this.extractYouTubeTarget(raw);
    if (!parsed) {
      this.inputError.set(
        'Ingresa una URL válida de YouTube, un ID de 11 caracteres o una URL directa .mp4/.webm.'
      );
      return;
    }

    const { videoId, startSeconds } = parsed;
    this.stopMp4Playback();
    this.playerMode.set('youtube');
    this.mp4StreamUrl.set(null);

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

    const wholeSec = Math.floor(Math.max(0, startSeconds));
    const canonicalUrl =
      wholeSec > 0
        ? `https://www.youtube.com/watch?v=${videoId}&t=${wholeSec}s`
        : `https://www.youtube.com/watch?v=${videoId}`;
    this.activeWorkerUrl.set(canonicalUrl);
    this.lastObservedTime = startSeconds;
    this.ignoreSeekUntil = Date.now() + 2500;
    this.notifyWorkerSession(videoId, startSeconds, canonicalUrl);

    this.loadYouTubeIframeApi()
      .then(() => {
        if (this.ytPlayer && this.playerReady()) {
          this.ytPlayer.loadVideoById({ videoId, startSeconds });
          return;
        }

        this.ytPlayer?.destroy();
        this.ytPlayer = null;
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

  reanalyzeCurrentVideo(): void {
    const videoId = this.currentVideoId();
    if (!videoId) {
      return;
    }
    const startSec = this.safeGetPlayerTime();
    this.history.set([]);
    this.pendingQueue.set([]);
    this.clearHudTimers();
    this.activeHudEvent.set(null);
    this.hudFadingOut.set(false);

    this.eventStream.clearCachedEvents(videoId).subscribe({
      next: () => this.notifyWorkerSession(videoId, startSec, this.activeWorkerUrl() || undefined),
      error: () => this.notifyWorkerSession(videoId, startSec, this.activeWorkerUrl() || undefined),
    });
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

  formatFileSize(bytes: number): string {
    if (!bytes || bytes <= 0) {
      return '0 MB';
    }
    const mb = bytes / (1024 * 1024);
    return mb >= 1 ? `${mb.toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  private loadMp4Source(
    videoId: string,
    streamUrl: string,
    workerUrl: string,
    startSeconds: number
  ): void {
    if (this.ytPlayer) {
      this.ytPlayer.destroy();
      this.ytPlayer = null;
      this.ytPlayerContainer.nativeElement.innerHTML = '';
    }

    const previousVideoId = this.currentVideoId();
    this.inputError.set(null);
    this.playerMode.set('mp4');
    this.mp4StreamUrl.set(streamUrl);
    this.activeWorkerUrl.set(workerUrl);
    this.currentVideoId.set(videoId);
    this.currentTime.set(startSeconds);
    this.pendingMp4StartSeconds = startSeconds;
    this.playerReady.set(true);
    this.pendingQueue.set([]);

    if (previousVideoId && previousVideoId !== videoId) {
      this.history.set([]);
      this.clearHudTimers();
      this.activeHudEvent.set(null);
      this.hudFadingOut.set(false);
    }

    this.lastObservedTime = startSeconds;
    this.ignoreSeekUntil = Date.now() + 2500;
    this.notifyWorkerSession(videoId, startSeconds, workerUrl);

    setTimeout(() => {
      const videoEl = this.mp4PlayerRef?.nativeElement;
      if (videoEl) {
        videoEl.load();
        videoEl.play().catch(() => {
          // El usuario puede pulsar play manualmente si autoplay está bloqueado
        });
      }
    }, 0);
  }

  private stopMp4Playback(): void {
    const videoEl = this.mp4PlayerRef?.nativeElement;
    if (videoEl) {
      videoEl.pause();
      videoEl.removeAttribute('src');
      videoEl.load();
    }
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
      // Si el evento llegó con <= 4.5s de retraso (mientras el worker alcanzaba al video),
      // mostrarlo al instante; descartar eventos antiguos muy anteriores al cursor actual.
      if (nowTime - evento.timestampVideo <= 4.5) {
        this.displayEvent(evento, 'SYNC VOD');
      }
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
      if (!this.playerReady()) {
        return;
      }
      if (this.playerMode() === 'youtube' && !this.ytPlayer) {
        return;
      }
      if (this.playerMode() === 'mp4' && !this.mp4StreamUrl()) {
        return;
      }

      const t = this.safeGetPlayerTime();
      this.currentTime.set(t);

      // Detectar salto manual (adelantar o atrasar la barra > 2.5s)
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

  private notifyWorkerSession(
    videoId: string,
    startSeconds: number,
    explicitWorkerUrl?: string
  ): void {
    const cleanStart = Math.max(0, Math.round(startSeconds * 100) / 100);
    const wholeSec = Math.floor(cleanStart);
    const targetUrl =
      explicitWorkerUrl ||
      this.activeWorkerUrl() ||
      (wholeSec > 0
        ? `https://www.youtube.com/watch?v=${videoId}&t=${wholeSec}s`
        : `https://www.youtube.com/watch?v=${videoId}`);

    this.eventStream.syncSession(targetUrl, videoId, cleanStart).subscribe({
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
      const workerUrl =
        this.playerMode() === 'youtube'
          ? `https://www.youtube.com/watch?v=${videoId}&t=${Math.floor(Math.max(0, targetSeconds))}s`
          : this.activeWorkerUrl() || undefined;
      this.notifyWorkerSession(videoId, targetSeconds, workerUrl);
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
      if (this.playerMode() === 'mp4') {
        const t = this.mp4PlayerRef?.nativeElement?.currentTime;
        return typeof t === 'number' && !Number.isNaN(t) ? t : 0;
      }
      const t = this.ytPlayer?.getCurrentTime();
      return typeof t === 'number' && !Number.isNaN(t) ? t : 0;
    } catch {
      return 0;
    }
  }

  private extractDirectMp4Target(
    raw: string
  ): { videoId: string; streamUrl: string; workerUrl: string; startSeconds: number } | null {
    try {
      const normalized = /^https?:\/\//i.test(raw) ? raw : '';
      if (!normalized) {
        return null;
      }
      const url = new URL(normalized);
      const startSeconds = this.parseStartParam(
        url.searchParams.get('t') ?? url.searchParams.get('start')
      );

      // URL de nuestra propia API de videos en Modal Volume (/videos/<id>)
      const modalMatch = /^\/videos\/([a-zA-Z0-9._-]+)$/.exec(url.pathname);
      if (modalMatch && url.hostname.includes('modal.run')) {
        const vid = modalMatch[1].replace(/\.(mp4|webm|mov|m4v)$/i, '');
        return {
          videoId: vid,
          streamUrl: normalized,
          workerUrl: `modal-vol://${modalMatch[1]}`,
          startSeconds,
        };
      }

      // Enlace directo a archivo .mp4 / .webm / .mov / .m4v
      if (/\.(mp4|webm|mov|m4v)$/i.test(url.pathname)) {
        const lastSegment = url.pathname.split('/').filter(Boolean).pop() || 'combate';
        const cleanId =
          lastSegment
            .replace(/\.(mp4|webm|mov|m4v)$/i, '')
            .replace(/[^a-zA-Z0-9_-]/g, '-')
            .slice(0, 48) || 'combate-mp4';
        return {
          videoId: cleanId,
          streamUrl: normalized,
          workerUrl: normalized,
          startSeconds,
        };
      }
    } catch {
      return null;
    }
    return null;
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
