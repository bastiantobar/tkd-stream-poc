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
import {
  Subject,
  catchError,
  debounceTime,
  distinctUntilChanged,
  filter,
  forkJoin,
  merge,
  of,
  switchMap,
  takeUntil,
} from 'rxjs';
import {
  ActionClassLabel,
  CloudVideoItem,
  EventoHistorial,
  EventoTecnica,
  ScoreboardProfile,
  WorkerStatus,
  YtPlayerInstance,
} from './models/evento-tecnica.model';
import {
  EventStreamService,
  SseConnectionState,
} from './services/event-stream.service';
import { SystemDashboardComponent } from './components/system-dashboard/system-dashboard.component';
import { TechniqueAvatarComponent } from './components/technique-avatar/technique-avatar.component';
import {
  TechniqueRuleMeta,
  WT_GAMJEOM_ACTS,
  WT_MATCH_FORMAT_RULES,
  WT_RULEBOOK_TITLE,
  WT_SCORING_TABLE,
  WtScoringRuleItem,
  normalizeTechniqueTitle,
  resolveTechniqueMeta,
  simplifyExplanation,
} from './data/wt-rules';

interface SessionSyncRequest {
  videoId: string;
  startSeconds: number;
  workerUrl: string;
  force?: boolean;
  forceReanalyze?: boolean;
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, FormsModule, SystemDashboardComponent, TechniqueAvatarComponent],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css',
})
export class AppComponent implements OnInit, OnDestroy {
  private readonly eventStream = inject(EventStreamService);
  private readonly ngZone = inject(NgZone);

  @ViewChild('ytPlayerContainer')
  ytPlayerContainer?: ElementRef<HTMLDivElement>;

  @ViewChild('mp4Player')
  mp4PlayerRef?: ElementRef<HTMLVideoElement>;

  @ViewChild('mp4FileInput')
  mp4FileInputRef?: ElementRef<HTMLInputElement>;

  videoInput = 'https://www.youtube.com/watch?v=BrAVR_Zo3sQ&t=891s';
  readonly isDashboardPage = signal<boolean>(
    typeof window !== 'undefined' &&
      (window.location.hash === '#dashboard' || window.location.search.includes('view=dashboard'))
  );
  readonly spectatorMode = signal<boolean>(
    typeof window !== 'undefined' && window.location.search.includes('modo=tv')
  );
  readonly scoreboardProfile = signal<ScoreboardProfile>(this.loadSavedProfile());
  readonly videoDuration = signal<number>(0);
  readonly syncOffsetSec = signal<number>(this.loadSavedSyncOffset());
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
  readonly liveTestMode = signal<boolean>(this.loadSavedLiveMode());

  readonly activeHudEvent = signal<EventoTecnica | null>(null);
  readonly hudFadingOut = signal<boolean>(false);
  readonly hudRenderKey = signal<number>(0);
  readonly hudDisplayDurationMs = signal<number>(5200);
  readonly hudQueueCount = signal<number>(0);

  readonly pendingQueue = signal<EventoTecnica[]>([]);
  readonly history = signal<EventoHistorial[]>([]);
  readonly scoringHistory = computed(() =>
    this.history().filter((item) => (item.puntos ?? 0) > 0)
  );
  readonly historyDrawerOpen = signal<boolean>(false);
  readonly rulesModalOpen = signal<boolean>(false);
  readonly chromeVisible = signal<boolean>(true);
  readonly isInputFocused = signal<boolean>(false);
  readonly isFullscreen = signal<boolean>(false);
  readonly scorePulseSide = signal<'CHUNG' | 'HONG' | null>(null);
  readonly scorePulseDelta = signal<number>(0);
  readonly hoveredMarker = signal<{
    key: string;
    leftPct: number;
    competitor: 'CHUNG' | 'HONG';
    points: number;
    ts: number;
    tecnica: string;
    categoryLabel: string;
    zoneLabel: string;
  } | null>(null);
  readonly gamjeomSlots = [1, 2, 3, 4, 5];
  readonly editingItemId = signal<number | null>(null);
  readonly feedbackToast = signal<string | null>(null);

  readonly wtRulebookTitle = WT_RULEBOOK_TITLE;
  readonly wtScoringTable = WT_SCORING_TABLE;
  readonly wtGamjeomActs = WT_GAMJEOM_ACTS;
  readonly wtMatchFormatRules = WT_MATCH_FORMAT_RULES;

  readonly quickCorrectionOptions: Array<{
    short: string;
    label: ActionClassLabel | 'GAMJEOM';
    tecnica: string;
    puntos: number;
  }> = [
    { short: 'Peto +2', label: 'DIRECT_BODY', tecnica: 'Patada al peto', puntos: 2 },
    { short: 'Cabeza +3', label: 'DIRECT_HEAD', tecnica: 'Patada a la cabeza', puntos: 3 },
    { short: 'Giro Peto', label: 'SPIN_BODY', tecnica: 'Patada con giro al peto', puntos: 4 },
    { short: 'Giro Cabeza', label: 'SPIN_HEAD', tecnica: 'Patada con giro a la cabeza', puntos: 6 },
    { short: 'Puño +1', label: 'PUNCH', tecnica: 'Puño al peto', puntos: 1 },
    { short: 'Falta +1', label: 'GAMJEOM', tecnica: 'Falta', puntos: 1 },
    { short: 'Combo', label: 'COMBO', tecnica: 'Combinación', puntos: 3 },
  ];

  /**
   * Eventos del segmento de marcador vigente (desde el último reinicio de round o ajuste oficial).
   * Evita que al alinearse dos impactos simultáneos con distinto timestampVideo el marcador retroceda.
   */
  readonly activeScoreSegment = computed(() => {
    const hist = this.history();
    const out: EventoHistorial[] = [];
    for (const item of hist) {
      out.push(item);
      if ((item.puntos ?? 0) <= 0 && typeof item.marcadorChung === 'number') {
        break;
      }
    }
    return out;
  });

  readonly chungScore = computed(() => {
    const seg = this.activeScoreSegment();
    let bestOfficial: number | null = null;
    let extraNonOfficial = 0;
    for (const e of seg) {
      if (typeof e.marcadorChung === 'number') {
        bestOfficial = bestOfficial === null ? e.marcadorChung : Math.max(bestOfficial, e.marcadorChung);
      } else if (e.competidor === 'CHUNG' && (e.puntos || 0) > 0) {
        extraNonOfficial += e.puntos || 0;
      }
    }
    if (bestOfficial !== null) {
      return bestOfficial + extraNonOfficial;
    }
    return extraNonOfficial;
  });

  readonly hongScore = computed(() => {
    const seg = this.activeScoreSegment();
    let bestOfficial: number | null = null;
    let extraNonOfficial = 0;
    for (const e of seg) {
      if (typeof e.marcadorHong === 'number') {
        bestOfficial = bestOfficial === null ? e.marcadorHong : Math.max(bestOfficial, e.marcadorHong);
      } else if (e.competidor === 'HONG' && (e.puntos || 0) > 0) {
        extraNonOfficial += e.puntos || 0;
      }
    }
    if (bestOfficial !== null) {
      return bestOfficial + extraNonOfficial;
    }
    return extraNonOfficial;
  });

  // Faltas acumuladas en el round actual para los 5 indicadores estilo OBS París 2024
  readonly currentRoundEvents = computed(() => {
    const hist = this.history();
    const out: EventoHistorial[] = [];
    for (const item of hist) {
      if ((item.puntos ?? 0) <= 0 && (item.tecnica || '').toLowerCase().includes('round')) {
        break;
      }
      if ((item.puntos ?? 0) > 0) {
        out.push(item);
      }
    }
    return out;
  });

  readonly chungGamjeoms = computed(() => {
    let count = 0;
    for (const ev of this.currentRoundEvents()) {
      const t = (ev.tecnica || '').toLowerCase();
      // Si HONG recibe punto por falta, la falta fue cometida por CHUNG
      if (ev.competidor === 'HONG' && (t.includes('falta') || t.includes('gam-jeom'))) {
        count += !t.includes('+') && (ev.puntos || 1) >= 2 ? 2 : 1;
      }
    }
    return Math.min(5, count);
  });

  readonly hongGamjeoms = computed(() => {
    let count = 0;
    for (const ev of this.currentRoundEvents()) {
      const t = (ev.tecnica || '').toLowerCase();
      if (ev.competidor === 'CHUNG' && (t.includes('falta') || t.includes('gam-jeom'))) {
        count += !t.includes('+') && (ev.puntos || 1) >= 2 ? 2 : 1;
      }
    }
    return Math.min(5, count);
  });

  readonly momentumBluePct = computed(() => {
    const c = this.chungScore();
    const h = this.hongScore();
    const diff = c - h;
    // Escala suave alrededor del 50%, satura al acercarse al Point Gap (12 pts)
    return Math.round(Math.min(92, Math.max(8, 50 + (diff / 12) * 42)));
  });

  // Estadísticas de combate estilo UFC Fight Pass (desglose por zona/tipo para el drawer)
  readonly combatStats = computed(() => {
    const events = this.scoringHistory();
    const counts = {
      chungHead: 0,
      hongHead: 0,
      chungBody: 0,
      hongBody: 0,
      chungSpin: 0,
      hongSpin: 0,
      chungOther: 0,
      hongOther: 0,
    };
    for (const ev of events) {
      const vis = resolveTechniqueMeta(ev).visualType;
      const isC = ev.competidor === 'CHUNG';
      if (vis === 'HEAD_KICK' || vis === 'SPIN_HEAD') {
        if (isC) counts.chungHead++;
        else counts.hongHead++;
      } else if (vis === 'BODY_KICK' || vis === 'SPIN_BODY' || vis === 'COMBO') {
        if (isC) counts.chungBody++;
        else counts.hongBody++;
      } else {
        if (isC) counts.chungOther++;
        else counts.hongOther++;
      }
      if (vis === 'SPIN_BODY' || vis === 'SPIN_HEAD') {
        if (isC) counts.chungSpin++;
        else counts.hongSpin++;
      }
    }
    const pct = (a: number, b: number): number =>
      a + b > 0 ? Math.round((a / (a + b)) * 100) : 50;
    return [
      { label: 'Casco (+3/+6)', chung: counts.chungHead, hong: counts.hongHead, bluePct: pct(counts.chungHead, counts.hongHead) },
      { label: 'Peto (+2/+4)', chung: counts.chungBody, hong: counts.hongBody, bluePct: pct(counts.chungBody, counts.hongBody) },
      { label: 'Giros Técnicos', chung: counts.chungSpin, hong: counts.hongSpin, bluePct: pct(counts.chungSpin, counts.hongSpin) },
      { label: 'Puño / Faltas', chung: counts.chungOther, hong: counts.hongOther, bluePct: pct(counts.chungOther, counts.hongOther) },
    ];
  });

  readonly timelineMaxSec = computed(() => {
    const dur = this.videoDuration();
    if (dur && dur > 5) {
      return dur;
    }
    const allTs = [
      this.currentTime(),
      ...this.history().map((e) => e.timestampVideo || 0),
      ...this.pendingQueue().map((e) => e.timestampVideo || 0),
    ];
    return Math.max(60, ...allTs) * 1.05;
  });

  readonly timelineProgressPct = computed(() => {
    const maxS = this.timelineMaxSec();
    return maxS > 0 ? Math.min(100, Math.max(0, (this.currentTime() / maxS) * 100)) : 0;
  });

  readonly timelineMarkers = computed(() => {
    const maxS = this.timelineMaxSec();
    const combined: EventoTecnica[] = [...this.history(), ...this.pendingQueue()];
    const seen = new Set<string>();
    const out: Array<{
      key: string;
      leftPct: number;
      competitor: 'CHUNG' | 'HONG';
      points: number;
      ts: number;
      tecnica: string;
      categoryLabel: string;
      zoneLabel: string;
    }> = [];
    for (const ev of combined) {
      const ts = ev.timestampVideo || 0;
      if (ts <= 0 || (ev.puntos ?? 0) <= 0) {
        continue;
      }
      const key = `${ev.competidor}-${Math.round(ts * 2)}-${ev.puntos}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      const meta = resolveTechniqueMeta(ev);
      out.push({
        key,
        leftPct: Math.min(98.5, Math.max(1.5, (ts / maxS) * 100)),
        competitor: ev.competidor,
        points: ev.puntos || 1,
        ts,
        tecnica: normalizeTechniqueTitle(ev),
        categoryLabel: meta.categoryLabel,
        zoneLabel: meta.zoneLabel,
      });
    }
    return out.sort((a, b) => a.ts - b.ts);
  });

  readonly hudContextTag = computed(() => {
    const ev = this.activeHudEvent();
    if (!ev) {
      return '';
    }
    const c = this.chungScore();
    const h = this.hongScore();
    const diff = Math.abs(c - h);
    if (diff >= 12) {
      return 'DIFERENCIA TÉCNICA (≥12)';
    }
    if (c === h && c > 0) {
      return '¡MARCADOR EMPATADO!';
    }
    if (ev.puntos >= 6) {
      return 'ACCIÓN DE ALTO IMPACTO (+6)';
    }
    if (ev.puntos === 5) {
      return 'COMBINACIÓN (+5)';
    }
    if (ev.puntos === 3) {
      return 'IMPACTO AL CASCO (+3)';
    }
    if (ev.tecnica.toLowerCase().includes('falta') || ev.tecnica.toLowerCase().includes('gam-jeom')) {
      return 'PENALIZACIÓN OFICIAL';
    }
    if (c > h && ev.competidor === 'CHUNG') {
      return `VENTAJA AZUL (${c}-${h})`;
    }
    if (h > c && ev.competidor === 'HONG') {
      return `VENTAJA ROJA (${c}-${h})`;
    }
    return `MARCADOR ${c}-${h}`;
  });

  private ytPlayer: YtPlayerInstance | null = null;
  private ytApiPromise: Promise<void> | null = null;
  private uploadAbortController: AbortController | null = null;
  private fadeTimerId: ReturnType<typeof setTimeout> | null = null;
  private hideTimerId: ReturnType<typeof setTimeout> | null = null;
  private readonly hudDisplayQueue: EventoTecnica[] = [];
  private hudShownAtMs = 0;
  private readonly HUD_SOLO_MS = 5200;
  private readonly HUD_MIN_READ_MS = 3400;
  private readonly HUD_QUEUED_MS = 3800;
  private readonly HUD_MAX_QUEUE = 3;
  private chromeTimerId: ReturnType<typeof setTimeout> | null = null;
  private pulseTimerId: ReturnType<typeof setTimeout> | null = null;
  private feedbackToastTimerId: ReturnType<typeof setTimeout> | null = null;
  private syncLoopTimerId: ReturnType<typeof setInterval> | null = null;
  private pendingMp4StartSeconds = 0;
  private lastObservedTime = 0;
  private lastUiRenderedTime = -1;
  private ignoreSeekUntil = 0;
  private historySeq = 1;

  // Streams reactivos RxJS para limpieza determinista y cancelación automática de peticiones obsoletas
  private readonly destroy$ = new Subject<void>();
  private readonly immediateSync$ = new Subject<SessionSyncRequest>();
  private readonly seekSync$ = new Subject<SessionSyncRequest>();
  private readonly onStorageEvent = (ev: StorageEvent): void => {
    this.ngZone.run(() => {
      if (ev.key === 'tkd_sync_offset' && ev.newValue !== null) {
        const val = Number(ev.newValue);
        if (Number.isFinite(val) && val >= -3.0 && val <= 3.0) {
          this.syncOffsetSec.set(val);
        }
      } else if (ev.key === 'tkd_scoreboard_profile' && ev.newValue) {
        const nextProfile = ev.newValue as ScoreboardProfile;
        if (nextProfile !== this.scoreboardProfile()) {
          this.scoreboardProfile.set(nextProfile);
          if (!this.isDashboardPage() && this.currentVideoId()) {
            this.reanalyzeCurrentVideo();
          }
        }
      } else if (ev.key === 'tkd_live_mode' && ev.newValue !== null) {
        const nextLive = ev.newValue === 'true';
        if (nextLive !== this.liveTestMode()) {
          this.toggleSyncMode(false);
        }
      } else if (ev.key === 'tkd_play_cloud_video' && ev.newValue && !this.isDashboardPage()) {
        try {
          const vid = JSON.parse(ev.newValue) as CloudVideoItem;
          if (vid?.videoId && vid?.streamUrl) {
            this.selectCloudVideo(vid);
          }
        } catch {
          // ignore malformed payload
        }
      } else if (ev.key === 'tkd_reanalyze_ts' && ev.newValue && !this.isDashboardPage()) {
        this.reanalyzeCurrentVideo();
      }
    });
  };

  private readonly onFullscreenChange = (): void => {
    this.ngZone.run(() => {
      this.isFullscreen.set(typeof document !== 'undefined' && !!document.fullscreenElement);
    });
  };

  private readonly onKeyDown = (ev: KeyboardEvent): void => {
    if (this.isDashboardPage()) return;
    const tag = (ev.target as HTMLElement | null)?.tagName || '';
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      if (ev.key === 'Escape') {
        (ev.target as HTMLElement)?.blur();
      }
      return;
    }
    this.ngZone.run(() => {
      const key = ev.key.toLowerCase();
      if (key === 'escape') {
        this.rulesModalOpen.set(false);
        this.historyDrawerOpen.set(false);
        this.chromeVisible.set(true);
      } else if (key === 'f' && !ev.metaKey && !ev.ctrlKey) {
        ev.preventDefault();
        this.toggleFullscreen();
      } else if (key === 't' && !ev.metaKey && !ev.ctrlKey) {
        this.toggleSpectatorMode();
      } else if (key === 'j' && !ev.metaKey && !ev.ctrlKey) {
        this.toggleHistoryDrawer();
      } else if (key === 'r' && !ev.metaKey && !ev.ctrlKey) {
        this.toggleRulesModal();
      }
    });
  };

  ngOnInit(): void {
    if (typeof window !== 'undefined') {
      window.addEventListener('storage', this.onStorageEvent);
      window.addEventListener('keydown', this.onKeyDown);
    }
    if (typeof document !== 'undefined') {
      document.addEventListener('fullscreenchange', this.onFullscreenChange);
    }
    this.eventStream.status$
      .pipe(takeUntil(this.destroy$))
      .subscribe((status) => this.sseStatus.set(status));

    this.eventStream.eventos$
      .pipe(takeUntil(this.destroy$))
      .subscribe((evento) => this.handleIncomingEvent(evento));

    this.eventStream.workerStatus$
      .pipe(takeUntil(this.destroy$))
      .subscribe((ws) => this.workerStatus.set(ws));

    // Pipeline reactivo unificado de sesión + caché VOD:
    // switchMap cancela automáticamente cualquier petición HTTP obsoleta si el usuario mueve la barra rápido.
    merge(
      this.immediateSync$,
      this.seekSync$.pipe(debounceTime(500))
    )
      .pipe(
        distinctUntilChanged(
          (prev, curr) =>
            !curr.force &&
            prev.videoId === curr.videoId &&
            prev.workerUrl === curr.workerUrl &&
            Math.abs(prev.startSeconds - curr.startSeconds) < 1.0
        ),
        switchMap((req) =>
          forkJoin({
            session: this.eventStream
              .syncSession(
                req.workerUrl,
                req.videoId,
                req.startSeconds,
                this.scoreboardProfile(),
                !!req.forceReanalyze
              )
              .pipe(
                catchError((err) => {
                  console.warn('[HUD] No se pudo sincronizar sesión con event-broker:', err);
                  return of(null);
                })
              ),
            cached: req.forceReanalyze
              ? of([] as EventoTecnica[])
              : this.eventStream
                  .getCachedEvents(req.videoId)
                  .pipe(catchError(() => of([] as EventoTecnica[]))),
          }).pipe(
            switchMap(({ cached }) => of({ videoId: req.videoId, startSeconds: req.startSeconds, cached }))
          )
        ),
        takeUntil(this.destroy$)
      )
      .subscribe(({ videoId, startSeconds, cached }) => {
        this.mergeCachedEventsIntoQueue(videoId, startSeconds, cached);
      });

    // Al reconectar SSE tras un microcorte de red, re-hidratar caché VOD automáticamente
    this.eventStream.reconnected$
      .pipe(
        filter(() => !!this.currentVideoId()),
        switchMap(() => {
          const videoId = this.currentVideoId()!;
          const nowSec = this.safeGetPlayerTime();
          return this.eventStream.getCachedEvents(videoId).pipe(
            catchError(() => of([] as EventoTecnica[])),
            switchMap((cached) => of({ videoId, startSeconds: nowSec, cached }))
          );
        }),
        takeUntil(this.destroy$)
      )
      .subscribe(({ videoId, startSeconds, cached }) => {
        this.mergeCachedEventsIntoQueue(videoId, startSeconds, cached);
      });

    // Bucle ligero de sincronización VOD fuera de NgZone (solo entra a Angular si cambia el reloj o hay eventos vencidos)
    if (!this.isDashboardPage()) {
      this.ngZone.runOutsideAngular(() => {
        this.syncLoopTimerId = setInterval(() => this.tickSyncLoop(), 150);
      });
    }

    // Espectadores se conectan al stream sin logs; solo #dashboard solicita sys_log y lista de videos Modal
    const isDash = this.isDashboardPage();
    this.eventStream.connect({ includeLogs: isDash });
    if (isDash) {
      this.refreshCloudVideos();
    }
  }

  ngOnDestroy(): void {
    if (typeof window !== 'undefined') {
      window.removeEventListener('storage', this.onStorageEvent);
      window.removeEventListener('keydown', this.onKeyDown);
    }
    if (typeof document !== 'undefined') {
      document.removeEventListener('fullscreenchange', this.onFullscreenChange);
    }
    if (this.chromeTimerId !== null) clearTimeout(this.chromeTimerId);
    if (this.pulseTimerId !== null) clearTimeout(this.pulseTimerId);
    if (this.feedbackToastTimerId !== null) clearTimeout(this.feedbackToastTimerId);
    if (this.syncLoopTimerId !== null) clearInterval(this.syncLoopTimerId);
    this.uploadAbortController?.abort();
    this.destroy$.next();
    this.destroy$.complete();
    this.eventStream.disconnect();
    this.clearHudTimers();
    this.ytPlayer?.destroy();
  }

  refreshCloudVideos(): void {
    this.eventStream
      .listCloudVideos()
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (videos) => this.cloudVideos.set(videos || []),
        error: () => {
          // Silencioso si el almacenamiento cloud aún está en arranque en frío
        },
      });
  }

  triggerMp4UploadPicker(): void {
    this.mp4FileInputRef?.nativeElement.click();
  }

  cancelUpload(): void {
    this.uploadAbortController?.abort();
  }

  async onMp4FileSelected(event: Event): Promise<void> {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    input.value = '';
    if (!file) {
      return;
    }

    this.uploadAbortController?.abort();
    const controller = new AbortController();
    this.uploadAbortController = controller;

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
        },
        controller.signal
      );

      this.ngZone.run(() => {
        this.uploadingVideo.set(false);
        this.uploadAbortController = null;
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
        this.uploadAbortController = null;
        this.uploadProgress.set(0);
        this.uploadMessage.set(null);
        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }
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
    this.eventStream
      .deleteCloudVideo(video.videoId)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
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
    if (Number.isFinite(videoEl.duration) && videoEl.duration > 0) {
      this.videoDuration.set(videoEl.duration);
    }
    if (this.pendingMp4StartSeconds > 0) {
      videoEl.currentTime = this.pendingMp4StartSeconds;
      this.pendingMp4StartSeconds = 0;
    }
    videoEl.play().catch(() => {
      // Autoplay puede ser bloqueado por el navegador hasta interacción
    });
  }

  toggleSpectatorMode(): void {
    this.spectatorMode.update((v) => !v);
  }

  onProfileChange(profile: ScoreboardProfile): void {
    const changed = profile !== this.scoreboardProfile();
    this.scoreboardProfile.set(profile);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tkd_scoreboard_profile', profile);
      }
    } catch {
      // ignore
    }
    if (changed && !this.isDashboardPage() && this.currentVideoId()) {
      this.reanalyzeCurrentVideo();
    }
  }

  adjustSyncOffset(delta: number): void {
    const next = Math.max(-3.0, Math.min(3.0, Math.round((this.syncOffsetSec() + delta) * 100) / 100));
    this.syncOffsetSec.set(next);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tkd_sync_offset', String(next));
      }
    } catch {
      // ignore
    }
  }

  resetSyncOffset(): void {
    this.syncOffsetSec.set(0);
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tkd_sync_offset', '0');
      }
    } catch {
      // ignore
    }
  }

  openCloudVideoFromDashboard(vid: CloudVideoItem): void {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tkd_play_cloud_video', JSON.stringify(vid));
      }
    } catch {
      // ignore
    }
    if (!this.isDashboardPage()) {
      this.selectCloudVideo(vid);
    }
  }

  requestReanalyzeFromDashboard(): void {
    try {
      if (typeof localStorage !== 'undefined') {
        localStorage.setItem('tkd_reanalyze_ts', String(Date.now()));
      }
    } catch {
      // ignore
    }
    if (!this.isDashboardPage()) {
      this.reanalyzeCurrentVideo();
    }
  }

  private loadSavedSyncOffset(): number {
    try {
      if (typeof localStorage !== 'undefined') {
        const raw = Number(localStorage.getItem('tkd_sync_offset'));
        if (Number.isFinite(raw) && raw >= -3.0 && raw <= 3.0) {
          return raw;
        }
      }
    } catch {
      // ignore
    }
    return 0;
  }

  private loadSavedProfile(): ScoreboardProfile {
    try {
      if (typeof localStorage !== 'undefined') {
        const raw = localStorage.getItem('tkd_scoreboard_profile');
        if (raw === 'AUTO' || raw === 'WT_VERTICAL' || raw === 'HORIZONTAL_CHILE' || raw === 'POSE_ONLY') {
          return raw;
        }
      }
    } catch {
      // ignore
    }
    return 'AUTO';
  }

  private loadSavedLiveMode(): boolean {
    try {
      if (typeof localStorage !== 'undefined') {
        return localStorage.getItem('tkd_live_mode') === 'true';
      }
    } catch {
      // ignore
    }
    return false;
  }

  seekToImpact(impactSec: number): void {
    const target = Math.max(0, impactSec - 1.5);
    this.ignoreSeekUntil = Date.now() + 1800;
    this.lastObservedTime = target;
    this.currentTime.set(target);
    this.reconcileStateForSeek(target);
    if (this.playerMode() === 'mp4') {
      const videoEl = this.mp4PlayerRef?.nativeElement;
      if (videoEl) {
        videoEl.currentTime = target;
        videoEl.play().catch(() => {});
      }
    } else if (this.ytPlayer && this.currentVideoId()) {
      this.ytPlayer.loadVideoById({ videoId: this.currentVideoId()!, startSeconds: target });
    }
  }

  getImpactZoneLabel(ev: EventoTecnica): string {
    return resolveTechniqueMeta(ev).zoneLabel;
  }

  getTechniqueMeta(ev: EventoTecnica): TechniqueRuleMeta {
    return resolveTechniqueMeta(ev);
  }

  getDisplayTitle(ev: EventoTecnica): string {
    return normalizeTechniqueTitle(ev);
  }

  getReadableExplanation(ev: EventoTecnica): string {
    return simplifyExplanation(ev.explicacion, resolveTechniqueMeta(ev).shortRule);
  }

  toggleHistoryDrawer(): void {
    const next = !this.historyDrawerOpen();
    this.historyDrawerOpen.set(next);
    if (next) {
      this.rulesModalOpen.set(false);
    }
  }

  toggleRulesModal(): void {
    const next = !this.rulesModalOpen();
    this.rulesModalOpen.set(next);
    if (next) {
      this.historyDrawerOpen.set(false);
      this.chromeVisible.set(true);
    } else {
      this.scheduleChromeAutoHide();
    }
  }

  onStageMouseMove(): void {
    if (!this.chromeVisible()) {
      this.chromeVisible.set(true);
    }
    this.scheduleChromeAutoHide();
  }

  onUrlInputFocus(focused: boolean): void {
    this.isInputFocused.set(focused);
    if (focused) {
      this.chromeVisible.set(true);
      if (this.chromeTimerId !== null) {
        clearTimeout(this.chromeTimerId);
        this.chromeTimerId = null;
      }
    } else {
      this.scheduleChromeAutoHide();
    }
  }

  toggleFullscreen(): void {
    if (typeof document === 'undefined') return;
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }

  private scheduleChromeAutoHide(): void {
    if (this.chromeTimerId !== null) {
      clearTimeout(this.chromeTimerId);
      this.chromeTimerId = null;
    }
    if (
      !this.currentVideoId() ||
      this.isInputFocused() ||
      this.rulesModalOpen() ||
      this.historyDrawerOpen() ||
      this.spectatorMode()
    ) {
      this.chromeVisible.set(true);
      return;
    }
    this.chromeTimerId = setTimeout(() => {
      this.chromeVisible.set(false);
    }, 3400);
  }

  private triggerScorePulse(side: 'CHUNG' | 'HONG', delta: number): void {
    if (this.pulseTimerId !== null) {
      clearTimeout(this.pulseTimerId);
    }
    this.scorePulseSide.set(side);
    this.scorePulseDelta.set(delta);
    this.pulseTimerId = setTimeout(() => {
      this.scorePulseSide.set(null);
      this.scorePulseDelta.set(0);
    }, 2400);
  }

  previewRuleAvatar(rule: WtScoringRuleItem): void {
    const pts = rule.visualType === 'SPIN_HEAD' ? 6 : Number(rule.points.replace(/[^0-9]/g, '')) || 1;
    const sample: EventoTecnica = {
      timestampVideo: this.currentTime(),
      competidor: rule.visualType === 'HEAD_KICK' || rule.visualType === 'SPIN_HEAD' ? 'HONG' : 'CHUNG',
      tecnica: rule.name,
      puntos: pts,
      explicacion: rule.description,
    };
    this.rulesModalOpen.set(false);
    this.clearHudQueue();
    this.showHudCardNow(sample, this.HUD_SOLO_MS);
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
      this.clearHudQueue();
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
    this.emitSessionSync(videoId, startSeconds, canonicalUrl, true);

    this.loadYouTubeIframeApi()
      .then(() => {
        if (this.ytPlayer && this.playerReady()) {
          this.ytPlayer.loadVideoById({ videoId, startSeconds });
          return;
        }

        this.ytPlayer?.destroy();
        this.ytPlayer = null;
        this.playerReady.set(false);

        const hostEl = this.ytPlayerContainer?.nativeElement;
        if (!hostEl) {
          return;
        }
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

  toggleSyncMode(persist = true): void {
    const next = !this.liveTestMode();
    this.liveTestMode.set(next);
    if (persist) {
      try {
        if (typeof localStorage !== 'undefined') {
          localStorage.setItem('tkd_live_mode', String(next));
        }
      } catch {
        // ignore
      }
    }
    if (next && this.pendingQueue().length > 0) {
      const flushed = [...this.pendingQueue()];
      this.pendingQueue.set([]);
      for (const ev of flushed) {
        this.displayEvent(ev, 'LIVE/TEST');
      }
    }
  }

  simulateEvent(): void {
    this.eventStream
      .triggerTestEvent(0)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        error: (err) => {
          console.error('[HUD] Error llamando a /api/eventos/test:', err);
        },
      });
  }

  clearHistory(): void {
    this.history.set([]);
    this.pendingQueue.set([]);
    this.clearHudQueue();
    this.editingItemId.set(null);
  }

  toggleEditItem(id: number, ev: Event): void {
    ev.stopPropagation();
    this.editingItemId.update((cur) => (cur === id ? null : id));
  }

  applyQuickCorrection(
    item: EventoHistorial,
    opt: { short: string; label: ActionClassLabel | 'GAMJEOM'; tecnica: string; puntos: number },
    ev: Event
  ): void {
    ev.stopPropagation();
    const vid = this.currentVideoId() || '';
    this.history.update((list) =>
      list.map((h) =>
        h.id === item.id
          ? {
              ...h,
              tecnica: opt.tecnica,
              puntos: opt.puntos,
              explicacion: `Corregido manualmente (${opt.tecnica}) · enviado para entrenar la IA.`,
              corregido: true,
            }
          : h
      )
    );
    this.editingItemId.set(null);
    this.feedbackToast.set(`✓ IA aprendiendo: ${item.competidor} → ${opt.tecnica}`);
    if (this.feedbackToastTimerId !== null) clearTimeout(this.feedbackToastTimerId);
    this.feedbackToastTimerId = setTimeout(() => {
      this.feedbackToast.set(null);
      this.feedbackToastTimerId = null;
    }, 3500);

    this.eventStream
      .submitFeedback({
        videoId: vid,
        timestampVideo: item.timestampVideo || 0,
        competidor: item.competidor,
        tecnicaOriginal: item.tecnica,
        tecnicaCorregida: opt.tecnica,
        actionLabel: opt.label,
        puntos: opt.puntos,
        marcadorChungReal: item.marcadorChung,
        marcadorHongReal: item.marcadorHong,
        triggerRetrain: false,
      })
      .pipe(catchError(() => of(null)), takeUntil(this.destroy$))
      .subscribe();
  }

  reanalyzeCurrentVideo(): void {
    const videoId = this.currentVideoId();
    if (!videoId) {
      return;
    }
    const startSec = this.safeGetPlayerTime();
    this.history.set([]);
    this.pendingQueue.set([]);
    this.clearHudQueue();
    this.clearHudTimers();
    this.activeHudEvent.set(null);
    this.hudFadingOut.set(false);
    // Invalida caché VOD atómicamente en /api/eventos/sesion con forceReanalyze=true
    this.emitSessionSync(videoId, startSec, this.activeWorkerUrl() || undefined, true, true);
  }

  formatSeconds(seconds: number | null | undefined): string {
    if (seconds === null || seconds === undefined || Number.isNaN(seconds) || seconds < 0) {
      return '00:00';
    }
    const total = Math.floor(seconds);
    const hrs = Math.floor(total / 3600);
    const mins = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    const minStr = String(mins).padStart(2, '0');
    const secStr = String(secs).padStart(2, '0');
    return hrs > 0 ? `${hrs}:${minStr}:${secStr}` : `${minStr}:${secStr}`;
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
      if (this.ytPlayerContainer?.nativeElement) {
        this.ytPlayerContainer.nativeElement.innerHTML = '';
      }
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
      this.clearHudQueue();
      this.clearHudTimers();
      this.activeHudEvent.set(null);
      this.hudFadingOut.set(false);
    }

    this.lastObservedTime = startSeconds;
    this.ignoreSeekUntil = Date.now() + 2500;
    this.emitSessionSync(videoId, startSeconds, workerUrl, true);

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
    const effectiveTs = evento.timestampVideo + this.syncOffsetSec();
    if (nowTime >= effectiveTs) {
      const lagSec = nowTime - effectiveTs;
      if (lagSec <= 12.0) {
        this.displayEvent(evento, 'SYNC VOD');
      } else if (lagSec <= 90.0) {
        // Evento reciente de este tramo que llegó tarde (ej. tras seek): registrar en historial/marcador sin tapar video
        this.appendHistoryOnly(evento, 'SYNC VOD');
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

    const updated = [...existing, evento]
      .sort((a, b) => a.timestampVideo - b.timestampVideo)
      .slice(0, 300);
    this.pendingQueue.set(updated);
  }

  private tickSyncLoop(): void {
    if (typeof document !== 'undefined' && document.hidden) {
      return;
    }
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
    const timeChanged = Math.abs(t - this.lastUiRenderedTime) >= 0.08;

    const videoId = this.currentVideoId();
    const isSeek = Boolean(
      videoId &&
      Date.now() > this.ignoreSeekUntil &&
      Math.abs(t - this.lastObservedTime) > 2.5
    );
    this.lastObservedTime = t;

    const queue = this.pendingQueue();
    const offset = this.syncOffsetSec();
    let hasDue = false;
    for (let i = 0; i < queue.length; i++) {
      if (t >= queue[i].timestampVideo + offset) {
        hasDue = true;
        break;
      }
    }

    // Si el video está pausado y no hay seek ni eventos vencidos, evitar ciclos de detección de cambios
    if (!timeChanged && !isSeek && !hasDue) {
      return;
    }

    this.ngZone.run(() => {
      if (timeChanged) {
        this.lastUiRenderedTime = t;
        this.currentTime.set(t);
      }

      if (isSeek && videoId) {
        this.reconcileStateForSeek(t);
        const workerUrl =
          this.playerMode() === 'youtube'
            ? `https://www.youtube.com/watch?v=${videoId}&t=${Math.floor(Math.max(0, t))}s`
            : this.activeWorkerUrl() || undefined;
        this.emitSessionSync(videoId, t, workerUrl, false);
        return;
      }

      if (hasDue) {
        const due: EventoTecnica[] = [];
        const remaining: EventoTecnica[] = [];
        for (const ev of this.pendingQueue()) {
          if (t >= ev.timestampVideo + offset) {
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
      }
    });
  }

  private upsertHistoryChronological(evento: EventoTecnica, origen: 'LIVE/TEST' | 'SYNC VOD'): boolean {
    let added = false;
    this.history.update((items) => {
      const isDup = items.some(
        (h) =>
          h.competidor === evento.competidor &&
          h.puntos === evento.puntos &&
          Math.abs((h.timestampVideo ?? 0) - (evento.timestampVideo ?? 0)) < 0.75
      );
      if (isDup) {
        return items;
      }
      added = true;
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
      // Mantener orden estrictamente cronológico por timestampVideo (más reciente primero)
      // para que llegadas tardías/desordenadas nunca desincronicen el marcador superior.
      return [entry, ...items]
        .sort((a, b) => {
          const ta = a.timestampVideo || 0;
          const tb = b.timestampVideo || 0;
          if (ta > 0 && tb > 0 && Math.abs(tb - ta) > 0.05) {
            return tb - ta;
          }
          return b.id - a.id;
        })
        .slice(0, 80);
    });
    return added;
  }

  private reconcileStateForSeek(targetSec: number): void {
    this.pendingQueue.set([]);
    this.clearHudQueue();
    this.clearHudTimers();
    this.activeHudEvent.set(null);
    this.hudFadingOut.set(false);
    // Eliminar eventos futuros respecto al nuevo segundo del video para resincronizar marcador al instante
    const cutoff = targetSec - this.syncOffsetSec() + 0.4;
    this.history.update((items) =>
      items.filter((h) => (h.timestampVideo || 0) <= 0 || (h.timestampVideo || 0) <= cutoff)
    );
  }

  private appendHistoryOnly(evento: EventoTecnica, origen: 'LIVE/TEST' | 'SYNC VOD'): void {
    this.upsertHistoryChronological(evento, origen);
  }

  private displayEvent(evento: EventoTecnica, origen: 'LIVE/TEST' | 'SYNC VOD'): void {
    this.upsertHistoryChronological(evento, origen);

    // Eventos de sincronización (ej. Inicio de nuevo round 0-0 / Ajuste oficial) actualizan el marcador sin tapar el video
    if ((evento.puntos ?? 0) <= 0) {
      return;
    }

    // Mostrar siempre 1 sola tarjeta lower-third a la vez y garantizar tiempo mínimo de lectura
    const active = this.activeHudEvent();
    if (!active) {
      this.triggerScorePulse(evento.competidor, evento.puntos);
      this.showHudCardNow(evento, this.HUD_SOLO_MS);
      return;
    }

    const elapsedMs = Date.now() - this.hudShownAtMs;
    if (elapsedMs >= this.HUD_MIN_READ_MS && this.hudDisplayQueue.length === 0) {
      this.triggerScorePulse(evento.competidor, evento.puntos);
      this.showHudCardNow(evento, this.HUD_SOLO_MS);
      return;
    }

    // Encolar para que el espectador alcance a leer la tarjeta actual sin tapar el tatami
    this.hudDisplayQueue.push(evento);
    if (this.hudDisplayQueue.length > this.HUD_MAX_QUEUE) {
      this.hudDisplayQueue.splice(0, this.hudDisplayQueue.length - this.HUD_MAX_QUEUE);
    }
    this.hudQueueCount.set(this.hudDisplayQueue.length);

    // Si la tarjeta actual ya tiene una siguiente esperando, acortar su cierre al mínimo legible (3.4s)
    const remainingToMin = Math.max(350, this.HUD_MIN_READ_MS - elapsedMs);
    this.scheduleHudExit(remainingToMin);
  }

  private showHudCardNow(evento: EventoTecnica, durationMs: number): void {
    this.clearHudTimers();
    this.hudFadingOut.set(false);
    this.hudShownAtMs = Date.now();
    this.hudDisplayDurationMs.set(durationMs);
    this.hudQueueCount.set(this.hudDisplayQueue.length);
    this.activeHudEvent.set(evento);
    this.hudRenderKey.update((k) => k + 1);
    this.scheduleHudExit(durationMs);
  }

  private scheduleHudExit(totalMs: number): void {
    this.clearHudTimers();
    const fadeLead = Math.min(420, Math.floor(totalMs * 0.2));
    const fadeAt = Math.max(120, totalMs - fadeLead);

    this.fadeTimerId = setTimeout(() => {
      this.hudFadingOut.set(true);
    }, fadeAt);

    this.hideTimerId = setTimeout(() => {
      const nextEv = this.hudDisplayQueue.shift();
      this.hudQueueCount.set(this.hudDisplayQueue.length);
      if (nextEv) {
        const nextDuration = this.hudDisplayQueue.length > 0 ? this.HUD_QUEUED_MS : this.HUD_SOLO_MS;
        this.triggerScorePulse(nextEv.competidor, nextEv.puntos);
        this.showHudCardNow(nextEv, nextDuration);
      } else {
        this.activeHudEvent.set(null);
        this.hudFadingOut.set(false);
      }
    }, totalMs);
  }

  private clearHudQueue(): void {
    this.hudDisplayQueue.length = 0;
    this.hudQueueCount.set(0);
  }

  private emitSessionSync(
    videoId: string,
    startSeconds: number,
    explicitWorkerUrl: string | undefined,
    immediate: boolean,
    forceReanalyze = false
  ): void {
    const cleanStart = Math.max(0, Math.round(startSeconds * 100) / 100);
    const wholeSec = Math.floor(cleanStart);
    const workerUrl =
      explicitWorkerUrl ||
      this.activeWorkerUrl() ||
      (wholeSec > 0
        ? `https://www.youtube.com/watch?v=${videoId}&t=${wholeSec}s`
        : `https://www.youtube.com/watch?v=${videoId}`);

    const req: SessionSyncRequest = {
      videoId,
      startSeconds: cleanStart,
      workerUrl,
      force: immediate || forceReanalyze,
      forceReanalyze,
    };
    if (immediate || forceReanalyze) {
      this.immediateSync$.next(req);
    } else {
      this.seekSync$.next(req);
    }
  }

  private mergeCachedEventsIntoQueue(
    videoId: string,
    startSeconds: number,
    cached: EventoTecnica[]
  ): void {
    if (!cached || cached.length === 0 || this.currentVideoId() !== videoId) {
      return;
    }
    const offset = this.syncOffsetSec();
    const cutoff = startSeconds - offset;

    // 1) Hidratar eventos pasados silenciosamente en historial para clavar el marcador oficial al segundo actual
    for (const ev of cached) {
      const ts = ev.timestampVideo ?? 0;
      if (ts > 0 && ts <= cutoff) {
        this.upsertHistoryChronological(ev, 'SYNC VOD');
      }
    }

    // 2) Encolar eventos futuros para mostrarlos en el instante exacto del impacto
    const upcoming = cached.filter((e) => (e.timestampVideo ?? 0) > cutoff);
    if (upcoming.length === 0) {
      return;
    }
    const merged = [...this.pendingQueue()];
    for (const ev of upcoming) {
      const exists = merged.some(
        (m) =>
          m.competidor === ev.competidor &&
          m.puntos === ev.puntos &&
          Math.abs((m.timestampVideo ?? 0) - (ev.timestampVideo ?? 0)) < 0.75
      );
      if (!exists) {
        merged.push(ev);
      }
    }
    merged.sort((a, b) => a.timestampVideo - b.timestampVideo);
    this.pendingQueue.set(merged);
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
