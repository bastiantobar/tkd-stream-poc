import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import {
  Component,
  EventEmitter,
  Input,
  OnDestroy,
  OnInit,
  Output,
  computed,
  inject,
  signal,
} from '@angular/core';
import { Subject, catchError, forkJoin, interval, of, takeUntil } from 'rxjs';
import {
  ActionClassLabel,
  AutoLearnState,
  BrokerTelemetry,
  CloudVideoItem,
  DatasetClipItem,
  DatasetModelMeta,
  EventoTecnica,
  FeedbackEntry,
  ScoreboardProfile,
  StorageHealth,
  SupabaseDatasetStats,
  SupabaseModelRun,
  SystemLogEntry,
  WorkerStatus,
} from '../../models/evento-tecnica.model';
import {
  EventStreamService,
  SseConnectionState,
} from '../../services/event-stream.service';

export interface ParsedClipMeta {
  clip: DatasetClipItem;
  competitor: 'CHUNG' | 'HONG' | 'N/A';
  points: number;
  timestampSec: number;
  videoTag: string;
}

export interface LatencySample {
  label: string;
  brokerMs: number;
  storageMs: number;
}

export interface TechniqueStat {
  name: string;
  count: number;
  points: number;
  pct: number;
  color: string;
}

export interface MomentumBar {
  x: number;
  y: number;
  height: number;
  competitor: 'CHUNG' | 'HONG';
  tooltip: string;
}

@Component({
  selector: 'app-system-dashboard',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './system-dashboard.component.html',
  styleUrl: './system-dashboard.component.css',
})
export class SystemDashboardComponent implements OnInit, OnDestroy {
  private readonly eventStream = inject(EventStreamService);
  private readonly destroy$ = new Subject<void>();

  @Input() sseStatus: SseConnectionState = 'connecting';
  @Input() workerStatus: WorkerStatus | null = null;
  @Input() currentVideoId: string | null = null;
  @Input() cloudVideos: CloudVideoItem[] = [];
  @Input() hudEventsCount = 0;
  @Input() scoreboardProfile: ScoreboardProfile = 'AUTO';
  @Input() syncOffsetSec = 0;
  @Input() liveTestMode = false;
  @Input() uploadingVideo = false;
  @Input() uploadProgress = 0;
  @Input() uploadMessage: string | null = null;

  @Output() simulateRequested = new EventEmitter<void>();
  @Output() videosRefreshRequested = new EventEmitter<void>();
  @Output() profileChange = new EventEmitter<ScoreboardProfile>();
  @Output() syncOffsetAdjust = new EventEmitter<number>();
  @Output() syncOffsetReset = new EventEmitter<void>();
  @Output() toggleLiveModeRequested = new EventEmitter<void>();
  @Output() uploadMp4Requested = new EventEmitter<void>();
  @Output() cancelUploadRequested = new EventEmitter<void>();
  @Output() selectCloudVideoRequested = new EventEmitter<CloudVideoItem>();
  @Output() deleteCloudVideoRequested = new EventEmitter<{ video: CloudVideoItem; event: Event }>();
  @Output() reanalyzeRequested = new EventEmitter<void>();

  readonly activeTab = signal<'overview' | 'controls' | 'logs' | 'dataset'>('overview');
  readonly loading = signal<boolean>(false);
  readonly autoRefresh = signal<boolean>(true);
  readonly lastUpdatedAt = signal<string>('--:--:--');
  readonly copiedDiag = signal<boolean>(false);

  readonly brokerOnline = signal<boolean>(false);
  readonly brokerLatencyMs = signal<number | null>(null);
  readonly brokerTelemetry = signal<BrokerTelemetry | null>(null);

  readonly storageOnline = signal<boolean>(false);
  readonly storageLatencyMs = signal<number | null>(null);
  readonly storageHealth = signal<StorageHealth | null>(null);

  readonly supabaseOnline = signal<boolean>(false);
  readonly supabaseStats = signal<SupabaseDatasetStats | null>(null);
  readonly modelRuns = signal<SupabaseModelRun[]>([]);

  readonly datasetCount = signal<number>(0);
  readonly labeledCount = signal<number>(0);
  readonly modelMeta = signal<DatasetModelMeta | null>(null);
  readonly autoLearnState = signal<AutoLearnState | null>(null);
  readonly datasetClips = signal<DatasetClipItem[]>([]);
  readonly humanFeedback = signal<FeedbackEntry[]>([]);
  readonly savingClipId = signal<string | null>(null);
  readonly retraining = signal<boolean>(false);
  readonly retrainMessage = signal<string | null>(null);

  readonly actionLabelChoices: Array<{ id: ActionClassLabel; short: string }> = [
    { id: 'DIRECT_BODY', short: 'Peto (+2)' },
    { id: 'DIRECT_HEAD', short: 'Cabeza (+3)' },
    { id: 'SPIN_BODY', short: 'Giro Peto' },
    { id: 'SPIN_HEAD', short: 'Giro Cabeza' },
    { id: 'COMBO', short: 'Combo' },
    { id: 'PUNCH', short: 'Puño (+1)' },
  ];

  readonly latencyHistory = signal<LatencySample[]>([]);
  readonly combatEvents = signal<EventoTecnica[]>([]);
  readonly inspectedVideoId = signal<string | null>(null);

  readonly logs = signal<SystemLogEntry[]>([]);
  readonly selectedLayer = signal<string>('ALL');
  readonly selectedLevel = signal<string>('ALL');
  readonly logSearch = signal<string>('');
  readonly layerFilters = ['ALL', 'BAT', 'AI', 'WORKER', 'BROKER', 'SSE', 'CACHE', 'STORAGE'];
  readonly levelFilters = ['ALL', 'ERROR', 'WARN', 'OK', 'INFO'];

  readonly endpoints = this.eventStream.getEndpointsInfo();

  readonly errorLogsCount = computed(
    () => this.logs().filter((l) => (l.level || '').toUpperCase() === 'ERROR').length
  );

  readonly warnLogsCount = computed(
    () => this.logs().filter((l) => (l.level || '').toUpperCase() === 'WARN').length
  );

  readonly filteredLogs = computed(() => {
    const layerFilter = this.selectedLayer();
    const levelFilter = this.selectedLevel();
    const query = this.logSearch().trim().toLowerCase();
    return this.logs().filter((entry) => {
      if (layerFilter !== 'ALL' && (entry.layer || '').toUpperCase() !== layerFilter) {
        return false;
      }
      if (levelFilter !== 'ALL' && (entry.level || '').toUpperCase() !== levelFilter) {
        return false;
      }
      if (query) {
        const hay = `${entry.layer || ''} ${entry.level || ''} ${entry.message || ''} ${entry.detail || ''}`.toLowerCase();
        if (!hay.includes(query)) {
          return false;
        }
      }
      return true;
    });
  });

  readonly latestModelRun = computed<SupabaseModelRun | null>(() => {
    const runs = this.modelRuns();
    return runs.length > 0 ? runs[0] : null;
  });

  readonly aiReadiness = computed(() => {
    const stats = this.supabaseStats();
    const latest = this.latestModelRun();
    const total = stats?.total_clips ?? this.datasetCount();
    const labeled = stats?.labeled_clips ?? this.labeledCount();
    const skipped = stats?.skipped_clips ?? 0;
    const unlabeled = stats?.unlabeled_clips ?? Math.max(0, total - labeled - skipped);
    const trainedHuman = latest?.human_clips ?? this.modelMeta()?.labeledClips ?? 0;
    const newLabelsSinceTrain = Math.max(0, labeled - trainedHuman);
    const livePending = this.humanFeedback().length;

    let status: 'ready_to_train' | 'needs_labels' | 'up_to_date' = 'up_to_date';
    let headline = 'Modelo al día';
    let detail = 'Todas las etiquetas verificadas ya están incluidas en el último entrenamiento.';

    if (newLabelsSinceTrain >= 3 || livePending >= 3) {
      status = 'ready_to_train';
      headline = 'Conviene reentrenar ahora';
      detail = `Hay ${Math.max(newLabelsSinceTrain, livePending)} etiquetas nuevas sin incluir en el modelo actual.`;
    } else if (unlabeled > 0) {
      status = 'needs_labels';
      headline = `${unlabeled} clips pendientes por revisar`;
      detail = 'Etiqueta los clips nuevos con label_clips.py (teclas 1-6 / X) para mejorar la precisión real.';
    }

    return {
      status,
      headline,
      detail,
      total,
      labeled,
      skipped,
      unlabeled,
      newLabelsSinceTrain,
      valAcc: latest?.val_acc ?? this.modelMeta()?.valAcc ?? null,
      modelSizeBytes: latest?.model_size_bytes ?? this.modelMeta()?.modelSizeBytes ?? 0,
      trainedAt: latest?.trained_at ?? this.modelMeta()?.trainedAt ?? null,
      source: latest?.source ?? (this.modelMeta() ? 'modal' : 'local'),
    };
  });

  readonly aiClassBreakdown = computed(() => {
    const counts = this.supabaseStats()?.class_counts || {};
    const defs: Array<{ key: ActionClassLabel; label: string; color: string }> = [
      { key: 'DIRECT_BODY', label: 'Patada al peto (+2)', color: '#38bdf8' },
      { key: 'DIRECT_HEAD', label: 'Patada a la cabeza (+3)', color: '#fb7185' },
      { key: 'SPIN_BODY', label: 'Giro al peto (+4)', color: '#a78bfa' },
      { key: 'SPIN_HEAD', label: 'Giro a la cabeza (+6)', color: '#f59e0b' },
      { key: 'COMBO', label: 'Combo / Encadenada', color: '#34d399' },
      { key: 'PUNCH', label: 'Puño al peto (+1)', color: '#60a5fa' },
    ];
    const maxVal = Math.max(1, ...defs.map((d) => Number(counts[d.key] || 0)));
    return defs.map((d) => {
      const count = Number(counts[d.key] || 0);
      return {
        ...d,
        count,
        pct: count > 0 ? Math.max(8, Math.round((count / maxVal) * 100)) : 0,
        low: count < 10,
      };
    });
  });

  readonly recentLogsPreview = computed(() => this.logs().slice(0, 6));

  private autoRefreshTick = 0;
  private lastDatasetFetchMs = 0;

  setTab(tab: 'overview' | 'controls' | 'logs' | 'dataset'): void {
    this.activeTab.set(tab);
    if (tab === 'dataset' && Date.now() - this.lastDatasetFetchMs > 20_000) {
      this.refreshDatasetOnly();
    }
  }

  readonly cachedVideosEntries = computed(() => {
    const map = this.brokerTelemetry()?.cachedVideos || {};
    return Object.entries(map).map(([videoId, count]) => ({ videoId, count }));
  });

  readonly totalStorageBytes = computed(() =>
    this.cloudVideos.reduce((acc, item) => acc + (item.sizeBytes || 0), 0)
  );

  // --- Gráfica 1: Serie temporal SVG de latencia (Render vs Modal) ---
  readonly latencyMaxMs = computed(() => {
    const samples = this.latencyHistory();
    const maxVal = samples.reduce((m, s) => Math.max(m, s.brokerMs, s.storageMs), 400);
    return Math.max(500, Math.ceil(maxVal / 250) * 250);
  });

  readonly brokerLinePath = computed(() => this.buildSvgLine(this.latencyHistory().map((s) => s.brokerMs)));
  readonly brokerAreaPath = computed(() => this.buildSvgArea(this.latencyHistory().map((s) => s.brokerMs)));
  readonly storageLinePath = computed(() => this.buildSvgLine(this.latencyHistory().map((s) => s.storageMs)));
  readonly storageAreaPath = computed(() => this.buildSvgArea(this.latencyHistory().map((s) => s.storageMs)));

  readonly avgBrokerMs = computed(() => {
    const arr = this.latencyHistory().map((s) => s.brokerMs).filter((v) => v > 0);
    return arr.length ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length) : 0;
  });

  readonly avgStorageMs = computed(() => {
    const arr = this.latencyHistory().map((s) => s.storageMs).filter((v) => v > 0);
    return arr.length ? Math.round(arr.reduce((a, b) => a + b, 0) / arr.length) : 0;
  });

  // --- Gráfica 2: Donut CHUNG vs HONG + Barras de Técnicas ---
  readonly scoreTotals = computed(() => {
    const evs = this.combatEvents();
    const lastOfficial = [...evs].reverse().find(
      (e) => typeof e.marcadorChung === 'number' && typeof e.marcadorHong === 'number'
    );
    const chung = lastOfficial?.marcadorChung ?? evs.filter((e) => e.competidor === 'CHUNG').reduce((s, e) => s + (e.puntos || 0), 0);
    const hong = lastOfficial?.marcadorHong ?? evs.filter((e) => e.competidor === 'HONG').reduce((s, e) => s + (e.puntos || 0), 0);
    const total = Math.max(1, chung + hong);
    const circumference = 2 * Math.PI * 46;
    const chungDash = (chung / total) * circumference;
    const hongDash = (hong / total) * circumference;
    return {
      chung,
      hong,
      hasData: evs.length > 0,
      circumference,
      chungDash,
      hongDash,
      chungPct: Math.round((chung / total) * 100),
      hongPct: Math.round((hong / total) * 100),
    };
  });

  readonly techniqueStats = computed<TechniqueStat[]>(() => {
    const evs = this.combatEvents();
    if (evs.length === 0) {
      return [];
    }
    const palette = ['#38bdf8', '#fb7185', '#a78bfa', '#34d399', '#fbbf24', '#60a5fa'];
    const map = new Map<string, { count: number; points: number }>();
    for (const ev of evs) {
      const key = ev.tecnica || 'Otra técnica';
      const cur = map.get(key) || { count: 0, points: 0 };
      cur.count += 1;
      cur.points += ev.puntos || 0;
      map.set(key, cur);
    }
    const maxCount = Math.max(1, ...Array.from(map.values()).map((v) => v.count));
    return Array.from(map.entries())
      .sort((a, b) => b[1].count - a[1].count)
      .slice(0, 6)
      .map(([name, val], idx) => ({
        name,
        count: val.count,
        points: val.points,
        pct: Math.round((val.count / maxCount) * 100),
        color: palette[idx % palette.length],
      }));
  });

  // --- Gráfica 3: Momentum de Impactos + Distribución de Logs por Capa ---
  readonly momentumBars = computed<MomentumBar[]>(() => {
    const evs = [...this.combatEvents()].sort((a, b) => (a.timestampVideo || 0) - (b.timestampVideo || 0));
    if (evs.length === 0) {
      return [];
    }
    const minT = Math.min(...evs.map((e) => e.timestampVideo || 0));
    const maxT = Math.max(minT + 10, ...evs.map((e) => e.timestampVideo || 0));
    const span = maxT - minT;
    const midY = 62;

    return evs.map((ev, i) => {
      const ratio = span > 0 ? ((ev.timestampVideo || 0) - minT) / span : i / Math.max(1, evs.length - 1);
      const x = 18 + ratio * 384;
      const h = Math.min(50, Math.max(12, (ev.puntos || 1) * 10));
      const isChung = ev.competidor === 'CHUNG';
      return {
        x,
        y: isChung ? midY - h : midY + 2,
        height: h,
        competitor: isChung ? 'CHUNG' : 'HONG',
        tooltip: `${this.formatVideoSec(ev.timestampVideo || 0)} · ${ev.competidor} +${ev.puntos} (${ev.tecnica})`,
      };
    });
  });

  readonly logLayerDistribution = computed(() => {
    const all = this.logs();
    if (all.length === 0) {
      return [];
    }
    const colors: Record<string, string> = {
      BAT: '#f97316',
      AI: '#10b981',
      WORKER: '#8b5cf6',
      BROKER: '#3b82f6',
      CACHE: '#f59e0b',
      STORAGE: '#38bdf8',
      SSE: '#f43f5e',
    };
    const counts = new Map<string, number>();
    for (const l of all) {
      const k = (l.layer || 'BROKER').toUpperCase();
      counts.set(k, (counts.get(k) || 0) + 1);
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .map(([layer, count]) => ({
        layer,
        count,
        pct: Math.max(4, Math.round((count / all.length) * 100)),
        color: colors[layer] || '#94a3b8',
      }));
  });

  readonly parsedClips = computed<ParsedClipMeta[]>(() =>
    this.datasetClips().slice(0, 12).map((clip) => {
      const m = clip.clipId.match(/^(.+)_(\d{4,7})_(chung|hong)_p(\d+)$/i);
      if (m) {
        return {
          clip,
          videoTag: m[1],
          timestampSec: Number(m[2]) / 100,
          competitor: m[3].toUpperCase() as 'CHUNG' | 'HONG',
          points: Number(m[4]),
        };
      }
      return {
        clip,
        videoTag: clip.clipId,
        timestampSec: 0,
        competitor: 'N/A',
        points: 0,
      };
    })
  );

  ngOnInit(): void {
    this.eventStream.sysLog$
      .pipe(takeUntil(this.destroy$))
      .subscribe((entry) => this.prependLogs([entry]));

    this.eventStream.eventos$
      .pipe(takeUntil(this.destroy$))
      .subscribe((ev) => {
        this.combatEvents.update((list) => [...list, ev].slice(-120));
      });

    this.refreshAll();

    interval(12000)
      .pipe(takeUntil(this.destroy$))
      .subscribe(() => {
        if (this.autoRefresh() && (typeof document === 'undefined' || !document.hidden)) {
          this.refreshAll(true);
        }
      });
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
  }

  refreshDatasetOnly(): void {
    this.lastDatasetFetchMs = Date.now();
    forkJoin({
      supabase: this.eventStream.getSupabaseAiSummary().pipe(catchError(() => of(null))),
      dataset: this.eventStream.getDatasetClips(24).pipe(catchError(() => of(null))),
      feedback: this.eventStream.getFeedbackList().pipe(catchError(() => of([] as FeedbackEntry[]))),
    })
      .pipe(takeUntil(this.destroy$))
      .subscribe(({ supabase, dataset, feedback }) => {
        if (supabase) {
          this.supabaseOnline.set(supabase.online);
          this.supabaseStats.set(supabase.stats);
          this.modelRuns.set(supabase.runs);
        }
        if (dataset) {
          this.datasetCount.set(dataset.count || 0);
          this.labeledCount.set(dataset.labeledCount || 0);
          this.modelMeta.set(dataset.modelMeta || null);
          this.autoLearnState.set(dataset.autoLearn || null);
          this.datasetClips.set(dataset.clips || []);
        }
        if (feedback) {
          this.humanFeedback.set(feedback);
        }
      });
  }

  refreshAll(silent = false): void {
    if (!silent) {
      this.loading.set(true);
    }
    this.autoRefreshTick++;

    const tab = this.activeTab();
    const fetchLogs = !silent || this.logs().length === 0;
    const fetchStorage = !silent || tab === 'controls' || this.autoRefreshTick % 3 === 0;
    const fetchSupabase = !silent || tab === 'dataset' || this.autoRefreshTick % 3 === 0;
    const fetchDataset = !silent || tab === 'dataset';
    const fetchFeedback = !silent || tab === 'dataset';

    const tBroker = performance.now();
    const tStorage = performance.now();

    const brokerReq$ = this.eventStream.getBrokerTelemetry().pipe(
      catchError(() => this.eventStream.getBrokerHealth().pipe(catchError(() => of(null))))
    );
    const logsReq$ = fetchLogs
      ? this.eventStream.getBrokerLogs(100).pipe(catchError(() => of(null as SystemLogEntry[] | null)))
      : of(null as SystemLogEntry[] | null);
    const storageReq$ = fetchStorage
      ? this.eventStream.getStorageHealth().pipe(catchError(() => of(null)))
      : of(this.storageHealth());
    const supabaseReq$ = fetchSupabase
      ? this.eventStream.getSupabaseAiSummary().pipe(catchError(() => of(null)))
      : of(null);
    const datasetReq$ = fetchDataset
      ? this.eventStream.getDatasetClips(24).pipe(catchError(() => of(null)))
      : of(null);
    const feedbackReq$ = fetchFeedback
      ? this.eventStream.getFeedbackList().pipe(catchError(() => of(null as FeedbackEntry[] | null)))
      : of(null as FeedbackEntry[] | null);

    forkJoin({
      broker: brokerReq$,
      logs: logsReq$,
      storage: storageReq$,
      supabase: supabaseReq$,
      dataset: datasetReq$,
      feedback: feedbackReq$,
    })
      .pipe(takeUntil(this.destroy$))
      .subscribe(({ broker, logs, storage, supabase, dataset, feedback }) => {
        const now = performance.now();
        const timeLabel = new Date().toLocaleTimeString('es-ES', {
          hour: '2-digit',
          minute: '2-digit',
          second: '2-digit',
        });
        this.loading.set(false);
        this.lastUpdatedAt.set(timeLabel);

        let bMs = 0;
        let sMs = 0;

        if (broker) {
          this.brokerOnline.set(true);
          bMs = Math.round(now - tBroker);
          this.brokerLatencyMs.set(bMs);
          if ('uptimeSeconds' in broker) {
            this.brokerTelemetry.set(broker as BrokerTelemetry);
          } else {
            const h = broker as Record<string, string>;
            this.brokerTelemetry.set({
              status: h['status'] || 'UP',
              engine: h['engine'] || 'webflux-netty',
              uptimeSeconds: 0,
              cloudWorkerConfigured: h['cloudWorkerConfigured'] === 'true',
              activeSseClients: Number(h['activeSseClients'] || 0),
              replayBufferSize: 0,
              totalEventsIngested: this.hudEventsCount,
              cachedVideos: {},
              currentSession: null,
              workerStatus: this.workerStatus,
            });
          }
        } else {
          this.brokerOnline.set(false);
          this.brokerLatencyMs.set(null);
        }

        if (fetchStorage) {
          if (storage) {
            this.storageOnline.set(true);
            sMs = Math.round(now - tStorage);
            this.storageLatencyMs.set(sMs);
            this.storageHealth.set(storage);
          } else {
            this.storageOnline.set(false);
            this.storageLatencyMs.set(null);
          }
        } else {
          sMs = this.storageLatencyMs() ?? 0;
        }

        this.latencyHistory.update((arr) =>
          [...arr, { label: timeLabel, brokerMs: bMs, storageMs: sMs }].slice(-20)
        );

        if (supabase) {
          this.supabaseOnline.set(supabase.online);
          this.supabaseStats.set(supabase.stats);
          this.modelRuns.set(supabase.runs);
        }

        if (dataset) {
          this.lastDatasetFetchMs = Date.now();
          this.datasetCount.set(dataset.count || 0);
          this.labeledCount.set(dataset.labeledCount || 0);
          this.modelMeta.set(dataset.modelMeta || null);
          this.autoLearnState.set(dataset.autoLearn || null);
          this.datasetClips.set(dataset.clips || []);
        }
        if (feedback !== null) {
          this.humanFeedback.set(feedback);
        }

        if (logs && logs.length > 0) {
          this.prependLogs(logs);
        }

        // Cargar eventos cacheados del combate activo para poblar las gráficas de técnicas y momentum
        const targetVid =
          this.brokerTelemetry()?.currentSession?.videoId ||
          Object.keys(this.brokerTelemetry()?.cachedVideos || {})[0] ||
          this.currentVideoId ||
          this.cloudVideos[0]?.videoId ||
          null;
        if (targetVid) {
          this.inspectedVideoId.set(targetVid);
          this.eventStream
            .getCachedEvents(targetVid)
            .pipe(catchError(() => of([] as EventoTecnica[])), takeUntil(this.destroy$))
            .subscribe((cached) => {
              if (cached && cached.length > 0) {
                this.combatEvents.set(cached);
              }
            });
        }

        if (!silent) {
          this.videosRefreshRequested.emit();
        }
      });
  }

  toggleAutoRefresh(): void {
    this.autoRefresh.update((v) => !v);
  }

  selectLayer(layer: string): void {
    this.selectedLayer.set(layer);
  }

  selectLevel(level: string): void {
    this.selectedLevel.set(level);
  }

  onLogSearch(val: string): void {
    this.logSearch.set(val);
  }

  formatDateTime(iso: string | null | undefined): string {
    if (!iso) {
      return 'Sin registro';
    }
    try {
      return new Date(iso).toLocaleString('es-ES', {
        day: '2-digit',
        month: '2-digit',
        hour: '2-digit',
        minute: '2-digit',
      });
    } catch {
      return iso;
    }
  }

  clearVisibleLogs(): void {
    this.logs.set([]);
  }

  labelClip(clipId: string, label: ActionClassLabel): void {
    this.savingClipId.set(clipId);
    this.eventStream
      .saveDatasetLabel(clipId, label)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (res) => {
          this.savingClipId.set(null);
          this.labeledCount.set(res.labeledCount);
          this.datasetClips.update((list) =>
            list.map((c) => (c.clipId === clipId ? { ...c, savedLabel: label } : c))
          );
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'AI',
              level: 'OK',
              message: `Clip etiquetado: ${clipId} → ${label}`,
              detail: `Total etiquetados en Modal Volume: ${res.labeledCount}`,
            },
          ]);
        },
        error: () => {
          this.savingClipId.set(null);
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'AI',
              level: 'ERROR',
              message: `No se pudo guardar etiqueta para ${clipId}`,
            },
          ]);
        },
      });
  }

  deleteClip(clipId: string): void {
    this.eventStream
      .deleteDatasetClip(clipId)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: () => {
          this.datasetClips.update((list) => list.filter((c) => c.clipId !== clipId));
          this.datasetCount.update((n) => Math.max(0, n - 1));
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'STORAGE',
              level: 'WARN',
              message: `Clip eliminado del dataset: ${clipId}`,
            },
          ]);
        },
      });
  }

  retrainModelInCloud(): void {
    this.retraining.set(true);
    this.retrainMessage.set('Iniciando entrenamiento de TkdTemporalNet...');

    const fallbackToWorker = (): void => {
      this.eventStream
        .submitFeedback({
          videoId: this.inspectedVideoId() || '',
          timestampVideo: 0,
          competidor: 'CHUNG',
          tecnicaOriginal: '',
          tecnicaCorregida: '',
          actionLabel: 'DIRECT_BODY',
          triggerRetrain: true,
        })
        .pipe(takeUntil(this.destroy$))
        .subscribe({
          next: () => {
            this.retrainMessage.set(
              'Reentrenamiento disparado en el Worker activo (hot-reload automático en ~10s)...'
            );
            setTimeout(() => {
              this.retraining.set(false);
              this.refreshAll(true);
              setTimeout(() => this.retrainMessage.set(null), 5000);
            }, 10000);
          },
          error: () => {
            this.retraining.set(false);
            this.retrainMessage.set('No se pudo solicitar el reentrenamiento.');
          },
        });
    };

    if (!this.storageOnline()) {
      fallbackToWorker();
      return;
    }

    this.eventStream
      .triggerRetrainActionNet()
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: (res) => {
          this.retrainMessage.set(
            `Entrenando en Modal (${res.labeledCount} clips reales + augmentation)... listo en ~20s.`
          );
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'AI',
              level: 'OK',
              message: `Reentrenamiento TkdTemporalNet lanzado en Modal (callId=${res.callId})`,
              detail: `${res.labeledCount} clips etiquetados + augmentation biomecánica`,
            },
          ]);
          setTimeout(() => {
            this.retraining.set(false);
            this.retrainMessage.set('Entrenamiento completado · refrescando metadatos del modelo...');
            this.refreshAll(true);
            setTimeout(() => this.retrainMessage.set(null), 4500);
          }, 22000);
        },
        error: () => fallbackToWorker(),
      });
  }

  clearVideoCache(videoId: string): void {
    if (!videoId) {
      return;
    }
    this.eventStream
      .clearCachedEvents(videoId)
      .pipe(takeUntil(this.destroy$))
      .subscribe({
        next: () => {
          if (this.inspectedVideoId() === videoId) {
            this.combatEvents.set([]);
          }
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'CACHE',
              level: 'WARN',
              message: `Caché limpiada para ${videoId}`,
              detail: 'El próximo play relanzará el análisis desde Modal',
            },
          ]);
          this.refreshAll(true);
        },
        error: () => {
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'CACHE',
              level: 'ERROR',
              message: `No se pudo limpiar la caché de ${videoId}`,
            },
          ]);
        },
      });
  }

  copyDiagnosticJson(): void {
    const payload = {
      capturedAt: new Date().toISOString(),
      sseStatus: this.sseStatus,
      inspectedVideoId: this.inspectedVideoId(),
      broker: {
        online: this.brokerOnline(),
        latencyMs: this.brokerLatencyMs(),
        telemetry: this.brokerTelemetry(),
      },
      storage: {
        online: this.storageOnline(),
        latencyMs: this.storageLatencyMs(),
        health: this.storageHealth(),
        videosCount: this.cloudVideos.length,
        datasetClipsCount: this.datasetCount(),
      },
      workerStatus: this.workerStatus,
      recentLogs: this.logs().slice(0, 25),
    };
    navigator.clipboard?.writeText(JSON.stringify(payload, null, 2)).then(() => {
      this.copiedDiag.set(true);
      setTimeout(() => this.copiedDiag.set(false), 2200);
    });
  }

  formatBytes(bytes: number): string {
    if (!bytes || bytes <= 0) {
      return '0 B';
    }
    if (bytes < 1024) {
      return `${bytes} B`;
    }
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(1)} KB`;
    }
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  formatUptime(sec: number | undefined): string {
    if (!sec || sec <= 0) {
      return 'Recién iniciado';
    }
    const hrs = Math.floor(sec / 3600);
    const mins = Math.floor((sec % 3600) / 60);
    const rem = sec % 60;
    if (hrs > 0) {
      return `${hrs}h ${mins}m`;
    }
    if (mins > 0) {
      return `${mins}m ${rem}s`;
    }
    return `${rem}s`;
  }

  formatLogTime(iso: string): string {
    try {
      return new Date(iso).toLocaleTimeString('es-ES', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      });
    } catch {
      return iso;
    }
  }

  formatVideoSec(sec: number): string {
    const total = Math.floor(Math.max(0, sec || 0));
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    const mm = String(m).padStart(2, '0');
    const ss = String(s).padStart(2, '0');
    return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
  }

  private buildSvgLine(values: number[]): string {
    if (values.length === 0) {
      return '';
    }
    const maxV = this.latencyMaxMs();
    const padX = 14;
    const width = 420 - padX * 2;
    const topY = 12;
    const baseY = 124;
    const spanY = baseY - topY;

    const pts = values.map((v, idx) => {
      const x = values.length === 1 ? padX + width / 2 : padX + (idx / (values.length - 1)) * width;
      const y = baseY - Math.min(1, Math.max(0, v / maxV)) * spanY;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    return `M ${pts.join(' L ')}`;
  }

  private buildSvgArea(values: number[]): string {
    if (values.length < 2) {
      return '';
    }
    const line = this.buildSvgLine(values);
    const padX = 14;
    const endX = 420 - padX;
    return `${line} L ${endX},124 L ${padX},124 Z`;
  }

  private prependLogs(incoming: SystemLogEntry[]): void {
    this.logs.update((current) => {
      const merged = [...incoming, ...current];
      const seen = new Set<string>();
      const unique: SystemLogEntry[] = [];
      for (const item of merged) {
        const key = `${item.id}:${item.layer}:${item.message}`;
        if (!seen.has(key)) {
          seen.add(key);
          unique.push(item);
        }
      }
      return unique
        .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())
        .slice(0, 180);
    });
  }
}
