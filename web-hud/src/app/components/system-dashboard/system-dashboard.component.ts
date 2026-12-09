import { CommonModule } from '@angular/common';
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
  BrokerTelemetry,
  CloudVideoItem,
  DatasetClipItem,
  StorageHealth,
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

@Component({
  selector: 'app-system-dashboard',
  standalone: true,
  imports: [CommonModule],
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

  @Output() simulateRequested = new EventEmitter<void>();
  @Output() videosRefreshRequested = new EventEmitter<void>();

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

  readonly datasetCount = signal<number>(0);
  readonly datasetClips = signal<DatasetClipItem[]>([]);

  readonly logs = signal<SystemLogEntry[]>([]);
  readonly selectedLayer = signal<string>('ALL');
  readonly layerFilters = ['ALL', 'AI', 'WORKER', 'BROKER', 'SSE', 'CACHE', 'STORAGE'];

  readonly endpoints = this.eventStream.getEndpointsInfo();

  readonly filteredLogs = computed(() => {
    const filter = this.selectedLayer();
    const all = this.logs();
    if (filter === 'ALL') {
      return all;
    }
    return all.filter((entry) => (entry.layer || '').toUpperCase() === filter);
  });

  readonly cachedVideosEntries = computed(() => {
    const map = this.brokerTelemetry()?.cachedVideos || {};
    return Object.entries(map).map(([videoId, count]) => ({ videoId, count }));
  });

  readonly totalStorageBytes = computed(() =>
    this.cloudVideos.reduce((acc, item) => acc + (item.sizeBytes || 0), 0)
  );

  readonly parsedClips = computed<ParsedClipMeta[]>(() =>
    this.datasetClips().slice(0, 12).map((clip) => {
      // Formato: <vid>_<ts*100>_<chung|hong>_p<delta>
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
    // Escuchar logs en vivo emitidos por SSE desde event-broker + eventos locales del HUD
    this.eventStream.sysLog$
      .pipe(takeUntil(this.destroy$))
      .subscribe((entry) => this.prependLogs([entry]));

    // Si el broker aún no emitió sys_log (ej. versión previa), también reflejar técnicas/estados en vivo
    this.eventStream.eventos$
      .pipe(takeUntil(this.destroy$))
      .subscribe((ev) => {
        this.prependLogs([
          {
            id: Date.now() + Math.floor(Math.random() * 1000),
            timestamp: new Date().toISOString(),
            layer: 'AI',
            level: 'OK',
            message: `${ev.competidor} +${ev.puntos} · ${ev.tecnica} (t=${ev.timestampVideo}s)`,
            detail: ev.explicacion,
          },
        ]);
      });

    this.refreshAll();

    interval(12000)
      .pipe(takeUntil(this.destroy$))
      .subscribe(() => {
        if (this.autoRefresh()) {
          this.refreshAll(true);
        }
      });
  }

  ngOnDestroy(): void {
    this.destroy$.next();
    this.destroy$.complete();
  }

  refreshAll(silent = false): void {
    if (!silent) {
      this.loading.set(true);
    }

    const tBroker = performance.now();
    const tStorage = performance.now();

    const brokerReq$ = this.eventStream.getBrokerTelemetry().pipe(
      catchError(() =>
        // Fallback suave a /health si Render aún está desplegando /telemetry
        this.eventStream.getBrokerHealth().pipe(
          catchError(() => of(null))
        )
      )
    );

    const logsReq$ = this.eventStream.getBrokerLogs().pipe(
      catchError(() => of(null as SystemLogEntry[] | null))
    );

    const storageReq$ = this.eventStream.getStorageHealth().pipe(
      catchError(() => of(null))
    );

    const datasetReq$ = this.eventStream.getDatasetClips().pipe(
      catchError(() => of(null))
    );

    forkJoin({
      broker: brokerReq$,
      logs: logsReq$,
      storage: storageReq$,
      dataset: datasetReq$,
    })
      .pipe(takeUntil(this.destroy$))
      .subscribe(({ broker, logs, storage, dataset }) => {
        const now = performance.now();
        this.loading.set(false);
        this.lastUpdatedAt.set(
          new Date().toLocaleTimeString('es-ES', {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          })
        );

        if (broker) {
          this.brokerOnline.set(true);
          this.brokerLatencyMs.set(Math.round(now - tBroker));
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

        if (storage) {
          this.storageOnline.set(true);
          this.storageLatencyMs.set(Math.round(now - tStorage));
          this.storageHealth.set(storage);
        } else {
          this.storageOnline.set(false);
          this.storageLatencyMs.set(null);
        }

        if (dataset) {
          this.datasetCount.set(dataset.count || 0);
          this.datasetClips.set(dataset.clips || []);
        }

        if (logs && logs.length > 0) {
          this.prependLogs(logs);
        } else if (!silent) {
          this.prependLogs([
            {
              id: Date.now(),
              timestamp: new Date().toISOString(),
              layer: 'STORAGE',
              level: storage ? 'OK' : 'WARN',
              message: storage
                ? `Health check OK · Broker ${this.brokerLatencyMs() ?? '-'}ms · Storage ${this.storageLatencyMs() ?? '-'}ms`
                : 'Health check completado con advertencias de conectividad',
              detail: `Clips IA en /dataset: ${this.datasetCount()} · Videos .mp4: ${this.cloudVideos.length}`,
            },
          ]);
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

  clearVisibleLogs(): void {
    this.logs.set([]);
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
      currentVideoId: this.currentVideoId,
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
    const safe = Math.max(0, sec || 0);
    const m = Math.floor(safe / 60);
    const s = Math.floor(safe % 60);
    const cs = Math.floor((safe - Math.floor(safe)) * 100);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${String(cs).padStart(2, '0')}`;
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
