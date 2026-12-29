# Arquitectura y Componentes

## Diagrama General

```text
                       ┌──────────────────────────────────────────────┐
                       │  Capa 1 · web-hud (Vercel / Angular 18)      │
                       │  Cinema HUD (espectador) + #dashboard (dev)  │
                       └───────┬──────────────────────┬───────────────┘
                               │                      │
         SSE eventos/sesión    │                      │ Lectura pública (RLS):
         (+logs en #dashboard) │                      │ stats + corridas IA
                               ▼                      ▼
┌──────────────────────────────────────────┐   ┌───────────────────────────────────┐
│  Capa 2 · event-broker (Render WebFlux)  │   │  Supabase (PostgreSQL + Storage)  │
│  - SSE /stream (eventSink + logSink)     │   │  - tkd_clips (privada RLS)        │
│  - Caché VOD (TTL 30m, LRU, ETag 304)    │   │  - tkd_dataset_stats / model_runs │
│  - Sesiones, feedback humano y logs      │   │  - Bucket tkd-dataset (.npz/.pt)  │
└───────────────────┬──────────────────────┘   └─────────────▲─────────────────────┘
                    │                                        │
        GET /sesion (ETag 304)                  Push clips/etiquetas + Sync modelo
        POST /api/eventos + /worker/status                   │
        GET /feedback (Auto-Learn)                           │
                    ▼                                        │
┌──────────────────────────────────────────┐   ┌─────────────┴─────────────────────┐
│  Capa 3 · vision-worker (Mac / PC local) │   │  GitHub Actions (train-action-net)│
│  - yt-dlp + OpenCV + YOLOv8n-Pose        │   │  - Pull humanos + auto-verificados│
│  - ScoreDigitCNN + TkdTemporalNet v2     │   │  - Entrenamiento balanceado CPU   │
│  - Auto-sync de clips y modelos          │   │  - Quality Gate (>=88% + tests)   │
└──────────────────────────────────────────┘   └───────────────────────────────────┘
```

*(Capa opcional: `vision-worker/modal_worker.py` en **Modal** solo se requiere si quieres subir y analizar archivos `.mp4` directos en la nube; no afecta el flujo YouTube ni el entrenamiento automático.)*

---

## Dependencias entre Capas

- **Flujo YouTube en vivo / VOD:** depende solo de **Vercel (`web-hud`) + Render (`event-broker`) + Worker local (`detector.py`)**.
- **Dataset y entrenamiento automático IA:** depende de **Worker / Minero local + Supabase + GitHub Actions (`train-action-net`)**.
- **Aislamiento de clientes:** los espectadores del Cinema HUD solo reciben eventos de combate (sin logs internos ni llamadas a Modal) para mantener bajo consumo de CPU y red.

---

## 1. Frontend (`web-hud/`)

- **Cinema HUD (`100vw × 100vh`):** video a pantalla completa, barra superior con auto-ocultado (~3.4 s) y marcador olímpico compacto `CHUNG | HONG` con 5 indicadores de faltas, pulso de puntaje y barra de ventaja.
- **Tarjeta lower-third única:** muestra 1 acción a la vez con cola legible (tiempo mínimo de lectura), siluetas SVG limpias, sin nombres coreanos ni números de artículos del reglamento, y faltas unificadas como **`Falta`**.
- **Sincronización VOD:** orden cronológico por `timestampVideo`, reconciliación automática al hacer *seek*, hidratación silenciosa de eventos previos desde caché y formato limpio `H:MM:SS` / `MM:SS`.
- **Dashboard (`#dashboard`, carga diferida `@defer`):** separado en 4 pestañas:
  1. **Estado & Combate** (salud de servicios, marcador y timeline)
  2. **Centro IA** (métricas en vivo desde Supabase: clips totales, desglose por clase, historial de precisión)
  3. **Trazas & Errores** (logs filtrables por severidad, capa y búsqueda)
  4. **Controles & Videos** (calibración de sync, perfil de marcador, `.mp4` opcional)
- **Atajos de teclado:** `F` pantalla completa · `J` Jugadas y Stats · `R` Guía de puntajes · `T` Vista TV · `Esc` cerrar paneles.

---

## 2. Event Broker (`event-broker/` · `/api/eventos`)

| Endpoint | Método | Función |
| :--- | :---: | :--- |
| `/stream` | `GET` | Stream SSE en vivo (`tecnica`, `worker_status`, `sesion`). Soporta `?includeLogs=true` (solo `#dashboard`), `?videoId=` y `Last-Event-ID`. |
| `/sesion` | `POST` / `GET` | Sincroniza URL, `startSeconds`, `scoreboardProfile` y `forceReanalyze`. `GET` soporta `ETag`/`304`. |
| `/cache/{videoId}` | `GET` / `DELETE` | Caché VOD (TTL 30 min, LRU máx. 25 videos, `ETag`/`304`) o limpieza manual (`X-Admin-Key`). |
| `/` y `/test` | `POST` | Ingesta de técnicas desde el worker (con deduplicación) y eventos de prueba. |
| `/worker/status` y `/worker/log` | `POST` / `GET` | Estado en vivo del worker e ingesta de logs hacia `logSink`. |
| `/feedback` | `POST` / `GET` | Correcciones humanas desde el HUD expuestas incrementalmente (`?sinceId=`) al worker. |
| `/health`, `/telemetry`, `/logs` | `GET` | Salud del servicio, métricas de clientes/caché y últimos logs (`Cache-Control: no-store`). |

---

## 3. Motor de Visión Artificial e IA (`vision-worker/`)

- **Red 1 · `ScoreDigitCNN` (`digit_ocr.py` / `models/digit_cnn.pt`):** CNN 2D compacta (~25K parámetros, 121 KB, <0.4 ms en CPU) para leer marcadores oficiales WT verticales y Daedo Chile horizontales.
- **Red 2 · `YOLOv8n-Pose` + `ByteTrack` (`detector.py` / `action_net.py`):** se ejecuta en batch sobre la ventana retroactiva (~2.6 s o 5.2 s en `+1`) solo cuando cambia el marcador, con estabilización anti-swap `CHUNG ↔ HONG` y detección de brazo levantado del árbitro.
- **Red 3 · `TkdTemporalNet` v2 (`action_net.py` / `models/tkd_action_net.pt`):** Multi-Scale 1D-CNN + Squeeze-and-Excitation + BiGRU de 2 capas + Atención Temporal sobre 68 canales biomecánicos en 32 pasos temporales (~210K parámetros, ~1–3 ms en CPU).
- **Reglas de puntaje WT vigentes (`wt_rules.py`):**
  - `+1`: **`Falta`** (prioridad absoluta si el árbitro levanta el brazo o sube el contador) o **`Puño al peto`** (solo con extensión clara de muñeca y sin falta).
  - `+2`: **`Patada al peto`** (no existe *Puño + falta*).
  - `+3`: **`Patada a la cabeza`** (o `Patada al peto + falta`).
  - `+4`: **`Patada con giro al peto`** (`+2` base + `+2` giro) o **`Combinación`** sin giro.
  - `+5`: **`Combinación`** (`+2` peto + `+3` cabeza) o `Patada con giro + falta`.
  - `+6`: **`Patada con giro a la cabeza`** (`+3` base + `+3` giro) o **`Combinación`** sin giro.
