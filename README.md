# tkd-stream-poc 🥋

Plataforma interactiva de transmisión deportiva para **Taekwondo WT (Kyorugi · Best-of-3)** que analiza combates de YouTube (VOD / Live) o archivos `.mp4` mediante visión artificial + redes neuronales ligeras en CPU, valida cada acción contra el **Reglamento Oficial de World Taekwondo (WT)** y despliega un **HUD broadcast a pantalla completa** con marcador olímpico, avatares animados de técnicas y estadísticas en tiempo real.

---

## Estado Actual de la PoC

| Capa | Servicio / Tecnología | Estado | Notas clave |
| :--- | :--- | :--- | :--- |
| **Capa 1 · Frontend** | **Vercel** · Angular 18 (`web-hud/`, rama `main`) | **Operativo** | `https://tkd-stream-poc.vercel.app` (Modo Cine + `#dashboard` *lazy* con `@defer`, loop VOD fuera de `NgZone`, botón **Forzar reanálisis**, `Cache-Control` optimizado). |
| **Capa 2 · Event Broker** | **Render** · Spring Boot 3.3.5 WebFlux (`event-broker/`) | **Operativo** | `https://tkd-event-broker.onrender.com` (SSE separado para espectadores vs logs de `#dashboard`, caché VOD con **TTL 30 min + LRU**, invalidación por perfil/`forceReanalyze` y `ETag`/`304`). |
| **Capa 3 · Worker IA (YouTube)** | **Local** (macOS / Windows · Python 3.11 + `yt-dlp`) | **Operativo** | Evita bloqueos de YouTube en IPs cloud; usa `SessionWatcher` con keep-alive + `ETag`/`304` y aprendizaje continuo acotado/diferido. |
| **Capa 4 · Worker & Storage `.mp4`** | **Modal** (`vision-worker/modal_worker.py`, `v30`) | **Desplegado · verificar workspace** | Código `v30` actualizado (OpenVINO, Range 206 sin recarga bloqueante de volumen, `/dataset` paginado). Si devuelve `404 workspace ... is disabled`, reactivar el workspace en `https://modal.com/settings`. |
| **IA · Redes Neuronales** | `YOLOv8n-Pose` + `ScoreDigitCNN` + `TkdTemporalNet` v2 | **Entrenado (`val_acc=99.2%`)** | `models/tkd_action_net.pt` (941 KB, reentrenado con 30 clips reales verificados + augmentation) y `models/digit_cnn.pt` (121 KB, <0.4 ms/dígito). |
| **CI/CD** | GitHub Actions (`.github/workflows/`) | **Operativo** | 3 pipelines aislados con filtros `paths:`, `concurrency: cancel-in-progress` y cachés (Maven, npm, pip). |

---

## Arquitectura y Dependencias entre Componentes

```text
                       ┌─────────────────────────────────────────────┐
                       │  Capa 1 · web-hud (Vercel / Angular 18)     │
                       │  Cinema HUD (espectador) + #dashboard (dev) │
                       └──────────────┬───────────────┬──────────────┘
                                      │               │
                 SSE eventos/sesión   │               │ Solo #dashboard / .mp4:
                 (+logs en #dashboard)│               │ /videos, /dataset, /health
                                      ▼               ▼
┌─────────────────────────────────────────┐     ┌─────────────────────────────────────────┐
│  Capa 2 · event-broker (Render WebFlux) │     │  Capa 4 · modal_worker.py (Modal Cloud) │
│  - SSE /stream (eventSink + logSink)    │────▶│  - trigger_analysis (webhook .mp4)      │
│  - Caché VOD (TTL 30m, LRU, ETag 304)   │     │  - CombatAnalyzer (OpenVINO 6 vCPU)     │
│  - Sesiones, feedback humano y logs     │◀────│  - video_api (FastAPI + Modal Volume)   │
└───────────────────┬─────────────────────┘     │  - retrain_action_net_cloud             │
                    │                           └─────────────────────────────────────────┘
        GET /sesion (ETag 304)
        POST /api/eventos + /worker/status + /worker/log
        GET /feedback (Auto-Learn)
                    ▼
┌─────────────────────────────────────────┐
│  Capa 3 · vision-worker (PC / Mac local)│
│  - yt-dlp + OpenCV + YOLOv8-Pose        │
│  - ScoreDigitCNN + TkdTemporalNet v2    │
│  - ContinuousFeedbackLearner            │
└─────────────────────────────────────────┘
```

### ¿Qué depende de qué?
- **Flujo YouTube VOD / Live (modo recomendado):** depende únicamente de **Vercel (`web-hud`) + Render (`event-broker`) + Worker local (`detector.py`)**. **No depende de Modal**; si Modal está pausado o deshabilitado, YouTube sigue funcionando al 100%.
- **Flujo `.mp4` en la nube y Dataset IA en `#dashboard`:** depende de **Vercel (`web-hud`) + Render (`event-broker`) + Modal (`modal_worker.py`)**. Render invoca `trigger_analysis` cuando cargas un `.mp4` (requiere `WORKER_WEBHOOK_URL` configurada en Render), y `#dashboard` consulta `video_api` (`environment.prod.ts` → `videoApiUrl`).
- **Aprendizaje continuo local:** depende de **Worker local + Render (`/api/eventos/feedback`)**. Si corriges técnicas desde el HUD/Dashboard, el worker las empareja con sus clips en `vision-worker/dataset/`, reentrena cuando está en pausa y recarga pesos en caliente (*hot-reload*).
- **Aislamiento de clientes:** los espectadores del Cinema HUD solo abren SSE a Render (sin `sys_log`) y no llaman a Modal al cargar la página, evitando despertares innecesarios y consumo excesivo de CPU/red en el navegador.

---

## Estructura del Monorepo

```text
tkd-stream-poc/
├── .github/workflows/             # CI por módulo + entrenamiento automático IA
│   ├── event-broker-ci.yml        # Java 17 + Maven (caché maven + mvn test)
│   ├── web-hud-ci.yml             # Node 22 + Angular production build
│   ├── vision-worker-ci.yml       # Python 3.11 + CPU PyTorch + py_compile + tests
│   └── train-action-net.yml       # Entrenamiento semanal/manual desde Supabase + quality gate
├── event-broker/                  # Java 17 + Spring Boot 3.3.5 WebFlux (Render)
├── web-hud/                       # Angular 18 standalone (Vercel · Cinema HUD + #dashboard)
│   └── src/app/
│       ├── components/technique-avatar/   # Tarjeta broadcast lower-third con siluetas SVG
│       ├── components/system-dashboard/   # Dashboard por pestañas (Estado, Centro IA, Trazas, Controles)
│       ├── services/event-stream.service.ts
│       └── data/wt-rules.ts               # Tipos de técnica y puntajes oficiales (+4 giro peto, +6 giro cara)
├── vision-worker/                 # Python 3.11 + YOLOv8-Pose + ByteTrack + TkdTemporalNet v2
│   ├── detector.py                # Pipeline principal (marcador, árbitro, auto-etiquetado, sync Supabase)
│   ├── action_net.py              # TkdTemporalNet v2 + cinemática + oráculo automático anti-IVR
│   ├── digit_ocr.py               # ScoreDigitCNN neuronal en PyTorch (<0.4 ms)
│   ├── wt_rules.py                # Reglas de puntaje WT (+4 giro peto, +6 giro cabeza, faltas)
│   ├── continuous_learner.py      # Aprendizaje continuo local + recarga en caliente desde Supabase
│   ├── dataset_store.py           # Sincronización incremental de clips y modelos con Supabase
│   ├── mine_dataset.py            # Minero por lote, playlists/canales y auto-discover YouTube
│   ├── label_clips.py             # Etiquetador visual opcional con autoguardado local + Supabase
│   ├── train_action_net.py        # Entrenamiento/fine-tuning de TkdTemporalNet v2
│   ├── modal_worker.py            # Worker serverless OpenVINO + FastAPI video_api en Modal (opcional)
│   ├── supabase_schema.sql        # Esquema SQL + políticas RLS de Supabase
│   ├── models/                    # Pesos entrenados (tkd_action_net.pt, digit_cnn.pt)
│   └── test_detector.py           # Suite de pruebas unitarias
└── scripts/                       # Lanzadores 1-clic (macOS .command / Windows .bat)
    ├── desplegar_todo.command     # Orquestador 1-clic macOS (tests, push, CI y health check)
    ├── desplegar_todo.bat         # Orquestador 1-clic Windows
    ├── iniciar_youtube_worker.command  # Worker local YouTube en vivo (macOS)
    ├── iniciar_youtube_worker.bat      # Worker local YouTube en vivo (Windows)
    ├── minar_dataset.command      # Auto-discover de transmisiones largas -> Supabase (macOS)
    ├── minar_clases_raras.command # Cazador rápido solo de giros (+4/+6), combos y puños (macOS)
    └── etiquetar_dataset.command  # Etiquetador visual opcional con autoguardado (macOS)
```

---

## Funciones Principales por Componente

### 1. Frontend (`web-hud/`)
- **Cinema HUD (`100vw × 100vh`):** video a pantalla completa, barra superior *frosted glass* con auto-ocultado (~3.4 s), marcador olímpico flotante `CHUNG vs HONG` con 5 indicadores de *Gam-jeom*, pulso de puntaje y barra de ventaja.
- **Avatares SVG y Timeline Interactivo:** siluetas animadas sobre tatami octogonal WT (soporta intercambios simultáneos apilados), barra de hitos con tarjetas *hover* para saltar al impacto (`-1.5 s`), drawer lateral **Jugadas** con estadísticas comparativas y modal interactivo del **Reglamento WT** con previsualización de avatares.
- **Controles de frescura y rendimiento:** botón **Forzar reanálisis sin caché** (`forceReanalyze: true`), invalidación automática al cambiar `scoreboardProfile`, carga diferida (`@defer`) de `#dashboard`, bucle de sincronización VOD fuera de `NgZone` (0 ciclos en pausa/pestaña oculta) y polling del Dashboard consciente de pestaña y visibilidad (`document.hidden`).
- **Atajos de teclado:** `F` pantalla completa · `J` Jugadas y Stats · `R` Reglamento WT · `T` Vista TV · `Esc` cerrar overlays.

### 2. Event Broker (`event-broker/` · `/api/eventos`)
| Endpoint | Método | Función |
| :--- | :---: | :--- |
| `/stream` | `GET` | Stream SSE en vivo (`tecnica`, `worker_status`, `sesion`). Soporta `?includeLogs=true` (solo `#dashboard`), `?videoId=` y `Last-Event-ID`. |
| `/sesion` | `POST` / `GET` | Sincroniza URL, `startSeconds`, `scoreboardProfile` y `forceReanalyze`. Invalida caché automáticamente si cambia el perfil o se fuerza reanálisis. `GET` soporta `ETag`/`304`. |
| `/cache/{videoId}` | `GET` / `DELETE` | Devuelve eventos cacheados (TTL 30 min, LRU máx. 25 videos, `?since=` y `ETag`/`304`) o limpia caché manualmente (`X-Admin-Key` si está configurada). |
| `/` y `/test` | `POST` | Ingesta de técnicas desde el worker (con deduplicación en caché VOD) y disparo de eventos simulados. |
| `/worker/status` y `/worker/log` | `POST` / `GET` | Estado en vivo del worker (`IDLE`, `LOCAL`, `STARTING_GPU`, `ANALYZING`, `CACHED`, `DONE`, `ERROR`) e ingesta de lotes de logs hacia `logSink`. |
| `/feedback` | `POST` / `GET` | Registra correcciones humanas o solicitud manual de reentrenamiento y las expone incrementalmente (`?sinceId=`) al worker. |
| `/health`, `/telemetry`, `/logs` | `GET` | Salud del servicio, métricas (clientes SSE/logs, TTL, perfiles cacheados) y últimos logs (`?limit=`). Todos los endpoints dinámicos responden con `Cache-Control: no-store`. |

### 3. Motor de Visión Artificial e IA (`vision-worker/`)
- **Red 1 · `ScoreDigitCNN` (`digit_ocr.py` / `models/digit_cnn.pt`):** CNN 2D compacta (~25K parámetros, 121 KB, <0.4 ms en CPU) para leer dígitos del marcador electrónico sin requerir Tesseract (con soporte opcional de `tesserocr`/`pytesseract`).
- **Red 2 · `YOLOv8n-Pose` + `ByteTrack` + Anti-Swap (`detector.py` / `action_net.py`):** se ejecuta de forma retroactiva (~28 frames) solo cuando el marcador confirma un cambio estable, con zoom dinámico, inferencia en batch (OpenVINO en Modal) y estabilización anti-intercambio `CHUNG ↔ HONG` + detección de brazo levantado del árbitro (*Gam-jeom*).
- **Red 3 · `TkdTemporalNet` v2 (`action_net.py` / `models/tkd_action_net.pt`):** Multi-Scale 1D-CNN (`k=3, 5, 7`) + Squeeze-and-Excitation + BiGRU de 2 capas + Atención Temporal Dual sobre 68 canales biomecánicos en 32 pasos temporales (~210K parámetros, 941 KB, ~1–3 ms en CPU). Clasifica 6 clases (`DIRECT_BODY`, `DIRECT_HEAD`, `SPIN_BODY`, `SPIN_HEAD`, `COMBO`, `PUNCH`).
- **Fusión con Reglamento Oficial WT (`wt_rules.py`):** combina red neuronal + cinemática + delta del marcador oficial para clasificar con precisión Art. 11, 12, 14 y 15 WT (+1 puño / *Gam-jeom*, +2 peto, +3 cabeza, +4 giro peto, +5/+6 giro cabeza, combos y *Point Gap*).
- **Aprendizaje Continuo (`continuous_learner.py`):** deduplicación temporal y biomecánica, índice de clips en memoria, tope local de 250 clips (nunca borra clips etiquetados por humanos), cooldown de 5 min, reentrenamiento diferido mientras hay combate en vivo (máx. 2 hilos CPU) y *hot-reload*.

### 4. Serverless y Storage `.mp4` (`vision-worker/modal_worker.py`)
- **`trigger_analysis` (`POST`):** webhook llamado por Render para lanzar `CombatAnalyzer.analyze.spawn(...)` en segundo plano.
- **`CombatAnalyzer` (6 vCPU OpenVINO):** precarga `YOLOv8n-Pose` OpenVINO y `TkdTemporalNet` en `@modal.enter()`, analiza videos desde Modal Volume sin descargas HTTP y envía eventos a Render.
- **`video_api` (FastAPI + Modal Volume):** subida paralela por bloques de 4 MB (`os.pwrite` + remux `ffmpeg -movflags +faststart`), streaming Range 206 de 8 MB (sin recargar volumen en cada chunk), listado `/videos`, gestión paginada `/dataset?limit=24&offset=0`, descarga de miniaturas con caché `immutable`, limpieza automática de temporales `.part` y `retrain_action_net_cloud`.

---

## Cómo Desplegar Cada Componente

### Opción Rápida — Todo-en-Uno (1 solo comando / doble clic)
Ejecuta un único archivo que valida las capas modificadas, reentrena `TkdTemporalNet` si actualizaste `dataset/labels.json`, hace `commit + push` (disparando Vercel, Render y CI), despliega Modal si cambió `vision-worker/` y comprueba la salud en vivo de las 4 capas:

- **macOS (Terminal o doble clic en Finder):**
  ```zsh
  ./scripts/desplegar_todo.command                  # Flujo automático completo
  ./scripts/desplegar_todo.command "Mi mejora"      # Con mensaje de commit directo
  ./scripts/desplegar_todo.command --retrain        # Fuerza reentrenamiento IA + deploy
  ./scripts/desplegar_todo.command --modal          # Fuerza deploy en Modal
  ./scripts/desplegar_todo.command --check-only     # Solo pruebas locales + health check en vivo
  ```
- **Windows:**
  ```powershell
  .\scripts\desplegar_todo.bat
  ```

### 1. Frontend (`web-hud/` en Vercel)
- **Despliegue automático:** conectado a GitHub (rama `main`, Root Directory: `web-hud`).
- **Optimización en [vercel.json](web-hud/vercel.json):** usa `npm install --no-audit --no-fund --prefer-offline`, omite builds si el commit no toca `web-hud/` (`ignoreCommand`) y aplica `Cache-Control: no-cache, no-store, must-revalidate` en `/index.html` + `immutable` en assets con hash.
- **Variables / Endpoints:** definidos en [environment.prod.ts](web-hud/src/environments/environment.prod.ts) (`apiUrl` apuntando a Render y `videoApiUrl` apuntando a Modal).

### 2. Event Broker (`event-broker/` en Render)
- **Despliegue automático:** servicio Docker conectado a GitHub (rama `main`, Root Directory: `event-broker`, [Dockerfile](event-broker/Dockerfile) multi-stage Maven 3.9 + Temurin 17 JRE Alpine).
- **Variables de entorno en Render:**
  - `ALLOWED_ORIGINS`: URL del frontend en Vercel (ej. `https://tkd-stream-poc.vercel.app,http://localhost:4200`).
  - `BROKER_PUBLIC_URL`: `https://tkd-event-broker.onrender.com`.
  - `WORKER_WEBHOOK_URL`: URL de `trigger_analysis` en Modal (opcional; necesaria solo para analizar `.mp4` en la nube).
  - `WORKER_WEBHOOK_SECRET`: secreto compartido con `tkd-worker-secrets` en Modal (opcional).
  - `APP_ADMIN_API_KEY` / `app.admin.api-key`: clave para `DELETE /cache/{videoId}` (opcional).
  - `APP_CACHE_VOD_TTL_MS` / `app.cache.vod-ttl-ms`: TTL de la caché VOD en ms (por defecto `1800000` = 30 min).

### 3. Worker & Storage `.mp4` (`vision-worker/modal_worker.py` en Modal)
Requiere una cuenta activa en Modal (`https://modal.com`). Desde la carpeta `vision-worker/`:

```zsh
cd ~/Documents/GitHub/tkd-stream-poc/vision-worker

# 1) Autenticar una vez por equipo (abre el navegador):
./venv/bin/python -m modal token new

# 2) Desplegar app, volumen, video_api y pesos actuales de models/:
./venv/bin/python -m modal deploy modal_worker.py

# 3) Verificar versión desplegada y salud del endpoint:
./venv/bin/python -m modal app history tkd-vision-worker
curl -i "https://bastiantobar--tkd-vision-worker-video-api.us-east.modal.run/health"
curl -i "https://bastiantobar--tkd-vision-worker-video-api.us-east.modal.run/dataset?limit=5&offset=0"
```

> **Solución de problemas en Modal:** si `curl` responde `HTTP 404 — modal-http: workspace ... is disabled`, el código ya está subido pero el workspace está pausado/sin créditos en Modal. Entra a **https://modal.com/settings** para reactivar el workspace; al reactivarlo, la versión desplegada volverá a responder sin necesidad de redesplegar.

### 4. Worker IA Local para YouTube (macOS / Windows)
Conecta tu equipo al broker en Render para analizar enlaces de YouTube sin bloqueos de IP cloud:

- **macOS (Terminal o doble clic en Finder):**
  ```zsh
  ./scripts/iniciar_youtube_worker.command
  ```
- **Windows:**
  ```powershell
  .\scripts\iniciar_youtube_worker.bat
  ```

---

## Desarrollo Local y Requisitos Previos

- **Python 3.11+** (`vision-worker/venv`) + **Deno** (recomendado para extracción JS de YouTube en `yt-dlp`)
- **Java 17 (JDK 17)** + **Apache Maven 3.9+** (solo para `event-broker` local)
- **Node.js 22 LTS** + **npm** (solo para `web-hud` local)

### Instalación rápida
```zsh
# 1) vision-worker (macOS / Linux)
cd vision-worker
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt "yt-dlp[default]" modal

# 2) web-hud
cd ../web-hud
npm install --no-audit --no-fund --prefer-offline

# 3) event-broker
cd ../event-broker
mvn test
```

### Levantar los 3 servicios en local (3 terminales)
1. **Event Broker (`http://localhost:8080`):**
   ```zsh
   cd event-broker && mvn spring-boot:run
   ```
2. **Frontend HUD (`http://localhost:4200` y `#dashboard`):**
   ```zsh
   cd web-hud && npm start
   ```
3. **Vision Worker (`vision-worker/`):**
   ```zsh
   cd vision-worker
   # Modo automático siguiendo el link cargado en web-hud local:
   ./venv/bin/python detector.py --endpoint http://localhost:8080/api/eventos --skip 2
   # Video/Live específico con ventana OpenCV:
   ./venv/bin/python detector.py --url "<URL_YOUTUBE_O_MP4>" --cookies-browser chrome --show
   ```

> **Seguridad:** `**/cookies.txt`, `**/.DS_Store` y `vision-worker/dataset/` están excluidos en `.gitignore`.

---

## Reentrenamiento de `TkdTemporalNet` v2 y Verificación

### Etiquetar clips reales y reentrenar localmente (~1 min en CPU)
```zsh
cd vision-worker

# (Opcional) Generar etiquetador visual HTML de tus clips capturados:
./venv/bin/python label_clips.py --clips ./dataset --out labeler.html

# Reentrenar con clips reales verificados en dataset/labels.json:
./venv/bin/python train_action_net.py --dataset ./dataset --labels ./dataset/labels.json --out models/tkd_action_net.pt --synthetic 360 --epochs 28
```

### Verificación de pruebas y builds
- **Python (`vision-worker`):**
  ```zsh
  cd vision-worker
  ./venv/bin/python -m py_compile detector.py action_net.py wt_rules.py digit_ocr.py continuous_learner.py train_action_net.py modal_worker.py test_detector.py
  ./venv/bin/python test_detector.py
  ```
- **Spring Boot (`event-broker`):**
  ```zsh
  cd event-broker && mvn test -B
  ```
- **Angular (`web-hud`):**
  ```zsh
  cd web-hud && npm run build
  ```
