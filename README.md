# tkd-stream-poc 🥋

Plataforma interactiva de transmisión deportiva para **Taekwondo WT (Kyorugi · Best-of-3)** que analiza combates de YouTube (VOD / Live) o archivos `.mp4` mediante visión artificial + red neuronal temporal, valida cada acción contra el **Reglamento Oficial de World Taekwondo (WT)** y despliega un **HUD broadcast a pantalla completa** con marcador olímpico, avatares animados de técnicas y estadísticas en tiempo real para espectadores.

---

## Arquitectura del Monorepo

```text
tkd-stream-poc/
├── vision-worker/                 # Python 3.11 + YOLOv8-Pose + ByteTrack + TkdTemporalNet v2 + OpenCV + yt-dlp
│   ├── detector.py                # Pipeline principal (zoom dinámico, batch YOLO, OCR marcador, sync remoto)
│   ├── action_net.py              # TkdTemporalNet v2 (CNN+SE+BiGRU+Attn, 68 canales) + cinemática y anti-swap
│   ├── wt_rules.py                # Reglamento oficial World Taekwondo (Art. 11, 12, 14 y 15)
│   ├── digit_ocr.py               # ScoreDigitCNN neuronal en PyTorch (<0.4 ms, sin depender de Tesseract)
│   ├── continuous_learner.py      # Aprendizaje continuo con deduplicación y hot-reload de pesos
│   ├── train_action_net.py        # Entrenamiento/fine-tuning local o en nube de TkdTemporalNet v2
│   ├── modal_worker.py            # Worker serverless + Storage .mp4 en Modal Volume
│   ├── models/                    # Pesos entrenados (tkd_action_net.pt, digit_cnn.pt)
│   └── test_detector.py           # Suite de pruebas unitarias del worker y la red temporal
├── event-broker/                  # Java 17 + Spring Boot 3.3.5 WebFlux (POST eventos, SSE, caché VOD y sesiones)
├── web-hud/                       # Angular 18 standalone (Cinema HUD 100vw×100vh + Dashboard #dashboard)
│   └── src/app/
│       ├── components/technique-avatar/   # Avatares SVG animados sobre tatami octogonal WT
│       ├── components/system-dashboard/   # Centro de control dev (telemetría, logs, sync, MP4, Dataset IA)
│       └── data/wt-rules.ts               # Guía reglamentaria WT y metadatos coreano/español
├── iniciar_youtube_worker.command # Lanzador macOS (doble clic o Terminal) conectado a producción
└── iniciar_youtube_worker.bat     # Lanzador Windows conectado a producción
```

### Despliegue en Producción (Arquitectura Híbrida)

| Capa | Servicio | URL / Rol |
| :--- | :--- | :--- |
| **Capa 1 · Frontend** | **Vercel** (`web-hud/`, rama `main`) | `https://tkd-stream-poc.vercel.app` (Cinema HUD + `#dashboard`) |
| **Capa 2 · Event Broker** | **Render** (`event-broker/`, WebFlux) | `https://tkd-event-broker.onrender.com` (SSE en tiempo real, sesiones y caché VOD) |
| **Capa 3 · Worker IA (YouTube)** | **Local** (macOS / Windows) | Evita bloqueos de YouTube en IPs cloud; escucha `/api/eventos/sesion` y publica a Render |
| **Capa 4 · Worker & Storage `.mp4`** | **Modal** (`modal_worker.py`) | Procesamiento OpenVINO + almacenamiento `.mp4` y dataset en Modal Volume |

---

## Funcionalidades Principales

### 1. Experiencia Broadcast a Pantalla Completa (`web-hud/`)
- **Modo Cine `100vw × 100vh` (estilo Apple TV+):** el video ocupa todo el ancho y alto del navegador; la barra superior (*frosted glass*) se oculta automáticamente tras ~3.4 s de inactividad del cursor mientras reproduces el combate.
- **Marcador Olímpico Flotante (estilo OBS París 2024):** píldora flotante centrada con `CHUNG` (azul) vs `HONG` (rojo), **5 indicadores de *Gam-jeom*** por competidor (alerta visual en 4–5 faltas), destello animado del puntaje (`+2/+3/+4/+5/+6`), reloj tabular y barra de impulso/ventaja.
- **Avatares Animados de Técnicas en la Esquina Inferior:** siluetas SVG estilizadas con *dobok*, cinturón negro animado, peto y casco metálicos sobre el **tatami octogonal oficial WT**, estelas de movimiento y zona de impacto pulsante para cada acción (patada al peto, cabeza, giros 180°/360°, puño, *Gam-jeom* del árbitro y combinaciones). En **intercambios simultáneos** se muestran ambas tarjetas apiladas sin sobrescribirse.
- **Timeline Interactivo + Estadísticas de Combate (estilo UFC Fight Pass):** barra flotante inferior con tarjetas *hover* para saltar al impacto exacto (`-1.5 s`), y drawer lateral **Jugadas** con desglose comparativo `CHUNG vs HONG` (Casco, Peto, Giros Técnicos, Puño/Faltas).
- **Modal Interactivo de Reglamento WT:** tabla oficial de puntajes, formato *Best-of-3*, *Point Gap* y actos prohibidos, con botón **`Ver avatar ▶`** para previsualizar cualquier técnica al instante.
- **Separación limpia Espectador vs Desarrollo:** toda la telemetría de capas, consola de logs, calibración de *offset*, modo Live/Test, biblioteca `.mp4` y etiquetado de Dataset IA viven exclusivamente en **`#dashboard`**.
- **Atajos de teclado:** `F` pantalla completa nativa · `J` Jugadas y Stats · `R` Reglamento WT · `T` Vista TV · `Esc` cerrar overlays.

### 2. Motor de Visión Artificial, Tracking y Red Neuronal (`vision-worker/`)
- **Análisis Retroactivo de Alta Frecuencia:** al detectar un cambio en el marcador oficial electrónico (Daedo / WT), analiza una ventana de **28 frames (~2.6 s)** para clavar `timestampVideo` en el instante real del impacto.
- **Zoom Dinámico Automático + Batch YOLO-Pose:** detecta planos abiertos con 4 keyframes, recorta la zona de combate y ejecuta `YOLOv8-Pose` en batch (`batch=16`, ~2× más rápido), resolviendo oclusiones de atletas superpuestos.
- **Tracking Persistente `ByteTrack` + Estabilizador Anti-Swap:** mantiene IDs continuos durante toda la ventana con votación global HSV/árbitro e interpolación de oclusiones breves (1–3 frames), evitando intercambios `CHUNG ↔ HONG` en clinches y cruces simultáneos.
- **`TkdTemporalNet` v2 (`models/tkd_action_net.pt`):** red neuronal temporal **Multi-Scale 1D-CNN (`k=3, 5, 7`) + Squeeze-and-Excitation + BiGRU de 2 capas + Atención Temporal Dual** sobre **68 canales biomecánicos** (~2.8 ms/clip en CPU) para distinguir patadas directas, giros 180°/360°, devoluciones de misma pierna, encadenamientos alternos (`L ↔ R`) y puños.
- **OCR de Marcador + Gestos del Árbitro:** soporta `tesserocr` (Linux/Modal), `pytesseract` y `ScoreDigitCNN` neuronal integrado (sin necesidad de instalar Tesseract en macOS/Windows), más detección biomecánica de señal de *Gam-jeom* del árbitro central.
- **Aprendizaje Continuo (`continuous_learner.py`):** guarda clips `.npz` deduplicados, aplica correcciones humanas del Dashboard (peso 3×), reentrena y recarga los pesos en caliente (*hot-reload*).

### 3. Reglamento Oficial World Taekwondo Integrado (`wt_rules.py` / `wt-rules.ts`)
Basado en **World Taekwondo Competition Rules & Interpretation (Kyorugi · Best-of-3 · 2024–2026)**:

| Acción | Nombre Coreano | Puntos | Artículo |
| :--- | :--- | :---: | :---: |
| **Puño al peto** | *Momtong Jireugi* | **+1** | Art. 12 WT |
| **Patada al peto** | *Momtong Bandal Chagi* | **+2** | Art. 12 WT |
| **Patada a la cabeza** | *Eolgul Dollyo / Naeryo Chagi* | **+3** | Art. 12 WT |
| **Patada con giro al peto** | *Momtong Dwi Chagi* | **+4** | Art. 12 WT |
| **Patada con giro a la cabeza** | *Eolgul Momdollyo Chagi* | **+5 / +6** | Art. 12 WT *(+6 en actualización 2025–26)* |
| **Penalización (*Gam-jeom*)** | *Gam-jeom* | **+1 al rival** | Art. 14 WT *(5 en round pierden el round)* |

También incluye detección de **Brecha de Puntos (*Point Gap*, Art. 15 WT: 12 / 15 pts)** y reinicio automático de marcador al iniciar cada round.

---

## Requisitos Previos

- **Python 3.11+** (entorno virtual en `vision-worker/venv`) + **Deno** (recomendado para extracción JS de YouTube en `yt-dlp`)
- **Java 17 (JDK 17)** + **Apache Maven 3.9+** (solo si levantas `event-broker` local)
- **Node.js 22 LTS** + **npm** (solo si levantas `web-hud` local)

### Instalación rápida de dependencias

```zsh
# 1) vision-worker (macOS / Linux)
cd vision-worker
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt "yt-dlp[default]" modal

# 2) web-hud
cd ../web-hud
npm install --no-package-lock

# 3) event-broker (descarga dependencias Maven y ejecuta tests)
cd ../event-broker
mvn test
```

---

## Cómo Ejecutar

### Opción A — Modo Producción Híbrido (recomendado para YouTube)
Usa el frontend en **Vercel** (`https://tkd-stream-poc.vercel.app`) y el broker en **Render**, corriendo solo el worker de visión en tu equipo para analizar enlaces de YouTube sin bloqueos:

- **macOS (Terminal o doble clic en Finder):**
  ```zsh
  ./iniciar_youtube_worker.command
  ```
- **Windows:**
  ```powershell
  .\iniciar_youtube_worker.bat
  ```

El worker ignora sesiones previas del broker y queda en espera hasta que pegues un enlace de YouTube y pulses **Cargar** en `https://tkd-stream-poc.vercel.app`.

---

### Opción B — Levantar los 3 Servicios en Local (3 terminales)

#### Terminal 1 — Event Broker (`http://localhost:8080`)
```zsh
cd event-broker
mvn spring-boot:run
```
> El proyecto incluye `.mvn/maven.config` apuntando a `maven-settings-central.xml` para resolver contra Maven Central sin modificar tu `~/.m2/settings.xml`.

#### Terminal 2 — Frontend Cinema HUD (`http://localhost:4200`)
```zsh
cd web-hud
npm start
```
Abre **http://localhost:4200** (o **http://localhost:4200/#dashboard** para el centro de control dev).

#### Terminal 3 — Vision Worker (`vision-worker/`)

**macOS / Linux:**
```zsh
cd vision-worker

# Modo automático siguiendo el link cargado en web-hud local:
./venv/bin/python detector.py --endpoint http://localhost:8080/api/eventos --skip 2

# Video/Live específico de YouTube (con cookies del navegador opcionales y ventana OpenCV):
./venv/bin/python detector.py --url "<URL_YOUTUBE>" --cookies-browser chrome --show

# Archivo local .mp4:
./venv/bin/python detector.py --url "./combate.mp4" --show
```

**Windows (PowerShell):**
```powershell
cd vision-worker
.\venv\Scripts\python.exe detector.py --endpoint http://localhost:8080/api/eventos --skip 2
```

> **Seguridad:** `**/cookies.txt` y `vision-worker/dataset/` están excluidos en `.gitignore`.

---

## Reentrenamiento y Despliegue Serverless

### Reentrenar `TkdTemporalNet` v2 localmente (~1 min en CPU)
```zsh
cd vision-worker
./venv/bin/python train_action_net.py --out models/tkd_action_net.pt --synthetic 480 --epochs 28
# Con clips reales etiquetados:
./venv/bin/python train_action_net.py --dataset ./dataset --labels ./dataset/labels.json --out models/tkd_action_net.pt
```

### Desplegar worker `.mp4` en Modal
```zsh
cd vision-worker
./venv/bin/python -m modal token new
./venv/bin/python -m modal deploy modal_worker.py
```

---

## Comandos `curl` de Prueba (Local)

```zsh
# 1) Disparar un evento simulado al HUD
curl -X POST http://localhost:8080/api/eventos/test

# 2) Enviar un evento con contrato JSON exacto
curl -X POST http://localhost:8080/api/eventos \
  -H "Content-Type: application/json" \
  -d '{"timestampVideo": 14.52, "competidor": "CHUNG", "tecnica": "Patada a la cabeza", "puntos": 3, "explicacion": "Patada válida al casco — Eolgul Dollyo Chagi (+3 pts, Art. 12 WT)."}'

# 3) Escuchar el stream SSE desde consola
curl -N http://localhost:8080/api/eventos/stream
```

---

## Verificación de Pruebas y Builds

- **Python (`vision-worker`):**
  ```zsh
  cd vision-worker
  ./venv/bin/python -m py_compile wt_rules.py action_net.py train_action_net.py detector.py test_detector.py
  ./venv/bin/python test_detector.py
  ```
- **Spring Boot (`event-broker`):**
  ```zsh
  cd event-broker
  mvn test
  ```
- **Angular (`web-hud`):**
  ```zsh
  cd web-hud
  npm run build
  ```
