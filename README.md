# tkd-stream-poc 🥋

Prueba de Concepto (PoC) local para detectar técnicas básicas de **Taekwondo WT** en videos/transmisiones de YouTube mediante visión artificial (`YOLOv8-Pose`) y mostrar explicaciones en tiempo real (HUD deportivo) sobre el reproductor para espectadores que no conocen las reglas.

## Arquitectura del Monorepo

```text
tkd-stream-poc/
├── vision-worker/   # Python 3.11 + YOLOv8n-Pose + OpenCV + yt-dlp (detección y clasificación HSV)
├── event-broker/    # Java 17 + Spring Boot 3 (recepción POST y retransmisión SSE en tiempo real)
└── web-hud/         # Angular 18 standalone (YouTube IFrame Player API + HUD overlay sincronizado)
```

### Flujo de eventos

1. **`vision-worker`** extrae el stream directo (≤ 720p) con `yt-dlp`, ejecuta `yolov8n-pose.pt`, selecciona los 2 competidores centrales, clasifica `CHUNG` (Azul) vs `HONG` (Rojo) por color HSV del torso y aplica reglas geométricas COCO con cooldown de 1.5 s por competidor:
   - **Patada al peto (`BANDAL_CHAGUI`, +2 pts):** tobillo (`15`/`16`) por encima de la cadera (`11`/`12`) durante ≥ 4 frames consecutivos.
   - **Patada a la cabeza (`DOLYO_HEAD`, +3 pts):** tobillo (`15`/`16`) por encima del hombro (`5`/`6`) durante ≥ 3 frames consecutivos.
2. **`event-broker`** (`http://localhost:8080`) recibe cada evento JSON en `POST /api/eventos` y lo retransmite por Server-Sent Events (`GET /api/eventos/stream`, evento `tecnica`).
3. **`web-hud`** (`http://localhost:4200`) incrusta el video de YouTube, escucha el stream SSE con `EventSource`, sincroniza la cola contra `player.getCurrentTime()` (o muestra al instante en modo Live/Test) y despliega la tarjeta HUD durante 3 segundos más el historial lateral y marcador.

---

## Levantar todo en paralelo (3 terminales)

Abre **3 terminales de PowerShell** en la raíz `tkd-stream-poc/` y ejecuta cada comando en paralelo:

### Terminal 1 — Broker de Eventos (`event-broker/`, puerto `8080`)

```powershell
cd event-broker
$env:JAVA_HOME = "C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.1\jbr"
& "C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.1\plugins\maven\lib\maven3\bin\mvn.cmd" spring-boot:run
```

> **Nota:** El proyecto incluye `.mvn/maven.config` apuntando a `maven-settings-central.xml` para resolver contra Maven Central sin modificar tu `~/.m2/settings.xml`. Si ya tienes Java 17 y Maven 3.9+ en tu `PATH`, basta con `mvn spring-boot:run`.

### Terminal 2 — Frontend con Reproductor y HUD (`web-hud/`, puerto `4200`)

```powershell
cd web-hud
$env:PATH = "C:\Program Files\nodejs;" + $env:PATH
npm start
```

Luego abre en tu navegador: **http://localhost:4200**

### Terminal 3 — Worker de Visión Artificial (`vision-worker/`)

Sustituye `<URL_YOUTUBE>` por un combate de World Taekwondo (VOD o **YouTube Live**) o una ruta local `.mp4`:

```powershell
cd vision-worker

# 1) YouTube / YouTube Live usando cookies directas de tu navegador (recomendado en local)
.\venv\Scripts\python.exe detector.py --url "<URL_YOUTUBE>" --cookies-browser firefox --show
# o con Chrome / Edge / Brave:
.\venv\Scripts\python.exe detector.py --url "<URL_YOUTUBE>" --cookies-browser chrome --show

# 2) YouTube / YouTube Live usando un archivo cookies.txt (formato Netscape)
.\venv\Scripts\python.exe detector.py --url "<URL_YOUTUBE>" --cookies-file cookies.txt --show

# 3) Archivo local .mp4 (omite yt-dlp y abre directo con OpenCV)
.\venv\Scripts\python.exe detector.py --url ".\combate.mp4" --show
```

> - El flag `--show` es opcional y abre la ventana de OpenCV con las cajas `CHUNG`/`HONG`, keypoints y contadores de frames en tiempo real (pulsa `q` para cerrar).
> - En transmisiones en vivo (**YouTube Live / HLS**), el worker aplica `OPENCV_FFMPEG_CAPTURE_OPTIONS`, usa un reloj relativo estable para `timestampVideo` y reconecta automáticamente (hasta 5 intentos) si caduca un segmento `.m3u8`.
> - **Seguridad**: `**/cookies.txt` está excluido en `.gitignore` para evitar subir credenciales de sesión al repositorio.

---

## Comandos `curl` de prueba

### 1. Disparar un evento simulado (sin necesidad de correr Python ni YouTube)

```powershell
curl.exe -X POST http://localhost:8080/api/eventos/test
```

### 2. Enviar un evento con el contrato JSON exacto (`POST /api/eventos`)

```powershell
curl.exe -X POST http://localhost:8080/api/eventos -H "Content-Type: application/json" -d "{\"timestampVideo\": 14.52, \"competidor\": \"CHUNG\", \"tecnica\": \"Patada a la cabeza\", \"puntos\": 3, \"explicacion\": \"Impacto valido al casco (+3 pts). Requiere contacto limpio sin agarrar.\"}"
```

### 3. Escuchar el stream SSE desde consola

```powershell
curl.exe -N http://localhost:8080/api/eventos/stream
```

---

## Verificación de pruebas unitarias

- **Python (`vision-worker`):**
  ```powershell
  cd vision-worker
  .\venv\Scripts\python.exe test_detector.py
  ```
- **Spring Boot (`event-broker`):**
  ```powershell
  cd event-broker
  $env:JAVA_HOME = "C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.1\jbr"
  & "C:\Program Files\JetBrains\IntelliJ IDEA Community Edition 2024.1\plugins\maven\lib\maven3\bin\mvn.cmd" test
  ```
- **Angular (`web-hud`):**
  ```powershell
  cd web-hud
  $env:PATH = "C:\Program Files\nodejs;" + $env:PATH
  npm run build
  ```
