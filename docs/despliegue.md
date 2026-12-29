# Despliegue, Operación y Desarrollo Local

## Despliegue 1-Clic (Recomendado)

Valida los módulos modificados (`py_compile` + `test_detector.py`), hace `commit + push` a `main` (disparando Vercel, Render y solo los CI afectados) y verifica la salud en vivo:

- **macOS (Terminal o doble clic en Finder):**
  ```zsh
  cd ~/Documents/GitHub/tkd-stream-poc

  ./scripts/desplegar_todo.command "Descripción del cambio"
  ./scripts/desplegar_todo.command --retrain       # Fuerza reentrenamiento local antes de subir
  ./scripts/desplegar_todo.command --modal         # Fuerza deploy en Modal
  ./scripts/desplegar_todo.command --check-only    # Solo pruebas + health check en vivo
  ./scripts/desplegar_todo.command --no-push       # Pruebas y commit local sin push
  ```
- **Windows:**
  ```powershell
  .\scripts\desplegar_todo.bat
  ```

---

## Operar en Vivo con YouTube

1. Inicia el worker local (sincroniza automáticamente el último modelo de Supabase y detecta `vision-worker/cookies.txt` si existe):
   ```zsh
   cd ~/Documents/GitHub/tkd-stream-poc
   ./scripts/iniciar_youtube_worker.command

   # Si YouTube solicita confirmar sesión:
   ./scripts/iniciar_youtube_worker.command --cookies-browser chrome
   ```
   *(En Windows: `.\scripts\iniciar_youtube_worker.bat`)*
2. Abre [https://tkd-stream-poc.vercel.app](https://tkd-stream-poc.vercel.app) y pega cualquier link de YouTube VOD o Live.
3. Abre [https://tkd-stream-poc.vercel.app/#dashboard](https://tkd-stream-poc.vercel.app/#dashboard) para monitorear estado, trazas y métricas de IA.

---

## Configuración por Servicio

### 1. Frontend (`web-hud/` en Vercel)
- Conectado a GitHub (`main`, Root Directory: `web-hud`).
- Configurado en [web-hud/vercel.json](../web-hud/vercel.json): `npm install --no-audit --no-fund --prefer-offline`, `ignoreCommand` (omite builds si no cambió `web-hud/`) y headers `Cache-Control: no-cache, no-store, must-revalidate` en `/` e `/index.html`.
- Endpoints configurados en [web-hud/src/environments/environment.prod.ts](../web-hud/src/environments/environment.prod.ts).

### 2. Event Broker (`event-broker/` en Render)
- Servicio Docker conectado a GitHub (`main`, Root Directory: `event-broker`, [event-broker/Dockerfile](../event-broker/Dockerfile)).
- Variables de entorno recomendadas en Render:
  - `ALLOWED_ORIGINS`: `https://tkd-stream-poc.vercel.app,http://localhost:4200`
  - `BROKER_PUBLIC_URL`: `https://tkd-event-broker.onrender.com`
  - `APP_CACHE_VOD_TTL_MS`: `1800000` (30 min)
  - `WORKER_WEBHOOK_URL` / `WORKER_WEBHOOK_SECRET`: opcionales (solo si usas Modal `.mp4`).
  - `APP_ADMIN_API_KEY`: opcional (protege `DELETE /cache/{videoId}`).

### 3. Supabase (Dataset + Storage + Centro IA)
- Proyecto en `sa-east-1` (`https://venlpeyvzbvxsjemswzp.supabase.co`).
- Esquema y políticas RLS definidas en [vision-worker/supabase_schema.sql](../vision-worker/supabase_schema.sql).
- **Credenciales locales:** `vision-worker/.env` (generado con `dataset_store.py setup`, ignorado en `.gitignore`).
- **GitHub Actions Secrets** (Settings → Secrets and variables → Actions):
  - `SUPABASE_URL`
  - `SUPABASE_SERVICE_KEY` (clave `sb_secret_...` o `service_role`)
- **Frontend (`Centro IA`):** usa únicamente la clave pública `sb_publishable_...` contra tablas de solo lectura (`tkd_dataset_stats`, `tkd_model_runs`).

### 4. Modal (`.mp4` en la nube · Opcional)
Solo necesario si deseas subir y analizar archivos `.mp4` en la nube sin tu Mac:

```zsh
cd ~/Documents/GitHub/tkd-stream-poc/vision-worker
./venv/bin/python -m modal token new
./venv/bin/python -m modal deploy modal_worker.py
```

*(Si responde `HTTP 404 workspace ... is disabled`, reactiva el workspace en `https://modal.com/settings`.)*

---

## Desarrollo Local y Pruebas

### Requisitos previos
- **Python 3.11+** (`vision-worker/venv`) + **Deno** (recomendado para `yt-dlp`)
- **Java 17** + **Maven 3.9+** (solo para `event-broker` local)
- **Node.js 22 LTS** + **npm** (solo para `web-hud` local)

### Instalación rápida
```zsh
# vision-worker
cd vision-worker
python3.11 -m venv venv
./venv/bin/pip install -r requirements.txt "yt-dlp[default]" modal

# web-hud
cd ../web-hud && npm install --no-audit --no-fund --prefer-offline

# event-broker
cd ../event-broker && mvn test
```

### Validación de pruebas
```zsh
# Python (vision-worker)
cd vision-worker
./venv/bin/python -m py_compile detector.py action_net.py wt_rules.py digit_ocr.py continuous_learner.py train_action_net.py modal_worker.py dataset_store.py mine_dataset.py label_clips.py test_detector.py
TKD_DISABLE_AUTO_SUPABASE=1 ./venv/bin/python test_detector.py

# Spring Boot (event-broker)
cd ../event-broker && mvn test -B

# Angular (web-hud)
cd ../web-hud && npm run build
```
