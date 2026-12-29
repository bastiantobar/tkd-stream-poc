# Guía de Dataset, Minado y Entrenamiento Automático IA

## Cómo funciona el ciclo completo

1. **Labels fijos (6 clases + descarte):**
   - `DIRECT_BODY` (`+2`), `DIRECT_HEAD` (`+3`), `SPIN_BODY` (`+4`), `SPIN_HEAD` (`+6`), `COMBO` (`+4/+5/+6` sin giro), `PUNCH` (`+1`), más `SKIP` (descartar pausas/replays).
2. **Auto-etiquetado por marcador oficial + filtro anti-IVR:**
   - Cada cambio del marcador recorta los 17 puntos del esqueleto (`.npz` + `.jpg`).
   - El oráculo en `action_net.py` descarta automáticamente replays/pausas estáticas (`max_vel < 0.85` sin patada visible) y marca como `auto_verified = True` los clips limpios.
   - Si agregas etiquetas humanas (desde el HUD o el etiquetador), **siempre tienen prioridad** sobre la automática y pesan **3×** al entrenar.
3. **Almacenamiento en Supabase (`sa-east-1`):**
   - Todo clip nuevo o corrección se sube en segundo plano (incremental, con reintento automático) a la tabla `public.tkd_clips` y al bucket privado `tkd-dataset`.
4. **Entrenamiento automático en GitHub Actions (`train-action-net`):**
   - Corre solo todos los **lunes a las 03:00 AM (Chile)** o manualmente desde **GitHub → Actions → `train-action-net` → Run workflow**.
   - Descarga **etiquetas humanas + clips `auto_verified`**, aplica *augmentation* extra y **pesos balanceados por clase** en `CrossEntropyLoss`, exige `val_acc >= 88%` + `test_detector.py` en verde y publica el nuevo `models/tkd_action_net.pt` en Supabase.
5. **Descarga automática en tu Mac:**
   - Al abrir `./scripts/iniciar_youtube_worker.command` (y cada 20 min en reposo), descarga y recarga en caliente el último `tkd_action_net.pt` desde Supabase si cambió su SHA-256.

---

## Comandos de Minado de Dataset

> **Nota sobre cookies de YouTube:** si YouTube pide confirmar sesión (`Sign in to confirm you're not a bot`), agrega `--cookies-browser chrome` (o `brave`/`firefox`/`safari`), o guarda tus cookies una sola vez en `vision-worker/cookies.txt` (ignorado en `.gitignore`; todos los scripts lo detectan solos).

### 1. Cazador rápido de clases raras (`SPIN_BODY`, `SPIN_HEAD`, `COMBO`, `PUNCH`)
Omite `+2` y `+3` normales sin correr YOLO-Pose (~3×–5× más rápido), rescata bonos divididos Daedo (`+2→+2=+4`, `+3→+3=+6`), re-escanea horas profundas de tus 3 mejores transmisiones comprobadas y descubre 3 transmisiones largas nuevas:

```zsh
cd ~/Documents/GitHub/tkd-stream-poc

# Modo 100% automático:
./scripts/minar_clases_raras.command

# Con sesión de Chrome (si YouTube limita tu IP):
./scripts/minar_clases_raras.command --cookies-browser chrome

# Sobre una URL, playlist o canal específico:
./scripts/minar_clases_raras.command --url "https://www.youtube.com/watch?v=VIDEO_ID" --cookies-browser chrome
```

### 2. Minero automático general (transmisiones largas de Chile, Grand Prix y Mundiales)
Descubre 5 transmisiones largas (`>= 15 min`) que no hayas procesado antes, muestrea 4 tramos de 10 min espaciados cada 35 min, filtra pausas/IVR y sube a Supabase:

```zsh
cd ~/Documents/GitHub/tkd-stream-poc

# Modo 100% automático:
./scripts/minar_dataset.command

# Con sesión de Chrome:
./scripts/minar_dataset.command --cookies-browser chrome

# Minar un canal o playlist entera (solo combates nuevos):
./scripts/minar_dataset.command --url "https://www.youtube.com/@WorldTaekwondo/videos" --max-videos 8 --cookies-browser chrome
```

### 3. Comandos avanzados directos con `mine_dataset.py`
```zsh
cd ~/Documents/GitHub/tkd-stream-poc/vision-worker
export SSL_CERT_FILE="$(./venv/bin/python -c 'import certifi; print(certifi.where())')"

# Minar 1 o más enlaces puntuales en modo completo:
./venv/bin/python mine_dataset.py \
  --url "https://www.youtube.com/watch?v=VIDEO_1" \
  --url "https://www.youtube.com/watch?v=VIDEO_2" \
  --profile AUTO \
  --slices 4 --max-minutes 10 --step-minutes 35 --skip 3 \
  --prune-idle --sync-supabase

# Minar solo clases raras re-escaneando las 5 transmisiones más productivas ya comprobadas:
./venv/bin/python mine_dataset.py \
  --rare-only --revisit-top 5 \
  --slices 6 --max-minutes 15 --step-minutes 30 --skip 4 \
  --prune-idle --sync-supabase --cookies-browser chrome

# Re-aplicar auto-etiquetado y filtro anti-IVR sobre todos los clips locales existentes:
./venv/bin/python mine_dataset.py --auto-label-existing --sync-supabase
```

---

## Sincronización Manual con Supabase (`dataset_store.py`)

```zsh
cd ~/Documents/GitHub/tkd-stream-poc/vision-worker

# Configurar credenciales locales por primera vez (guarda en vision-worker/.env, ignorado por Git):
./venv/bin/python dataset_store.py setup

# Ver conteo local vs remoto:
./venv/bin/python dataset_store.py status

# Subir clips nuevos o etiquetas actualizadas (incremental):
./venv/bin/python dataset_store.py push --dataset ./dataset

# Subir solo clips con etiqueta humana:
./venv/bin/python dataset_store.py push --dataset ./dataset --only-labeled

# Descargar el último modelo entrenado desde Supabase a models/tkd_action_net.pt:
./venv/bin/python dataset_store.py sync-model
```

---

## Etiquetado Manual Opcional (Autoguardado + Supabase)

Si alguna vez quieres auditar o corregir clips manualmente con atajos de teclado (`1-6`, `X` descartar):

```zsh
cd ~/Documents/GitHub/tkd-stream-poc && ./scripts/etiquetar_dataset.command
```

Abre `http://127.0.0.1:8765/`. Cada tecla guarda al instante en `vision-worker/dataset/labels.json` y sube la etiqueta a Supabase en segundo plano.

---

## Entrenamiento de `TkdTemporalNet` v2

### En la nube (recomendado · gratis en GitHub Actions)
1. Asegúrate de tener tus clips subidos en Supabase (el minero lo hace solo).
2. Entra a **GitHub → Actions → `train-action-net` → Run workflow** (rama `main`).
3. Cuando termine en verde (~2–3 min), verás la nueva precisión en `#dashboard` → **Centro IA**.

### En local (CPU ~1 min)
```zsh
cd ~/Documents/GitHub/tkd-stream-poc/vision-worker
./venv/bin/python train_action_net.py \
  --dataset ./dataset \
  --labels ./dataset/labels.json \
  --out models/tkd_action_net.pt \
  --synthetic 360 \
  --epochs 28
```
