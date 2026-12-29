#!/usr/bin/env zsh
set -uo pipefail

# ==============================================================================
# tkd-stream-poc | Orquestador Todo-en-Uno (macOS)
# Ejecuta: retrain opcional -> pruebas -> commit/push (Vercel+Render+CI) ->
#          deploy en Modal (si cambió vision-worker) -> health check en vivo.
#
# Uso:
#   ./scripts/desplegar_todo.command                  # Flujo automático completo
#   ./scripts/desplegar_todo.command "Mi cambio"      # Con mensaje de commit directo
#   ./scripts/desplegar_todo.command --retrain        # Fuerza reentrenamiento de IA
#   ./scripts/desplegar_todo.command --modal          # Fuerza deploy en Modal
#   ./scripts/desplegar_todo.command --check-only     # Solo pruebas + health check en vivo
#   ./scripts/desplegar_todo.command --no-push        # Hace pruebas y commit local sin push
# ==============================================================================

SCRIPT_DIR="${0:A:h:h}"
cd "$SCRIPT_DIR" || exit 1

FRONTEND_URL="https://tkd-stream-poc.vercel.app"
BROKER_HEALTH_URL="https://tkd-event-broker.onrender.com/api/eventos/health"
MODAL_HEALTH_URL="https://bastiantobar--tkd-vision-worker-video-api.us-east.modal.run/health"

FORCE_RETRAIN=0
FORCE_MODAL=0
CHECK_ONLY=0
NO_PUSH=0
COMMIT_MSG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --retrain)    FORCE_RETRAIN=1; shift ;;
    --modal)      FORCE_MODAL=1; shift ;;
    --check-only) CHECK_ONLY=1; shift ;;
    --no-push)    NO_PUSH=1; shift ;;
    -m|--message) COMMIT_MSG="${2:-}"; shift 2 ;;
    -h|--help)
      sed -n '4,16p' "$0"
      exit 0
      ;;
    *)
      if [[ -z "$COMMIT_MSG" && "$1" != -* ]]; then
        COMMIT_MSG="$1"
      else
        echo "[WARN] Opción desconocida ignorada: $1"
      fi
      shift
      ;;
  esac
done

echo "======================================================================"
echo "  TKD STREAM POC · Despliegue y Verificación Automática (Todo-en-Uno)"
echo "======================================================================"

PYTHON_BIN="$SCRIPT_DIR/vision-worker/venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi

# Detectar qué capas tienen cambios pendientes o commits sin subir
CHANGED_FILES="$(
  {
    git status --porcelain | awk '{print $NF}'
    git diff --name-only origin/main..HEAD 2>/dev/null || true
  } | sort -u
)"

TOUCHED_VISION=0
TOUCHED_BROKER=0
TOUCHED_HUD=0
echo "$CHANGED_FILES" | grep -q "^vision-worker/" && TOUCHED_VISION=1
echo "$CHANGED_FILES" | grep -q "^event-broker/" && TOUCHED_BROKER=1
echo "$CHANGED_FILES" | grep -q "^web-hud/" && TOUCHED_HUD=1

# ------------------------------------------------------------------------------
# 1) Reentrenamiento automático si labels.json es más reciente que tkd_action_net.pt
# ------------------------------------------------------------------------------
LABELS_FILE="$SCRIPT_DIR/vision-worker/dataset/labels.json"
MODEL_FILE="$SCRIPT_DIR/vision-worker/models/tkd_action_net.pt"
if [[ $CHECK_ONLY -eq 0 && -n "$PYTHON_BIN" && -f "$LABELS_FILE" ]]; then
  if [[ $FORCE_RETRAIN -eq 1 || ! -f "$MODEL_FILE" || "$LABELS_FILE" -nt "$MODEL_FILE" ]]; then
    echo ""
    echo "[1/5] Reentrenando TkdTemporalNet v2 con etiquetas reales..."
    (
      cd "$SCRIPT_DIR/vision-worker"
      "$PYTHON_BIN" train_action_net.py \
        --dataset ./dataset \
        --labels ./dataset/labels.json \
        --out models/tkd_action_net.pt \
        --synthetic 360 \
        --epochs 28
    ) || { echo "[ERROR] Falló el reentrenamiento de TkdTemporalNet."; exit 1; }
    TOUCHED_VISION=1
  else
    echo "[1/5] Modelo IA al día (usa --retrain si quieres forzar reentrenamiento)."
  fi
else
  echo "[1/5] Saltando reentrenamiento (modo check-only o sin labels.json)."
fi

# ------------------------------------------------------------------------------
# 2) Validación previa (solo las capas modificadas o todas en --check-only)
# ------------------------------------------------------------------------------
echo ""
echo "[2/5] Ejecutando validaciones locales..."

if [[ $CHECK_ONLY -eq 1 || $TOUCHED_VISION -eq 1 ]]; then
  if [[ -n "$PYTHON_BIN" ]]; then
    echo "  -> Validando vision-worker (py_compile + test_detector.py)..."
    (
      cd "$SCRIPT_DIR/vision-worker"
      "$PYTHON_BIN" -m py_compile detector.py action_net.py wt_rules.py digit_ocr.py continuous_learner.py train_action_net.py modal_worker.py dataset_store.py mine_dataset.py label_clips.py test_detector.py
      "$PYTHON_BIN" test_detector.py
    ) || { echo "[ERROR] Fallaron las pruebas de vision-worker. Abortando despliegue."; exit 1; }
    echo "  [OK] vision-worker validado."
  else
    echo "  [WARN] Python no encontrado; omitiendo test local de vision-worker."
  fi
fi

if [[ $CHECK_ONLY -eq 1 || $TOUCHED_BROKER -eq 1 ]]; then
  if command -v mvn >/dev/null 2>&1; then
    echo "  -> Validando event-broker (mvn test)..."
    (cd "$SCRIPT_DIR/event-broker" && mvn test -B) || { echo "[ERROR] Falló mvn test. Abortando."; exit 1; }
    echo "  [OK] event-broker validado."
  else
    echo "  [INFO] Maven no instalado en este Mac; GitHub Actions validará event-broker al subir."
  fi
fi

if [[ $CHECK_ONLY -eq 1 || $TOUCHED_HUD -eq 1 ]]; then
  if command -v npm >/dev/null 2>&1; then
    echo "  -> Validando web-hud (npm run build)..."
    (cd "$SCRIPT_DIR/web-hud" && npm run build) || { echo "[ERROR] Falló npm run build. Abortando."; exit 1; }
    echo "  [OK] web-hud validado."
  else
    echo "  [INFO] Node/npm no instalado en este Mac; GitHub Actions y Vercel validarán web-hud."
  fi
fi

# ------------------------------------------------------------------------------
# 3) Git commit & push (dispara Vercel + Render + GitHub Actions automáticamente)
# ------------------------------------------------------------------------------
if [[ $CHECK_ONLY -eq 0 ]]; then
  echo ""
  echo "[3/5] Sincronizando Git con origin/main (Vercel + Render + CI)..."
  if [[ -n "$(git status --porcelain)" ]]; then
    git status --short
    if [[ -z "$COMMIT_MSG" ]]; then
      if [[ -t 0 ]]; then
        printf "Mensaje de commit [Enter = 'Actualización automática']: "
        read -r COMMIT_MSG
      fi
      COMMIT_MSG="${COMMIT_MSG:-Actualización automática $(date '+%Y-%m-%d %H:%M')}"
    fi
    git add -A
    git commit -m "$COMMIT_MSG" || { echo "[ERROR] No se pudo crear el commit."; exit 1; }
  else
    echo "  [INFO] Sin archivos sin commitear."
  fi

  AHEAD_COUNT="$(git rev-list --count origin/main..HEAD 2>/dev/null || echo 0)"
  if [[ $NO_PUSH -eq 0 && "$AHEAD_COUNT" -gt 0 ]]; then
    echo "  -> Subiendo $AHEAD_COUNT commit(s) a origin/main..."
    git push origin main || { echo "[ERROR] Falló git push. Revisa tu sesión de GitHub."; exit 1; }
    echo "  [OK] Push completado. Vercel, Render y CI desplegarán automáticamente lo modificado."
  elif [[ $NO_PUSH -eq 1 ]]; then
    echo "  [INFO] --no-push activo; omitiendo git push."
  else
    echo "  [OK] Rama main ya está sincronizada con origin/main."
  fi
else
  echo ""
  echo "[3/5] Modo --check-only: omitiendo commit/push."
fi

# ------------------------------------------------------------------------------
# 4) Deploy en Modal (solo si cambió vision-worker/ o --modal)
# ------------------------------------------------------------------------------
echo ""
if [[ $CHECK_ONLY -eq 0 && ( $FORCE_MODAL -eq 1 || $TOUCHED_VISION -eq 1 ) ]]; then
  echo "[4/5] Desplegando vision-worker/modal_worker.py en Modal..."
  if [[ ! -f "$HOME/.modal.toml" && -z "${MODAL_TOKEN_ID:-}" ]]; then
    echo "  -> No hay sesión de Modal en este equipo; abriendo modal token new..."
    (cd "$SCRIPT_DIR/vision-worker" && "$PYTHON_BIN" -m modal token new) || {
      echo "[WARN] No se completó la autenticación de Modal. Saltando deploy de Modal."
    }
  fi
  if [[ -f "$HOME/.modal.toml" || -n "${MODAL_TOKEN_ID:-}" ]]; then
    (cd "$SCRIPT_DIR/vision-worker" && "$PYTHON_BIN" -m modal deploy modal_worker.py) \
      && echo "  [OK] Modal actualizado." \
      || echo "  [WARN] Modal deploy devolvió error; revisa tu cuenta en https://modal.com/settings"
  fi
else
  echo "[4/5] Sin cambios en vision-worker/ (usa --modal para forzar deploy en Modal)."
fi

# ------------------------------------------------------------------------------
# 5) Verificación en vivo de las capas en producción
# ------------------------------------------------------------------------------
echo ""
echo "[5/5] Verificando estado en vivo de las capas..."

check_url() {
  local label="$1"
  local url="$2"
  local tmp_body
  tmp_body="$(mktemp)"
  local code
  code="$(curl -sS -m 12 -o "$tmp_body" -w "%{http_code}" "$url" 2>/dev/null || echo "000")"
  local snippet
  snippet="$(head -c 140 "$tmp_body" | tr '\n\r' '  ')"
  rm -f "$tmp_body"
  if [[ "$code" == "200" ]]; then
    echo "  [OK]   $label (HTTP $code)"
  elif echo "$snippet" | grep -qi "workspace .* is disabled"; then
    echo "  [WARN] $label (HTTP $code) -> Workspace de Modal deshabilitado. Reactívalo en https://modal.com/settings"
  elif [[ "$code" == "000" ]]; then
    echo "  [WARN] $label -> Sin respuesta / sin red (o Render despertando en frío)"
  else
    echo "  [WARN] $label (HTTP $code) -> $snippet"
  fi
}

check_url "Capa 1 · Vercel HUD   " "$FRONTEND_URL"
check_url "Capa 2 · Render Broker" "$BROKER_HEALTH_URL"
check_url "Capa 4 · Modal Storage" "$MODAL_HEALTH_URL"

echo ""
echo "======================================================================"
echo "  Proceso finalizado. HUD: $FRONTEND_URL"
echo "  Dashboard Dev:           $FRONTEND_URL/#dashboard"
echo "======================================================================"
