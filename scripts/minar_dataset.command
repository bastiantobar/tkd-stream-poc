#!/usr/bin/env zsh
set -u

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"

echo "====================================================================="
echo "  TKD STREAM HUD - Minero Automático de Dataset (YouTube -> Supabase)"
echo "  Busca combates nuevos de WT, filtra IVR/pausas, auto-etiqueta y sube"
echo "====================================================================="
echo ""

SCRIPT_DIR="${0:A:h:h}"
cd "$SCRIPT_DIR/vision-worker" || exit 1

if [ ! -x "venv/bin/python" ]; then
    echo "[ERROR] No se encontro venv/bin/python en $(pwd)"
    exit 1
fi

export SSL_CERT_FILE="$(./venv/bin/python -c 'import certifi; print(certifi.where())')"

HAS_SOURCE=0
for arg in "$@"; do
    case "$arg" in
        --url|--urls-file|--auto-discover|--auto-label-existing)
            HAS_SOURCE=1
            ;;
    esac
done

if [ "$HAS_SOURCE" -eq 0 ]; then
    # Modo 100% automático: descubre 5 transmisiones largas (>=15 min) de Taekwondo Chile, Grand Prix y Mundiales
    ./venv/bin/python mine_dataset.py \
      --auto-discover 5 \
      --min-minutes 15 \
      --profile AUTO \
      --slices 4 \
      --max-minutes 10 \
      --step-minutes 35 \
      --skip 3 \
      --prune-idle \
      --sync-supabase \
      "$@"
else
    # Si pasas una playlist, canal o flags personalizados, se reenvían directo
    ./venv/bin/python mine_dataset.py \
      --profile AUTO \
      --slices 3 \
      --max-minutes 10 \
      --step-minutes 35 \
      --skip 3 \
      --prune-idle \
      --sync-supabase \
      "$@"
fi
