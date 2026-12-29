#!/usr/bin/env zsh
set -u

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"

echo "====================================================================="
echo "  TKD STREAM HUD - Cazador de Clases Raras (Giros +4/+6, Combos, Puños)"
echo "  Omite +2/+3 normales (~3-5x más rápido) y sube directo a Supabase"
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
        --url|--urls-file|--auto-discover|--revisit-top)
            HAS_SOURCE=1
            ;;
    esac
done

if [ "$HAS_SOURCE" -eq 0 ]; then
    # Re-escanea tramos profundos de 3 transmisiones ya comprobadas + descubre 3 transmisiones largas nuevas
    ./venv/bin/python mine_dataset.py \
      --rare-only \
      --revisit-top 3 \
      --auto-discover 3 \
      --min-minutes 20 \
      --profile AUTO \
      --slices 5 \
      --max-minutes 15 \
      --step-minutes 30 \
      --skip 4 \
      --prune-idle \
      --sync-supabase \
      "$@"
else
    ./venv/bin/python mine_dataset.py \
      --rare-only \
      --profile AUTO \
      --slices 5 \
      --max-minutes 15 \
      --step-minutes 30 \
      --skip 4 \
      --prune-idle \
      --sync-supabase \
      "$@"
fi
