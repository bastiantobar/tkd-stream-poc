#!/usr/bin/env zsh
set -u

export PATH="$HOME/.local/bin:$HOME/.deno/bin:$PATH"

echo "====================================================================="
echo "  TKD STREAM HUD - Worker de YouTube / YouTube Live (720p + Daedo/WT)"
echo "  Conectando a: https://tkd-event-broker.onrender.com/api/eventos"
echo "====================================================================="
echo ""
echo "Deja esta ventana abierta y pega cualquier enlace de YouTube en:"
echo "  https://tkd-stream-poc.vercel.app"
echo ""

SCRIPT_DIR="${0:A:h}"
cd "$SCRIPT_DIR/vision-worker" || exit 1

if [ ! -x "venv/bin/python" ]; then
    echo "[ERROR] No se encontro venv/bin/python en $(pwd)"
    exit 1
fi

export SSL_CERT_FILE="$(./venv/bin/python -c 'import certifi; print(certifi.where())')"
./venv/bin/python detector.py --endpoint https://tkd-event-broker.onrender.com/api/eventos --skip 2 "$@"
STATUS=$?
echo ""
echo "[INFO] El worker termino con codigo $STATUS."
