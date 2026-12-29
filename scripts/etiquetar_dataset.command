#!/usr/bin/env zsh
set -u

SCRIPT_DIR="${0:A:h:h}"
cd "$SCRIPT_DIR/vision-worker" || exit 1

if [ ! -x "venv/bin/python" ]; then
    echo "[ERROR] No se encontro venv/bin/python en $(pwd)"
    exit 1
fi

export SSL_CERT_FILE="$(./venv/bin/python -c 'import certifi; print(certifi.where())')"
./venv/bin/python label_clips.py --clips ./dataset "$@"
