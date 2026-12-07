"""
tkd-stream-poc | Worker Serverless con GPU T4 en Modal.

Despliegue (una sola vez desde vision-worker/):
    pip install modal
    modal setup
    modal deploy modal_worker.py

Secretos opcionales (si YouTube exige cookies o quieres proteger el webhook):
    modal secret create tkd-worker-secrets WORKER_WEBHOOK_SECRET="tu-clave" YOUTUBE_COOKIES="..."
    # Y despliega con:
    #   PowerShell: $env:MODAL_SECRET_NAME="tkd-worker-secrets"; modal deploy modal_worker.py
    #   Bash:       MODAL_SECRET_NAME=tkd-worker-secrets modal deploy modal_worker.py
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import modal

APP_NAME = "tkd-vision-worker"
app = modal.App(APP_NAME)

# Secreto opcional de Modal (solo se adjunta si MODAL_SECRET_NAME está definido al hacer deploy)
_SECRET_NAME = os.environ.get("MODAL_SECRET_NAME", "").strip()
_SECRETS = [modal.Secret.from_name(_SECRET_NAME)] if _SECRET_NAME else []

# Imagen ligera CPU para el webhook FastAPI (arranca rápido y cuesta casi $0)
web_image = modal.Image.debian_slim(python_version="3.11").pip_install("fastapi[standard]")

# Imagen GPU con PyTorch CUDA, Ultralytics, OpenCV headless, yt-dlp y pesos pre-descargados
gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "ultralytics>=8.2.0",
        "opencv-python-headless>=4.9.0",
        "yt-dlp>=2024.8.0",
        "requests>=2.31.0",
        "numpy>=1.26.0",
    )
    .run_commands('python -c "from ultralytics import YOLO; YOLO(\'yolov8n-pose.pt\')"')
    .add_local_file(
        local_path=Path(__file__).parent / "detector.py",
        remote_path="/root/detector.py",
    )
)


@app.function(
    image=gpu_image,
    gpu="T4",
    timeout=300,
    max_containers=2,
    secrets=_SECRETS,
)
def analyze_combat_gpu(
    url: str,
    endpoint: str,
    video_id: str = "",
    start_seconds: float = 0.0,
    revision: int = 0,
    skip: int = 1,
    offset: float = 0.0,
    max_video_seconds: float = 900.0,
) -> Dict[str, Any]:
    """Ejecuta detector.py en GPU NVIDIA T4 (5x-8x más rápido que tiempo real) y se apaga al terminar."""
    import sys

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    import detector

    cookies_file: Optional[str] = None
    cookies_raw = os.environ.get("YOUTUBE_COOKIES", "").strip()
    if cookies_raw:
        fd, cookies_file = tempfile.mkstemp(prefix="yt_cookies_", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cookies_raw)

    try:
        return detector.analyze_video_once(
            url=url,
            endpoint=endpoint,
            video_id=video_id,
            start_sec=max(0.0, float(start_seconds)),
            revision=int(revision),
            model_name="yolov8n-pose.pt",
            skip=int(skip),
            offset=float(offset),
            max_video_seconds=float(max_video_seconds),
            max_wall_seconds=240.0,
            cookies_path=cookies_file,
        )
    finally:
        if cookies_file and os.path.exists(cookies_file):
            try:
                os.remove(cookies_file)
            except OSError:
                pass


@app.function(image=web_image, secrets=_SECRETS)
@modal.fastapi_endpoint(method="POST", docs=True)
def trigger_analysis(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Webhook llamado por event-broker (Render) cuando web-hud carga una URL o hace seek.
    Lanza analyze_combat_gpu.spawn(...) de forma asíncrona y responde de inmediato.
    """
    from fastapi import HTTPException

    expected_secret = os.environ.get("WORKER_WEBHOOK_SECRET", "").strip()
    if expected_secret:
        provided = str(payload.get("secret") or "").strip()
        if provided != expected_secret:
            raise HTTPException(status_code=401, detail="Invalid worker secret")

    url = str(payload.get("url") or "").strip()
    endpoint = str(
        payload.get("endpoint") or "https://tkd-event-broker.onrender.com/api/eventos"
    ).strip()
    video_id = str(payload.get("videoId") or "").strip()
    start_seconds = float(payload.get("startSeconds") or 0.0)
    revision = int(payload.get("revision") or 0)
    skip = int(payload.get("skip") if payload.get("skip") is not None else 1)
    offset = float(payload.get("offset") or 0.0)

    if not url:
        raise HTTPException(status_code=400, detail="Field 'url' is required")

    call = analyze_combat_gpu.spawn(
        url=url,
        endpoint=endpoint,
        video_id=video_id,
        start_seconds=start_seconds,
        revision=revision,
        skip=skip,
        offset=offset,
    )

    return {
        "status": "accepted",
        "callId": call.object_id,
        "videoId": video_id,
        "startSeconds": start_seconds,
        "revision": revision,
    }
