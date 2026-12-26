"""
tkd-stream-poc | Worker Serverless (OpenVINO + tesserocr + @modal.enter) y Storage MP4 rápido en Modal.

Despliegue gratis SIN tarjeta (6 vCPU OpenVINO + Modal Volume con faststart):
    venv\\Scripts\\python.exe -m modal deploy modal_worker.py

Secretos (cookies opcionales de YouTube y clave opcional del webhook):
    venv\\Scripts\\python.exe -m modal secret create tkd-worker-secrets --from-json secret.json --force
"""

import os
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import modal

APP_NAME = "tkd-vision-worker"
app = modal.App(APP_NAME)

# Volumen persistente en Modal (gratis dentro de la cuota Free) para subir y reproducir combates .mp4
VIDEOS_MOUNT_DIR = "/vol/videos"
MAX_UPLOAD_BYTES = 250 * 1024 * 1024  # 250 MB
ALLOWED_VIDEO_EXTS = {".mp4", ".webm", ".mov", ".m4v"}
videos_volume = modal.Volume.from_name("tkd-videos", create_if_missing=True)

# Por defecto usa 6 vCPU con OpenVINO (funciona en Modal Free SIN tarjeta).
# Para usar GPU NVIDIA T4 (requiere método de pago en Modal), cambia a _GPU_TYPE = "T4".
_GPU_TYPE: Optional[str] = None
_USE_GPU = _GPU_TYPE is not None

# Declarado sin condicionales de entorno local para que la hidratación local y remota en Modal
# tengan exactamente las mismas dependencias.
_SECRETS = [modal.Secret.from_name("tkd-worker-secrets")]

# Imagen ligera para el webhook FastAPI y el servidor de videos .mp4 (incluye ffmpeg para +faststart)
web_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("ffmpeg")
    .pip_install("fastapi[standard]", "python-multipart")
)

# Imagen del worker con Ultralytics, OpenVINO (2x-3x más rápido en CPU), tesserocr (OCR C++ en memoria),
# OpenCV headless, yt-dlp[default], Deno (EJS) y pesos pre-exportados a OpenVINO.
worker_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg", "curl", "unzip")
    .run_commands("curl -fsSL https://deno.land/install.sh | DENO_INSTALL=/usr/local sh")
    .pip_install(
        "ultralytics>=8.2.0",
        "opencv-python-headless>=4.9.0",
        "yt-dlp[default]>=2025.11.0",
        "requests>=2.31.0",
        "numpy>=1.26.0",
    )
    .run_commands('python -c "from ultralytics import YOLO; YOLO(\'/root/yolov8n-pose.pt\')"')
    .apt_install("tesseract-ocr")
    .pip_install("pytesseract>=0.3.10")
    .apt_install("libtesseract-dev", "libleptonica-dev", "pkg-config", "g++")
    .pip_install("openvino>=2024.4.0", "tesserocr>=2.7.0")
    .run_commands(
        'python -c "from ultralytics import YOLO; YOLO(\'/root/yolov8n-pose.pt\').export(format=\'openvino\', imgsz=480)"'
    )
    .env(
        {
            "OMP_THREAD_LIMIT": "1",
            "TESSDATA_PREFIX": "/usr/share/tesseract-ocr/5/tessdata",
        }
    )
    .run_commands("python -m pip install --upgrade --no-cache-dir 'yt-dlp[default]'")
    .add_local_file(
        local_path=Path(__file__).parent / "detector.py",
        remote_path="/root/detector.py",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "action_net.py",
        remote_path="/root/action_net.py",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "train_action_net.py",
        remote_path="/root/train_action_net.py",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "digit_ocr.py",
        remote_path="/root/digit_ocr.py",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "wt_rules.py",
        remote_path="/root/wt_rules.py",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "models" / "tkd_action_net.pt",
        remote_path="/root/models/tkd_action_net.pt",
    )
    .add_local_file(
        local_path=Path(__file__).parent / "models" / "digit_cnn.pt",
        remote_path="/root/models/digit_cnn.pt",
    )
)


def _sanitize_video_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]", "", (raw_id or "").strip())
    return cleaned.lstrip(".")


def _find_volume_video_file(video_ref: str) -> Optional[Path]:
    """Busca un archivo de video dentro de VIDEOS_MOUNT_DIR por nombre exacto o por ID sin extensión."""
    base_dir = Path(VIDEOS_MOUNT_DIR)
    if not base_dir.exists():
        return None
    clean = _sanitize_video_id(video_ref)
    if not clean:
        return None

    direct = base_dir / clean
    if direct.is_file() and direct.suffix.lower() in ALLOWED_VIDEO_EXTS:
        return direct

    for ext in ALLOWED_VIDEO_EXTS:
        cand = base_dir / f"{clean}{ext}"
        if cand.is_file():
            return cand
    return None


def _resolve_volume_input(url: str, video_id: str) -> str:
    """
    Si la URL apunta al Modal Volume (modal-vol://<archivo> o /videos/<id>),
    resuelve directamente a la ruta local montada en /vol/videos/... para evitar descargas.
    """
    raw = (url or "").strip()
    if raw.startswith("modal-vol://"):
        ref = raw[len("modal-vol://") :].strip().lstrip("/")
        found = _find_volume_video_file(ref)
        if found is not None:
            return str(found)

    match = re.search(r"/videos/([a-zA-Z0-9._-]+)(?:\?.*)?$", raw)
    if match:
        found = _find_volume_video_file(match.group(1))
        if found is not None:
            return str(found)

    if video_id:
        found = _find_volume_video_file(video_id)
        if found is not None:
            return str(found)

    return raw


def _remux_faststart(src_path: Path, dest_path: Path) -> None:
    """
    Re-empaqueta .mp4/.mov con -movflags +faststart (sin recodificar, ~1s) para mover
    el átomo moov al inicio y lograr arranque y seek instantáneo en el navegador.
    """
    if dest_path.suffix.lower() in (".mp4", ".m4v", ".mov"):
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-v",
                    "error",
                    "-i",
                    str(src_path),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(dest_path),
                ],
                capture_output=True,
                timeout=45,
            )
            if proc.returncode == 0 and dest_path.is_file() and dest_path.stat().st_size > 0:
                src_path.unlink(missing_ok=True)
                return
        except Exception:
            dest_path.unlink(missing_ok=True)
    shutil.move(str(src_path), str(dest_path))


@app.cls(
    image=worker_image,
    gpu=_GPU_TYPE,
    cpu=6.0 if not _USE_GPU else 2.0,
    memory=4096,
    timeout=600,
    scaledown_window=180,
    max_containers=2,
    secrets=_SECRETS,
    volumes={VIDEOS_MOUNT_DIR: videos_volume},
)
class CombatAnalyzer:
    """
    Worker con modelo OpenVINO/PyTorch precargado en @modal.enter() para arranques
    cálidos en ~1 segundo y máximo rendimiento en CPU nube.
    """

    @modal.enter()
    def preload_model(self) -> None:
        import sys
        from ultralytics import YOLO

        if "/root" not in sys.path:
            sys.path.insert(0, "/root")

        ov_dir = "/root/yolov8n-pose_openvino_model"
        pt_path = "/root/yolov8n-pose.pt"
        if not _USE_GPU and os.path.isdir(ov_dir):
            self.model_path = ov_dir
        elif os.path.exists(pt_path):
            self.model_path = pt_path
        else:
            self.model_path = "yolov8n-pose.pt"

        print(f"[MODAL ENTER] Precargando modelo de pose: {self.model_path}", flush=True)
        self.model = YOLO(self.model_path, task="pose")

        self.action_net = None
        try:
            import action_net

            try:
                videos_volume.reload()
            except Exception:
                pass
            custom_model = Path(VIDEOS_MOUNT_DIR) / ".models" / "tkd_action_net.pt"
            chosen_net = str(custom_model) if custom_model.is_file() else "/root/models/tkd_action_net.pt"
            self.action_net = action_net.ActionNetInference(chosen_net)
        except Exception as exc:
            print(f"[MODAL ENTER] Aviso: ActionNet no cargado ({exc})", flush=True)

    @modal.method()
    def analyze(
        self,
        url: str,
        endpoint: str,
        video_id: str = "",
        start_seconds: float = 0.0,
        revision: int = 0,
        skip: Optional[int] = None,
        offset: float = 0.0,
        max_video_seconds: float = 900.0,
        scoreboard_profile: str = "AUTO",
    ) -> Dict[str, Any]:
        import sys

        if "/root" not in sys.path:
            sys.path.insert(0, "/root")

        import detector

        try:
            videos_volume.reload()
        except Exception:
            pass

        resolved_url = _resolve_volume_input(url, video_id)

        cookies_file: Optional[str] = None
        if not os.path.exists(resolved_url):
            cookies_raw = os.environ.get("YOUTUBE_COOKIES", "").strip()
            if cookies_raw:
                fd, cookies_file = tempfile.mkstemp(prefix="yt_cookies_", suffix=".txt")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(cookies_raw)

        # Con el buffer retroactivo (YOLO solo cuando sube el marcador), skip=1 (15 FPS)
        # ofrece el doble de resolución temporal para clavar el impacto y detectar giros reales.
        effective_skip = int(skip) if skip is not None else 1
        effective_imgsz = 640 if _USE_GPU else 480
        clips_dir = str(Path(VIDEOS_MOUNT_DIR) / ".dataset")

        try:
            result = detector.analyze_video_once(
                url=resolved_url,
                endpoint=endpoint,
                video_id=video_id,
                start_sec=max(0.0, float(start_seconds)),
                revision=int(revision),
                model_name=self.model_path,
                preloaded_model=self.model,
                preloaded_action_net=self.action_net,
                save_clips_dir=clips_dir,
                scoreboard_profile=scoreboard_profile,
                skip=effective_skip,
                offset=float(offset),
                max_video_seconds=float(max_video_seconds),
                max_wall_seconds=540.0,
                cookies_path=cookies_file,
                no_zoom=False,
                imgsz=effective_imgsz,
                kp_conf=0.24,
            )
            if int(result.get("clipsSaved") or 0) > 0:
                try:
                    _record_auto_learn_progress(new_auto=int(result.get("clipsSaved") or 0))
                    videos_volume.commit()
                except Exception:
                    pass
            return result
        finally:
            if cookies_file and os.path.exists(cookies_file):
                try:
                    os.remove(cookies_file)
                except OSError:
                    pass


def _record_auto_learn_progress(new_human: int = 0, new_auto: int = 0) -> Dict[str, Any]:
    """
    Lleva la cuenta de nuevos clips auto-verificados y correcciones humanas en Modal Volume.
    Dispara retrain_action_net_cloud automáticamente en la nube ($0) cada 5 correcciones humanas
    o cada 20 clips nuevos de alta confianza (con enfriamiento mínimo de 10 minutos).
    """
    import json as _json
    import time as _time

    ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    state_path = ds_dir / "auto_learn_state.json"

    state: Dict[str, Any] = {
        "pendingHuman": 0,
        "pendingAuto": 0,
        "lastAutoTrainTs": 0.0,
        "autoTrainRuns": 0,
    }
    if state_path.is_file():
        try:
            loaded = _json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                state.update(loaded)
        except Exception:
            pass

    state["pendingHuman"] = int(state.get("pendingHuman", 0)) + max(0, int(new_human))
    state["pendingAuto"] = int(state.get("pendingAuto", 0)) + max(0, int(new_auto))
    now_ts = _time.time()
    cooldown_ok = (now_ts - float(state.get("lastAutoTrainTs", 0.0))) >= 600.0
    triggered = False

    if cooldown_ok and (state["pendingHuman"] >= 5 or state["pendingAuto"] >= 20):
        state["pendingHuman"] = 0
        state["pendingAuto"] = 0
        state["lastAutoTrainTs"] = now_ts
        state["autoTrainRuns"] = int(state.get("autoTrainRuns", 0)) + 1
        triggered = True

    state_path.write_text(_json.dumps(state, indent=2), encoding="utf-8")

    if triggered:
        try:
            retrain_action_net_cloud.spawn(epochs=22, synthetic_per_class=160)
            print(f"[AUTO-LEARN] Reentrenamiento automático disparado en Modal: {state}", flush=True)
        except Exception as exc:
            print(f"[AUTO-LEARN] Aviso al disparar retrain automático: {exc}", flush=True)

    state["triggeredNow"] = triggered
    return state


@app.function(
    image=worker_image,
    cpu=6.0,
    memory=4096,
    timeout=300,
    volumes={VIDEOS_MOUNT_DIR: videos_volume},
)
def retrain_action_net_cloud(epochs: int = 22, synthetic_per_class: int = 180) -> Dict[str, Any]:
    """
    Reentrena TkdTemporalNet 100% gratis en la nube de Modal usando los clips reales
    etiquetados en /vol/videos/.dataset/labels.json + Data Augmentation biomecánica.
    """
    import json as _json
    import sys
    from datetime import datetime, timezone

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")

    import train_action_net

    videos_volume.reload()
    ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
    labels_path = ds_dir / "labels.json"
    models_dir = Path(VIDEOS_MOUNT_DIR) / ".models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_model = models_dir / "tkd_action_net.pt"

    labeled_count = 0
    if labels_path.is_file():
        try:
            labeled_count = len(_json.loads(labels_path.read_text(encoding="utf-8")))
        except Exception:
            labeled_count = 0

    val_acc = train_action_net.train(
        out_path=out_model,
        dataset_dir=ds_dir,
        labels_path=labels_path if labels_path.is_file() else None,
        synthetic_per_class=int(synthetic_per_class),
        epochs=int(epochs),
    )

    meta = {
        "trainedAt": datetime.now(timezone.utc).isoformat(),
        "valAcc": round(float(val_acc) * 100.0, 2),
        "labeledClips": labeled_count,
        "totalClips": len(list(ds_dir.glob("*.npz"))) if ds_dir.is_dir() else 0,
        "modelSizeBytes": out_model.stat().st_size if out_model.is_file() else 0,
    }
    (models_dir / "train_meta.json").write_text(_json.dumps(meta, indent=2), encoding="utf-8")
    videos_volume.commit()
    print(f"[RETRAIN CLOUD] TkdTemporalNet actualizado en Volume: {meta}", flush=True)
    return meta


@app.function(image=web_image, secrets=_SECRETS)
@modal.fastapi_endpoint(method="POST", docs=True)
def trigger_analysis(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Webhook llamado por event-broker (Render) cuando web-hud carga una URL o hace seek.
    Lanza CombatAnalyzer().analyze.spawn(...) de forma asíncrona y responde de inmediato.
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
    skip = int(payload["skip"]) if payload.get("skip") is not None and _USE_GPU else None
    offset = float(payload.get("offset") or 0.0)
    scoreboard_profile = str(payload.get("scoreboardProfile") or "AUTO").strip().upper()

    if not url:
        raise HTTPException(status_code=400, detail="Field 'url' is required")

    call = CombatAnalyzer().analyze.spawn(
        url=url,
        endpoint=endpoint,
        video_id=video_id,
        start_seconds=start_seconds,
        revision=revision,
        skip=skip,
        offset=offset,
        scoreboard_profile=scoreboard_profile,
    )

    return {
        "status": "accepted",
        "mode": _GPU_TYPE or "cpu-6core-openvino",
        "callId": call.object_id,
        "videoId": video_id,
        "startSeconds": start_seconds,
        "revision": revision,
        "scoreboardProfile": scoreboard_profile,
    }


@app.function(
    image=web_image,
    secrets=_SECRETS,
    volumes={VIDEOS_MOUNT_DIR: videos_volume},
    memory=1024,
    max_containers=1,
    scaledown_window=180,
    timeout=300,
)
@modal.asgi_app()
def video_api():
    """
    API HTTP ligera para subir (paralelo en bloques de 4 MB con os.pwrite + faststart),
    listar, eliminar y reproducir (.mp4 con Range 206 de 8 MB) en Modal Volume.
    """
    import json as _json
    import mimetypes
    import threading
    import time as _time
    from fastapi import FastAPI, File, HTTPException, Request, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse, StreamingResponse

    api = FastAPI(title="TKD Cloud Video Storage")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Range", "Accept-Ranges", "Content-Length"],
    )

    tmp_uploads_dir = Path(tempfile.gettempdir()) / "tkd_uploads"
    _reload_lock = threading.Lock()
    _last_reload_ts = 0.0

    def _maybe_reload_volume(force: bool = False, min_interval: float = 8.0) -> None:
        nonlocal _last_reload_ts
        now = _time.monotonic()
        if not force and (now - _last_reload_ts) < min_interval:
            return
        with _reload_lock:
            now = _time.monotonic()
            if not force and (now - _last_reload_ts) < min_interval:
                return
            videos_volume.reload()
            _last_reload_ts = _time.monotonic()

    def _mark_volume_fresh() -> None:
        nonlocal _last_reload_ts
        with _reload_lock:
            _last_reload_ts = _time.monotonic()

    def _cleanup_stale_uploads(max_age_sec: float = 1800.0) -> None:
        if not tmp_uploads_dir.is_dir():
            return
        cutoff = _time.time() - max_age_sec
        for entry in tmp_uploads_dir.iterdir():
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass

    def _public_base(request: Request) -> str:
        base = str(request.base_url).rstrip("/")
        proto = request.headers.get("x-forwarded-proto", "").lower()
        if proto == "https" or ".modal.run" in base:
            base = re.sub(r"^http://", "https://", base)
        return base

    def _serialize_video(path: Path, base_url: str) -> Dict[str, Any]:
        stat = path.stat()
        vid = path.stem
        return {
            "videoId": vid,
            "filename": path.name,
            "sizeBytes": stat.st_size,
            "updatedAt": int(stat.st_mtime),
            "streamUrl": f"{base_url}/videos/{vid}",
            "volumeUrl": f"modal-vol://{path.name}",
        }

    def _build_video_id(orig_name: str) -> tuple[str, str]:
        ext = Path(orig_name).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Formato no soportado. Sube un archivo .mp4, .webm o .mov.",
            )
        raw_stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(orig_name).stem).strip("-_")[:36] or "combate"
        short_uid = uuid.uuid4().hex[:6]
        return f"{raw_stem}-{short_uid}", ext

    @api.get("/health")
    def health():
        return JSONResponse(
            {"status": "UP", "storage": "modal-volume-faststart"},
            headers={"Cache-Control": "no-store"},
        )

    @api.get("/videos")
    def list_videos(request: Request):
        _maybe_reload_volume(min_interval=8.0)
        base_dir = Path(VIDEOS_MOUNT_DIR)
        base_dir.mkdir(parents=True, exist_ok=True)
        base_url = _public_base(request)
        items = [
            _serialize_video(p, base_url)
            for p in base_dir.iterdir()
            if p.is_file() and p.suffix.lower() in ALLOWED_VIDEO_EXTS
        ]
        items.sort(key=lambda item: item["updatedAt"], reverse=True)
        return JSONResponse(items, headers={"Cache-Control": "no-store"})

    @api.post("/videos/upload/init")
    async def init_chunked_upload(request: Request) -> Dict[str, Any]:
        _cleanup_stale_uploads()
        body = await request.json()
        orig_name = str(body.get("filename") or "combate.mp4")
        total_size = int(body.get("totalSize") or 0)
        if total_size <= 0:
            raise HTTPException(status_code=400, detail="El archivo está vacío.")
        if total_size > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="El archivo supera el límite de 250 MB.",
            )

        video_id, ext = _build_video_id(orig_name)
        upload_id = uuid.uuid4().hex[:12]
        tmp_uploads_dir.mkdir(parents=True, exist_ok=True)
        meta_path = tmp_uploads_dir / f"{upload_id}.json"
        part_path = tmp_uploads_dir / f"{upload_id}.part"
        # Pre-dimensionar archivo para permitir escrituras paralelas atómicas con os.pwrite
        with part_path.open("wb") as fh:
            fh.truncate(total_size)
        meta_path.write_text(
            _json.dumps(
                {
                    "uploadId": upload_id,
                    "videoId": video_id,
                    "ext": ext,
                    "filename": f"{video_id}{ext}",
                    "totalSize": total_size,
                }
            ),
            encoding="utf-8",
        )
        return {
            "uploadId": upload_id,
            "videoId": video_id,
            "filename": f"{video_id}{ext}",
        }

    @api.post("/videos/upload/chunk/{upload_id}")
    async def upload_chunk(upload_id: str, offset: int, request: Request) -> Dict[str, Any]:
        clean_uid = _sanitize_video_id(upload_id)
        meta_path = tmp_uploads_dir / f"{clean_uid}.json"
        part_path = tmp_uploads_dir / f"{clean_uid}.part"
        if not meta_path.is_file() or not part_path.is_file():
            raise HTTPException(status_code=404, detail="Sesión de subida no encontrada.")

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        chunk = await request.body()
        if not chunk:
            raise HTTPException(status_code=400, detail="Bloque vacío.")
        if offset < 0 or (offset + len(chunk)) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="El archivo supera el límite de 250 MB.")

        # os.pwrite escribe en el offset exacto sin colisiones cuando llegan 3 chunks en paralelo
        fd = os.open(str(part_path), os.O_RDWR)
        try:
            written = 0
            while written < len(chunk):
                written += os.pwrite(fd, chunk[written:], offset + written)
        finally:
            os.close(fd)

        return {
            "uploadId": clean_uid,
            "receivedOffset": offset,
            "receivedBytes": len(chunk),
            "totalSize": meta["totalSize"],
        }

    @api.post("/videos/upload/complete/{upload_id}")
    def complete_chunked_upload(upload_id: str, request: Request) -> Dict[str, Any]:
        clean_uid = _sanitize_video_id(upload_id)
        meta_path = tmp_uploads_dir / f"{clean_uid}.json"
        part_path = tmp_uploads_dir / f"{clean_uid}.part"
        if not meta_path.is_file() or not part_path.is_file():
            raise HTTPException(status_code=404, detail="Sesión de subida no encontrada.")

        meta = _json.loads(meta_path.read_text(encoding="utf-8"))
        dest_dir = Path(VIDEOS_MOUNT_DIR)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / meta["filename"]

        _remux_faststart(part_path, dest_path)
        meta_path.unlink(missing_ok=True)
        videos_volume.commit()
        _mark_volume_fresh()
        return _serialize_video(dest_path, _public_base(request))

    @api.post("/videos/upload")
    async def upload_video(request: Request, file: UploadFile = File(...)) -> Dict[str, Any]:
        _cleanup_stale_uploads()
        orig_name = file.filename or "combate.mp4"
        video_id, ext = _build_video_id(orig_name)
        tmp_uploads_dir.mkdir(parents=True, exist_ok=True)
        dest_dir = Path(VIDEOS_MOUNT_DIR)
        dest_dir.mkdir(parents=True, exist_ok=True)
        raw_tmp = tmp_uploads_dir / f"direct-{uuid.uuid4().hex[:8]}{ext}"
        dest_path = dest_dir / f"{video_id}{ext}"

        total = 0
        try:
            with raw_tmp.open("wb") as out_f:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail="El archivo supera el límite de 250 MB.",
                        )
                    out_f.write(chunk)
        except Exception:
            raw_tmp.unlink(missing_ok=True)
            raise
        finally:
            await file.close()

        if total == 0:
            raw_tmp.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="El archivo está vacío.")

        _remux_faststart(raw_tmp, dest_path)
        videos_volume.commit()
        _mark_volume_fresh()
        return _serialize_video(dest_path, _public_base(request))

    @api.get("/videos/{video_id}")
    def stream_video(video_id: str, request: Request):
        # Evitar reload bloqueante del volumen en cada chunk Range 206; solo recargar si no existe aún en caché local
        path = _find_volume_video_file(video_id)
        if path is None:
            _maybe_reload_volume(force=True)
            path = _find_volume_video_file(video_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Video no encontrado.")

        file_size = path.stat().st_size
        media_type = mimetypes.guess_type(path.name)[0] or "video/mp4"
        range_header = request.headers.get("range")

        start = 0
        end = file_size - 1
        status_code = 200

        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header.strip())
            if match:
                if match.group(1):
                    start = int(match.group(1))
                if match.group(2):
                    end = int(match.group(2))
                else:
                    # Limitar respuestas Range abiertas a 8 MB para evitar timeouts de 300s en videos largos
                    end = min(file_size - 1, start + (8 * 1024 * 1024) - 1)
                if start >= file_size:
                    raise HTTPException(status_code=416, detail="Range not satisfiable")
                end = min(end, file_size - 1)
                status_code = 206

        content_length = (end - start) + 1

        def file_iterator(file_path: Path, offset: int, length: int, chunk_size: int = 512 * 1024):
            with file_path.open("rb") as fh:
                fh.seek(offset)
                remaining = length
                while remaining > 0:
                    data = fh.read(min(chunk_size, remaining))
                    if not data:
                        break
                    remaining -= len(data)
                    yield data

        headers = {
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Cache-Control": "public, max-age=3600",
        }
        if status_code == 206:
            headers["Content-Range"] = f"bytes {start}-{end}/{file_size}"

        return StreamingResponse(
            file_iterator(path, start, content_length),
            status_code=status_code,
            media_type=media_type,
            headers=headers,
        )

    allowed_action_classes = {
        "DIRECT_BODY",
        "DIRECT_HEAD",
        "SPIN_BODY",
        "SPIN_HEAD",
        "COMBO",
        "PUNCH",
    }

    def _require_admin(request: Request) -> None:
        expected = os.environ.get("ADMIN_API_KEY", "").strip()
        if expected:
            provided = (request.headers.get("x-admin-key") or "").strip()
            if provided != expected:
                raise HTTPException(status_code=401, detail="Clave de administrador requerida.")

    @api.get("/dataset")
    def list_dataset_clips(request: Request, limit: int = 24, offset: int = 0):
        """Lista clips reales (.npz + .jpg) paginados, etiquetas guardadas y metadatos del modelo entrenado."""
        _maybe_reload_volume(min_interval=8.0)
        safe_limit = max(1, min(200, int(limit)))
        safe_offset = max(0, int(offset))
        ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
        labels_path = ds_dir / "labels.json"
        meta_path = Path(VIDEOS_MOUNT_DIR) / ".models" / "train_meta.json"

        labels_map: Dict[str, str] = {}
        if labels_path.is_file():
            try:
                labels_map = _json.loads(labels_path.read_text(encoding="utf-8"))
            except Exception:
                labels_map = {}

        model_meta: Optional[Dict[str, Any]] = None
        if meta_path.is_file():
            try:
                model_meta = _json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                model_meta = None

        if not ds_dir.is_dir():
            return JSONResponse(
                {"count": 0, "labeledCount": 0, "modelMeta": model_meta, "clips": []},
                headers={"Cache-Control": "no-store"},
            )

        base_url = _public_base(request)
        all_npz = sorted(ds_dir.glob("*.npz"), key=lambda p: p.stat().st_mtime, reverse=True)
        total_count = len(all_npz)
        labeled_count = sum(1 for p in all_npz if labels_map.get(p.stem))
        page_npz = all_npz[safe_offset : safe_offset + safe_limit]

        clips = []
        for npz in page_npz:
            jpg = npz.with_suffix(".jpg")
            clip_id = npz.stem
            clips.append(
                {
                    "clipId": clip_id,
                    "npzUrl": f"{base_url}/dataset/file/{npz.name}",
                    "thumbUrl": f"{base_url}/dataset/file/{jpg.name}" if jpg.is_file() else None,
                    "sizeBytes": npz.stat().st_size,
                    "savedLabel": labels_map.get(clip_id),
                }
            )
        auto_state_path = ds_dir / "auto_learn_state.json"
        auto_learn: Dict[str, Any] = {
            "enabled": True,
            "pendingHuman": 0,
            "pendingAuto": 0,
            "humanThreshold": 5,
            "autoThreshold": 20,
            "autoTrainRuns": 0,
        }
        if auto_state_path.is_file():
            try:
                loaded_state = _json.loads(auto_state_path.read_text(encoding="utf-8"))
                auto_learn.update(loaded_state)
            except Exception:
                pass
        return JSONResponse(
            {
                "count": total_count,
                "labeledCount": labeled_count,
                "limit": safe_limit,
                "offset": safe_offset,
                "modelMeta": model_meta,
                "autoLearn": auto_learn,
                "clips": clips,
            },
            headers={"Cache-Control": "no-store"},
        )

    @api.post("/dataset/upload")
    async def upload_dataset_clip(request: Request) -> Dict[str, Any]:
        """Recibe clips reales (.npz + .jpg en base64) desde cualquier worker y alimenta Auto-Learn en Modal."""
        import base64

        body = await request.json()
        clip_id = _sanitize_video_id(str(body.get("clipId") or ""))
        npz_b64 = str(body.get("npzBase64") or "").strip()
        jpg_b64 = str(body.get("jpgBase64") or "").strip()
        auto_verified = bool(body.get("autoVerified", False))
        if not clip_id or not npz_b64:
            raise HTTPException(status_code=400, detail="clipId y npzBase64 son requeridos.")

        videos_volume.reload()
        ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
        ds_dir.mkdir(parents=True, exist_ok=True)
        existing = list(ds_dir.glob("*.npz"))
        if len(existing) >= 450:
            return {"saved": False, "reason": "dataset_cap_reached"}

        npz_path = ds_dir / f"{clip_id}.npz"
        if npz_path.is_file():
            return {"saved": False, "reason": "duplicate", "clipId": clip_id}

        raw_npz = base64.b64decode(npz_b64)
        if len(raw_npz) > 512 * 1024:
            raise HTTPException(status_code=413, detail="Clip demasiado grande.")
        npz_path.write_bytes(raw_npz)
        if jpg_b64:
            raw_jpg = base64.b64decode(jpg_b64)
            if len(raw_jpg) <= 256 * 1024:
                (ds_dir / f"{clip_id}.jpg").write_bytes(raw_jpg)

        auto_state = _record_auto_learn_progress(new_auto=1 if auto_verified else 0)
        videos_volume.commit()
        _mark_volume_fresh()
        return {
            "saved": True,
            "clipId": clip_id,
            "autoRetrainTriggered": bool(auto_state.get("triggeredNow")),
        }

    @api.get("/model/action-net")
    def download_latest_action_net():
        """Descarga el último modelo TkdTemporalNet entrenado en la nube (Modal Volume)."""
        from fastapi.responses import FileResponse

        _maybe_reload_volume(min_interval=10.0)
        custom_model = Path(VIDEOS_MOUNT_DIR) / ".models" / "tkd_action_net.pt"
        if not custom_model.is_file():
            _maybe_reload_volume(force=True)
        if not custom_model.is_file():
            raise HTTPException(status_code=404, detail="Aún no hay modelo reentrenado en la nube.")
        return FileResponse(
            str(custom_model),
            media_type="application/octet-stream",
            filename="tkd_action_net.pt",
            headers={"Cache-Control": "no-store"},
        )

    @api.post("/dataset/label")
    async def save_dataset_label(request: Request) -> Dict[str, Any]:
        _require_admin(request)
        body = await request.json()
        clip_id = _sanitize_video_id(str(body.get("clipId") or ""))
        label = str(body.get("label") or "").strip().upper()
        if not clip_id or label not in allowed_action_classes:
            raise HTTPException(status_code=400, detail="clipId o etiqueta inválida.")

        videos_volume.reload()
        ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
        ds_dir.mkdir(parents=True, exist_ok=True)
        labels_path = ds_dir / "labels.json"
        labels_map: Dict[str, str] = {}
        if labels_path.is_file():
            try:
                labels_map = _json.loads(labels_path.read_text(encoding="utf-8"))
            except Exception:
                labels_map = {}

        labels_map[clip_id] = label
        labels_path.write_text(_json.dumps(labels_map, indent=2), encoding="utf-8")
        auto_state = _record_auto_learn_progress(new_human=1)
        videos_volume.commit()
        _mark_volume_fresh()
        return {
            "saved": True,
            "clipId": clip_id,
            "label": label,
            "labeledCount": len(labels_map),
            "autoRetrainTriggered": bool(auto_state.get("triggeredNow")),
        }

    @api.delete("/dataset/{clip_id}")
    def delete_dataset_clip(clip_id: str, request: Request) -> Dict[str, Any]:
        _require_admin(request)
        clean = _sanitize_video_id(clip_id)
        if not clean:
            raise HTTPException(status_code=400, detail="clipId inválido.")
        _maybe_reload_volume(force=True)
        ds_dir = Path(VIDEOS_MOUNT_DIR) / ".dataset"
        (ds_dir / f"{clean}.npz").unlink(missing_ok=True)
        (ds_dir / f"{clean}.jpg").unlink(missing_ok=True)
        labels_path = ds_dir / "labels.json"
        if labels_path.is_file():
            try:
                labels_map = _json.loads(labels_path.read_text(encoding="utf-8"))
                if clean in labels_map:
                    del labels_map[clean]
                    labels_path.write_text(_json.dumps(labels_map, indent=2), encoding="utf-8")
            except Exception:
                pass
        videos_volume.commit()
        _mark_volume_fresh()
        return {"deleted": True, "clipId": clean}

    @api.post("/dataset/retrain")
    def trigger_retrain_action_net(request: Request) -> Dict[str, Any]:
        _require_admin(request)
        _maybe_reload_volume(force=True)
        labels_path = Path(VIDEOS_MOUNT_DIR) / ".dataset" / "labels.json"
        labeled_count = 0
        if labels_path.is_file():
            try:
                labeled_count = len(_json.loads(labels_path.read_text(encoding="utf-8")))
            except Exception:
                labeled_count = 0
        call = retrain_action_net_cloud.spawn(epochs=22, synthetic_per_class=180)
        return {
            "status": "training_started",
            "callId": call.object_id,
            "labeledCount": labeled_count,
        }

    @api.get("/dataset/file/{filename}")
    def download_dataset_file(filename: str):
        from fastapi.responses import FileResponse

        clean = _sanitize_video_id(filename)
        if not clean or Path(clean).suffix.lower() not in (".npz", ".jpg"):
            raise HTTPException(status_code=400, detail="Archivo de dataset inválido.")
        target = Path(VIDEOS_MOUNT_DIR) / ".dataset" / clean
        if not target.is_file():
            _maybe_reload_volume(force=True)
        if not target.is_file():
            raise HTTPException(status_code=404, detail="Clip no encontrado.")
        media = "image/jpeg" if target.suffix.lower() == ".jpg" else "application/octet-stream"
        cache_hdr = "public, max-age=86400, immutable" if target.suffix.lower() == ".jpg" else "public, max-age=3600"
        return FileResponse(
            str(target),
            media_type=media,
            filename=clean,
            headers={"Cache-Control": cache_hdr},
        )

    @api.delete("/videos/{video_id}")
    def delete_video(video_id: str, request: Request) -> Dict[str, Any]:
        _require_admin(request)
        _maybe_reload_volume(force=True)
        path = _find_volume_video_file(video_id)
        if path is None:
            raise HTTPException(status_code=404, detail="Video no encontrado.")
        path.unlink(missing_ok=True)
        videos_volume.commit()
        _mark_volume_fresh()
        return {"deleted": True, "videoId": path.stem}

    return api
