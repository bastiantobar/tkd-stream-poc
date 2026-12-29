#!/usr/bin/env python3
"""
tkd-stream-poc | Fase 1: Worker de Visión Artificial (Taekwondo WT)
Detecta técnicas básicas (patada al peto y patada a la cabeza) en videos o
transmisiones de YouTube usando YOLOv8-Pose, clasifica competidores CHUNG/HONG
por color de peto en espacio HSV y emite eventos JSON al event-broker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

# En macOS, el OpenSSL embebido en opencv-python necesita SSL_CERT_FILE antes de importar cv2
if not os.environ.get("SSL_CERT_FILE"):
    try:
        import certifi as _certifi

        os.environ["SSL_CERT_FILE"] = _certifi.where()
    except Exception:
        pass

import cv2
import numpy as np
import requests
import yt_dlp
from ultralytics import YOLO

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    import tesserocr
    from PIL import Image as PilImage
except ImportError:
    tesserocr = None
    PilImage = None

try:
    import action_net
except ImportError:
    action_net = None

try:
    import digit_ocr
except ImportError:
    digit_ocr = None

try:
    import continuous_learner
except ImportError:
    continuous_learner = None

try:
    import wt_rules
except ImportError:
    wt_rules = None

# Índices COCO Pose (17 keypoints)
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

# Reglas de detección (frames consecutivos mínimos)
MIN_FRAMES_HEAD_KICK = 3      # DOLYO_HEAD (+3 pts)
MIN_FRAMES_BODY_KICK = 4      # BANDAL_CHAGUI (+2 pts)
DEFAULT_COOLDOWN_SEC = 1.2
DEFAULT_ENDPOINT = "http://localhost:8080/api/eventos"
DEFAULT_CLOUD_DATASET_API = "https://bastiantobar--tkd-vision-worker-video-api.us-east.modal.run"
DEFAULT_MODEL = "yolov8n-pose.pt"
FFMPEG_LIVE_OPTIONS = "reconnect;1|reconnect_streamed;1|reconnect_delay_max;5"
MAX_LIVE_RECONNECT_ATTEMPTS = 5
LIVE_RECONNECT_DELAY_SEC = 2.0

# Definición de técnicas WT y mensajes para espectadores principiantes (Art. 12 WT)
TECHNIQUES = (
    {
        k: {
            "tecnica": str(v["tecnica"]),
            "puntos": int(v["puntos"]),
            "explicacion": str(v["explicacion"]),
        }
        for k, v in wt_rules.WT_TECHNIQUES.items()
        if k in ("BANDAL_CHAGUI", "DOLYO_HEAD", "SPIN_BODY", "SPIN_HEAD")
    }
    if wt_rules is not None
    else {
        "BANDAL_CHAGUI": {
            "tecnica": "Patada al peto",
            "puntos": 2,
            "explicacion": "Patada limpia con el pie sobre el protector del torso (+2 pts).",
        },
        "DOLYO_HEAD": {
            "tecnica": "Patada a la cabeza",
            "puntos": 3,
            "explicacion": "Patada limpia con el pie a la cabeza del rival (+3 pts).",
        },
        "SPIN_BODY": {
            "tecnica": "Patada con giro al peto",
            "puntos": 4,
            "explicacion": "Patada al peto con giro completo del cuerpo (+4 pts).",
        },
        "SPIN_HEAD": {
            "tecnica": "Patada con giro a la cabeza",
            "puntos": 6,
            "explicacion": "Patada giratoria a la cabeza (+3 base y +3 extra por giro = +6 pts).",
        },
    }
)


@dataclass
class CompetitorCandidate:
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    area: float
    keypoints: np.ndarray  # shape (17, 3) -> [x, y, conf]
    blue_ratio: float = 0.0
    red_ratio: float = 0.0
    dark_pants_ratio: float = 0.0
    label: str = "UNKNOWN"


@dataclass
class CompetitorTrackerState:
    head_kick_frames: int = 0
    body_kick_frames: int = 0
    last_event_ts: float = -999.0
    last_banner_text: str = ""
    last_banner_until: float = 0.0
    last_shoulder_dx: Optional[float] = None
    last_spin_ts: float = -999.0


def extract_video_id(url_or_path: str) -> str:
    """Extrae el ID de 11 caracteres de YouTube (o devuelve la ruta/URL limpia)."""
    raw = (url_or_path or "").strip()
    if not raw:
        return ""
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", raw):
        return raw
    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        if "youtu.be" in host:
            parts = [p for p in parsed.path.split("/") if p]
            if parts and re.fullmatch(r"[a-zA-Z0-9_-]{11}", parts[0]):
                return parts[0]
        v_param = (parse_qs(parsed.query).get("v") or [None])[0]
        if v_param and re.fullmatch(r"[a-zA-Z0-9_-]{11}", v_param):
            return v_param
        parts = [p for p in parsed.path.split("/") if p]
        for idx, part in enumerate(parts):
            if part in ("embed", "live", "shorts", "v") and idx + 1 < len(parts):
                cand = parts[idx + 1]
                if re.fullmatch(r"[a-zA-Z0-9_-]{11}", cand):
                    return cand
    except Exception:
        pass
    return raw


def parse_start_seconds(url: str, override: Optional[float] = None) -> float:
    """Extrae el segundo inicial desde ?t=7508s / ?t=2h5m8s / ?start=120 o usa --start."""
    if override is not None and override >= 0:
        return float(override)

    try:
        qs = parse_qs(urlparse(url).query)
        raw = (qs.get("t") or qs.get("start") or [None])[0]
        if not raw:
            return 0.0
        raw = raw.strip().lower()
        if raw.isdigit():
            return float(raw)
        if raw.endswith("s") and raw[:-1].isdigit():
            return float(raw[:-1])
        match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s?)?", raw)
        if match and any(match.groups()):
            h = int(match.group(1) or 0)
            m = int(match.group(2) or 0)
            s = int(match.group(3) or 0)
            return float(h * 3600 + m * 60 + s)
    except Exception:
        return 0.0
    return 0.0


def build_ydl_opts(
    cookies_path: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> Dict[str, object]:
    """
    Construye opciones de yt-dlp optimizadas para YouTube Live (HLS <= 720p) y VOD H.264,
    con soporte flexible para --cookies-file (prioritario si existe) o --cookies-browser.
    """
    ydl_opts: Dict[str, object] = {
        "format": (
            "best[height<=720][protocol^=m3u8]/"
            "bestvideo[height<=720][vcodec^=avc1][protocol^=m3u8]/"
            "bestvideo[height<=720][protocol^=m3u8]/"
            "bestvideo[height<=720][ext=mp4][vcodec^=avc1][protocol^=http]/"
            "best[height<=720][vcodec^=avc1][ext=mp4]/"
            "best[height<=720]/best"
        ),
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    if cookies_path and os.path.exists(cookies_path):
        ydl_opts["cookiefile"] = cookies_path
    elif cookies_browser and cookies_browser.strip():
        ydl_opts["cookiesfrombrowser"] = (cookies_browser.strip(),)
    return ydl_opts


def extract_stream_url(
    url_or_path: str,
    cookies_path: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> Tuple[str, bool]:
    """
    Extrae la URL directa del stream (HLS o <= 720p) usando yt-dlp sin descargar
    el video completo. Si se pasa una ruta de archivo local existente (.mp4), omite
    yt-dlp y la devuelve directa. Retorna (stream_url, is_live).
    """
    if os.path.exists(url_or_path):
        return url_or_path, False

    parsed_direct = urlparse(url_or_path)
    if parsed_direct.scheme not in ("http", "https"):
        return url_or_path, False

    if re.search(r"\.(mp4|webm|mov|m4v|mkv|m3u8)$", parsed_direct.path, re.IGNORECASE):
        return url_or_path, parsed_direct.path.lower().endswith(".m3u8")

    ydl_opts = build_ydl_opts(cookies_path=cookies_path, cookies_browser=cookies_browser)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url_or_path, download=False)
    except (UnboundLocalError, yt_dlp.utils.DownloadError):
        # Respaldo genérico si algún selector específico no está disponible para este video
        fallback_opts = dict(ydl_opts)
        fallback_opts.pop("extractor_args", None)
        fallback_opts["format"] = "best[height<=720]/bestvideo[height<=720]/best"
        with yt_dlp.YoutubeDL(fallback_opts) as ydl:
            info = ydl.extract_info(url_or_path, download=False)

    if not info:
        raise RuntimeError("No se pudo obtener información del video con yt-dlp.")

    is_live = bool(info.get("is_live", False))
    stream_url = info.get("url")
    if not stream_url and "formats" in info:
        candidates = [
            f
            for f in info["formats"]
            if f.get("url")
            and f.get("vcodec") != "none"
            and (f.get("height") or 0) <= 720
        ]
        if candidates:
            candidates.sort(key=lambda f: f.get("height") or 0, reverse=True)
            stream_url = candidates[0]["url"]

    if not stream_url:
        raise RuntimeError("yt-dlp no devolvió una URL directa reproducible.")

    return stream_url, is_live


def get_valid_point(keypoints: np.ndarray, idx: int, kp_conf: float) -> Optional[Tuple[float, float]]:
    """Devuelve (x, y) si el keypoint supera el umbral de confianza y es válido."""
    if keypoints is None or idx >= len(keypoints):
        return None
    x, y, conf = float(keypoints[idx][0]), float(keypoints[idx][1]), float(keypoints[idx][2])
    if conf >= kp_conf and (x > 1.0 or y > 1.0):
        return (x, y)
    return None


def compute_dark_pants_ratio(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
) -> float:
    """
    Calcula la proporción de píxeles oscuros en las piernas (mitad inferior del box).
    Permite distinguir al árbitro (pantalón azul marino/negro) de los competidores
    con dobok blanco.
    """
    h_img, w_img = frame.shape[:2]
    bx1, by1, bx2, by2 = bbox
    bw = bx2 - bx1
    bh = by2 - by1
    px1 = int(max(0, bx1 + bw * 0.18))
    px2 = int(min(w_img, bx2 - bw * 0.18))
    py1 = int(max(0, by1 + bh * 0.52))
    py2 = int(min(h_img, by2 - bh * 0.05))
    if px2 <= px1 + 2 or py2 <= py1 + 2:
        return 0.0
    roi = frame[py1:py2, px1:px2]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask_dark = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 255, 75]))
    return float(np.count_nonzero(mask_dark)) / float(hsv.shape[0] * hsv.shape[1])


def compute_torso_hsv_scores(
    frame: np.ndarray,
    bbox: Tuple[float, float, float, float],
    keypoints: np.ndarray,
    kp_conf: float = 0.30,
) -> Tuple[float, float]:
    """
    Calcula la proporción de píxeles azules (CHUNG) y rojos (HONG) en la región
    del torso (hombros-caderas) y casco en espacio HSV de alta saturación para
    evitar contaminación por camisa celeste del árbitro o tatami azul claro.
    """
    h_img, w_img = frame.shape[:2]
    torso_pts = [
        pt
        for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP)
        if (pt := get_valid_point(keypoints, idx, kp_conf)) is not None
    ]

    bx1, by1, bx2, by2 = bbox
    bw = bx2 - bx1
    bh = by2 - by1

    if len(torso_pts) >= 2:
        xs = [p[0] for p in torso_pts]
        ys = [p[1] for p in torso_pts]
        pad_x = max(4.0, (max(xs) - min(xs)) * 0.08)
        x1 = int(max(0, min(xs) - pad_x))
        x2 = int(min(w_img, max(xs) + pad_x))
        # Incluir parte superior (casco/hombros) hasta la cadera
        y1 = int(max(0, min(by1, min(ys))))
        y2 = int(min(h_img, max(ys)))
    else:
        x1 = int(max(0, bx1 + bw * 0.20))
        x2 = int(min(w_img, bx2 - bw * 0.20))
        y1 = int(max(0, by1))
        y2 = int(min(h_img, by1 + bh * 0.55))

    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return 0.0, 0.0

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0, 0.0

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    total_pixels = float(hsv.shape[0] * hsv.shape[1])

    # Azul rey CHUNG (peto + casco saturado; excluye camisa celeste y tatami cian)
    mask_blue = cv2.inRange(hsv, np.array([102, 115, 35]), np.array([135, 255, 225]))

    # Rojo HONG (peto + casco saturado)
    mask_red_low = cv2.inRange(hsv, np.array([0, 115, 45]), np.array([11, 255, 255]))
    mask_red_high = cv2.inRange(hsv, np.array([166, 115, 45]), np.array([179, 255, 255]))
    mask_red = cv2.bitwise_or(mask_red_low, mask_red_high)

    blue_ratio = float(np.count_nonzero(mask_blue)) / total_pixels
    red_ratio = float(np.count_nonzero(mask_red)) / total_pixels
    return blue_ratio, red_ratio


def select_and_classify_competitors(
    frame: np.ndarray,
    boxes_xyxy: np.ndarray,
    keypoints_data: np.ndarray,
    kp_conf: float = 0.30,
) -> List[CompetitorCandidate]:
    """
    Filtra las detecciones para quedarse con los 2 competidores más grandes
    ubicados en la zona central del tatami (excluyendo al árbitro con pantalón
    oscuro y al público) y los clasifica como CHUNG (Azul) o HONG (Rojo) en HSV.
    """
    h_img, w_img = frame.shape[:2]
    frame_area = float(h_img * w_img)

    central_candidates: List[CompetitorCandidate] = []
    fallback_candidates: List[CompetitorCandidate] = []

    for i in range(len(boxes_xyxy)):
        x1, y1, x2, y2 = [float(v) for v in boxes_xyxy[i]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        area = bw * bh
        if area < frame_area * 0.008:
            continue

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        kps = keypoints_data[i]
        cand = CompetitorCandidate(bbox=(x1, y1, x2, y2), area=area, keypoints=kps)
        cand.blue_ratio, cand.red_ratio = compute_torso_hsv_scores(
            frame, cand.bbox, cand.keypoints, kp_conf
        )
        cand.dark_pants_ratio = compute_dark_pants_ratio(frame, cand.bbox)

        # Zona central del tatami (evita gradas superiores/inferiores y bordes laterales)
        in_center_x = (0.12 * w_img) <= cx <= (0.88 * w_img)
        in_center_y = (0.15 * h_img) <= cy <= (0.92 * h_img)
        if in_center_x and in_center_y:
            central_candidates.append(cand)
        else:
            fallback_candidates.append(cand)

    # Si hay más de 2 personas en el centro (p. ej. 2 competidores + árbitro),
    # filtrar primero al árbitro (pantalón oscuro >= 28% incluso si usa camisa celeste/corbata azul;
    # los atletas siempre visten dobok con pantalón blanco).
    if len(central_candidates) > 2:
        non_ref = [
            c
            for c in central_candidates
            if not (c.dark_pants_ratio >= 0.28 and c.red_ratio < 0.22)
        ]
        if len(non_ref) >= 2:
            central_candidates = non_ref

    central_candidates.sort(key=lambda c: c.area, reverse=True)
    selected = central_candidates[:2]

    # Si no se hallaron 2 en la zona estricta, completar con los mayores del resto
    if len(selected) < 2 and fallback_candidates:
        fallback_candidates.sort(key=lambda c: c.area, reverse=True)
        selected.extend(fallback_candidates[: 2 - len(selected)])

    for cand in selected:
        cand.label = "CHUNG" if cand.blue_ratio >= cand.red_ratio else "HONG"

    # Si hay 2 competidores y ambos cayeron en el mismo color, desempatar por dominancia relativa
    if len(selected) == 2 and selected[0].label == selected[1].label:
        c0, c1 = selected[0], selected[1]
        score0 = c0.blue_ratio - c0.red_ratio
        score1 = c1.blue_ratio - c1.red_ratio
        if score0 >= score1:
            c0.label = "CHUNG"
            c1.label = "HONG"
        else:
            c0.label = "HONG"
            c1.label = "CHUNG"

    return selected


def detect_referee_candidate(
    frame: np.ndarray,
    boxes_xyxy: np.ndarray,
    keypoints_data: np.ndarray,
    competitors: List[CompetitorCandidate],
    kp_conf: float = 0.30,
) -> Optional[CompetitorCandidate]:
    """
    Identifica al árbitro central del tatami (excluyendo a los 2 competidores seleccionados):
      1) Prioridad 1: pantalón oscuro (>= 25% en zona inferior, uniforme clásico Chile / WT) sin peto rojo.
      2) Prioridad 2: uniforme blanco WT (Grand Prix / JJ.OO.): persona grande en el tatami sin peto
         azul ni rojo (max(blue, red) < 0.10) y tamaño comparable a los competidores.
    """
    if boxes_xyxy is None or len(boxes_xyxy) == 0:
        return None
    h_img, w_img = frame.shape[:2]
    frame_area = float(h_img * w_img)
    min_comp_area = min((c.area for c in competitors), default=frame_area * 0.015)

    def _is_same_box(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> bool:
        ix1 = max(b1[0], b2[0])
        iy1 = max(b1[1], b2[1])
        ix2 = min(b1[2], b2[2])
        iy2 = min(b1[3], b2[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return False
        a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return (inter / (a1 + a2 - inter)) >= 0.55

    dark_ref_cands: List[CompetitorCandidate] = []
    white_ref_cands: List[CompetitorCandidate] = []

    for i in range(len(boxes_xyxy)):
        box = tuple(float(v) for v in boxes_xyxy[i])
        x1, y1, x2, y2 = box
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area < max(frame_area * 0.008, min_comp_area * 0.30):
            continue
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        if not ((0.10 * w_img) <= cx <= (0.90 * w_img) and (0.15 * h_img) <= cy <= (0.92 * h_img)):
            continue
        if any(_is_same_box(box, c.bbox) for c in competitors):
            continue

        kps = keypoints_data[i]
        b_ratio, r_ratio = compute_torso_hsv_scores(frame, box, kps, kp_conf)
        dp_ratio = compute_dark_pants_ratio(frame, box)
        cand = CompetitorCandidate(
            bbox=box,
            area=area,
            keypoints=kps,
            label="REFEREE",
            blue_ratio=b_ratio,
            red_ratio=r_ratio,
            dark_pants_ratio=dp_ratio,
        )
        if dp_ratio >= 0.25 and r_ratio < 0.22:
            dark_ref_cands.append(cand)
        elif max(b_ratio, r_ratio) < 0.10 and area >= min_comp_area * 0.45:
            white_ref_cands.append(cand)

    if dark_ref_cands:
        dark_ref_cands.sort(key=lambda c: c.area, reverse=True)
        return dark_ref_cands[0]
    if white_ref_cands:
        white_ref_cands.sort(key=lambda c: c.area, reverse=True)
        return white_ref_cands[0]
    return None


def evaluate_kick_geometry(
    keypoints: np.ndarray,
    kp_conf: float = 0.30,
) -> Tuple[bool, bool]:
    """
    Evalúa reglas geométricas COCO sobre un competidor:
    - head_kick (DOLYO_HEAD): tobillo (15 o 16) por encima del hombro (5 o 6) -> y_ankle < y_shoulder
    - body_kick (BANDAL_CHAGUI):
      1) Regla principal: tobillo (15 o 16) por encima de la cadera (11 o 12) -> y_ankle < y_hip
      2) Refuerzo para cámaras de plano abierto: rodilla (13 o 14) elevada a la altura de la
         cadera con clara separación asimétrica entre ambas rodillas/tobillos (cámara de patada).
    Retorna (is_head_kick_frame, is_body_kick_frame).
    """
    shoulders = [
        pt[1]
        for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER)
        if (pt := get_valid_point(keypoints, idx, kp_conf)) is not None
    ]
    hip_pts = [
        pt
        for idx in (KP_LEFT_HIP, KP_RIGHT_HIP)
        if (pt := get_valid_point(keypoints, idx, kp_conf)) is not None
    ]
    ankle_pts = [
        pt
        for idx in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE)
        if (pt := get_valid_point(keypoints, idx, kp_conf)) is not None
    ]
    hips = [pt[1] for pt in hip_pts]
    knees = [
        pt[1]
        for idx in (KP_LEFT_KNEE, KP_RIGHT_KNEE)
        if (pt := get_valid_point(keypoints, idx, kp_conf)) is not None
    ]
    ankles = [pt[1] for pt in ankle_pts]

    if not ankles and not knees:
        return False, False

    min_ankle_y = min(ankles) if ankles else 99999.0
    shoulder_ref_y = float(np.mean(shoulders)) if shoulders else None
    hip_ref_y = float(np.mean(hips)) if hips else None
    hip_ref_x = float(np.mean([pt[0] for pt in hip_pts])) if hip_pts else None

    is_head = False
    if shoulder_ref_y is not None and ankles:
        if min_ankle_y < shoulder_ref_y:
            is_head = True
        elif hip_ref_y is not None and len(knees) >= 1:
            torso_h = max(20.0, hip_ref_y - shoulder_ref_y)
            # Refuerzo estricto de patada alta: tobillo casi a altura de hombro y rodilla claramente sobre la cadera
            if min_ankle_y <= (shoulder_ref_y + 0.12 * torso_h) and min(knees) <= (hip_ref_y - 0.12 * torso_h):
                is_head = True

    is_body = False
    if hip_ref_y is not None:
        torso_h = max(18.0, hip_ref_y - shoulder_ref_y) if shoulder_ref_y is not None else 45.0
        if ankles and min_ankle_y <= (hip_ref_y + 0.14 * torso_h):
            # Patada al peto: tobillo por encima o a la altura de la línea de cadera
            is_body = True
        elif hip_ref_x is not None and ankle_pts:
            # Extensión lateral/frontal de patada al peto (bandal/yop chagui en cámara lateral):
            # pie extendido horizontalmente lejos de la cadera y claramente despegado del suelo
            for ax, ay in ankle_pts:
                dx = abs(ax - hip_ref_x) / torso_h
                dy = (ay - hip_ref_y) / torso_h
                if dx >= 0.72 and dy <= 0.42:
                    is_body = True
                    break
        if not is_body and len(knees) == 2 and len(ankles) == 2 and shoulder_ref_y is not None:
            dk = (min(knees) - hip_ref_y) / torso_h
            da = (min(ankles) - hip_ref_y) / torso_h
            ans = abs(ankles[0] - ankles[1]) / torso_h
            # Patada al peto en plano abierto: rodilla elevada hacia cadera + pie
            # claramente despegado del suelo respecto a la pierna de apoyo
            if dk <= 0.48 and da <= 1.18 and ans >= 0.30:
                is_body = True

    return is_head, is_body


def check_opponent_contact(
    attacker: CompetitorCandidate,
    opponent: Optional[CompetitorCandidate],
    kp_conf: float = 0.28,
) -> bool:
    """
    Valida proximidad espacial entre el tobillo elevado del atacante y la caja
    corporal/casco del rival para filtrar patadas al aire en modo solo-pose.
    """
    if opponent is None:
        return False
    ox1, oy1, ox2, oy2 = opponent.bbox
    ow = max(10.0, ox2 - ox1)
    oh = max(10.0, oy2 - oy1)
    # Zona puntuable del rival (casco + torso) con margen lateral de tolerancia
    zone_x1 = ox1 - 0.28 * ow
    zone_x2 = ox2 + 0.28 * ow
    zone_y1 = oy1 - 0.08 * oh
    zone_y2 = oy1 + 0.72 * oh

    for idx in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE):
        pt = get_valid_point(attacker.keypoints, idx, kp_conf)
        if pt is not None and zone_x1 <= pt[0] <= zone_x2 and zone_y1 <= pt[1] <= zone_y2:
            return True
    return False


def detect_torso_spin(
    keypoints: np.ndarray,
    prev_shoulder_dx: Optional[float],
    kp_conf: float = 0.28,
) -> Tuple[bool, Optional[float]]:
    """
    Detecta rotación de torso (giro de 180°/360°) midiendo la inversión de signo
    del vector horizontal entre hombro izquierdo y derecho.
    """
    ls = get_valid_point(keypoints, KP_LEFT_SHOULDER, kp_conf)
    rs = get_valid_point(keypoints, KP_RIGHT_SHOULDER, kp_conf)
    if ls is None or rs is None:
        return False, prev_shoulder_dx
    cur_dx = ls[0] - rs[0]
    if abs(cur_dx) < 6.0:
        return False, prev_shoulder_dx
    spun = (
        prev_shoulder_dx is not None
        and abs(prev_shoulder_dx) >= 6.0
        and (prev_shoulder_dx * cur_dx) < 0
    )
    return spun, cur_dx


class TechniqueDetectorEngine:
    """
    Mantiene contadores de frames consecutivos y cooldown por competidor
    para detectar BANDAL_CHAGUI y DOLYO_HEAD sin disparar duplicados.
    """

    def __init__(
        self,
        cooldown_sec: float = DEFAULT_COOLDOWN_SEC,
        kp_conf: float = 0.30,
        min_head_frames: int = MIN_FRAMES_HEAD_KICK,
        min_body_frames: int = MIN_FRAMES_BODY_KICK,
    ):
        self.cooldown_sec = cooldown_sec
        self.kp_conf = kp_conf
        self.min_head_frames = min_head_frames
        self.min_body_frames = min_body_frames
        self.states: Dict[str, CompetitorTrackerState] = {
            "CHUNG": CompetitorTrackerState(),
            "HONG": CompetitorTrackerState(),
        }

    def reset(self) -> None:
        """Reinicia contadores y cooldowns al cambiar de video o hacer seek."""
        self.states = {
            "CHUNG": CompetitorTrackerState(),
            "HONG": CompetitorTrackerState(),
        }

    def update(
        self,
        competitor: str,
        keypoints: np.ndarray,
        video_ts: float,
        has_contact: bool = True,
    ) -> Optional[Dict[str, object]]:
        if competitor not in self.states:
            return None

        state = self.states[competitor]

        spun, next_dx = detect_torso_spin(keypoints, state.last_shoulder_dx, self.kp_conf)
        state.last_shoulder_dx = next_dx
        if spun:
            state.last_spin_ts = video_ts

        # Durante el cooldown por competidor no acumulamos frames de la patada anterior
        if (video_ts - state.last_event_ts) < self.cooldown_sec:
            state.head_kick_frames = 0
            state.body_kick_frames = 0
            return None

        is_head, is_body = evaluate_kick_geometry(keypoints, self.kp_conf)

        if is_head and has_contact:
            state.head_kick_frames += 1
        else:
            state.head_kick_frames = 0

        if is_body and has_contact:
            state.body_kick_frames += 1
        else:
            state.body_kick_frames = 0

        recent_spin = 0.0 <= (video_ts - state.last_spin_ts) <= 0.9
        detected_code: Optional[str] = None
        if state.head_kick_frames >= self.min_head_frames:
            detected_code = "SPIN_HEAD" if recent_spin else "DOLYO_HEAD"
        elif state.body_kick_frames >= self.min_body_frames:
            detected_code = "SPIN_BODY" if recent_spin else "BANDAL_CHAGUI"

        if not detected_code:
            return None

        # Registrar evento y reiniciar contadores para evitar disparos duplicados
        state.last_event_ts = video_ts
        state.head_kick_frames = 0
        state.body_kick_frames = 0

        tech_meta = TECHNIQUES[detected_code]
        state.last_banner_text = f"{competitor}: {tech_meta['tecnica']} (+{tech_meta['puntos']})"
        state.last_banner_until = time.monotonic() + 2.5

        return {
            "timestampVideo": round(float(video_ts), 2),
            "competidor": competitor,
            "tecnica": tech_meta["tecnica"],
            "puntos": tech_meta["puntos"],
            "explicacion": tech_meta["explicacion"],
        }


SCORE_DELTA_TECHNIQUES: Dict[int, Dict[str, object]] = (
    {
        k: {
            "tecnica": str(v["tecnica"]),
            "puntos": int(v["puntos"]),
            "explicacion": str(v["explicacion"]),
        }
        for k, v in wt_rules.WT_SCORE_DELTA_MAP.items()
    }
    if wt_rules is not None
    else {
        1: {
            "tecnica": "Falta",
            "puntos": 1,
            "explicacion": "Falta sancionada por el árbitro (+1 punto para el rival).",
        },
        2: {
            "tecnica": "Patada al peto",
            "puntos": 2,
            "explicacion": "Patada limpia con el pie sobre el protector del torso (+2 pts).",
        },
        3: {
            "tecnica": "Patada a la cabeza",
            "puntos": 3,
            "explicacion": "Patada limpia que conecta en el casco del rival (+3 pts).",
        },
        4: {
            "tecnica": "Patada con giro al peto",
            "puntos": 4,
            "explicacion": "Patada al peto con giro completo del cuerpo (+4 pts).",
        },
        5: {
            "tecnica": "Combinación",
            "puntos": 5,
            "explicacion": "Combinación de patada al peto (+2) y patada a la cabeza (+3) = +5 pts.",
        },
        6: {
            "tecnica": "Patada con giro a la cabeza",
            "puntos": 6,
            "explicacion": "Patada giratoria a la cabeza (+3 base y +3 extra por giro = +6 pts).",
        },
    }
)


def _find_color_digit_boxes(
    hsv_region: np.ndarray,
    mask: np.ndarray,
    w_img: int,
    h_img: int,
    y_offset: int = 0,
    x_offset: int = 0,
    allow_square: bool = False,
) -> List[Tuple[int, int, int, int, float]]:
    """Encuentra casillas rectangulares de marcador con dígitos blancos sobre fondo de color."""
    kernel = np.ones((3, 3), np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    clean = cv2.morphologyEx(clean, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_w = max(18, int(w_img * 0.025))
    max_w = int(w_img * 0.16)
    min_h = max(14, int(h_img * 0.025))
    max_h = int(h_img * (0.18 if allow_square else 0.13))
    min_aspect = 0.72 if allow_square else 1.12

    boxes: List[Tuple[int, int, int, int, float]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if not (min_w <= w <= max_w and min_h <= h <= max_h):
            continue
        aspect = w / float(max(1, h))
        if not (min_aspect <= aspect <= 3.4):
            continue
        area = cv2.contourArea(cnt)
        fill = area / float(max(1, w * h))
        if fill < 0.50:
            continue

        # Verificar presencia de píxeles blancos (el dígito del marcador) en el interior
        px1 = x + max(1, int(w * 0.12))
        px2 = max(px1 + 1, x + int(w * 0.88))
        py1 = y + max(1, int(h * 0.10))
        py2 = max(py1 + 1, y + int(h * 0.90))
        inner_hsv = hsv_region[py1:py2, px1:px2]
        if inner_hsv.size == 0:
            continue
        white_mask = (inner_hsv[:, :, 1] <= 105) & (inner_hsv[:, :, 2] >= 155)
        white_ratio = float(np.count_nonzero(white_mask)) / float(white_mask.size)
        if not (0.015 <= white_ratio <= 0.55):
            continue

        boxes.append((x + x_offset, y + y_offset, w, h, fill))

    return boxes


def _extract_scoreboard_fg_mask(hsv_img: np.ndarray) -> np.ndarray:
    """Extrae dígitos en primer plano: blanco (WT/Daedo) o amarillo brillante (líder en Daedo Chile)."""
    white = (hsv_img[:, :, 1] <= 105) & (hsv_img[:, :, 2] >= 155)
    yellow = (
        (hsv_img[:, :, 0] >= 16)
        & (hsv_img[:, :, 0] <= 44)
        & (hsv_img[:, :, 1] >= 95)
        & (hsv_img[:, :, 2] >= 165)
    )
    return (white | yellow).astype(np.uint8) * 255


def _locate_daedo_large_panels(
    frame: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Detecta marcadores grandes estilo Daedo / FECHITA (Taekwondo chileno OBS):
    panel rojo y panel azul grandes (~8%-30% altura) lado a lado con reloj central,
    y recorta automáticamente la zona interior del puntaje gigante (sin 'CHI', 'HITS' ni 'GAM-JEOM').
    """
    h_img, w_img = frame.shape[:2]
    bands = [
        (0, int(h_img * 0.36), 0, w_img),
        (int(h_img * 0.72), h_img, 0, w_img),
    ]
    kernel = np.ones((5, 5), np.uint8)

    for y1, y2, x1, x2 in bands:
        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        mask_blue = cv2.inRange(hsv, np.array([92, 95, 70]), np.array([135, 255, 255]))
        mask_red1 = cv2.inRange(hsv, np.array([0, 95, 70]), np.array([14, 255, 255]))
        mask_red2 = cv2.inRange(hsv, np.array([164, 95, 70]), np.array([179, 255, 255]))
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)

        def _find_large(mask: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
            clean = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            cnts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out: List[Tuple[int, int, int, int, float]] = []
            for cnt in cnts:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                if not (int(w_img * 0.072) <= cw <= int(w_img * 0.22)):
                    continue
                if not (int(h_img * 0.125) <= ch <= int(h_img * 0.30)):
                    continue
                asp = cw / float(max(1, ch))
                if not (0.55 <= asp <= 1.75):
                    continue
                fill = cv2.contourArea(cnt) / float(max(1, cw * ch))
                if fill < 0.52:
                    continue
                # Verificar presencia de dígito blanco o amarillo en el centro del panel
                ix1, ix2 = cx + int(cw * 0.14), cx + int(cw * 0.86)
                iy1, iy2 = cy + int(ch * 0.14), cy + int(ch * 0.78)
                inner = hsv[iy1:iy2, ix1:ix2]
                if inner.size == 0:
                    continue
                fg = _extract_scoreboard_fg_mask(inner)
                fg_ratio = float(np.count_nonzero(fg)) / float(max(1, fg.size))
                if not (0.03 <= fg_ratio <= 0.65):
                    continue
                out.append((cx + x1, cy + y1, cw, ch, fill))
            return out

        blues = _find_large(mask_blue)
        reds = _find_large(mask_red)
        reg_h, reg_w = hsv.shape[:2]

        def _daedo_digit_sub(px: int, py: int, pw: int, ph: int, is_right_panel: bool) -> Tuple[int, int, int, int]:
            # En Daedo la barra de nombre cubre la mitad del reloj central; recortar el lado del reloj
            # para aislar únicamente el dígito principal gigante (sin reloj, 'CHI', 'HITS' ni 'GAM-JEOM').
            x_start = 0.28 if is_right_panel else 0.20
            x_width = 0.50
            return (
                px + int(pw * x_start),
                py + int(ph * 0.22),
                max(18, int(pw * x_width)),
                max(18, int(ph * 0.48)),
            )

        best = None
        best_sc = -1.0
        for bx, by, bw, bh, bf in blues:
            bcx, bcy = bx + bw * 0.5, by + bh * 0.5
            for rx, ry, rw, rh, rf in reds:
                rcx, rcy = rx + rw * 0.5, ry + rh * 0.5
                area_ratio = (bw * bh) / float(max(1, rw * rh))
                if not (0.55 <= area_ratio <= 1.85):
                    continue
                if abs(bcy - rcy) > 0.05 * h_img:
                    continue
                dx = abs(bcx - rcx)
                if not (0.85 * bw <= dx <= 4.5 * bw):
                    continue
                sc = (bf + rf) * (bw * bh + rw * rh)
                if sc > best_sc:
                    best_sc = sc
                    blue_is_right = bcx > rcx
                    best = (
                        _daedo_digit_sub(bx, by, bw, bh, blue_is_right),
                        _daedo_digit_sub(rx, ry, rw, rh, not blue_is_right),
                    )

        # Respaldo espejo horizontal para Daedo (si las sillas rojas o el tatami azul fusionan un panel)
        if best is None:
            def _check_daedo_mirror(
                mx: int, my: int, mw: int, mh: int, color_mask: np.ndarray, is_right: bool
            ) -> Optional[float]:
                if mx < 0 or my < 0 or (mx + mw) > reg_w or (my + mh) > reg_h:
                    return None
                sx, sy, sw, sh = _daedo_digit_sub(mx, my, mw, mh, is_right)
                c_fill = float(np.count_nonzero(color_mask[sy : sy + sh, sx : sx + sw])) / float(max(1, sw * sh))
                if c_fill < 0.45:
                    return None
                inner = hsv[sy : sy + sh, sx : sx + sw]
                if inner.size == 0:
                    return None
                fg = _extract_scoreboard_fg_mask(inner)
                fg_ratio = float(np.count_nonzero(fg)) / float(max(1, fg.size))
                if not (0.04 <= fg_ratio <= 0.65):
                    return None
                return c_fill

            for bx, by, bw, bh, bf in blues:
                lx, ly = bx - x1, by - y1
                for gap_mult in (0.0, 0.06, 0.45, 0.55):
                    gap = int(bw * gap_mult)
                    for cand_rx, blue_is_right in ((lx - gap - bw, True), (lx + bw + gap, False)):
                        rf = _check_daedo_mirror(cand_rx, ly, bw, bh, mask_red, not blue_is_right)
                        if rf is not None:
                            sc = (bf + rf) * (2 * bw * bh) * (1.15 if gap_mult <= 0.08 else 1.0)
                            if sc > best_sc:
                                best_sc = sc
                                best = (
                                    _daedo_digit_sub(bx, by, bw, bh, blue_is_right),
                                    _daedo_digit_sub(x1 + cand_rx, by, bw, bh, not blue_is_right),
                                )

            for rx, ry, rw, rh, rf in reds:
                lx, ly = rx - x1, ry - y1
                for gap_mult in (0.0, 0.06, 0.45, 0.55):
                    gap = int(rw * gap_mult)
                    for cand_bx, blue_is_right in ((lx + rw + gap, True), (lx - gap - rw, False)):
                        bf = _check_daedo_mirror(cand_bx, ly, rw, rh, mask_blue, blue_is_right)
                        if bf is not None:
                            sc = (bf + rf) * (2 * rw * rh) * (1.15 if gap_mult <= 0.08 else 1.0)
                            if sc > best_sc:
                                best_sc = sc
                                best = (
                                    _daedo_digit_sub(x1 + cand_bx, ry, rw, rh, blue_is_right),
                                    _daedo_digit_sub(rx, ry, rw, rh, not blue_is_right),
                                )

        if best is not None:
            return best
    return None


def _locate_teksport_bottom_scoreboard(
    frame: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Detecta marcadores inferiores centrados estilo Teksport (Liga Nacional de Taekwondo Chile):
    dos casillas cuadradas redondeadas (azul izq / rojo der) con dígitos blancos grandes sobre
    el tatami azul/rojo, donde el color de la casilla suele fusionarse con el tatami de fondo.
    Localiza primero los dígitos blancos nítidos y valida el halo azul/rojo alrededor de cada dígito.
    """
    h_img, w_img = frame.shape[:2]
    y1 = int(h_img * 0.66)
    y2 = int(h_img * 0.94)
    if y2 - y1 < 40 or w_img < 320:
        return None

    band = frame[y1:y2, :]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 1] <= 65) & (hsv[:, :, 2] >= 205)).astype(np.uint8) * 255
    mask_blue = cv2.inRange(hsv, np.array([85, 85, 90]), np.array([135, 255, 255]))
    mask_red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0, 90, 90]), np.array([12, 255, 255])),
        cv2.inRange(hsv, np.array([165, 90, 90]), np.array([179, 255, 255])),
    )

    cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_dh = max(18, int(h_img * 0.035))
    max_dh = int(h_img * 0.11)
    max_dw = int(w_img * 0.07)

    raw_blobs: List[Tuple[int, int, int, int]] = []
    for cnt in cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if not (min_dh <= bh <= max_dh and 5 <= bw <= max_dw):
            continue
        asp = bw / float(max(1, bh))
        if not (0.14 <= asp <= 1.15):
            continue
        raw_blobs.append((bx, by, bw, bh))

    if len(raw_blobs) < 2:
        return None

    # Agrupar pares de dígitos adyacentes (ej. "15", "23") en un solo bloque de puntaje
    raw_blobs.sort(key=lambda b: b[0])
    clusters: List[Tuple[int, int, int, int]] = []
    for bx, by, bw, bh in raw_blobs:
        merged = False
        for idx, (cx1, cy1, cw, ch) in enumerate(clusters):
            same_row = abs((by + bh * 0.5) - (cy1 + ch * 0.5)) <= max(bh, ch) * 0.35
            same_h = 0.70 <= (bh / float(max(1, ch))) <= 1.42
            gap_x = bx - (cx1 + cw)
            if same_row and same_h and -4 <= gap_x <= max(bh, ch) * 0.45:
                nx1 = min(cx1, bx)
                ny1 = min(cy1, by)
                nx2 = max(cx1 + cw, bx + bw)
                ny2 = max(cy1 + ch, by + bh)
                if (nx2 - nx1) <= int(w_img * 0.095):
                    clusters[idx] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
                    merged = True
                    break
        if not merged:
            clusters.append((bx, by, bw, bh))

    blue_cands: List[Tuple[float, float, int, int, float]] = []
    red_cands: List[Tuple[float, float, int, int, float]] = []
    bh_band, bw_band = hsv.shape[:2]

    for cx, cy, cw, ch in clusters:
        mid_x = cx + cw * 0.5
        mid_y = cy + ch * 0.5
        box_w = int(max(ch * 1.78, cw + ch * 0.75))
        box_h = int(ch * 1.62)
        rx1 = max(0, int(round(mid_x - box_w * 0.5)))
        ry1 = max(0, int(round(mid_y - box_h * 0.5)))
        rx2 = min(bw_band, rx1 + box_w)
        ry2 = min(bh_band, ry1 + box_h)
        if (rx2 - rx1) < int(box_w * 0.8) or (ry2 - ry1) < int(box_h * 0.8):
            continue

        bg_nonwhite = (white_mask[ry1:ry2, rx1:rx2] == 0)
        bg_count = int(np.count_nonzero(bg_nonwhite))
        if bg_count < 40:
            continue
        b_ratio = float(np.count_nonzero((mask_blue[ry1:ry2, rx1:rx2] > 0) & bg_nonwhite)) / float(bg_count)
        r_ratio = float(np.count_nonzero((mask_red[ry1:ry2, rx1:rx2] > 0) & bg_nonwhite)) / float(bg_count)

        if b_ratio >= 0.55 and b_ratio >= r_ratio * 2.0:
            blue_cands.append((mid_x, mid_y + y1, box_w, box_h, b_ratio))
        elif r_ratio >= 0.55 and r_ratio >= b_ratio * 2.0:
            red_cands.append((mid_x, mid_y + y1, box_w, box_h, r_ratio))

    best_pair: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
    best_score = -1.0
    for bcx, bcy, bbw, bbh, bf in blue_cands:
        for rcx, rcy, rbw, rbh, rf in red_cands:
            if abs(bcy - rcy) > h_img * 0.025:
                continue
            if not (0.72 <= (bbh / float(max(1, rbh))) <= 1.38):
                continue
            span = abs(rcx - bcx)
            if not (w_img * 0.14 <= span <= w_img * 0.45):
                continue
            pair_mid_x = 0.5 * (bcx + rcx)
            if not (w_img * 0.35 <= pair_mid_x <= w_img * 0.65):
                continue

            # Caja uniforme para ambos lados centrada en cada dígito (permite crecer de 1 a 2 dígitos sin recortarse)
            uni_w = max(bbw, rbw, int(max(bbh, rbh) * 1.10))
            uni_h = max(bbh, rbh)
            bx_out = max(0, min(w_img - uni_w, int(round(bcx - uni_w * 0.5))))
            by_out = max(0, min(h_img - uni_h, int(round(bcy - uni_h * 0.5))))
            rx_out = max(0, min(w_img - uni_w, int(round(rcx - uni_w * 0.5))))
            ry_out = max(0, min(h_img - uni_h, int(round(rcy - uni_h * 0.5))))

            center_bonus = 1.0 - min(0.5, abs(pair_mid_x - w_img * 0.5) / float(w_img))
            sc = (bf + rf) * uni_h * center_bonus
            if sc > best_score:
                best_score = sc
                best_pair = ((bx_out, by_out, uni_w, uni_h), (rx_out, ry_out, uni_w, uni_h))

    return best_pair


def locate_scoreboard_boxes(
    frame: np.ndarray,
    profile: str = "AUTO",
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """
    Localiza automáticamente las casillas de puntaje azul (CHUNG) y roja (HONG)
    según el perfil de transmisión:
      - AUTO: soporta WT vertical arriba-izq y overlays horizontales (torneos chilenos/OBS/Teksport).
      - WT_VERTICAL: prioriza apilado vertical azul arriba / rojo abajo (World Taekwondo).
      - HORIZONTAL_CHILE: prioriza marcadores horizontales lado a lado (arriba o abajo).
      - POSE_ONLY: omite OCR del marcador.
    """
    prof = (profile or "AUTO").strip().upper()
    if prof == "POSE_ONLY":
        return None

    h_img, w_img = frame.shape[:2]
    if h_img < 120 or w_img < 200:
        return None

    # Prioridad 1: paneles grandes Daedo / FECHITA y marcador inferior Teksport Chile
    if prof in ("AUTO", "HORIZONTAL_CHILE"):
        daedo_pair = _locate_daedo_large_panels(frame)
        if daedo_pair is not None:
            return daedo_pair
        teksport_pair = _locate_teksport_bottom_scoreboard(frame)
        if teksport_pair is not None:
            return teksport_pair

    if prof == "HORIZONTAL_CHILE":
        search_bands = [
            (0, int(h_img * 0.34), 0, w_img),
            (int(h_img * 0.72), h_img, 0, w_img),
        ]
    else:
        search_bands = [
            (0, int(h_img * 0.36), 0, int(w_img * 0.65)),
            (0, int(h_img * 0.36), 0, w_img),
            (int(h_img * 0.72), h_img, 0, w_img),
        ]

    for y1, y2, x1, x2 in search_bands:
        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        # Azul/cian saturado de marcador WT (CHUNG)
        mask_blue = cv2.inRange(hsv, np.array([85, 95, 90]), np.array([135, 255, 255]))
        # Rojo saturado de marcador WT / OBS y variante rojo carmesí puro (separa Teksport H=175..179 del tatami naranja H=3..10)
        mask_red1 = cv2.inRange(hsv, np.array([0, 100, 90]), np.array([12, 255, 255]))
        mask_red2 = cv2.inRange(hsv, np.array([166, 100, 90]), np.array([179, 255, 255]))
        mask_red = cv2.bitwise_or(mask_red1, mask_red2)
        mask_red_crimson = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([168, 100, 90]), np.array([179, 255, 255])),
            cv2.inRange(hsv, np.array([0, 100, 90]), np.array([1, 255, 255])),
        )

        is_bottom_band = y1 >= int(h_img * 0.65)
        blue_boxes = _find_color_digit_boxes(
            hsv, mask_blue, w_img, h_img, y_offset=y1, x_offset=x1, allow_square=is_bottom_band
        )
        red_boxes = _find_color_digit_boxes(
            hsv, mask_red, w_img, h_img, y_offset=y1, x_offset=x1, allow_square=is_bottom_band
        )
        if is_bottom_band:
            for rb_c in _find_color_digit_boxes(
                hsv, mask_red_crimson, w_img, h_img, y_offset=y1, x_offset=x1, allow_square=True
            ):
                if not any(abs(rb_c[0] - rb[0]) <= 8 and abs(rb_c[1] - rb[1]) <= 8 for rb in red_boxes):
                    red_boxes.append(rb_c)

        best_pair: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
        best_score = -1.0

        for bx, by, bw, bh, bfill in blue_boxes:
            bcx = bx + bw * 0.5
            bcy = by + bh * 0.5
            b_area = bw * bh
            for rx, ry, rw, rh, rfill in red_boxes:
                rcx = rx + rw * 0.5
                rcy = ry + rh * 0.5
                r_area = rw * rh
                area_ratio = b_area / float(max(1, r_area))
                if not (0.45 <= area_ratio <= 2.2):
                    continue

                # Caso A: apilados verticalmente (CHUNG arriba, HONG abajo — estándar WT Grand Prix)
                dx = abs(bcx - rcx)
                dy = rcy - bcy
                vert_ok = dx <= (0.05 * w_img) and (0.55 * bh) <= dy <= (2.4 * bh)

                # Caso B: alineados horizontalmente (misma fila con reloj/separador en medio — OBS / torneos Chile / Teksport).
                # Exigir separación >= 1.35 * bw para rechazar banners post-combate ("WINNER 2 - 0") con cajas pegadas.
                max_h_span = 9.0 if (prof == "HORIZONTAL_CHILE" or is_bottom_band) else 5.5
                horiz_ok = (
                    abs(bcy - rcy) <= (0.05 * h_img)
                    and (1.35 * bw) <= abs(rcx - bcx) <= (max_h_span * bw)
                )

                if prof == "WT_VERTICAL" and not vert_ok:
                    continue
                if prof == "HORIZONTAL_CHILE" and not horiz_ok:
                    continue
                if not (vert_ok or horiz_ok):
                    continue
                # En la franja inferior exigir solidez razonable para no confundir carteles de pista (permite esquinas redondeadas Teksport)
                if y1 >= int(h_img * 0.65) and (bfill < 0.52 or rfill < 0.52):
                    continue

                top_left_bonus = 1.25 if (bcx < 0.45 * w_img and bcy < 0.30 * h_img) else 1.0
                pair_score = (bfill + rfill) * (b_area + r_area) * top_left_bonus
                if pair_score > best_score:
                    best_score = pair_score
                    best_pair = ((bx, by, bw, bh), (rx, ry, rw, rh))

        # Respaldo espejo: si una casilla (ej. azul) se fusionó con un fondo del mismo color,
        # proyectamos la casilla compañera exactamente arriba/abajo y medimos relleno + dígito blanco.
        if best_pair is None:
            reg_h, reg_w = hsv.shape[:2]

            def _check_mirror(
                mx: int, my: int, mw: int, mh: int, color_mask: np.ndarray
            ) -> Optional[float]:
                if mx < 0 or my < 0 or (mx + mw) > reg_w or (my + mh) > reg_h:
                    return None
                c_fill = float(np.count_nonzero(color_mask[my : my + mh, mx : mx + mw])) / float(
                    max(1, mw * mh)
                )
                if c_fill < 0.45:
                    return None
                px1 = mx + max(1, int(mw * 0.12))
                px2 = max(px1 + 1, mx + int(mw * 0.88))
                py1 = my + max(1, int(mh * 0.10))
                py2 = max(py1 + 1, my + int(mh * 0.90))
                inner = hsv[py1:py2, px1:px2]
                if inner.size == 0:
                    return None
                w_ratio = float(
                    np.count_nonzero((inner[:, :, 1] <= 105) & (inner[:, :, 2] >= 155))
                ) / float(inner.shape[0] * inner.shape[1])
                if not (0.015 <= w_ratio <= 0.55):
                    return None
                return c_fill

            for rx, ry, rw, rh, rfill in red_boxes:
                lx, ly = rx - x1, ry - y1
                for gap in (1, 3, 5):
                    by_local = ly - rh - gap
                    bfill = _check_mirror(lx, by_local, rw, rh, mask_blue)
                    if bfill is not None:
                        top_left_bonus = 1.25 if (rx < 0.45 * w_img and ry < 0.30 * h_img) else 1.0
                        pair_score = (bfill + rfill) * (2 * rw * rh) * top_left_bonus
                        if pair_score > best_score:
                            best_score = pair_score
                            best_pair = ((rx, y1 + by_local, rw, rh), (rx, ry, rw, rh))

            for bx, by, bw, bh, bfill in blue_boxes:
                lx, ly = bx - x1, by - y1
                for gap in (1, 3, 5):
                    ry_local = ly + bh + gap
                    rfill = _check_mirror(lx, ry_local, bw, bh, mask_red)
                    if rfill is not None:
                        top_left_bonus = 1.25 if (bx < 0.45 * w_img and by < 0.30 * h_img) else 1.0
                        pair_score = (bfill + rfill) * (2 * bw * bh) * top_left_bonus
                        if pair_score > best_score:
                            best_score = pair_score
                            best_pair = ((bx, by, bw, bh), (bx, y1 + ry_local, bw, bh))
                # Respaldo espejo horizontal solo en la franja inferior (marcadores Teksport/OBS sobre tatami rojo)
                if is_bottom_band and prof != "WT_VERTICAL":
                    step_x = max(6, bw // 4)
                    min_dx = int(bw * 1.6)
                    max_dx = int(bw * 8.5)
                    for sign in (1, -1):
                        for dx_try in range(min_dx, max_dx + 1, step_x):
                            cand_rx = lx + sign * dx_try
                            rfill = _check_mirror(cand_rx, ly, bw, bh, mask_red_crimson)
                            if rfill is not None and rfill >= 0.55:
                                pair_score = (bfill + rfill) * (2 * bw * bh) * 0.95
                                if pair_score > best_score:
                                    best_score = pair_score
                                    best_pair = ((bx, by, bw, bh), (x1 + cand_rx, by, bw, bh))

        if best_pair is not None:
            return best_pair

    return None


_TESS_LOCAL = threading.local()
_TESS_LOGGED = False
_HAS_TESSERACT_BIN: Optional[bool] = None


def _has_tesseract_binary() -> bool:
    global _HAS_TESSERACT_BIN
    if _HAS_TESSERACT_BIN is None:
        _HAS_TESSERACT_BIN = shutil.which("tesseract") is not None
    return _HAS_TESSERACT_BIN


def _find_tessdata_dir() -> Optional[str]:
    """Localiza el directorio tessdata con eng.traineddata (Debian/Ubuntu/Modal/macOS/Windows)."""
    candidates = [
        os.environ.get("TESSDATA_PREFIX", "").strip(),
        "/usr/share/tesseract-ocr/5/tessdata",
        "/usr/share/tesseract-ocr/4.00/tessdata",
        "/usr/share/tessdata",
        "/usr/local/share/tessdata",
    ]
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "eng.traineddata")):
            return cand
    return None


def _get_inmemory_tess_api(whitelist: str = "0123456789"):
    """Devuelve una instancia persistente de tesserocr (C++ en memoria, sin fork de procesos)."""
    global _TESS_LOGGED
    if tesserocr is None or PilImage is None:
        return None
    apis = getattr(_TESS_LOCAL, "apis", None)
    if apis is None:
        apis = {}
        _TESS_LOCAL.apis = apis
    api = apis.get(whitelist)
    if api is None:
        try:
            tessdata_dir = _find_tessdata_dir()
            kwargs = {"psm": tesserocr.PSM.SINGLE_WORD, "oem": tesserocr.OEM.LSTM_ONLY}
            if tessdata_dir:
                kwargs["path"] = tessdata_dir
            api = tesserocr.PyTessBaseAPI(**kwargs)
            api.SetVariable("tessedit_char_whitelist", whitelist)
            apis[whitelist] = api
            if not _TESS_LOGGED:
                _TESS_LOGGED = True
                print(
                    f"[OCR] tesserocr C++ en memoria activo (tessdata={tessdata_dir or 'default'})",
                    flush=True,
                )
        except Exception as exc:
            if not _TESS_LOGGED:
                _TESS_LOGGED = True
                print(
                    f"[OCR] Aviso: tesserocr no pudo inicializarse ({exc}); usando pytesseract.",
                    flush=True,
                )
            return None
    return api


def _ocr_digits_single_image(padded_gray: np.ndarray, whitelist: str = "0123456789") -> Optional[str]:
    """Ejecuta OCR de dígitos priorizando tesserocr en memoria (~3-8 ms) con respaldo a pytesseract."""
    api = _get_inmemory_tess_api(whitelist)
    if api is not None and PilImage is not None:
        try:
            pil_img = PilImage.fromarray(padded_gray)
            for psm in (tesserocr.PSM.SINGLE_WORD, tesserocr.PSM.SINGLE_LINE, tesserocr.PSM.SINGLE_CHAR):
                api.SetPageSegMode(psm)
                api.SetImage(pil_img)
                raw = (api.GetUTF8Text() or "").strip()
                cleaned = re.sub(rf"[^{re.escape(whitelist)}]", "", raw)
                if cleaned:
                    return cleaned
            return None
        except Exception:
            pass

    if pytesseract is not None:
        for psm in (8, 7, 10):
            cfg = f"--oem 1 --psm {psm} -c tessedit_char_whitelist={whitelist}"
            try:
                raw = pytesseract.image_to_string(padded_gray, config=cfg).strip()
            except Exception:
                return None
            cleaned = re.sub(rf"[^{re.escape(whitelist)}]", "", raw)
            if cleaned:
                return cleaned
    return None


def _prepare_white_digit_image(white_mask: np.ndarray, scale: float) -> np.ndarray:
    up = cv2.resize(white_mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    _, thresh = cv2.threshold(up, 127, 255, cv2.THRESH_BINARY)
    inv = 255 - thresh
    return cv2.copyMakeBorder(inv, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=255)


def read_score_digit(roi_bgr: np.ndarray, expected_val: Optional[int] = None) -> Optional[int]:
    """
    Lee el número entero (0..60) de una casilla de marcador (texto blanco o amarillo sobre azul/rojo)
    priorizando tesserocr C++ en memoria (Modal/Linux) con respaldo a ScoreDigitCNN en PyTorch
    (<0.4 ms en Windows sin Tesseract) y pytesseract.
    """
    has_digit_cnn = digit_ocr is not None and digit_ocr.get_digit_reader() is not None
    if (
        (tesserocr is None and pytesseract is None and not has_digit_cnn)
        or roi_bgr is None
        or roi_bgr.size == 0
    ):
        return None

    h, w = roi_bgr.shape[:2]
    if h < 8 or w < 8:
        return None

    # Recortar apenas el borde exterior (5%) para no cortar puntajes de 2 dígitos (ej. 13, 18, 24)
    mx = max(1, int(w * 0.05))
    my = max(1, int(h * 0.06))
    crop = roi_bgr[my : max(my + 1, h - my), mx : max(mx + 1, w - mx)]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white_mask = _extract_scoreboard_fg_mask(hsv)
    if digit_ocr is not None and hasattr(digit_ocr, "clean_digit_mask"):
        white_mask = digit_ocr.clean_digit_mask(white_mask)
    if int(np.count_nonzero(white_mask)) < 8:
        return None

    # Si no hay tesserocr ni binario tesseract instalado (ej. macOS/Windows), usar ScoreDigitCNN directo (<0.4 ms)
    has_tess = tesserocr is not None or (pytesseract is not None and _has_tesseract_binary())
    if not has_tess and has_digit_cnn:
        reader = digit_ocr.get_digit_reader()
        return reader.read_mask(white_mask) if reader is not None else None

    def _read_at(scale: float) -> Optional[int]:
        padded = _prepare_white_digit_image(white_mask, scale)
        digits = _ocr_digits_single_image(padded, whitelist="0123456789")
        if digits:
            val = int(digits)
            if 0 <= val <= 60:
                return val
        return None

    # Ruta rápida: 1 sola llamada a escala 3.0x si confirma el puntaje esperado
    v0 = _read_at(3.0)
    if expected_val is not None and v0 == expected_val:
        return v0

    # Votación multi-escala (3.0x, 2.5x, 3.5x) cuando cambia el puntaje o la lectura inicial falla
    v1 = _read_at(2.5)
    if v0 is not None and v1 == v0:
        return v0
    v2 = _read_at(3.5)
    if v0 is not None and v2 == v0:
        return v0
    if v1 is not None and v2 == v1:
        return v1
    chosen = v0 if v0 is not None else (v2 if v2 is not None else v1)
    if chosen is not None:
        return chosen
    if has_digit_cnn:
        reader = digit_ocr.get_digit_reader()
        return reader.read_mask(white_mask) if reader is not None else None
    return None


def read_gamjeom_counts(
    frame: np.ndarray,
    blue_box: Optional[Tuple[int, int, int, int]] = None,
    red_box: Optional[Tuple[int, int, int, int]] = None,
) -> Tuple[Optional[int], Optional[int]]:
    """
    Lee los contadores de penalizaciones (Gam-jeom 0..5) tanto en:
      1) Marcador Daedo Chile / horizontal grande (GAM-JEOM rojo y azul bajo el marcador arriba-derecha),
         compatible con tesserocr (Modal/Linux) y ScoreDigitCNN (Windows sin Tesseract).
      2) Marcador World Taekwondo broadcast ('Gam-Jeom X/5' en las esquinas inferiores).
    Retorna (chung_gamjeom, hong_gamjeom).
    """
    if frame is None or frame.size == 0:
        return None, None
    h_img, w_img = frame.shape[:2]
    if h_img < 200 or w_img < 320:
        return None, None

    # 1) Rama Daedo Chile / paneles horizontales grandes (bw, rw >= 40 y separados horizontalmente)
    if blue_box is not None and red_box is not None:
        bx, by, bw, bh = blue_box
        rx, ry, rw, rh = red_box
        if (
            bw >= 40
            and rw >= 40
            and abs(bx - rx) >= 50
            and abs(by - ry) <= max(bw, rw) * 0.5
        ):
            gj_y1 = min(h_img - 1, max(0, by + int(bw * 1.32)))
            gj_y2 = min(h_img, by + int(bw * 1.66))
            if gj_y2 > gj_y1 + 8:
                if bx > rx:
                    # Estándar Daedo Chile: HONG (rojo) a la izquierda, CHUNG (azul) a la derecha
                    red_x1 = max(0, rx - int(rw * 0.40))
                    red_x2 = max(red_x1 + 1, rx - int(rw * 0.02))
                    blue_x1 = min(w_img - 1, bx + int(bw * 1.00))
                    blue_x2 = min(w_img, bx + int(bw * 1.44))
                else:
                    # Espejo: CHUNG (azul) a la izquierda, HONG (rojo) a la derecha
                    blue_x1 = max(0, bx - int(bw * 0.40))
                    blue_x2 = max(blue_x1 + 1, bx - int(bw * 0.02))
                    red_x1 = min(w_img - 1, rx + int(rw * 1.00))
                    red_x2 = min(w_img, rx + int(rw * 1.44))

                chung_roi = frame[gj_y1:gj_y2, blue_x1:blue_x2]
                hong_roi = frame[gj_y1:gj_y2, red_x1:red_x2]
                raw_c = read_score_digit(chung_roi) if chung_roi.size > 0 else None
                raw_h = read_score_digit(hong_roi) if hong_roi.size > 0 else None
                chung_gj = raw_c if (raw_c is not None and 0 <= raw_c <= 5) else None
                hong_gj = raw_h if (raw_h is not None and 0 <= raw_h <= 5) else None
                if chung_gj is not None or hong_gj is not None:
                    return chung_gj, hong_gj

    # 2) Rama World Taekwondo ('Gam-Jeom X/5' en esquinas inferiores)
    if tesserocr is None and pytesseract is None:
        return None, None

    def _parse_corner(y1: int, y2: int, x1: int, x2: int) -> Optional[int]:
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = ((hsv[:, :, 1] <= 90) & (hsv[:, :, 2] >= 175)).astype(np.uint8) * 255
        if int(np.count_nonzero(white_mask)) < 15:
            return None
        padded = _prepare_white_digit_image(white_mask, 2.5)
        raw = _ocr_digits_single_image(padded, whitelist="012345/")
        if not raw:
            return None
        m = re.search(r"([0-5])\s*/\s*5", raw)
        if m:
            return int(m.group(1))
        return None

    y1, y2 = int(h_img * 0.86), int(h_img * 0.98)
    chung_gj = _parse_corner(y1, y2, int(w_img * 0.08), int(w_img * 0.24))
    hong_gj = _parse_corner(y1, y2, int(w_img * 0.78), int(w_img * 0.96))
    return chung_gj, hong_gj


class ScoreboardEventEngine:
    """
    Máquina de estados del marcador oficial: requiere lecturas estables consecutivas,
    mantiene un techo por round (high_water_mark) para evitar duplicados por parpadeos OCR,
    alinea el timestamp al impacto real visto por YOLO-pose y rastrea Gam-jeom (0..5)
    para distinguir todas las formas oficiales de sumar puntos (faltas, puños, patadas, combos).
    """

    def __init__(self, stable_frames: int = 3, emit_sync_events: bool = False):
        self.stable_frames = max(2, int(stable_frames))
        self.emit_sync_events = bool(emit_sync_events)
        self.confirmed_score: Optional[Tuple[int, int]] = None
        self.high_water_score: Optional[Tuple[int, int]] = None
        self._candidate_score: Optional[Tuple[int, int]] = None
        self._candidate_count: int = 0
        self._candidate_first_ts: float = 0.0
        self.last_sync_reset_ts: float = -1.0
        self._pose_history: Deque[Tuple[float, str, str]] = deque(maxlen=24)
        self._gamjeom_counts: Dict[str, int] = {}
        self._gamjeom_high_water: Dict[str, int] = {}
        self._gamjeom_increase_ts: Dict[str, float] = {}
        self._gamjeom_last_delta: Dict[str, int] = {}
        self._last_event_gamjeom: Dict[str, Tuple[float, int, Optional[int]]] = {}
        self._zero_streak_c: int = 0
        self._zero_streak_h: int = 0
        self._downward_streak: int = 0
        self._last_kick_info: Dict[str, Tuple[float, int, bool]] = {}

    def reset(self) -> None:
        self.confirmed_score = None
        self.high_water_score = None
        self._candidate_score = None
        self._candidate_count = 0
        self._candidate_first_ts = 0.0
        self._pose_history.clear()
        self._gamjeom_counts.clear()
        self._gamjeom_high_water.clear()
        self._gamjeom_increase_ts.clear()
        self._gamjeom_last_delta.clear()
        self._last_event_gamjeom.clear()
        self._zero_streak_c = 0
        self._zero_streak_h = 0
        self._downward_streak = 0
        self._last_kick_info.clear()

    def record_classified_kick(
        self, competitor: str, video_ts: float, delta: int, had_spin: bool
    ) -> None:
        """Guarda la última patada puntuada para detectar bono técnico +2 dividido en Daedo."""
        self._last_kick_info[competitor] = (float(video_ts), int(delta), bool(had_spin))

    def is_recent_spin_bonus_candidate(
        self, competitor: str, video_ts: float, delta: int, has_new_kick: bool
    ) -> bool:
        """
        Detecta cuando Daedo/WT suma un giro en 2 pasos:
        - Giro al peto (+4): +2 base y 0.25..2.8s después +2 bono por giro
        - Giro a la cabeza (+6): +3 base y 0.25..2.8s después +3 bono por giro
        """
        if delta not in (2, 3):
            return False
        prev = self._last_kick_info.get(competitor)
        if prev is None:
            return False
        prev_ts, prev_delta, prev_spin = prev
        dt = float(video_ts) - prev_ts
        if not (0.25 <= dt <= 2.8):
            return False
        if prev_delta == delta and (prev_spin or not has_new_kick):
            return True
        return False

    def record_pose_context(self, competitor: str, technique_name: str, video_ts: float) -> None:
        """Guarda las acciones recientes de YOLOv8-pose para alinear el timestamp al impacto real."""
        self._pose_history.append((float(video_ts), competitor, technique_name))

    def record_gamjeom(
        self,
        chung_gj: Optional[int],
        hong_gj: Optional[int],
        video_ts: float,
    ) -> None:
        """
        Registra incrementos de Gam-jeom (0..5) usando techo por round (high-water) para evitar
        re-disparos por parpadeos OCR y detectar +1 o +2 faltas simultáneas.
        """
        for label, val in (("CHUNG", chung_gj), ("HONG", hong_gj)):
            if val is None or not (0 <= val <= 5):
                continue
            hw = self._gamjeom_high_water.get(label)
            if hw is None:
                self._gamjeom_high_water[label] = val
                self._gamjeom_counts[label] = val
                continue
            diff = val - hw
            if 1 <= diff <= 2:
                prev_ts = self._gamjeom_increase_ts.get(label, -999.0)
                if 0.0 <= (float(video_ts) - prev_ts) <= 2.0:
                    self._gamjeom_last_delta[label] = min(2, self._gamjeom_last_delta.get(label, 0) + diff)
                else:
                    self._gamjeom_last_delta[label] = diff
                self._gamjeom_increase_ts[label] = float(video_ts)
                self._gamjeom_high_water[label] = val
                self._gamjeom_counts[label] = val

    def get_event_gamjeom(self, competitor: str, video_ts: float) -> Tuple[int, Optional[int]]:
        """
        Devuelve (gamjeom_delta_consumido, total_faltas_rival) asociado al último evento emitido
        para `competitor` cerca de `video_ts`.
        """
        opponent = "HONG" if competitor == "CHUNG" else "CHUNG"
        entry = self._last_event_gamjeom.get(competitor)
        if entry is not None and abs(float(video_ts) - entry[0]) <= 1.5:
            return entry[1], entry[2]
        return 0, self._gamjeom_high_water.get(opponent)

    def update(
        self,
        chung_score: int,
        hong_score: int,
        video_ts: float,
    ) -> List[Dict[str, object]]:
        current = (int(chung_score), int(hong_score))
        if current == self._candidate_score:
            self._candidate_count += 1
        else:
            self._candidate_score = current
            self._candidate_count = 1
            self._candidate_first_ts = float(video_ts)

        if self.confirmed_score is None or self.high_water_score is None:
            if self._candidate_count < self.stable_frames:
                return []
            self.confirmed_score = current
            self.high_water_score = current
            return []

        hw_c, hw_h = self.high_water_score
        new_c, new_h = current

        is_round_reset = new_c == 0 and new_h == 0 and (hw_c > 0 or hw_h > 0)
        # Saltos grandes (+4/+5) requieren 2 lecturas estables extra para filtrar transiciones gráficas;
        # un reinicio de round a (0, 0) exige permanencia sostenida (~2s) para no resetear por parpadeos OCR.
        if is_round_reset:
            required_frames = max(self.stable_frames + 12, 14)
        else:
            required_frames = self.stable_frames + (
                2 if (4 <= (new_c - hw_c) <= 5 or 4 <= (new_h - hw_h) <= 5) else 0
            )
        if self._candidate_count < required_frames:
            return []

        # Auto-recuperación por competidor si permanece en 0 de forma sostenida (20 lecturas = ~3.5s)
        self._zero_streak_c = (self._zero_streak_c + 1) if (new_c == 0 and hw_c > 0) else 0
        self._zero_streak_h = (self._zero_streak_h + 1) if (new_h == 0 and hw_h > 0) else 0
        if self._zero_streak_c >= 20:
            hw_c = 0
            self._zero_streak_c = 0
            self.high_water_score = (0, hw_h)
            self.confirmed_score = (0, self.confirmed_score[1])
        if self._zero_streak_h >= 20:
            hw_h = 0
            self._zero_streak_h = 0
            self.high_water_score = (hw_c, 0)
            self.confirmed_score = (self.confirmed_score[0], 0)

        if current == self.confirmed_score:
            return []

        # Reinicio limpio de round: ambos marcadores vuelven sostenidamente a (0, 0)
        if is_round_reset:
            reset_ts = round(float(self._candidate_first_ts), 2)
            self.confirmed_score = (0, 0)
            self.high_water_score = (0, 0)
            self._zero_streak_c = 0
            self._zero_streak_h = 0
            self._downward_streak = 0
            self._gamjeom_counts.clear()
            self._gamjeom_high_water.clear()
            self._gamjeom_increase_ts.clear()
            self._gamjeom_last_delta.clear()
            self._last_event_gamjeom.clear()
            self.last_sync_reset_ts = reset_ts
            if self.emit_sync_events:
                return [
                    {
                        "timestampVideo": reset_ts,
                        "competidor": "CHUNG",
                        "tecnica": "Inicio de nuevo round",
                        "puntos": 0,
                        "explicacion": "Marcador oficial reiniciado a 0 - 0 para el nuevo round.",
                        "marcadorChung": 0,
                        "marcadorHong": 0,
                    }
                ]
            return []

        # Corrección sostenida a la baja (ej. anulación por Video Replay / mesa durante >= 14 lecturas ~2.5s)
        if (new_c < hw_c or new_h < hw_h) and (new_c <= hw_c and new_h <= hw_h):
            self._downward_streak += 1
            if self._downward_streak >= 14:
                self._downward_streak = 0
                self.high_water_score = (new_c, new_h)
                self.confirmed_score = (new_c, new_h)
                if self.emit_sync_events:
                    adjusted_side = "CHUNG" if new_c < hw_c else "HONG"
                    return [
                        {
                            "timestampVideo": round(float(video_ts), 2),
                            "competidor": adjusted_side,
                            "tecnica": "Ajuste oficial del marcador",
                            "puntos": 0,
                            "explicacion": (
                                f"Corrección oficial del marcador (mesa / Video Replay): "
                                f"CHUNG {new_c} - {new_h} HONG."
                            ),
                            "marcadorChung": int(new_c),
                            "marcadorHong": int(new_h),
                        }
                    ]
            return []
        self._downward_streak = 0

        # Ignorar saltos imposibles de OCR (ej. 15 -> 41 por dígito mal leído)
        # Reglamento WT 2025-2026 admite hasta +6 pts en una sola acción (giro a la cabeza)
        max_delta = wt_rules.MAX_SINGLE_ACTION_DELTA if wt_rules is not None else 6
        if (new_c - hw_c) > max_delta or (new_h - hw_h) > max_delta:
            return []

        self.confirmed_score = current
        events: List[Dict[str, object]] = []
        next_hw_c, next_hw_h = hw_c, hw_h

        if 1 <= (new_c - hw_c) <= max_delta:
            delta_c = new_c - hw_c
            next_hw_c = new_c
            opp_h = int(max(hw_h, new_h if (new_h - hw_h) <= max_delta else hw_h))
            ev_c = self._build_score_event("CHUNG", delta_c, new_c, video_ts, opponent_total=opp_h)
            ev_c["marcadorChung"] = int(next_hw_c)
            ev_c["marcadorHong"] = opp_h
            events.append(ev_c)

        if 1 <= (new_h - hw_h) <= max_delta:
            delta_h = new_h - hw_h
            next_hw_h = new_h
            ev_h = self._build_score_event("HONG", delta_h, new_h, video_ts, opponent_total=int(next_hw_c))
            ev_h["marcadorChung"] = int(next_hw_c)
            ev_h["marcadorHong"] = int(next_hw_h)
            events.append(ev_h)

        self.high_water_score = (next_hw_c, next_hw_h)
        return events

    def _find_recent_pose(
        self, competitor: str, video_ts: float, max_age: float = 2.8
    ) -> Optional[Tuple[float, str]]:
        for pose_ts, comp, tech_name in reversed(self._pose_history):
            if comp == competitor and 0.0 <= (video_ts - pose_ts) <= max_age:
                return pose_ts, tech_name
        return None

    def _build_score_event(
        self,
        competitor: str,
        delta: int,
        new_total: int,
        video_ts: float,
        opponent_total: int = 0,
    ) -> Dict[str, object]:
        opponent = "HONG" if competitor == "CHUNG" else "CHUNG"
        event_ts = float(video_ts)
        gap_note = (
            wt_rules.build_point_gap_note(competitor, new_total, opponent_total)
            if wt_rules is not None
            else ""
        )

        opp_gj_ts = self._gamjeom_increase_ts.get(opponent, -999.0)
        gj_delta = 0
        gj_total = self._gamjeom_high_water.get(opponent)
        if 0.0 <= (video_ts - opp_gj_ts) <= 4.0:
            gj_delta = max(1, int(self._gamjeom_last_delta.get(opponent, 1)))
            # Consumir el incremento de falta para no atribuirlo dos veces a una patada posterior
            self._gamjeom_increase_ts[opponent] = -999.0
            self._gamjeom_last_delta[opponent] = 0
        self._last_event_gamjeom[competitor] = (float(video_ts), gj_delta, gj_total)

        if delta == 1 and gj_delta >= 1:
            alert = (
                wt_rules.build_gamjeom_alert(competitor, opponent, gj_total)
                if wt_rules is not None
                else ""
            )
            tecnica = "Falta"
            puntos = 1
            explicacion = f"Falta de {opponent}: suma +1 punto para {competitor}.{alert}{gap_note}"
            return {
                "timestampVideo": round(event_ts, 2),
                "competidor": competitor,
                "tecnica": tecnica,
                "puntos": puntos,
                "explicacion": explicacion,
            }

        meta = SCORE_DELTA_TECHNIQUES.get(delta)
        if meta is not None:
            tecnica = str(meta["tecnica"])
            puntos = int(meta["puntos"])
            explicacion = str(meta["explicacion"])
        else:
            tecnica = "Combinación"
            puntos = int(delta)
            explicacion = f"Secuencia rápida de impactos válidos (+{delta} pts)."

        pose_ctx = self._find_recent_pose(competitor, video_ts, max_age=2.8)
        if pose_ctx is not None:
            pose_ts, pose_tech = pose_ctx
            # Alinear timestamp al instante real del impacto detectado por pose (evita ~1s de retardo del gráfico TV)
            if delta >= 2:
                event_ts = pose_ts
            explicacion = f"{explicacion}{gap_note}"
        else:
            explicacion = f"{explicacion}{gap_note}"

        return {
            "timestampVideo": round(max(0.0, event_ts), 2),
            "competidor": competitor,
            "tecnica": tecnica,
            "puntos": puntos,
            "explicacion": explicacion,
        }


class BroadcastScoreboardTracker:
    """
    Rastrea el marcador oficial TV frame a frame con bloqueo de ROI,
    tolerancia a repeticiones (cuando el marcador desaparece), OCR en memoria
    por diferencia de píxeles y monitoreo de Gam-jeom.
    """

    def __init__(self, stable_frames: int = 3, profile: str = "AUTO"):
        self.engine = ScoreboardEventEngine(stable_frames=stable_frames, emit_sync_events=True)
        self.profile = (profile or "AUTO").strip().upper()
        self.blue_box: Optional[Tuple[int, int, int, int]] = None
        self.red_box: Optional[Tuple[int, int, int, int]] = None
        self.ever_locked: bool = False
        self._miss_streak: int = 0
        self._last_locate_ts: float = -999.0
        self._last_blue_gray: Optional[np.ndarray] = None
        self._last_red_gray: Optional[np.ndarray] = None
        self._last_blue_val: Optional[int] = None
        self._last_red_val: Optional[int] = None
        self._last_full_ocr_ts: float = -999.0
        self._last_gamjeom_ts: float = -999.0
        self._last_locked_anchor: Optional[Tuple[int, int]] = None
        self._confirmed_boxes: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = None
        self._anchor_valid_frames: int = 0
        self._last_valid_scoreboard_ts: float = -999.0
        self._halftime_cleared: bool = False

    @property
    def available(self) -> bool:
        if self.profile == "POSE_ONLY":
            return False
        has_cnn = digit_ocr is not None and digit_ocr.get_digit_reader() is not None
        return tesserocr is not None or pytesseract is not None or has_cnn

    def reset(self) -> None:
        self.engine.reset()
        self.blue_box = None
        self.red_box = None
        self.ever_locked = False
        self._miss_streak = 0
        self._last_locate_ts = -999.0
        self._last_blue_gray = None
        self._last_red_gray = None
        self._last_blue_val = None
        self._last_red_val = None
        self._last_full_ocr_ts = -999.0
        self._last_gamjeom_ts = -999.0
        self._last_locked_anchor = None
        self._confirmed_boxes = None
        self._anchor_valid_frames = 0
        self._last_valid_scoreboard_ts = -999.0
        self._halftime_cleared = False

    def _maybe_emit_halftime_clear(self, video_ts: float, gap_sec: float = 18.0) -> List[Dict[str, object]]:
        """
        Si el marcador oficial desaparece (entre-tiempo, descanso entre rounds, cartel WINNER o
        cámara al coach) durante >= gap_sec tras haber puntaje activo, limpia el marcador a 0 - 0.
        El umbral por defecto (18s) evita falsos reinicios durante repeticiones cortas o cortes de cámara.
        """
        if self._halftime_cleared or self._last_valid_scoreboard_ts < 0:
            return []
        if (video_ts - self._last_valid_scoreboard_ts) < gap_sec:
            return []
        hw = self.engine.high_water_score
        if hw is None or (hw[0] == 0 and hw[1] == 0):
            return []
        clear_ts = round(float(self._last_valid_scoreboard_ts) + 2.0, 2)
        self._halftime_cleared = True
        self.engine.reset()
        self.engine.last_sync_reset_ts = clear_ts
        self._last_blue_val = None
        self._last_red_val = None
        print(
            f"[SCOREBOARD] Entre-tiempo / fin de round detectado en t={video_ts:.2f}s (corte={clear_ts:.2f}s) -> marcador limpiado a 0 - 0",
            flush=True,
        )
        return [
            {
                "timestampVideo": clear_ts,
                "competidor": "CHUNG",
                "tecnica": "Entre-tiempo / Fin de round",
                "puntos": 0,
                "explicacion": "Descanso entre rounds detectado: marcador limpiado a 0 - 0.",
                "marcadorChung": 0,
                "marcadorHong": 0,
            }
        ]

    @staticmethod
    def _box_is_white_flash(roi_bgr: np.ndarray) -> bool:
        """Detecta el destello blanco de anotación (~1.5s) en marcadores Teksport."""
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 195]), np.array([179, 65, 255]))
        ratio = float(np.count_nonzero(white_mask)) / float(max(1, white_mask.size))
        return ratio >= 0.35

    @staticmethod
    def _box_has_color_fill(roi_bgr: np.ndarray, is_blue: bool) -> bool:
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        if is_blue:
            mask = cv2.inRange(hsv, np.array([85, 85, 80]), np.array([135, 255, 255]))
        else:
            m1 = cv2.inRange(hsv, np.array([0, 90, 80]), np.array([13, 255, 255]))
            m2 = cv2.inRange(hsv, np.array([165, 90, 80]), np.array([179, 255, 255]))
            mask = cv2.bitwise_or(m1, m2)
        ratio = float(np.count_nonzero(mask)) / float(max(1, mask.size))
        return ratio >= 0.35

    @staticmethod
    def _crop_changed(prev_gray: Optional[np.ndarray], cur_gray: np.ndarray) -> bool:
        if prev_gray is None or prev_gray.shape != cur_gray.shape:
            return True
        diff = float(np.mean(cv2.absdiff(prev_gray, cur_gray)))
        return diff >= 4.0

    def process_frame(self, frame: np.ndarray, video_ts: float) -> List[Dict[str, object]]:
        if not self.available:
            return []

        if self.blue_box is None or self.red_box is None:
            if (video_ts - self._last_locate_ts) < 0.4:
                return self._maybe_emit_halftime_clear(video_ts)
            self._last_locate_ts = video_ts

            # 1) Re-bloqueo instantáneo sobre el ancla confirmada del mismo combate (tras replays o entre-tiempo)
            relocked_anchor = False
            if self._confirmed_boxes is not None:
                cb, cr = self._confirmed_boxes
                b_roi_a = frame[cb[1] : cb[1] + cb[3], cb[0] : cb[0] + cb[2]]
                r_roi_a = frame[cr[1] : cr[1] + cr[3], cr[0] : cr[0] + cr[2]]
                if self._box_has_color_fill(b_roi_a, True) and self._box_has_color_fill(r_roi_a, False):
                    self.blue_box, self.red_box = cb, cr
                    relocked_anchor = True

            if not relocked_anchor:
                found = locate_scoreboard_boxes(frame, profile=self.profile)
                if found is None:
                    return self._maybe_emit_halftime_clear(video_ts)
                cand_b, cand_r = found
                # Si ya tuvimos un marcador oficial sostenido (>=5 lecturas válidas, ~1s de combate real),
                # rechazar falsos candidatos en otra zona/tamaño (ej. barra HitLevel, monitores en pista o carteles).
                if self._anchor_valid_frames >= 5 and self._confirmed_boxes is not None:
                    ab, _ = self._confirmed_boxes
                    anchor_area = max(1, ab[2] * ab[3])
                    cand_area = max(1, cand_b[2] * cand_b[3])
                    area_ratio = cand_area / float(anchor_area)
                    if (
                        abs(cand_b[0] - ab[0]) > 65
                        or abs(cand_b[1] - ab[1]) > 65
                        or not (0.45 <= area_ratio <= 2.2)
                    ):
                        return self._maybe_emit_halftime_clear(video_ts)

                self.blue_box, self.red_box = cand_b, cand_r
                new_anchor = (self.blue_box[0], self.blue_box[1])
                # Si antes hubo un bloqueo breve no consolidado en otra posición, reiniciar solo el engine
                # SIN borrar self.ever_locked (así nunca se reactiva pose-fallback en medio de un broadcast).
                if self._last_locked_anchor is not None and self._anchor_valid_frames < 15:
                    if (
                        abs(new_anchor[0] - self._last_locked_anchor[0]) > 45
                        or abs(new_anchor[1] - self._last_locked_anchor[1]) > 45
                    ):
                        self.engine.reset()
                        self._anchor_valid_frames = 0
                self._last_locked_anchor = new_anchor

            self._last_blue_gray = None
            self._last_red_gray = None
            self._last_blue_val = None
            self._last_red_val = None

        bx, by, bw, bh = self.blue_box
        rx, ry, rw, rh = self.red_box
        blue_roi = frame[by : by + bh, bx : bx + bw]
        red_roi = frame[ry : ry + rh, rx : rx + rw]
        if blue_roi.size == 0 or red_roi.size == 0:
            return []

        # Verificar en <0.1ms que las casillas sigan teniendo fondo azul/rojo real (evita OCR en público/repeticiones)
        blue_ok = self._box_has_color_fill(blue_roi, True)
        red_ok = self._box_has_color_fill(red_roi, False)
        if not (blue_ok and red_ok):
            # En marcadores Teksport, la casilla que anota parpadea en blanco ~1.5s antes de volver a azul/rojo:
            # mantener el ancla estable sin perder el marcador ni disparar reinicio.
            if (blue_ok and self._box_is_white_flash(red_roi)) or (
                red_ok and self._box_is_white_flash(blue_roi)
            ):
                self._miss_streak = 0
                self._last_valid_scoreboard_ts = video_ts
                return []
            self._miss_streak += 1
            if self._miss_streak >= 10:
                self.blue_box = None
                self.red_box = None
                self._miss_streak = 0
            return self._maybe_emit_halftime_clear(video_ts)

        blue_gray = cv2.cvtColor(blue_roi, cv2.COLOR_BGR2GRAY)
        red_gray = cv2.cvtColor(red_roi, cv2.COLOR_BGR2GRAY)
        force_refresh = (not self.ever_locked) or ((video_ts - self._last_full_ocr_ts) >= 2.0)

        if force_refresh or self._last_blue_val is None or self._crop_changed(self._last_blue_gray, blue_gray):
            c_val = read_score_digit(blue_roi, expected_val=self._last_blue_val)
            if c_val is not None:
                self._last_blue_val = c_val
                self._last_blue_gray = blue_gray
        else:
            c_val = self._last_blue_val

        if force_refresh or self._last_red_val is None or self._crop_changed(self._last_red_gray, red_gray):
            r_val = read_score_digit(red_roi, expected_val=self._last_red_val)
            if r_val is not None:
                self._last_red_val = r_val
                self._last_red_gray = red_gray
        else:
            r_val = self._last_red_val

        if force_refresh:
            self._last_full_ocr_ts = video_ts

        # Leer contador Gam-jeom en cada incremento pendiente de marcador (+1..+5) o cada ~1.0s
        if self.ever_locked and c_val is not None and r_val is not None:
            hw = self.engine.high_water_score
            score_increase_pending = hw is not None and (c_val > hw[0] or r_val > hw[1])
            if score_increase_pending or (video_ts - self._last_gamjeom_ts) >= 1.0:
                self._last_gamjeom_ts = video_ts
                c_gj, h_gj = read_gamjeom_counts(
                    frame, blue_box=self.blue_box, red_box=self.red_box
                )
                self.engine.record_gamjeom(c_gj, h_gj, video_ts)

        if c_val is None or r_val is None:
            self._miss_streak += 1
            if self._miss_streak >= 15:
                self.blue_box = None
                self.red_box = None
                self._miss_streak = 0
            return self._maybe_emit_halftime_clear(video_ts)

        # Rechazar falsos bloqueos iniciales en carteles/publicidad con puntajes imposibles (ej. 1 - 53)
        if self.engine.confirmed_score is None and (max(c_val, r_val) > 35 or abs(c_val - r_val) > 25):
            self._miss_streak += 1
            if self._miss_streak >= 8:
                self.blue_box = None
                self.red_box = None
                self._miss_streak = 0
            return self._maybe_emit_halftime_clear(video_ts)

        self._miss_streak = 0
        self._last_valid_scoreboard_ts = video_ts
        self._halftime_cleared = False
        was_none = self.engine.confirmed_score is None
        events = self.engine.update(c_val, r_val, video_ts)
        if self.engine.confirmed_score is not None:
            self._anchor_valid_frames += 1
            self._confirmed_boxes = (self.blue_box, self.red_box)
        if was_none and self.engine.confirmed_score is not None:
            self.ever_locked = True
            # Capturar línea base de Gam-jeom inmediatamente al bloquear el marcador (ej. 0 / 0)
            c_gj_init, h_gj_init = read_gamjeom_counts(
                frame, blue_box=self.blue_box, red_box=self.red_box
            )
            self.engine.record_gamjeom(c_gj_init, h_gj_init, video_ts)
            self._last_gamjeom_ts = video_ts
            has_cnn = digit_ocr is not None and digit_ocr.get_digit_reader() is not None
            ocr_backend = (
                "tesserocr"
                if tesserocr is not None
                else ("pytesseract" if (pytesseract is not None and _has_tesseract_binary()) else ("digit_cnn" if has_cnn else "none"))
            )
            gj_str = (
                f" | GJ CHUNG={c_gj_init} HONG={h_gj_init}"
                if (c_gj_init is not None or h_gj_init is not None)
                else ""
            )
            print(
                f"[SCOREBOARD] Marcador oficial detectado ({ocr_backend}) en t={video_ts:.2f}s | "
                f"CHUNG={self.engine.confirmed_score[0]} HONG={self.engine.confirmed_score[1]}{gj_str} | "
                f"blue={self.blue_box} red={self.red_box}",
                flush=True,
            )
            c_init, h_init = self.engine.confirmed_score
            if (c_init > 0 or h_init > 0) and not events and self.engine.emit_sync_events:
                events = [
                    {
                        "timestampVideo": round(float(video_ts), 2),
                        "competidor": "CHUNG",
                        "tecnica": "Sincronización oficial del marcador",
                        "puntos": 0,
                        "explicacion": f"Marcador oficial sincronizado: CHUNG {c_init} - {h_init} HONG.",
                        "marcadorChung": int(c_init),
                        "marcadorHong": int(h_init),
                    }
                ]
        return events


_HTTP_SESSION = requests.Session()


def detect_compute_device(requested: Optional[str] = None) -> object:
    """Devuelve 0 si hay GPU CUDA disponible (ej. Modal T4), o 'cpu' en caso contrario."""
    if requested:
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return 0
    except Exception:
        pass
    return "cpu"


def derive_worker_status_endpoint(events_endpoint: str) -> str:
    """Deriva la URL /api/eventos/worker/status a partir de --endpoint."""
    return f"{events_endpoint.rstrip('/')}/worker/status"


def derive_worker_log_endpoint(events_endpoint: str) -> str:
    """Deriva la URL /api/eventos/worker/log a partir de --endpoint."""
    return f"{events_endpoint.rstrip('/')}/worker/log"


class _StreamTee:
    """Wrapper liviano de stdout/stderr que imprime localmente y encola líneas para el Dashboard."""

    def __init__(self, orig_stream, callback, is_err: bool = False):
        self._orig = orig_stream
        self._callback = callback
        self._is_err = is_err
        self._buf = ""

    def write(self, data: str) -> int:
        written = self._orig.write(data)
        if not data:
            return written
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            cleaned = line.strip()
            if cleaned:
                self._callback(cleaned, self._is_err)
        return written

    def flush(self) -> None:
        self._orig.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._orig, "isatty", lambda: False)())

    def __getattr__(self, name: str):
        return getattr(self._orig, name)


class RemoteLogMirror:
    """
    Espeja los logs de la consola del .bat hacia event-broker (/api/eventos/worker/log)
    en lotes asíncronos cada ~1.8s para visualizarlos en vivo en el Dashboard sin frenar el worker.
    """

    def __init__(self, events_endpoint: str, source: str = "BAT", flush_interval: float = 1.8):
        self.log_url = derive_worker_log_endpoint(events_endpoint)
        self.source = source
        self.flush_interval = max(0.8, float(flush_interval))
        self._queue: Deque[Dict[str, str]] = deque(maxlen=80)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._session = requests.Session()
        self._orig_stdout = None
        self._orig_stderr = None
        self._last_wait_ts = 0.0
        self._thread: Optional[threading.Thread] = None

    @staticmethod
    def _classify_level(line: str, is_err: bool) -> str:
        up = line.upper()
        if is_err or "[ERROR]" in up or "TRACEBACK" in up or "[CLOUD ERROR]" in up:
            return "ERROR"
        if "[WARN]" in up or "[LIVE RECONNECT]" in up:
            return "WARN"
        if "[SCOREBOARD]" in up or "[EVENTO" in up or "[AUTO-LEARN]" in up or "[OK]" in up:
            return "OK"
        return "INFO"

    def _enqueue(self, line: str, is_err: bool) -> None:
        # Evitar inundar el dashboard con líneas repetidas de espera
        if "Esperando video desde web-hud" in line:
            now = time.monotonic()
            if (now - self._last_wait_ts) < 30.0:
                return
            self._last_wait_ts = now
        lvl = self._classify_level(line, is_err)
        with self._lock:
            self._queue.append({"level": lvl, "message": line[:340], "detail": ""})

    def start(self) -> None:
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = _StreamTee(self._orig_stdout, self._enqueue, is_err=False)  # type: ignore[assignment]
        sys.stderr = _StreamTee(self._orig_stderr, self._enqueue, is_err=True)  # type: ignore[assignment]
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _flush_once(self) -> None:
        batch: List[Dict[str, str]] = []
        with self._lock:
            while self._queue and len(batch) < 20:
                batch.append(self._queue.popleft())
        if not batch:
            return
        try:
            self._session.post(
                self.log_url,
                json={"source": self.source, "lines": batch},
                timeout=3.0,
            )
        except Exception:
            pass

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._flush_once()
            self._stop.wait(self.flush_interval)
        self._flush_once()

    def stop(self) -> None:
        self._stop.set()
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr
        self._flush_once()


def notify_worker_status(
    endpoint: str,
    status: str,
    message: str,
    video_id: str = "",
    revision: int = 0,
) -> None:
    """Informa el estado del worker (STARTING_GPU, ANALYZING, DONE, ERROR) al event-broker."""
    if not endpoint or not endpoint.strip():
        return
    url = derive_worker_status_endpoint(endpoint)
    payload = {
        "status": status,
        "message": message,
        "videoId": video_id,
        "revision": revision,
    }
    try:
        _HTTP_SESSION.post(url, json=payload, timeout=5.0)
    except requests.RequestException:
        pass


def send_event_async(
    endpoint: str,
    payload: Dict[str, object],
    video_id: Optional[str] = None,
) -> None:
    """Envía el evento JSON por HTTP POST en segundo plano con keep-alive y timeout holgado para nube."""
    if not endpoint or not endpoint.strip():
        return
    target_url = endpoint
    if video_id:
        sep = "&" if "?" in endpoint else "?"
        target_url = f"{endpoint}{sep}videoId={video_id}"

    def _post() -> None:
        try:
            resp = _HTTP_SESSION.post(target_url, json=payload, timeout=8.0)
            status = resp.status_code
            print(
                f"[EVENTO -> {status}] {json.dumps(payload, ensure_ascii=False)}",
                flush=True,
            )
        except requests.RequestException as exc:
            print(
                f"[WARN] No se pudo enviar evento a {target_url}: {exc} | "
                f"Payload: {json.dumps(payload, ensure_ascii=False)}",
                flush=True,
            )

    threading.Thread(target=_post, daemon=True).start()


def draw_debug_overlay(
    frame: np.ndarray,
    competitors: List[CompetitorCandidate],
    engine: TechniqueDetectorEngine,
    video_ts: float,
    kp_conf: float,
) -> np.ndarray:
    """Dibuja cajas CHUNG/HONG, keypoints clave y estado de detección sobre el frame."""
    annotated = frame.copy()
    now_mono = time.monotonic()

    for comp in competitors:
        x1, y1, x2, y2 = [int(v) for v in comp.bbox]
        color = (255, 110, 30) if comp.label == "CHUNG" else (45, 55, 240)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        state = engine.states.get(comp.label)
        counters = (
            f" H:{state.head_kick_frames}/{engine.min_head_frames} "
            f"B:{state.body_kick_frames}/{engine.min_body_frames}"
            if state
            else ""
        )
        tag = f"{comp.label} (B:{comp.blue_ratio:.2f} R:{comp.red_ratio:.2f}){counters}"
        cv2.putText(
            annotated,
            tag,
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        # Resaltar hombros, caderas y tobillos
        for idx, pt_color in (
            (KP_LEFT_SHOULDER, (0, 255, 255)),
            (KP_RIGHT_SHOULDER, (0, 255, 255)),
            (KP_LEFT_HIP, (0, 220, 120)),
            (KP_RIGHT_HIP, (0, 220, 120)),
            (KP_LEFT_ANKLE, (255, 255, 255)),
            (KP_RIGHT_ANKLE, (255, 255, 255)),
        ):
            pt = get_valid_point(comp.keypoints, idx, kp_conf)
            if pt is not None:
                cv2.circle(annotated, (int(pt[0]), int(pt[1])), 5, pt_color, -1)

    # Banner superior con tiempo de video y alertas recientes
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (15, 18, 28), -1)
    cv2.putText(
        annotated,
        f"TKD Vision Worker | t={video_ts:.2f}s | Presiona 'q' para salir",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (235, 240, 255),
        1,
        cv2.LINE_AA,
    )

    banner_y = 66
    for label, state in engine.states.items():
        if state.last_banner_text and now_mono < state.last_banner_until:
            bg = (210, 90, 20) if label == "CHUNG" else (35, 45, 215)
            cv2.rectangle(annotated, (12, banner_y - 24), (480, banner_y + 10), bg, -1)
            cv2.putText(
                annotated,
                state.last_banner_text,
                (20, banner_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            banner_y += 42

    return annotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Worker de visión artificial para detectar técnicas de Taekwondo WT en YouTube."
    )
    parser.add_argument(
        "--url",
        required=False,
        default=None,
        help="URL inicial de YouTube o archivo local (opcional: si se omite, sigue automáticamente la URL cargada en web-hud).",
    )
    parser.add_argument(
        "--no-follow",
        action="store_true",
        help="Desactiva la sincronización automática cuando cambias la URL o haces seek en web-hud.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Muestra la ventana de OpenCV con esqueletos y detecciones en tiempo real.",
    )
    parser.add_argument(
        "--endpoint",
        default=DEFAULT_ENDPOINT,
        help=f"URL del event-broker para POST de eventos (default: {DEFAULT_ENDPOINT}).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Modelo YOLOv8 Pose a utilizar (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--crop-model",
        default=None,
        help="Modelo Pose opcional de mayor precisión para el zoom en plano abierto (ej. yolo11s-pose.pt).",
    )
    parser.add_argument(
        "--cooldown",
        type=float,
        default=DEFAULT_COOLDOWN_SEC,
        help=f"Cooldown en segundos por competidor (default: {DEFAULT_COOLDOWN_SEC}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Umbral de confianza para detección de personas en YOLO (default: 0.35).",
    )
    parser.add_argument(
        "--kp-conf",
        type=float,
        default=0.28,
        help="Umbral de confianza mínimo para keypoints COCO (default: 0.28).",
    )
    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Segundo inicial del video (si se omite, intenta leer ?t= de la URL de YouTube).",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Número de frames a saltar entre inferencias para acelerar en CPU (default: 0).",
    )
    parser.add_argument(
        "--min-body-frames",
        type=int,
        default=None,
        help=f"Frames consecutivos mínimos para BANDAL_CHAGUI (auto-ajustado según --skip; base: {MIN_FRAMES_BODY_KICK}).",
    )
    parser.add_argument(
        "--min-head-frames",
        type=int,
        default=None,
        help=f"Frames consecutivos mínimos para DOLYO_HEAD (auto-ajustado según --skip; base: {MIN_FRAMES_HEAD_KICK}).",
    )
    parser.add_argument(
        "--offset",
        type=float,
        default=0.0,
        help="Desplazamiento en segundos sumado a timestampVideo para calibrar sincronismo (default: 0.0).",
    )
    parser.add_argument(
        "--cookies-file",
        "--cookies",
        dest="cookies_file",
        default=None,
        help="Ruta opcional a un archivo cookies.txt en formato Netscape para yt-dlp.",
    )
    parser.add_argument(
        "--cookies-browser",
        default=None,
        help="Navegador local del cual extraer cookies para yt-dlp (ej. chrome, firefox, edge, brave).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Dispositivo PyTorch/YOLO (ej. '0' para GPU CUDA o 'cpu'; por defecto auto-detecta CUDA).",
    )
    parser.add_argument(
        "--no-zoom",
        action="store_true",
        help="Desactiva la segunda inferencia de zoom en plano abierto para duplicar la velocidad en CPU.",
    )
    return parser.parse_args()


def refine_wide_angle_keypoints(
    model: YOLO,
    frame: np.ndarray,
    competitors: List[CompetitorCandidate],
    conf: float,
    device: object = "cpu",
) -> None:
    """
    Si los competidores ocupan poca altura en cámara de plano abierto (<42% de la
    altura del frame), hace un zoom dinámico sobre su zona conjunta para obtener
    keypoints de piernas/rodillas/tobillos mucho más precisos.
    """
    if not competitors:
        return
    h_img, w_img = frame.shape[:2]
    avg_h = float(np.mean([c.bbox[3] - c.bbox[1] for c in competitors]))
    if avg_h >= h_img * 0.42:
        return

    x1 = int(max(0, min(c.bbox[0] for c in competitors) - 70))
    y1 = int(max(0, min(c.bbox[1] for c in competitors) - 50))
    x2 = int(min(w_img, max(c.bbox[2] for c in competitors) + 70))
    y2 = int(min(h_img, max(c.bbox[3] for c in competitors) + 50))
    if (x2 - x1) < 120 or (y2 - y1) < 120:
        return

    crop = frame[y1:y2, x1:x2]
    z_results = model.predict(crop, conf=conf, imgsz=640, device=device, verbose=False)
    if not z_results or z_results[0].boxes is None or z_results[0].keypoints is None:
        return

    z_boxes = z_results[0].boxes.xyxy.cpu().numpy()
    z_kps = z_results[0].keypoints.data.cpu().numpy()
    if len(z_boxes) == 0:
        return

    # Mapear coordenadas del recorte de vuelta al frame original
    z_boxes[:, [0, 2]] += x1
    z_boxes[:, [1, 3]] += y1
    z_kps[:, :, 0] += x1
    z_kps[:, :, 1] += y1

    for comp in competitors:
        cx = (comp.bbox[0] + comp.bbox[2]) * 0.5
        cy = (comp.bbox[1] + comp.bbox[3]) * 0.5
        best_idx = -1
        best_dist = 1e9
        for j in range(len(z_boxes)):
            zcx = (z_boxes[j][0] + z_boxes[j][2]) * 0.5
            zcy = (z_boxes[j][1] + z_boxes[j][3]) * 0.5
            dist = ((cx - zcx) ** 2 + (cy - zcy) ** 2) ** 0.5
            if dist < best_dist and dist < (comp.bbox[2] - comp.bbox[0]) * 0.85:
                best_dist = dist
                best_idx = j
        if best_idx >= 0:
            comp.keypoints = z_kps[best_idx]


def derive_session_endpoint(events_endpoint: str) -> str:
    """Deriva la URL del endpoint de sesión a partir de --endpoint (/api/eventos -> /api/eventos/sesion)."""
    return f"{events_endpoint.rstrip('/')}/sesion"


class SessionWatcher:
    """Consulta en segundo plano /api/eventos/sesion reutilizando conexión HTTP + ETag (304)."""

    def __init__(self, events_endpoint: str, poll_interval: float = 1.2, max_idle_interval: float = 2.8):
        self.session_url = derive_session_endpoint(events_endpoint)
        self.poll_interval = poll_interval
        self.max_idle_interval = max(poll_interval, max_idle_interval)
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, object]] = None
        self._etag: Optional[str] = None
        self._http = requests.Session()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def fetch_once(self) -> Optional[Dict[str, object]]:
        try:
            headers = {"If-None-Match": self._etag} if self._etag else None
            resp = self._http.get(self.session_url, headers=headers, timeout=4.0)
            if resp.status_code == 304:
                return None
            if resp.status_code == 200:
                etag = resp.headers.get("ETag")
                if etag:
                    self._etag = etag
                data = resp.json()
                if isinstance(data, dict) and data.get("url"):
                    with self._lock:
                        self._latest = data
                    return data
        except Exception:
            pass
        return None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._http.close()
        except Exception:
            pass

    def get_latest(self) -> Optional[Dict[str, object]]:
        with self._lock:
            return dict(self._latest) if self._latest is not None else None

    def _run(self) -> None:
        idle_cycles = 0
        while not self._stop_event.is_set():
            updated = self.fetch_once()
            if updated is not None:
                idle_cycles = 0
            else:
                idle_cycles = min(idle_cycles + 1, 25)
            wait_sec = self.max_idle_interval if idle_cycles >= 15 else self.poll_interval
            self._stop_event.wait(wait_sec)


def open_video_source(
    url_or_path: str,
    start_sec: float,
    cookies_path: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> Tuple[Optional[cv2.VideoCapture], bool, float]:
    """
    Abre un stream remoto (YouTube Live/VOD o HLS) con opciones FFmpeg de reconexión
    o un archivo local (.mp4) directamente con OpenCV, y lo posiciona en start_sec.
    """
    is_local_file = os.path.exists(url_or_path)
    if is_local_file:
        print(f"[INFO] Abriendo archivo local con OpenCV: {url_or_path}", flush=True)
        stream_url, is_live = url_or_path, False
    else:
        print(f"[INFO] Extrayendo stream <= 720p desde: {url_or_path}", flush=True)
        stream_url, is_live = extract_stream_url(
            url_or_path,
            cookies_path=cookies_path,
            cookies_browser=cookies_browser,
        )

    is_remote_stream = urlparse(stream_url).scheme in ("http", "https", "rtmp", "rtsp")
    if is_remote_stream:
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = FFMPEG_LIVE_OPTIONS
        cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(stream_url)

    if not cap.isOpened():
        print("[ERROR] No se pudo abrir el stream de video con OpenCV.", file=sys.stderr)
        return None, is_live, 30.0

    if not is_live and start_sec > 0:
        print(f"[INFO] Posicionando video en t={start_sec:.2f}s...", flush=True)
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1.0 or fps > 120.0:
        fps = 30.0
    return cap, is_live, fps


def reconnect_live_stream(
    url: str,
    cookies_path: Optional[str] = None,
    cookies_browser: Optional[str] = None,
    max_attempts: int = MAX_LIVE_RECONNECT_ATTEMPTS,
    retry_delay: float = LIVE_RECONNECT_DELAY_SEC,
) -> Tuple[Optional[cv2.VideoCapture], bool, float]:
    """
    Reintenta extraer un manifiesto actualizado con yt-dlp y reabrir VideoCapture
    cuando caduca un segmento .m3u8 o se corta temporalmente un stream en vivo.
    """
    for attempt in range(1, max(1, int(max_attempts)) + 1):
        print(
            f"[LIVE RECONNECT] Intento {attempt}/{max_attempts} en {retry_delay:.1f}s "
            f"para refrescar el stream en vivo...",
            flush=True,
        )
        if retry_delay > 0:
            time.sleep(retry_delay)
        try:
            new_cap, new_is_live, new_fps = open_video_source(
                url,
                0.0,
                cookies_path=cookies_path,
                cookies_browser=cookies_browser,
            )
            if new_cap is not None and new_cap.isOpened():
                print("[LIVE RECONNECT] Stream en vivo restablecido correctamente.", flush=True)
                return new_cap, new_is_live, new_fps
        except Exception as exc:
            print(
                f"[LIVE RECONNECT] Error en intento {attempt}/{max_attempts}: {exc}",
                file=sys.stderr,
                flush=True,
            )

    print(
        f"[ERROR] No se pudo reconectar el stream en vivo tras {max_attempts} intentos.",
        file=sys.stderr,
        flush=True,
    )
    return None, True, 30.0


class FrameReaderThread:
    """
    Hilo productor que decodifica frames de OpenCV/FFmpeg en paralelo mientras
    el hilo principal ejecuta OCR y YOLO/OpenVINO (pipeline Productor-Consumidor).
    """

    def __init__(
        self,
        cap: cv2.VideoCapture,
        skip: int,
        fps: float,
        start_sec: float,
        is_live: bool,
        live_clock_start: float,
        maxsize: int = 6,
    ):
        self.cap = cap
        self.skip = max(0, int(skip))
        self.fps = fps
        self.start_sec = start_sec
        self.is_live = is_live
        self.live_clock_start = live_clock_start
        self._queue: queue.Queue[Optional[Tuple[np.ndarray, float]]] = queue.Queue(maxsize=maxsize)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def read(self, timeout: float = 5.0) -> Optional[Tuple[np.ndarray, float]]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _run(self) -> None:
        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                if self.skip > 0:
                    for _ in range(self.skip):
                        if self._stop_event.is_set() or not self.cap.grab():
                            break
                        frame_idx += 1

                ok, frame = self.cap.read()
                if not ok or frame is None:
                    break

                frame_idx += 1
                if self.is_live:
                    video_ts = round(time.monotonic() - self.live_clock_start, 2)
                else:
                    pos_msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
                    if pos_msec and pos_msec > 0:
                        video_ts = pos_msec / 1000.0
                    else:
                        video_ts = self.start_sec + (frame_idx / self.fps)

                while not self._stop_event.is_set():
                    try:
                        self._queue.put((frame, video_ts), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        finally:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass


def _build_training_clip_bytes(
    video_id: str,
    competitor: str,
    delta: int,
    impact_ts: float,
    auto_label: str,
    auto_verified: bool,
    kps_seq: np.ndarray,
    timestamps: List[float],
    frames: List[np.ndarray],
    impact_idx: int,
    has_spin: bool,
    spin_score: float,
) -> Tuple[str, bytes, bytes]:
    """Serializa un clip compacto en memoria (.npz + tira 3-frames .jpg) para guardar o subir a Modal."""
    import io

    safe_vid = re.sub(r"[^a-zA-Z0-9_-]", "", video_id or "vid")[:24]
    clip_id = f"{safe_vid}_{int(impact_ts * 100):06d}_{competitor.lower()}_p{delta}"

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        keypoints=np.asarray(kps_seq, dtype=np.float32),
        timestamps=np.asarray(timestamps, dtype=np.float32),
        video_id=np.array(video_id),
        competitor=np.array(competitor),
        delta=np.int32(delta),
        impact_ts=np.float32(impact_ts),
        label=np.array(auto_label),
        auto_verified=np.bool_(auto_verified),
        has_spin=np.bool_(has_spin),
        spin_score=np.float32(spin_score),
    )
    npz_bytes = buf.getvalue()

    jpg_bytes = b""
    if frames:
        n_f = len(frames)
        idxs = [max(0, impact_idx - 3), min(n_f - 1, impact_idx), min(n_f - 1, impact_idx + 3)]
        thumbs = [cv2.resize(frames[i], (214, 120), interpolation=cv2.INTER_AREA) for i in idxs]
        strip = np.hstack(thumbs)
        ok_enc, enc = cv2.imencode(".jpg", strip, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
        if ok_enc:
            jpg_bytes = enc.tobytes()

    return clip_id, npz_bytes, jpg_bytes


def _upload_clip_to_modal_async(
    api_base: str,
    clip_id: str,
    npz_bytes: bytes,
    jpg_bytes: bytes,
    auto_verified: bool,
) -> None:
    """Envía un clip al Modal Volume en segundo plano (sin bloquear el video ni guardar archivos locales)."""
    import base64

    def _worker() -> None:
        try:
            payload = {
                "clipId": clip_id,
                "npzBase64": base64.b64encode(npz_bytes).decode("ascii"),
                "jpgBase64": base64.b64encode(jpg_bytes).decode("ascii") if jpg_bytes else "",
                "autoVerified": bool(auto_verified),
            }
            resp = _HTTP_SESSION.post(
                f"{api_base.rstrip('/')}/dataset/upload",
                json=payload,
                timeout=12.0,
            )
            if resp.status_code == 200:
                info = resp.json()
                if info.get("autoRetrainTriggered"):
                    print("[AUTO-LEARN] Modal disparó reentrenamiento automático en la nube!", flush=True)
        except Exception:
            pass

    threading.Thread(target=_worker, daemon=True).start()


def _save_training_clip(
    save_dir: str,
    video_id: str,
    competitor: str,
    delta: int,
    impact_ts: float,
    auto_label: str,
    auto_verified: bool,
    kps_seq: np.ndarray,
    timestamps: List[float],
    frames: List[np.ndarray],
    impact_idx: int,
    has_spin: bool,
    spin_score: float,
) -> bool:
    """Guarda un clip compacto (.npz ~12 KB + tira de 3 frames .jpg ~14 KB) en Modal Volume."""
    try:
        os.makedirs(save_dir, exist_ok=True)
        existing = [f for f in os.listdir(save_dir) if f.endswith(".npz")]
        if len(existing) >= 450:
            return False

        clip_id, npz_bytes, jpg_bytes = _build_training_clip_bytes(
            video_id=video_id,
            competitor=competitor,
            delta=delta,
            impact_ts=impact_ts,
            auto_label=auto_label,
            auto_verified=auto_verified,
            kps_seq=kps_seq,
            timestamps=timestamps,
            frames=frames,
            impact_idx=impact_idx,
            has_spin=has_spin,
            spin_score=spin_score,
        )
        npz_path = os.path.join(save_dir, f"{clip_id}.npz")
        if os.path.exists(npz_path):
            return False

        with open(npz_path, "wb") as fh:
            fh.write(npz_bytes)
        jpg_path = os.path.join(save_dir, f"{clip_id}.jpg")
        if jpg_bytes:
            with open(jpg_path, "wb") as fh:
                fh.write(jpg_bytes)
        # Sincronización automática en segundo plano hacia Supabase (solo para el dataset real, nunca carpetas tmp de tests)
        try:
            import dataset_store

            if Path(save_dir).resolve() == dataset_store.DEFAULT_DATASET_DIR.resolve():
                dataset_store.enqueue_clip_upload(
                    clip_id,
                    Path(npz_path),
                    Path(jpg_path) if jpg_bytes else None,
                )
        except Exception:
            pass
        return True
    except Exception:
        return False


def _compute_retro_action_zoom_roi(
    model: YOLO,
    frames: List[np.ndarray],
    conf: float,
    pose_imgsz: int,
    device: object,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Muestrea hasta 4 keyframes en 1 solo batch para detectar si la cámara es de plano abierto
    (atletas < 44% de la altura del frame). Si lo es, devuelve una ROI de zoom (x1, y1, x2, y2)
    que encuadra a ambos competidores y al árbitro con margen amplio para mejorar drásticamente
    la detección de poses superpuestas en cruces simultáneos, clinches y giros.
    """
    if not frames:
        return None
    h_img, w_img = frames[0].shape[:2]
    if h_img < 320 or w_img < 480:
        return None

    probe_idxs = sorted(set(np.linspace(0, len(frames) - 1, min(4, len(frames)), dtype=int).tolist()))
    probe_frames = [frames[i] for i in probe_idxs]
    try:
        probe_results = model.predict(
            probe_frames,
            conf=max(0.20, conf - 0.05),
            imgsz=pose_imgsz,
            device=device,
            batch=len(probe_frames),
            verbose=False,
        )
    except Exception:
        return None

    central_boxes: List[np.ndarray] = []
    heights: List[float] = []
    for res in probe_results or []:
        if res.boxes is None or len(res.boxes) == 0:
            continue
        boxes = res.boxes.xyxy.cpu().numpy()
        for b in boxes:
            bw = float(b[2] - b[0])
            bh = float(b[3] - b[1])
            cx = 0.5 * float(b[0] + b[2])
            cy = 0.5 * float(b[1] + b[3])
            if bh < h_img * 0.12 or bw < 16.0:
                continue
            if (0.14 * w_img) <= cx <= (0.86 * w_img) and (0.14 * h_img) <= cy <= (0.94 * h_img):
                central_boxes.append(b)
                heights.append(bh)

    if len(central_boxes) < 2:
        return None
    median_h = float(np.median(heights))
    if median_h >= (0.44 * h_img):
        return None

    arr = np.stack(central_boxes, axis=0)
    x1 = float(np.min(arr[:, 0]))
    y1 = float(np.min(arr[:, 1]))
    x2 = float(np.max(arr[:, 2]))
    y2 = float(np.max(arr[:, 3]))

    span_w = max(120.0, x2 - x1)
    span_h = max(120.0, y2 - y1)
    pad_x = max(120.0, span_w * 0.42, median_h * 0.90)
    pad_y = max(75.0, span_h * 0.35, median_h * 0.55)

    rx1 = int(max(0, round(x1 - pad_x)))
    ry1 = int(max(0, round(y1 - pad_y)))
    rx2 = int(min(w_img, round(x2 + pad_x)))
    ry2 = int(min(h_img, round(y2 + pad_y)))

    # Garantizar un tamaño mínimo de recorte para no perder desplazamientos rápidos en 2.5s
    min_w = int(w_img * 0.44)
    min_h = int(h_img * 0.46)
    if (rx2 - rx1) < min_w:
        mid_x = (rx1 + rx2) // 2
        rx1 = max(0, mid_x - min_w // 2)
        rx2 = min(w_img, rx1 + min_w)
    if (ry2 - ry1) < min_h:
        mid_y = (ry1 + ry2) // 2
        ry1 = max(0, mid_y - min_h // 2)
        ry2 = min(h_img, ry1 + min_h)

    if (rx2 - rx1) >= int(w_img * 0.88) and (ry2 - ry1) >= int(h_img * 0.88):
        return None
    return (rx1, ry1, rx2, ry2)


def _extract_tracked_window_sequences(
    frames: List[np.ndarray],
    results_list: List[object],
    roi_offset: Tuple[int, int] = (0, 0),
    kp_conf: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Asocia detecciones de pose en toda la ventana retroactiva usando ByteTrack persistente
    + votación global de color HSV y pantalón oscuro de árbitro a lo largo de los ~28 frames.
    Evita intercambios CHUNG <-> HONG cuando un peto queda tapado durante clinches o giros.
    """
    n = len(frames)
    zeros = np.zeros((17, 3), dtype=np.float32)
    if n == 0:
        empty = np.zeros((0, 17, 3), dtype=np.float32)
        return empty, empty, empty

    ox, oy = float(roi_offset[0]), float(roi_offset[1])
    h_img, w_img = frames[0].shape[:2]

    # Preparar ByteTrack de Ultralytics si está disponible
    tracker = None
    try:
        from types import SimpleNamespace
        from ultralytics.trackers.byte_tracker import BYTETracker

        bt_args = SimpleNamespace(
            track_high_thresh=0.28,
            track_low_thresh=0.10,
            new_track_thresh=0.28,
            track_buffer=max(16, n // 2),
            match_thresh=0.82,
            fuse_score=True,
            frame_rate=12,
        )
        tracker = BYTETracker(args=bt_args)
    except Exception:
        tracker = None

    # Acumuladores por track_id persistente a lo largo de toda la ventana
    track_stats: Dict[int, Dict[str, float]] = {}
    frame_tracks: List[Dict[int, np.ndarray]] = [{} for _ in range(n)]
    frame_raw: List[Tuple[Optional[np.ndarray], Optional[np.ndarray]]] = [(None, None) for _ in range(n)]

    for i in range(n):
        fr = frames[i]
        res = results_list[i] if i < len(results_list) else None
        if res is None or res.boxes is None or res.keypoints is None or len(res.boxes) == 0:
            continue

        boxes_xyxy = res.boxes.xyxy.cpu().numpy().copy()
        keypoints_data = res.keypoints.data.cpu().numpy().copy()
        if ox != 0.0 or oy != 0.0:
            boxes_xyxy[:, [0, 2]] += ox
            boxes_xyxy[:, [1, 3]] += oy
            valid_mask = keypoints_data[:, :, 2] > 0.0
            keypoints_data[:, :, 0] = np.where(valid_mask, keypoints_data[:, :, 0] + ox, 0.0)
            keypoints_data[:, :, 1] = np.where(valid_mask, keypoints_data[:, :, 1] + oy, 0.0)

        frame_raw[i] = (boxes_xyxy, keypoints_data)

        if tracker is not None:
            try:
                tracked = tracker.update(res.boxes.cpu(), fr)
            except Exception:
                tracked = np.empty((0, 8), dtype=np.float32)

            for row in tracked:
                if len(row) < 8:
                    continue
                tid = int(row[4])
                det_idx = int(row[7])
                if det_idx < 0 or det_idx >= len(boxes_xyxy):
                    continue
                b = boxes_xyxy[det_idx]
                kps = keypoints_data[det_idx]
                bbox_t = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                bw = max(1.0, bbox_t[2] - bbox_t[0])
                bh = max(1.0, bbox_t[3] - bbox_t[1])
                cx = 0.5 * (bbox_t[0] + bbox_t[2])
                center_dist = abs(cx - 0.5 * w_img) / max(1.0, 0.5 * w_img)
                blue_s, red_s = compute_torso_hsv_scores(fr, bbox_t, kps, kp_conf=kp_conf)
                dark_p = compute_dark_pants_ratio(fr, bbox_t)

                st = track_stats.setdefault(
                    tid,
                    {
                        "count": 0.0,
                        "blue_sum": 0.0,
                        "red_sum": 0.0,
                        "dark_sum": 0.0,
                        "area_sum": 0.0,
                        "center_sum": 0.0,
                    },
                )
                st["count"] += 1.0
                st["blue_sum"] += blue_s
                st["red_sum"] += red_s
                st["dark_sum"] += dark_p
                st["area_sum"] += bw * bh
                st["center_sum"] += max(0.0, 1.0 - center_dist)
                frame_tracks[i][tid] = kps

    # Votación global de identidad sobre los tracks persistentes de toda la ventana
    chung_tid: Optional[int] = None
    hong_tid: Optional[int] = None
    ref_tid: Optional[int] = None

    if track_stats:
        candidates_meta: List[Tuple[int, float, float, float, float, float]] = []
        for tid, st in track_stats.items():
            cnt = max(1.0, st["count"])
            if cnt < 2.0 and n >= 6:
                continue
            mean_b = st["blue_sum"] / cnt
            mean_r = st["red_sum"] / cnt
            mean_d = st["dark_sum"] / cnt
            mean_c = st["center_sum"] / cnt
            mean_a = st["area_sum"] / cnt
            # Descartar público muy pequeño en los bordes extremos
            if mean_c < 0.12 and mean_a < (w_img * h_img * 0.008):
                continue
            candidates_meta.append((tid, mean_b, mean_r, mean_d, mean_c, cnt))

        # 1) Árbitro: pantalón oscuro dominante y sin peto rojo/azul fuerte
        ref_cands = [
            (tid, md * (0.6 + 0.4 * mc) * min(1.0, cnt / 6.0))
            for tid, mb, mr, md, mc, cnt in candidates_meta
            if md >= 0.36 and mr < 0.10 and mb < 0.24
        ]
        if ref_cands:
            ref_cands.sort(key=lambda x: x[1], reverse=True)
            ref_tid = ref_cands[0][0]

        fighter_cands = [c for c in candidates_meta if c[0] != ref_tid]
        # 2) HONG (Rojo): mayor ventaja neta roja ponderada por presencia en la ventana
        hong_scored = [
            (tid, (mr - mb * 0.65) * (0.55 + 0.45 * mc) * min(1.0, cnt / 5.0), mr)
            for tid, mb, mr, md, mc, cnt in fighter_cands
            if mr >= 0.035 and mr > mb * 0.75
        ]
        if hong_scored:
            hong_scored.sort(key=lambda x: x[1], reverse=True)
            hong_tid = hong_scored[0][0]

        # 3) CHUNG (Azul): mayor ventaja neta azul excluyendo HONG y árbitro
        chung_scored = [
            (tid, (mb - mr * 0.75) * (0.55 + 0.45 * mc) * min(1.0, cnt / 5.0), mb)
            for tid, mb, mr, md, mc, cnt in fighter_cands
            if tid != hong_tid and mb >= 0.035 and mb > mr * 0.75
        ]
        if chung_scored:
            chung_scored.sort(key=lambda x: x[1], reverse=True)
            chung_tid = chung_scored[0][0]

    chung_list: List[np.ndarray] = []
    hong_list: List[np.ndarray] = []
    ref_list: List[np.ndarray] = []

    for i in range(n):
        c_kp = frame_tracks[i].get(chung_tid) if chung_tid is not None else None
        h_kp = frame_tracks[i].get(hong_tid) if hong_tid is not None else None
        r_kp = frame_tracks[i].get(ref_tid) if ref_tid is not None else None

        # Respaldo por frame si algún track se perdió o ByteTrack no identificó a alguno
        if (c_kp is None or h_kp is None or r_kp is None) and frame_raw[i][0] is not None:
            boxes_xyxy, keypoints_data = frame_raw[i]
            assert boxes_xyxy is not None and keypoints_data is not None
            competitors = select_and_classify_competitors(
                frames[i], boxes_xyxy, keypoints_data, kp_conf=kp_conf
            )
            for comp in competitors:
                if comp.label == "CHUNG" and c_kp is None:
                    c_kp = comp.keypoints
                elif comp.label == "HONG" and h_kp is None:
                    h_kp = comp.keypoints
            if r_kp is None:
                ref_cand = detect_referee_candidate(
                    frames[i], boxes_xyxy, keypoints_data, competitors, kp_conf=kp_conf
                )
                if ref_cand is not None:
                    r_kp = ref_cand.keypoints

        chung_list.append(c_kp if c_kp is not None else zeros)
        hong_list.append(h_kp if h_kp is not None else zeros)
        ref_list.append(r_kp if r_kp is not None else zeros)

    return (
        np.stack(chung_list, axis=0),
        np.stack(hong_list, axis=0),
        np.stack(ref_list, axis=0),
    )


def refine_score_events_with_retro_window(
    model: YOLO,
    window_frames: List[Tuple[float, np.ndarray]],
    score_events: List[Dict[str, object]],
    confirmed_score: Optional[Tuple[int, int]],
    action_clf: Optional[object],
    device: str,
    conf: float,
    kp_conf: float,
    pose_imgsz: int,
    save_clips_dir: Optional[str] = None,
    cloud_dataset_api: Optional[str] = None,
    video_id: str = "",
    scoreboard_engine: Optional[ScoreboardEventEngine] = None,
    scoreboard_ts: Optional[float] = None,
    feedback_learner: Optional[object] = None,
    rare_only: bool = False,
) -> int:
    """
    Análisis retroactivo de alta frecuencia sobre los últimos ~2.6s previos a un punto oficial:
    - Ejecuta YOLO-pose en BATCH con zoom dinámico automático en cámaras de plano abierto
      (2x más rápido y detecta ambos atletas superpuestos en clinches/cruces simultáneos).
    - Asocia identidades CHUNG/HONG/REFEREE con ByteTrack + votación global en toda la ventana.
    - Clava timestampVideo en el frame exacto del impacto real y fusiona cinemática + TkdTemporalNet v2.
    Retorna la cantidad de clips guardados para dataset.
    """
    if not score_events or not window_frames or action_net is None:
        return 0
    if not any(int(ev.get("puntos") or 0) > 0 for ev in score_events):
        return 0

    # Submuestrear suavemente si la ventana supera 28 frames (~11-14 FPS efectivos para giros y combos rápidos)
    max_samples = 28
    if len(window_frames) > max_samples:
        idxs = np.linspace(0, len(window_frames) - 1, max_samples, dtype=int)
        sampled = [window_frames[int(i)] for i in idxs]
    else:
        sampled = list(window_frames)

    used_ts: List[float] = [float(f_ts) for f_ts, _ in sampled]
    used_frames: List[np.ndarray] = [fr for _, fr in sampled]
    if not used_ts:
        return 0

    # 1) Zoom dinámico automático si la cámara es de plano abierto (mejora drásticamente poses superpuestas)
    zoom_roi = _compute_retro_action_zoom_roi(
        model=model,
        frames=used_frames,
        conf=conf,
        pose_imgsz=pose_imgsz,
        device=device,
    )
    if zoom_roi is not None:
        rx1, ry1, rx2, ry2 = zoom_roi
        infer_frames = [fr[ry1:ry2, rx1:rx2] for fr in used_frames]
        roi_offset = (rx1, ry1)
        infer_conf = max(0.20, conf - 0.05)
    else:
        infer_frames = used_frames
        roi_offset = (0, 0)
        infer_conf = conf

    # 2) Inferencia YOLO-pose en BATCH (2x más rápida que frame a frame)
    batch_size = min(16, max(1, len(infer_frames)))
    try:
        results_list = model.predict(
            infer_frames,
            conf=infer_conf,
            imgsz=pose_imgsz,
            device=device,
            batch=batch_size,
            verbose=False,
        )
    except Exception:
        results_list = [
            (model.predict(fr, conf=infer_conf, imgsz=pose_imgsz, device=device, verbose=False) or [None])[0]
            for fr in infer_frames
        ]

    # 3) Tracking persistente ByteTrack + votación global HSV/árbitro + estabilización anti-swap
    chung_seq, hong_seq, ref_seq = _extract_tracked_window_sequences(
        frames=used_frames,
        results_list=list(results_list),
        roi_offset=roi_offset,
        kp_conf=kp_conf,
    )
    chung_seq, hong_seq = action_net.stabilize_competitor_sequences(
        chung_seq, hong_seq, kp_conf=kp_conf
    )
    ref_sig = action_net.analyze_referee_gamjeom_signal(
        ref_seq, used_ts, chung_seq=chung_seq, hong_seq=hong_seq, kp_conf=kp_conf
    )
    scoring_sides_in_window = {
        str(e.get("competidor") or "") for e in score_events if int(e.get("puntos") or 0) > 0
    }
    both_scored_simultaneously = len(scoring_sides_in_window) >= 2
    clips_saved = 0

    for ev in score_events:
        comp_label = str(ev.get("competidor") or "CHUNG")
        delta = int(ev.get("puntos") or 0)
        if delta <= 0:
            continue
        gamjeom_active = str(ev.get("tecnica") or "") in ("Falta", "Gam-jeom del rival")
        gj_delta = 1 if gamjeom_active else 0
        opp_gj_total: Optional[int] = None
        if scoreboard_engine is not None:
            ref_ts = float(scoreboard_ts) if scoreboard_ts is not None else float(ev.get("timestampVideo") or 0.0)
            eng_gj_delta, eng_gj_total = scoreboard_engine.get_event_gamjeom(comp_label, ref_ts)
            gj_delta = max(gj_delta, eng_gj_delta)
            opp_gj_total = eng_gj_total
            if gj_delta >= 1 and delta == 1:
                gamjeom_active = True
        if confirmed_score is not None:
            new_total = int(confirmed_score[0] if comp_label == "CHUNG" else confirmed_score[1])
        else:
            new_total = delta

        att_seq = chung_seq if comp_label == "CHUNG" else hong_seq
        opp_seq = hong_seq if comp_label == "CHUNG" else chung_seq

        kin = action_net.analyze_sequence_kinematics(att_seq, used_ts, opp_seq, kp_conf=kp_conf)
        nn_pred = action_clf.predict(att_seq) if (action_clf is not None and getattr(action_clf, "available", False)) else None

        has_new_kick = bool(kin.valid_frames >= 4 and kin.max_ankle_above_hip >= 0.04)
        spin_bonus_cand = bool(
            scoreboard_engine is not None
            and scoreboard_engine.is_recent_spin_bonus_candidate(
                comp_label,
                float(scoreboard_ts) if scoreboard_ts is not None else float(ev.get("timestampVideo") or 0.0),
                delta,
                has_new_kick=has_new_kick,
            )
        )

        tecnica, explicacion = action_net.resolve_technique_classification(
            delta=delta,
            new_total=new_total,
            competitor=comp_label,
            kinematics=kin,
            neural_pred=nn_pred,
            gamjeom_active=gamjeom_active,
            gamjeom_delta=gj_delta,
            opponent_gamjeom_total=opp_gj_total,
            referee_signal=ref_sig,
            recent_spin_bonus_candidate=spin_bonus_cand,
            simultaneous_exchange=both_scored_simultaneously,
        )
        ev["tecnica"] = tecnica
        ev["explicacion"] = explicacion
        if scoreboard_engine is not None and delta >= 2 and not spin_bonus_cand:
            scoreboard_engine.record_classified_kick(
                comp_label,
                float(scoreboard_ts) if scoreboard_ts is not None else float(ev.get("timestampVideo") or 0.0),
                delta,
                had_spin=bool(kin.has_real_spin or "giro" in tecnica.lower()),
            )
        # Alinear timestampVideo al impacto real detectado en la ventana retroactiva (excepto faltas puras y bono técnico)
        is_pure_gamjeom = tecnica in (
            "Falta",
            "Gam-jeom del rival",
            "Doble Gam-jeom del rival",
            "Bono por giro",
            "Bono técnico por giro",
        )
        if delta >= 2 and not is_pure_gamjeom and kin.valid_frames >= 3:
            aligned_ts = max(0.0, float(kin.impact_ts))
            if scoreboard_engine is not None and getattr(scoreboard_engine, "last_sync_reset_ts", -1.0) >= 0.0:
                aligned_ts = max(aligned_ts, float(scoreboard_engine.last_sync_reset_ts) + 0.15)
            ev["timestampVideo"] = round(aligned_ts, 2)

        if (
            (save_clips_dir or cloud_dataset_api)
            and kin.valid_frames >= 4
            and not is_pure_gamjeom
            and tecnica != "Falta (Gam-jeom) o puño"
        ):
            ref_raised = bool(ref_sig is not None and ref_sig.gamjeom_signal)
            oracle_label, auto_verified = action_net.auto_label_clip_kinematics(
                kps_seq=att_seq,
                timestamps=used_ts,
                delta=delta,
                has_spin=bool(kin.has_real_spin or "giro" in tecnica.lower()),
                spin_score=float(kin.spin_score),
                gj_delta=gj_delta,
                ref_raised=ref_raised,
                kp_conf=kp_conf,
            )
            if oracle_label:
                auto_label = oracle_label
            else:
                auto_label = (
                    "SPIN_HEAD" if (delta == 6 and "giro" in tecnica.lower())
                    else "SPIN_BODY" if (delta == 4 and "giro" in tecnica.lower())
                    else "COMBO" if (delta in (4, 5, 6) or "combinación" in tecnica.lower() or "encadenada" in tecnica.lower() or "devolución" in tecnica.lower())
                    else "DIRECT_HEAD" if delta == 3
                    else "DIRECT_BODY" if delta == 2
                    else "PUNCH"
                )
            is_dup_clip = bool(
                feedback_learner is not None
                and hasattr(feedback_learner, "is_duplicate_clip")
                and feedback_learner.is_duplicate_clip(
                    video_id=video_id,
                    competitor=comp_label,
                    impact_ts=float(ev["timestampVideo"]),
                    kps_seq=att_seq,
                    auto_label=auto_label,
                )
            )
            should_save_clip = not rare_only or (
                auto_verified and auto_label in ("SPIN_BODY", "SPIN_HEAD", "COMBO", "PUNCH")
            )
            if not is_dup_clip and should_save_clip and save_clips_dir:
                if _save_training_clip(
                    save_dir=save_clips_dir,
                    video_id=video_id,
                    competitor=comp_label,
                    delta=delta,
                    impact_ts=float(ev["timestampVideo"]),
                    auto_label=auto_label,
                    auto_verified=auto_verified,
                    kps_seq=att_seq,
                    timestamps=used_ts,
                    frames=used_frames,
                    impact_idx=kin.impact_frame_idx,
                    has_spin=kin.has_real_spin,
                    spin_score=kin.spin_score,
                ):
                    clips_saved += 1
                    if feedback_learner is not None and hasattr(feedback_learner, "notify_auto_clip_saved"):
                        feedback_learner.notify_auto_clip_saved(auto_verified, att_seq, auto_label)
            if not is_dup_clip and cloud_dataset_api:
                cid, npz_b, jpg_b = _build_training_clip_bytes(
                    video_id=video_id,
                    competitor=comp_label,
                    delta=delta,
                    impact_ts=float(ev["timestampVideo"]),
                    auto_label=auto_label,
                    auto_verified=auto_verified,
                    kps_seq=att_seq,
                    timestamps=used_ts,
                    frames=used_frames,
                    impact_idx=kin.impact_frame_idx,
                    has_spin=kin.has_real_spin,
                    spin_score=kin.spin_score,
                )
                _upload_clip_to_modal_async(cloud_dataset_api, cid, npz_b, jpg_b, auto_verified)
                if not save_clips_dir:
                    clips_saved += 1

    return clips_saved


def analyze_video_once(
    url: str,
    endpoint: str,
    video_id: str = "",
    start_sec: float = 0.0,
    revision: int = 0,
    model_name: str = DEFAULT_MODEL,
    preloaded_model: Optional[YOLO] = None,
    preloaded_action_net: Optional[object] = None,
    save_clips_dir: Optional[str] = None,
    scoreboard_profile: str = "AUTO",
    skip: int = 1,
    offset: float = 0.0,
    max_video_seconds: float = 900.0,
    max_wall_seconds: float = 240.0,
    cookies_path: Optional[str] = None,
    cookies_browser: Optional[str] = None,
    no_zoom: bool = False,
    imgsz: int = 640,
    conf: float = 0.35,
    kp_conf: float = 0.28,
    rare_only: bool = False,
) -> Dict[str, object]:
    """
    Ejecuta un análisis autónomo de un combate (diseñado para Modal Serverless).
    Usa decodificación en hilo productor paralelo (FrameReaderThread), buffer retroactivo
    de impacto de 2.8s (YOLO + TkdTemporalNet solo cuando hay punto oficial), OCR C++ en
    memoria (tesserocr) y auto-cancelación por revisión.
    """
    vid = (video_id or "").strip() or extract_video_id(url)
    device = detect_compute_device()
    stride = max(1, int(skip) + 1)
    effective_body = max(2, math.ceil(MIN_FRAMES_BODY_KICK / stride))
    effective_head = max(1, math.ceil(MIN_FRAMES_HEAD_KICK / stride))
    is_openvino_model = "openvino" in str(model_name).lower()

    hw_label = "GPU" if device != "cpu" else ("OpenVINO CPU" if is_openvino_model else "CPU nube")
    notify_worker_status(
        endpoint,
        "ANALYZING",
        f"{hw_label} abriendo combate {vid} en t={start_sec:.0f}s...",
        video_id=vid,
        revision=revision,
    )

    cap: Optional[cv2.VideoCapture] = None
    reader: Optional[FrameReaderThread] = None
    events_sent = 0
    clips_saved_total = 0
    processed_idx = 0
    last_video_ts = start_sec
    start_wall = time.monotonic()
    last_rev_check = start_wall
    last_log_wall = start_wall
    session_url = derive_session_endpoint(endpoint)

    try:
        model = preloaded_model if preloaded_model is not None else YOLO(model_name)
        action_clf = (
            preloaded_action_net
            if preloaded_action_net is not None
            else (action_net.ActionNetInference() if action_net is not None else None)
        )
        engine = TechniqueDetectorEngine(
            cooldown_sec=DEFAULT_COOLDOWN_SEC,
            kp_conf=kp_conf,
            min_head_frames=effective_head,
            min_body_frames=effective_body,
        )
        scoreboard = BroadcastScoreboardTracker(stable_frames=3, profile=scoreboard_profile)
        frame_buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=95)
        last_ocr_video_ts = -999.0
        combat_frames_without_scoreboard = 0
        pending_split_kicks: Dict[str, Tuple[float, int, List[Tuple[float, np.ndarray]]]] = {}

        cap, is_live, fps = open_video_source(
            url,
            start_sec,
            cookies_path=cookies_path,
            cookies_browser=cookies_browser,
        )
        if cap is None:
            msg = "No se pudo abrir el stream de video desde YouTube."
            notify_worker_status(endpoint, "ERROR", msg, video_id=vid, revision=revision)
            return {"status": "error", "message": msg, "videoId": vid, "eventsSent": 0}

        live_clock_start = time.monotonic()
        reader = FrameReaderThread(
            cap=cap,
            skip=skip,
            fps=fps,
            start_sec=start_sec,
            is_live=is_live,
            live_clock_start=live_clock_start,
        )
        reader.start()

        notify_worker_status(
            endpoint,
            "ANALYZING",
            f"{hw_label} analizando {vid} desde t={start_sec:.0f}s",
            video_id=vid,
            revision=revision,
        )

        while True:
            now_wall = time.monotonic()
            if (now_wall - start_wall) >= max_wall_seconds:
                print(f"[CLOUD] Límite de tiempo alcanzado ({max_wall_seconds}s).", flush=True)
                break

            # Verificar cada 2s si el usuario cambió de video o hizo seek en web-hud
            if revision > 0 and (now_wall - last_rev_check) >= 2.0:
                last_rev_check = now_wall
                try:
                    resp = _HTTP_SESSION.get(session_url, timeout=3.0)
                    if resp.status_code == 200:
                        remote = resp.json()
                        remote_rev = int(remote.get("revision") or 0)
                        if remote_rev > revision:
                            print(
                                f"[CLOUD] Sesión superada (rev {revision} -> {remote_rev}). Deteniendo worker.",
                                flush=True,
                            )
                            return {
                                "status": "superseded",
                                "videoId": vid,
                                "eventsSent": events_sent,
                                "processedFrames": processed_idx,
                            }
                except Exception:
                    pass

            item = reader.read(timeout=6.0)
            if item is None:
                if is_live:
                    reader.stop()
                    reader = None
                    cap.release()
                    cap, is_live, fps = reconnect_live_stream(
                        url,
                        cookies_path=cookies_path,
                        cookies_browser=cookies_browser,
                    )
                    if cap is None:
                        break
                    reader = FrameReaderThread(
                        cap=cap,
                        skip=skip,
                        fps=fps,
                        start_sec=0.0,
                        is_live=is_live,
                        live_clock_start=live_clock_start,
                    )
                    reader.start()
                    continue
                break

            frame, video_ts = item
            processed_idx += 1
            last_video_ts = video_ts
            frame_buffer.append((video_ts, frame))

            if not is_live and (video_ts - start_sec) >= max_video_seconds:
                print(
                    f"[CLOUD] Tramo de {max_video_seconds:.0f}s analizado para {vid}.",
                    flush=True,
                )
                break

            # 1) Lectura del marcador oficial TV (OCR C++ en memoria cada ~0.18s; salta si no cambia)
            if scoreboard.available and (video_ts - last_ocr_video_ts) >= 0.18:
                last_ocr_video_ts = video_ts
                score_events = scoreboard.process_frame(frame, video_ts)
                if score_events:
                    retro_imgsz = 480 if is_openvino_model else min(imgsz, 480)
                    if rare_only:
                        # Modo cazador de clases raras: omite YOLO-Pose en +2/+3 normales (~3-5x más rápido),
                        # captura directo +4/+5/+6, rescata giros divididos Daedo (+2->+2=+4, +3->+3=+6)
                        # y +1 potencialmente puño limpio (sin Gam-jeom en marcador).
                        for ev in score_events:
                            pts = int(ev.get("puntos") or 0)
                            side = str(ev.get("competidor") or "CHUNG")
                            if pts >= 4:
                                rw = [
                                    (ts_f, fr_f)
                                    for ts_f, fr_f in frame_buffer
                                    if (video_ts - 2.65) <= ts_f <= (video_ts - 0.10)
                                ]
                                clips_saved_total += refine_score_events_with_retro_window(
                                    model=model,
                                    window_frames=rw,
                                    score_events=[ev],
                                    confirmed_score=scoreboard.engine.confirmed_score,
                                    action_clf=action_clf,
                                    device=device,
                                    conf=conf,
                                    kp_conf=kp_conf,
                                    pose_imgsz=retro_imgsz,
                                    save_clips_dir=save_clips_dir,
                                    video_id=vid,
                                    scoreboard_engine=scoreboard.engine,
                                    scoreboard_ts=video_ts,
                                    rare_only=True,
                                )
                            elif pts in (2, 3):
                                prev_kick = pending_split_kicks.get(side)
                                if (
                                    prev_kick is not None
                                    and prev_kick[1] == pts
                                    and 0.25 <= (video_ts - prev_kick[0]) <= 2.8
                                ):
                                    combined_ev = dict(ev)
                                    combined_ev["puntos"] = pts * 2
                                    combined_ev["timestampVideo"] = round(prev_kick[0], 2)
                                    clips_saved_total += refine_score_events_with_retro_window(
                                        model=model,
                                        window_frames=prev_kick[2],
                                        score_events=[combined_ev],
                                        confirmed_score=scoreboard.engine.confirmed_score,
                                        action_clf=action_clf,
                                        device=device,
                                        conf=conf,
                                        kp_conf=kp_conf,
                                        pose_imgsz=retro_imgsz,
                                        save_clips_dir=save_clips_dir,
                                        video_id=vid,
                                        scoreboard_engine=scoreboard.engine,
                                        scoreboard_ts=prev_kick[0],
                                        rare_only=True,
                                    )
                                    pending_split_kicks.pop(side, None)
                                else:
                                    snap = [
                                        (ts_f, fr_f)
                                        for ts_f, fr_f in frame_buffer
                                        if (video_ts - 2.65) <= ts_f <= (video_ts - 0.10)
                                    ]
                                    if len(snap) > 24:
                                        idxs = np.linspace(0, len(snap) - 1, 24, dtype=int)
                                        snap = [snap[int(i)] for i in idxs]
                                    pending_split_kicks[side] = (video_ts, pts, snap)
                            elif pts == 1:
                                gj_d, _ = scoreboard.engine.get_event_gamjeom(side, video_ts)
                                if gj_d == 0:
                                    rw1 = [
                                        (ts_f, fr_f)
                                        for ts_f, fr_f in frame_buffer
                                        if (video_ts - 5.2) <= ts_f <= (video_ts - 0.10)
                                    ]
                                    clips_saved_total += refine_score_events_with_retro_window(
                                        model=model,
                                        window_frames=rw1,
                                        score_events=[ev],
                                        confirmed_score=scoreboard.engine.confirmed_score,
                                        action_clf=action_clf,
                                        device=device,
                                        conf=conf,
                                        kp_conf=kp_conf,
                                        pose_imgsz=retro_imgsz,
                                        save_clips_dir=save_clips_dir,
                                        video_id=vid,
                                        scoreboard_engine=scoreboard.engine,
                                        scoreboard_ts=video_ts,
                                        rare_only=True,
                                    )
                    else:
                        # Para +1 ampliamos ventana a 5.2s para captar el gesto del árbitro (Gam-jeom / Kal-yeo)
                        lookback_sec = 5.2 if any(int(e.get("puntos") or 0) == 1 for e in score_events) else 2.65
                        retro_window = [
                            (ts_f, fr_f)
                            for ts_f, fr_f in frame_buffer
                            if (video_ts - lookback_sec) <= ts_f <= (video_ts - 0.10)
                        ]
                        clips_saved_total += refine_score_events_with_retro_window(
                            model=model,
                            window_frames=retro_window,
                            score_events=score_events,
                            confirmed_score=scoreboard.engine.confirmed_score,
                            action_clf=action_clf,
                            device=device,
                            conf=conf,
                            kp_conf=kp_conf,
                            pose_imgsz=retro_imgsz,
                            save_clips_dir=save_clips_dir,
                            video_id=vid,
                            scoreboard_engine=scoreboard.engine,
                            scoreboard_ts=video_ts,
                        )
                for ev in score_events:
                    if offset != 0.0:
                        ev["timestampVideo"] = round(
                            max(0.0, float(ev["timestampVideo"]) + offset), 2
                        )
                    send_event_async(endpoint, ev, video_id=vid)
                    events_sent += 1

            # 2) Inferencia YOLOv8-pose:
            # Con marcador oficial bloqueado (o en rare_only) NO corremos YOLO en tiempos muertos.
            if scoreboard.ever_locked:
                combat_frames_without_scoreboard = 0
            pose_fallback_active = (not rare_only) and (
                (not scoreboard.available)
                or (
                    scoreboard.profile == "AUTO"
                    and not scoreboard.ever_locked
                    and combat_frames_without_scoreboard >= 240
                )
            )
            if rare_only:
                run_pose = False
            elif pose_fallback_active:
                run_pose = True
            elif scoreboard.ever_locked:
                run_pose = False
            else:
                run_pose = processed_idx % 6 == 0

            if run_pose:
                pose_imgsz = 480 if is_openvino_model else (imgsz if pose_fallback_active else 480)
                results = model.predict(frame, conf=conf, imgsz=pose_imgsz, device=device, verbose=False)
                if results and len(results) > 0:
                    res = results[0]
                    if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
                        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                        keypoints_data = res.keypoints.data.cpu().numpy()
                        competitors = select_and_classify_competitors(
                            frame, boxes_xyxy, keypoints_data, kp_conf=kp_conf
                        )
                        if not scoreboard.ever_locked and len(competitors) >= 2:
                            has_blue = any(c.blue_ratio >= 0.12 for c in competitors)
                            has_red = any(c.red_ratio >= 0.12 for c in competitors)
                            if has_blue and has_red:
                                combat_frames_without_scoreboard += 1
                        if not no_zoom and pose_fallback_active and not is_openvino_model:
                            refine_wide_angle_keypoints(
                                model, frame, competitors, conf=conf, device=device
                            )

                        allow_pose_emit = pose_fallback_active
                        for idx_c, comp in enumerate(competitors):
                            opponent = (
                                competitors[1 - idx_c] if len(competitors) == 2 else None
                            )
                            has_contact = (
                                check_opponent_contact(comp, opponent, kp_conf=kp_conf)
                                if allow_pose_emit
                                else True
                            )
                            event_payload = engine.update(
                                comp.label, comp.keypoints, video_ts, has_contact=has_contact
                            )
                            if event_payload is not None:
                                scoreboard.engine.record_pose_context(
                                    comp.label, str(event_payload["tecnica"]), video_ts
                                )
                                if allow_pose_emit:
                                    if offset != 0.0:
                                        event_payload["timestampVideo"] = round(
                                            max(0.0, float(event_payload["timestampVideo"]) + offset), 2
                                        )
                                    send_event_async(endpoint, event_payload, video_id=vid)
                                    events_sent += 1

            if (now_wall - last_log_wall) >= 5.0:
                eff_fps = processed_idx / max(0.1, now_wall - start_wall)
                if scoreboard.ever_locked:
                    mode_tag = (
                        f"score={scoreboard.engine.confirmed_score}"
                        if (scoreboard.blue_box is not None and scoreboard.engine.confirmed_score is not None)
                        else "mode=pausa/entre-tiempo"
                    )
                else:
                    mode_tag = "mode=buscando-marcador"
                print(
                    f"[CLOUD HEARTBEAT] vid={vid} | t={video_ts:.1f}s | {eff_fps:.1f} fps | eventos={events_sent} | {mode_tag}",
                    flush=True,
                )
                last_log_wall = now_wall

        # Dar breve margen para que terminen los últimos hilos POST antes de cerrar el contenedor
        time.sleep(0.8)
        notify_worker_status(
            endpoint,
            "DONE",
            f"Análisis listo ({events_sent} técnicas en caché)",
            video_id=vid,
            revision=revision,
        )
        return {
            "status": "done",
            "videoId": vid,
            "eventsSent": events_sent,
            "clipsSaved": clips_saved_total,
            "processedFrames": processed_idx,
            "lastTimestamp": round(last_video_ts, 2),
        }
    except Exception as exc:
        msg = f"Error GPU worker: {exc}"
        print(f"[CLOUD ERROR] {msg}", file=sys.stderr, flush=True)
        notify_worker_status(endpoint, "ERROR", msg[:180], video_id=vid, revision=revision)
        return {"status": "error", "message": msg, "videoId": vid, "eventsSent": events_sent}
    finally:
        if reader is not None:
            reader.stop()
        if cap is not None:
            cap.release()


def main() -> int:
    args = parse_args()
    follow_remote = not args.no_follow

    if not args.url and not follow_remote:
        print("[ERROR] Debes indicar --url si usas --no-follow.", file=sys.stderr)
        return 1

    log_mirror: Optional[RemoteLogMirror] = None
    if args.endpoint and args.endpoint.startswith(("http://", "https://")):
        log_mirror = RemoteLogMirror(args.endpoint, source="BAT")
        log_mirror.start()

    stride = max(1, int(args.skip) + 1)
    effective_body_frames = (
        args.min_body_frames
        if args.min_body_frames is not None
        else max(2, math.ceil(MIN_FRAMES_BODY_KICK / stride))
    )
    effective_head_frames = (
        args.min_head_frames
        if args.min_head_frames is not None
        else max(2, math.ceil(MIN_FRAMES_HEAD_KICK / stride))
    )

    device = detect_compute_device(args.device)
    print(
        f"[INFO] Cargando modelo {args.model} en device={device} (skip={args.skip}, "
        f"min_body={effective_body_frames}, min_head={effective_head_frames})...",
        flush=True,
    )
    model = YOLO(args.model)
    crop_model = YOLO(args.crop_model) if args.crop_model else model
    # Sincronizar el último modelo entrenado en la nube (Supabase / GitHub Actions) antes de cargarlo
    if os.environ.get("TKD_DISABLE_AUTO_SUPABASE") != "1":
        try:
            import dataset_store

            store = dataset_store.SupabaseDatasetStore(timeout=6.0)
            if store.configured:
                if not store.sync_latest_model():
                    print("[SUPABASE] Modelo IA local ya está al día con la nube.", flush=True)
        except Exception as exc:
            print(f"[SUPABASE] No se pudo verificar modelo remoto al inicio (usando local): {exc}", flush=True)
    action_clf = action_net.ActionNetInference() if action_net is not None else None
    engine = TechniqueDetectorEngine(
        cooldown_sec=args.cooldown,
        kp_conf=args.kp_conf,
        min_head_frames=effective_head_frames,
        min_body_frames=effective_body_frames,
    )
    scoreboard = BroadcastScoreboardTracker(stable_frames=3, profile="AUTO")
    frame_buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=95)
    last_ocr_video_ts = -999.0
    combat_frames_without_scoreboard = 0
    local_events_sent = 0

    watcher: Optional[SessionWatcher] = None
    learner: Optional[object] = None
    local_dataset_dir = (
        str(continuous_learner.DEFAULT_LOCAL_DATASET_DIR) if continuous_learner is not None else None
    )
    applied_revision = 0
    if follow_remote:
        watcher = SessionWatcher(args.endpoint)
        existing = watcher.fetch_once()
        # Ignorar sesiones antiguas previas al arranque del worker para no comenzar
        # desfasado: solo arrancar cuando el usuario cargue un link o haga seek en web-hud.
        if existing and isinstance(existing.get("revision"), int):
            applied_revision = int(existing["revision"])
            print(
                f"[SYNC] Sesión previa en broker ignorada (rev={applied_revision}). "
                "Esperando que cargues un link en web-hud...",
                flush=True,
            )
        watcher.start()
        print(
            f"[SYNC] Escuchando cambios de URL y seek en {watcher.session_url}",
            flush=True,
        )
        if continuous_learner is not None and action_clf is not None:
            learner = continuous_learner.ContinuousFeedbackLearner(
                events_endpoint=args.endpoint,
                action_clf=action_clf,
                status_callback=lambda st, msg: notify_worker_status(
                    args.endpoint, st, msg, video_id=current_vid, revision=applied_revision
                ),
            )
            learner.start()

    cap: Optional[cv2.VideoCapture] = None
    is_live = False
    fps = 30.0
    start_sec = 0.0
    current_url = ""
    current_vid = ""

    if args.url:
        current_url = args.url
        current_vid = extract_video_id(args.url)
        start_sec = parse_start_seconds(args.url, args.start)
        try:
            cap, is_live, fps = open_video_source(
                current_url,
                start_sec,
                cookies_path=args.cookies_file,
                cookies_browser=args.cookies_browser,
            )
            if cap is not None:
                notify_worker_status(
                    args.endpoint,
                    "ANALYZING",
                    f"Worker local analizando {current_vid} desde t={start_sec:.0f}s",
                    video_id=current_vid,
                    revision=applied_revision,
                )
        except Exception as exc:
            print(f"[ERROR] No se pudo abrir --url inicial: {exc}", file=sys.stderr)
            if not follow_remote:
                return 1
    else:
        print(
            "[SYNC] Sin --url inicial. Carga un combate en web-hud para comenzar automáticamente...",
            flush=True,
        )

    frame_idx = 0
    processed_idx = 0
    start_wall = time.monotonic()
    live_clock_start = start_wall
    last_log_wall = start_wall
    last_wait_log = 0.0

    try:
        while True:
            # 1) Verificar si web-hud envió una nueva URL o un seek (adelantar/atrasar)
            if watcher is not None:
                remote = watcher.get_latest()
                if remote is not None:
                    rev = int(remote.get("revision") or 0)
                    if rev > applied_revision:
                        new_url = str(remote.get("url") or "").strip()
                        if new_url.startswith("modal-vol://"):
                            applied_revision = rev
                            continue
                        new_vid = str(remote.get("videoId") or "").strip() or extract_video_id(new_url)
                        new_profile = str(remote.get("scoreboardProfile") or "AUTO").strip().upper()
                        raw_start = remote.get("startSeconds")
                        new_start = (
                            float(raw_start)
                            if raw_start is not None
                            else parse_start_seconds(new_url)
                        )
                        new_start = max(0.0, new_start)
                        applied_revision = rev

                        same_video = bool(
                            cap is not None
                            and not is_live
                            and current_vid
                            and new_vid == current_vid
                        )
                        if same_video and cap is not None:
                            print(
                                f"[SYNC] Seek detectado en {new_vid} -> t={new_start:.2f}s (rev={rev})",
                                flush=True,
                            )
                            ok_seek = cap.set(cv2.CAP_PROP_POS_MSEC, new_start * 1000.0)
                            engine.reset()
                            scoreboard = BroadcastScoreboardTracker(stable_frames=3, profile=new_profile)
                            frame_buffer.clear()
                            last_ocr_video_ts = -999.0
                            combat_frames_without_scoreboard = 0
                            start_sec = new_start
                            frame_idx = 0
                            processed_idx = 0
                            start_wall = time.monotonic()
                            notify_worker_status(
                                args.endpoint,
                                "ANALYZING",
                                f"Worker local analizando {new_vid} desde t={new_start:.0f}s",
                                video_id=new_vid,
                                revision=rev,
                            )
                            if not ok_seek:
                                same_video = False

                        if not same_video and new_url:
                            print(
                                f"[SYNC] Cambiando video -> {new_vid} en t={new_start:.2f}s (rev={rev}, profile={new_profile})",
                                flush=True,
                            )
                            if cap is not None:
                                cap.release()
                                cap = None
                            try:
                                cap, is_live, fps = open_video_source(
                                    new_url,
                                    new_start,
                                    cookies_path=args.cookies_file,
                                    cookies_browser=args.cookies_browser,
                                )
                                current_url = new_url
                                current_vid = new_vid
                                start_sec = new_start
                                engine.reset()
                                scoreboard = BroadcastScoreboardTracker(stable_frames=3, profile=new_profile)
                                frame_buffer.clear()
                                last_ocr_video_ts = -999.0
                                combat_frames_without_scoreboard = 0
                                local_events_sent = 0
                                frame_idx = 0
                                processed_idx = 0
                                start_wall = time.monotonic()
                                live_clock_start = start_wall
                                last_log_wall = start_wall
                                if cap is not None:
                                    notify_worker_status(
                                        args.endpoint,
                                        "ANALYZING",
                                        f"Worker local analizando {current_vid} desde t={start_sec:.0f}s",
                                        video_id=current_vid,
                                        revision=rev,
                                    )
                                    print(
                                        f"[INFO] Procesando {current_vid} (FPS={fps:.1f}, inicio={start_sec:.2f}s, skip={args.skip}). "
                                        f"Enviando eventos a {args.endpoint}",
                                        flush=True,
                                    )
                            except Exception as exc:
                                print(
                                    f"[WARN] Error abriendo nuevo video ({new_url}): {exc}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                cap = None

            # 2) Si todavía no hay video activo, esperar sin consumir CPU
            if cap is None:
                if learner is not None and hasattr(learner, "set_busy"):
                    learner.set_busy(False)
                now_wall = time.monotonic()
                if (now_wall - last_wait_log) >= 8.0:
                    print("[SYNC] Esperando video desde web-hud...", flush=True)
                    last_wait_log = now_wall
                if args.show and (cv2.waitKey(50) & 0xFF == ord("q")):
                    print("[INFO] Ventana cerrada por el usuario.", flush=True)
                    break
                time.sleep(0.2)
                continue

            if learner is not None and hasattr(learner, "set_busy"):
                learner.set_busy(True)

            if args.skip > 0:
                for _ in range(args.skip):
                    if not cap.grab():
                        break
                    frame_idx += 1

            ok, frame = cap.read()
            if not ok or frame is None:
                if is_live and current_url:
                    print(
                        "[WARN] Pérdida de lectura en transmisión en vivo. Intentando reconexión HLS...",
                        flush=True,
                    )
                    cap.release()
                    cap, is_live, fps = reconnect_live_stream(
                        current_url,
                        cookies_path=args.cookies_file,
                        cookies_browser=args.cookies_browser,
                    )
                    if cap is not None:
                        continue
                    if not follow_remote:
                        break
                    print("[SYNC] Esperando nueva URL o seek desde web-hud...", flush=True)
                    continue

                print("[INFO] Fin del stream de video.", flush=True)
                cap.release()
                cap = None
                if not follow_remote:
                    break
                print("[SYNC] Esperando nueva URL o seek desde web-hud...", flush=True)
                continue

            frame_idx += 1
            processed_idx += 1
            if is_live:
                video_ts = round(time.monotonic() - live_clock_start, 2)
            else:
                pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
                if pos_msec and pos_msec > 0:
                    video_ts = pos_msec / 1000.0
                else:
                    video_ts = start_sec + (frame_idx / fps)

            frame_buffer.append((video_ts, frame))
            competitors: List[CompetitorCandidate] = []

            # 1) Lectura del marcador oficial (WT o Daedo Chile) cada 0.18s + buffer retroactivo 2.65s
            if scoreboard.available and (video_ts - last_ocr_video_ts) >= 0.18:
                last_ocr_video_ts = video_ts
                score_events = scoreboard.process_frame(frame, video_ts)
                if score_events:
                    lookback_sec = 5.2 if any(int(e.get("puntos") or 0) == 1 for e in score_events) else 2.65
                    retro_window = [
                        (ts_f, fr_f)
                        for ts_f, fr_f in frame_buffer
                        if (video_ts - lookback_sec) <= ts_f <= (video_ts - 0.10)
                    ]
                    refine_score_events_with_retro_window(
                        model=model,
                        window_frames=retro_window,
                        score_events=score_events,
                        confirmed_score=scoreboard.engine.confirmed_score,
                        action_clf=action_clf,
                        device=device,
                        conf=args.conf,
                        kp_conf=args.kp_conf,
                        pose_imgsz=480,
                        save_clips_dir=local_dataset_dir,
                        cloud_dataset_api=DEFAULT_CLOUD_DATASET_API,
                        video_id=current_vid,
                        scoreboard_engine=scoreboard.engine,
                        scoreboard_ts=video_ts,
                        feedback_learner=learner,
                    )
                for ev in score_events:
                    if args.offset != 0.0:
                        ev["timestampVideo"] = round(
                            max(0.0, float(ev["timestampVideo"]) + args.offset), 2
                        )
                    send_event_async(args.endpoint, ev, video_id=current_vid)
                    local_events_sent += 1

            # 2) Pose-only fallback solo si el perfil es POSE_ONLY o si en AUTO nunca apareció marcador tras combate sostenido
            if scoreboard.ever_locked:
                combat_frames_without_scoreboard = 0
            pose_fallback_active = (not scoreboard.available) or (
                scoreboard.profile == "AUTO"
                and not scoreboard.ever_locked
                and combat_frames_without_scoreboard >= 240
            )
            run_pose = pose_fallback_active or args.show or (not scoreboard.ever_locked and processed_idx % 6 == 0)

            if run_pose:
                results = model.predict(frame, conf=args.conf, imgsz=480, device=device, verbose=False)
                if results and len(results) > 0:
                    res = results[0]
                    if res.boxes is not None and res.keypoints is not None and len(res.boxes) > 0:
                        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
                        keypoints_data = res.keypoints.data.cpu().numpy()
                        competitors = select_and_classify_competitors(
                            frame, boxes_xyxy, keypoints_data, kp_conf=args.kp_conf
                        )
                        if not scoreboard.ever_locked and len(competitors) >= 2:
                            has_blue = any(c.blue_ratio >= 0.12 for c in competitors)
                            has_red = any(c.red_ratio >= 0.12 for c in competitors)
                            if has_blue and has_red:
                                combat_frames_without_scoreboard += 1
                        if not args.no_zoom and pose_fallback_active:
                            refine_wide_angle_keypoints(
                                crop_model, frame, competitors, conf=args.conf, device=device
                            )

                        for idx_c, comp in enumerate(competitors):
                            opp = competitors[1 - idx_c] if len(competitors) == 2 else None
                            has_contact = (
                                check_opponent_contact(comp, opp, kp_conf=args.kp_conf)
                                if pose_fallback_active
                                else True
                            )
                            event_payload = engine.update(
                                comp.label, comp.keypoints, video_ts, has_contact=has_contact
                            )
                            if event_payload is not None and pose_fallback_active:
                                if args.offset != 0.0:
                                    event_payload["timestampVideo"] = round(
                                        max(0.0, float(event_payload["timestampVideo"]) + args.offset), 2
                                    )
                                send_event_async(args.endpoint, event_payload, video_id=current_vid)
                                local_events_sent += 1

            now_wall = time.monotonic()
            if (now_wall - last_log_wall) >= 5.0:
                eff_fps = processed_idx / max(0.1, now_wall - start_wall)
                if scoreboard.ever_locked:
                    mode_tag = (
                        f"score={scoreboard.engine.confirmed_score}"
                        if (scoreboard.blue_box is not None and scoreboard.engine.confirmed_score is not None)
                        else "mode=pausa/entre-tiempo"
                    )
                else:
                    mode_tag = "mode=buscando-marcador"
                print(
                    f"[HEARTBEAT] vid={current_vid} | t={video_ts:.1f}s | {eff_fps:.1f} fps | eventos={local_events_sent} | {mode_tag}",
                    flush=True,
                )
                last_log_wall = now_wall

            if args.show:
                annotated = draw_debug_overlay(frame, competitors, engine, video_ts, args.kp_conf)
                cv2.imshow("TKD Stream PoC - Vision Worker", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Ventana cerrada por el usuario.", flush=True)
                    break
    except KeyboardInterrupt:
        print("\n[INFO] Detenido por el usuario (Ctrl+C).", flush=True)
    finally:
        if watcher is not None:
            watcher.stop()
        if learner is not None and hasattr(learner, "stop"):
            learner.stop()
        if log_mirror is not None:
            log_mirror.stop()
        if cap is not None:
            cap.release()
        if args.show:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
