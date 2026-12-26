"""
tkd-stream-poc | Red Neuronal Temporal (1D-CNN + BiGRU + Attention) y Motor Cinemático
para clasificar técnicas de Taekwondo WT sobre secuencias normalizadas de keypoints 2D.

- Entrada: secuencia variable de 17 keypoints COCO [N, 17, 3] -> remuestreada a [32, 60].
- Modelo: ~82K parámetros (~330 KB), inferencia < 1 ms en CPU (PyTorch o OpenVINO/ONNX).
- 100% gratis para entrenar (CPU local o Google Colab Free) y correr en Modal Free.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

# Índices COCO Pose (17 keypoints)
KP_NOSE = 0
KP_LEFT_SHOULDER = 5
KP_RIGHT_SHOULDER = 6
KP_LEFT_ELBOW = 7
KP_RIGHT_ELBOW = 8
KP_LEFT_WRIST = 9
KP_RIGHT_WRIST = 10
KP_LEFT_HIP = 11
KP_RIGHT_HIP = 12
KP_LEFT_KNEE = 13
KP_RIGHT_KNEE = 14
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16

SEQ_LEN = 32
FEATURE_DIM = 68

ACTION_CLASSES: Tuple[str, ...] = (
    "DIRECT_BODY",  # Patada directa al peto (+2)
    "DIRECT_HEAD",  # Patada directa a la cabeza (+3)
    "SPIN_BODY",    # Patada con giro al peto (+4)
    "SPIN_HEAD",    # Patada con giro a la cabeza (+5)
    "COMBO",        # Combinación rápida sin giro (+4/+5)
    "PUNCH",        # Puño al peto (+1)
)
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(ACTION_CLASSES)}

DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "tkd_action_net.pt"


@dataclass
class KinematicsAnalysis:
    impact_ts: float
    impact_frame_idx: int
    has_real_spin: bool
    spin_score: float
    peak_zone: str  # "HEAD", "BODY", "PUNCH", "UNKNOWN"
    distinct_kicks: int
    valid_frames: int
    max_ankle_above_hip: float
    max_ankle_above_shoulder: float
    max_wrist_ext: float = 0.0
    same_leg_chain: bool = False
    alternating_chain: bool = False
    height_change: str = "NONE"  # "BODY_TO_HEAD" | "HEAD_TO_BODY" | "NONE"
    mixed_spin_combo: bool = False
    active_leg_sequence: str = ""
    simultaneous_exchange: bool = False


def stabilize_competitor_sequences(
    chung_seq: np.ndarray,
    hong_seq: np.ndarray,
    kp_conf: float = 0.22,
    max_gap: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estabiliza las trayectorias temporales de CHUNG y HONG durante choques simultáneos o clinches:
    1) Detecta y corrige intercambios momentáneos de identidad CHUNG <-> HONG comparando continuidad
       espacial de torsos (evita falsos giros y confusiones en acciones simultáneas).
    2) Interpola linealmente oclusiones breves (1..3 frames) para que ni la cinemática ni
       TkdTemporalNet reciban huecos de ceros en medio de un giro o encadenamiento.
    """
    if (
        chung_seq is None
        or hong_seq is None
        or chung_seq.ndim != 3
        or hong_seq.ndim != 3
        or len(chung_seq) != len(hong_seq)
        or len(chung_seq) < 3
    ):
        return chung_seq, hong_seq

    c_out = chung_seq.copy().astype(np.float32)
    h_out = hong_seq.copy().astype(np.float32)
    n = len(c_out)

    def _torso_center(kps: np.ndarray) -> Optional[np.ndarray]:
        pts = [
            kps[idx, :2]
            for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP)
            if kps[idx, 2] >= kp_conf
        ]
        if not pts:
            return None
        return np.mean(pts, axis=0)

    def _torso_scale(kps: np.ndarray) -> float:
        sh = [kps[idx, :2] for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if kps[idx, 2] >= kp_conf]
        hp = [kps[idx, :2] for idx in (KP_LEFT_HIP, KP_RIGHT_HIP) if kps[idx, 2] >= kp_conf]
        if sh and hp:
            return max(24.0, float(np.linalg.norm(np.mean(hp, axis=0) - np.mean(sh, axis=0))))
        return 60.0

    # 1) Corrección de swaps momentáneos de identidad en clinches / cruces simultáneos
    prev_c = _torso_center(c_out[0])
    prev_h = _torso_center(h_out[0])
    for i in range(1, n):
        cur_c = _torso_center(c_out[i])
        cur_h = _torso_center(h_out[i])
        if prev_c is not None and prev_h is not None and cur_c is not None and cur_h is not None:
            keep_cost = float(np.linalg.norm(cur_c - prev_c) + np.linalg.norm(cur_h - prev_h))
            swap_cost = float(np.linalg.norm(cur_c - prev_h) + np.linalg.norm(cur_h - prev_c))
            scale = max(_torso_scale(c_out[i]), _torso_scale(h_out[i]))
            # Solo intercambiar si el cruce es claramente un swap de etiqueta HSV (ganancia espacial fuerte)
            if swap_cost + 0.55 * scale < keep_cost and swap_cost < 1.35 * scale:
                tmp = c_out[i].copy()
                c_out[i] = h_out[i]
                h_out[i] = tmp
                cur_c, cur_h = cur_h, cur_c
        if cur_c is not None:
            prev_c = cur_c
        if cur_h is not None:
            prev_h = cur_h

    # 2) Interpolación lineal de huecos breves de oclusión (1..max_gap frames) por keypoint
    def _fill_short_gaps(seq: np.ndarray) -> None:
        for joint in range(17):
            valid_idxs = [t for t in range(n) if seq[t, joint, 2] >= kp_conf]
            if len(valid_idxs) < 2:
                continue
            for a, b in zip(valid_idxs, valid_idxs[1:]):
                gap = b - a - 1
                if 1 <= gap <= max_gap:
                    p0 = seq[a, joint, :2]
                    p1 = seq[b, joint, :2]
                    c_interp = min(float(seq[a, joint, 2]), float(seq[b, joint, 2])) * 0.85
                    for t in range(a + 1, b):
                        alpha = (t - a) / float(b - a)
                        seq[t, joint, :2] = p0 * (1.0 - alpha) + p1 * alpha
                        seq[t, joint, 2] = max(float(seq[t, joint, 2]), c_interp)

    _fill_short_gaps(c_out)
    _fill_short_gaps(h_out)
    return c_out, h_out


@dataclass
class RefereeSignalAnalysis:
    """Análisis biomecánico del árbitro central para detectar gestos oficiales de Gam-jeom (falta)."""

    detected: bool = False
    gamjeom_signal: bool = False
    signal_type: str = "NONE"  # "RAISED_ARM" | "EXTENDED_POINT" | "NONE"
    signal_ts: float = 0.0
    pointed_competitor: Optional[str] = None
    max_wrist_above_shoulder: float = -1.0
    max_wrist_side_ext: float = 0.0
    raised_frames: int = 0
    extended_frames: int = 0
    valid_frames: int = 0


def _resample_sequence(kps_seq: np.ndarray, target_len: int = SEQ_LEN) -> np.ndarray:
    """Remuestrea [N, 17, 3] linealmente a [target_len, 17, 3]."""
    arr = np.asarray(kps_seq, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (17, 3) or arr.shape[0] == 0:
        return np.zeros((target_len, 17, 3), dtype=np.float32)
    n = arr.shape[0]
    if n == target_len:
        return arr.copy()
    if n == 1:
        return np.repeat(arr, target_len, axis=0)

    src_x = np.linspace(0.0, 1.0, n, dtype=np.float32)
    dst_x = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    flat = arr.reshape(n, -1)
    out = np.empty((target_len, flat.shape[1]), dtype=np.float32)
    for col in range(flat.shape[1]):
        out[:, col] = np.interp(dst_x, src_x, flat[:, col])
    return out.reshape(target_len, 17, 3)


def extract_sequence_features(
    kps_seq: np.ndarray,
    seq_len: int = SEQ_LEN,
    kp_conf: float = 0.20,
) -> np.ndarray:
    """
    Convierte una secuencia de poses [N, 17, 3] en un tensor invariante a cámara y escala
    de forma [seq_len, 68] (coordenadas normalizadas al torso + confianzas + 17 canales biomecánicos
    optimizados para giros, devoluciones de misma pierna, encadenamientos alternos y puños).
    """
    seq = _resample_sequence(kps_seq, seq_len)
    feats = np.zeros((seq_len, FEATURE_DIM), dtype=np.float32)

    prev_s_dx = 0.0
    prev_h_dx = 0.0
    prev_ankles = np.zeros((2, 2), dtype=np.float32)
    has_prev_ankles = False

    for t in range(seq_len):
        kps = seq[t]  # [17, 3]
        conf = np.clip(kps[:, 2], 0.0, 1.0)

        # Centro de referencia: punto medio de caderas (o hombros si las caderas no se ven)
        hip_pts = [kps[i, :2] for i in (KP_LEFT_HIP, KP_RIGHT_HIP) if conf[i] >= kp_conf]
        sh_pts = [kps[i, :2] for i in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if conf[i] >= kp_conf]

        if hip_pts:
            hip_center = np.mean(hip_pts, axis=0)
        elif sh_pts:
            hip_center = np.mean(sh_pts, axis=0) + np.array([0.0, 60.0], dtype=np.float32)
        else:
            valid_xy = kps[conf >= kp_conf, :2]
            if len(valid_xy) == 0:
                continue
            hip_center = np.mean(valid_xy, axis=0)

        if sh_pts:
            sh_center = np.mean(sh_pts, axis=0)
            torso_h = float(np.linalg.norm(hip_center - sh_center))
        else:
            sh_center = hip_center - np.array([0.0, 60.0], dtype=np.float32)
            torso_h = 0.0

        if torso_h < 12.0:
            valid_y = kps[conf >= kp_conf, 1]
            span = float(np.max(valid_y) - np.min(valid_y)) if len(valid_y) >= 2 else 120.0
            torso_h = max(20.0, span * 0.35)

        norm_xy = (kps[:, :2] - hip_center) / torso_h
        norm_xy = np.clip(norm_xy, -3.5, 3.5)
        # Poner en cero keypoints no confiables para no inyectar ruido de coordenadas (0, 0)
        norm_xy[conf < kp_conf] = 0.0

        # 1) 34 coordenadas normalizadas + 17 confianzas = 51 canales
        feats[t, :34] = norm_xy.reshape(-1)
        feats[t, 34:51] = conf

        # 2) 17 canales biomecánicos explícitos de Taekwondo WT
        # Nota: en coordenadas de imagen Y crece hacia abajo -> (-norm_y) es altura positiva hacia arriba
        l_ank_h = float(-norm_xy[KP_LEFT_ANKLE, 1]) if conf[KP_LEFT_ANKLE] >= kp_conf else -1.2
        r_ank_h = float(-norm_xy[KP_RIGHT_ANKLE, 1]) if conf[KP_RIGHT_ANKLE] >= kp_conf else -1.2
        max_ank_h = max(l_ank_h, r_ank_h)

        l_knee_h = float(-norm_xy[KP_LEFT_KNEE, 1]) if conf[KP_LEFT_KNEE] >= kp_conf else -0.7
        r_knee_h = float(-norm_xy[KP_RIGHT_KNEE, 1]) if conf[KP_RIGHT_KNEE] >= kp_conf else -0.7

        sh_y_norm = float(
            np.mean([-norm_xy[i, 1] for i in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if conf[i] >= kp_conf])
            if sh_pts
            else 1.0
        )
        max_ank_above_sh = max_ank_h - sh_y_norm

        if conf[KP_LEFT_SHOULDER] >= kp_conf and conf[KP_RIGHT_SHOULDER] >= kp_conf:
            s_dx = float(norm_xy[KP_RIGHT_SHOULDER, 0] - norm_xy[KP_LEFT_SHOULDER, 0])
        else:
            s_dx = prev_s_dx

        if conf[KP_LEFT_HIP] >= kp_conf and conf[KP_RIGHT_HIP] >= kp_conf:
            h_dx = float(norm_xy[KP_RIGHT_HIP, 0] - norm_xy[KP_LEFT_HIP, 0])
        else:
            h_dx = prev_h_dx

        s_dx_vel = s_dx - prev_s_dx
        h_dx_vel = h_dx - prev_h_dx
        prev_s_dx = s_dx
        prev_h_dx = h_dx

        cur_ankles = np.stack([norm_xy[KP_LEFT_ANKLE], norm_xy[KP_RIGHT_ANKLE]], axis=0)
        if has_prev_ankles:
            d_l = float(np.linalg.norm(cur_ankles[0] - prev_ankles[0])) if conf[KP_LEFT_ANKLE] >= kp_conf else 0.0
            d_r = float(np.linalg.norm(cur_ankles[1] - prev_ankles[1])) if conf[KP_RIGHT_ANKLE] >= kp_conf else 0.0
            ank_speed = min(3.0, max(d_l, d_r))
        else:
            d_l = 0.0
            d_r = 0.0
            ank_speed = 0.0
        prev_ankles = cur_ankles
        has_prev_ankles = True

        # Extensión de muñeca respecto al hombro (puño al peto)
        wrist_ext = 0.0
        for s_idx, w_idx in ((KP_LEFT_SHOULDER, KP_LEFT_WRIST), (KP_RIGHT_SHOULDER, KP_RIGHT_WRIST)):
            if conf[s_idx] >= kp_conf and conf[w_idx] >= kp_conf:
                wrist_ext = max(wrist_ext, float(np.linalg.norm(norm_xy[w_idx] - norm_xy[s_idx])))

        # Apertura horizontal entre tobillos (amplitud de la patada)
        if conf[KP_LEFT_ANKLE] >= kp_conf and conf[KP_RIGHT_ANKLE] >= kp_conf:
            ank_spread_x = abs(float(norm_xy[KP_LEFT_ANKLE, 0] - norm_xy[KP_RIGHT_ANKLE, 0]))
        else:
            ank_spread_x = 0.0

        # Orientación facial, inclinación de torso (patadas altas) y colapso de perfil (90° en giros)
        sh_x_norm = float((sh_center[0] - hip_center[0]) / torso_h)
        nose_x_norm = (
            float(norm_xy[KP_NOSE, 0] - sh_x_norm)
            if conf[KP_NOSE] >= kp_conf
            else 0.0
        )
        profile_collapse = max(0.0, 1.0 - min(1.0, abs(s_dx) * 1.4))

        feats[t, 51] = l_ank_h
        feats[t, 52] = r_ank_h
        feats[t, 53] = max_ank_above_sh
        feats[t, 54] = s_dx
        feats[t, 55] = h_dx
        feats[t, 56] = s_dx_vel
        feats[t, 57] = ank_speed
        feats[t, 58] = min(3.0, wrist_ext)
        feats[t, 59] = min(3.5, ank_spread_x)
        feats[t, 60] = l_knee_h
        feats[t, 61] = r_knee_h
        feats[t, 62] = min(3.0, d_l)
        feats[t, 63] = min(3.0, d_r)
        feats[t, 64] = h_dx_vel
        feats[t, 65] = float(np.clip(nose_x_norm, -2.0, 2.0))
        feats[t, 66] = float(np.clip(sh_x_norm, -2.0, 2.0))
        feats[t, 67] = profile_collapse

    return feats


def analyze_sequence_kinematics(
    kps_seq: np.ndarray,
    timestamps: List[float],
    opp_kps_seq: Optional[np.ndarray] = None,
    kp_conf: float = 0.22,
) -> KinematicsAnalysis:
    """
    Analiza una ventana retroactiva de alta frecuencia (~2.5s) para:
    1) Encontrar el frame y timestamp EXACTO del impacto real (elimina el desfase del gráfico TV).
    2) Verificar rotación real de hombros+caderas (evita etiquetar patadas directas como giros).
    3) Contar picos de patada separados para distinguir combinaciones rápidas (+2/+3 o +2/+2).
    """
    n = len(timestamps)
    fallback_ts = float(timestamps[-1]) if timestamps else 0.0
    if n == 0 or kps_seq is None or len(kps_seq) == 0:
        return KinematicsAnalysis(
            impact_ts=fallback_ts,
            impact_frame_idx=max(0, n - 1),
            has_real_spin=False,
            spin_score=0.0,
            peak_zone="UNKNOWN",
            distinct_kicks=0,
            valid_frames=0,
            max_ankle_above_hip=-1.0,
            max_ankle_above_shoulder=-1.0,
        )

    impact_scores = np.full(n, -999.0, dtype=np.float32)
    ankle_above_hip = np.full(n, -2.0, dtype=np.float32)
    ankle_above_sh = np.full(n, -2.0, dtype=np.float32)
    left_ank_hip = np.full(n, -2.0, dtype=np.float32)
    right_ank_hip = np.full(n, -2.0, dtype=np.float32)
    left_ank_sh = np.full(n, -2.0, dtype=np.float32)
    right_ank_sh = np.full(n, -2.0, dtype=np.float32)
    active_leg_arr: List[str] = [""] * n
    shoulder_dxs: List[Tuple[int, float]] = []
    hip_dxs: List[Tuple[int, float]] = []
    wrist_exts = np.zeros(n, dtype=np.float32)
    valid_frames = 0

    for i in range(n):
        kps = kps_seq[i]
        conf = kps[:, 2]
        sh_pts = [kps[idx, :2] for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if conf[idx] >= kp_conf]
        hip_pts = [kps[idx, :2] for idx in (KP_LEFT_HIP, KP_RIGHT_HIP) if conf[idx] >= kp_conf]
        if not sh_pts or not hip_pts:
            continue
        valid_frames += 1

        sh_c = np.mean(sh_pts, axis=0)
        hip_c = np.mean(hip_pts, axis=0)
        torso_h = max(18.0, float(np.linalg.norm(hip_c - sh_c)))

        if conf[KP_LEFT_SHOULDER] >= kp_conf and conf[KP_RIGHT_SHOULDER] >= kp_conf:
            shoulder_dxs.append((i, float(kps[KP_RIGHT_SHOULDER, 0] - kps[KP_LEFT_SHOULDER, 0]) / torso_h))
        if conf[KP_LEFT_HIP] >= kp_conf and conf[KP_RIGHT_HIP] >= kp_conf:
            hip_dxs.append((i, float(kps[KP_RIGHT_HIP, 0] - kps[KP_LEFT_HIP, 0]) / torso_h))

        # Evaluar tobillos del atacante por separado (pierna izquierda vs derecha) + cercanía al rival
        opp_torso = None
        if opp_kps_seq is not None and i < len(opp_kps_seq):
            okps = opp_kps_seq[i]
            opts = [
                okps[idx, :2]
                for idx in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP)
                if okps[idx, 2] >= kp_conf
            ]
            if opts:
                opp_torso = np.mean(opts, axis=0)

        best_ank_hip = -2.0
        best_ank_sh = -2.0
        best_frame_score = -2.0
        best_leg = ""
        for a_idx, leg_name in ((KP_LEFT_ANKLE, "L"), (KP_RIGHT_ANKLE, "R")):
            if conf[a_idx] < kp_conf:
                continue
            ax, ay = float(kps[a_idx, 0]), float(kps[a_idx, 1])
            rel_hip = (float(hip_c[1]) - ay) / torso_h  # >0 = tobillo sobre cadera
            rel_sh = (float(sh_c[1]) - ay) / torso_h    # >0 = tobillo sobre hombro
            if leg_name == "L":
                left_ank_hip[i] = rel_hip
                left_ank_sh[i] = rel_sh
            else:
                right_ank_hip[i] = rel_hip
                right_ank_sh[i] = rel_sh

            if rel_hip > best_ank_hip:
                best_ank_hip = rel_hip
                best_leg = leg_name
            best_ank_sh = max(best_ank_sh, rel_sh)

            prox_bonus = 0.0
            if opp_torso is not None:
                dist_opp = float(np.linalg.norm(np.array([ax, ay]) - opp_torso)) / torso_h
                if dist_opp <= 1.8:
                    prox_bonus = max(0.0, 1.8 - dist_opp) * 0.75
            age_from_end = max(0.0, float(timestamps[-1]) - float(timestamps[i]))
            recency_bonus = 0.22 if (0.35 <= age_from_end <= 1.85) else 0.0
            best_frame_score = max(best_frame_score, rel_hip + prox_bonus + recency_bonus)

        # Evaluar extensión de puño si las piernas no suben
        w_ext = 0.0
        for s_idx, w_idx in ((KP_LEFT_SHOULDER, KP_LEFT_WRIST), (KP_RIGHT_SHOULDER, KP_RIGHT_WRIST)):
            if conf[s_idx] >= kp_conf and conf[w_idx] >= kp_conf:
                w_ext = max(w_ext, float(np.linalg.norm(kps[w_idx, :2] - kps[s_idx, :2])) / torso_h)
        wrist_exts[i] = w_ext

        ankle_above_hip[i] = best_ank_hip
        ankle_above_sh[i] = best_ank_sh
        active_leg_arr[i] = best_leg
        impact_scores[i] = best_frame_score

    if valid_frames == 0:
        return KinematicsAnalysis(
            impact_ts=fallback_ts,
            impact_frame_idx=max(0, n - 1),
            has_real_spin=False,
            spin_score=0.0,
            peak_zone="UNKNOWN",
            distinct_kicks=0,
            valid_frames=0,
            max_ankle_above_hip=-1.0,
            max_ankle_above_shoulder=-1.0,
        )

    impact_idx = int(np.argmax(impact_scores))
    impact_ts = float(timestamps[impact_idx])
    max_hip = float(np.max(ankle_above_hip))
    max_sh = float(np.max(ankle_above_sh))

    # Extraer picos reales por CADA pierna de forma independiente (evita fusionar patadas
    # encadenadas rápidas L <-> R en una meseta única) y filtrar micro-jitter YOLO:
    # - Misma pierna (devolución / doble patada): separación >= 0.25s Y valle real (drop >= 0.16)
    #   o cambio claro de altura (peto <-> cabeza).
    # - Encadenada alterna (izq <-> der): separación >= 0.18s entre piernas distintas.
    raw_leg_peaks: List[Tuple[int, float, str, str, float]] = []  # (idx, ts, leg, zone, height)
    for leg_name, hip_arr, sh_arr in (("L", left_ank_hip, left_ank_sh), ("R", right_ank_hip, right_ank_sh)):
        leg_peaks: List[Tuple[int, float, str, str, float]] = []
        for i in range(n):
            h_val = float(hip_arr[i])
            if h_val < 0.08:
                continue
            is_local_max = (i == 0 or h_val >= float(hip_arr[i - 1])) and (
                i == n - 1 or h_val >= float(hip_arr[i + 1])
            )
            if not is_local_max:
                continue
            ts_i = float(timestamps[i])
            zone_i = "HEAD" if float(sh_arr[i]) >= -0.06 else "BODY"
            if leg_peaks:
                prev_idx, prev_ts, _, prev_zone, prev_h = leg_peaks[-1]
                dt_prev = ts_i - prev_ts
                if dt_prev < 0.25:
                    if h_val > prev_h:
                        leg_peaks[-1] = (i, ts_i, leg_name, zone_i, h_val)
                    continue
                valley = float(np.min(hip_arr[prev_idx : i + 1])) if i > prev_idx else h_val
                drop = min(prev_h, h_val) - valley
                changed_zone = zone_i != prev_zone and abs(h_val - prev_h) >= 0.18
                if drop < 0.16 and not changed_zone:
                    if h_val > prev_h:
                        leg_peaks[-1] = (i, ts_i, leg_name, zone_i, h_val)
                    continue
            leg_peaks.append((i, ts_i, leg_name, zone_i, h_val))
        raw_leg_peaks.extend(leg_peaks)

    raw_leg_peaks.sort(key=lambda p: p[1])
    kick_peaks: List[Tuple[int, float, str, str]] = []
    for idx_i, ts_i, leg_i, zone_i, h_i in raw_leg_peaks:
        if kick_peaks:
            prev_idx, prev_ts, prev_leg, _ = kick_peaks[-1]
            dt_prev = ts_i - prev_ts
            min_sep = 0.25 if prev_leg == leg_i else 0.18
            if dt_prev < min_sep:
                prev_h = float(left_ank_hip[prev_idx] if prev_leg == "L" else right_ank_hip[prev_idx])
                if h_i > prev_h:
                    kick_peaks[-1] = (idx_i, ts_i, leg_i, zone_i)
                continue
        kick_peaks.append((idx_i, ts_i, leg_i, zone_i))

    distinct_kicks = len(kick_peaks)
    same_leg_chain = False
    alternating_chain = False
    height_change = "NONE"
    active_leg_seq = "->".join(p[2] for p in kick_peaks[:4])

    if len(kick_peaks) >= 2:
        for p1, p2 in zip(kick_peaks, kick_peaks[1:]):
            dt = p2[1] - p1[1]
            if dt <= 1.45:
                if p1[2] == p2[2]:
                    same_leg_chain = True
                else:
                    alternating_chain = True
                if p1[3] == "BODY" and p2[3] == "HEAD":
                    height_change = "BODY_TO_HEAD"
                elif p1[3] == "HEAD" and p2[3] == "BODY" and height_change == "NONE":
                    height_change = "HEAD_TO_BODY"

    # Detección robusta de giro real de torso (180°/360°) evaluada alrededor de CADA pico de patada
    # (captura tanto giros puros Dwit/Momdollyo como combos directa + giro en el 2º golpe).
    def _measure_inversion_around(
        dx_series: List[Tuple[int, float]],
        center_ts: float,
    ) -> Tuple[bool, float]:
        local_vals = [
            val
            for idx, val in dx_series
            if (center_ts - 0.85) <= timestamps[idx] <= (center_ts + 0.45)
        ]
        if len(local_vals) < 4:
            return False, 0.0
        # Filtro mediana de 3 puntos para anular swaps aislados de 1 frame
        smoothed: List[float] = []
        for k in range(len(local_vals)):
            lo = max(0, k - 1)
            hi = min(len(local_vals), k + 2)
            smoothed.append(float(np.median(local_vals[lo:hi])))
        mn, mx = min(smoothed), max(smoothed)
        sweep = mx - mn
        cum_path = sum(abs(b - a) for a, b in zip(smoothed, smoothed[1:]))
        passed_profile = min(abs(v) for v in smoothed) <= 0.14
        # Inversión real 180°/360° o barrido rotacional acumulado con colapso de perfil (Dwit Chagi lateral)
        flipped = (
            (mn <= -0.15 and mx >= 0.15 and sweep >= 0.48)
            or (mn <= -0.10 and mx >= 0.10 and passed_profile and cum_path >= 0.85)
        )
        score = min(1.0, max(0.0, (sweep - 0.22) / 0.72)) if (mn < -0.09 and mx > 0.09) else 0.0
        if passed_profile and cum_path >= 0.85 and (mn < -0.09 and mx > 0.09):
            score = max(score, min(1.0, (cum_path - 0.45) / 0.90))
        return flipped, score

    spin_centers = [p[1] for p in kick_peaks] if kick_peaks else [impact_ts]
    best_sh_flip, best_sh_score = False, 0.0
    best_hip_flip, best_hip_score = False, 0.0
    best_spin_score = 0.0
    for center_t in spin_centers:
        sf, ss = _measure_inversion_around(shoulder_dxs, center_t)
        hf, hs = _measure_inversion_around(hip_dxs, center_t)
        sc = 0.55 * ss + 0.45 * hs
        if sc >= best_spin_score:
            best_spin_score = sc
            best_sh_flip, best_sh_score = sf, ss
            best_hip_flip, best_hip_score = hf, hs

    spin_score = round(best_spin_score, 3)
    # Solo considerar giro real si efectivamente hubo una patada (tobillo elevado >= 0.02)
    has_real_spin = bool(
        max_hip >= 0.02
        and (
            (best_sh_flip and (best_hip_flip or best_hip_score >= 0.28))
            or (best_hip_flip and best_sh_score >= 0.32)
            or (best_sh_flip and best_sh_score >= 0.74)
        )
    )
    mixed_spin_combo = bool(distinct_kicks >= 2 and has_real_spin)

    # Detección de intercambio simultáneo: el rival también lanza patada o puño en ±0.45s del impacto
    simultaneous_exchange = False
    if opp_kps_seq is not None and len(opp_kps_seq) == n:
        opp_active_frames = 0
        for i in range(n):
            if abs(float(timestamps[i]) - impact_ts) > 0.45:
                continue
            okps = opp_kps_seq[i]
            oconf = okps[:, 2]
            osh = [okps[j, :2] for j in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if oconf[j] >= kp_conf]
            ohp = [okps[j, :2] for j in (KP_LEFT_HIP, KP_RIGHT_HIP) if oconf[j] >= kp_conf]
            if not osh or not ohp:
                continue
            osh_c = np.mean(osh, axis=0)
            ohp_c = np.mean(ohp, axis=0)
            o_torso = max(18.0, float(np.linalg.norm(ohp_c - osh_c)))
            opp_kicking = any(
                oconf[a] >= kp_conf and ((float(ohp_c[1]) - float(okps[a, 1])) / o_torso) >= 0.08
                for a in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE)
            )
            opp_punching = any(
                oconf[s] >= kp_conf
                and oconf[w] >= kp_conf
                and (float(np.linalg.norm(okps[w, :2] - okps[s, :2])) / o_torso) >= 0.85
                for s, w in ((KP_LEFT_SHOULDER, KP_LEFT_WRIST), (KP_RIGHT_SHOULDER, KP_RIGHT_WRIST))
            )
            if opp_kicking or opp_punching:
                opp_active_frames += 1
        simultaneous_exchange = opp_active_frames >= 2

    max_wrist = float(np.max(wrist_exts)) if len(wrist_exts) > 0 else 0.0
    if max_sh >= -0.05:
        peak_zone = "HEAD"
    elif max_hip >= 0.02:
        peak_zone = "BODY"
    elif max_wrist >= 0.85:
        peak_zone = "PUNCH"
    else:
        peak_zone = "UNKNOWN"

    return KinematicsAnalysis(
        impact_ts=round(impact_ts, 2),
        impact_frame_idx=impact_idx,
        has_real_spin=has_real_spin,
        spin_score=spin_score,
        peak_zone=peak_zone,
        distinct_kicks=distinct_kicks,
        valid_frames=valid_frames,
        max_ankle_above_hip=round(max_hip, 3),
        max_ankle_above_shoulder=round(max_sh, 3),
        max_wrist_ext=round(max_wrist, 3),
        same_leg_chain=same_leg_chain,
        alternating_chain=alternating_chain,
        height_change=height_change,
        mixed_spin_combo=mixed_spin_combo,
        active_leg_sequence=active_leg_seq,
        simultaneous_exchange=simultaneous_exchange,
    )


def analyze_referee_gamjeom_signal(
    ref_seq: np.ndarray,
    timestamps: List[float],
    chung_seq: Optional[np.ndarray] = None,
    hong_seq: Optional[np.ndarray] = None,
    kp_conf: float = 0.25,
) -> RefereeSignalAnalysis:
    """
    Analiza la postura del árbitro central sobre la ventana previa al punto para detectar
    gestos oficiales de penalización (Gam-jeom / Kal-yeo):
      - RAISED_ARM: muñeca claramente por encima de la línea de los hombros (señal clásica de Gam-jeom).
      - EXTENDED_POINT: brazo estirado lateralmente señalando al infractor / deteniendo el combate.
    Exige que el árbitro esté de pie (pies abajo, no pateando) para evitar falsos positivos.
    """
    n = len(timestamps)
    if n == 0 or ref_seq is None or len(ref_seq) != n:
        return RefereeSignalAnalysis()

    valid_frames = 0
    raised_frames = 0
    extended_frames = 0
    max_w_up = -1.0
    max_w_side = 0.0
    best_ts = float(timestamps[-1])
    best_signal_score = -1.0
    point_votes: Dict[str, int] = {"CHUNG": 0, "HONG": 0}

    def _mean_x(seq_arr: Optional[np.ndarray], idx: int) -> Optional[float]:
        if seq_arr is None or idx >= len(seq_arr):
            return None
        k = seq_arr[idx]
        xs = [float(k[j, 0]) for j in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_HIP, KP_RIGHT_HIP) if k[j, 2] >= kp_conf]
        return float(np.mean(xs)) if xs else None

    for i in range(n):
        kps = ref_seq[i]
        sh_pts = [kps[j, :2] for j in (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER) if kps[j, 2] >= kp_conf]
        hip_pts = [kps[j, :2] for j in (KP_LEFT_HIP, KP_RIGHT_HIP) if kps[j, 2] >= kp_conf]
        if not sh_pts or not hip_pts:
            continue

        sh_x = float(np.mean([p[0] for p in sh_pts]))
        sh_y = float(np.mean([p[1] for p in sh_pts]))
        hip_y = float(np.mean([p[1] for p in hip_pts]))
        torso_h = max(12.0, abs(hip_y - sh_y))

        # Asegurar postura de pie (descarta por seguridad si por error se coló un atleta pateando)
        ankle_ys = [float(kps[j, 1]) for j in (KP_LEFT_ANKLE, KP_RIGHT_ANKLE) if kps[j, 2] >= kp_conf]
        if ankle_ys and ((hip_y - min(ankle_ys)) / torso_h) > -0.05:
            continue

        valid_frames += 1

        frame_w_up = -2.0
        frame_w_side = 0.0
        point_dx = 0.0
        for wi, ei in ((KP_LEFT_WRIST, KP_LEFT_ELBOW), (KP_RIGHT_WRIST, KP_RIGHT_ELBOW)):
            if kps[wi, 2] < kp_conf:
                continue
            wx, wy = float(kps[wi, 0]), float(kps[wi, 1])
            w_up = (sh_y - wy) / torso_h
            w_side = abs(wx - sh_x) / torso_h
            # Si hay codo visible, verificar extensión real del brazo (evitar mano doblada junto al rostro)
            elbow_ok = True
            if kps[ei, 2] >= kp_conf:
                ex, ey = float(kps[ei, 0]), float(kps[ei, 1])
                arm_reach = float(np.hypot(wx - sh_x, wy - sh_y)) / torso_h
                forearm_len = float(np.hypot(wx - ex, wy - ey)) / torso_h
                elbow_ok = arm_reach >= 0.55 and forearm_len >= 0.18
            if not elbow_ok:
                continue
            if w_up > frame_w_up:
                frame_w_up = w_up
            if w_side > frame_w_side:
                frame_w_side = w_side
                point_dx = wx - sh_x

        if frame_w_up > max_w_up:
            max_w_up = frame_w_up
        if frame_w_side > max_w_side:
            max_w_side = frame_w_side

        is_raised = frame_w_up >= 0.15
        is_extended = frame_w_side >= 0.90 and frame_w_up >= -0.45
        if is_raised:
            raised_frames += 1
        if is_extended:
            extended_frames += 1

        if is_raised or is_extended:
            sig_score = (frame_w_up + 1.0) + 0.5 * frame_w_side
            if sig_score > best_signal_score:
                best_signal_score = sig_score
                best_ts = float(timestamps[i])
            if abs(point_dx) >= 0.45 * torso_h:
                cx_chung = _mean_x(chung_seq, i)
                cx_hong = _mean_x(hong_seq, i)
                if cx_chung is not None and cx_hong is not None:
                    d_chung = cx_chung - sh_x
                    d_hong = cx_hong - sh_x
                    # Si un competidor está en el mismo lado al que apunta la muñeca y el otro no
                    if (point_dx * d_chung) > 0 and (point_dx * d_hong) <= 0:
                        point_votes["CHUNG"] += 1
                    elif (point_dx * d_hong) > 0 and (point_dx * d_chung) <= 0:
                        point_votes["HONG"] += 1

    if valid_frames == 0:
        return RefereeSignalAnalysis()

    raised_confirmed = raised_frames >= 2 or max_w_up >= 0.45
    extended_confirmed = extended_frames >= 2 and max_w_side >= 0.92
    gamjeom_signal = bool(raised_confirmed or extended_confirmed)
    signal_type = "RAISED_ARM" if raised_confirmed else ("EXTENDED_POINT" if extended_confirmed else "NONE")

    pointed: Optional[str] = None
    if point_votes["CHUNG"] > point_votes["HONG"] and point_votes["CHUNG"] >= 2:
        pointed = "CHUNG"
    elif point_votes["HONG"] > point_votes["CHUNG"] and point_votes["HONG"] >= 2:
        pointed = "HONG"

    return RefereeSignalAnalysis(
        detected=True,
        gamjeom_signal=gamjeom_signal,
        signal_type=signal_type,
        signal_ts=round(best_ts, 2),
        pointed_competitor=pointed,
        max_wrist_above_shoulder=round(max_w_up, 3),
        max_wrist_side_ext=round(max_w_side, 3),
        raised_frames=raised_frames,
        extended_frames=extended_frames,
        valid_frames=valid_frames,
    )


if nn is not None:

    class TkdTemporalNet(nn.Module):
        """
        Red Neuronal Temporal v2 (Multi-Scale 1D-CNN k=3/5/7 + Squeeze-Excitation +
        BiGRU 2 capas + Multi-Head Temporal Attention Pooling).
        ~210K parámetros (~840 KB), inferencia ~1 ms en CPU.
        Optimizada para distinguir giros 180°/360°, combos encadenados y choques simultáneos.
        """

        def __init__(
            self,
            in_features: int = FEATURE_DIM,
            num_classes: int = len(ACTION_CLASSES),
            dropout: float = 0.22,
        ):
            super().__init__()
            self.conv3 = nn.Sequential(
                nn.Conv1d(in_features, 32, kernel_size=3, padding=1),
                nn.BatchNorm1d(32),
                nn.GELU(),
            )
            self.conv5 = nn.Sequential(
                nn.Conv1d(in_features, 32, kernel_size=5, padding=2),
                nn.BatchNorm1d(32),
                nn.GELU(),
            )
            self.conv7 = nn.Sequential(
                nn.Conv1d(in_features, 32, kernel_size=7, padding=3),
                nn.BatchNorm1d(32),
                nn.GELU(),
            )
            # Squeeze-and-Excitation para ponderar canales cinemáticos clave (giro vs pierna vs puño)
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool1d(1),
                nn.Conv1d(96, 24, kernel_size=1),
                nn.GELU(),
                nn.Conv1d(24, 96, kernel_size=1),
                nn.Sigmoid(),
            )
            self.conv_fuse = nn.Sequential(
                nn.Conv1d(96, 96, kernel_size=3, padding=1),
                nn.BatchNorm1d(96),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.bigru = nn.GRU(
                input_size=96,
                hidden_size=64,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=dropout,
            )
            # Atención temporal dual (captura tanto el instante de impacto como el giro/recámara previa)
            self.attn_a = nn.Sequential(
                nn.Linear(128, 48),
                nn.Tanh(),
                nn.Linear(48, 1),
            )
            self.attn_b = nn.Sequential(
                nn.Linear(128, 48),
                nn.Tanh(),
                nn.Linear(48, 1),
            )
            self.head = nn.Sequential(
                nn.Linear(256, 80),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(80, num_classes),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: [B, T, F] -> [B, F, T] para Conv1d
            xt = x.transpose(1, 2)
            h = torch.cat([self.conv3(xt), self.conv5(xt), self.conv7(xt)], dim=1)
            h = h * self.se(h)
            h = self.conv_fuse(h) + h
            seq_out, _ = self.bigru(h.transpose(1, 2))  # [B, T, 128]
            wa = torch.softmax(self.attn_a(seq_out), dim=1)
            wb = torch.softmax(self.attn_b(seq_out), dim=1)
            pooled_a = torch.sum(seq_out * wa, dim=1)
            pooled_b = torch.sum(seq_out * wb, dim=1)
            return self.head(torch.cat([pooled_a, pooled_b], dim=1))


class ActionNetInference:
    """
    Wrapper ligero de inferencia (< 1 ms en CPU) para TkdTemporalNet (.pt o .onnx vía OpenVINO).
    """

    def __init__(self, model_path: Optional[str] = None):
        self.model_path: Optional[Path] = None
        self.backend: str = "disabled"
        self._pt_model = None
        self._ov_compiled = None
        self._load(model_path)

    def _load(self, explicit_path: Optional[str]) -> None:
        candidates: List[Path] = []
        if explicit_path:
            candidates.append(Path(explicit_path))
        env_path = os.environ.get("TKD_ACTION_NET_PATH", "").strip()
        if env_path:
            candidates.append(Path(env_path))
        candidates.extend(
            [
                DEFAULT_MODEL_PATH.with_suffix(".onnx"),
                DEFAULT_MODEL_PATH,
                Path("/root/models/tkd_action_net.onnx"),
                Path("/root/models/tkd_action_net.pt"),
            ]
        )

        for cand in candidates:
            try:
                if not cand.is_file():
                    continue
            except OSError:
                continue
            if cand.suffix.lower() == ".onnx":
                try:
                    import openvino as ov

                    core = ov.Core()
                    self._ov_compiled = core.compile_model(str(cand), "CPU")
                    self.model_path = cand
                    self.backend = "openvino-onnx"
                    print(f"[ACTION-NET] Red neuronal temporal cargada ({self.backend}): {cand}", flush=True)
                    return
                except Exception:
                    continue
            if cand.suffix.lower() == ".pt" and torch is not None and nn is not None:
                try:
                    ckpt = torch.load(str(cand), map_location="cpu", weights_only=True)
                    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
                    net = TkdTemporalNet()
                    net.load_state_dict(state_dict)
                    net.eval()
                    self._pt_model = net
                    self.model_path = cand
                    self.backend = "pytorch-cpu"
                    print(f"[ACTION-NET] Red neuronal temporal cargada ({self.backend}): {cand}", flush=True)
                    return
                except Exception as exc:
                    print(f"[ACTION-NET] Aviso: no se pudo cargar {cand}: {exc}", flush=True)

    @property
    def available(self) -> bool:
        return self._pt_model is not None or self._ov_compiled is not None

    def reload(self, model_path: Optional[str] = None) -> bool:
        """Recarga los pesos entrenados en caliente (hot-reload) sin reiniciar el worker."""
        target = model_path or (str(self.model_path) if self.model_path is not None else None)
        self._pt_model = None
        self._ov_compiled = None
        self._load(target)
        return self.available

    def predict(self, kps_seq: np.ndarray) -> Optional[Tuple[str, float, Dict[str, float]]]:
        """Devuelve (clase_predicha, confianza, probs_dict) en < 1 ms."""
        if not self.available:
            return None
        feats = extract_sequence_features(kps_seq, SEQ_LEN)
        batch = feats[None, :, :]  # [1, 32, 60]

        if self._ov_compiled is not None:
            logits = np.asarray(self._ov_compiled([batch])[0][0], dtype=np.float32)
        elif self._pt_model is not None and torch is not None:
            with torch.inference_mode():
                tensor = torch.from_numpy(batch)
                logits = self._pt_model(tensor)[0].cpu().numpy()
        else:
            return None

        logits = logits - float(np.max(logits))
        exp = np.exp(logits)
        probs = exp / float(np.sum(exp))
        best_idx = int(np.argmax(probs))
        probs_map = {ACTION_CLASSES[i]: round(float(probs[i]), 3) for i in range(len(ACTION_CLASSES))}
        return ACTION_CLASSES[best_idx], float(probs[best_idx]), probs_map


def resolve_technique_classification(
    delta: int,
    new_total: int,
    competitor: str,
    kinematics: Optional[KinematicsAnalysis],
    neural_pred: Optional[Tuple[str, float, Dict[str, float]]],
    gamjeom_active: bool = False,
    gamjeom_delta: int = 0,
    opponent_gamjeom_total: Optional[int] = None,
    referee_signal: Optional[RefereeSignalAnalysis] = None,
    recent_spin_bonus_candidate: bool = False,
    simultaneous_exchange: bool = False,
) -> Tuple[str, str]:
    """
    Fusión completa entre marcador oficial WT/Daedo (delta 1..6), contador Gam-jeom del rival,
    señal gestual del árbitro central, red neuronal temporal (TkdTemporalNet v2) y cinemática avanzada:
      - Intercambios simultáneos (ambos atletas atacando o puntuando en el mismo cruce).
      - Giros reales (incluyendo Dwit Chagui lateral, 360° y bono técnico +2 dividido de Daedo).
      - Acciones complejas: devolución con la misma pierna, cambios de altura (peto ↔ cabeza),
        patadas encadenadas alternas y giros mezclados en combinación.
    """
    opponent = "HONG" if competitor == "CHUNG" else "CHUNG"
    probs_map = neural_pred[2] if neural_pred is not None else {}

    has_kin_spin = bool(kinematics is not None and kinematics.has_real_spin)
    spin_score = kinematics.spin_score if kinematics is not None else 0.0
    valid_pose = bool(kinematics is not None and kinematics.valid_frames >= 4)
    same_leg_chain = bool(kinematics is not None and kinematics.same_leg_chain)
    alternating_chain = bool(kinematics is not None and kinematics.alternating_chain)
    height_change = kinematics.height_change if kinematics is not None else "NONE"
    mixed_spin_combo = bool(kinematics is not None and kinematics.mixed_spin_combo)
    is_simultaneous = bool(
        simultaneous_exchange or (kinematics is not None and kinematics.simultaneous_exchange)
    )
    sim_prefix = "Intercambio simultáneo · " if is_simultaneous else ""
    gj_delta = max(int(gamjeom_delta), 1 if gamjeom_active else 0)
    gj_total = opponent_gamjeom_total
    ref_gamjeom = bool(referee_signal is not None and referee_signal.gamjeom_signal)
    ref_tag = (
        "brazo levantado del árbitro"
        if (referee_signal is not None and referee_signal.signal_type == "RAISED_ARM")
        else "señal del árbitro"
    )

    def _gj_alert_suffix() -> str:
        if gj_total is not None and gj_total >= 5:
            return f" ¡5ª falta ({opponent} 5/5): descalificación y round ganado por {competitor}!"
        if gj_total == 4:
            return f" ¡Alerta: {opponent} suma 4/5 faltas, una más y pierde el round!"
        if gj_total is not None and gj_total >= 1:
            return f" ({opponent} acumula {gj_total}/5 faltas)."
        return ""

    # Fusión Neural-First (TkdTemporalNet manda cuando tiene alta confianza, respaldada por cinemática)
    p_spin = float(probs_map.get("SPIN_HEAD", 0.0) + probs_map.get("SPIN_BODY", 0.0))
    p_combo = float(probs_map.get("COMBO", 0.0))
    p_direct = float(probs_map.get("DIRECT_HEAD", 0.0) + probs_map.get("DIRECT_BODY", 0.0))
    p_non_spin = p_combo + p_direct
    nn_spin_ratio = p_spin / (p_spin + p_non_spin) if (p_spin + p_non_spin) > 1e-6 else 0.0
    nn_says_direct = bool(neural_pred is not None and p_direct >= 0.62 and p_spin < 0.25)
    nn_says_combo = bool(neural_pred is not None and p_combo >= 0.55)
    spin_confirmed = bool(
        not nn_says_direct
        and (
            (has_kin_spin and (neural_pred is None or nn_spin_ratio >= 0.35))
            or (nn_spin_ratio >= 0.75 and spin_score >= 0.35)
        )
    )

    p_head = float(probs_map.get("DIRECT_HEAD", 0.0) + probs_map.get("SPIN_HEAD", 0.0))
    p_body_combo = float(
        probs_map.get("DIRECT_BODY", 0.0)
        + probs_map.get("COMBO", 0.0)
        + probs_map.get("PUNCH", 0.0)
    )
    nn_head_ratio = p_head / (p_head + p_body_combo) if (p_head + p_body_combo) > 1e-6 else 0.5
    ankle_near_head = bool(
        kinematics is not None
        and (kinematics.peak_zone == "HEAD" or kinematics.max_ankle_above_shoulder >= -0.15)
    )
    clear_punch_motion = bool(
        kinematics is not None
        and kinematics.valid_frames >= 4
        and kinematics.max_wrist_ext >= 0.78
        and kinematics.max_ankle_above_hip < 0.12
    )

    if delta == 1:
        if gj_delta >= 1:
            ref_confirm = f" confirmada por {ref_tag} y marcador oficial" if ref_gamjeom else ""
            return (
                "Gam-jeom del rival",
                f"Penalización (Gam-jeom) a {opponent}{ref_confirm}: suma +1 punto oficial para {competitor} "
                f"(marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if ref_gamjeom and not clear_punch_motion:
            return (
                "Gam-jeom del rival",
                f"Penalización (Gam-jeom) a {opponent} detectada por {ref_tag} en video: suma +1 punto oficial "
                f"para {competitor} (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if clear_punch_motion:
            return (
                "Puño al peto",
                f"Golpe recto de puño al protector (+1 pt) confirmado en video y marcador oficial "
                f"(marcador: {new_total}).",
            )
        return (
            "Falta (Gam-jeom) o puño",
            f"Suma +1 punto oficial para {competitor} por penalización al rival (Gam-jeom) o "
            f"golpe de puño al peto (marcador: {new_total}).",
        )

    if delta == 2:
        if gj_delta >= 2:
            ref_confirm = f" ({ref_tag} confirmada)" if ref_gamjeom else ""
            return (
                "Doble Gam-jeom del rival",
                f"Dos penalizaciones consecutivas a {opponent}{ref_confirm}: suman +2 puntos oficiales para "
                f"{competitor} (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if gj_delta == 1:
            ref_confirm = f" ({ref_tag} confirmada)" if ref_gamjeom else ""
            return (
                "Puño + Gam-jeom",
                f"Golpe de puño (+1) combinado con penalización a {opponent} (+1){ref_confirm} = +2 puntos "
                f"oficiales (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if recent_spin_bonus_candidate:
            return (
                "Bono técnico por giro",
                f"Bono técnico de +2 pts otorgado por los jueces a la técnica de giro previa "
                f"(marcador oficial: {new_total}).",
            )
        # Regla oficial WT: un +2 limpio es Patada al peto directa salvo que la red neuronal
        # confirme con alta confianza una acción compleja (combo) o giro sin bono todavía.
        if spin_confirmed and nn_spin_ratio >= 0.78 and spin_score >= 0.30:
            return (
                "Patada con giro al peto",
                f"Patada giratoria válida al peto (+2 pts; +4 si los jueces suman bono técnico) "
                f"confirmada por red neuronal y rotación de torso (marcador: {new_total}).",
            )
        if nn_says_combo and same_leg_chain and height_change == "HEAD_TO_BODY":
            return (
                "Devolución misma pierna · cambio de altura",
                f"Acción compleja con la misma pierna (cabeza → peto, +2 pts) confirmada por la red IA "
                f"(marcador: {new_total}).",
            )
        if nn_says_combo and same_leg_chain:
            return (
                "Devolución misma pierna al peto",
                f"Patada con devolución de la misma pierna válida al peto (+2 pts) "
                f"(marcador: {new_total}).",
            )
        return (
            "Patada al peto",
            f"{sim_prefix}Patada directa válida al peto (+2 pts, Art. 12 WT) confirmada en el impacto y marcador oficial "
            f"(marcador: {new_total}).",
        )

    if delta == 3:
        if (gj_delta == 1 or ref_gamjeom) and not ankle_near_head:
            ref_confirm = f" ({ref_tag} confirmada)" if ref_gamjeom else ""
            return (
                "Patada al peto + Gam-jeom",
                f"{sim_prefix}Patada al peto (+2) más penalización (Gam-jeom) a {opponent} (+1){ref_confirm} = +3 puntos "
                f"oficiales (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        # Regla oficial WT: un +3 limpio es Patada a la cabeza directa; solo se marca como
        # giro/compleja si la red neuronal + cinemática lo confirman con alta confianza.
        if spin_confirmed and nn_spin_ratio >= 0.78 and spin_score >= 0.30:
            return (
                "Patada con giro a la cabeza",
                f"{sim_prefix}Patada giratoria válida al casco (+3 pts; +5/+6 con bono técnico, Art. 12 WT) "
                f"confirmada por red neuronal y rotación de torso (marcador: {new_total}).",
            )
        if nn_says_combo and same_leg_chain and height_change == "BODY_TO_HEAD":
            return (
                "Devolución misma pierna · cambio de altura",
                f"{sim_prefix}Acción compleja con la misma pierna sin bajar el pie: cambio de altura (peto → cabeza, +3 pts, Art. 12 WT) "
                f"(marcador: {new_total}).",
            )
        if nn_says_combo and alternating_chain and height_change == "BODY_TO_HEAD":
            return (
                "Encadenada con cambio de altura",
                f"{sim_prefix}Patadas encadenadas con cambio de altura (peto → cabeza, +3 pts, Art. 12 WT) "
                f"confirmada por el marcador oficial (marcador: {new_total}).",
            )
        clear_body_plus_punch = bool(
            kinematics is not None
            and kinematics.valid_frames >= 5
            and kinematics.max_ankle_above_hip >= 0.04
            and kinematics.max_wrist_ext >= 0.78
            and not ankle_near_head
            and nn_head_ratio < 0.40
        )
        if clear_body_plus_punch:
            return (
                "Combinación peto + puño",
                f"{sim_prefix}Combinación puntuable (+3 pts: patada al peto + puño, Art. 12 WT) confirmada en video y marcador oficial "
                f"(marcador: {new_total}).",
            )
        return (
            "Patada a la cabeza",
            f"{sim_prefix}Patada directa válida al casco (+3 pts, Art. 12 WT) confirmada en el impacto y marcador oficial "
            f"(marcador: {new_total}).",
        )

    if delta == 4:
        if gj_delta == 1 and ankle_near_head:
            ref_confirm = f" ({ref_tag} confirmada)" if ref_gamjeom else ""
            return (
                "Cabeza + Gam-jeom",
                f"{sim_prefix}Patada directa al casco (+3) más penalización a {opponent} (+1){ref_confirm} = +4 puntos "
                f"oficiales (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if mixed_spin_combo:
            return (
                "Combinación con giro encadenado",
                f"{sim_prefix}Acción compleja encadenada mezclando patada directa y técnica de giro al peto (+4 pts, Art. 12 WT) "
                f"(marcador: {new_total}).",
            )
        if spin_confirmed:
            return (
                "Patada con giro al peto",
                f"{sim_prefix}Patada giratoria válida al peto (+4 pts: +2 base +2 bono técnico, Art. 12 WT) con rotación de torso confirmada "
                f"(marcador: {new_total}).",
            )
        if same_leg_chain:
            return (
                "Doble acción misma pierna al peto",
                f"{sim_prefix}Dos impactos válidos al peto (+4 pts, Art. 12 WT) con devolución rápida de la misma pierna "
                f"(marcador: {new_total}).",
            )
        if alternating_chain:
            return (
                "Patadas encadenadas al peto",
                f"{sim_prefix}Dos patadas encadenadas rápidas (izq ↔ der) al peto (+4 pts, Art. 12 WT) "
                f"(marcador: {new_total}).",
            )
        if valid_pose:
            return (
                "Doble patada al peto",
                f"{sim_prefix}Combinación rápida sin giro (+4 pts: doble impacto al peto o cabeza + puño, Art. 12 WT) "
                f"confirmada por el marcador oficial (marcador: {new_total}).",
            )
        return (
            "Combinación (+4 pts)",
            f"{sim_prefix}Acción puntuable de +4 pts confirmada por el marcador oficial (marcador: {new_total}).",
        )

    if delta in (5, 6):
        if delta == 5 and gj_delta == 1 and spin_confirmed:
            ref_confirm = f" ({ref_tag} confirmada)" if ref_gamjeom else ""
            return (
                "Giro al peto + Gam-jeom",
                f"{sim_prefix}Patada con giro al peto (+4) más penalización a {opponent} (+1){ref_confirm} = +5 puntos "
                f"oficiales (marcador: {new_total}).{_gj_alert_suffix()}",
            )
        if mixed_spin_combo:
            return (
                "Combinación con giro encadenado",
                f"{sim_prefix}Acción compleja encadenada mezclando patada directa y giro al casco (+{delta} pts, Art. 12 WT) "
                f"(marcador: {new_total}).",
            )
        if spin_confirmed:
            return (
                "Patada con giro a la cabeza",
                f"{sim_prefix}Patada giratoria válida al casco (+{delta} pts, Art. 12 WT) con rotación de torso confirmada "
                f"(marcador: {new_total}).",
            )
        if delta == 6 and valid_pose:
            return (
                "Doble patada a la cabeza" if ankle_near_head else "Combinación de alto puntaje",
                f"{sim_prefix}Combinación encadenada de alto puntaje (+6 pts, Art. 12 WT) "
                f"confirmada por el marcador oficial (marcador: {new_total}).",
            )
        if valid_pose:
            combo_detail = (
                "con devolución de la misma pierna y cambio de altura (peto +2 → cabeza +3)"
                if (same_leg_chain and height_change != "NONE")
                else "encadenadas con cambio de altura (peto +2 ↔ cabeza +3)"
                if (alternating_chain and height_change != "NONE")
                else "de patada al peto (+2) y patada directa a la cabeza (+3) sin giro"
            )
            return (
                "Combinación peto + cabeza",
                f"{sim_prefix}Combinación rápida {combo_detail} confirmada por el marcador oficial (marcador: {new_total}).",
            )
        return (
            f"Combinación (+{delta} pts)",
            f"{sim_prefix}Acción puntuable de +{delta} pts confirmada por el marcador oficial (marcador: {new_total}).",
        )

    return (
        "Combinación puntuable",
        f"{sim_prefix}Acciones válidas consecutivas (+{delta} pts, Art. 12 WT) confirmadas por el marcador oficial "
        f"(marcador: {new_total}).",
    )
