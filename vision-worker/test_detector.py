"""Pruebas rápidas de verificación de lógica geométrica, HSV y cooldown para detector.py."""

import numpy as np
import cv2

import detector


def _make_keypoints(shoulder_y: float, hip_y: float, ankle_y: float) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    # Hombros (5, 6)
    kps[5] = [100.0, shoulder_y, 0.95]
    kps[6] = [140.0, shoulder_y, 0.95]
    # Caderas (11, 12)
    kps[11] = [105.0, hip_y, 0.95]
    kps[12] = [135.0, hip_y, 0.95]
    # Tobillos (15, 16)
    kps[15] = [110.0, 420.0, 0.95]
    kps[16] = [150.0, ankle_y, 0.95]
    return kps


def test_hsv_classification_and_center_filter() -> None:
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Competidor CHUNG (Azul BGR: 255, 60, 20) en el centro izquierda
    cv2.rectangle(frame, (360, 220), (520, 460), (255, 60, 20), -1)
    # Competidor HONG (Rojo BGR: 20, 30, 240) en el centro derecha
    cv2.rectangle(frame, (720, 220), (880, 460), (20, 30, 240), -1)
    # Árbitro/público en borde izquierdo
    cv2.rectangle(frame, (10, 100), (140, 600), (200, 200, 200), -1)

    boxes = np.array(
        [
            [340, 180, 540, 600],   # CHUNG central
            [700, 180, 900, 600],   # HONG central
            [10, 100, 140, 600],    # Árbitro borde
        ],
        dtype=np.float32,
    )
    kps = np.stack(
        [
            _make_keypoints(240, 420, 580),
            _make_keypoints(240, 420, 580),
            _make_keypoints(240, 420, 580),
        ]
    )
    # Ajustar coordenadas X de los keypoints al centro de cada box
    kps[0, [5, 6, 11, 12], 0] = [400, 480, 405, 475]
    kps[1, [5, 6, 11, 12], 0] = [760, 840, 765, 835]

    competitors = detector.select_and_classify_competitors(frame, boxes, kps)
    assert len(competitors) == 2
    labels = {c.label for c in competitors}
    assert labels == {"CHUNG", "HONG"}, f"Se esperaba CHUNG y HONG, obtenido: {labels}"


def test_body_and_head_kick_rules_and_cooldown() -> None:
    engine = detector.TechniqueDetectorEngine(cooldown_sec=1.5)

    # 1) Patada al peto: tobillo (260) por encima de cadera (300), debajo de hombro (180)
    body_kps = _make_keypoints(shoulder_y=180.0, hip_y=300.0, ankle_y=260.0)
    ev = None
    for idx in range(4):
        ev = engine.update("CHUNG", body_kps, video_ts=10.0 + idx * 0.033)
        if idx < 3:
            assert ev is None, f"No debería disparar antes del frame 4 (frame {idx + 1})"
    assert ev is not None
    assert ev["competidor"] == "CHUNG"
    assert ev["tecnica"] == "Patada al peto"
    assert ev["puntos"] == 2
    assert set(ev.keys()) == {"timestampVideo", "competidor", "tecnica", "puntos", "explicacion"}

    # 2) Cooldown de 1.5s para CHUNG: no debe disparar a los 0.5s después
    head_kps = _make_keypoints(shoulder_y=180.0, hip_y=300.0, ankle_y=140.0)
    for idx in range(5):
        assert engine.update("CHUNG", head_kps, video_ts=10.6 + idx * 0.033) is None

    # 3) HONG es independiente del cooldown de CHUNG: patada a la cabeza en 3 frames
    ev_hong = None
    for idx in range(3):
        ev_hong = engine.update("HONG", head_kps, video_ts=10.6 + idx * 0.033)
        if idx < 2:
            assert ev_hong is None
    assert ev_hong is not None
    assert ev_hong["competidor"] == "HONG"
    assert ev_hong["tecnica"] == "Patada a la cabeza"
    assert ev_hong["puntos"] == 3

    # 4) Pasado el cooldown (>1.5s), CHUNG puede volver a disparar
    ev_chung_2 = None
    for idx in range(3):
        ev_chung_2 = engine.update("CHUNG", head_kps, video_ts=12.0 + idx * 0.033)
    assert ev_chung_2 is not None
    assert ev_chung_2["puntos"] == 3


def test_session_helpers_and_engine_reset() -> None:
    assert detector.extract_video_id("https://www.youtube.com/watch?v=BrAVR_Zo3sQ&t=7508s") == "BrAVR_Zo3sQ"
    assert detector.extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert detector.extract_video_id("https://www.youtube.com/live/AbCdEf12345") == "AbCdEf12345"
    assert (
        detector.derive_session_endpoint("https://tkd-event-broker.onrender.com/api/eventos/")
        == "https://tkd-event-broker.onrender.com/api/eventos/sesion"
    )
    assert (
        detector.derive_worker_status_endpoint("https://tkd-event-broker.onrender.com/api/eventos/")
        == "https://tkd-event-broker.onrender.com/api/eventos/worker/status"
    )

    engine = detector.TechniqueDetectorEngine(cooldown_sec=1.5)
    head_kps = _make_keypoints(shoulder_y=180.0, hip_y=300.0, ankle_y=140.0)
    ev = None
    for idx in range(3):
        ev = engine.update("CHUNG", head_kps, video_ts=100.0 + idx * 0.033)
    assert ev is not None
    # Al retroceder el video tras un seek, reset() debe limpiar cooldown y permitir disparar en t=10.0
    engine.reset()
    ev_after_rewind = None
    for idx in range(3):
        ev_after_rewind = engine.update("CHUNG", head_kps, video_ts=10.0 + idx * 0.033)
    assert ev_after_rewind is not None


if __name__ == "__main__":
    test_hsv_classification_and_center_filter()
    test_body_and_head_kick_rules_and_cooldown()
    test_session_helpers_and_engine_reset()
    print("[OK] Todas las pruebas de vision-worker pasaron correctamente.")
