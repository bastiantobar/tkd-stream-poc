"""Pruebas rápidas de verificación de lógica geométrica, HSV y cooldown para detector.py."""

import numpy as np
import cv2

import detector


def _make_keypoints(
    shoulder_y: float,
    hip_y: float,
    ankle_y: float,
    x_center: float = 120.0,
) -> np.ndarray:
    kps = np.zeros((17, 3), dtype=np.float32)
    # Hombros (5, 6)
    kps[5] = [x_center - 20.0, shoulder_y, 0.95]
    kps[6] = [x_center + 20.0, shoulder_y, 0.95]
    # Caderas (11, 12)
    kps[11] = [x_center - 15.0, hip_y, 0.95]
    kps[12] = [x_center + 15.0, hip_y, 0.95]
    # Tobillos (15, 16)
    kps[15] = [x_center - 10.0, 420.0, 0.95]
    kps[16] = [x_center + 30.0, ankle_y, 0.95]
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


def test_scoreboard_locator_and_event_engine() -> None:
    # 1) Frame sintético 1280x720 con marcador WT arriba-izquierda (CHUNG azul arriba, HONG rojo abajo)
    frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    cv2.rectangle(frame, (320, 95), (388, 138), (220, 140, 20), -1)
    cv2.putText(frame, "3", (342, 129), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    cv2.rectangle(frame, (320, 144), (388, 187), (35, 35, 225), -1)
    cv2.putText(frame, "0", (342, 178), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)

    boxes = detector.locate_scoreboard_boxes(frame)
    assert boxes is not None, "Debería localizar las casillas del marcador oficial"
    b_box, r_box = boxes
    assert abs(b_box[0] - 320) <= 6 and abs(r_box[0] - 320) <= 6
    assert r_box[1] > b_box[1]

    # 1b) Respaldo espejo: fondo azulado pegado a la casilla azul (fusión de contorno)
    frame_merged = frame.copy()
    cv2.rectangle(frame_merged, (370, 50), (470, 140), (220, 140, 20), -1)
    boxes_merged = detector.locate_scoreboard_boxes(frame_merged)
    assert boxes_merged is not None, "El respaldo espejo debe localizar ambas casillas pese al fondo azul"
    assert boxes_merged[1][1] > boxes_merged[0][1]

    # 2) Máquina de estados del marcador: 0-0 -> 3-0 (+3 CHUNG) -> 3-2 (+2 HONG) -> 0-0 (fin round)
    sb = detector.ScoreboardEventEngine(stable_frames=3)
    for idx in range(3):
        assert sb.update(0, 0, video_ts=10.0 + idx * 0.2) == []
    assert sb.confirmed_score == (0, 0)

    # Ruido aislado de 1 frame no dispara evento
    assert sb.update(9, 0, video_ts=11.0) == []

    # Punto real +3 CHUNG con contexto previo de pose -> debe alinear timestampVideo al impacto (14.2)
    sb.record_pose_context("CHUNG", "Patada a la cabeza", video_ts=14.2)
    assert sb.update(3, 0, video_ts=15.0) == []
    assert sb.update(3, 0, video_ts=15.2) == []
    evs = sb.update(3, 0, video_ts=15.4)
    assert len(evs) == 1
    assert evs[0]["competidor"] == "CHUNG"
    assert evs[0]["puntos"] == 3
    assert evs[0]["tecnica"] == "Patada a la cabeza"
    assert evs[0]["timestampVideo"] == 14.2, f"Debe alinear al impacto real (14.2), obtuvo {evs[0]['timestampVideo']}"

    # Punto +1 CHUNG tras Gam-jeom de HONG -> debe clasificarse como 'Gam-jeom del rival'
    sb.record_gamjeom(0, 0, video_ts=17.0)
    sb.record_gamjeom(0, 1, video_ts=18.0)
    for idx in range(2):
        assert sb.update(4, 0, video_ts=18.4 + idx * 0.2) == []
    evs_gj = sb.update(4, 0, video_ts=18.8)
    assert len(evs_gj) == 1
    assert evs_gj[0]["competidor"] == "CHUNG"
    assert evs_gj[0]["puntos"] == 1
    assert evs_gj[0]["tecnica"] == "Gam-jeom del rival"

    # Punto real +2 HONG (desde 4-0 a 4-2)
    for idx in range(2):
        assert sb.update(4, 2, video_ts=20.0 + idx * 0.2) == []
    evs_h = sb.update(4, 2, video_ts=20.4)
    assert len(evs_h) == 1
    assert evs_h[0]["competidor"] == "HONG"
    assert evs_h[0]["puntos"] == 2
    assert evs_h[0]["tecnica"] == "Patada al peto"

    # Parpadeo OCR hacia abajo (4-2 -> 3-2 -> 4-2) NO debe re-emitir puntos duplicados
    for idx in range(3):
        assert sb.update(3, 2, video_ts=25.0 + idx * 0.2) == []
    for idx in range(3):
        assert sb.update(4, 2, video_ts=26.0 + idx * 0.2) == []

    # Salto OCR imposible (4-2 -> 41-2) debe ignorarse por completo
    for idx in range(3):
        assert sb.update(41, 2, video_ts=28.0 + idx * 0.2) == []

    # Reinicio de round 4-2 -> 0-0 no emite puntos falsos y reinicia high_water_score
    for idx in range(3):
        assert sb.update(0, 0, video_ts=130.0 + idx * 0.2) == []
    assert sb.confirmed_score == (0, 0)
    assert sb.high_water_score == (0, 0)

    # Contacto espacial atacante-rival y detección de giro de torso
    attacker = detector.CompetitorCandidate(
        bbox=(200.0, 120.0, 300.0, 420.0),
        area=30000.0,
        keypoints=_make_keypoints(shoulder_y=180.0, hip_y=290.0, ankle_y=220.0, x_center=310.0),
        label="CHUNG",
    )
    near_opp = detector.CompetitorCandidate(
        bbox=(290.0, 120.0, 390.0, 420.0),
        area=30000.0,
        keypoints=_make_keypoints(shoulder_y=180.0, hip_y=290.0, ankle_y=400.0, x_center=340.0),
        label="HONG",
    )
    far_opp = detector.CompetitorCandidate(
        bbox=(700.0, 120.0, 800.0, 420.0),
        area=30000.0,
        keypoints=_make_keypoints(shoulder_y=180.0, hip_y=290.0, ankle_y=400.0, x_center=750.0),
        label="HONG",
    )
    assert detector.check_opponent_contact(attacker, near_opp) is True
    assert detector.check_opponent_contact(attacker, far_opp) is False
    kps_flipped = _make_keypoints(shoulder_y=180.0, hip_y=290.0, ankle_y=250.0, x_center=250.0)
    kps_flipped[5][0], kps_flipped[6][0] = 280.0, 220.0  # hombros invertidos
    spun, _ = detector.detect_torso_spin(kps_flipped, prev_shoulder_dx=-40.0)
    assert spun is True


def test_youtube_cookies_and_live_reconnect() -> None:
    import os
    import tempfile

    # 1) Opciones por defecto: HLS/720p y player_client ['web', 'android']
    base_opts = detector.build_ydl_opts()
    assert "best[height<=720][protocol^=m3u8]" in str(base_opts["format"])
    assert base_opts["extractor_args"] == {"youtube": {"player_client": ["web", "android"]}}
    assert "cookiefile" not in base_opts
    assert "cookiesfrombrowser" not in base_opts

    # 2) --cookies-browser
    browser_opts = detector.build_ydl_opts(cookies_browser="firefox")
    assert browser_opts["cookiesfrombrowser"] == ("firefox",)
    assert "cookiefile" not in browser_opts

    # 3) --cookies-file existente tiene prioridad sobre --cookies-browser
    fd, tmp_cookies = tempfile.mkstemp(prefix="test_cookies_", suffix=".txt")
    os.close(fd)
    fd_mp4, tmp_mp4 = tempfile.mkstemp(prefix="test_fight_", suffix=".mp4")
    os.close(fd_mp4)
    try:
        file_opts = detector.build_ydl_opts(cookies_path=tmp_cookies, cookies_browser="chrome")
        assert file_opts["cookiefile"] == tmp_cookies
        assert "cookiesfrombrowser" not in file_opts

        # 4) Archivo local .mp4 omite yt-dlp y retorna (path, False)
        local_url, is_live = detector.extract_stream_url(tmp_mp4)
        assert local_url == tmp_mp4 and is_live is False
    finally:
        os.remove(tmp_cookies)
        os.remove(tmp_mp4)

    # 5) Reconexión automática en vivo: recupera tras 2 fallos dentro del límite de 5 intentos
    class _FakeCap:
        def isOpened(self) -> bool:
            return True

    attempts = {"n": 0}
    orig_open = detector.open_video_source

    def _mock_open(url, start_sec, cookies_path=None, cookies_browser=None):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("segmento m3u8 caducado")
        return _FakeCap(), True, 30.0

    detector.open_video_source = _mock_open
    try:
        cap, live_flag, fps = detector.reconnect_live_stream(
            "https://www.youtube.com/watch?v=live1234567",
            max_attempts=5,
            retry_delay=0.0,
        )
        assert cap is not None and live_flag is True and fps == 30.0
        assert attempts["n"] == 3
    finally:
        detector.open_video_source = orig_open


def test_action_net_and_spin_disambiguation() -> None:
    import action_net
    import train_action_net

    rng = np.random.default_rng(123)
    clf = action_net.ActionNetInference()
    assert clf.available, "El modelo base models/tkd_action_net.pt debería cargarse correctamente"

    # 1) Patada directa a la cabeza vs Patada con giro a la cabeza
    direct_head_seq = train_action_net._synthesize_single_sequence("DIRECT_HEAD", rng)
    spin_head_seq = train_action_net._synthesize_single_sequence("SPIN_HEAD", rng)
    combo_seq = train_action_net._synthesize_single_sequence("COMBO", rng)
    ts_list = [10.0 + i * 0.08 for i in range(len(direct_head_seq))]

    pred_dh = clf.predict(direct_head_seq)
    pred_sh = clf.predict(spin_head_seq)
    pred_cb = clf.predict(combo_seq)
    assert pred_dh is not None and pred_dh[0] == "DIRECT_HEAD", f"Esperado DIRECT_HEAD, obtenido {pred_dh}"
    assert pred_sh is not None and pred_sh[0] == "SPIN_HEAD", f"Esperado SPIN_HEAD, obtenido {pred_sh}"
    assert pred_cb is not None and pred_cb[0] == "COMBO", f"Esperado COMBO, obtenido {pred_cb}"

    # 2) Cinemática estricta: una combinación (+5) sin rotación real NO debe llamarse 'Patada con giro'
    kin_combo = action_net.analyze_sequence_kinematics(combo_seq, ts_list)
    assert kin_combo.has_real_spin is False
    tech_combo, _ = action_net.resolve_technique_classification(
        delta=5, new_total=13, competitor="CHUNG", kinematics=kin_combo, neural_pred=pred_cb
    )
    assert tech_combo == "Combinación peto + cabeza", f"Esperado combo sin giro, obtenido {tech_combo}"

    # 3) Giro real (+5) SÍ debe clasificarse como 'Patada con giro a la cabeza'
    kin_spin = action_net.analyze_sequence_kinematics(spin_head_seq, ts_list)
    assert kin_spin.has_real_spin is True
    tech_spin, _ = action_net.resolve_technique_classification(
        delta=5, new_total=18, competitor="CHUNG", kinematics=kin_spin, neural_pred=pred_sh
    )
    assert tech_spin == "Patada con giro a la cabeza", f"Esperado giro a la cabeza, obtenido {tech_spin}"


if __name__ == "__main__":
    test_hsv_classification_and_center_filter()
    test_body_and_head_kick_rules_and_cooldown()
    test_session_helpers_and_engine_reset()
    test_scoreboard_locator_and_event_engine()
    test_youtube_cookies_and_live_reconnect()
    test_action_net_and_spin_disambiguation()
    print("[OK] Todas las pruebas de vision-worker pasaron correctamente.")
