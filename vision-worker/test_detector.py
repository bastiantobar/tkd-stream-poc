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

    # 1c) Marcador inferior estilo Teksport Chile (cajas cuadradas redondeadas sobre tatami naranja-rojo)
    tek_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    tek_frame[560:720, 320:1280] = (95, 115, 245)  # Tatami naranja-rojo (HSV H~4)
    cv2.rectangle(tek_frame, (600, 622), (692, 710), (242, 130, 50), -1)  # Azul Teksport
    cv2.putText(tek_frame, "5", (626, 686), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5, cv2.LINE_AA)
    cv2.rectangle(tek_frame, (1010, 622), (1102, 710), (105, 85, 250), -1)  # Rojo carmesí Teksport (HSV H~178)
    cv2.putText(tek_frame, "3", (1036, 686), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 5, cv2.LINE_AA)
    tek_located = detector.locate_scoreboard_boxes(tek_frame, profile="AUTO")
    assert tek_located is not None, "Debe detectar marcador inferior estilo Teksport sobre tatami rojo"
    tb_box, tr_box = tek_located
    assert abs(tb_box[0] - 600) <= 12 and abs(tr_box[0] - 1010) <= 12, f"Cajas Teksport incorrectas: {tek_located}"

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

    # Punto +1 CHUNG tras falta de HONG -> debe clasificarse como 'Falta'
    sb.record_gamjeom(0, 0, video_ts=17.0)
    sb.record_gamjeom(0, 1, video_ts=18.0)
    for idx in range(2):
        assert sb.update(4, 0, video_ts=18.4 + idx * 0.2) == []
    evs_gj = sb.update(4, 0, video_ts=18.8)
    assert len(evs_gj) == 1
    assert evs_gj[0]["competidor"] == "CHUNG"
    assert evs_gj[0]["puntos"] == 1
    assert evs_gj[0]["tecnica"] == "Falta"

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

    # Parpadeo breve 4-2 -> 0-0 (3 lecturas) NO debe reiniciar el marcador
    for idx in range(3):
        assert sb.update(0, 0, video_ts=120.0 + idx * 0.2) == []
    assert sb.high_water_score == (4, 2)
    sb.update(4, 2, video_ts=121.0)

    # Reinicio sostenido de round 4-2 -> 0-0 (15 lecturas) no emite puntos falsos y reinicia high_water_score
    for idx in range(15):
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

    # 1) Opciones por defecto: HLS/720p con clientes por defecto de yt-dlp (sin forzar web/android)
    base_opts = detector.build_ydl_opts()
    assert "best[height<=720][protocol^=m3u8]" in str(base_opts["format"])
    assert "bestvideo[height<=720][vcodec^=avc1][protocol^=m3u8]" in str(base_opts["format"])
    assert "extractor_args" not in base_opts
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
    assert tech_combo == "Combinación", f"Esperado combo sin giro, obtenido {tech_combo}"

    # 3) Giro real (+6) SÍ debe clasificarse como 'Patada con giro a la cabeza' (+4 giro al peto, +6 giro a la cara)
    kin_spin = action_net.analyze_sequence_kinematics(spin_head_seq, ts_list)
    assert kin_spin.has_real_spin is True
    tech_spin, _ = action_net.resolve_technique_classification(
        delta=6, new_total=18, competitor="CHUNG", kinematics=kin_spin, neural_pred=pred_sh
    )
    assert tech_spin == "Patada con giro a la cabeza", f"Esperado giro a la cabeza en +6, obtenido {tech_spin}"
    # Y en +5 sin falta debe ser Combinación (+2 peto + +3 cabeza), NO giro a la cabeza
    tech_5_combo, _ = action_net.resolve_technique_classification(
        delta=5, new_total=18, competitor="CHUNG", kinematics=kin_spin, neural_pred=pred_sh
    )
    assert tech_5_combo == "Combinación", f"En +5 sin falta debe ser Combinación, obtenido {tech_5_combo}"

    # 4) Taxonomía completa WT: Gam-jeom (+1 con alertas 4/5 y 5/5), Puño real vs ambiguo, y combinaciones con falta
    punch_kin = action_net.KinematicsAnalysis(
        impact_ts=12.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.05,
        peak_zone="PUNCH",
        distinct_kicks=0,
        valid_frames=8,
        max_ankle_above_hip=-0.45,
        max_ankle_above_shoulder=-0.95,
        max_wrist_ext=0.92,
    )
    idle_kin = action_net.KinematicsAnalysis(
        impact_ts=15.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.02,
        peak_zone="UNKNOWN",
        distinct_kicks=0,
        valid_frames=8,
        max_ankle_above_hip=-0.50,
        max_ankle_above_shoulder=-1.00,
        max_wrist_ext=0.35,
    )
    body_kin = action_net.KinematicsAnalysis(
        impact_ts=20.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.10,
        peak_zone="BODY",
        distinct_kicks=1,
        valid_frames=8,
        max_ankle_above_hip=0.18,
        max_ankle_above_shoulder=-0.35,
        max_wrist_ext=0.40,
    )
    head_kin = action_net.KinematicsAnalysis(
        impact_ts=25.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.10,
        peak_zone="HEAD",
        distinct_kicks=1,
        valid_frames=8,
        max_ankle_above_hip=0.55,
        max_ankle_above_shoulder=0.12,
        max_wrist_ext=0.35,
    )

    # +1 con falta 4/5 y 5/5 (unificado como 'Falta')
    t_gj4, exp_gj4 = action_net.resolve_technique_classification(
        delta=1, new_total=5, competitor="CHUNG", kinematics=idle_kin, neural_pred=None,
        gamjeom_delta=1, opponent_gamjeom_total=4,
    )
    assert t_gj4 == "Falta" and "4/5" in exp_gj4
    t_gj5, exp_gj5 = action_net.resolve_technique_classification(
        delta=1, new_total=6, competitor="CHUNG", kinematics=idle_kin, neural_pred=None,
        gamjeom_delta=1, opponent_gamjeom_total=5,
    )
    assert t_gj5 == "Falta" and "descalificación" in exp_gj5

    # +1 Puño confirmado vs +1 ambiguo sin golpe ni contador Gam-jeom
    t_punch, _ = action_net.resolve_technique_classification(
        delta=1, new_total=7, competitor="HONG", kinematics=punch_kin, neural_pred=None,
    )
    assert t_punch == "Puño al peto"
    t_ambig, _ = action_net.resolve_technique_classification(
        delta=1, new_total=8, competitor="HONG", kinematics=idle_kin, neural_pred=None,
    )
    assert t_ambig == "Falta"

    # +1 con brazo moderadamente extendido (0.80 < 0.88) NO debe falsificar puño
    guard_kin = action_net.KinematicsAnalysis(
        impact_ts=16.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.03,
        peak_zone="PUNCH",
        distinct_kicks=0,
        valid_frames=8,
        max_ankle_above_hip=-0.45,
        max_ankle_above_shoulder=-0.95,
        max_wrist_ext=0.80,
    )
    t_guard, _ = action_net.resolve_technique_classification(
        delta=1, new_total=9, competitor="HONG", kinematics=guard_kin, neural_pred=None,
    )
    assert t_guard == "Falta", f"Guardia/clinch moderado no debe clasificarse como puño, obtuvo {t_guard}"

    # +2 Doble falta y +2 sin patada con falta (NO existe 'Puño + falta')
    t_dgj, _ = action_net.resolve_technique_classification(
        delta=2, new_total=10, competitor="CHUNG", kinematics=idle_kin, neural_pred=None,
        gamjeom_delta=2, opponent_gamjeom_total=3,
    )
    assert t_dgj == "Falta"
    t_pgj, _ = action_net.resolve_technique_classification(
        delta=2, new_total=11, competitor="CHUNG", kinematics=punch_kin, neural_pred=None,
        gamjeom_delta=1, opponent_gamjeom_total=2,
    )
    assert t_pgj == "Falta", f"No debe existir Puño + falta, obtenido {t_pgj}"

    # +3 Peto + falta vs +4 Cabeza + falta vs +5 Giro + falta
    t_3gj, _ = action_net.resolve_technique_classification(
        delta=3, new_total=14, competitor="CHUNG", kinematics=body_kin, neural_pred=None,
        gamjeom_delta=1, opponent_gamjeom_total=2,
    )
    assert t_3gj == "Patada al peto + falta"
    t_4gj, _ = action_net.resolve_technique_classification(
        delta=4, new_total=18, competitor="CHUNG", kinematics=head_kin, neural_pred=None,
        gamjeom_delta=1, opponent_gamjeom_total=3,
    )
    assert t_4gj == "Patada a la cabeza + falta"
    t_5gj, _ = action_net.resolve_technique_classification(
        delta=5, new_total=23, competitor="CHUNG", kinematics=kin_spin, neural_pred=pred_sh,
        gamjeom_delta=1, opponent_gamjeom_total=4,
    )
    assert t_5gj == "Patada con giro + falta"

    # 5) ScoreboardEventEngine no debe reutilizar una falta ya consumida en una patada posterior
    sb_gj = detector.ScoreboardEventEngine(stable_frames=2)
    sb_gj.update(0, 0, video_ts=1.0)
    sb_gj.update(0, 0, video_ts=1.2)
    sb_gj.record_gamjeom(0, 0, video_ts=1.2)
    sb_gj.record_gamjeom(0, 1, video_ts=5.0)
    sb_gj.update(1, 0, video_ts=5.2)
    evs1 = sb_gj.update(1, 0, video_ts=5.4)
    assert len(evs1) == 1 and evs1[0]["tecnica"] == "Falta"
    assert sb_gj.get_event_gamjeom("CHUNG", 5.4) == (1, 1)
    # 1.5s después CHUNG marca +2 limpio: el Gam-jeom anterior ya fue consumido -> delta_gj debe ser 0
    sb_gj.update(3, 0, video_ts=6.8)
    evs2 = sb_gj.update(3, 0, video_ts=7.0)
    assert len(evs2) == 1 and evs2[0]["tecnica"] == "Patada al peto"
    assert sb_gj.get_event_gamjeom("CHUNG", 7.0) == (0, 1)


def test_referee_gamjeom_signal_detection() -> None:
    import action_net

    def _make_ref_pose(wrist_y: float, wrist_x: float, elbow_y: float, elbow_x: float) -> np.ndarray:
        kps = np.zeros((17, 3), dtype=np.float32)
        # Árbitro de pie centrado en x=500, hombros y=220, caderas y=320 (torso_h=100), pies y=480
        kps[5] = [480.0, 220.0, 0.95]
        kps[6] = [520.0, 220.0, 0.95]
        kps[7] = [470.0, 270.0, 0.95]
        kps[9] = [465.0, 315.0, 0.95]
        kps[8] = [elbow_x, elbow_y, 0.95]
        kps[10] = [wrist_x, wrist_y, 0.95]
        kps[11] = [485.0, 320.0, 0.95]
        kps[12] = [515.0, 320.0, 0.95]
        kps[15] = [485.0, 480.0, 0.95]
        kps[16] = [515.0, 480.0, 0.95]
        return kps

    ts = [10.0 + i * 0.25 for i in range(6)]
    # 1) Árbitro con brazo levantado por encima de la cabeza (señal oficial de Gam-jeom)
    raised_seq = np.stack([_make_ref_pose(150.0, 535.0, 185.0, 528.0) for _ in range(6)], axis=0)
    sig_raised = action_net.analyze_referee_gamjeom_signal(raised_seq, ts)
    assert sig_raised.detected is True and sig_raised.gamjeom_signal is True
    assert sig_raised.signal_type == "RAISED_ARM"

    # 2) Árbitro con brazos abajo (combate normal / puño): NO debe disparar señal de falta
    down_seq = np.stack([_make_ref_pose(315.0, 530.0, 270.0, 525.0) for _ in range(6)], axis=0)
    sig_down = action_net.analyze_referee_gamjeom_signal(down_seq, ts)
    assert sig_down.detected is True and sig_down.gamjeom_signal is False

    # 3) Sin contador GAM-JEOM en marcador (gamjeom_delta=0), la señal del árbitro confirma Gam-jeom en +1
    idle_kin = action_net.KinematicsAnalysis(
        impact_ts=11.0,
        impact_frame_idx=3,
        has_real_spin=False,
        spin_score=0.0,
        peak_zone="UNKNOWN",
        distinct_kicks=0,
        valid_frames=6,
        max_ankle_above_hip=-0.50,
        max_ankle_above_shoulder=-1.00,
        max_wrist_ext=0.30,
    )
    tech_ref_only, exp_ref_only = action_net.resolve_technique_classification(
        delta=1,
        new_total=4,
        competitor="CHUNG",
        kinematics=idle_kin,
        neural_pred=None,
        gamjeom_delta=0,
        referee_signal=sig_raised,
    )
    assert tech_ref_only == "Falta"
    assert "brazo levantado del árbitro" in exp_ref_only

    # 3b) La señal del árbitro SIEMPRE tiene prioridad sobre extensión de muñeca (evita confundir señal de falta con puño)
    punch_like_kin = action_net.KinematicsAnalysis(
        impact_ts=11.0,
        impact_frame_idx=5,
        has_real_spin=False,
        spin_score=0.04,
        peak_zone="PUNCH",
        distinct_kicks=0,
        valid_frames=8,
        max_ankle_above_hip=-0.45,
        max_ankle_above_shoulder=-0.95,
        max_wrist_ext=0.95,
    )
    tech_ref_vs_punch, _ = action_net.resolve_technique_classification(
        delta=1,
        new_total=5,
        competitor="CHUNG",
        kinematics=punch_like_kin,
        neural_pred=("PUNCH", 0.72, {"PUNCH": 0.72}),
        gamjeom_delta=0,
        referee_signal=sig_raised,
    )
    assert tech_ref_vs_punch == "Falta", (
        f"La señal del árbitro debe ganar a un supuesto puño en +1, obtuvo {tech_ref_vs_punch}"
    )

    # 4) Detección del árbitro central en frame sintético con camisa azul + pantalón oscuro (estilo Chile)
    frame = np.full((720, 1280, 3), 230, dtype=np.uint8)
    # HONG izq (rojo + dobok blanco)
    cv2.rectangle(frame, (260, 240), (360, 400), (20, 30, 235), -1)
    # CHUNG der (azul + dobok blanco)
    cv2.rectangle(frame, (760, 240), (860, 400), (220, 60, 20), -1)
    # ÁRBITRO centro (camisa azul + pantalón negro oscuro)
    cv2.rectangle(frame, (500, 230), (610, 380), (210, 90, 30), -1)
    cv2.rectangle(frame, (500, 380), (610, 600), (20, 20, 20), -1)

    boxes = np.array(
        [
            [240, 200, 380, 600],
            [740, 200, 880, 600],
            [490, 190, 620, 610],
        ],
        dtype=np.float32,
    )
    kps = np.stack(
        [
            _make_keypoints(250, 390, 560, x_center=310.0),
            _make_keypoints(250, 390, 560, x_center=810.0),
            _make_ref_pose(150.0, 580.0, 185.0, 565.0),
        ],
        axis=0,
    )
    comps = detector.select_and_classify_competitors(frame, boxes, kps)
    assert len(comps) == 2 and {c.label for c in comps} == {"CHUNG", "HONG"}
    ref = detector.detect_referee_candidate(frame, boxes, kps, comps)
    assert ref is not None and ref.label == "REFEREE"
    assert ref.dark_pants_ratio >= 0.25


def test_round_reset_downward_sync_and_continuous_learner() -> None:
    import tempfile
    from pathlib import Path
    import continuous_learner

    # 1) Round reset (0-0) y ajuste sostenido a la baja con emit_sync_events=True
    sb = detector.ScoreboardEventEngine(stable_frames=2, emit_sync_events=True)
    sb.update(0, 0, video_ts=1.0)
    sb.update(0, 0, video_ts=1.2)
    sb.update(4, 0, video_ts=5.0)
    sb.update(4, 0, video_ts=5.2)
    sb.update(4, 0, video_ts=5.4)
    sb.update(4, 0, video_ts=5.6)
    assert sb.high_water_score == (4, 0)

    # Anulación oficial sostenida 4-0 -> 2-0 (14 lecturas)
    adj_evs = []
    for i in range(16):
        adj_evs = sb.update(2, 0, video_ts=10.0 + i * 0.2)
        if adj_evs:
            break
    assert len(adj_evs) == 1 and adj_evs[0]["puntos"] == 0
    assert adj_evs[0]["marcadorChung"] == 2 and adj_evs[0]["marcadorHong"] == 0
    assert sb.high_water_score == (2, 0)

    # Parpadeo breve de 3 lecturas (0, 0) NO debe reiniciar el marcador a 0-0
    for i in range(3):
        assert sb.update(0, 0, video_ts=40.0 + i * 0.2) == []
    assert sb.high_water_score == (2, 0)
    sb.update(2, 0, video_ts=41.0)

    # Reinicio limpio y sostenido de round 2-0 -> 0-0 (14 lecturas consecutivas) emite evento sync 0-0
    reset_evs = []
    for i in range(16):
        reset_evs = sb.update(0, 0, video_ts=50.0 + i * 0.2)
        if reset_evs:
            break
    assert len(reset_evs) == 1 and reset_evs[0]["tecnica"] == "Inicio de nuevo round"
    assert reset_evs[0]["marcadorChung"] == 0 and reset_evs[0]["marcadorHong"] == 0
    # Debe fecharse en el instante inicial del 0-0 (50.0s), nunca 2.6s después sobre el primer golpe
    assert abs(float(reset_evs[0]["timestampVideo"]) - 50.0) < 0.05
    assert abs(sb.last_sync_reset_ts - 50.0) < 0.05

    # 2) ContinuousFeedbackLearner empareja corrección humana con clip .npz y guarda labels.json
    with tempfile.TemporaryDirectory() as tmpdir:
        ds = Path(tmpdir)
        (ds / "buJlFf52kSQ_117783_chung_p3.npz").write_bytes(b"fake")
        learner = continuous_learner.ContinuousFeedbackLearner(
            events_endpoint="http://127.0.0.1:9999/api/eventos",
            dataset_dir=ds,
            human_threshold=5,
        )
        triggered = learner.apply_feedback_item(
            {
                "videoId": "buJlFf52kSQ",
                "timestampVideo": 1178.1,
                "competidor": "CHUNG",
                "actionLabel": "DIRECT_HEAD",
            }
        )
        assert triggered is False
        labels = learner._load_labels()
        assert labels.get("buJlFf52kSQ_117783_chung_p3") == "DIRECT_HEAD"


def test_complex_kicks_spin_bonus_halftime_and_dedup() -> None:
    import tempfile
    from pathlib import Path
    import action_net
    import continuous_learner
    import train_action_net

    rng = np.random.default_rng(77)

    # 1) Patada directa (+2) con red neuronal diciendo DIRECT_BODY NUNCA debe volverse giro/combo
    spin_body_seq = train_action_net._synthesize_single_sequence("SPIN_BODY", rng)
    ts_seq = [20.0 + i * 0.08 for i in range(len(spin_body_seq))]
    kin_sb = action_net.analyze_sequence_kinematics(spin_body_seq, ts_seq)
    assert kin_sb.has_real_spin is True
    nn_direct = ("DIRECT_BODY", 0.88, {"DIRECT_BODY": 0.88, "SPIN_BODY": 0.05, "COMBO": 0.04, "DIRECT_HEAD": 0.02, "SPIN_HEAD": 0.01, "PUNCH": 0.0})
    t_direct2, _ = action_net.resolve_technique_classification(
        delta=2, new_total=4, competitor="CHUNG", kinematics=kin_sb, neural_pred=nn_direct
    )
    assert t_direct2 == "Patada al peto", f"Red diciendo DIRECT_BODY debe prevalecer en +2, obtenido {t_direct2}"

    # Giro confirmado en +2 SOLO cuando red neuronal + cinemática coinciden con alta confianza
    nn_spin = ("SPIN_BODY", 0.90, {"SPIN_BODY": 0.90, "DIRECT_BODY": 0.04, "COMBO": 0.03, "DIRECT_HEAD": 0.01, "SPIN_HEAD": 0.02, "PUNCH": 0.0})
    t_spin2, _ = action_net.resolve_technique_classification(
        delta=2, new_total=4, competitor="CHUNG", kinematics=kin_sb, neural_pred=nn_spin
    )
    assert t_spin2 == "Patada con giro al peto", f"Esperado giro al peto en +2 con NN+kin, obtenido {t_spin2}"

    # 2) Bono técnico dividido Daedo (+2 sin nueva patada 1.2s después del giro)
    sb_eng = detector.ScoreboardEventEngine(stable_frames=2)
    sb_eng.record_classified_kick("CHUNG", video_ts=22.0, delta=2, had_spin=True)
    assert sb_eng.is_recent_spin_bonus_candidate("CHUNG", video_ts=23.2, delta=2, has_new_kick=False) is True
    t_bonus, _ = action_net.resolve_technique_classification(
        delta=2,
        new_total=6,
        competitor="CHUNG",
        kinematics=None,
        neural_pred=None,
        recent_spin_bonus_candidate=True,
    )
    assert t_bonus == "Bono por giro"

    # 3) Devolución con la misma pierna + cambio de altura (peto -> cabeza)
    n_f = 18
    same_leg_seq = np.zeros((n_f, 17, 3), dtype=np.float32)
    same_leg_ts = [30.0 + i * 0.10 for i in range(n_f)]
    for i in range(n_f):
        k = _make_keypoints(shoulder_y=180.0, hip_y=280.0, ankle_y=390.0, x_center=300.0)
        # Pico 1 (i=4): pierna derecha al peto (y=240); valle recámara (i=8, y=300); Pico 2 (i=12): misma pierna a cabeza (y=155)
        if i == 4:
            k[16][1] = 240.0
        elif i in (3, 5):
            k[16][1] = 265.0
        elif i == 12:
            k[16][1] = 155.0
        elif i in (11, 13):
            k[16][1] = 195.0
        else:
            k[16][1] = 310.0
        same_leg_seq[i] = k
    kin_sl = action_net.analyze_sequence_kinematics(same_leg_seq, same_leg_ts)
    assert kin_sl.same_leg_chain is True and kin_sl.height_change == "BODY_TO_HEAD"
    nn_combo = ("COMBO", 0.85, {"COMBO": 0.85, "DIRECT_HEAD": 0.08, "DIRECT_BODY": 0.04, "SPIN_BODY": 0.01, "SPIN_HEAD": 0.01, "PUNCH": 0.01})
    t_sl, _ = action_net.resolve_technique_classification(
        delta=3, new_total=9, competitor="HONG", kinematics=kin_sl, neural_pred=nn_combo
    )
    assert t_sl == "Combinación", f"Obtenido {t_sl}"
    # Y si la red dice DIRECT_HEAD en +3, debe respetar Patada a la cabeza directa
    nn_head = ("DIRECT_HEAD", 0.86, {"DIRECT_HEAD": 0.86, "COMBO": 0.05, "DIRECT_BODY": 0.04, "SPIN_BODY": 0.02, "SPIN_HEAD": 0.02, "PUNCH": 0.01})
    t_head_direct, _ = action_net.resolve_technique_classification(
        delta=3, new_total=9, competitor="HONG", kinematics=kin_sl, neural_pred=nn_head
    )
    assert t_head_direct == "Patada a la cabeza", f"Esperado directa a cabeza cuando NN dice DIRECT_HEAD, obtenido {t_head_direct}"

    # 4) Patadas encadenadas alternas (izquierda -> derecha)
    alt_seq = np.zeros((n_f, 17, 3), dtype=np.float32)
    for i in range(n_f):
        k = _make_keypoints(shoulder_y=180.0, hip_y=280.0, ankle_y=390.0, x_center=300.0)
        k[15][1] = 235.0 if i == 4 else 390.0  # pierna izquierda al peto
        k[16][1] = 235.0 if i == 11 else 390.0  # pierna derecha al peto
        alt_seq[i] = k
    kin_alt = action_net.analyze_sequence_kinematics(alt_seq, same_leg_ts)
    assert kin_alt.alternating_chain is True
    t_alt, _ = action_net.resolve_technique_classification(
        delta=4, new_total=13, competitor="CHUNG", kinematics=kin_alt, neural_pred=None
    )
    assert t_alt == "Combinación", f"Obtenido {t_alt}"

    # 5) Limpieza automática del marcador en entre-tiempo (>= 18s sin marcador visible; replays <18s no reinician)
    tracker = detector.BroadcastScoreboardTracker(stable_frames=2)
    tracker.engine.confirmed_score = (13, 5)
    tracker.engine.high_water_score = (13, 5)
    tracker._last_valid_scoreboard_ts = 100.0
    blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert tracker.process_frame(blank_frame, video_ts=112.0) == []
    ht_evs = tracker.process_frame(blank_frame, video_ts=119.0)
    assert len(ht_evs) == 1 and ht_evs[0]["tecnica"] == "Entre-tiempo / Fin de round"
    assert ht_evs[0]["marcadorChung"] == 0 and ht_evs[0]["marcadorHong"] == 0
    # El corte de entre-tiempo se fecha al inicio del descanso (+2s tras última lectura), no 19s después
    assert abs(float(ht_evs[0]["timestampVideo"]) - 102.0) < 0.05
    assert tracker.engine.high_water_score is None

    # 5b) Al enganchar o re-enganchar un marcador con puntaje > 0 (ej. tras replay o entrada a mitad de round),
    # debe emitir un evento silencioso (puntos=0) para restaurar el marcador oficial en el HUD.
    relock_frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    cv2.rectangle(relock_frame, (320, 95), (388, 138), (220, 140, 20), -1)
    cv2.putText(relock_frame, "5", (342, 129), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    cv2.rectangle(relock_frame, (320, 144), (388, 187), (35, 35, 225), -1)
    cv2.putText(relock_frame, "3", (342, 178), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    sync_evs = []
    for k in range(3):
        evs_k = tracker.process_frame(relock_frame, video_ts=125.0 + k * 0.2)
        if evs_k:
            sync_evs = evs_k
            break
    assert len(sync_evs) == 1 and sync_evs[0]["puntos"] == 0
    assert sync_evs[0]["tecnica"] == "Sincronización oficial del marcador"
    assert sync_evs[0]["marcadorChung"] == 5 and sync_evs[0]["marcadorHong"] == 3

    # 5c) Destello blanco de anotación en Teksport: mientras la casilla azul parpadea en blanco con el rojo fijo,
    # NO debe perder el ancla ni incrementar _miss_streak.
    flash_frame = relock_frame.copy()
    cv2.rectangle(flash_frame, (320, 95), (388, 138), (250, 250, 250), -1)
    cv2.putText(flash_frame, "7", (342, 129), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 120, 20), 3)
    for k in range(12):
        assert tracker.process_frame(flash_frame, video_ts=127.0 + k * 0.2) == []
    assert tracker.blue_box is not None and tracker._miss_streak == 0

    # 6) Deduplicación temporal y biomecánica en ContinuousFeedbackLearner
    with tempfile.TemporaryDirectory() as tmpdir:
        ds = Path(tmpdir)
        (ds / "FightX_005000_chung_p2.npz").write_bytes(b"fake")
        learner = continuous_learner.ContinuousFeedbackLearner(
            events_endpoint="http://127.0.0.1:9999/api/eventos",
            dataset_dir=ds,
            auto_threshold=8,
        )
        # Mismo video + competidor dentro de ±2.0s -> duplicado temporal
        assert learner.is_duplicate_clip("FightX", "CHUNG", 51.2, spin_body_seq, "SPIN_BODY") is True
        # Nuevo timestamp pero aún sin firma -> NO duplicado
        assert learner.is_duplicate_clip("FightX", "CHUNG", 95.0, spin_body_seq, "SPIN_BODY") is False
        learner.notify_auto_clip_saved(True, spin_body_seq, "SPIN_BODY")
        # Misma secuencia biomecánica exacta en otro timestamp -> duplicado biomecánico filtrado
        assert learner.is_duplicate_clip("FightY", "HONG", 140.0, spin_body_seq, "SPIN_BODY") is True


def test_simultaneous_swaps_chains_and_wt6() -> None:
    import action_net

    # 1) Estabilización de swap momentáneo CHUNG <-> HONG en cruce simultáneo + interpolación de oclusión
    n = 12
    chung = np.zeros((n, 17, 3), dtype=np.float32)
    hong = np.zeros((n, 17, 3), dtype=np.float32)
    for t in range(n):
        chung[t, :, 2] = 0.9
        hong[t, :, 2] = 0.9
        # CHUNG a la izquierda (x~260), HONG a la derecha (x~520)
        for j, (dx, dy) in ((5, (-20, -60)), (6, (20, -60)), (11, (-15, 0)), (12, (15, 0)), (15, (-15, 70)), (16, (15, 70))):
            chung[t, j, :2] = [260.0 + dx, 300.0 + dy]
            hong[t, j, :2] = [520.0 + dx, 300.0 + dy]
    # Inyectar swap falso en frame 5 y oclusión en frame 8
    chung[5], hong[5] = hong[5].copy(), chung[5].copy()
    chung[8, 16, :] = [0.0, 0.0, 0.0]

    c_stab, h_stab = action_net.stabilize_competitor_sequences(chung, hong)
    assert c_stab[5, 11, 0] < 320.0 and h_stab[5, 11, 0] > 460.0, "Debe corregir swap CHUNG <-> HONG"
    assert c_stab[8, 16, 2] >= 0.7 and abs(c_stab[8, 16, 0] - 275.0) < 5.0, "Debe interpolar oclusión de 1 frame"

    # 2) Intercambio simultáneo (ambos competidores pateando al mismo tiempo)
    ts = [20.0 + i * 0.08 for i in range(n)]
    c_sim = c_stab.copy()
    h_sim = h_stab.copy()
    for t in (4, 5, 6):
        c_sim[t, 16, 1] = 250.0  # tobillo sobre cadera (300)
        h_sim[t, 15, 1] = 248.0  # rival también pateando
    kin_sim = action_net.analyze_sequence_kinematics(c_sim, ts, opp_kps_seq=h_sim)
    assert kin_sim.simultaneous_exchange is True, "Debe detectar intercambio simultáneo"
    tech_sim, exp_sim = action_net.resolve_technique_classification(
        delta=2, new_total=4, competitor="CHUNG", kinematics=kin_sim, neural_pred=None
    )
    assert tech_sim == "Patada al peto" and "Intercambio simultáneo" in exp_sim

    # 3) Giro a la cabeza +6 pts (actualización WT 2025-2026)
    spin_kin = action_net.KinematicsAnalysis(
        impact_ts=30.0,
        impact_frame_idx=6,
        has_real_spin=True,
        spin_score=0.82,
        peak_zone="HEAD",
        distinct_kicks=1,
        valid_frames=10,
        max_ankle_above_hip=0.75,
        max_ankle_above_shoulder=0.22,
    )
    t6, exp6 = action_net.resolve_technique_classification(
        delta=6, new_total=10, competitor="HONG", kinematics=spin_kin, neural_pred=None
    )
    assert t6 == "Patada con giro a la cabeza" and "+6 pts" in exp6

    # 4) Tracking persistente + votación global en ventana: mantiene CHUNG y HONG incluso con oclusión temporal de color
    import torch

    class _FakeBoxes:
        def __init__(self, xyxy: np.ndarray, conf: np.ndarray):
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)
            self.cls = torch.zeros(len(xyxy), dtype=torch.float32)
            # xywh para BYTETracker
            cx = 0.5 * (xyxy[:, 0] + xyxy[:, 2])
            cy = 0.5 * (xyxy[:, 1] + xyxy[:, 3])
            w = xyxy[:, 2] - xyxy[:, 0]
            h = xyxy[:, 3] - xyxy[:, 1]
            self.xywh = torch.tensor(np.stack([cx, cy, w, h], axis=1), dtype=torch.float32)

        def __len__(self) -> int:
            return int(self.xyxy.shape[0])

        def cpu(self):
            return self

        def __getitem__(self, idx):
            return _FakeBoxes(self.xyxy[idx].numpy(), self.conf[idx].numpy())

    class _FakeKps:
        def __init__(self, data: np.ndarray):
            self.data = torch.tensor(data, dtype=torch.float32)

        def cpu(self):
            return self

    class _FakeRes:
        def __init__(self, xyxy: np.ndarray, kps: np.ndarray):
            self.boxes = _FakeBoxes(xyxy, np.full(len(xyxy), 0.9, dtype=np.float32))
            self.keypoints = _FakeKps(kps)

    n_tr = 8
    tr_frames = []
    tr_results = []
    for t in range(n_tr):
        fr = np.zeros((720, 1280, 3), dtype=np.uint8)
        # CHUNG azul a la izquierda (ocultar color azul en frames 4 y 5 simulando clinch)
        if t not in (4, 5):
            cv2.rectangle(fr, (370, 230), (500, 440), (255, 60, 20), -1)
        # HONG rojo a la derecha
        cv2.rectangle(fr, (730, 230), (860, 440), (20, 30, 240), -1)
        boxes = np.array([[360, 200, 510, 560], [720, 200, 870, 560]], dtype=np.float32)
        kp_c = _make_keypoints(250, 400, 540, x_center=435.0)
        kp_h = _make_keypoints(250, 400, 540, x_center=795.0)
        tr_frames.append(fr)
        tr_results.append(_FakeRes(boxes, np.stack([kp_c, kp_h], axis=0)))

    c_seq, h_seq, _ = detector._extract_tracked_window_sequences(tr_frames, tr_results, kp_conf=0.25)
    assert c_seq.shape == (n_tr, 17, 3) and h_seq.shape == (n_tr, 17, 3)
    # Incluso en frames 4 y 5 donde el color azul estaba ocluido, ByteTrack mantiene CHUNG a la izquierda
    assert float(c_seq[4, 11, 0]) < 520.0 and float(c_seq[5, 11, 0]) < 520.0
    assert float(h_seq[4, 11, 0]) > 700.0 and float(h_seq[5, 11, 0]) > 700.0

    # 5) Limpieza de artefacto diagonal de esquina en marcador WT vertical (evita leer '0' como '4')
    import digit_ocr

    synthetic_box = np.zeros((34, 52, 3), dtype=np.uint8)
    synthetic_box[:, :] = (20, 25, 210)  # fondo rojo HONG
    cv2.putText(synthetic_box, "0", (17, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    # Triángulo diagonal brillante pegado a la esquina inferior derecha (borde del gráfico Eurovision/WT)
    tri = np.array([[39, 33], [51, 33], [51, 17]], dtype=np.int32)
    cv2.fillPoly(synthetic_box, [tri], (245, 245, 210))
    val_clean = detector.read_score_digit(synthetic_box)
    assert val_clean == 0, f"Se esperaba 0 tras limpiar esquina diagonal, obtenido: {val_clean}"
    assert digit_ocr.clean_digit_mask is not None

    # 6) Protección de ancla del marcador: un monitor en pista (abajo) tras entre-tiempo
    # NO debe borrar ever_locked ni reemplazar el marcador oficial arriba-izquierda.
    tracker = detector.BroadcastScoreboardTracker(stable_frames=2, profile="AUTO")
    wt_frame = np.full((720, 1280, 3), 25, dtype=np.uint8)
    cv2.rectangle(wt_frame, (320, 95), (388, 138), (220, 140, 20), -1)
    cv2.putText(wt_frame, "2", (342, 129), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    cv2.rectangle(wt_frame, (320, 144), (388, 187), (35, 35, 225), -1)
    cv2.putText(wt_frame, "0", (342, 178), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    for idx in range(18):
        tracker.process_frame(wt_frame, video_ts=10.0 + idx * 0.2)
    assert tracker.ever_locked is True
    assert tracker._anchor_valid_frames >= 15
    assert tracker.blue_box is not None and abs(tracker.blue_box[1] - 95) <= 6

    # Simular fin de round / replay con falso monitor abajo-derecha (sin marcador arriba)
    fake_monitor = np.full((720, 1280, 3), 25, dtype=np.uint8)
    cv2.rectangle(fake_monitor, (1050, 560), (1120, 602), (220, 140, 20), -1)
    cv2.putText(fake_monitor, "1", (1074, 593), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3)
    cv2.rectangle(fake_monitor, (1150, 560), (1220, 602), (35, 35, 225), -1)
    cv2.putText(fake_monitor, "0", (1174, 593), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3)
    for idx in range(16):
        tracker.process_frame(fake_monitor, video_ts=20.0 + idx * 0.5)
    assert tracker.ever_locked is True, "ever_locked no debe borrarse por falsos candidatos en replays"
    assert tracker.blue_box is None, "El falso monitor inferior debe rechazarse tras consolidar ancla superior"

    # Cuando reaparece el marcador real arriba-izquierda (nuevo round), re-bloquea instantáneamente
    tracker.process_frame(wt_frame, video_ts=40.0)
    assert tracker.blue_box is not None and abs(tracker.blue_box[1] - 95) <= 6

    # 7) Patada al peto con rodilla en cámara NO debe disparar falsa patada a la cabeza,
    # y un atacante solo en escena (opponent=None) no debe pasar check_opponent_contact.
    chambered_body = _make_keypoints(shoulder_y=180.0, hip_y=300.0, ankle_y=265.0, x_center=300.0)
    chambered_body[14] = [320.0, 295.0, 0.95]  # rodilla a altura de cadera
    is_h, is_b = detector.evaluate_kick_geometry(chambered_body)
    assert is_h is False and is_b is True, f"Patada al peto mal clasificada como cabeza: {(is_h, is_b)}"
    solo = detector.CompetitorCandidate(
        bbox=(200.0, 120.0, 300.0, 420.0), area=30000.0, keypoints=chambered_body, label="CHUNG"
    )
    assert detector.check_opponent_contact(solo, None) is False


def test_continuous_learner_pruning_and_busy_deferral() -> None:
    import os
    import tempfile
    from pathlib import Path
    import continuous_learner

    with tempfile.TemporaryDirectory() as tmpdir:
        ds = Path(tmpdir)
        # Crear 24 clips: 1 etiquetado antiguo (debe preservarse) + 23 sin etiqueta
        labeled_id = "MatchA_000100_chung_p2"
        labeled_path = ds / f"{labeled_id}.npz"
        labeled_path.write_bytes(b"labeled")
        os.utime(labeled_path, (1000, 1000))
        (ds / "labels.json").write_text(f'{{"{labeled_id}": "DIRECT_BODY"}}', encoding="utf-8")

        for i in range(23):
            p = ds / f"MatchA_{1000 + i * 100:06d}_hong_p2.npz"
            p.write_bytes(b"auto")
            os.utime(p, (2000 + i, 2000 + i))

        learner = continuous_learner.ContinuousFeedbackLearner(
            events_endpoint="http://127.0.0.1:9999/api/eventos",
            dataset_dir=ds,
            max_local_clips=20,
            min_retrain_interval_sec=0.0,
        )
        removed = learner.prune_local_dataset_if_needed()
        assert removed == 4, f"Debía podar 4 clips excedentes, podó {removed}"
        assert labeled_path.is_file(), "El clip etiquetado por humano nunca debe eliminarse al podar"
        assert len(list(ds.glob("*.npz"))) == 20

        # Mientras el worker está ocupado analizando en vivo, retrain automático se difiere
        learner.set_busy(True)
        started = learner.trigger_retrain_async("auto_test", force=False)
        assert started is False
        assert learner._deferred_retrain_reason == "auto_test"


def test_skip_label_exclusion_and_dataset_miner_filter() -> None:
    import tempfile
    from pathlib import Path
    import mine_dataset
    import train_action_net

    rng = np.random.default_rng(42)
    with tempfile.TemporaryDirectory() as tmpdir:
        ds = Path(tmpdir)
        # Clip real de patada al peto (debe incluirse) + clip pausa marcado SKIP (debe excluirse aunque auto_verified=True)
        kick_seq = train_action_net._synthesize_single_sequence("DIRECT_BODY", rng)
        idle_seq = np.zeros((16, 17, 3), dtype=np.float32)
        for j, (x, y) in (
            (5, (280, 180)),
            (6, (320, 180)),
            (9, (290, 235)),
            (10, (310, 235)),
            (11, (285, 280)),
            (12, (315, 280)),
            (15, (285, 420)),
            (16, (315, 420)),
        ):
            idle_seq[:, j, :] = [x, y, 0.9]

        kick_path = ds / "FightZ_001000_chung_p2.npz"
        idle_path = ds / "FightZ_002000_hong_p1.npz"
        np.savez_compressed(kick_path, keypoints=kick_seq, label="DIRECT_BODY", auto_verified=True)
        np.savez_compressed(idle_path, keypoints=idle_seq, label="PUNCH", auto_verified=True)

        labels_path = ds / "labels.json"
        labels_path.write_text(
            '{"FightZ_001000_chung_p2": "DIRECT_BODY", "FightZ_002000_hong_p1": "SKIP"}',
            encoding="utf-8",
        )

        xs, ys, n_human, n_auto = train_action_net.load_real_dataset(ds, labels_path, rng, aug_factor=2)
        assert n_human == 1 and n_auto == 0, f"SKIP debía excluirse; obtenido human={n_human}, auto={n_auto}"
        assert len(xs) == len(ys) and len(xs) >= 3
        assert mine_dataset.is_informative_clip(kick_path) is True
        assert mine_dataset.is_informative_clip(idle_path) is False

        # Descubrimiento automático: filtro de candidatos, detección de playlists/canales y deduplicación
        assert mine_dataset.is_valid_match_candidate("World Taekwondo Grand Prix Final M-68kg", 620) is True
        assert mine_dataset.is_valid_match_candidate("Taekwondo Poomsae Final 2025", 400) is False
        assert mine_dataset.is_valid_match_candidate("Amazing spinning kick #shorts", 30) is False
        assert mine_dataset.is_valid_match_candidate("Quick clip", 90) is False
        assert mine_dataset._is_playlist_or_channel_url("https://www.youtube.com/@WorldTaekwondo/videos") is True
        assert mine_dataset._is_playlist_or_channel_url("https://www.youtube.com/playlist?list=PL12345") is True
        assert mine_dataset._is_playlist_or_channel_url("https://www.youtube.com/watch?v=BrAVR_Zo3sQ") is False
        seen_ids = mine_dataset.collect_already_mined_ids(ds)
        assert "FightZ" in seen_ids

        # Selección de transmisiones comprobadas para re-escanear en modo --rare-only
        (ds / "mined_videos.json").write_text(
            '{"GoodStreamA": {"url": "https://www.youtube.com/watch?v=GoodStreamA", "clips": 25}, '
            '"LowStreamB": {"url": "https://www.youtube.com/watch?v=LowStreamB", "clips": 2}, '
            '"GoodStreamC": {"url": "https://www.youtube.com/watch?v=GoodStreamC", "clips": 14}}',
            encoding="utf-8",
        )
        top_streams = mine_dataset.pick_top_proven_streams(ds, count=2, already_rare_mined=set(), min_clips=8)
        assert len(top_streams) == 2 and "GoodStreamA" in top_streams[0] and "t=1200s" in top_streams[0]
        assert "GoodStreamC" in top_streams[1]

        # Auto-etiquetado por marcador oficial + filtro anti-IVR
        import action_net

        ts_idle = [i * 0.08 for i in range(len(idle_seq))]
        ts_kick = [i * 0.08 for i in range(len(kick_seq))]
        lbl_idle, av_idle = action_net.auto_label_clip_kinematics(idle_seq, ts_idle, delta=3)
        assert lbl_idle is None and av_idle is False, "IVR/pausa estática no debe auto-verificarse"
        lbl_spin6, av_spin6 = action_net.auto_label_clip_kinematics(kick_seq, ts_kick, delta=6, has_spin=True, spin_score=0.7)
        assert lbl_spin6 == "SPIN_HEAD" and av_spin6 is True

        # Auto-upload en segundo plano se desactiva limpiamente con TKD_DISABLE_AUTO_SUPABASE=1
        import os
        import dataset_store

        prev_flag = os.environ.get("TKD_DISABLE_AUTO_SUPABASE")
        os.environ["TKD_DISABLE_AUTO_SUPABASE"] = "1"
        try:
            assert dataset_store.enqueue_clip_upload("test_clip", kick_path) is False
        finally:
            if prev_flag is None:
                os.environ.pop("TKD_DISABLE_AUTO_SUPABASE", None)
            else:
                os.environ["TKD_DISABLE_AUTO_SUPABASE"] = prev_flag


if __name__ == "__main__":
    test_hsv_classification_and_center_filter()
    test_body_and_head_kick_rules_and_cooldown()
    test_session_helpers_and_engine_reset()
    test_scoreboard_locator_and_event_engine()
    test_youtube_cookies_and_live_reconnect()
    test_action_net_and_spin_disambiguation()
    test_referee_gamjeom_signal_detection()
    test_round_reset_downward_sync_and_continuous_learner()
    test_complex_kicks_spin_bonus_halftime_and_dedup()
    test_simultaneous_swaps_chains_and_wt6()
    test_continuous_learner_pruning_and_busy_deferral()
    test_skip_label_exclusion_and_dataset_miner_filter()
    print("[OK] Todas las pruebas de vision-worker pasaron correctamente.")
