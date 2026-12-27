#!/usr/bin/env python3
"""
tkd-stream-poc | Extractor Masivo de Dataset en Lote (sin Render, sin Modal, sin HUD).

Procesa una o varias URLs de combates de YouTube (o archivos .mp4) a máxima velocidad en CPU,
extrae clips únicos (.npz + .jpg) con ScoreDigitCNN + YOLOv8-Pose + ByteTrack, filtra
automáticamente pausas/frames sin acción real y, opcionalmente, sincroniza todo con Supabase.

Uso:
  # Extraer clips de 1 o más combates de YouTube:
  ./venv/bin/python mine_dataset.py --url "https://www.youtube.com/watch?v=BrAVR_Zo3sQ&t=891s"

  # Desde un archivo con 1 URL por línea (combates.txt):
  ./venv/bin/python mine_dataset.py --urls-file combates.txt --max-minutes 12 --sync-supabase

  # Luego abrir el etiquetador turbo con teclado (1-6, X=descartar):
  ./venv/bin/python label_clips.py --clips ./dataset --out labeler.html
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import action_net
import detector
from dataset_store import DEFAULT_DATASET_DIR, SupabaseDatasetStore


def is_informative_clip(npz_path: Path) -> bool:
    """
    Filtra clips de baja calidad (pausas, árbitro hablando o competidor inmóvil)
    revisando la cinemática real guardada en keypoints.
    """
    try:
        with np.load(str(npz_path), allow_pickle=False) as d:
            if "keypoints" not in d:
                return False
            kps = d["keypoints"]
            ts = d["timestamps"].tolist() if "timestamps" in d else [i * 0.08 for i in range(len(kps))]
        kin = action_net.analyze_sequence_kinematics(kps, ts)
        if kin.valid_frames < 5:
            return False
        has_kick = kin.max_ankle_above_hip >= -0.05
        has_punch = kin.max_wrist_ext >= 0.72
        has_spin = kin.has_real_spin or kin.spin_score >= 0.35
        return bool(has_kick or has_punch or has_spin)
    except Exception:
        return False


def collect_urls(urls: List[str], urls_file: str) -> List[str]:
    out: List[str] = []
    for u in urls:
        clean = (u or "").strip()
        if clean:
            out.append(clean)
    if urls_file:
        p = Path(urls_file)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if clean and not clean.startswith("#"):
                    out.append(clean)
    return out


def auto_label_existing_dataset(dataset_dir: Path) -> Tuple[int, int, int]:
    """
    Aplica el oráculo automático del marcador oficial + filtro anti-IVR a todos los .npz
    existentes en dataset_dir (sin tocar las etiquetas humanas en labels.json).
    Retorna (actualizados, auto_verificados, descartados_o_estaticos).
    """
    import json

    labels_file = dataset_dir / "labels.json"
    human_labels: Dict[str, str] = {}
    if labels_file.is_file():
        try:
            human_labels = json.loads(labels_file.read_text(encoding="utf-8"))
        except Exception:
            human_labels = {}

    updated = 0
    verified = 0
    unverified = 0
    for npz_path in sorted(dataset_dir.glob("*.npz")):
        try:
            with np.load(str(npz_path), allow_pickle=False) as d:
                payload = {k: d[k] for k in d.files}
            kps = payload["keypoints"]
            ts = payload["timestamps"].tolist() if "timestamps" in payload else [i * 0.08 for i in range(len(kps))]
            delta = int(payload["delta"]) if "delta" in payload else 0
            has_spin = bool(payload["has_spin"]) if "has_spin" in payload else False
            spin_score = float(payload["spin_score"]) if "spin_score" in payload else 0.0
            old_lbl = str(payload["label"]) if "label" in payload else ""
            old_av = bool(payload["auto_verified"]) if "auto_verified" in payload else False

            if npz_path.stem in human_labels:
                continue

            new_lbl, new_av = action_net.auto_label_clip_kinematics(
                kps_seq=kps,
                timestamps=ts,
                delta=delta,
                has_spin=has_spin,
                spin_score=spin_score,
            )
            final_lbl = new_lbl or old_lbl or "DIRECT_BODY"
            if new_av:
                verified += 1
            else:
                unverified += 1

            if final_lbl != old_lbl or bool(new_av) != old_av:
                payload["label"] = np.array(final_lbl)
                payload["auto_verified"] = np.array(bool(new_av))
                tmp = npz_path.with_suffix(".tmp.npz")
                np.savez_compressed(str(tmp), **payload)
                tmp.replace(npz_path)
                updated += 1
        except Exception:
            continue

    print(
        f"[AUTO-LABEL] Dataset procesado: {verified} clips auto-verificados listos para entrenar, "
        f"{unverified} estáticos/dudosos excluidos, {updated} archivos .npz actualizados "
        f"(etiquetas humanas preservadas: {len(human_labels)}).",
        flush=True,
    )
    return updated, verified, unverified


def main() -> int:
    parser = argparse.ArgumentParser(description="Extractor masivo de clips reales de Taekwondo WT.")
    parser.add_argument("--url", action="append", default=[], help="URL de YouTube o ruta .mp4 (repetible).")
    parser.add_argument("--urls-file", type=str, default="", help="Archivo .txt con 1 URL por línea.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_DATASET_DIR), help="Carpeta destino del dataset.")
    parser.add_argument("--profile", type=str, default="AUTO", help="Perfil de marcador (AUTO, WT_VERTICAL, HORIZONTAL_CHILE).")
    parser.add_argument("--skip", type=int, default=2, help="Frames saltados entre lecturas (default: 2; usa 3 en streams largos).")
    parser.add_argument("--max-minutes", type=float, default=12.0, help="Duración máxima en minutos por tramo (o video si --slices=1).")
    parser.add_argument("--slices", type=int, default=1, help="Cantidad de tramos espaciados a muestrear en videos de varias horas (default: 1).")
    parser.add_argument("--step-minutes", type=float, default=35.0, help="Salto en minutos entre tramos cuando --slices > 1 (default: 35).")
    parser.add_argument("--cookies-browser", type=str, default=None, help="Navegador para cookies de YouTube (chrome, firefox, safari).")
    parser.add_argument("--cookies-file", type=str, default=None, help="Archivo cookies.txt opcional.")
    parser.add_argument("--prune-idle", action="store_true", help="Elimina clips nuevos donde no haya patada, giro ni puño.")
    parser.add_argument("--auto-label-existing", action="store_true", help="Auto-etiqueta clips existentes con el oráculo del marcador oficial + filtro anti-IVR.")
    parser.add_argument("--sync-supabase", action="store_true", help="Sube los clips extraídos/etiquetados a Supabase si está configurado.")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.auto_label_existing and not args.url and not args.urls_file:
        auto_label_existing_dataset(out_dir)
        if args.sync_supabase:
            store = SupabaseDatasetStore()
            if store.configured:
                store.push_local_dataset(out_dir)
        return 0

    targets = collect_urls(args.url, args.urls_file)
    if not targets:
        print("[ERROR] Pasa al menos un --url, --urls-file o --auto-label-existing.")
        return 1

    before_set = {p.stem for p in out_dir.glob("*.npz")}

    print(f"[MINER] Precargando YOLOv8-Pose + TkdTemporalNet para {len(targets)} combate(s)...", flush=True)
    yolo_model = detector.YOLO(detector.DEFAULT_MODEL)
    action_clf = action_net.ActionNetInference()

    total_events = 0
    slice_sec = max(60.0, float(args.max_minutes) * 60.0)
    step_sec = max(slice_sec, float(args.step_minutes) * 60.0)
    num_slices = max(1, int(args.slices))
    store = SupabaseDatasetStore() if args.sync_supabase else None

    try:
        for idx, raw_url in enumerate(targets, start=1):
            vid = detector.extract_video_id(raw_url)
            cur_start = detector.parse_start_seconds(raw_url)
            for s_idx in range(1, num_slices + 1):
                tag = f"{idx}/{len(targets)}" + (f" · tramo {s_idx}/{num_slices}" if num_slices > 1 else "")
                print(f"\n[MINER {tag}] Analizando {vid} desde t={cur_start:.0f}s ({cur_start/60.0:.1f} min)...", flush=True)
                res = detector.analyze_video_once(
                    url=raw_url,
                    endpoint="",  # Modo batch offline: cero tráfico hacia Render
                    video_id=vid,
                    start_sec=cur_start,
                    preloaded_model=yolo_model,
                    preloaded_action_net=action_clf,
                    save_clips_dir=str(out_dir),
                    scoreboard_profile=args.profile,
                    skip=args.skip,
                    max_video_seconds=slice_sec,
                    max_wall_seconds=max(180.0, float(args.max_minutes) * 90.0),
                    cookies_path=args.cookies_file,
                    cookies_browser=args.cookies_browser,
                )
                total_events += int(res.get("eventsSent") or 0)
                print(f"[MINER {tag}] Resultado: {res}", flush=True)

                if res.get("status") != "done":
                    break
                last_ts = float(res.get("lastTimestamp") or 0.0)
                # Si el video terminó antes de completar el tramo, ya llegamos al final (no es stream de varias horas)
                if last_ts < (cur_start + slice_sec - 20.0):
                    break
                cur_start += step_sec

            # Sincronizar al terminar cada video para no perder progreso si el usuario detiene luego
            if store is not None and store.configured:
                store.push_local_dataset(out_dir)
    except KeyboardInterrupt:
        print("\n[MINER] Detenido por usuario (Ctrl+C). Guardando y limpiando clips capturados hasta ahora...", flush=True)

    after_files = sorted(out_dir.glob("*.npz"))
    new_files = [p for p in after_files if p.stem not in before_set]

    pruned = 0
    if args.prune_idle:
        for npz in new_files:
            if not is_informative_clip(npz):
                npz.unlink(missing_ok=True)
                npz.with_suffix(".jpg").unlink(missing_ok=True)
                pruned += 1

    kept_new = len(new_files) - pruned
    print(
        f"\n[MINER OK] Combates: {len(targets)} | Eventos: {total_events} | "
        f"Clips nuevos conservados: {kept_new} (descartados sin acción: {pruned}).",
        flush=True,
    )

    if store is not None and store.configured:
        store.push_local_dataset(out_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
