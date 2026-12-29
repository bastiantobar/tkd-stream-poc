#!/usr/bin/env python3
"""
tkd-stream-poc | Extractor Masivo y Descubridor Automático de Dataset (sin Render, sin Modal, sin HUD).

Soporta:
  1) Descubrimiento automático de combates WT en YouTube (--auto-discover N)
  2) Playlists y canales completos de YouTube (--url "https://www.youtube.com/playlist?list=..." o /@WorldTaekwondo/videos)
  3) URLs individuales o archivos combates.txt (--url / --urls-file)
  4) Deduplicación automática de videos ya minados (dataset/mined_videos.json)
  5) Auto-etiquetado por marcador oficial + filtro anti-IVR + sincronización incremental a Supabase

Uso:
  # Descubrir y minar automáticamente 6 combates nuevos de WT y subir a Supabase:
  ./venv/bin/python mine_dataset.py --auto-discover 6 --slices 3 --max-minutes 10 --skip 3 --prune-idle --sync-supabase

  # Minar una playlist o canal entero (solo combates nuevos):
  ./venv/bin/python mine_dataset.py --url "https://www.youtube.com/@WorldTaekwondo/videos" --max-videos 8 --prune-idle --sync-supabase

  # Re-etiquetar automáticamente clips ya existentes en disco:
  ./venv/bin/python mine_dataset.py --auto-label-existing --sync-supabase
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

import action_net
import detector
from dataset_store import DEFAULT_DATASET_DIR, SupabaseDatasetStore

DEFAULT_DISCOVER_QUERIES: List[str] = [
    "Campeonato Nacional Taekwondo Chile",
    "Taekwondo Chile torneo",
    "World Taekwondo Grand Prix",
    "World Taekwondo Championships",
]

EXCLUDED_TITLE_TOKENS = (
    "poomsae",
    "tutorial",
    "how to",
    "vlog",
    "interview",
    "podcast",
    "reaction",
    "weigh-in",
    "opening ceremony",
    "closing ceremony",
    "medal ceremony",
    "press conference",
    "#shorts",
)

_CLIP_VID_RE = re.compile(r"^([A-Za-z0-9_-]{6,})_\d+_")


def is_informative_clip(npz_path: Path) -> bool:
    """
    Filtra clips de baja calidad (pausas, IVR estático o competidor inmóvil)
    revisando velocidad real de extremidades y cinemática guardada en keypoints.
    """
    try:
        with np.load(str(npz_path), allow_pickle=False) as d:
            if "keypoints" not in d:
                return False
            kps = d["keypoints"]
            ts = d["timestamps"].tolist() if "timestamps" in d else [i * 0.08 for i in range(len(kps))]
        vf, max_vel = action_net.compute_limb_motion_velocity(kps)
        if vf >= 5 and max_vel >= 0.85:
            return True
        kin = action_net.analyze_sequence_kinematics(kps, ts)
        if kin.valid_frames < 5:
            return False
        has_kick = kin.max_ankle_above_hip >= -0.05
        has_punch = kin.max_wrist_ext >= 0.85
        has_spin = kin.has_real_spin or kin.spin_score >= 0.45
        return bool(has_kick or has_punch or has_spin)
    except Exception:
        return False


def is_valid_match_candidate(
    title: str, duration_sec: Optional[float], min_duration_sec: float = 210.0
) -> bool:
    """Filtra videos que no son combates/transmisiones reales de Kyorugi (Shorts, Poomsae, ceremonias, entrevistas)."""
    low = (title or "").strip().lower()
    if any(tok in low for tok in EXCLUDED_TITLE_TOKENS):
        return False
    if duration_sec is not None and duration_sec > 0 and duration_sec < min_duration_sec:
        return False
    return True


def _is_playlist_or_channel_url(url: str) -> bool:
    low = (url or "").strip().lower()
    if low.startswith("ytsearch"):
        return True
    if "youtube.com/" not in low and "youtu.be/" not in low:
        return False
    if "/watch?" in low and "list=" not in low:
        return False
    return any(
        tok in low
        for tok in ("/playlist", "list=", "/@", "/channel/", "/c/", "/user/", "/videos", "/streams")
    )


def _load_mined_history(dataset_dir: Path, filename: str = "mined_videos.json") -> Dict[str, Any]:
    hist_path = dataset_dir / filename
    data: Dict[str, Any] = {}
    if hist_path.is_file():
        try:
            loaded = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}
    return data


def _save_mined_history(dataset_dir: Path, data: Dict[str, Any], filename: str = "mined_videos.json") -> None:
    hist_path = dataset_dir / filename
    tmp_path = dataset_dir / f"{filename}.tmp"
    tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_path.replace(hist_path)


def pick_top_proven_streams(
    dataset_dir: Path,
    count: int,
    already_rare_mined: Set[str],
    min_clips: int = 8,
    start_offset_sec: int = 1200,
) -> List[str]:
    """
    Elige las N transmisiones más productivas ya comprobadas en mined_videos.json
    (que sabemos que tienen marcador legible) para barrer tramos profundos en modo --rare-only.
    """
    hist = _load_mined_history(dataset_dir, "mined_videos.json")
    ranked: List[Tuple[int, str, str]] = []
    for vid, info in hist.items():
        if not isinstance(info, dict) or vid in already_rare_mined:
            continue
        clips_n = int(info.get("clips") or 0)
        url = str(info.get("url") or f"https://www.youtube.com/watch?v={vid}").strip()
        if clips_n >= min_clips and url:
            ranked.append((clips_n, vid, url))
    ranked.sort(key=lambda x: x[0], reverse=True)
    picked: List[str] = []
    for clips_n, vid, url in ranked[: max(0, int(count))]:
        sep = "&" if "?" in url else "?"
        deep_url = url if "t=" in url else f"{url}{sep}t={start_offset_sec}s"
        picked.append(deep_url)
        print(f"[REVISIT] Transmisión comprobada ({clips_n} clips previos): {vid} desde t={start_offset_sec//60}m", flush=True)
    return picked


def collect_already_mined_ids(dataset_dir: Path) -> Set[str]:
    """Combina video_ids registrados en mined_videos.json y los ya presentes en clips .npz locales."""
    seen: Set[str] = set(_load_mined_history(dataset_dir).keys())
    for p in dataset_dir.glob("*.npz"):
        m = _CLIP_VID_RE.match(p.stem)
        if m:
            seen.add(m.group(1))
    return seen


def _ytdlp_flat_extract(
    target: str,
    max_entries: int = 20,
    cookies_file: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> List[Dict[str, Any]]:
    import yt_dlp

    opts: Dict[str, Any] = {
        "extract_flat": True,
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "playlistend": max(1, int(max_entries)),
        "ignoreerrors": True,
    }
    if cookies_file:
        opts["cookiefile"] = cookies_file
    elif cookies_browser:
        opts["cookiesfrombrowser"] = (cookies_browser,)

    out: List[Dict[str, Any]] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(target, download=False)
        if not info:
            return out
        entries = info.get("entries")
        if entries is None:
            entries = [info]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vid = str(entry.get("id") or "").strip()
            raw_url = str(entry.get("url") or entry.get("webpage_url") or "").strip()
            if not vid and raw_url:
                vid = detector.extract_video_id(raw_url)
            if not vid or len(vid) < 6:
                continue
            full_url = (
                raw_url
                if raw_url.startswith("http")
                else f"https://www.youtube.com/watch?v={vid}"
            )
            dur = entry.get("duration")
            out.append(
                {
                    "id": vid,
                    "url": full_url,
                    "title": str(entry.get("title") or ""),
                    "duration": float(dur) if isinstance(dur, (int, float)) else None,
                }
            )
    return out


def discover_new_match_urls(
    count: int,
    already_mined: Set[str],
    queries: Optional[List[str]] = None,
    min_duration_sec: float = 900.0,
    cookies_file: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> List[str]:
    """Busca automáticamente transmisiones largas de Taekwondo (Chile, Grand Prix, Mundiales) omitiendo ya minados."""
    search_queries = queries or DEFAULT_DISCOVER_QUERIES
    per_query = max(10, int(count) * 3)
    picked: List[str] = []
    seen_now: Set[str] = set(already_mined)

    for q in search_queries:
        if len(picked) >= count:
            break
        print(f"[DISCOVER] Buscando transmisiones largas (>={int(min_duration_sec//60)}m): '{q}'...", flush=True)
        try:
            entries = _ytdlp_flat_extract(
                f"ytsearch{per_query}:{q}",
                max_entries=per_query,
                cookies_file=cookies_file,
                cookies_browser=cookies_browser,
            )
        except Exception as exc:
            print(f"[DISCOVER] Error buscando '{q}': {exc}", flush=True)
            continue

        for e in entries:
            vid = e["id"]
            if vid in seen_now:
                continue
            if not is_valid_match_candidate(e["title"], e["duration"], min_duration_sec=min_duration_sec):
                continue
            seen_now.add(vid)
            picked.append(e["url"])
            dur_txt = f"{e['duration']/60.0:.0f}m" if e["duration"] else "?"
            print(f"  + [{len(picked)}/{count}] {vid} ({dur_txt}) · {e['title'][:72]}", flush=True)
            if len(picked) >= count:
                break

    return picked


def collect_urls(
    urls: List[str],
    urls_file: str,
    max_per_playlist: int = 12,
    already_mined: Optional[Set[str]] = None,
    force_remine: bool = False,
    cookies_file: Optional[str] = None,
    cookies_browser: Optional[str] = None,
) -> List[str]:
    raw_inputs: List[str] = []
    for u in urls:
        clean = (u or "").strip()
        if clean:
            raw_inputs.append(clean)
    if urls_file:
        p = Path(urls_file)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if clean and not clean.startswith("#"):
                    raw_inputs.append(clean)

    skip_ids: Set[str] = set() if force_remine else set(already_mined or set())
    out: List[str] = []
    seen_out: Set[str] = set()

    for item in raw_inputs:
        if _is_playlist_or_channel_url(item):
            print(f"[PLAYLIST] Expandiendo hasta {max_per_playlist} videos desde: {item}", flush=True)
            try:
                entries = _ytdlp_flat_extract(
                    item,
                    max_entries=max_per_playlist * 3,
                    cookies_file=cookies_file,
                    cookies_browser=cookies_browser,
                )
            except Exception as exc:
                print(f"[PLAYLIST] No se pudo expandir {item}: {exc}", flush=True)
                continue
            added = 0
            for e in entries:
                vid = e["id"]
                if vid in skip_ids or vid in seen_out:
                    continue
                if not is_valid_match_candidate(e["title"], e["duration"]):
                    continue
                seen_out.add(vid)
                out.append(e["url"])
                added += 1
                print(f"  + {vid} · {e['title'][:72]}", flush=True)
                if added >= max_per_playlist:
                    break
        else:
            vid = detector.extract_video_id(item)
            if not force_remine and vid and vid in skip_ids:
                print(f"[SKIP] Video ya minado previamente (usa --force-remine para repetir): {vid}", flush=True)
                continue
            if vid:
                seen_out.add(vid)
            out.append(item)

    return out


def auto_label_existing_dataset(dataset_dir: Path) -> Tuple[int, int, int]:
    """
    Aplica el oráculo automático del marcador oficial + filtro anti-IVR a todos los .npz
    existentes en dataset_dir (sin tocar las etiquetas humanas en labels.json).
    Retorna (actualizados, auto_verificados, descartados_o_estaticos).
    """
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
    parser = argparse.ArgumentParser(description="Extractor masivo y descubridor automático de clips de Taekwondo WT.")
    parser.add_argument("--url", action="append", default=[], help="URL de video, playlist o canal de YouTube, o ruta .mp4 (repetible).")
    parser.add_argument("--urls-file", type=str, default="", help="Archivo .txt con 1 URL (video/playlist/canal) por línea.")
    parser.add_argument("--auto-discover", type=int, default=0, help="Descubre y mina automáticamente N transmisiones largas (Chile, Grand Prix, Mundiales).")
    parser.add_argument("--revisit-top", type=int, default=0, help="Re-escanea tramos profundos de las N transmisiones más productivas ya comprobadas (ideal con --rare-only).")
    parser.add_argument("--rare-only", action="store_true", help="Modo cazador rápido: omite +2/+3 normales y guarda solo clases escasas (SPIN_BODY, SPIN_HEAD, COMBO, PUNCH).")
    parser.add_argument("--min-minutes", type=float, default=15.0, help="Duración mínima en minutos para aceptar videos en --auto-discover (default: 15).")
    parser.add_argument("--query", action="append", default=[], help="Búsqueda personalizada para --auto-discover (repetible).")
    parser.add_argument("--max-videos", type=int, default=10, help="Máximo de videos nuevos a extraer por cada playlist o canal (default: 10).")
    parser.add_argument("--force-remine", action="store_true", help="Permite volver a minar videos ya registrados en mined_videos.json.")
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

    if args.auto_label_existing and not args.url and not args.urls_file and args.auto_discover <= 0:
        auto_label_existing_dataset(out_dir)
        if args.sync_supabase:
            store = SupabaseDatasetStore()
            if store.configured:
                store.push_local_dataset(out_dir)
        return 0

    if not args.cookies_file and not args.cookies_browser:
        default_cookies = Path(__file__).resolve().parent / "cookies.txt"
        if default_cookies.is_file():
            args.cookies_file = str(default_cookies)
            print(f"[INFO] Usando cookies detectadas automáticamente: {default_cookies}", flush=True)

    hist_filename = "rare_mined_videos.json" if args.rare_only else "mined_videos.json"
    already_mined = (
        set(_load_mined_history(out_dir, hist_filename).keys())
        if args.rare_only
        else collect_already_mined_ids(out_dir)
    )
    targets = collect_urls(
        args.url,
        args.urls_file,
        max_per_playlist=max(1, int(args.max_videos)),
        already_mined=already_mined,
        force_remine=args.force_remine,
        cookies_file=args.cookies_file,
        cookies_browser=args.cookies_browser,
    )
    if args.revisit_top > 0:
        revisit_urls = pick_top_proven_streams(
            out_dir,
            count=int(args.revisit_top),
            already_rare_mined=already_mined | {detector.extract_video_id(u) for u in targets},
        )
        targets.extend(revisit_urls)
    if args.auto_discover > 0:
        discovered = discover_new_match_urls(
            count=int(args.auto_discover),
            already_mined=already_mined | {detector.extract_video_id(u) for u in targets},
            queries=args.query if args.query else None,
            min_duration_sec=max(60.0, float(args.min_minutes) * 60.0),
            cookies_file=args.cookies_file,
            cookies_browser=args.cookies_browser,
        )
        targets.extend(discovered)

    if not targets:
        print("[INFO] No hay videos nuevos para minar (todos ya fueron procesados o no pasaste --url / --auto-discover / --revisit-top).")
        return 0

    before_set = {p.stem for p in out_dir.glob("*.npz")}
    mined_history = _load_mined_history(out_dir, hist_filename)

    mode_banner = "CAZADOR CLASES RARAS (SPIN_BODY/SPIN_HEAD/COMBO/PUNCH)" if args.rare_only else "COMPLETO"
    print(f"[MINER · {mode_banner}] Precargando YOLOv8-Pose + TkdTemporalNet para {len(targets)} transmisión(es)...", flush=True)
    yolo_model = detector.YOLO(detector.DEFAULT_MODEL)
    action_clf = action_net.ActionNetInference()

    total_events = 0
    slice_sec = max(60.0, float(args.max_minutes) * 60.0)
    step_sec = max(slice_sec, float(args.step_minutes) * 60.0)
    num_slices = max(1, int(args.slices))
    store = SupabaseDatasetStore() if args.sync_supabase else None

    try:
        auth_blocked = False
        for idx, raw_url in enumerate(targets, start=1):
            if auth_blocked:
                break
            vid = detector.extract_video_id(raw_url)
            cur_start = detector.parse_start_seconds(raw_url)
            vid_events = 0
            vid_clips = 0
            succeeded_slices = 0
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
                    rare_only=args.rare_only,
                )
                ev_n = int(res.get("eventsSent") or 0)
                cl_n = int(res.get("clipsSaved") or 0)
                vid_events += ev_n
                vid_clips += cl_n
                total_events += ev_n
                print(f"[MINER {tag}] Resultado: {res}", flush=True)

                if res.get("status") != "done":
                    err_msg = str(res.get("message") or "")
                    if "Sign in to confirm" in err_msg or "confirm you’re not a bot" in err_msg or "not a bot" in err_msg:
                        print(
                            "\n[WARN] YouTube solicitó iniciar sesión. Deteniendo lote para no repetir errores.\n"
                            "       Vuelve a lanzar con tu navegador autenticado: ./scripts/minar_dataset.command --cookies-browser chrome\n"
                            "       (o guarda tus cookies en vision-worker/cookies.txt).",
                            flush=True,
                        )
                        auth_blocked = True
                    break
                succeeded_slices += 1
                last_ts = float(res.get("lastTimestamp") or 0.0)
                # Si el video terminó antes de completar el tramo, ya llegamos al final (no es stream de varias horas)
                if last_ts < (cur_start + slice_sec - 20.0):
                    break
                cur_start += step_sec

            if vid and succeeded_slices > 0:
                mined_history[vid] = {
                    "url": raw_url,
                    "events": vid_events,
                    "clips": vid_clips,
                    "rareOnly": bool(args.rare_only),
                    "minedAt": datetime.now(timezone.utc).isoformat(),
                }
                _save_mined_history(out_dir, mined_history, hist_filename)

            # Sincronizar al terminar cada video solo si hubo avance
            if succeeded_slices > 0 and store is not None and store.configured:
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
