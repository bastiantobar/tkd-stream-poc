"""
Ciclo de aprendizaje continuo ($0) para TkdTemporalNet:
- Escucha correcciones humanas en vivo desde event-broker (GET /api/eventos/feedback) con backoff adaptativo.
- Mantiene un índice ligero en memoria (refrescado por mtime del directorio) para emparejar clips .npz
  sin escanear el disco en cada detección.
- Aplica tope y rotación automática del dataset local (sin borrar nunca clips etiquetados por humanos).
- Difiere reentrenamientos automáticos mientras el worker está ocupado analizando un combate en vivo,
  aplica enfriamiento mínimo y recarga los pesos en caliente (hot-reload) sin reiniciar el worker.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests

VALID_ACTION_LABELS = {
    "DIRECT_BODY",
    "DIRECT_HEAD",
    "SPIN_BODY",
    "SPIN_HEAD",
    "COMBO",
    "PUNCH",
}

DEFAULT_LOCAL_DATASET_DIR = Path(__file__).resolve().parent / "dataset"
DEFAULT_LOCAL_MODEL_PATH = Path(__file__).resolve().parent / "models" / "tkd_action_net.pt"

_CLIP_RE = re.compile(r"^(.+)_(\d{4,7})_(chung|hong)_p(\d+)$", re.IGNORECASE)


def derive_feedback_endpoint(events_endpoint: str) -> str:
    return f"{events_endpoint.rstrip('/')}/feedback"


class ContinuousFeedbackLearner:
    """Hilo en segundo plano que convierte cada corrección humana en mejoras reales de la red neuronal."""

    def __init__(
        self,
        events_endpoint: str,
        action_clf: Optional[object] = None,
        dataset_dir: Optional[Path] = None,
        model_path: Optional[Path] = None,
        human_threshold: int = 3,
        auto_threshold: int = 8,
        poll_interval: float = 4.0,
        max_poll_interval: float = 15.0,
        max_local_clips: int = 250,
        min_retrain_interval_sec: float = 300.0,
        status_callback: Optional[Callable[[str, str], None]] = None,
    ):
        self.events_endpoint = events_endpoint
        self.feedback_url = derive_feedback_endpoint(events_endpoint)
        self.action_clf = action_clf
        self.dataset_dir = Path(dataset_dir or DEFAULT_LOCAL_DATASET_DIR)
        self.model_path = Path(model_path or DEFAULT_LOCAL_MODEL_PATH)
        self.human_threshold = max(1, int(human_threshold))
        self.auto_threshold = max(3, int(auto_threshold))
        self.poll_interval = max(1.5, float(poll_interval))
        self.max_poll_interval = max(self.poll_interval, float(max_poll_interval))
        self.max_local_clips = max(20, int(max_local_clips))
        self.min_retrain_interval_sec = max(0.0, float(min_retrain_interval_sec))
        self.status_callback = status_callback

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._retraining = False
        self._worker_busy = False
        self._deferred_retrain_reason: Optional[str] = None
        self._last_feedback_id = 0
        self._thread: Optional[threading.Thread] = None
        self._session = requests.Session()
        self._recent_sigs: Dict[str, List[np.ndarray]] = {}
        self._signatures_warmed = False

        # Índice en memoria: clip_id -> (vid_lower, timestamp_sec, comp_lower)
        self._clip_index: Dict[str, Tuple[str, float, str]] = {}
        self._dir_mtime_ns: int = -1

        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self._state = self._load_state()
        self._refresh_clip_index_if_needed()

    def _state_path(self) -> Path:
        return self.dataset_dir / "auto_learn_state.json"

    def _labels_path(self) -> Path:
        return self.dataset_dir / "labels.json"

    def _feedback_log_path(self) -> Path:
        return self.dataset_dir / "feedback_log.jsonl"

    def _load_state(self) -> Dict[str, object]:
        p = self._state_path()
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {
            "pendingHuman": 0,
            "pendingAuto": 0,
            "autoTrainRuns": 0,
            "lastTrainTs": 0.0,
            "lastValAcc": None,
        }

    def _save_state(self) -> None:
        try:
            self._state_path().write_text(
                json.dumps(self._state, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _load_labels(self) -> Dict[str, str]:
        p = self._labels_path()
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {str(k): str(v) for k, v in data.items()}
            except Exception:
                pass
        return {}

    def _save_labels(self, labels: Dict[str, str]) -> None:
        self._labels_path().write_text(
            json.dumps(labels, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _refresh_clip_index_if_needed(self) -> None:
        try:
            mtime_ns = self.dataset_dir.stat().st_mtime_ns
        except OSError:
            return
        with self._lock:
            if mtime_ns == self._dir_mtime_ns:
                return
            idx: Dict[str, Tuple[str, float, str]] = {}
            try:
                with os.scandir(self.dataset_dir) as it:
                    for entry in it:
                        if not entry.name.endswith(".npz"):
                            continue
                        cid = entry.name[:-4]
                        m = _CLIP_RE.match(cid)
                        if not m:
                            continue
                        c_vid, c_ts_cs, c_comp, _ = m.groups()
                        idx[cid] = (c_vid.lower(), int(c_ts_cs) / 100.0, c_comp.lower())
            except OSError:
                return
            self._clip_index = idx
            self._dir_mtime_ns = mtime_ns

    def set_busy(self, busy: bool) -> None:
        """Indica si el worker está procesando un combate en vivo para diferir reentrenamientos automáticos."""
        deferred_reason: Optional[str] = None
        with self._lock:
            self._worker_busy = bool(busy)
            if not self._worker_busy and self._deferred_retrain_reason and not self._retraining:
                deferred_reason = self._deferred_retrain_reason
                self._deferred_retrain_reason = None
        if deferred_reason:
            self.trigger_retrain_async(deferred_reason, force=False)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        print(
            f"[AUTO-LEARN] Aprendizaje continuo activo en {self.dataset_dir} "
            f"(reentrena cada {self.human_threshold} correcciones humanas o {self.auto_threshold} clips auto; "
            f"tope local={self.max_local_clips} clips).",
            flush=True,
        )

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._session.close()
        except Exception:
            pass

    def _compute_signature(self, kps_seq: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if kps_seq is None or len(kps_seq) == 0:
            return None
        try:
            import action_net

            feats = action_net.extract_sequence_features(kps_seq)
            vec = np.concatenate([feats.mean(axis=0), feats.max(axis=0)], axis=0).astype(np.float32)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 1e-6 else None
        except Exception:
            return None

    def _warm_signatures_from_disk(self) -> None:
        if self._signatures_warmed:
            return
        self._signatures_warmed = True
        try:
            candidates = sorted(
                self.dataset_dir.glob("*.npz"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:60]
            for path in candidates:
                if self._stop_event.is_set():
                    break
                try:
                    with np.load(path, allow_pickle=False) as data:
                        kps = data["keypoints"] if "keypoints" in data else None
                        lbl = str(data["label"]) if "label" in data else "UNKNOWN"
                    sig = self._compute_signature(kps)
                    if sig is not None:
                        with self._lock:
                            self._recent_sigs.setdefault(lbl, []).append(sig)
                except Exception:
                    continue
        except Exception:
            pass

    def prune_local_dataset_if_needed(self) -> int:
        """
        Mantiene el dataset local acotado a `max_local_clips` eliminando primero los clips
        más antiguos que NO tengan etiqueta humana en labels.json.
        """
        try:
            npz_files = list(self.dataset_dir.glob("*.npz"))
            excess = len(npz_files) - self.max_local_clips
            if excess <= 0:
                return 0
            labels = self._load_labels()
            unlabeled = [p for p in npz_files if p.stem not in labels]
            unlabeled.sort(key=lambda p: p.stat().st_mtime)
            removed = 0
            for path in unlabeled[:excess]:
                try:
                    path.unlink(missing_ok=True)
                    path.with_suffix(".jpg").unlink(missing_ok=True)
                    removed += 1
                except OSError:
                    continue
            if removed > 0:
                self._dir_mtime_ns = -1
                self._refresh_clip_index_if_needed()
            return removed
        except Exception:
            return 0

    def is_duplicate_clip(
        self,
        video_id: str,
        competitor: str,
        impact_ts: float,
        kps_seq: Optional[np.ndarray] = None,
        auto_label: str = "",
        time_tol_sec: float = 2.0,
        sim_threshold: float = 0.965,
    ) -> bool:
        """
        Filtra acciones repetidas antes de guardar al dataset automático:
          1) Deduplicación temporal (en memoria): mismo videoId + competidor dentro de ±2.0s.
          2) Deduplicación biomecánica: similitud coseno >= 0.965 dentro de la misma clase.
        """
        if self.find_matching_clip(video_id, competitor, impact_ts, max_diff_sec=time_tol_sec) is not None:
            return True
        sig = self._compute_signature(kps_seq)
        if sig is not None and auto_label:
            with self._lock:
                existing = self._recent_sigs.get(auto_label, [])
                for prev_sig in existing[-60:]:
                    if float(np.dot(sig, prev_sig)) >= sim_threshold:
                        return True
        return False

    def notify_auto_clip_saved(
        self,
        auto_verified: bool,
        kps_seq: Optional[np.ndarray] = None,
        auto_label: str = "",
    ) -> None:
        self._refresh_clip_index_if_needed()
        self.prune_local_dataset_if_needed()
        sig = self._compute_signature(kps_seq)
        should_train = False
        with self._lock:
            if sig is not None and auto_label:
                bucket = self._recent_sigs.setdefault(auto_label, [])
                bucket.append(sig)
                if len(bucket) > 80:
                    del bucket[:-80]
            if not auto_verified:
                return
            self._state["pendingAuto"] = int(self._state.get("pendingAuto", 0)) + 1
            self._save_state()
            if int(self._state["pendingAuto"]) >= self.auto_threshold and not self._retraining:
                should_train = True
        if should_train:
            self.trigger_retrain_async(f"{self.auto_threshold} clips reales únicos", force=False)

    def find_matching_clip(
        self, video_id: str, competitor: str, timestamp_video: float, max_diff_sec: float = 4.5
    ) -> Optional[str]:
        """Busca el clip .npz más cercano en el índice en memoria (refrescado solo si cambió el directorio)."""
        self._refresh_clip_index_if_needed()
        safe_vid = re.sub(r"[^a-zA-Z0-9_-]", "", video_id or "")[:24].lower()
        comp_low = (competitor or "").strip().lower()
        best_clip: Optional[str] = None
        best_dist = max_diff_sec + 1.0

        with self._lock:
            snapshot = list(self._clip_index.items())

        for cid, (c_vid, c_ts, c_comp) in snapshot:
            if safe_vid and safe_vid not in c_vid and c_vid not in safe_vid:
                continue
            if comp_low and c_comp != comp_low:
                continue
            dist = abs(c_ts - float(timestamp_video))
            if dist <= max_diff_sec and dist < best_dist:
                best_dist = dist
                best_clip = cid
        return best_clip

    def apply_feedback_item(self, item: Dict[str, object]) -> bool:
        """Aplica una corrección humana recibida desde el HUD/Dashboard y retorna True si disparó reentrenamiento."""
        try:
            with self._feedback_log_path().open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        except Exception:
            pass

        if bool(item.get("triggerRetrain")):
            return self.trigger_retrain_async("solicitud manual Dashboard", force=True)

        label = str(item.get("actionLabel") or "").strip().upper()
        if label not in VALID_ACTION_LABELS:
            return False

        video_id = str(item.get("videoId") or "")
        comp = str(item.get("competidor") or "")
        ts_val = float(item.get("timestampVideo") or 0.0)
        matched_clip = self.find_matching_clip(video_id, comp, ts_val)

        should_train = False
        with self._lock:
            if matched_clip:
                labels = self._load_labels()
                labels[matched_clip] = label
                self._save_labels(labels)
                self._state["pendingHuman"] = int(self._state.get("pendingHuman", 0)) + 1
                self._save_state()
                print(
                    f"[AUTO-LEARN] Corrección humana emparejada: {matched_clip} -> {label} "
                    f"({self._state['pendingHuman']}/{self.human_threshold})",
                    flush=True,
                )
                # Empujar etiqueta humana a Supabase en segundo plano (solo dataset real)
                try:
                    import dataset_store

                    if self.dataset_dir.resolve() == dataset_store.DEFAULT_DATASET_DIR.resolve():
                        npz_p = self.dataset_dir / f"{matched_clip}.npz"
                        jpg_p = self.dataset_dir / f"{matched_clip}.jpg"
                        if npz_p.is_file():
                            dataset_store.enqueue_clip_upload(
                                matched_clip,
                                npz_p,
                                jpg_p if jpg_p.is_file() else None,
                                human_label=label,
                            )
                except Exception:
                    pass
                if int(self._state["pendingHuman"]) >= self.human_threshold and not self._retraining:
                    should_train = True
            else:
                print(
                    f"[AUTO-LEARN] Feedback registrado sin clip .npz local todavía "
                    f"(vid={video_id}, {comp}, t={ts_val:.2f}s -> {label}).",
                    flush=True,
                )

        if should_train:
            return self.trigger_retrain_async(f"{self.human_threshold} correcciones humanas", force=False)
        return False

    def trigger_retrain_async(self, reason: str = "auto", force: bool = False) -> bool:
        now_ts = time.time()
        with self._lock:
            if self._retraining:
                return False
            if not force:
                last_ts = float(self._state.get("lastTrainTs") or 0.0)
                if (now_ts - last_ts) < self.min_retrain_interval_sec:
                    self._deferred_retrain_reason = reason
                    return False
                if self._worker_busy:
                    self._deferred_retrain_reason = reason
                    print(
                        f"[AUTO-LEARN] Reentrenamiento diferido hasta pausa del combate ({reason}).",
                        flush=True,
                    )
                    return False
            self._retraining = True
            self._deferred_retrain_reason = None

        def _job() -> None:
            try:
                import torch
                import train_action_net

                # Limitar hilos CPU del entrenamiento en segundo plano para no ahogar el equipo cliente
                try:
                    torch.set_num_threads(min(2, os.cpu_count() or 2))
                except Exception:
                    pass

                print(f"[AUTO-LEARN] Iniciando reentrenamiento de TkdTemporalNet ({reason})...", flush=True)
                best_acc = train_action_net.train(
                    out_path=self.model_path,
                    dataset_dir=self.dataset_dir,
                    labels_path=self._labels_path(),
                    synthetic_per_class=200,
                    epochs=26,
                    seed=int(time.time()) % 10000,
                )
                val_acc = float(best_acc) * 100.0
                labeled_n = len(self._load_labels())
                total_clips = len(list(self.dataset_dir.glob("*.npz")))
                if self.action_clf is not None and hasattr(self.action_clf, "reload"):
                    self.action_clf.reload(str(self.model_path))

                with self._lock:
                    self._state["pendingHuman"] = 0
                    self._state["pendingAuto"] = 0
                    self._state["autoTrainRuns"] = int(self._state.get("autoTrainRuns", 0)) + 1
                    self._state["lastTrainTs"] = time.time()
                    self._state["lastValAcc"] = round(val_acc, 2)
                    self._save_state()

                msg = (
                    f"Red IA reentrenada automáticamente (val_acc={val_acc:.1f}%, "
                    f"{total_clips} clips reales, {labeled_n} etiquetas) · recargada en vivo"
                )
                print(f"[AUTO-LEARN] {msg}", flush=True)
                # Publicar también el reentrenamiento local en Supabase para verlo en #dashboard -> Centro IA
                try:
                    import dataset_store

                    if self.dataset_dir.resolve() == dataset_store.DEFAULT_DATASET_DIR.resolve():
                        store = dataset_store.SupabaseDatasetStore()
                        if store.configured:
                            store.upload_model(
                                self.model_path,
                                val_acc=val_acc,
                                human_clips=labeled_n,
                                source="local-auto",
                                epochs=26,
                            )
                except Exception:
                    pass
                if self.status_callback is not None:
                    self.status_callback("ANALYZING", msg)
            except Exception as exc:
                print(f"[AUTO-LEARN] Error en reentrenamiento: {exc}", flush=True)
            finally:
                with self._lock:
                    self._retraining = False

        threading.Thread(target=_job, daemon=True).start()
        return True

    def _maybe_sync_cloud_model(self) -> None:
        """Verifica en reposo cada 20 min si GitHub Actions publicó un modelo más nuevo en Supabase."""
        if os.environ.get("TKD_DISABLE_AUTO_SUPABASE") == "1":
            return
        with self._lock:
            if self._worker_busy or self._retraining:
                return
        try:
            import dataset_store

            if self.model_path.resolve() != dataset_store.DEFAULT_MODEL_PATH.resolve():
                return
            store = dataset_store.SupabaseDatasetStore(timeout=6.0)
            if store.configured and store.sync_latest_model(self.model_path):
                if self.action_clf is not None and hasattr(self.action_clf, "reload"):
                    self.action_clf.reload(str(self.model_path))
                    print("[AUTO-LEARN] Modelo descargado desde Supabase recargado en caliente.", flush=True)
        except Exception:
            pass

    def _poll_loop(self) -> None:
        # Calentar firmas en segundo plano sin frenar el arranque del worker
        self._warm_signatures_from_disk()
        current_wait = self.poll_interval
        last_cloud_sync_ts = time.monotonic()

        while not self._stop_event.is_set():
            got_items = False
            try:
                resp = self._session.get(
                    self.feedback_url,
                    params={"sinceId": self._last_feedback_id},
                    timeout=4.0,
                )
                if resp.status_code == 200:
                    items = resp.json()
                    if isinstance(items, list) and len(items) > 0:
                        got_items = True
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            fid = int(item.get("id") or 0)
                            if fid > self._last_feedback_id:
                                self._last_feedback_id = fid
                            self.apply_feedback_item(item)
            except Exception:
                pass

            now_wall = time.monotonic()
            if (now_wall - last_cloud_sync_ts) >= 1200.0:
                last_cloud_sync_ts = now_wall
                self._maybe_sync_cloud_model()

            if got_items:
                current_wait = self.poll_interval
            else:
                current_wait = min(self.max_poll_interval, current_wait * 1.25)

            self._stop_event.wait(current_wait)
