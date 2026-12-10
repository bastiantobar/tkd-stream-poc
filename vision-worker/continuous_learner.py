"""
Ciclo de aprendizaje continuo ($0) para TkdTemporalNet:
- Escucha correcciones humanas en vivo desde event-broker (GET /api/eventos/feedback).
- Empareja cada corrección con el clip .npz real guardado en vision-worker/dataset/.
- Actualiza labels.json (peso 3x humano) y dispara reentrenamiento automático cada 3
  correcciones humanas, cada 15 clips auto-verificados o al pedirlo desde el Dashboard.
- Recarga los pesos en caliente (hot-reload) en ActionNetInference sin reiniciar el worker.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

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
        self.status_callback = status_callback

        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._retraining = False
        self._last_feedback_id = 0
        self._thread: Optional[threading.Thread] = None
        self._session = requests.Session()
        self._recent_sigs: Dict[str, List[np.ndarray]] = {}
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self._state = self._load_state()
        self._warm_signatures_from_disk()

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

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        print(
            f"[AUTO-LEARN] Aprendizaje continuo activo en {self.dataset_dir} "
            f"(reentrena cada {self.human_threshold} correcciones humanas o {self.auto_threshold} clips auto).",
            flush=True,
        )

    def stop(self) -> None:
        self._stop_event.set()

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
        try:
            for path in list(self.dataset_dir.glob("*.npz"))[-120:]:
                with np.load(path, allow_pickle=False) as data:
                    kps = data["keypoints"] if "keypoints" in data else None
                    lbl = str(data["label"]) if "label" in data else "UNKNOWN"
                sig = self._compute_signature(kps)
                if sig is not None:
                    self._recent_sigs.setdefault(lbl, []).append(sig)
        except Exception:
            pass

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
          1) Deduplicación temporal: mismo videoId + competidor dentro de ±2.0s.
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
            self.trigger_retrain_async(f"{self.auto_threshold} clips reales únicos")

    def find_matching_clip(
        self, video_id: str, competitor: str, timestamp_video: float, max_diff_sec: float = 4.5
    ) -> Optional[str]:
        """Busca el clip .npz guardado más cercano a (videoId, competidor, timestampVideo)."""
        safe_vid = re.sub(r"[^a-zA-Z0-9_-]", "", video_id or "")[:24].lower()
        comp_low = (competitor or "").strip().lower()
        best_clip: Optional[str] = None
        best_dist = max_diff_sec + 1.0

        for path in self.dataset_dir.glob("*.npz"):
            cid = path.stem
            m = _CLIP_RE.match(cid)
            if not m:
                continue
            c_vid, c_ts_cs, c_comp, _ = m.groups()
            if safe_vid and safe_vid not in c_vid.lower() and c_vid.lower() not in safe_vid:
                continue
            if comp_low and c_comp.lower() != comp_low:
                continue
            c_ts = int(c_ts_cs) / 100.0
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
            self.trigger_retrain_async("solicitud manual Dashboard")
            return True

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
                if int(self._state["pendingHuman"]) >= self.human_threshold and not self._retraining:
                    should_train = True
            else:
                print(
                    f"[AUTO-LEARN] Feedback registrado sin clip .npz local todavía "
                    f"(vid={video_id}, {comp}, t={ts_val:.2f}s -> {label}).",
                    flush=True,
                )

        if should_train:
            self.trigger_retrain_async(f"{self.human_threshold} correcciones humanas")
            return True
        return False

    def trigger_retrain_async(self, reason: str = "auto") -> bool:
        with self._lock:
            if self._retraining:
                return False
            self._retraining = True

        def _job() -> None:
            try:
                import train_action_net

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
                if self.status_callback is not None:
                    self.status_callback("ANALYZING", msg)
            except Exception as exc:
                print(f"[AUTO-LEARN] Error en reentrenamiento: {exc}", flush=True)
            finally:
                with self._lock:
                    self._retraining = False

        threading.Thread(target=_job, daemon=True).start()
        return True

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                resp = self._session.get(
                    self.feedback_url,
                    params={"sinceId": self._last_feedback_id},
                    timeout=4.0,
                )
                if resp.status_code == 200:
                    items = resp.json()
                    if isinstance(items, list):
                        for item in items:
                            if not isinstance(item, dict):
                                continue
                            fid = int(item.get("id") or 0)
                            if fid > self._last_feedback_id:
                                self._last_feedback_id = fid
                            self.apply_feedback_item(item)
            except Exception:
                pass
            self._stop_event.wait(self.poll_interval)
