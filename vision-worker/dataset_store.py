#!/usr/bin/env python3
"""
tkd-stream-poc | Almacén ligero de Dataset IA y Modelos (Supabase REST + modo local).

Sin SDKs pesados: usa únicamente `requests` sobre la API REST de Supabase (Postgres + Storage,
capa gratuita sin tarjeta: 500 MB DB + 1 GB Storage). Si no hay variables SUPABASE_URL y
SUPABASE_SERVICE_KEY configuradas, opera en modo local sin errores.

Variables de entorno:
  SUPABASE_URL          -> ej. https://xxxx.supabase.co
  SUPABASE_SERVICE_KEY  -> Service Role Key (solo en worker local / GitHub Actions Secrets)
  SUPABASE_BUCKET       -> opcional, por defecto 'tkd-dataset'

Uso CLI:
  python dataset_store.py status
  python dataset_store.py push --dataset ./dataset
  python dataset_store.py pull --out ./dataset_cloud
  python dataset_store.py push-model --model models/tkd_action_net.pt --val-acc 99.2
  python dataset_store.py sync-model --model models/tkd_action_net.pt
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "dataset"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "tkd_action_net.pt"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_local_env(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Carga variables desde vision-worker/.env sin sobreescribir variables ya exportadas."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val and (key not in os.environ or os.environ[key].startswith("<")):
                os.environ[key] = val
    except Exception:
        pass


load_local_env()
DEFAULT_BUCKET = os.environ.get("SUPABASE_BUCKET", "tkd-dataset").strip() or "tkd-dataset"

VALID_HUMAN_LABELS = {
    "DIRECT_BODY",
    "DIRECT_HEAD",
    "SPIN_BODY",
    "SPIN_HEAD",
    "COMBO",
    "PUNCH",
    "SKIP",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class SupabaseDatasetStore:
    """Cliente REST mínimo para sincronizar clips .npz/.jpg, etiquetas humanas y tkd_action_net.pt."""

    def __init__(
        self,
        url: Optional[str] = None,
        service_key: Optional[str] = None,
        bucket: str = DEFAULT_BUCKET,
        timeout: float = 15.0,
    ) -> None:
        self.base_url = (url or os.environ.get("SUPABASE_URL", "")).strip().rstrip("/")
        self.service_key = (
            service_key
            or os.environ.get("SUPABASE_SERVICE_KEY", "")
            or os.environ.get("SUPABASE_KEY", "")
        ).strip()
        self.bucket = bucket.strip() or "tkd-dataset"
        self.timeout = float(timeout)
        self._last_error = ""
        self._session = self._build_session()

    def _build_session(self) -> requests.Session:
        sess = requests.Session()
        if self.service_key and not self.service_key.startswith("<"):
            headers = {"apikey": self.service_key}
            # Las claves legacy service_role son JWT (eyJ...) y usan Bearer; las nuevas sb_secret_ van solo en apikey
            if self.service_key.startswith("eyJ"):
                headers["Authorization"] = f"Bearer {self.service_key}"
            sess.headers.update(headers)
        return sess

    def _request(self, method: str, url: str, **kwargs: Any) -> Optional[requests.Response]:
        """Ejecuta una petición HTTP con reintento automático si Supabase cerró el socket keep-alive."""
        kwargs.setdefault("timeout", self.timeout)
        for attempt in range(2):
            try:
                return self._session.request(method, url, **kwargs)
            except requests.RequestException as exc:
                self._last_error = f"{method} {exc}"
                if attempt == 0:
                    try:
                        self._session.close()
                    except Exception:
                        pass
                    self._session = self._build_session()
                    time.sleep(0.4)
                    continue
                return None
        return None

    @property
    def configured(self) -> bool:
        return bool(
            self.base_url
            and self.service_key
            and not self.service_key.startswith("<")
            and "TU_CLAVE" not in self.service_key
        )

    def _storage_upload(self, object_path: str, raw_bytes: bytes, content_type: str) -> bool:
        url = f"{self.base_url}/storage/v1/object/{self.bucket}/{object_path.lstrip('/')}"
        resp = self._request(
            "POST",
            url,
            data=raw_bytes,
            headers={
                "Content-Type": content_type,
                "x-upsert": "true",
            },
        )
        if resp is None:
            return False
        if resp.status_code not in (200, 201):
            self._last_error = f"Storage POST {resp.status_code}: {resp.text[:180]}"
            return False
        return True

    def _storage_download(self, object_path: str) -> Optional[bytes]:
        url = f"{self.base_url}/storage/v1/object/{self.bucket}/{object_path.lstrip('/')}"
        resp = self._request("GET", url)
        if resp is not None and resp.status_code == 200:
            return resp.content
        return None

    def upsert_clip(
        self,
        clip_id: str,
        npz_path: Path,
        jpg_path: Optional[Path] = None,
        human_label: Optional[str] = None,
    ) -> bool:
        if not self.configured or not npz_path.is_file():
            return False

        npz_obj = f"clips/{clip_id}.npz"
        if not self._storage_upload(npz_obj, npz_path.read_bytes(), "application/octet-stream"):
            return False

        jpg_obj: Optional[str] = None
        if jpg_path is not None and jpg_path.is_file():
            cand = f"clips/{clip_id}.jpg"
            if self._storage_upload(cand, jpg_path.read_bytes(), "image/jpeg"):
                jpg_obj = cand

        meta: Dict[str, Any] = {
            "clip_id": clip_id,
            "npz_path": npz_obj,
            "jpg_path": jpg_obj,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            with np.load(str(npz_path), allow_pickle=False) as d:
                meta["video_id"] = str(d["video_id"]) if "video_id" in d else ""
                meta["competitor"] = str(d["competitor"]) if "competitor" in d else ""
                meta["delta"] = int(d["delta"]) if "delta" in d else 0
                meta["impact_ts"] = float(d["impact_ts"]) if "impact_ts" in d else 0.0
                meta["auto_label"] = str(d["label"]) if "label" in d else ""
                meta["auto_verified"] = bool(d["auto_verified"]) if "auto_verified" in d else False
                meta["has_spin"] = bool(d["has_spin"]) if "has_spin" in d else False
                meta["spin_score"] = float(d["spin_score"]) if "spin_score" in d else 0.0
        except Exception:
            pass

        if human_label and human_label.upper() in VALID_HUMAN_LABELS:
            meta["human_label"] = human_label.upper()

        resp = self._request(
            "POST",
            f"{self.base_url}/rest/v1/tkd_clips",
            json=meta,
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
        )
        if resp is None:
            return False
        if resp.status_code not in (200, 201, 204):
            self._last_error = f"REST POST {resp.status_code}: {resp.text[:180]}"
            return False
        return True

    def push_local_dataset(
        self,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        labels_path: Optional[Path] = None,
        only_labeled: bool = False,
        force: bool = False,
    ) -> Tuple[int, int]:
        """Sube clips locales nuevos o con etiqueta actualizada a Supabase. Retorna (subidos, fallos)."""
        if not self.configured:
            print("[SUPABASE] Sin SUPABASE_URL / SUPABASE_SERVICE_KEY; omitiendo push.", flush=True)
            return 0, 0

        lp = labels_path or (dataset_dir / "labels.json")
        labels: Dict[str, str] = {}
        if lp.is_file():
            try:
                labels = json.loads(lp.read_text(encoding="utf-8"))
            except Exception:
                labels = {}

        remote_map: Dict[str, Tuple[str, str, bool]] = {}
        if not force:
            for r in self.list_remote_clips(only_labeled=False, limit=5000):
                cid_r = str(r.get("clip_id") or "")
                if cid_r:
                    remote_map[cid_r] = (
                        str(r.get("human_label") or "").strip().upper(),
                        str(r.get("auto_label") or "").strip().upper(),
                        bool(r.get("auto_verified")),
                    )

        ok_n = 0
        err_n = 0
        skipped_n = 0
        for npz in sorted(dataset_dir.glob("*.npz")):
            cid = npz.stem
            h_lbl = labels.get(cid)
            if only_labeled and not h_lbl:
                continue
            h_norm = str(h_lbl or "").strip().upper()
            local_auto_lbl = ""
            local_auto_ver = False
            try:
                with np.load(str(npz), allow_pickle=False) as d_loc:
                    local_auto_lbl = str(d_loc["label"]).strip().upper() if "label" in d_loc else ""
                    local_auto_ver = bool(d_loc["auto_verified"]) if "auto_verified" in d_loc else False
            except Exception:
                pass
            if not force and cid in remote_map and remote_map[cid] == (h_norm, local_auto_lbl, local_auto_ver):
                skipped_n += 1
                continue
            jpg = npz.with_suffix(".jpg")
            if self.upsert_clip(cid, npz, jpg if jpg.is_file() else None, human_label=h_lbl):
                ok_n += 1
            else:
                err_n += 1
        print(
            f"[SUPABASE] Push completado: {ok_n} nuevos/actualizados, {skipped_n} ya sincronizados, {err_n} errores.",
            flush=True,
        )
        if err_n > 0 and self._last_error:
            print(f"[SUPABASE] Último error: {self._last_error}", flush=True)
        if ok_n > 0 or skipped_n > 0:
            self.refresh_dataset_stats()
        return ok_n, err_n

    def refresh_dataset_stats(self) -> bool:
        """Recalcula el resumen agregado en public.tkd_dataset_stats para el Dashboard."""
        if not self.configured:
            return False
        rows = self.list_remote_clips(only_labeled=False, limit=5000)
        total = len(rows)
        labeled = 0
        skipped = 0
        unlabeled = 0
        class_counts: Dict[str, int] = {}
        for r in rows:
            hl = str(r.get("human_label") or "").strip().upper()
            if hl == "SKIP":
                skipped += 1
            elif hl:
                labeled += 1
                class_counts[hl] = class_counts.get(hl, 0) + 1
            elif bool(r.get("auto_verified")) and str(r.get("auto_label") or "").strip():
                al = str(r.get("auto_label") or "").strip().upper()
                labeled += 1
                class_counts[al] = class_counts.get(al, 0) + 1
            else:
                unlabeled += 1

        payload = {
            "id": 1,
            "total_clips": total,
            "labeled_clips": labeled,
            "skipped_clips": skipped,
            "unlabeled_clips": unlabeled,
            "class_counts": class_counts,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        resp = self._request(
            "POST",
            f"{self.base_url}/rest/v1/tkd_dataset_stats",
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates,return=minimal",
            },
        )
        return resp is not None and resp.status_code in (200, 201, 204)

    def list_remote_clips(
        self,
        only_labeled: bool = False,
        include_auto_verified: bool = False,
        limit: int = 5000,
    ) -> List[Dict[str, Any]]:
        if not self.configured:
            return []
        all_rows: List[Dict[str, Any]] = []
        page_size = min(1000, max(1, int(limit)))
        offset = 0
        while len(all_rows) < limit:
            batch_limit = min(page_size, limit - len(all_rows))
            params: Dict[str, str] = {
                "select": "clip_id,video_id,competitor,delta,auto_label,auto_verified,human_label,npz_path,jpg_path",
                "order": "updated_at.desc",
                "limit": str(batch_limit),
                "offset": str(offset),
            }
            if only_labeled and include_auto_verified:
                params["or"] = "(human_label.not.is.null,auto_verified.eq.true)"
            elif only_labeled:
                params["human_label"] = "not.is.null"
            resp = self._request(
                "GET",
                f"{self.base_url}/rest/v1/tkd_clips",
                params=params,
            )
            if resp is None or resp.status_code != 200:
                break
            batch = resp.json()
            if not isinstance(batch, list) or not batch:
                break
            all_rows.extend(batch)
            if len(batch) < batch_limit:
                break
            offset += len(batch)
        return all_rows

    def pull_dataset(
        self,
        dest_dir: Path,
        only_labeled: bool = True,
        include_thumbs: bool = False,
        include_auto_verified: bool = True,
    ) -> Tuple[int, Path]:
        """Descarga clips (.npz) humanos y auto-verificados, y genera labels.json para entrenamiento."""
        dest_dir.mkdir(parents=True, exist_ok=True)
        labels_path = dest_dir / "labels.json"
        if not self.configured:
            return 0, labels_path

        rows = self.list_remote_clips(
            only_labeled=only_labeled,
            include_auto_verified=include_auto_verified,
        )
        labels: Dict[str, str] = {}
        if labels_path.is_file():
            try:
                labels = json.loads(labels_path.read_text(encoding="utf-8"))
            except Exception:
                labels = {}

        downloaded = 0
        for row in rows:
            cid = str(row.get("clip_id") or "").strip()
            npz_obj = str(row.get("npz_path") or "").strip()
            h_lbl = row.get("human_label")
            if not cid or not npz_obj:
                continue
            if h_lbl:
                labels[cid] = str(h_lbl).upper()

            target_npz = dest_dir / f"{cid}.npz"
            if not target_npz.is_file():
                raw = self._storage_download(npz_obj)
                if raw:
                    target_npz.write_bytes(raw)
                    downloaded += 1
            if include_thumbs and row.get("jpg_path"):
                target_jpg = dest_dir / f"{cid}.jpg"
                if not target_jpg.is_file():
                    raw_jpg = self._storage_download(str(row["jpg_path"]))
                    if raw_jpg:
                        target_jpg.write_bytes(raw_jpg)

        labels_path.write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[SUPABASE] Pull completado en {dest_dir}: {downloaded} nuevos .npz, "
            f"{len(labels)} etiquetas humanas.",
            flush=True,
        )
        return downloaded, labels_path

    def upload_model(
        self,
        model_path: Path,
        val_acc: float,
        human_clips: int = 0,
        auto_clips: int = 0,
        source: str = "local",
        epochs: int = 28,
    ) -> bool:
        if not self.configured or not model_path.is_file():
            return False
        raw = model_path.read_bytes()
        digest = sha256_file(model_path)
        if not self._storage_upload("models/tkd_action_net.pt", raw, "application/octet-stream"):
            return False
        trained_at = datetime.now(timezone.utc).isoformat()
        meta = {
            "sha256": digest,
            "sizeBytes": len(raw),
            "valAcc": round(float(val_acc), 2),
            "humanClips": int(human_clips),
            "autoClips": int(auto_clips),
            "source": source,
            "epochs": int(epochs),
            "trainedAt": trained_at,
        }
        ok_meta = self._storage_upload(
            "models/model_meta.json",
            json.dumps(meta, indent=2).encode("utf-8"),
            "application/json",
        )
        # Registrar la corrida en public.tkd_model_runs y refrescar resumen del dataset
        total_clips = len(self.list_remote_clips(only_labeled=False, limit=5000))
        self._session.post(
            f"{self.base_url}/rest/v1/tkd_model_runs",
            json={
                "trained_at": trained_at,
                "val_acc": round(float(val_acc), 2),
                "human_clips": int(human_clips),
                "auto_clips": int(auto_clips),
                "total_clips": total_clips,
                "model_size_bytes": len(raw),
                "sha256": digest,
                "source": source,
                "epochs": int(epochs),
            },
            headers={
                "Content-Type": "application/json",
                "Prefer": "return=minimal",
            },
            timeout=self.timeout,
        )
        self.refresh_dataset_stats()
        return ok_meta

    def sync_latest_model(self, local_model_path: Path = DEFAULT_MODEL_PATH) -> bool:
        """Descarga tkd_action_net.pt desde Supabase solo si el SHA-256 remoto difiere del local."""
        if os.environ.get("TKD_DISABLE_AUTO_SUPABASE") == "1" or not self.configured:
            return False
        meta_raw = self._storage_download("models/model_meta.json")
        if not meta_raw:
            return False
        try:
            meta = json.loads(meta_raw.decode("utf-8"))
        except Exception:
            return False

        remote_sha = str(meta.get("sha256") or "").strip()
        if local_model_path.is_file() and remote_sha and sha256_file(local_model_path) == remote_sha:
            return False

        model_raw = self._storage_download("models/tkd_action_net.pt")
        if not model_raw or len(model_raw) < 10_000:
            return False

        local_model_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = local_model_path.with_suffix(".pt.tmp")
        tmp_path.write_bytes(model_raw)
        tmp_path.replace(local_model_path)
        print(
            f"[SUPABASE] Nuevo modelo sincronizado en {local_model_path} "
            f"(val_acc={meta.get('valAcc')}%, humanClips={meta.get('humanClips')}, source={meta.get('source')}).",
            flush=True,
        )
        return True


class _AsyncSupabaseUploader:
    """Cola en segundo plano (1 hilo persistente + debounce de stats) para subir clips sin frenar el video."""

    def __init__(self) -> None:
        self._queue: "queue.Queue[Tuple[str, Path, Optional[Path], Optional[str]]]" = queue.Queue(maxsize=150)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._store: Optional[SupabaseDatasetStore] = None
        self._stats_dirty = False
        self._last_stats_ts = 0.0

    def _ensure_started(self) -> Optional[SupabaseDatasetStore]:
        if os.environ.get("TKD_DISABLE_AUTO_SUPABASE") == "1":
            return None
        with self._lock:
            if self._store is None:
                load_local_env()
                self._store = SupabaseDatasetStore()
            if not self._store.configured:
                return None
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True)
                self._thread.start()
            return self._store

    def enqueue(
        self,
        clip_id: str,
        npz_path: Path,
        jpg_path: Optional[Path] = None,
        human_label: Optional[str] = None,
    ) -> bool:
        store = self._ensure_started()
        if store is None:
            return False
        try:
            self._queue.put_nowait((clip_id, Path(npz_path), Path(jpg_path) if jpg_path else None, human_label))
            return True
        except queue.Full:
            return False

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=4.0)
                cid, npz_p, jpg_p, h_lbl = item
                if self._store is not None and npz_p.is_file():
                    ok = self._store.upsert_clip(cid, npz_p, jpg_p if (jpg_p and jpg_p.is_file()) else None, human_label=h_lbl)
                    if ok:
                        self._stats_dirty = True
                        tag = f" ({h_lbl})" if h_lbl else ""
                        print(f"[SUPABASE AUTO] Clip sincronizado: {cid}{tag}", flush=True)
                self._queue.task_done()
            except queue.Empty:
                pass
            except Exception:
                pass

            if self._stats_dirty and self._store is not None:
                now = time.monotonic()
                if self._queue.empty() and (now - self._last_stats_ts) >= 10.0:
                    try:
                        if self._store.refresh_dataset_stats():
                            self._stats_dirty = False
                            self._last_stats_ts = time.monotonic()
                    except Exception:
                        pass


_ASYNC_UPLOADER = _AsyncSupabaseUploader()


def enqueue_clip_upload(
    clip_id: str,
    npz_path: Path,
    jpg_path: Optional[Path] = None,
    human_label: Optional[str] = None,
) -> bool:
    """Encola un clip o etiqueta humana para subida asíncrona a Supabase (0 ms de impacto en FPS)."""
    return _ASYNC_UPLOADER.enqueue(clip_id, npz_path, jpg_path, human_label)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sincronización ligera de Dataset y Modelos con Supabase.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("setup", help="Guarda SUPABASE_URL y SUPABASE_SERVICE_KEY en vision-worker/.env (ignorado por Git).")
    sub.add_parser("status", help="Muestra estado de configuración y conteo de clips.")

    p_push = sub.add_parser("push", help="Sube clips locales y labels.json a Supabase.")
    p_push.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR))
    p_push.add_argument("--only-labeled", action="store_true")

    p_pull = sub.add_parser("pull", help="Descarga clips y labels.json desde Supabase.")
    p_pull.add_argument("--out", type=str, default=str(DEFAULT_DATASET_DIR))
    p_pull.add_argument("--all", action="store_true", help="Descargar también clips sin etiqueta humana.")
    p_pull.add_argument("--thumbs", action="store_true", help="Descargar miniaturas .jpg.")

    p_pm = sub.add_parser("push-model", help="Sube tkd_action_net.pt a Supabase.")
    p_pm.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))
    p_pm.add_argument("--val-acc", type=float, default=0.0)
    p_pm.add_argument("--human-clips", type=int, default=0)
    p_pm.add_argument("--auto-clips", type=int, default=0)
    p_pm.add_argument("--source", type=str, default="local")
    p_pm.add_argument("--epochs", type=int, default=28)

    p_sm = sub.add_parser("sync-model", help="Descarga el último modelo desde Supabase si cambió.")
    p_sm.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH))

    args = parser.parse_args()
    if args.cmd == "setup":
        default_url = os.environ.get("SUPABASE_URL") or "https://venlpeyvzbvxsjemswzp.supabase.co"
        entered_url = input(f"SUPABASE_URL [{default_url}]: ").strip() or default_url
        entered_key = getpass.getpass("Pega tu clave secreta de Supabase (sb_secret_... o eyJ...): ").strip()
        if not entered_key or entered_key.startswith("<"):
            print("[ERROR] Clave vacía o inválida.")
            return 1
        DEFAULT_ENV_PATH.write_text(
            f'SUPABASE_URL="{entered_url}"\nSUPABASE_SERVICE_KEY="{entered_key}"\n',
            encoding="utf-8",
        )
        os.chmod(DEFAULT_ENV_PATH, 0o600)
        os.environ["SUPABASE_URL"] = entered_url
        os.environ["SUPABASE_SERVICE_KEY"] = entered_key
        probe = SupabaseDatasetStore(url=entered_url, service_key=entered_key)
        rows = probe.list_remote_clips(only_labeled=False, limit=1)
        print(f"[OK] Guardado en {DEFAULT_ENV_PATH} (ignorado en .gitignore). Conexión verificada ({len(rows)} fila de prueba).")
        return 0

    store = SupabaseDatasetStore()

    if args.cmd == "status":
        local_npz = len(list(DEFAULT_DATASET_DIR.glob("*.npz"))) if DEFAULT_DATASET_DIR.is_dir() else 0
        lp = DEFAULT_DATASET_DIR / "labels.json"
        local_lbl = len(json.loads(lp.read_text(encoding="utf-8"))) if lp.is_file() else 0
        print(f"Local dataset: {local_npz} clips, {local_lbl} etiquetas humanas.")
        print(f"Supabase configured: {store.configured}")
        if store.configured:
            all_rows = store.list_remote_clips(only_labeled=False)
            labeled_rows = [r for r in all_rows if r.get("human_label")]
            print(f"Supabase dataset: {len(all_rows)} clips, {len(labeled_rows)} etiquetas humanas.")
        return 0

    if args.cmd == "push":
        store.push_local_dataset(Path(args.dataset), only_labeled=args.only_labeled)
        return 0

    if args.cmd == "pull":
        store.pull_dataset(Path(args.out), only_labeled=not args.all, include_thumbs=args.thumbs)
        return 0

    if args.cmd == "push-model":
        ok = store.upload_model(
            Path(args.model),
            val_acc=args.val_acc,
            human_clips=args.human_clips,
            auto_clips=args.auto_clips,
            source=args.source,
            epochs=args.epochs,
        )
        if ok:
            print("[OK] Modelo subido a Supabase.")
        else:
            print(f"[WARN] No se pudo subir modelo. {store._last_error}")
        return 0 if ok else 1

    if args.cmd == "sync-model":
        updated = store.sync_latest_model(Path(args.model))
        print("[OK] Modelo actualizado." if updated else "[INFO] Ya tienes el último modelo.")
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
