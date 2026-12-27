#!/usr/bin/env python3
"""
tkd-stream-poc | Etiquetador Visual Turbo con Autoguardado + Sincronización Supabase.

Uso recomendado (autoguardado en tiempo real a dataset/labels.json + Supabase):
  ./venv/bin/python label_clips.py

Opciones:
  --clips ./dataset     Carpeta con archivos .npz / .jpg (default: ./dataset)
  --port 8765           Puerto local del servidor (default: 8765)
  --no-browser          No abrir navegador automáticamente
  --out labeler.html    Modo legado: genera un archivo HTML estático con respaldo en localStorage

Atajos de teclado en modo Turbo:
  1 = Patada al peto (DIRECT_BODY)      2 = Patada a la cabeza (DIRECT_HEAD)
  3 = Giro al peto (SPIN_BODY)          4 = Giro a la cabeza (SPIN_HEAD)
  5 = Combo / encadenada (COMBO)        6 = Puño al peto (PUNCH)
  X = Descartar pausa / falta (SKIP)    ← / → = Clip anterior / siguiente
"""

from __future__ import annotations

import argparse
import base64
import json
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from action_net import ACTION_CLASSES

CLASS_LABELS_ES = {
    "DIRECT_BODY": "[1] Directa Peto (+2)",
    "DIRECT_HEAD": "[2] Directa Cabeza (+3)",
    "SPIN_BODY": "[3] Giro Peto (+4)",
    "SPIN_HEAD": "[4] Giro Cabeza (+6)",
    "COMBO": "[5] Combo / Encadenada",
    "PUNCH": "[6] Puño al peto (+1)",
    "SKIP": "[X] Descartar (pausa / falta)",
}

ALL_CHOICES = list(ACTION_CLASSES) + ["SKIP"]


def _load_labels(clips_dir: Path) -> Dict[str, str]:
    labels_file = clips_dir / "labels.json"
    if labels_file.is_file():
        try:
            data = json.loads(labels_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except Exception:
            pass
    return {}


def _save_labels_atomic(clips_dir: Path, labels: Dict[str, str]) -> Path:
    clips_dir.mkdir(parents=True, exist_ok=True)
    labels_file = clips_dir / "labels.json"
    tmp_file = clips_dir / "labels.json.tmp"
    tmp_file.write_text(
        json.dumps(labels, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    tmp_file.replace(labels_file)
    return labels_file


def _collect_items(clips_dir: Path, embed_images: bool) -> Tuple[List[Dict[str, Any]], int]:
    existing_labels = _load_labels(clips_dir)
    items: List[Dict[str, Any]] = []
    for npz_path in sorted(clips_dir.glob("*.npz")):
        try:
            with np.load(str(npz_path), allow_pickle=False) as data:
                clip_id = npz_path.stem
                jpg_path = npz_path.with_suffix(".jpg")
                img_src = ""
                if jpg_path.is_file():
                    if embed_images:
                        img_src = "data:image/jpeg;base64," + base64.b64encode(
                            jpg_path.read_bytes()
                        ).decode("ascii")
                    else:
                        img_src = f"/thumb/{urllib.parse.quote(clip_id)}.jpg"
                items.append(
                    {
                        "id": clip_id,
                        "videoId": str(data["video_id"]) if "video_id" in data else "",
                        "competitor": str(data["competitor"]) if "competitor" in data else "",
                        "delta": int(data["delta"]) if "delta" in data else 0,
                        "impactTs": float(data["impact_ts"]) if "impact_ts" in data else 0.0,
                        "autoLabel": str(data["label"]) if "label" in data else "DIRECT_BODY",
                        "savedLabel": existing_labels.get(clip_id, ""),
                        "hasSpin": bool(data["has_spin"]) if "has_spin" in data else False,
                        "spinScore": float(data["spin_score"]) if "spin_score" in data else 0.0,
                        "img": img_src,
                    }
                )
        except Exception:
            continue
    return items, len(existing_labels)


def render_labeler_html(clips_dir: Path, live_api: bool = False) -> Tuple[str, int, int]:
    items, labeled_count = _collect_items(clips_dir, embed_images=not live_api)
    live_flag = "true" if live_api else "false"
    save_banner = (
        '<span class="live-pill" id="saveStatus">● Autoguardado activo (disco + Supabase)</span>'
        if live_api
        else '<span class="live-pill warn" id="saveStatus">Modo archivo local (usa Descargar labels.json)</span>'
    )
    action_btn = (
        '<button class="export" id="btnSyncAll" onclick="syncAllNow()">Sincronizar todo a Supabase</button>'
        if live_api
        else '<button class="export" onclick="downloadLabels()">Descargar labels.json</button>'
    )

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TKD ActionNet — Etiquetador Turbo ({len(items)})</title>
<style>
  body {{ background:#090d16; color:#e5ecff; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:20px; }}
  header {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:14px; border-bottom:1px solid #1f2a44; padding-bottom:14px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  button.btn {{ background:#18233b; color:#e2e8f0; border:1px solid #2d4069; padding:8px 14px; border-radius:8px; font-weight:600; cursor:pointer; }}
  button.btn.active {{ background:#2563eb; border-color:#60a5fa; color:#fff; }}
  button.export {{ background:#10b981; color:#04130d; border:none; padding:9px 16px; border-radius:8px; font-weight:800; cursor:pointer; }}
  button.export:disabled {{ opacity:0.6; cursor:wait; }}
  .live-pill {{ display:inline-flex; align-items:center; gap:6px; background:#064e3b; color:#6ee7b7; border:1px solid #10b981; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:700; margin-top:6px; }}
  .live-pill.warn {{ background:#422006; color:#fcd34d; border-color:#f59e0b; }}
  .live-pill.err {{ background:#450a0a; color:#fca5a5; border-color:#ef4444; }}
  .progress {{ font-size:13px; color:#93c5fd; margin-bottom:12px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }}
  .turbo-wrap {{ max-width:960px; margin:0 auto; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(380px, 1fr)); gap:16px; }}
  .card {{ background:#111829; border:1px solid #22304e; border-radius:14px; padding:16px; display:flex; flex-direction:column; gap:12px; }}
  .meta {{ display:flex; justify-content:space-between; align-items:center; font-size:13px; color:#9fb3d9; gap:8px; flex-wrap:wrap; }}
  .badge {{ padding:3px 9px; border-radius:999px; font-weight:800; font-size:12px; }}
  .CHUNG {{ background:#2563eb; color:#fff; }}
  .HONG {{ background:#be1e3d; color:#fff; }}
  .saved-pill {{ background:#065f46; color:#a7f3d0; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  .skip-pill {{ background:#475569; color:#f1f5f9; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
  img {{ width:100%; border-radius:10px; background:#05070d; min-height:120px; object-fit:cover; }}
  .btns {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(175px, 1fr)); gap:8px; }}
  .cls-btn {{ background:#18233b; color:#cbd5e1; border:1px solid #2a3b61; border-radius:8px; padding:10px 10px; font-size:13px; cursor:pointer; text-align:left; font-weight:600; }}
  .cls-btn:hover {{ border-color:#60a5fa; }}
  .cls-btn.active {{ background:#059669; border-color:#34d399; color:#fff; font-weight:800; }}
  .cls-btn.skip-active {{ background:#475569; border-color:#94a3b8; color:#fff; }}
  .kbd-hint {{ font-size:12px; color:#94a3b8; margin-top:4px; }}
</style>
</head>
<body>
<header>
  <div>
    <h2 style="margin:0">Etiquetador Turbo · TkdTemporalNet</h2>
    <div class="kbd-hint">Teclas rápidas: <b>1-6</b> etiquetar y avanzar · <b>X</b> descartar pausa/falta · <b>←/→</b> navegar</div>
    {save_banner}
  </div>
  <div class="controls">
    <button class="btn active" id="btnTurbo" onclick="setMode('turbo')">Modo Turbo (1 a 1)</button>
    <button class="btn" id="btnGrid" onclick="setMode('grid')">Vista Grilla</button>
    <button class="btn" id="fAll" onclick="setFilter('all')">Todos</button>
    <button class="btn active" id="fPending" onclick="setFilter('pending')">Sin etiquetar</button>
    <button class="btn" id="fPriority" onclick="setFilter('priority')">Prioritarios (+3/+4/+6/giros)</button>
    {action_btn}
  </div>
</header>
<div class="progress" id="progress"></div>
<div id="root"></div>
<script>
const LIVE_API = {live_flag};
const ITEMS = {json.dumps(items)};
const CLASSES = {json.dumps(ALL_CHOICES)};
const LABELS_ES = {json.dumps(CLASS_LABELS_ES)};
const STORAGE_KEY = 'tkd_labeler_backup_v1';
const state = {{}};
for (const it of ITEMS) {{
  if (it.savedLabel) state[it.id] = it.savedLabel;
}}
if (!LIVE_API) {{
  try {{
    const cached = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');
    for (const [k, v] of Object.entries(cached)) {{
      if (!state[k] && v) state[k] = v;
    }}
  }} catch (e) {{}}
}}

let mode = 'turbo';
let filter = 'pending';
let cursor = 0;

function setStatus(text, kind) {{
  const el = document.getElementById('saveStatus');
  if (!el) return;
  el.textContent = text;
  el.className = 'live-pill' + (kind ? ' ' + kind : '');
}}

function visibleItems() {{
  return ITEMS.filter(it => {{
    if (filter === 'pending') return !state[it.id];
    if (filter === 'priority') return it.delta >= 3 || it.hasSpin || it.spinScore >= 0.45;
    return true;
  }});
}}

function setMode(m) {{
  mode = m;
  document.getElementById('btnTurbo').classList.toggle('active', m === 'turbo');
  document.getElementById('btnGrid').classList.toggle('active', m === 'grid');
  render();
}}

function setFilter(f) {{
  filter = f;
  cursor = 0;
  for (const [id, val] of [['fAll','all'],['fPending','pending'],['fPriority','priority']]) {{
    document.getElementById(id).classList.toggle('active', f === val);
  }}
  render();
}}

async function persistLabel(id, cls) {{
  if (!LIVE_API) {{
    try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (e) {{}}
    setStatus('Guardado en navegador (pulsa Descargar labels.json al terminar)', 'warn');
    return;
  }}
  setStatus('Guardando ' + cls + '…', '');
  try {{
    const resp = await fetch('/api/label', {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ id, label: cls }}),
    }});
    const data = await resp.json();
    if (resp.ok && data.ok) {{
      const cloudNote = data.cloudQueued ? ' + subiendo a Supabase' : '';
      setStatus('✓ Guardado automático (' + data.totalLabeled + ' etiquetas' + cloudNote + ')', '');
    }} else {{
      setStatus('Error al guardar: ' + (data.error || resp.status), 'err');
    }}
  }} catch (err) {{
    setStatus('Sin conexión con servidor local: ' + err, 'err');
  }}
}}

async function syncAllNow() {{
  const btn = document.getElementById('btnSyncAll');
  if (btn) btn.disabled = true;
  setStatus('Sincronizando todas las etiquetas con Supabase…', '');
  try {{
    const resp = await fetch('/api/sync', {{ method: 'POST' }});
    const data = await resp.json();
    if (resp.ok && data.ok) {{
      setStatus('✓ Sincronizado con Supabase (' + data.uploaded + ' nuevos/actualizados, ' + data.errors + ' errores)', '');
    }} else {{
      setStatus('Error sincronizando: ' + (data.error || resp.status), 'err');
    }}
  }} catch (err) {{
    setStatus('Error de red al sincronizar: ' + err, 'err');
  }} finally {{
    if (btn) btn.disabled = false;
  }}
}}

function pick(id, cls, advance) {{
  const wasPending = filter === 'pending';
  state[id] = cls;
  persistLabel(id, cls);
  if (advance && mode === 'turbo' && !wasPending) {{
    const list = visibleItems();
    if (cursor < list.length - 1) cursor++;
  }}
  render();
}}

function renderCard(it, advanceOnClick) {{
  const cur = state[it.id] || '';
  const statusTag = cur === 'SKIP'
    ? '<span class="skip-pill">DESCARTADO</span>'
    : (cur ? `<span class="saved-pill">✓ ${{cur}}</span>` : `<span style="color:#94a3b8">auto: ${{it.autoLabel}}</span>`);
  return `
    <div class="card">
      <div class="meta">
        <span><span class="badge ${{it.competitor}}">${{it.competitor}}</span> +${{it.delta}} pts · t=${{it.impactTs.toFixed(2)}}s · <code>${{it.id}}</code></span>
        <span>${{statusTag}} · spin=${{it.spinScore.toFixed(2)}}</span>
      </div>
      ${{it.img ? `<img src="${{it.img}}" loading="lazy" alt="${{it.id}}" />` : '<div style="padding:20px;color:#64748b">Sin miniatura</div>'}}
      <div class="btns">
        ${{CLASSES.map(c => `<button class="cls-btn ${{cur===c ? (c==='SKIP'?'skip-active':'active') : ''}}" onclick="pick('${{it.id}}','${{c}}',${{advanceOnClick}})">${{LABELS_ES[c]}}</button>`).join('')}}
      </div>
    </div>`;
}}

function render() {{
  const totalLabeled = Object.keys(state).filter(k => state[k] && state[k] !== 'SKIP').length;
  const totalSkipped = Object.keys(state).filter(k => state[k] === 'SKIP').length;
  const list = visibleItems();
  if (cursor >= list.length) cursor = Math.max(0, list.length - 1);

  document.getElementById('progress').innerHTML =
    `<span>Etiquetados: <b>${{totalLabeled}}</b> · Descartados: <b>${{totalSkipped}}</b> · Mostrando: <b>${{list.length}}</b> / ${{ITEMS.length}}` +
    (mode === 'turbo' && list.length ? ` · Clip <b>${{cursor + 1}}/${{list.length}}</b>` : '') + `</span>` +
    (LIVE_API ? `<button class="btn" onclick="downloadLabels()">Descargar respaldo JSON</button>` : '');

  const root = document.getElementById('root');
  if (!list.length) {{
    root.innerHTML = '<div class="card">No quedan clips pendientes en este filtro. ¡Excelente trabajo!</div>';
    return;
  }}
  if (mode === 'turbo') {{
    const it = list[cursor];
    root.innerHTML = `<div class="turbo-wrap">${{renderCard(it, true)}}
      <div style="display:flex;justify-content:space-between;margin-top:12px;">
        <button class="btn" onclick="move(-1)">← Anterior</button>
        <button class="btn" onclick="move(1)">Siguiente →</button>
      </div></div>`;
  }} else {{
    root.innerHTML = `<div class="grid">${{list.map(it => renderCard(it, false)).join('')}}</div>`;
  }}
}}

function move(delta) {{
  const list = visibleItems();
  cursor = Math.max(0, Math.min(list.length - 1, cursor + delta));
  render();
}}

document.addEventListener('keydown', (e) => {{
  if (mode !== 'turbo') return;
  const list = visibleItems();
  if (!list.length) return;
  const it = list[cursor];
  const map = {{ '1':'DIRECT_BODY', '2':'DIRECT_HEAD', '3':'SPIN_BODY', '4':'SPIN_HEAD', '5':'COMBO', '6':'PUNCH', 'x':'SKIP', 'X':'SKIP' }};
  if (map[e.key]) {{
    e.preventDefault();
    pick(it.id, map[e.key], true);
  }} else if (e.key === 'ArrowRight') {{
    e.preventDefault();
    move(1);
  }} else if (e.key === 'ArrowLeft') {{
    e.preventDefault();
    move(-1);
  }}
}});

function downloadLabels() {{
  const blob = new Blob([JSON.stringify(state, null, 2)], {{type:'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'labels.json';
  a.click();
}}

render();
</script>
</body>
</html>
"""
    return html, len(items), labeled_count


def build_labeler_html(clips_dir: Path, out_html: Path) -> int:
    html, total, labeled = render_labeler_html(clips_dir, live_api=False)
    out_html.write_text(html, encoding="utf-8")
    print(f"[OK] Etiquetador Turbo generado en {out_html} ({total} clips, {labeled} ya etiquetados).")
    return total


def serve_labeler(clips_dir: Path, port: int = 8765, open_browser: bool = True) -> int:
    clips_dir = clips_dir.resolve()
    lock = threading.Lock()
    labels_state = _load_labels(clips_dir)

    try:
        import dataset_store
    except Exception:
        dataset_store = None  # type: ignore

    class LabelerHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                html, _, _ = render_labeler_html(clips_dir, live_api=True)
                raw = html.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if parsed.path.startswith("/thumb/") and parsed.path.endswith(".jpg"):
                clip_id = Path(urllib.parse.unquote(parsed.path[len("/thumb/") : -4])).name
                jpg_path = clips_dir / f"{clip_id}.jpg"
                if jpg_path.is_file():
                    raw = jpg_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "public, max-age=3600")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

            self.send_error(404, "Not found")

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/label":
                length = int(self.headers.get("Content-Length") or "0")
                try:
                    body = json.loads(self.rfile.read(length).decode("utf-8"))
                except Exception:
                    self._send_json(400, {"ok": False, "error": "JSON inválido"})
                    return
                clip_id = str(body.get("id") or "").strip()
                label = str(body.get("label") or "").strip().upper()
                if not clip_id or label not in ALL_CHOICES:
                    self._send_json(400, {"ok": False, "error": "Clip o etiqueta inválida"})
                    return

                with lock:
                    labels_state[clip_id] = label
                    _save_labels_atomic(clips_dir, labels_state)
                    total_labeled = sum(1 for v in labels_state.values() if v and v != "SKIP")

                cloud_queued = False
                if dataset_store is not None:
                    npz_p = clips_dir / f"{clip_id}.npz"
                    jpg_p = clips_dir / f"{clip_id}.jpg"
                    if npz_p.is_file():
                        cloud_queued = bool(
                            dataset_store.enqueue_clip_upload(
                                clip_id,
                                npz_p,
                                jpg_p if jpg_p.is_file() else None,
                                human_label=label,
                            )
                        )
                print(
                    f"[LABEL] {clip_id} -> {label} (guardado en labels.json"
                    + (", encolado a Supabase)" if cloud_queued else ")"),
                    flush=True,
                )
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "id": clip_id,
                        "label": label,
                        "totalLabeled": total_labeled,
                        "cloudQueued": cloud_queued,
                    },
                )
                return

            if parsed.path == "/api/sync":
                if dataset_store is None:
                    self._send_json(500, {"ok": False, "error": "dataset_store no disponible"})
                    return
                store = dataset_store.SupabaseDatasetStore()
                if not store.configured:
                    self._send_json(400, {"ok": False, "error": "Supabase no configurado en .env"})
                    return
                ok_n, err_n = store.push_local_dataset(clips_dir, only_labeled=False)
                self._send_json(200, {"ok": True, "uploaded": ok_n, "errors": err_n})
                return

            self.send_error(404, "Not found")

    server: Optional[ThreadingHTTPServer] = None
    chosen_port = port
    for candidate in range(port, port + 15):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", candidate), LabelerHandler)
            chosen_port = candidate
            break
        except OSError:
            continue

    if server is None:
        print(f"[ERROR] No se encontró puerto libre a partir de {port}.")
        return 1

    url = f"http://127.0.0.1:{chosen_port}/"
    print("=====================================================================", flush=True)
    print(f"  Etiquetador Turbo con Autoguardado -> {url}", flush=True)
    print(f"  Carpeta dataset : {clips_dir}", flush=True)
    print("  Cada tecla (1-6 / X) guarda en labels.json y sube a Supabase sola.", flush=True)
    print("  Pulsa Ctrl+C aquí cuando termines.", flush=True)
    print("=====================================================================", flush=True)

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Etiquetador cerrado. Todo tu progreso quedó guardado en dataset/labels.json.", flush=True)
    finally:
        server.server_close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Etiquetador visual Turbo con autoguardado y Supabase.")
    parser.add_argument("--clips", type=str, default="./dataset", help="Carpeta con archivos .npz/.jpg.")
    parser.add_argument("--out", type=str, default="", help="Si se indica, genera un archivo HTML estático en vez de abrir el servidor autoguardado.")
    parser.add_argument("--port", type=int, default=8765, help="Puerto local para el modo autoguardado (default: 8765).")
    parser.add_argument("--no-browser", action="store_true", help="No abrir navegador automáticamente.")
    args = parser.parse_args()

    clips_dir = Path(args.clips)
    if args.out:
        build_labeler_html(clips_dir, Path(args.out))
        return 0
    return serve_labeler(clips_dir, port=args.port, open_browser=not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
