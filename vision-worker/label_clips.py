#!/usr/bin/env python3
"""
tkd-stream-poc | Etiquetador Visual Turbo (Teclado 1-6 + X descartar) para TkdTemporalNet.

Uso:
  ./venv/bin/python label_clips.py --clips ./dataset --out labeler.html

Atajos de teclado en modo Turbo:
  1 = Patada al peto (DIRECT_BODY)      2 = Patada a la cabeza (DIRECT_HEAD)
  3 = Giro al peto (SPIN_BODY)          4 = Giro a la cabeza (SPIN_HEAD)
  5 = Combo / encadenada (COMBO)        6 = Puño al peto (PUNCH)
  X = Descartar pausa / Gam-jeom (SKIP) ← / → = Clip anterior / siguiente

Guarda el archivo descargado en vision-worker/dataset/labels.json y reentrena gratis con:
  ./venv/bin/python train_action_net.py --dataset ./dataset --labels ./dataset/labels.json
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from action_net import ACTION_CLASSES

CLASS_LABELS_ES = {
    "DIRECT_BODY": "[1] Directa Peto (+2)",
    "DIRECT_HEAD": "[2] Directa Cabeza (+3)",
    "SPIN_BODY": "[3] Giro Peto (+4)",
    "SPIN_HEAD": "[4] Giro Cabeza (+5/+6)",
    "COMBO": "[5] Combo / Encadenada",
    "PUNCH": "[6] Puño al peto (+1)",
    "SKIP": "[X] Descartar (pausa / falta)",
}


def build_labeler_html(clips_dir: Path, out_html: Path) -> int:
    existing_labels: Dict[str, str] = {}
    labels_file = clips_dir / "labels.json"
    if labels_file.is_file():
        try:
            existing_labels = json.loads(labels_file.read_text(encoding="utf-8"))
        except Exception:
            existing_labels = {}

    items: List[Dict[str, Any]] = []
    for npz_path in sorted(clips_dir.glob("*.npz")):
        try:
            data = np.load(str(npz_path), allow_pickle=False)
            clip_id = npz_path.stem
            jpg_path = npz_path.with_suffix(".jpg")
            img_b64 = ""
            if jpg_path.is_file():
                img_b64 = "data:image/jpeg;base64," + base64.b64encode(jpg_path.read_bytes()).decode("ascii")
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
                    "img": img_b64,
                }
            )
        except Exception:
            continue

    all_choices = list(ACTION_CLASSES) + ["SKIP"]

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TKD ActionNet — Etiquetador Turbo ({len(items)})</title>
<style>
  body {{ background:#090d16; color:#e5ecff; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:20px; }}
  header {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:16px; border-bottom:1px solid #1f2a44; padding-bottom:14px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; }}
  button.btn {{ background:#18233b; color:#e2e8f0; border:1px solid #2d4069; padding:8px 14px; border-radius:8px; font-weight:600; cursor:pointer; }}
  button.btn.active {{ background:#2563eb; border-color:#60a5fa; color:#fff; }}
  button.export {{ background:#10b981; color:#04130d; border:none; padding:9px 18px; border-radius:8px; font-weight:800; cursor:pointer; }}
  .progress {{ font-size:13px; color:#93c5fd; margin-bottom:12px; }}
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
  </div>
  <div class="controls">
    <button class="btn active" id="btnTurbo" onclick="setMode('turbo')">Modo Turbo (1 a 1)</button>
    <button class="btn" id="btnGrid" onclick="setMode('grid')">Vista Grilla</button>
    <button class="btn active" id="fAll" onclick="setFilter('all')">Todos</button>
    <button class="btn" id="fPending" onclick="setFilter('pending')">Sin etiquetar</button>
    <button class="btn" id="fPriority" onclick="setFilter('priority')">Prioritarios (+3/+4/+5/giros)</button>
    <button class="export" onclick="downloadLabels()">Descargar labels.json</button>
  </div>
</header>
<div class="progress" id="progress"></div>
<div id="root"></div>
<script>
const ITEMS = {json.dumps(items)};
const CLASSES = {json.dumps(all_choices)};
const LABELS_ES = {json.dumps(CLASS_LABELS_ES)};
const state = {{}};
for (const it of ITEMS) {{
  if (it.savedLabel) state[it.id] = it.savedLabel;
}}

let mode = 'turbo';
let filter = 'all';
let cursor = 0;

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

function pick(id, cls, advance) {{
  state[id] = cls;
  if (advance && mode === 'turbo') {{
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
      ${{it.img ? `<img src="${{it.img}}" alt="${{it.id}}" />` : '<div style="padding:20px;color:#64748b">Sin miniatura</div>'}}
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
    `Etiquetados: <b>${{totalLabeled}}</b> · Descartados: <b>${{totalSkipped}}</b> · Mostrando: <b>${{list.length}}</b> / ${{ITEMS.length}}` +
    (mode === 'turbo' && list.length ? ` · Clip <b>${{cursor + 1}}/${{list.length}}</b>` : '');

  const root = document.getElementById('root');
  if (!list.length) {{
    root.innerHTML = '<div class="card">No hay clips en este filtro. ¡Buen trabajo!</div>';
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
    out_html.write_text(html, encoding="utf-8")
    print(f"[OK] Etiquetador Turbo generado en {out_html} ({len(items)} clips, {len(existing_labels)} ya etiquetados).")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generar etiquetador HTML Turbo para clips TKD.")
    parser.add_argument("--clips", type=str, default="./dataset", help="Carpeta con archivos .npz/.jpg.")
    parser.add_argument("--out", type=str, default="labeler.html", help="Archivo HTML de salida.")
    args = parser.parse_args()
    build_labeler_html(Path(args.clips), Path(args.out))


if __name__ == "__main__":
    main()
