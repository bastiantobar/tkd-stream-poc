#!/usr/bin/env python3
"""
tkd-stream-poc | Mini Etiquetador Visual de Clips Reales (.npz + .jpg) para TkdTemporalNet.

Uso:
  python label_clips.py --clips ./clips --out labeler.html

Abre labeler.html en cualquier navegador, revisa las tiras de 3 frames de cada acción real
capturada por el worker, elige la clase correcta con 1 clic y descarga 'labels.json'.
Luego reentrena tu red neuronal 100% gratis con:
  python train_action_net.py --dataset ./clips --labels labels.json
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
    "DIRECT_BODY": "Directa Peto (+2)",
    "DIRECT_HEAD": "Directa Cabeza (+3)",
    "SPIN_BODY": "Giro Peto (+4)",
    "SPIN_HEAD": "Giro Cabeza (+5)",
    "COMBO": "Combo sin giro (+4/+5)",
    "PUNCH": "Puño (+1)",
}


def build_labeler_html(clips_dir: Path, out_html: Path) -> int:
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
                    "videoId": str(data.get("video_id", "")),
                    "competitor": str(data.get("competitor", "")),
                    "delta": int(data.get("delta", 0)),
                    "impactTs": float(data.get("impact_ts", 0.0)),
                    "label": str(data.get("label", "DIRECT_BODY")),
                    "hasSpin": bool(data.get("has_spin", False)),
                    "spinScore": float(data.get("spin_score", 0.0)),
                    "img": img_b64,
                }
            )
        except Exception:
            continue

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>TKD ActionNet — Etiquetador de Clips ({len(items)})</title>
<style>
  body {{ background:#090d16; color:#e5ecff; font-family:system-ui,-apple-system,sans-serif; margin:0; padding:24px; }}
  header {{ display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; margin-bottom:20px; border-bottom:1px solid #1f2a44; padding-bottom:14px; }}
  button.export {{ background:#2563eb; color:#fff; border:none; padding:10px 18px; border-radius:8px; font-weight:700; cursor:pointer; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(380px, 1fr)); gap:16px; }}
  .card {{ background:#111829; border:1px solid #22304e; border-radius:12px; padding:14px; display:flex; flex-direction:column; gap:10px; }}
  .meta {{ display:flex; justify-content:space-between; font-size:13px; color:#9fb3d9; }}
  .badge {{ padding:2px 8px; border-radius:999px; font-weight:700; font-size:12px; }}
  .CHUNG {{ background:#1d4ed8; color:#fff; }}
  .HONG {{ background:#b91c1c; color:#fff; }}
  img {{ width:100%; border-radius:8px; background:#05070d; min-height:110px; object-fit:cover; }}
  .btns {{ display:grid; grid-template-columns:repeat(2, 1fr); gap:6px; }}
  .cls-btn {{ background:#18233b; color:#cbd5e1; border:1px solid #2a3b61; border-radius:6px; padding:7px 8px; font-size:12px; cursor:pointer; text-align:left; }}
  .cls-btn.active {{ background:#059669; border-color:#10b981; color:#fff; font-weight:700; }}
</style>
</head>
<body>
<header>
  <div>
    <h2 style="margin:0">Etiquetador TkdTemporalNet ({len(items)} clips)</h2>
    <small style="color:#94a3b8">Corrige las técnicas y descarga <code>labels.json</code> para reentrenar gratis.</small>
  </div>
  <button class="export" onclick="downloadLabels()">Descargar labels.json</button>
</header>
<div class="grid" id="grid"></div>
<script>
const ITEMS = {json.dumps(items)};
const CLASSES = {json.dumps(list(ACTION_CLASSES))};
const LABELS_ES = {json.dumps(CLASS_LABELS_ES)};
const state = Object.fromEntries(ITEMS.map(it => [it.id, it.label]));

function render() {{
  const grid = document.getElementById('grid');
  grid.innerHTML = ITEMS.map(it => `
    <div class="card">
      <div class="meta">
        <span><span class="badge ${{it.competitor}}">${{it.competitor}}</span> +${{it.delta}} pts · t=${{it.impactTs.toFixed(2)}}s</span>
        <span>spin=${{it.spinScore.toFixed(2)}}</span>
      </div>
      ${{it.img ? `<img src="${{it.img}}" alt="${{it.id}}" />` : '<div style="padding:20px;color:#64748b">Sin miniatura</div>'}}
      <div class="btns">
        ${{CLASSES.map(c => `<button class="cls-btn ${{state[it.id]===c?'active':''}}" onclick="pick('${{it.id}}','${{c}}')">${{LABELS_ES[c]}}</button>`).join('')}}
      </div>
    </div>
  `).join('');
}}
function pick(id, cls) {{ state[id] = cls; render(); }}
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
    print(f"[OK] Etiquetador generado en {out_html} ({len(items)} clips).")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generar etiquetador HTML para clips TKD.")
    parser.add_argument("--clips", type=str, required=True, help="Carpeta con archivos .npz/.jpg.")
    parser.add_argument("--out", type=str, default="labeler.html", help="Archivo HTML de salida.")
    args = parser.parse_args()
    build_labeler_html(Path(args.clips), Path(args.out))


if __name__ == "__main__":
    main()
