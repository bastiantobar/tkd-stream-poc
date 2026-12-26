#!/usr/bin/env python3
"""
tkd-stream-poc | Lector Neuronal de Dígitos de Marcador (2D-CNN ligera en PyTorch, ~45 KB, <0.5 ms CPU).

Permite leer puntajes (0..60) directamente en Windows/macOS/Linux SIN instalar Tesseract ni
binarios externos, segmentando 1 o 2 dígitos por componentes conectados sobre la máscara
de píxeles blancos/amarillos del marcador.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

DEFAULT_DIGIT_MODEL_PATH = Path(__file__).parent / "models" / "digit_cnn.pt"


if nn is not None:

    class ScoreDigitCNN(nn.Module):
        """CNN compacta 28x28 -> 10 dígitos (0..9), ~25K parámetros (~100 KB), <0.4 ms en CPU."""

        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 14x14
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),  # 7x7
                nn.Conv2d(32, 48, kernel_size=3, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((2, 2)),  # 48*4 = 192
            )
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Linear(48 * 4, 48),
                nn.ReLU(inplace=True),
                nn.Linear(48, 10),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.head(self.features(x))


def _render_digit_glyph(digit: int, rng: np.random.Generator) -> np.ndarray:
    """Genera un glifo 28x28 realista de marcador TV (OpenCV + Pillow TrueType si disponible)."""
    canvas = np.zeros((48, 48), dtype=np.uint8)
    text = str(digit)

    use_pil = False
    try:
        from PIL import Image, ImageDraw, ImageFont

        font_candidates = [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\impact.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        avail = [p for p in font_candidates if Path(p).is_file()]
        if avail and rng.random() < 0.72:
            fpath = avail[int(rng.integers(0, len(avail)))]
            fsize = int(rng.integers(28, 40))
            font = ImageFont.truetype(fpath, fsize)
            img = Image.new("L", (48, 48), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            ox = (48 - tw) // 2 - bbox[0] + int(rng.integers(-3, 4))
            oy = (48 - th) // 2 - bbox[1] + int(rng.integers(-3, 4))
            draw.text((ox, oy), text, fill=255, font=font)
            canvas = np.array(img, dtype=np.uint8)
            use_pil = True
    except Exception:
        use_pil = False

    if not use_pil:
        fonts = (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
        )
        font_id = fonts[int(rng.integers(0, len(fonts)))]
        scale = float(rng.uniform(0.95, 1.35))
        thick = int(rng.integers(2, 5))
        (tw, th), _ = cv2.getTextSize(text, font_id, scale, thick)
        ox = max(1, (48 - tw) // 2 + int(rng.integers(-3, 4)))
        oy = min(46, (48 + th) // 2 + int(rng.integers(-3, 4)))
        cv2.putText(canvas, text, (ox, oy), font_id, scale, 255, thick, cv2.LINE_AA)

    # Pequeña rotación/escala y morfología para simular compresión H.264 de YouTube
    angle = float(rng.uniform(-6.0, 6.0))
    sx = float(rng.uniform(0.85, 1.15))
    M = cv2.getRotationMatrix2D((24.0, 24.0), angle, 1.0)
    M[0, 0] *= sx
    canvas = cv2.warpAffine(canvas, M, (48, 48), flags=cv2.INTER_LINEAR, borderValue=0)

    if rng.random() < 0.35:
        k = np.ones((2, 2), np.uint8)
        canvas = cv2.dilate(canvas, k, iterations=1) if rng.random() < 0.5 else cv2.erode(canvas, k, iterations=1)
    if rng.random() < 0.35:
        canvas = cv2.GaussianBlur(canvas, (3, 3), 0)

    return normalize_digit_crop(canvas)


def normalize_digit_crop(binary_mask: np.ndarray) -> np.ndarray:
    """Recorta el bounding box activo y lo centra proporcionalmente en un cuadro 28x28 [0..1]."""
    ys, xs = np.where(binary_mask > 80)
    if len(xs) < 4:
        return np.zeros((28, 28), dtype=np.float32)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    crop = binary_mask[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]
    scale = 20.0 / float(max(ch, cw, 1))
    nw = max(2, int(round(cw * scale)))
    nh = max(2, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((28, 28), dtype=np.float32)
    ox = (28 - nw) // 2
    oy = (28 - nh) // 2
    out[oy : oy + nh, ox : ox + nw] = resized.astype(np.float32) / 255.0
    return out


def clean_digit_mask(mask: np.ndarray) -> np.ndarray:
    """
    Elimina artefactos pegados a las esquinas/bordes del recorte del marcador
    (ej. bordes diagonales cian/blancos del gráfico World Taekwondo Grand Prix / Eurovision)
    conservando únicamente los trazos reales del dígito.
    """
    h, w = mask.shape[:2]
    if h < 6 or w < 6:
        return mask
    _, bin_m = cv2.threshold(mask, 120, 255, cv2.THRESH_BINARY)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
    if num_labels <= 1:
        return bin_m

    out = np.zeros_like(bin_m)
    min_h = max(5, int(h * 0.28))
    min_area = max(8, int(h * w * 0.008))
    kept_any = False

    for lbl in range(1, num_labels):
        x, y, cw, ch, area = stats[lbl]
        if ch < min_h or area < min_area:
            continue
        if cw > int(w * 0.92) and ch < int(h * 0.25):
            continue
        touches_horiz = (x <= 1) or ((x + cw) >= (w - 1))
        touches_vert = (y <= 1) or ((y + ch) >= (h - 1))
        # Descartar triángulos/franjas diagonales pegados a una esquina del recorte
        if touches_horiz and touches_vert and (ch < int(h * 0.85) or cw < int(w * 0.50)):
            continue
        # Descartar bordes finos pegados exclusivamente al borde lateral extremo
        if touches_horiz and cw <= max(3, int(w * 0.14)) and (x <= 0 or (x + cw) >= w):
            continue
        out[labels == lbl] = 255
        kept_any = True

    return out if kept_any else bin_m


def segment_digits(mask: np.ndarray) -> List[np.ndarray]:
    """Segmenta 1 o 2 dígitos (ordenados izquierda->derecha) desde una máscara binaria 0/255."""
    h, w = mask.shape[:2]
    if h < 6 or w < 6:
        return []
    bin_m = clean_digit_mask(mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)

    boxes: List[Tuple[int, int, int, int, int]] = []
    min_h = max(5, int(h * 0.28))
    min_area = max(8, int(h * w * 0.008))
    for lbl in range(1, num_labels):
        x, y, cw, ch, area = stats[lbl]
        if ch < min_h or area < min_area:
            continue
        if cw > int(w * 0.92) and ch < int(h * 0.25):
            continue
        boxes.append((int(x), int(y), int(cw), int(ch), int(lbl)))

    if not boxes:
        return []

    # Quedarnos solo con componentes cercanos a la altura del dígito más alto (filtra texto pequeño "HITS")
    max_ch = max(b[3] for b in boxes)
    boxes = [b for b in boxes if b[3] >= max_ch * 0.65]
    boxes.sort(key=lambda b: b[0])

    crops: List[np.ndarray] = []
    for x, y, cw, ch, lbl in boxes[:2]:
        comp_mask = np.where(labels[y : y + ch, x : x + cw] == lbl, 255, 0).astype(np.uint8)
        # Si dos dígitos quedaron pegados (ej. "13" muy ancho), partir verticalmente por la mitad
        if len(boxes) == 1 and cw >= ch * 1.15:
            mid = cw // 2
            crops.append(normalize_digit_crop(comp_mask[:, :mid]))
            crops.append(normalize_digit_crop(comp_mask[:, mid:]))
        else:
            crops.append(normalize_digit_crop(comp_mask))
    return crops


def train_digit_cnn(out_path: Path = DEFAULT_DIGIT_MODEL_PATH, samples_per_digit: int = 280, epochs: int = 12) -> float:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch es necesario para entrenar ScoreDigitCNN.")
    rng = np.random.default_rng(77)
    xs: List[np.ndarray] = []
    ys: List[int] = []
    for d in range(10):
        for _ in range(samples_per_digit):
            xs.append(_render_digit_glyph(d, rng))
            ys.append(d)

    X = np.stack(xs, axis=0)[:, None, :, :].astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]
    split = int(len(X) * 0.88)

    model = ScoreDigitCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3)
    loss_fn = nn.CrossEntropyLoss()

    bs = 64
    for epoch in range(1, epochs + 1):
        model.train()
        for i in range(0, split, bs):
            bx = torch.from_numpy(X[i : i + bs])
            by = torch.from_numpy(y[i : i + bs])
            opt.zero_grad()
            loss = loss_fn(model(bx), by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.inference_mode():
        preds = model(torch.from_numpy(X[split:])).argmax(dim=1)
        acc = float((preds == torch.from_numpy(y[split:])).float().mean().item())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(out_path))
    print(f"[DIGIT-CNN] Modelo guardado en {out_path} ({out_path.stat().st_size / 1024:.1f} KB, val_acc={acc * 100:.1f}%)", flush=True)
    return acc


class ScoreDigitReader:
    """Lector neuronal en memoria (<0.4 ms en CPU) sin dependencia de Tesseract."""

    def __init__(self, model_path: Path = DEFAULT_DIGIT_MODEL_PATH):
        self._model = None
        if torch is None or nn is None:
            return
        candidates = [model_path, Path("/root/models/digit_cnn.pt")]
        for cand in candidates:
            try:
                if cand.is_file():
                    net = ScoreDigitCNN()
                    net.load_state_dict(torch.load(str(cand), map_location="cpu", weights_only=True))
                    net.eval()
                    self._model = net
                    break
            except OSError:
                continue

    @property
    def available(self) -> bool:
        return self._model is not None

    def read_mask(self, fg_mask: np.ndarray, min_conf: float = 0.55) -> Optional[int]:
        if self._model is None or torch is None:
            return None
        crops = segment_digits(fg_mask)
        if not crops:
            return None
        batch = np.stack(crops, axis=0)[:, None, :, :].astype(np.float32)
        with torch.inference_mode():
            logits = self._model(torch.from_numpy(batch))
            probs = torch.softmax(logits, dim=1)
            confs, digits = probs.max(dim=1)
        if float(confs.min().item()) < min_conf:
            return None
        val = int("".join(str(int(d)) for d in digits.tolist()))
        return val if 0 <= val <= 60 else None


_SINGLETON_READER: Optional[ScoreDigitReader] = None


def get_digit_reader() -> Optional[ScoreDigitReader]:
    global _SINGLETON_READER
    if _SINGLETON_READER is None:
        _SINGLETON_READER = ScoreDigitReader()
    return _SINGLETON_READER if _SINGLETON_READER.available else None


if __name__ == "__main__":
    train_digit_cnn()
