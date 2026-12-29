#!/usr/bin/env python3
"""
tkd-stream-poc | Entrenador 100% gratis de TkdTemporalNet (1D-CNN + BiGRU + Attention).

Modos de uso:
  1) Entrenar modelo base biomecánico en CPU (~15s):
       python train_action_net.py --out models/tkd_action_net.pt

  2) Reentrenar / hacer fine-tuning con clips reales (.npz) + labels.json de tus combates:
       python train_action_net.py --dataset ./clips --labels labels.json --out models/tkd_action_net.pt

  Funciona en tu CPU local o en Google Colab Free / Kaggle Free sin tarjeta.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from action_net import (
    ACTION_CLASSES,
    CLASS_TO_IDX,
    DEFAULT_MODEL_PATH,
    KP_LEFT_ANKLE,
    KP_LEFT_ELBOW,
    KP_LEFT_HIP,
    KP_LEFT_KNEE,
    KP_LEFT_SHOULDER,
    KP_LEFT_WRIST,
    KP_NOSE,
    KP_RIGHT_ANKLE,
    KP_RIGHT_ELBOW,
    KP_RIGHT_HIP,
    KP_RIGHT_KNEE,
    KP_RIGHT_SHOULDER,
    KP_RIGHT_WRIST,
    SEQ_LEN,
    TkdTemporalNet,
    extract_sequence_features,
)

# Pares simétricos COCO para Data Augmentation por espejo horizontal
LEFT_RIGHT_PAIRS = (
    (1, 2),
    (3, 4),
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_ELBOW, KP_RIGHT_ELBOW),
    (KP_LEFT_WRIST, KP_RIGHT_WRIST),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_KNEE, KP_RIGHT_KNEE),
    (KP_LEFT_ANKLE, KP_RIGHT_ANKLE),
)


def augment_keypoints_sequence(kps: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Data Augmentation biomecánica: espejo horizontal, velocidad ±15%, desplazamiento y jitter."""
    out = kps.copy().astype(np.float32)
    n = out.shape[0]

    # 1) Espejo horizontal (50% probabilidad)
    if rng.random() < 0.5:
        out[:, :, 0] = -out[:, :, 0] + 640.0
        for l_idx, r_idx in LEFT_RIGHT_PAIRS:
            tmp = out[:, l_idx, :].copy()
            out[:, l_idx, :] = out[:, r_idx, :]
            out[:, r_idx, :] = tmp

    # 2) Variación temporal de velocidad (±15%) + pequeño desplazamiento de fase
    if n >= 8:
        scale = float(rng.uniform(0.85, 1.15))
        shift = float(rng.uniform(-0.08, 0.08))
        src = np.linspace(0.0, 1.0, n, dtype=np.float32)
        dst = np.clip((src - 0.5) * scale + 0.5 + shift, 0.0, 1.0)
        flat = out.reshape(n, -1)
        warped = np.empty_like(flat)
        for col in range(flat.shape[1]):
            warped[:, col] = np.interp(dst, src, flat[:, col])
        out = warped.reshape(n, 17, 3)

    # 3) Ruido gaussiano realista de detector de pose + dropout aleatorio + oclusiones breves de clinch
    noise_xy = rng.normal(0.0, rng.uniform(1.0, 3.5), size=(n, 17, 2)).astype(np.float32)
    out[:, :, :2] += noise_xy
    if rng.random() < 0.25:
        drop_joint = int(rng.integers(0, 17))
        out[:, drop_joint, 2] *= float(rng.uniform(0.0, 0.2))
    # Simular oclusión breve de 1-2 frames en cruces simultáneos (hombro/tobillo tapado)
    if rng.random() < 0.30 and n >= 8:
        t0 = int(rng.integers(2, n - 3))
        occ_len = int(rng.integers(1, 3))
        occ_joints = rng.choice([KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER, KP_LEFT_ANKLE, KP_RIGHT_ANKLE], size=2, replace=False)
        for j in occ_joints:
            out[t0 : t0 + occ_len, int(j), 2] = 0.05

    return out


def _synthesize_single_sequence(
    cls_name: str,
    rng: np.random.Generator,
    n_frames: int = SEQ_LEN,
) -> np.ndarray:
    """
    Genera una trayectoria biomecánica sintética [n_frames, 17, 3] de un competidor WT
    para preentrenamiento base de las 6 clases (directa peto/cabeza, giro peto/cabeza, combo, puño).
    """
    kps = np.zeros((n_frames, 17, 3), dtype=np.float32)
    kps[:, :, 2] = rng.uniform(0.75, 0.98, size=(n_frames, 17))

    cx0 = float(rng.uniform(220.0, 420.0))
    cy0 = float(rng.uniform(210.0, 260.0))  # cadera Y
    torso_h = float(rng.uniform(55.0, 95.0))
    facing = 1.0 if rng.random() < 0.5 else -1.0  # +1 mira derecha, -1 mira izquierda
    stance_w = torso_h * float(rng.uniform(0.32, 0.52))
    leg_len = torso_h * float(rng.uniform(1.15, 1.35))
    peak_t = float(rng.uniform(0.35, 0.72))
    kick_width = float(rng.uniform(0.11, 0.19))
    use_right_leg = bool(rng.random() < 0.5)
    # Variantes realistas para COMBO: 0=devolución misma pierna + cambio altura, 1=encadenada alterna L->R, 2=directa + giro, 3=triple encadenada rápida
    combo_variant = int(rng.integers(0, 4)) if cls_name == "COMBO" else -1
    # Variante lateral (Dwit Chagui de costado) o tornado 360° para giros
    side_spin = bool(cls_name in ("SPIN_BODY", "SPIN_HEAD") and rng.random() < 0.45)
    full_360_spin = bool(cls_name in ("SPIN_BODY", "SPIN_HEAD") and not side_spin and rng.random() < 0.35)

    for i in range(n_frames):
        u = i / float(max(1, n_frames - 1))
        # Desplazamiento horizontal natural del competidor hacia el rival
        cx = cx0 + facing * (u - 0.5) * torso_h * float(rng.uniform(0.3, 0.9))
        hip_y = cy0 + math.sin(u * math.pi * 2.0) * 3.0
        sh_y = hip_y - torso_h

        # Ángulo de rotación del torso:
        # - Directa / puño: permanece mirando al rival (±25°)
        # - Giro (SPIN_BODY / SPIN_HEAD): rotación 180°..320° (incluyendo Dwit Chagui de perfil lateral)
        # - Combo mixto (combo_variant == 2): patada directa inicial + giro en la segunda acción
        if cls_name in ("SPIN_BODY", "SPIN_HEAD"):
            spin_prog = 1.0 / (1.0 + math.exp(-14.0 * (u - (peak_t - 0.06))))
            yaw_mult = float(rng.uniform(1.75, 2.15)) if full_360_spin else float(rng.uniform(0.95, 1.65))
            yaw = spin_prog * math.pi * yaw_mult
            width_scale = 0.38 if side_spin else 0.55
            s_half = stance_w * width_scale * math.cos(yaw) * facing
            h_half = stance_w * (width_scale * 0.85) * math.cos(yaw - 0.18) * facing
        elif cls_name == "COMBO" and combo_variant == 2:
            p2 = min(0.84, peak_t + 0.18)
            spin_prog = 1.0 / (1.0 + math.exp(-14.0 * (u - (p2 - 0.05))))
            yaw = spin_prog * math.pi * float(rng.uniform(1.0, 1.4))
            s_half = stance_w * 0.50 * math.cos(yaw) * facing
            h_half = stance_w * 0.42 * math.cos(yaw - 0.15) * facing
        else:
            wobble = math.sin((u - peak_t) * 3.0) * 0.15
            s_half = stance_w * 0.52 * (1.0 - abs(wobble)) * facing
            h_half = stance_w * 0.42 * facing

        # Cabeza y hombros/caderas
        kps[i, KP_NOSE, :2] = [cx + facing * torso_h * 0.08, sh_y - torso_h * 0.35]
        kps[i, KP_LEFT_SHOULDER, :2] = [cx - s_half, sh_y]
        kps[i, KP_RIGHT_SHOULDER, :2] = [cx + s_half, sh_y]
        kps[i, KP_LEFT_HIP, :2] = [cx - h_half, hip_y]
        kps[i, KP_RIGHT_HIP, :2] = [cx + h_half, hip_y]

        # Brazos en guardia por defecto
        kps[i, KP_LEFT_ELBOW, :2] = [cx - s_half + facing * torso_h * 0.20, sh_y + torso_h * 0.45]
        kps[i, KP_RIGHT_ELBOW, :2] = [cx + s_half + facing * torso_h * 0.25, sh_y + torso_h * 0.45]
        kps[i, KP_LEFT_WRIST, :2] = [cx + facing * torso_h * 0.35, sh_y + torso_h * 0.35]
        kps[i, KP_RIGHT_WRIST, :2] = [cx + facing * torso_h * 0.45, sh_y + torso_h * 0.30]

        # Perfil temporal de extensión de patada (simple, devolución misma pierna, encadenada alterna o giro mixto)
        frame_right_leg = use_right_leg
        if cls_name == "COMBO":
            p1 = max(0.20, peak_t - 0.18)
            p2 = min(0.84, peak_t + 0.18)
            ext1 = math.exp(-0.5 * ((u - p1) / (kick_width * 0.72)) ** 2)
            ext2 = math.exp(-0.5 * ((u - p2) / (kick_width * 0.72)) ** 2)
            if combo_variant == 0:
                # Devolución con la misma pierna sin bajar completamente el pie + cambio de altura (peto -> cabeza)
                rechamber = 0.48 if (p1 < u < p2) else 0.0
                kick_ext = max(ext1, ext2, rechamber)
                is_head_phase = u >= (p1 + p2) * 0.5
                target_y = (sh_y - torso_h * 0.22) if is_head_phase else (hip_y - torso_h * 0.42)
            elif combo_variant == 1:
                # Encadenada alterna (pierna derecha luego izquierda, con o sin cambio de altura)
                kick_ext = max(ext1, ext2)
                if ext2 > ext1:
                    frame_right_leg = not use_right_leg
                is_head_phase = ext2 >= ext1 and rng.random() < 0.65
                target_y = (sh_y - torso_h * 0.22) if is_head_phase else (hip_y - torso_h * 0.45)
            elif combo_variant == 3:
                # Encadenada rápida de 3 golpes alternos (peto -> peto -> cabeza)
                pa, pb, pc = 0.22, 0.50, 0.78
                ea = math.exp(-0.5 * ((u - pa) / (kick_width * 0.62)) ** 2)
                eb = math.exp(-0.5 * ((u - pb) / (kick_width * 0.62)) ** 2)
                ec = math.exp(-0.5 * ((u - pc) / (kick_width * 0.62)) ** 2)
                kick_ext = max(ea, eb, ec)
                if eb >= ea and eb >= ec:
                    frame_right_leg = not use_right_leg
                target_y = (sh_y - torso_h * 0.22) if (ec >= ea and ec >= eb) else (hip_y - torso_h * 0.44)
            else:
                # Patada directa + giro encadenado
                kick_ext = max(ext1, ext2)
                if ext2 > ext1:
                    frame_right_leg = not use_right_leg
                is_head_phase = ext2 >= ext1 and rng.random() < 0.55
                target_y = (sh_y - torso_h * 0.20) if is_head_phase else (hip_y - torso_h * 0.45)
        elif cls_name == "PUNCH":
            punch_ext = math.exp(-0.5 * ((u - peak_t) / 0.12) ** 2)
            kick_ext = 0.0
            target_y = hip_y + leg_len
            # Extender puño fuertemente hacia adelante a altura del peto
            kps[i, KP_RIGHT_ELBOW, :2] = [cx + facing * torso_h * (0.25 + 0.45 * punch_ext), sh_y + torso_h * 0.25]
            kps[i, KP_RIGHT_WRIST, :2] = [cx + facing * torso_h * (0.45 + 0.85 * punch_ext), sh_y + torso_h * 0.15]
        else:
            kick_ext = math.exp(-0.5 * ((u - peak_t) / kick_width) ** 2)
            if cls_name in ("DIRECT_HEAD", "SPIN_HEAD"):
                target_y = sh_y - torso_h * float(rng.uniform(0.10, 0.45))
            else:
                target_y = hip_y - torso_h * float(rng.uniform(0.25, 0.65))

        # Pierna de apoyo (en suelo) y pierna pateadora (se eleva y extiende)
        stand_x = cx - facing * stance_w * 0.35
        stand_knee = [stand_x, hip_y + leg_len * 0.50]
        stand_ank = [stand_x, hip_y + leg_len]

        kick_rest_x = cx + facing * stance_w * 0.35
        kick_ank_x = kick_rest_x + facing * leg_len * 0.95 * kick_ext
        kick_ank_y = (hip_y + leg_len) * (1.0 - kick_ext) + target_y * kick_ext
        kick_knee_x = (cx + kick_ank_x) * 0.5
        kick_knee_y = (hip_y + kick_ank_y) * 0.5 - torso_h * 0.12 * kick_ext

        if frame_right_leg:
            kps[i, KP_LEFT_KNEE, :2] = stand_knee
            kps[i, KP_LEFT_ANKLE, :2] = stand_ank
            kps[i, KP_RIGHT_KNEE, :2] = [kick_knee_x, kick_knee_y]
            kps[i, KP_RIGHT_ANKLE, :2] = [kick_ank_x, kick_ank_y]
        else:
            kps[i, KP_RIGHT_KNEE, :2] = stand_knee
            kps[i, KP_RIGHT_ANKLE, :2] = stand_ank
            kps[i, KP_LEFT_KNEE, :2] = [kick_knee_x, kick_knee_y]
            kps[i, KP_LEFT_ANKLE, :2] = [kick_ank_x, kick_ank_y]

    # Ruido realista de inferencia YOLO-pose + simulaciones ocasionales de oclusión de cruce simultáneo
    kps[:, :, :2] += rng.normal(0.0, 2.2, size=(n_frames, 17, 2)).astype(np.float32)
    if rng.random() < 0.25 and n_frames >= 10:
        t_occ = int(rng.integers(2, n_frames - 3))
        kps[t_occ : t_occ + 2, KP_LEFT_SHOULDER, 2] = 0.08
    return kps


def load_real_dataset(
    dataset_dir: Path,
    labels_path: Optional[Path],
    rng: np.random.Generator,
    aug_factor: int = 4,
) -> Tuple[List[np.ndarray], List[int], int, int]:
    """
    Carga clips reales (.npz) para aprendizaje supervisado y semi-supervisado en la nube:
    - Etiquetas humanas (labels.json): peso 3x (más copias con Data Augmentation) para que tus
      correcciones en el Dashboard dominen el aprendizaje.
    - Clips auto-verificados de alta confianza (auto_verified=True en el .npz): peso 1x.
    Retorna (xs, ys, human_count, auto_count).
    """
    xs: List[np.ndarray] = []
    ys: List[int] = []
    human_count = 0
    auto_count = 0
    if not dataset_dir.is_dir():
        return xs, ys, 0, 0

    label_overrides: Dict[str, str] = {}
    if labels_path and labels_path.is_file():
        label_overrides = json.loads(labels_path.read_text(encoding="utf-8"))

    for npz_file in sorted(dataset_dir.glob("*.npz")):
        try:
            data = np.load(str(npz_file), allow_pickle=False)
            kps = data["keypoints"]
            clip_id = npz_file.stem
            is_human = clip_id in label_overrides
            is_auto_verified = bool(data["auto_verified"]) if "auto_verified" in data else False
            if is_human:
                raw_label = str(label_overrides[clip_id]).strip().upper()
                if raw_label == "SKIP":
                    continue
            elif is_auto_verified:
                raw_label = str(data["label"]).strip().upper() if "label" in data else ""
            else:
                continue

            if raw_label not in CLASS_TO_IDX:
                continue
            cls_idx = CLASS_TO_IDX[raw_label]
            # Tus correcciones humanas pesan 3x más; las clases escasas reciben augmentation extra para equilibrar
            is_rare_class = raw_label in ("SPIN_BODY", "SPIN_HEAD", "COMBO", "PUNCH")
            base_reps = max(2, aug_factor * 2) if is_human else max(1, aug_factor // 2)
            reps = base_reps + (3 if is_rare_class else 0)
            if is_human:
                human_count += 1
            else:
                auto_count += 1

            xs.append(extract_sequence_features(kps, SEQ_LEN))
            ys.append(cls_idx)
            for _ in range(reps):
                xs.append(extract_sequence_features(augment_keypoints_sequence(kps, rng), SEQ_LEN))
                ys.append(cls_idx)
        except Exception as exc:
            print(f"[WARN] Clip ignorado {npz_file.name}: {exc}")
    return xs, ys, human_count, auto_count


def train(
    out_path: Path,
    dataset_dir: Optional[Path] = None,
    labels_path: Optional[Path] = None,
    synthetic_per_class: int = 480,
    epochs: int = 28,
    batch_size: int = 48,
    lr: float = 1.5e-3,
    seed: int = 42,
) -> float:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    xs: List[np.ndarray] = []
    ys: List[int] = []

    n_human_loaded = 0
    n_auto_loaded = 0
    if dataset_dir is not None:
        real_x, real_y, n_human_loaded, n_auto_loaded = load_real_dataset(dataset_dir, labels_path, rng, aug_factor=5)
        print(
            f"[DATA] Clips reales cargados (con augmentation): {len(real_x)} "
            f"(humanos={n_human_loaded}, auto_verificados={n_auto_loaded})",
            flush=True,
        )
        xs.extend(real_x)
        ys.extend(real_y)

    if synthetic_per_class > 0:
        for cls_name, cls_idx in CLASS_TO_IDX.items():
            for _ in range(synthetic_per_class):
                seq = _synthesize_single_sequence(cls_name, rng)
                xs.append(extract_sequence_features(seq, SEQ_LEN))
                ys.append(cls_idx)

    X = np.stack(xs, axis=0).astype(np.float32)
    y = np.asarray(ys, dtype=np.int64)
    perm = rng.permutation(len(X))
    X, y = X[perm], y[perm]

    split = int(len(X) * 0.85)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TkdTemporalNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    # Pesos balanceados por clase (suavizados entre 0.5x y 3.5x) para evitar sesgo hacia clases mayoritarias
    num_classes = len(ACTION_CLASSES)
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    safe_counts = np.maximum(counts, 1.0)
    raw_weights = float(len(y_train)) / (num_classes * safe_counts)
    raw_weights = np.clip(raw_weights, 0.5, 3.5)
    raw_weights = raw_weights / float(raw_weights.mean())
    class_weights_t = torch.tensor(raw_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.05)

    best_acc = 0.0
    best_state = None
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        with torch.inference_mode():
            preds = model(X_val_t).argmax(dim=1)
            val_acc = float((preds == y_val_t).float().mean().item())
        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch in (1, 6, 12, epochs):
            print(
                f"Epoch {epoch:02d}/{epochs} | loss={total_loss / len(X_train):.4f} | val_acc={val_acc * 100:.1f}%",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "classes": list(ACTION_CLASSES),
            "seq_len": SEQ_LEN,
            "val_acc": best_acc,
            "human_clips": n_human_loaded,
            "auto_clips": n_auto_loaded,
        },
        str(out_path),
    )
    print(f"[OK] Modelo guardado en {out_path} ({out_path.stat().st_size / 1024:.1f} KB, val_acc={best_acc * 100:.1f}%)")

    # Exportar automáticamente a ONNX si el paquete 'onnx' está disponible
    try:
        model.load_state_dict(best_state)
        model.cpu().eval()
        onnx_path = out_path.with_suffix(".onnx")
        dummy = torch.zeros((1, SEQ_LEN, X.shape[-1]), dtype=torch.float32)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_path),
            input_names=["pose_seq"],
            output_names=["logits"],
            opset_version=17,
        )
        print(f"[OK] Exportado a ONNX: {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    except Exception:
        print("[INFO] Paquete 'onnx' no instalado localmente; se usará .pt (PyTorch CPU <1ms).")

    return best_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrenar TkdTemporalNet (1D-CNN + BiGRU).")
    parser.add_argument("--dataset", type=str, default="", help="Carpeta con clips .npz reales.")
    parser.add_argument("--labels", type=str, default="", help="Archivo labels.json de etiquetas revisadas.")
    parser.add_argument("--out", type=str, default=str(DEFAULT_MODEL_PATH), help="Ruta de salida .pt.")
    parser.add_argument("--synthetic", type=int, default=480, help="Muestras sintéticas por clase.")
    parser.add_argument("--epochs", type=int, default=28, help="Épocas de entrenamiento.")
    parser.add_argument("--min-val-acc", type=float, default=0.0, help="Umbral mínimo de val_acc (0-100) para aceptar.")
    args = parser.parse_args()

    best_acc = train(
        out_path=Path(args.out),
        dataset_dir=Path(args.dataset) if args.dataset else None,
        labels_path=Path(args.labels) if args.labels else None,
        synthetic_per_class=args.synthetic,
        epochs=args.epochs,
    )
    if args.min_val_acc > 0 and (best_acc * 100.0) < args.min_val_acc:
        raise SystemExit(
            f"[ERROR] val_acc={best_acc * 100:.1f}% por debajo del umbral mínimo {args.min_val_acc:.1f}%."
        )


if __name__ == "__main__":
    main()
