"""
Reglamento Oficial de Competencia World Taekwondo (WT) — Kyorugi (Best-of-3).

Fuente de referencia: World Taekwondo Competition Rules & Interpretation
(ciclo París 2024 y actualizaciones 2025–2026: Art. 11, Art. 12, Art. 14 y Art. 15).

Se utiliza en `detector.py` para:
- Validar incrementos legales de puntaje (1..6 pts, incluyendo giro a la cabeza de 5 o 6 pts).
- Clasificar técnicas con terminología oficial WT (coreano + español) y artículo aplicable.
- Alertar situaciones reglamentarias críticas: 4/5 y 5/5 Gam-jeom en el round (Art. 14) y
  brecha de puntos / Point Gap PTG de 12–15 pts (Art. 15).
"""

from __future__ import annotations

from typing import Dict, List, Optional

WT_RULES_VERSION = "World Taekwondo Competition Rules (Kyorugi · Best-of-3 · 2024–2026)"

# Límites oficiales del reglamento WT
MAX_SINGLE_ACTION_DELTA = 6     # Hasta +6 pts en patada con giro a la cabeza (actualización WT 2025-2026)
GAMJEOM_ROUND_LIMIT = 5         # Art. 14: 5 Gam-jeom en un round -> pérdida automática del round
GAMJEOM_MATCH_LIMIT = 10        # Art. 14: 10 Gam-jeom en el combate -> descalificación (PUN)
POINT_GAP_CLASSIC = 12          # Art. 15: brecha de 12 pts (ciclo París 2024)
POINT_GAP_MODERN = 15           # Art. 15: brecha de 15 pts (actualización 2025–2026)

# Art. 11 & Art. 12 — Técnicas y puntajes oficiales WT
WT_TECHNIQUES: Dict[str, Dict[str, object]] = {
    "PUNCH": {
        "tecnica": "Puño al peto",
        "korean": "Momtong Jireugi",
        "puntos": 1,
        "article": "Art. 12 WT",
        "zone": "PETO",
        "explicacion": (
            "Puño recto al peto — Momtong Jireugi (+1 pt, Art. 12 WT). "
            "Golpe válido con los nudillos cerrados sobre la zona puntuable del protector electrónico."
        ),
    },
    "BANDAL_CHAGUI": {
        "tecnica": "Patada al peto",
        "korean": "Momtong Bandal Chagi",
        "puntos": 2,
        "article": "Art. 12 WT",
        "zone": "PETO",
        "explicacion": (
            "Patada directa al peto — Bandal Chagi (+2 pts, Art. 12 WT). "
            "Impacto válido con el pie por debajo del tobillo superando el umbral del peto electrónico (PSS)."
        ),
    },
    "DOLYO_HEAD": {
        "tecnica": "Patada a la cabeza",
        "korean": "Eolgul Dollyo Chagi",
        "puntos": 3,
        "article": "Art. 12 WT",
        "zone": "CASCO",
        "explicacion": (
            "Patada válida al casco — Eolgul Dollyo / Naeryo Chagi (+3 pts, Art. 12 WT). "
            "Contacto limpio con el pie en la zona puntuable de la cabeza sin agarrar."
        ),
    },
    "SPIN_BODY": {
        "tecnica": "Patada con giro al peto",
        "korean": "Momtong Dwi Chagi",
        "puntos": 4,
        "article": "Art. 12 WT",
        "zone": "PETO · GIRO",
        "explicacion": (
            "Patada con giro al peto — Dwi / Momdollyo Chagi (+4 pts, Art. 12 WT). "
            "Suma +2 pts base al peto +2 pts de bono técnico por giro corporal completo."
        ),
    },
    "SPIN_HEAD": {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 5,
        "article": "Art. 12 WT",
        "zone": "CASCO · GIRO",
        "explicacion": (
            "Patada con giro al casco — Momdollyo / Dwi Huryeo Chagi (+5 pts, Art. 12 WT). "
            "Patada giratoria de máxima dificultad técnica sobre la zona puntuable de la cabeza."
        ),
    },
    "SPIN_HEAD_6": {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 6,
        "article": "Art. 12 WT",
        "zone": "CASCO · GIRO",
        "explicacion": (
            "Patada con giro al casco — Momdollyo / Dwi Huryeo Chagi (+6 pts, Art. 12 WT 2025-26). "
            "Bono técnico ampliado por impacto giratorio válido en la cabeza."
        ),
    },
}

WT_SCORE_DELTA_MAP: Dict[int, Dict[str, object]] = {
    1: {
        "tecnica": "Puño al peto / Gam-jeom",
        "korean": "Momtong Jireugi / Gam-jeom",
        "puntos": 1,
        "article": "Art. 12 / 14 WT",
        "explicacion": (
            "Punto oficial confirmado (+1 pt, Art. 12/14 WT): golpe recto de puño al peto "
            "(Momtong Jireugi) o penalización Gam-jeom otorgada por falta del rival."
        ),
    },
    2: {
        "tecnica": "Patada al peto",
        "korean": "Momtong Bandal Chagi",
        "puntos": 2,
        "article": "Art. 12 WT",
        "explicacion": (
            "Patada válida al peto — Bandal Chagi (+2 pts, Art. 12 WT) "
            "confirmada por el marcador oficial del sistema electrónico (PSS)."
        ),
    },
    3: {
        "tecnica": "Patada a la cabeza",
        "korean": "Eolgul Dollyo Chagi",
        "puntos": 3,
        "article": "Art. 12 WT",
        "explicacion": (
            "Patada válida al casco — Eolgul Dollyo Chagi (+3 pts, Art. 12 WT) "
            "confirmada por el marcador oficial del sistema electrónico (PSS)."
        ),
    },
    4: {
        "tecnica": "Patada con giro al peto",
        "korean": "Momtong Dwi Chagi",
        "puntos": 4,
        "article": "Art. 12 WT",
        "explicacion": (
            "Patada con giro al peto — Dwi Chagi (+4 pts: +2 peto +2 bono técnico, Art. 12 WT) "
            "confirmada por el marcador oficial."
        ),
    },
    5: {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 5,
        "article": "Art. 12 WT",
        "explicacion": (
            "Patada con giro a la cabeza — Momdollyo Chagi (+5 pts, Art. 12 WT) "
            "confirmada por el marcador oficial."
        ),
    },
    6: {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 6,
        "article": "Art. 12 WT",
        "explicacion": (
            "Patada con giro a la cabeza — Momdollyo Chagi (+6 pts, Art. 12 WT 2025-26) "
            "confirmada por el marcador oficial."
        ),
    },
}

# Art. 14 WT — Principales actos prohibidos sancionados con Gam-jeom (+1 pt al rival)
WT_PROHIBITED_ACTS: List[str] = [
    "Cruzar la línea límite del área de combate (salir del tapiz).",
    "Caer al suelo (intencional o al perder el equilibrio tras técnica ilegal).",
    "Evitar o retrasar el combate (pasividad o retroceso continuo).",
    "Agarrar, sujetar o empujar al oponente.",
    "Levantar la rodilla para bloquear o impedir el ataque del rival.",
    "Atacar por debajo de la cintura o golpear la cara con la mano.",
    "Atacar después de la orden de parada (Kal-yeo) o al oponente caído.",
]


def build_point_gap_note(
    competitor: str,
    new_total: int,
    opponent_total: int,
) -> str:
    """Genera nota reglamentaria Art. 15 WT si se alcanza o acerca la brecha de puntos (PTG)."""
    gap = int(new_total) - int(opponent_total)
    if gap >= POINT_GAP_MODERN:
        return (
            f" ¡Brecha de {gap} pts (PTG Art. 15 WT): round adjudicado a {competitor} "
            "por diferencia de puntos!"
        )
    if gap >= POINT_GAP_CLASSIC:
        return (
            f" ¡Ventaja de +{gap} pts (zona Point Gap Art. 15 WT: fin de round por diferencia "
            "de 12/15 pts según normativa del torneo)!"
        )
    return ""


def build_gamjeom_alert(
    competitor: str,
    opponent: str,
    gj_total: Optional[int],
) -> str:
    """Genera alerta reglamentaria Art. 14 WT según faltas acumuladas en el round."""
    if gj_total is None or gj_total <= 0:
        return ""
    if gj_total >= GAMJEOM_ROUND_LIMIT:
        return (
            f" ¡5ª falta ({opponent} {gj_total}/5, Art. 14 WT): pérdida automática del round "
            f"para {opponent} — round ganado por {competitor}!"
        )
    if gj_total == GAMJEOM_ROUND_LIMIT - 1:
        return (
            f" ¡Alerta Art. 14 WT: {opponent} suma 4/5 Gam-jeom, una falta más "
            "y pierde el round automáticamente!"
        )
    return f" ({opponent} acumula {gj_total}/5 Gam-jeom en el round · Art. 14 WT)."
