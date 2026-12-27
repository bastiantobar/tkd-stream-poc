"""
Reglamento Oficial de Competencia World Taekwondo (WT) — Kyorugi (Best-of-3).

Fuente de referencia: World Taekwondo Competition Rules & Interpretation
(ciclo París 2024 y actualizaciones 2025–2026).

Se utiliza en `detector.py` para:
- Validar incrementos legales de puntaje (1..6 pts, incluyendo giro a la cabeza de 5 o 6 pts).
- Clasificar técnicas con explicaciones claras y directas para cualquier espectador.
- Alertar situaciones clave: 4/5 y 5/5 Gam-jeom en el round y brecha de puntos (Point Gap).
"""

from __future__ import annotations

from typing import Dict, List, Optional

WT_RULES_VERSION = "World Taekwondo Competition Rules (Kyorugi · Best-of-3 · 2024–2026)"

# Límites oficiales del reglamento WT
MAX_SINGLE_ACTION_DELTA = 6     # Hasta +6 pts en patada con giro a la cabeza
GAMJEOM_ROUND_LIMIT = 5         # 5 Gam-jeom en un round -> pérdida automática del round
GAMJEOM_MATCH_LIMIT = 10        # 10 Gam-jeom en el combate -> descalificación
POINT_GAP_CLASSIC = 12          # Brecha de 12 pts
POINT_GAP_MODERN = 15           # Brecha de 15 pts

# Técnicas y puntajes oficiales WT (mensajes simples y fáciles de leer)
WT_TECHNIQUES: Dict[str, Dict[str, object]] = {
    "PUNCH": {
        "tecnica": "Puño al peto",
        "korean": "Momtong Jireugi",
        "puntos": 1,
        "zone": "PETO",
        "explicacion": "Golpe recto con el puño cerrado sobre la zona del peto (+1 pt).",
    },
    "BANDAL_CHAGUI": {
        "tecnica": "Patada al peto",
        "korean": "Momtong Bandal Chagi",
        "puntos": 2,
        "zone": "PETO",
        "explicacion": "Patada limpia con el pie sobre el protector del torso (+2 pts).",
    },
    "DOLYO_HEAD": {
        "tecnica": "Patada a la cabeza",
        "korean": "Eolgul Dollyo Chagi",
        "puntos": 3,
        "zone": "CASCO",
        "explicacion": "Patada limpia con el pie a la cabeza del rival (+3 pts).",
    },
    "SPIN_BODY": {
        "tecnica": "Patada con giro al peto",
        "korean": "Momtong Dwi Chagi",
        "puntos": 4,
        "zone": "PETO · GIRO",
        "explicacion": "Patada al peto con giro completo del cuerpo (+2 base y +2 extra por giro).",
    },
    "SPIN_HEAD": {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 5,
        "zone": "CASCO · GIRO",
        "explicacion": "Patada giratoria a la cabeza de alta dificultad (+5 pts).",
    },
    "SPIN_HEAD_6": {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 6,
        "zone": "CASCO · GIRO",
        "explicacion": "Patada giratoria a la cabeza con puntaje máximo por giro (+6 pts).",
    },
}

WT_SCORE_DELTA_MAP: Dict[int, Dict[str, object]] = {
    1: {
        "tecnica": "Puño al peto / Gam-jeom",
        "korean": "Momtong Jireugi / Gam-jeom",
        "puntos": 1,
        "explicacion": "Punto por golpe recto de puño al peto o falta del rival (+1 pt).",
    },
    2: {
        "tecnica": "Patada al peto",
        "korean": "Momtong Bandal Chagi",
        "puntos": 2,
        "explicacion": "Patada limpia con el pie sobre el protector del torso (+2 pts).",
    },
    3: {
        "tecnica": "Patada a la cabeza",
        "korean": "Eolgul Dollyo Chagi",
        "puntos": 3,
        "explicacion": "Patada limpia que conecta en el casco del rival (+3 pts).",
    },
    4: {
        "tecnica": "Patada con giro al peto",
        "korean": "Momtong Dwi Chagi",
        "puntos": 4,
        "explicacion": "Patada al peto con giro completo del cuerpo (+4 pts).",
    },
    5: {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 5,
        "explicacion": "Patada giratoria limpia a la cabeza (+5 pts).",
    },
    6: {
        "tecnica": "Patada con giro a la cabeza",
        "korean": "Eolgul Momdollyo Chagi",
        "puntos": 6,
        "explicacion": "Patada giratoria a la cabeza con bono máximo (+6 pts).",
    },
}

# Principales actos prohibidos sancionados con Gam-jeom (+1 pt al rival)
WT_PROHIBITED_ACTS: List[str] = [
    "Salir de la línea límite del área de combate.",
    "Caer al suelo de forma intencional o tras una acción ilegal.",
    "Evitar el combate o retroceder de forma pasiva.",
    "Agarrar, sujetar o empujar al rival.",
    "Levantar la rodilla para bloquear una patada.",
    "Golpear bajo la cintura o golpear la cara con la mano.",
    "Atacar después de que el árbitro detuvo el combate.",
]


def build_point_gap_note(
    competitor: str,
    new_total: int,
    opponent_total: int,
) -> str:
    """Genera nota breve si se alcanza la brecha de puntos (Point Gap)."""
    gap = int(new_total) - int(opponent_total)
    if gap >= POINT_GAP_MODERN:
        return f" ¡Ventaja de {gap} pts: {competitor} gana el round por diferencia de puntos!"
    if gap >= POINT_GAP_CLASSIC:
        return f" ¡Ventaja de +{gap} pts: muy cerca de cerrar el round por diferencia de puntos!"
    return ""


def build_gamjeom_alert(
    competitor: str,
    opponent: str,
    gj_total: Optional[int],
) -> str:
    """Genera alerta clara según faltas acumuladas en el round."""
    if gj_total is None or gj_total <= 0:
        return ""
    if gj_total >= GAMJEOM_ROUND_LIMIT:
        return (
            f" ¡5ª falta ({opponent} {gj_total}/5): pérdida automática del round "
            f"para {opponent} — gana {competitor}!"
        )
    if gj_total == GAMJEOM_ROUND_LIMIT - 1:
        return (
            f" ¡Alerta: {opponent} suma 4/5 faltas, una más y pierde el round!"
        )
    return f" ({opponent} suma {gj_total}/5 faltas en el round)."
