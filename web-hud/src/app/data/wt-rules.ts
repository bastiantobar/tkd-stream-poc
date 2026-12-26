import { EventoTecnica } from '../models/evento-tecnica.model';

export type TechniqueVisualType =
  | 'BODY_KICK'
  | 'HEAD_KICK'
  | 'SPIN_BODY'
  | 'SPIN_HEAD'
  | 'PUNCH'
  | 'GAMJEOM'
  | 'COMBO';

export interface TechniqueRuleMeta {
  visualType: TechniqueVisualType;
  koreanName: string;
  article: string;
  zoneLabel: string;
  shortRule: string;
}

export interface WtScoringRuleItem {
  points: string;
  name: string;
  korean: string;
  article: string;
  visualType: TechniqueVisualType;
  description: string;
}

export const WT_RULEBOOK_TITLE = 'Reglamento Oficial World Taekwondo (WT · Kyorugi Best-of-3)';

export const WT_SCORING_TABLE: WtScoringRuleItem[] = [
  {
    points: '+1',
    name: 'Puño al peto',
    korean: 'Momtong Jireugi',
    article: 'Art. 12 WT',
    visualType: 'PUNCH',
    description: 'Golpe recto con los nudillos del puño cerrado sobre la zona puntuable del peto.',
  },
  {
    points: '+2',
    name: 'Patada al peto',
    korean: 'Momtong Bandal Chagi',
    article: 'Art. 12 WT',
    visualType: 'BODY_KICK',
    description: 'Patada válida con el pie (bajo el tobillo) que supera el umbral electrónico del peto (PSS).',
  },
  {
    points: '+3',
    name: 'Patada a la cabeza',
    korean: 'Eolgul Dollyo Chagi',
    article: 'Art. 12 WT',
    visualType: 'HEAD_KICK',
    description: 'Contacto válido del pie sobre el casco electrónico sin agarrar ni cometer falta.',
  },
  {
    points: '+4',
    name: 'Patada con giro al peto',
    korean: 'Momtong Dwi Chagi',
    article: 'Art. 12 WT',
    visualType: 'SPIN_BODY',
    description: '+2 pts base al peto + 2 pts de bono técnico por rotación corporal completa.',
  },
  {
    points: '+5 / +6',
    name: 'Patada con giro a la cabeza',
    korean: 'Eolgul Momdollyo Chagi',
    article: 'Art. 12 WT',
    visualType: 'SPIN_HEAD',
    description: 'Patada giratoria válida al casco (+5 pts ciclo París 2024; +6 pts actualización WT 2025–2026).',
  },
  {
    points: '+1 rival',
    name: 'Penalización (Gam-jeom)',
    korean: 'Gam-jeom',
    article: 'Art. 14 WT',
    visualType: 'GAMJEOM',
    description: 'Falta sancionada por el árbitro: suma +1 punto inmediato al oponente. 5 faltas en un round pierden el round.',
  },
];

export const WT_GAMJEOM_ACTS: string[] = [
  'Cruzar la línea límite del área de combate.',
  'Caer al suelo (intencional o tras acción ilegal).',
  'Evitar o retrasar el combate (pasividad).',
  'Agarrar, sujetar o empujar al rival.',
  'Levantar la rodilla para bloquear o impedir una patada.',
  'Atacar bajo la cintura o golpear la cara con la mano.',
  'Golpear después de la orden «Kal-yeo» (alto).',
];

export const WT_MATCH_FORMAT_RULES: Array<{ label: string; detail: string }> = [
  {
    label: 'Sistema al Mejor de 3 Rounds',
    detail: 'Hasta 3 rounds de 2 minutos (1 min de descanso). El marcador vuelve a 0–0 al iniciar cada round; gana quien venza en 2 rounds.',
  },
  {
    label: 'Brecha de Puntos (Point Gap · Art. 15)',
    detail: 'Una diferencia de 12 pts (normativa 2024) o 15 pts (actualización 2025–2026) finaliza y adjudica el round automáticamente.',
  },
  {
    label: 'Límite de Faltas (Art. 14)',
    detail: '5 Gam-jeom en un mismo round causan pérdida inmediata del round; 10 Gam-jeom en el combate suponen descalificación (PUN).',
  },
  {
    label: 'Criterio de Desempate de Round',
    detail: '1° más puntos por giro técnico, 2° técnicas de mayor valor (cabeza > peto > puño), 3° más impactos PSS, 4° superioridad.',
  },
];

export function resolveTechniqueMeta(ev: EventoTecnica): TechniqueRuleMeta {
  const name = (ev.tecnica || '').toLowerCase();
  const pts = ev.puntos || 0;

  if (name.includes('gam-jeom') || name.includes('falta') || name.includes('penal')) {
    return {
      visualType: 'GAMJEOM',
      koreanName: 'Gam-jeom · 감점',
      article: 'Art. 14 WT',
      zoneLabel: 'FALTA',
      shortRule: 'Penalización reglamentaria: +1 pt inmediato al rival (5 faltas pierden el round).',
    };
  }

  if (name.includes('combinación') || name.includes('doble') || name.includes('combo') || name.includes('encadenada') || name.includes('devolución')) {
    return {
      visualType: 'COMBO',
      koreanName: 'Yeonsok Chagi · 연속차기',
      article: 'Art. 12 WT',
      zoneLabel: 'COMBO',
      shortRule: 'Secuencia rápida de impactos válidos registrados consecutivamente en PSS.',
    };
  }

  if (name.includes('giro') && (name.includes('cabeza') || name.includes('casco') || pts >= 5)) {
    return {
      visualType: 'SPIN_HEAD',
      koreanName: 'Eolgul Momdollyo Chagi',
      article: 'Art. 12 WT',
      zoneLabel: 'CASCO · GIRO',
      shortRule: 'Patada giratoria a la cabeza con máximo bono técnico reglamentario.',
    };
  }

  if (name.includes('giro') || pts === 4) {
    return {
      visualType: 'SPIN_BODY',
      koreanName: 'Momtong Dwi Chagi',
      article: 'Art. 12 WT',
      zoneLabel: 'PETO · GIRO',
      shortRule: '+2 pts al peto + 2 pts bono técnico por rotación corporal completa.',
    };
  }

  if (name.includes('cabeza') || name.includes('casco') || pts === 3) {
    return {
      visualType: 'HEAD_KICK',
      koreanName: 'Eolgul Dollyo Chagi',
      article: 'Art. 12 WT',
      zoneLabel: 'CASCO',
      shortRule: 'Patada válida con el pie sobre la zona puntuable del casco electrónico.',
    };
  }

  if (name.includes('puño') || pts === 1) {
    return {
      visualType: 'PUNCH',
      koreanName: 'Momtong Jireugi',
      article: 'Art. 12 WT',
      zoneLabel: 'PUÑO',
      shortRule: 'Golpe recto con puño cerrado al protector de tronco validado por jueces.',
    };
  }

  return {
    visualType: 'BODY_KICK',
    koreanName: 'Momtong Bandal Chagi',
    article: 'Art. 12 WT',
    zoneLabel: 'PETO',
    shortRule: 'Patada directa válida sobre el peto electrónico superando umbral de impacto.',
  };
}
