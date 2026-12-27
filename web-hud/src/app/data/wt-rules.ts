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
  categoryLabel: string;
  zoneLabel: string;
  shortRule: string;
}

export interface WtScoringRuleItem {
  points: string;
  name: string;
  category: string;
  visualType: TechniqueVisualType;
  description: string;
}

export const WT_RULEBOOK_TITLE = 'Guía Rápida de Puntajes (Mejor de 3 Rounds)';

export const WT_SCORING_TABLE: WtScoringRuleItem[] = [
  {
    points: '+1',
    name: 'Puño al peto',
    category: 'Golpe de puño',
    visualType: 'PUNCH',
    description: 'Golpe directo con el puño cerrado sobre la zona del peto.',
  },
  {
    points: '+2',
    name: 'Patada al peto',
    category: 'Impacto al peto',
    visualType: 'BODY_KICK',
    description: 'Patada limpia con el pie sobre el protector del torso.',
  },
  {
    points: '+3',
    name: 'Patada a la cabeza',
    category: 'Impacto a la cabeza',
    visualType: 'HEAD_KICK',
    description: 'Patada limpia que conecta en el casco del rival sin agarrar.',
  },
  {
    points: '+4',
    name: 'Patada con giro al peto',
    category: 'Giro al peto',
    visualType: 'SPIN_BODY',
    description: 'Patada al peto con giro completo del cuerpo (+2 base y +2 extra por giro).',
  },
  {
    points: '+6',
    name: 'Patada con giro a la cabeza',
    category: 'Giro a la cabeza',
    visualType: 'SPIN_HEAD',
    description: 'Patada giratoria a la cabeza (+3 base y +3 extra por giro): el mayor puntaje.',
  },
  {
    points: '+1 rival',
    name: 'Falta',
    category: 'Penalización',
    visualType: 'GAMJEOM',
    description: 'Falta sancionada por el árbitro que suma +1 punto al rival. Con 5 faltas se pierde el round.',
  },
];

export const WT_GAMJEOM_ACTS: string[] = [
  'Salir de la línea límite del área de combate.',
  'Caer al suelo de forma intencional o tras una acción ilegal.',
  'Evitar el combate o retroceder de forma pasiva.',
  'Agarrar, sujetar o empujar al rival.',
  'Levantar la rodilla para bloquear una patada.',
  'Golpear bajo la cintura o golpear la cara con la mano.',
  'Atacar después de que el árbitro detuvo el combate.',
];

export const WT_MATCH_FORMAT_RULES: Array<{ label: string; detail: string }> = [
  {
    label: 'Al mejor de 3 rounds',
    detail: 'Se disputan hasta 3 rounds de 2 minutos. El marcador vuelve a 0–0 en cada round y gana quien venza en 2.',
  },
  {
    label: 'Diferencia de puntos',
    detail: 'Una ventaja de 12 puntos (o 15 en torneos recientes) termina y gana el round automáticamente.',
  },
  {
    label: 'Límite de faltas',
    detail: 'Acumular 5 faltas en un round hace perder ese round; 10 faltas en el combate significan descalificación.',
  },
  {
    label: 'Cómo se define un empate',
    detail: 'Gana quien hizo más puntos con giro, luego técnicas de mayor valor (cabeza > peto > puño) y finalmente más impactos.',
  },
];

/**
 * Limpia textos heredados o demasiado técnicos (números de artículo, etiquetas repetitivas de marcador)
 * para mostrar siempre explicaciones breves y fáciles de leer en pantalla.
 */
export function simplifyExplanation(raw: string | null | undefined, fallback: string): string {
  if (!raw || !raw.trim()) {
    return fallback;
  }
  let text = raw.trim();
  text = text
    .replace(/\s*[,·\-–—]?\s*(?:PTG\s+)?Art\.?\s*\d+(?:\s*\/\s*\d+)?(?:\s*WT)?(?:\s*2025[\-–]26)?/gi, '')
    .replace(/\(\s*\)/g, '')
    .replace(/\s*\(marcador(?:\s+oficial)?:\s*\d+\)/gi, '')
    .replace(/\s*confirmad[oa]\s+en\s+el\s+impacto\s+y\s+marcador\s+oficial/gi, '')
    .replace(/\s*confirmad[oa]\s+por\s+el\s+marcador\s+oficial(?:\s+del\s+sistema\s+electrónico\s*\(PSS\))?/gi, '')
    .replace(/\s*confirmad[oa]\s+en\s+video\s+y\s+marcador\s+oficial/gi, '')
    .replace(/\s*confirmad[oa]\s+por\s+red\s+neuronal\s+y\s+rotación\s+de\s+torso/gi, ' con giro de torso')
    .replace(/\s*confirmad[oa]\s+por\s+la\s+red\s+IA/gi, '')
    .replace(/\bGam-jeom\b/gi, 'falta')
    .replace(/\s{2,}/g, ' ')
    .replace(/\s+([.,;:])/g, '$1')
    .replace(/\(\s*([.,;:])/g, '(')
    .replace(/([.,])\s*\./g, '.')
    .trim();

  if (!text) {
    return fallback;
  }
  if (!/[.!?]$/.test(text)) {
    text += '.';
  }
  return text;
}

/**
 * Normaliza el título visible a un tipo simple y directo (sin nombres específicos/coreanos ni subtipos de falta).
 */
export function normalizeTechniqueTitle(ev: EventoTecnica): string {
  const name = (ev.tecnica || '').toLowerCase();
  const hasPlusFault = name.includes('+') && (name.includes('falta') || name.includes('gam-jeom'));
  const meta = resolveTechniqueMeta(ev);
  if (hasPlusFault) {
    switch (meta.visualType) {
      case 'BODY_KICK':
        return 'Patada al peto + falta';
      case 'HEAD_KICK':
        return 'Patada a la cabeza + falta';
      case 'SPIN_BODY':
      case 'SPIN_HEAD':
        return 'Patada con giro + falta';
      default:
        return 'Falta';
    }
  }
  switch (meta.visualType) {
    case 'GAMJEOM':
      return 'Falta';
    case 'PUNCH':
      return 'Puño al peto';
    case 'BODY_KICK':
      return 'Patada al peto';
    case 'HEAD_KICK':
      return 'Patada a la cabeza';
    case 'SPIN_BODY':
      return 'Patada con giro al peto';
    case 'SPIN_HEAD':
      return 'Patada con giro a la cabeza';
    case 'COMBO':
    default:
      return 'Combinación';
  }
}

export function resolveTechniqueMeta(ev: EventoTecnica): TechniqueRuleMeta {
  const name = (ev.tecnica || '').toLowerCase();
  const hasPlusFault =
    name.includes('+') && (name.includes('falta') || name.includes('gam-jeom'));
  const pts = hasPlusFault ? Math.max(1, (ev.puntos || 0) - 1) : (ev.puntos || 0);
  const isPureFault =
    (name.includes('gam-jeom') || name.includes('falta') || name.includes('penal')) &&
    !name.includes('+');

  if (isPureFault) {
    return {
      visualType: 'GAMJEOM',
      categoryLabel: 'Penalización',
      zoneLabel: 'FALTA',
      shortRule: 'Falta sancionada por el árbitro: suma +1 punto al rival (5 faltas pierden el round).',
    };
  }

  if (
    name.includes('combinación') ||
    name.includes('doble') ||
    name.includes('combo') ||
    name.includes('encadenada') ||
    name.includes('devolución')
  ) {
    return {
      visualType: 'COMBO',
      categoryLabel: 'Ataque combinado',
      zoneLabel: 'COMBO',
      shortRule: 'Secuencia rápida de impactos válidos conectados uno tras otro.',
    };
  }

  if (name.includes('giro') && (name.includes('cabeza') || name.includes('casco') || pts >= 6)) {
    return {
      visualType: 'SPIN_HEAD',
      categoryLabel: 'Giro a la cabeza',
      zoneLabel: 'CASCO · GIRO',
      shortRule: 'Patada giratoria a la cabeza (+3 base y +3 extra por giro = +6 pts).',
    };
  }

  if (pts === 5 && !name.includes('giro')) {
    return {
      visualType: 'COMBO',
      categoryLabel: 'Ataque combinado',
      zoneLabel: 'COMBO',
      shortRule: 'Combinación de patada al peto (+2) y patada a la cabeza (+3).',
    };
  }

  if (name.includes('giro') || pts === 4) {
    return {
      visualType: 'SPIN_BODY',
      categoryLabel: 'Giro al peto',
      zoneLabel: 'PETO · GIRO',
      shortRule: 'Patada al peto con giro completo (+2 base y +2 extra por giro).',
    };
  }

  if (name.includes('cabeza') || name.includes('casco') || pts === 3) {
    return {
      visualType: 'HEAD_KICK',
      categoryLabel: 'Impacto a la cabeza',
      zoneLabel: 'CASCO',
      shortRule: 'Patada limpia con el pie a la cabeza del rival.',
    };
  }

  if (name.includes('puño') || pts === 1) {
    return {
      visualType: 'PUNCH',
      categoryLabel: 'Golpe de puño',
      zoneLabel: 'PUÑO',
      shortRule: 'Golpe directo con el puño cerrado sobre el peto.',
    };
  }

  return {
    visualType: 'BODY_KICK',
    categoryLabel: 'Impacto al peto',
    zoneLabel: 'PETO',
    shortRule: 'Patada limpia con el pie sobre el protector del torso.',
  };
}
