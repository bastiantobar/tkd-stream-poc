import { CommonModule } from '@angular/common';
import { Component, Input } from '@angular/core';
import { EventoTecnica } from '../../models/evento-tecnica.model';
import {
  TechniqueRuleMeta,
  normalizeTechniqueTitle,
  resolveTechniqueMeta,
  simplifyExplanation,
} from '../../data/wt-rules';

@Component({
  selector: 'app-technique-avatar',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './technique-avatar.component.html',
  styleUrl: './technique-avatar.component.css',
})
export class TechniqueAvatarComponent {
  @Input({ required: true }) event!: EventoTecnica;
  @Input() fading = false;
  @Input() formattedTime = '';
  @Input() durationMs = 5200;
  @Input() queuedCount = 0;

  get meta(): TechniqueRuleMeta {
    return resolveTechniqueMeta(this.event);
  }

  get displayTitle(): string {
    return normalizeTechniqueTitle(this.event);
  }

  get readableDescription(): string {
    return simplifyExplanation(this.event.explicacion, this.meta.shortRule);
  }

  get isChung(): boolean {
    return this.event.competidor === 'CHUNG';
  }

  get isSimultaneous(): boolean {
    const text = `${this.event.tecnica || ''} ${this.event.explicacion || ''}`.toLowerCase();
    return text.includes('simultáneo') || text.includes('simultaneo');
  }

  get attackerAccent(): string {
    return this.isChung ? '#3b82f6' : '#ef4444';
  }

  get defenderAccent(): string {
    return this.isChung ? '#ef4444' : '#3b82f6';
  }
}
