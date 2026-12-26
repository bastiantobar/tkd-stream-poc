import { CommonModule } from '@angular/common';
import { Component, Input } from '@angular/core';
import { EventoTecnica } from '../../models/evento-tecnica.model';
import { TechniqueRuleMeta, resolveTechniqueMeta } from '../../data/wt-rules';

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

  get meta(): TechniqueRuleMeta {
    return resolveTechniqueMeta(this.event);
  }

  get isChung(): boolean {
    return this.event.competidor === 'CHUNG';
  }

  get isSimultaneous(): boolean {
    return (this.event.explicacion || '').toLowerCase().includes('simultáneo');
  }

  get isChained(): boolean {
    const t = `${this.event.tecnica || ''} ${this.event.explicacion || ''}`.toLowerCase();
    return (
      t.includes('encadenada') ||
      t.includes('devolución') ||
      t.includes('combinación') ||
      t.includes('doble')
    );
  }

  get contextTag(): string | null {
    if (this.isSimultaneous) return 'SIMULTÁNEO';
    if (this.meta.visualType === 'SPIN_HEAD' || this.meta.visualType === 'SPIN_BODY') {
      return 'GIRO TÉCNICO';
    }
    if (this.isChained) return 'ENCADENADA';
    return null;
  }

  get gearMain(): string {
    return this.isChung ? '#2563eb' : '#e11d48';
  }

  get gearDark(): string {
    return this.isChung ? '#1e3a8a' : '#881337';
  }

  get gearBright(): string {
    return this.isChung ? '#38bdf8' : '#fb7185';
  }

  get oppFill(): string {
    return this.isChung ? 'rgba(244, 63, 94, 0.22)' : 'rgba(56, 189, 248, 0.22)';
  }

  get oppStroke(): string {
    return this.isChung ? '#fb7185' : '#60a5fa';
  }
}
