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

  get gearFill(): string {
    return this.isChung ? '#2563eb' : '#e11d48';
  }

  get gearBright(): string {
    return this.isChung ? '#38bdf8' : '#fb7185';
  }

  get oppFill(): string {
    return this.isChung ? 'rgba(225, 29, 72, 0.35)' : 'rgba(37, 99, 235, 0.35)';
  }

  get oppStroke(): string {
    return this.isChung ? '#fb7185' : '#60a5fa';
  }
}
