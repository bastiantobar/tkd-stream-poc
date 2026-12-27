-- ============================================================================
-- tkd-stream-poc | Esquema mínimo en Supabase (100% gratis, sin tarjeta)
-- Ya aplicado automáticamente en el proyecto venlpeyvzbvxsjemswzp
-- ============================================================================

-- 1) Tabla de metadatos y etiquetas humanas de clips reales (.npz + .jpg)
create table if not exists public.tkd_clips (
  clip_id text primary key,
  video_id text not null default '',
  competitor text not null default '',
  delta integer not null default 0,
  impact_ts double precision not null default 0,
  auto_label text not null default '',
  auto_verified boolean not null default false,
  has_spin boolean not null default false,
  spin_score double precision not null default 0,
  human_label text check (
    human_label is null
    or human_label in (
      'DIRECT_BODY',
      'DIRECT_HEAD',
      'SPIN_BODY',
      'SPIN_HEAD',
      'COMBO',
      'PUNCH',
      'SKIP'
    )
  ),
  npz_path text not null,
  jpg_path text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

-- Índice parcial para acelerar la descarga de clips etiquetados en GitHub Actions
create index if not exists idx_tkd_clips_labeled_updated
  on public.tkd_clips (updated_at desc)
  where human_label is not null;

create index if not exists idx_tkd_clips_video_id
  on public.tkd_clips (video_id);

-- 2) RLS activado sin políticas públicas: acceso exclusivo vía Secret / Service Role Key en worker y CI
alter table public.tkd_clips enable row level security;

-- 3) Bucket privado para clips .npz (~10 KB), miniaturas .jpg (~12 KB) y modelo .pt (~940 KB)
insert into storage.buckets (id, name, public)
values ('tkd-dataset', 'tkd-dataset', false)
on conflict (id) do nothing;
