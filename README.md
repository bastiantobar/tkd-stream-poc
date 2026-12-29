# tkd-stream-poc 🥋

Plataforma interactiva de transmisión deportiva para **Taekwondo WT (Kyorugi · Best-of-3)** que analiza combates de YouTube (VOD / Live) con visión artificial + redes neuronales ligeras en CPU, aplica las reglas oficiales de puntaje (`+4` giro al peto, `+6` giro a la cabeza, faltas unificadas) y proyecta un **HUD broadcast a pantalla completa** con marcador olímpico y aprendizaje automático continuo.

---

## Estado Actual

| Capa | Servicio / Tecnología | Estado | Acceso / Notas |
| :--- | :--- | :--- | :--- |
| **Frontend HUD** | **Vercel** · Angular 18 (`web-hud/`) | **Operativo** | [tkd-stream-poc.vercel.app](https://tkd-stream-poc.vercel.app) · [`#dashboard`](https://tkd-stream-poc.vercel.app/#dashboard) |
| **Event Broker** | **Render** · Spring Boot 3.3.5 WebFlux (`event-broker/`) | **Operativo** | SSE en vivo, caché VOD con TTL/LRU y `ETag`/`304` |
| **Vision Worker** | **Local** · Python 3.11 + `YOLOv8n-Pose` + `ScoreDigitCNN` + `TkdTemporalNet` | **Operativo** | Analiza YouTube, auto-etiqueta, sube clips y recarga el modelo IA desde Supabase |
| **Dataset + IA** | **Supabase** (`sa-east-1`) + **GitHub Actions** (`train-action-net`) | **Operativo** | Auto-minado de torneos, filtro anti-IVR, entrenamiento balanceado semanal/manual con *quality gate* |
| **Worker `.mp4`** | **Modal** (`vision-worker/modal_worker.py`) | **Opcional** | Solo necesario para subir `.mp4` directos a la nube; no afecta YouTube ni el entrenamiento |

---

## Estructura del Repositorio

```text
tkd-stream-poc/
├── .github/workflows/   # CI por módulo + entrenamiento automático IA
├── docs/                # Documentación detallada (arquitectura, dataset/IA, despliegue)
├── event-broker/        # Backend reactivo Spring Boot (Render)
├── scripts/             # Lanzadores 1-clic (macOS .command / Windows .bat)
├── vision-worker/       # Motor IA, visión artificial, minero y sync Supabase
├── web-hud/             # Frontend Angular Cinema HUD + #dashboard (Vercel)
├── .gitignore
└── README.md
```

---

## Inicio Rápido (Comandos del Día a Día)

| Qué quieres hacer | Comando (desde la raíz del repo) |
| :--- | :--- |
| **Analizar combates de YouTube en vivo** | `./scripts/iniciar_youtube_worker.command` *(añade `--cookies-browser chrome` si YouTube pide sesión)* |
| **Minar solo clases bajas (giros `+4/+6`, combos, puños)** | `./scripts/minar_clases_raras.command --cookies-browser chrome` |
| **Minar transmisiones largas nuevas (auto-discover)** | `./scripts/minar_dataset.command --cookies-browser chrome` |
| **Desplegar cambios (tests + push + CI + Vercel/Render)** | `./scripts/desplegar_todo.command "Mensaje del cambio"` |
| **Etiquetado visual manual (opcional, con autoguardado)** | `./scripts/etiquetar_dataset.command` |

---

## Documentación

- **[Arquitectura y Componentes](docs/arquitectura.md)** — Diagrama de capas, dependencias, endpoints del Event Broker, redes neuronales y reglas de puntaje.
- **[Dataset, Minado y Entrenamiento IA](docs/dataset-y-ia.md)** — Todos los comandos para minar transmisiones, cazar clases raras, usar cookies, sincronizar Supabase y entrenar en GitHub Actions o local.
- **[Despliegue y Desarrollo Local](docs/despliegue.md)** — Configuración de Vercel, Render, Supabase, Modal opcional, variables de entorno y ejecución de pruebas.
