package com.tkd.poc.controller;

import com.tkd.poc.model.EventoTecnica;
import com.tkd.poc.model.SesionVideo;
import com.tkd.poc.model.WorkerStatus;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.reactive.function.client.WebClient;
import reactor.core.publisher.Flux;
import reactor.core.publisher.Mono;
import reactor.core.publisher.Sinks;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ConcurrentLinkedDeque;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

@RestController
@RequestMapping("/api/eventos")
public class EventController {

    private static final Logger log = LoggerFactory.getLogger(EventController.class);
    private static final int MAX_CACHED_EVENTS_PER_VIDEO = 500;
    private static final int MAX_CACHED_VIDEOS = 25;
    private static final int MAX_REPLAY_EVENTS = 200;
    private static final int MAX_SYSTEM_LOGS = 150;
    private static final long ACTIVE_ANALYSIS_TTL_MS = 240_000L;
    private static final double ANALYSIS_WINDOW_SECONDS = 890.0;

    private record AnalysisWindow(double startSeconds, long revision, long updatedAtMs, boolean done) {}

    private record StoredSseEvent(long id, ServerSentEvent<Object> sse) {}

    public record SystemLogEntry(
            long id,
            String timestamp,
            String layer,
            String level,
            String message,
            String detail
    ) {}

    public record FeedbackEntry(
            long id,
            String timestamp,
            String videoId,
            Double timestampVideo,
            String competidor,
            String tecnicaOriginal,
            String tecnicaCorregida,
            String actionLabel,
            Integer puntos,
            Integer marcadorChungReal,
            Integer marcadorHongReal,
            boolean triggerRetrain
    ) {}

    // Multicast reactivo no bloqueante: clientes lentos nunca frenan al worker ni al resto de clientes
    private final Sinks.Many<ServerSentEvent<Object>> eventSink =
            Sinks.many().multicast().directBestEffort();
    private final ConcurrentLinkedDeque<StoredSseEvent> replayBuffer = new ConcurrentLinkedDeque<>();
    private final ConcurrentLinkedDeque<SystemLogEntry> systemLogs = new ConcurrentLinkedDeque<>();
    private final ConcurrentLinkedDeque<FeedbackEntry> feedbackEntries = new ConcurrentLinkedDeque<>();
    private final AtomicLong eventIdSeq = new AtomicLong(0);
    private final AtomicLong logIdSeq = new AtomicLong(0);
    private final AtomicLong feedbackIdSeq = new AtomicLong(0);
    private final AtomicLong totalEventsIngested = new AtomicLong(0);
    private final AtomicInteger activeSseClients = new AtomicInteger(0);
    private final long startedAtMs = System.currentTimeMillis();

    private final AtomicInteger testCounter = new AtomicInteger(0);
    private final AtomicReference<SesionVideo> currentSession = new AtomicReference<>();
    private final AtomicLong sessionRevision = new AtomicLong(0);
    private final AtomicReference<WorkerStatus> currentWorkerStatus = new AtomicReference<>(
            new WorkerStatus("IDLE", "Sin análisis activo", "", 0L)
    );
    private final Map<String, CopyOnWriteArrayList<EventoTecnica>> vodCache = new ConcurrentHashMap<>();
    private final Map<String, AnalysisWindow> analysisWindows = new ConcurrentHashMap<>();

    private final WebClient webClient;
    private final String workerWebhookUrl;
    private final String workerWebhookSecret;
    private final String brokerPublicUrl;
    private final String adminApiKey;

    public EventController(
            ObjectProvider<WebClient.Builder> webClientBuilderProvider,
            @Value("${app.worker.webhook-url:}") String workerWebhookUrl,
            @Value("${app.worker.webhook-secret:}") String workerWebhookSecret,
            @Value("${app.broker.public-url:https://tkd-event-broker.onrender.com}") String brokerPublicUrl,
            @Value("${app.admin.api-key:}") String adminApiKey
    ) {
        this.webClient = webClientBuilderProvider.getIfAvailable(WebClient::builder).build();
        this.workerWebhookUrl = workerWebhookUrl != null ? workerWebhookUrl.trim() : "";
        this.workerWebhookSecret = workerWebhookSecret != null ? workerWebhookSecret.trim() : "";
        this.brokerPublicUrl = brokerPublicUrl != null ? brokerPublicUrl.trim().replaceAll("/+$", "") : "";
        this.adminApiKey = adminApiKey != null ? adminApiKey.trim() : "";
    }

    @GetMapping("/health")
    public Mono<ResponseEntity<Map<String, String>>> health() {
        return Mono.just(ResponseEntity.ok(Map.of(
                "status", "UP",
                "engine", "webflux-netty",
                "cloudWorkerConfigured", String.valueOf(!workerWebhookUrl.isEmpty()),
                "activeSseClients", String.valueOf(activeSseClients.get())
        )));
    }

    @GetMapping("/telemetry")
    public Mono<ResponseEntity<Map<String, Object>>> telemetry() {
        Map<String, Integer> cachedCounts = new LinkedHashMap<>();
        vodCache.forEach((vid, list) -> cachedCounts.put(vid, list.size()));

        Map<String, Object> snapshot = new LinkedHashMap<>();
        snapshot.put("status", "UP");
        snapshot.put("engine", "webflux-netty");
        snapshot.put("uptimeSeconds", Math.max(0L, (System.currentTimeMillis() - startedAtMs) / 1000L));
        snapshot.put("cloudWorkerConfigured", !workerWebhookUrl.isEmpty());
        snapshot.put("activeSseClients", activeSseClients.get());
        snapshot.put("replayBufferSize", replayBuffer.size());
        snapshot.put("totalEventsIngested", totalEventsIngested.get());
        snapshot.put("cachedVideos", cachedCounts);
        snapshot.put("feedbackCount", feedbackEntries.size());
        snapshot.put("currentSession", currentSession.get());
        snapshot.put("workerStatus", currentWorkerStatus.get());
        return Mono.just(ResponseEntity.ok(snapshot));
    }

    @GetMapping("/logs")
    public Mono<ResponseEntity<List<SystemLogEntry>>> obtenerLogs() {
        List<SystemLogEntry> latestFirst = new ArrayList<>(systemLogs);
        latestFirst.sort(Comparator.comparingLong(SystemLogEntry::id).reversed());
        return Mono.just(ResponseEntity.ok(latestFirst));
    }

    @PostMapping("/feedback")
    public Mono<ResponseEntity<FeedbackEntry>> registrarFeedback(@RequestBody FeedbackEntry req) {
        if (req == null) {
            return Mono.just(ResponseEntity.badRequest().build());
        }
        long id = feedbackIdSeq.incrementAndGet();
        String vid = req.videoId() != null ? req.videoId().trim()
                : (currentSession.get() != null && currentSession.get().videoId() != null ? currentSession.get().videoId() : "");
        String comp = req.competidor() != null ? req.competidor().trim().toUpperCase() : "CHUNG";
        String orig = req.tecnicaOriginal() != null ? req.tecnicaOriginal().trim() : "";
        String corr = req.tecnicaCorregida() != null ? req.tecnicaCorregida().trim() : "";
        String label = req.actionLabel() != null ? req.actionLabel().trim().toUpperCase() : "";

        FeedbackEntry saved = new FeedbackEntry(
                id,
                Instant.now().toString(),
                vid,
                req.timestampVideo() != null ? req.timestampVideo() : 0.0,
                comp,
                orig,
                corr,
                label,
                req.puntos(),
                req.marcadorChungReal(),
                req.marcadorHongReal(),
                req.triggerRetrain()
        );
        feedbackEntries.addLast(saved);
        while (feedbackEntries.size() > 200) {
            feedbackEntries.pollFirst();
        }

        // Actualizar también el evento en caché VOD para que futuras recargas muestren la corrección
        if (!vid.isEmpty() && !corr.isEmpty() && saved.timestampVideo() != null && saved.timestampVideo() > 0) {
            CopyOnWriteArrayList<EventoTecnica> list = vodCache.get(vid);
            if (list != null) {
                for (int i = 0; i < list.size(); i++) {
                    EventoTecnica ev = list.get(i);
                    if (ev.timestampVideo() != null
                            && Math.abs(ev.timestampVideo() - saved.timestampVideo()) <= 1.2
                            && (ev.competidor() == null || ev.competidor().equalsIgnoreCase(comp))) {
                        int newPts = saved.puntos() != null ? saved.puntos() : (ev.puntos() != null ? ev.puntos() : 0);
                        Integer newC = saved.marcadorChungReal() != null ? saved.marcadorChungReal() : ev.marcadorChung();
                        Integer newH = saved.marcadorHongReal() != null ? saved.marcadorHongReal() : ev.marcadorHong();
                        list.set(i, new EventoTecnica(
                                ev.timestampVideo(),
                                ev.competidor(),
                                corr,
                                newPts,
                                "Corregido manualmente por el usuario (" + corr + ") · usado para entrenar la IA.",
                                newC,
                                newH
                        ));
                        break;
                    }
                }
            }
        }

        String msg = saved.triggerRetrain()
                ? "Reentrenamiento IA solicitado manualmente (#" + id + ")"
                : "Feedback humano #" + id + ": " + comp + " " + (orig.isEmpty() ? "" : orig + " → ")
                + (corr.isEmpty() ? label : corr) + " (t=" + saved.timestampVideo() + "s)";
        recordSystemLog("AI", "OK", msg, "label=" + label + " videoId=" + vid);
        return Mono.just(ResponseEntity.ok(saved));
    }

    @GetMapping("/feedback")
    public Mono<ResponseEntity<List<FeedbackEntry>>> listarFeedback(
            @RequestParam(name = "sinceId", required = false, defaultValue = "0") long sinceId
    ) {
        List<FeedbackEntry> out = new ArrayList<>();
        for (FeedbackEntry entry : feedbackEntries) {
            if (entry.id() > sinceId) {
                out.add(entry);
            }
        }
        if (sinceId <= 0) {
            out.sort(Comparator.comparingLong(FeedbackEntry::id).reversed());
        } else {
            out.sort(Comparator.comparingLong(FeedbackEntry::id));
        }
        return Mono.just(ResponseEntity.ok(out));
    }

    @PostMapping("/sesion")
    public Mono<ResponseEntity<SesionVideo>> actualizarSesion(@RequestBody SesionVideo request) {
        if (request == null || request.url() == null || request.url().isBlank()) {
            return Mono.just(ResponseEntity.badRequest().build());
        }

        double startSec = request.startSeconds() != null && request.startSeconds() >= 0
                ? request.startSeconds()
                : 0.0;
        String videoId = request.videoId() != null ? request.videoId().trim() : "";
        long nowMs = System.currentTimeMillis();

        List<EventoTecnica> cached = videoId.isEmpty()
                ? List.of()
                : vodCache.getOrDefault(videoId, new CopyOnWriteArrayList<>());
        AnalysisWindow existingWindow = videoId.isEmpty() ? null : analysisWindows.get(videoId);
        WorkerStatus activeStatus = currentWorkerStatus.get();

        boolean windowCoversStart = existingWindow != null
                && existingWindow.startSeconds() <= (startSec + 3.0)
                && startSec <= (existingWindow.startSeconds() + ANALYSIS_WINDOW_SECONDS);

        boolean activeWindowCloseToStart = existingWindow != null
                && existingWindow.startSeconds() <= (startSec + 3.0)
                && startSec <= (existingWindow.startSeconds() + 25.0);

        boolean hasEventsPastStart = !cached.isEmpty()
                && cached.stream()
                        .mapToDouble(e -> e.timestampVideo() != null ? e.timestampVideo() : 0.0)
                        .max()
                        .orElse(0.0) >= (startSec + 5.0)
                && (existingWindow == null || existingWindow.startSeconds() <= (startSec + 3.0));

        boolean coveredByCache = hasEventsPastStart
                || (existingWindow != null && existingWindow.done() && windowCoversStart);

        boolean alreadyAnalyzingRange = !workerWebhookUrl.isEmpty()
                && existingWindow != null
                && !existingWindow.done()
                && activeWindowCloseToStart
                && (nowMs - existingWindow.updatedAtMs()) < ACTIVE_ANALYSIS_TTL_MS
                && videoId.equals(activeStatus.videoId())
                && ("STARTING_GPU".equals(activeStatus.status()) || "ANALYZING".equals(activeStatus.status()));

        long rev = (coveredByCache || alreadyAnalyzingRange) && existingWindow != null
                ? existingWindow.revision()
                : sessionRevision.incrementAndGet();

        String profile = (request.scoreboardProfile() != null && !request.scoreboardProfile().isBlank())
                ? request.scoreboardProfile().trim().toUpperCase()
                : "AUTO";

        SesionVideo saved = new SesionVideo(
                request.url().trim(),
                videoId,
                startSec,
                rev,
                profile
        );
        currentSession.set(saved);
        log.info("[TKD SESSION] rev={} | videoId={} | t={}s | cached={} | active={} | url={}",
                saved.revision(), saved.videoId(), saved.startSeconds(), coveredByCache, alreadyAnalyzingRange, saved.url());
        recordSystemLog(
                "BROKER",
                "INFO",
                "Sesión sincronizada rev=" + saved.revision() + " · " + saved.videoId() + " (t=" + Math.round(saved.startSeconds()) + "s)",
                "cached=" + coveredByCache + ", active=" + alreadyAnalyzingRange
        );
        broadcastEvent("sesion", saved, false);

        boolean isYouTubeUrl = saved.url().toLowerCase().contains("youtube.com")
                || saved.url().toLowerCase().contains("youtu.be");

        if (coveredByCache) {
            updateWorkerStatus(new WorkerStatus(
                    "CACHED",
                    "Caché VOD lista (" + cached.size() + " técnicas)",
                    videoId,
                    rev
            ));
        } else if (alreadyAnalyzingRange) {
            log.info("[TKD SESSION] Tramo ya cubierto por análisis en curso (rev={}); sin relanzar Modal.", rev);
        } else if (isYouTubeUrl) {
            updateWorkerStatus(new WorkerStatus(
                    "LOCAL",
                    "YouTube listo · Abre iniciar_youtube_worker.bat en tu PC para analizar sin bloqueos",
                    videoId,
                    rev
            ));
        } else if (!workerWebhookUrl.isEmpty()) {
            if (!videoId.isEmpty()) {
                analysisWindows.put(videoId, new AnalysisWindow(startSec, rev, nowMs, false));
            }
            updateWorkerStatus(new WorkerStatus(
                    "STARTING_GPU",
                    "Iniciando worker IA en Modal...",
                    videoId,
                    rev
            ));
            triggerCloudWorkerReactive(saved);
        } else {
            updateWorkerStatus(new WorkerStatus(
                    "LOCAL",
                    "Esperando worker local...",
                    videoId,
                    rev
            ));
        }

        return Mono.just(ResponseEntity.ok(saved));
    }

    @GetMapping("/sesion")
    public Mono<ResponseEntity<SesionVideo>> obtenerSesion() {
        SesionVideo session = currentSession.get();
        if (session == null) {
            return Mono.just(ResponseEntity.noContent().build());
        }
        return Mono.just(ResponseEntity.ok(session));
    }

    @GetMapping("/cache/{videoId}")
    public Mono<ResponseEntity<List<EventoTecnica>>> obtenerCacheVideo(@PathVariable("videoId") String videoId) {
        if (videoId == null || videoId.isBlank()) {
            return Mono.just(ResponseEntity.ok(List.of()));
        }
        List<EventoTecnica> events = vodCache.get(videoId.trim());
        if (events == null || events.isEmpty()) {
            return Mono.just(ResponseEntity.ok(List.of()));
        }
        List<EventoTecnica> sorted = events.stream()
                .sorted(Comparator.comparingDouble(e -> e.timestampVideo() != null ? e.timestampVideo() : 0.0))
                .toList();
        return Mono.just(ResponseEntity.ok(sorted));
    }

    @DeleteMapping("/cache/{videoId}")
    public Mono<ResponseEntity<Map<String, Object>>> limpiarCacheVideo(
            @PathVariable("videoId") String videoId,
            @RequestHeader(value = "X-Admin-Key", required = false) String providedAdminKey
    ) {
        if (!adminApiKey.isEmpty() && !adminApiKey.equals(providedAdminKey)) {
            return Mono.just(ResponseEntity.status(401).body(Map.of("error", "Admin key required")));
        }
        if (videoId == null || videoId.isBlank()) {
            return Mono.just(ResponseEntity.badRequest().build());
        }
        String key = videoId.trim();
        vodCache.remove(key);
        analysisWindows.remove(key);
        log.info("[TKD CACHE] Caché eliminada para videoId={}", key);
        recordSystemLog("CACHE", "WARN", "Caché eliminada para " + key, "Se reanalizará desde cero en el próximo play");
        return Mono.just(ResponseEntity.ok(Map.of("cleared", true, "videoId", key)));
    }

    @PostMapping("/worker/status")
    public Mono<ResponseEntity<WorkerStatus>> actualizarEstadoWorker(@RequestBody WorkerStatus status) {
        if (status == null || status.status() == null || status.status().isBlank()) {
            return Mono.just(ResponseEntity.badRequest().build());
        }
        WorkerStatus saved = new WorkerStatus(
                status.status().trim(),
                status.message() != null ? status.message().trim() : "",
                status.videoId() != null ? status.videoId().trim() : "",
                status.revision() != null ? status.revision() : 0L
        );
        if (!saved.videoId().isEmpty()) {
            if ("DONE".equals(saved.status())) {
                analysisWindows.computeIfPresent(saved.videoId(), (k, prev) ->
                        new AnalysisWindow(prev.startSeconds(), prev.revision(), System.currentTimeMillis(), true));
            } else if ("ERROR".equals(saved.status())) {
                analysisWindows.remove(saved.videoId());
            }
        }
        updateWorkerStatus(saved);
        return Mono.just(ResponseEntity.ok(saved));
    }

    public record WorkerLogLine(
            String level,
            String message,
            String detail
    ) {}

    public record WorkerLogBatch(
            String source,
            List<WorkerLogLine> lines
    ) {}

    @GetMapping("/worker/status")
    public Mono<ResponseEntity<WorkerStatus>> obtenerEstadoWorker() {
        return Mono.just(ResponseEntity.ok(currentWorkerStatus.get()));
    }

    @PostMapping("/worker/log")
    public Mono<ResponseEntity<Map<String, Object>>> recibirLogsWorker(@RequestBody WorkerLogBatch batch) {
        if (batch == null || batch.lines() == null || batch.lines().isEmpty()) {
            return Mono.just(ResponseEntity.ok(Map.of("accepted", 0)));
        }
        String layer = (batch.source() != null && !batch.source().isBlank())
                ? batch.source().trim().toUpperCase()
                : "BAT";
        int accepted = 0;
        for (WorkerLogLine item : batch.lines()) {
            if (accepted >= 25) {
                break;
            }
            if (item == null || item.message() == null || item.message().isBlank()) {
                continue;
            }
            String msg = item.message().trim();
            if (msg.length() > 360) {
                msg = msg.substring(0, 360) + "...";
            }
            String lvl = (item.level() != null && !item.level().isBlank())
                    ? item.level().trim().toUpperCase()
                    : "INFO";
            String det = item.detail() != null ? item.detail().trim() : "";
            recordSystemLog(layer, lvl, msg, det);
            accepted++;
        }
        return Mono.just(ResponseEntity.ok(Map.of("accepted", accepted)));
    }

    @GetMapping(value = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<Object>> stream(
            @RequestHeader(value = "Last-Event-ID", required = false) String lastEventId
    ) {
        return Flux.defer(() -> {
            int clients = activeSseClients.incrementAndGet();
            log.info("Nuevo cliente SSE WebFlux conectado. Clientes activos: {}", clients);

            ServerSentEvent<Object> connectedEvent = ServerSentEvent.<Object>builder()
                    .event("connected")
                    .data(Map.of("status", "connected", "clientesActivos", clients))
                    .build();

            ServerSentEvent<Object> initialStatus = ServerSentEvent.<Object>builder()
                    .event("worker_status")
                    .data(currentWorkerStatus.get())
                    .build();

            Flux<ServerSentEvent<Object>> missedEvents = replaySince(lastEventId);

            Flux<ServerSentEvent<Object>> heartbeat = Flux.interval(Duration.ofSeconds(20))
                    .map(tick -> ServerSentEvent.<Object>builder().comment("keep-alive").build());

            Flux<ServerSentEvent<Object>> liveStream = Flux.merge(eventSink.asFlux(), heartbeat);

            return Flux.concat(Flux.just(connectedEvent, initialStatus), missedEvents, liveStream)
                    .doFinally(signal -> {
                        int remaining = Math.max(0, activeSseClients.decrementAndGet());
                        log.info("Cliente SSE WebFlux desconectado ({}). Clientes activos: {}", signal, remaining);
                    });
        });
    }

    @PostMapping
    public Mono<ResponseEntity<EventoTecnica>> recibirEvento(
            @RequestBody EventoTecnica evento,
            @RequestParam(name = "videoId", required = false) String videoId
    ) {
        log.info("[TKD EVENT] t={}s | {} | {} (+{} pts) -> {}",
                evento.timestampVideo(),
                evento.competidor(),
                evento.tecnica(),
                evento.puntos(),
                evento.explicacion());

        String targetVideoId = (videoId != null && !videoId.isBlank())
                ? videoId.trim()
                : (currentSession.get() != null ? currentSession.get().videoId() : "");
        if (targetVideoId != null && !targetVideoId.isBlank()) {
            cacheEvent(targetVideoId, evento);
        }

        totalEventsIngested.incrementAndGet();
        recordSystemLog(
                "AI",
                "OK",
                evento.competidor() + " +" + evento.puntos() + " · " + evento.tecnica() + " (t=" + evento.timestampVideo() + "s)",
                evento.explicacion()
        );
        broadcastEvent("tecnica", evento, true);
        return Mono.just(ResponseEntity.ok(evento));
    }

    @PostMapping("/test")
    public Mono<ResponseEntity<EventoTecnica>> dispararEventoSimulado(
            @RequestParam(name = "timestampVideo", required = false, defaultValue = "0.0") Double timestampVideo
    ) {
        int idx = testCounter.getAndIncrement() % 4;
        EventoTecnica simulado = switch (idx) {
            case 0 -> new EventoTecnica(
                    timestampVideo,
                    "CHUNG",
                    "Patada a la cabeza",
                    3,
                    "Impacto válido al casco (+3 pts). Requiere contacto limpio sin agarrar."
            );
            case 1 -> new EventoTecnica(
                    timestampVideo,
                    "HONG",
                    "Patada al peto",
                    2,
                    "Impacto válido al peto (+2 pts). Golpe limpio con el pie sobre la zona puntuable del torso."
            );
            case 2 -> new EventoTecnica(
                    timestampVideo,
                    "CHUNG",
                    "Patada al peto",
                    2,
                    "Impacto válido al peto (+2 pts). Golpe limpio con el pie sobre la zona puntuable del torso."
            );
            default -> new EventoTecnica(
                    timestampVideo,
                    "HONG",
                    "Patada a la cabeza",
                    3,
                    "Impacto válido al casco (+3 pts). Requiere contacto limpio sin agarrar."
            );
        };

        log.info("[TKD TEST EVENT] Emitiendo evento simulado: {} | {} (+{} pts) | t={}s",
                simulado.competidor(), simulado.tecnica(), simulado.puntos(), simulado.timestampVideo());

        totalEventsIngested.incrementAndGet();
        recordSystemLog(
                "BROKER",
                "INFO",
                "Evento simulado: " + simulado.competidor() + " +" + simulado.puntos() + " · " + simulado.tecnica(),
                "t=" + simulado.timestampVideo() + "s"
        );
        broadcastEvent("tecnica", simulado, true);
        return Mono.just(ResponseEntity.ok(simulado));
    }

    private Flux<ServerSentEvent<Object>> replaySince(String lastEventId) {
        if (lastEventId == null || lastEventId.isBlank()) {
            return Flux.empty();
        }
        long lastId;
        try {
            lastId = Long.parseLong(lastEventId.trim());
        } catch (NumberFormatException ex) {
            return Flux.empty();
        }
        List<ServerSentEvent<Object>> missed = replayBuffer.stream()
                .filter(entry -> entry.id() > lastId)
                .map(StoredSseEvent::sse)
                .toList();
        return Flux.fromIterable(missed);
    }

    private void cacheEvent(String videoId, EventoTecnica evento) {
        if (vodCache.size() >= MAX_CACHED_VIDEOS && !vodCache.containsKey(videoId)) {
            String firstKey = vodCache.keySet().stream().findFirst().orElse(null);
            if (firstKey != null) {
                vodCache.remove(firstKey);
            }
        }
        CopyOnWriteArrayList<EventoTecnica> list = vodCache.computeIfAbsent(
                videoId, k -> new CopyOnWriteArrayList<>()
        );
        boolean duplicate = list.stream().anyMatch(existing ->
                existing.competidor() != null
                        && existing.competidor().equals(evento.competidor())
                        && existing.tecnica() != null
                        && existing.tecnica().equals(evento.tecnica())
                        && existing.timestampVideo() != null
                        && evento.timestampVideo() != null
                        && Math.abs(existing.timestampVideo() - evento.timestampVideo()) < 0.75
        );
        if (!duplicate && list.size() < MAX_CACHED_EVENTS_PER_VIDEO) {
            list.add(evento);
        }
    }

    private void updateWorkerStatus(WorkerStatus status) {
        currentWorkerStatus.set(status);
        log.info("[TKD WORKER] {} | rev={} | vid={} | {}",
                status.status(), status.revision(), status.videoId(), status.message());
        String lvl = "ERROR".equals(status.status())
                ? "ERROR"
                : ("DONE".equals(status.status()) || "CACHED".equals(status.status()) ? "OK" : "INFO");
        recordSystemLog(
                "WORKER",
                lvl,
                "[" + status.status() + "] " + status.message(),
                "videoId=" + status.videoId() + " · rev=" + status.revision()
        );
        broadcastEvent("worker_status", status, false);
    }

    private void triggerCloudWorkerReactive(SesionVideo session) {
        Map<String, Object> body = new HashMap<>();
        body.put("url", session.url());
        body.put("videoId", session.videoId());
        body.put("startSeconds", session.startSeconds());
        body.put("revision", session.revision());
        body.put("endpoint", brokerPublicUrl + "/api/eventos");
        body.put("skip", 1);
        body.put("offset", 0.0);
        body.put("scoreboardProfile", session.scoreboardProfile() != null ? session.scoreboardProfile() : "AUTO");
        if (!workerWebhookSecret.isEmpty()) {
            body.put("secret", workerWebhookSecret);
        }

        webClient.post()
                .uri(workerWebhookUrl)
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(body)
                .exchangeToMono(response -> response.bodyToMono(String.class)
                        .defaultIfEmpty("")
                        .map(respBody -> Map.entry(response.statusCode().value(), respBody)))
                .timeout(Duration.ofSeconds(30))
                .subscribe(
                        result -> {
                            int statusCode = result.getKey();
                            log.info("[TKD MODAL WEBHOOK] status={} | body={}", statusCode, result.getValue());
                            recordSystemLog(
                                    "WORKER",
                                    statusCode >= 400 ? "ERROR" : "OK",
                                    "Modal trigger HTTP " + statusCode + " (" + session.videoId() + ")",
                                    result.getValue()
                            );
                            if (statusCode >= 400) {
                                if (!session.videoId().isEmpty()) {
                                    analysisWindows.remove(session.videoId());
                                }
                                updateWorkerStatus(new WorkerStatus(
                                        "ERROR",
                                        "Modal devolvió HTTP " + statusCode,
                                        session.videoId(),
                                        session.revision()
                                ));
                            }
                        },
                        ex -> {
                            log.error("[TKD MODAL WEBHOOK] Error invocando worker en Modal: {}", ex.getMessage());
                            if (!session.videoId().isEmpty()) {
                                analysisWindows.remove(session.videoId());
                            }
                            updateWorkerStatus(new WorkerStatus(
                                    "ERROR",
                                    "Error contactando Modal: " + ex.getMessage(),
                                    session.videoId(),
                                    session.revision()
                            ));
                        }
                );
    }

    private void broadcastEvent(String eventName, Object payload, boolean recordReplay) {
        long seqId = eventIdSeq.incrementAndGet();
        ServerSentEvent<Object> sse = ServerSentEvent.<Object>builder()
                .id(String.valueOf(seqId))
                .event(eventName)
                .data(payload)
                .build();

        if (recordReplay) {
            replayBuffer.addLast(new StoredSseEvent(seqId, sse));
            while (replayBuffer.size() > MAX_REPLAY_EVENTS) {
                replayBuffer.pollFirst();
            }
        }

        eventSink.tryEmitNext(sse);
    }

    private void recordSystemLog(String layer, String level, String message, String detail) {
        long id = logIdSeq.incrementAndGet();
        SystemLogEntry entry = new SystemLogEntry(
                id,
                Instant.now().toString(),
                layer,
                level,
                message != null ? message : "",
                detail != null ? detail : ""
        );
        systemLogs.addLast(entry);
        while (systemLogs.size() > MAX_SYSTEM_LOGS) {
            systemLogs.pollFirst();
        }
        broadcastEvent("sys_log", entry, false);
    }
}
