package com.tkd.poc.controller;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.tkd.poc.model.EventoTecnica;
import com.tkd.poc.model.SesionVideo;
import com.tkd.poc.model.WorkerStatus;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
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
    private static final long ACTIVE_ANALYSIS_TTL_MS = 240_000L;
    private static final double ANALYSIS_WINDOW_SECONDS = 890.0;

    private record AnalysisWindow(double startSeconds, long revision, long updatedAtMs, boolean done) {}

    private final List<SseEmitter> emitters = new CopyOnWriteArrayList<>();
    private final AtomicInteger testCounter = new AtomicInteger(0);
    private final AtomicReference<SesionVideo> currentSession = new AtomicReference<>();
    private final AtomicLong sessionRevision = new AtomicLong(0);
    private final AtomicReference<WorkerStatus> currentWorkerStatus = new AtomicReference<>(
            new WorkerStatus("IDLE", "Sin análisis activo", "", 0L)
    );
    private final Map<String, CopyOnWriteArrayList<EventoTecnica>> vodCache = new ConcurrentHashMap<>();
    private final Map<String, AnalysisWindow> analysisWindows = new ConcurrentHashMap<>();

    private final ObjectMapper objectMapper;
    private final HttpClient httpClient;
    private final String workerWebhookUrl;
    private final String workerWebhookSecret;
    private final String brokerPublicUrl;

    public EventController(
            ObjectMapper objectMapper,
            @Value("${app.worker.webhook-url:}") String workerWebhookUrl,
            @Value("${app.worker.webhook-secret:}") String workerWebhookSecret,
            @Value("${app.broker.public-url:https://tkd-event-broker.onrender.com}") String brokerPublicUrl
    ) {
        this.objectMapper = objectMapper;
        this.workerWebhookUrl = workerWebhookUrl != null ? workerWebhookUrl.trim() : "";
        this.workerWebhookSecret = workerWebhookSecret != null ? workerWebhookSecret.trim() : "";
        this.brokerPublicUrl = brokerPublicUrl != null ? brokerPublicUrl.trim().replaceAll("/+$", "") : "";
        this.httpClient = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(10))
                .build();
    }

    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of(
                "status", "UP",
                "cloudWorkerConfigured", String.valueOf(!workerWebhookUrl.isEmpty())
        ));
    }

    @PostMapping("/sesion")
    public ResponseEntity<SesionVideo> actualizarSesion(@RequestBody SesionVideo request) {
        if (request == null || request.url() == null || request.url().isBlank()) {
            return ResponseEntity.badRequest().build();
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

        SesionVideo saved = new SesionVideo(
                request.url().trim(),
                videoId,
                startSec,
                rev
        );
        currentSession.set(saved);
        log.info("[TKD SESSION] rev={} | videoId={} | t={}s | cached={} | active={} | url={}",
                saved.revision(), saved.videoId(), saved.startSeconds(), coveredByCache, alreadyAnalyzingRange, saved.url());
        broadcastEvent("sesion", saved);

        if (coveredByCache) {
            updateWorkerStatus(new WorkerStatus(
                    "CACHED",
                    "Caché VOD lista (" + cached.size() + " técnicas)",
                    videoId,
                    rev
            ));
        } else if (alreadyAnalyzingRange) {
            log.info("[TKD SESSION] Tramo ya cubierto por análisis en curso (rev={}); sin relanzar Modal.", rev);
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
            triggerCloudWorkerAsync(saved);
        } else {
            updateWorkerStatus(new WorkerStatus(
                    "LOCAL",
                    "Esperando worker local...",
                    videoId,
                    rev
            ));
        }

        return ResponseEntity.ok(saved);
    }

    @GetMapping("/sesion")
    public ResponseEntity<SesionVideo> obtenerSesion() {
        SesionVideo session = currentSession.get();
        if (session == null) {
            return ResponseEntity.noContent().build();
        }
        return ResponseEntity.ok(session);
    }

    @GetMapping("/cache/{videoId}")
    public ResponseEntity<List<EventoTecnica>> obtenerCacheVideo(@PathVariable("videoId") String videoId) {
        if (videoId == null || videoId.isBlank()) {
            return ResponseEntity.ok(List.of());
        }
        List<EventoTecnica> events = vodCache.get(videoId.trim());
        if (events == null || events.isEmpty()) {
            return ResponseEntity.ok(List.of());
        }
        List<EventoTecnica> sorted = events.stream()
                .sorted(Comparator.comparingDouble(e -> e.timestampVideo() != null ? e.timestampVideo() : 0.0))
                .toList();
        return ResponseEntity.ok(sorted);
    }

    @DeleteMapping("/cache/{videoId}")
    public ResponseEntity<Map<String, Object>> limpiarCacheVideo(@PathVariable("videoId") String videoId) {
        if (videoId == null || videoId.isBlank()) {
            return ResponseEntity.badRequest().build();
        }
        String key = videoId.trim();
        vodCache.remove(key);
        analysisWindows.remove(key);
        log.info("[TKD CACHE] Caché eliminada para videoId={}", key);
        return ResponseEntity.ok(Map.of("cleared", true, "videoId", key));
    }

    @PostMapping("/worker/status")
    public ResponseEntity<WorkerStatus> actualizarEstadoWorker(@RequestBody WorkerStatus status) {
        if (status == null || status.status() == null || status.status().isBlank()) {
            return ResponseEntity.badRequest().build();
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
        return ResponseEntity.ok(saved);
    }

    @GetMapping("/worker/status")
    public ResponseEntity<WorkerStatus> obtenerEstadoWorker() {
        return ResponseEntity.ok(currentWorkerStatus.get());
    }

    @GetMapping(value = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public SseEmitter stream() {
        SseEmitter emitter = new SseEmitter(0L);
        emitters.add(emitter);
        log.info("Nuevo cliente SSE conectado. Clientes activos: {}", emitters.size());

        Runnable cleanup = () -> {
            emitters.remove(emitter);
            log.info("Cliente SSE desconectado. Clientes activos: {}", emitters.size());
        };

        emitter.onCompletion(cleanup);
        emitter.onTimeout(() -> {
            emitter.complete();
            cleanup.run();
        });
        emitter.onError(ex -> cleanup.run());

        try {
            emitter.send(SseEmitter.event()
                    .name("connected")
                    .data(Map.of("status", "connected", "clientesActivos", emitters.size())));
            emitter.send(SseEmitter.event()
                    .name("worker_status")
                    .data(currentWorkerStatus.get(), MediaType.APPLICATION_JSON));
        } catch (IOException ex) {
            emitters.remove(emitter);
        }

        return emitter;
    }

    @PostMapping
    public ResponseEntity<EventoTecnica> recibirEvento(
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

        broadcast(evento);
        return ResponseEntity.ok(evento);
    }

    @PostMapping("/test")
    public ResponseEntity<EventoTecnica> dispararEventoSimulado(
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

        broadcast(simulado);
        return ResponseEntity.ok(simulado);
    }

    @Scheduled(fixedRate = 20000)
    public void sendKeepAlive() {
        if (emitters.isEmpty()) {
            return;
        }
        List<SseEmitter> deadEmitters = new java.util.ArrayList<>();
        for (SseEmitter emitter : emitters) {
            try {
                emitter.send(SseEmitter.event().comment("keep-alive"));
            } catch (IOException | IllegalStateException ex) {
                deadEmitters.add(emitter);
            }
        }
        if (!deadEmitters.isEmpty()) {
            emitters.removeAll(deadEmitters);
        }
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
        broadcastEvent("worker_status", status);
    }

    private void triggerCloudWorkerAsync(SesionVideo session) {
        CompletableFuture.runAsync(() -> {
            try {
                Map<String, Object> body = new HashMap<>();
                body.put("url", session.url());
                body.put("videoId", session.videoId());
                body.put("startSeconds", session.startSeconds());
                body.put("revision", session.revision());
                body.put("endpoint", brokerPublicUrl + "/api/eventos");
                body.put("skip", 1);
                body.put("offset", 0.0);
                if (!workerWebhookSecret.isEmpty()) {
                    body.put("secret", workerWebhookSecret);
                }

                String json = objectMapper.writeValueAsString(body);
                HttpRequest req = HttpRequest.newBuilder()
                        .uri(URI.create(workerWebhookUrl))
                        .timeout(Duration.ofSeconds(30))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(json))
                        .build();

                HttpResponse<String> resp = httpClient.send(req, HttpResponse.BodyHandlers.ofString());
                log.info("[TKD MODAL WEBHOOK] status={} | body={}", resp.statusCode(), resp.body());
                if (resp.statusCode() >= 400) {
                    if (!session.videoId().isEmpty()) {
                        analysisWindows.remove(session.videoId());
                    }
                    updateWorkerStatus(new WorkerStatus(
                            "ERROR",
                            "Modal devolvió HTTP " + resp.statusCode(),
                            session.videoId(),
                            session.revision()
                    ));
                }
            } catch (Exception ex) {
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
        });
    }

    private void broadcast(EventoTecnica evento) {
        broadcastEvent("tecnica", evento);
    }

    private void broadcastEvent(String eventName, Object payload) {
        List<SseEmitter> deadEmitters = new java.util.ArrayList<>();
        for (SseEmitter emitter : emitters) {
            try {
                emitter.send(SseEmitter.event()
                        .name(eventName)
                        .data(payload, MediaType.APPLICATION_JSON));
            } catch (IOException | IllegalStateException ex) {
                deadEmitters.add(emitter);
            }
        }
        if (!deadEmitters.isEmpty()) {
            emitters.removeAll(deadEmitters);
        }
    }
}
