package com.tkd.poc.controller;

import com.tkd.poc.model.EventoTecnica;
import com.tkd.poc.model.SesionVideo;
import com.tkd.poc.model.WorkerStatus;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.ObjectProvider;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.CacheControl;
import org.springframework.http.HttpStatus;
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
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

@RestController
@RequestMapping("/api/eventos")
public class EventController {

    private static final Logger log = LoggerFactory.getLogger(EventController.class);
    private static final int MAX_CACHED_EVENTS_PER_VIDEO = 500;
    private static final int MAX_CACHED_VIDEOS = 25;
    private static final long VOD_CACHE_TTL_MS = 30L * 60L * 1000L; // 30 minutos
    private static final int MAX_REPLAY_EVENTS = 200;
    private static final int MAX_SYSTEM_LOGS = 150;
    private static final long ACTIVE_ANALYSIS_TTL_MS = 240_000L;
    private static final double ANALYSIS_WINDOW_SECONDS = 890.0;
    private static final CacheControl NO_STORE = CacheControl.noStore();

    private record AnalysisWindow(
            double startSeconds,
            long revision,
            long updatedAtMs,
            boolean done,
            String scoreboardProfile
    ) {}

    private record StoredSseEvent(long id, String videoId, ServerSentEvent<Object> sse) {}

    private static final class VodCacheEntry {
        final List<EventoTecnica> events = new ArrayList<>();
        volatile String scoreboardProfile;
        volatile long updatedAtMs;
        volatile long lastAccessMs;
        final AtomicLong version = new AtomicLong(1);

        VodCacheEntry(String scoreboardProfile, long nowMs) {
            this.scoreboardProfile = scoreboardProfile;
            this.updatedAtMs = nowMs;
            this.lastAccessMs = nowMs;
        }

        synchronized boolean addIfAbsent(EventoTecnica evento, int maxEvents, long nowMs) {
            boolean duplicate = events.stream().anyMatch(existing ->
                    existing.competidor() != null
                            && existing.competidor().equals(evento.competidor())
                            && existing.tecnica() != null
                            && existing.tecnica().equals(evento.tecnica())
                            && existing.timestampVideo() != null
                            && evento.timestampVideo() != null
                            && Math.abs(existing.timestampVideo() - evento.timestampVideo()) < 0.75
            );
            if (duplicate || events.size() >= maxEvents) {
                this.lastAccessMs = nowMs;
                return false;
            }
            events.add(evento);
            this.updatedAtMs = nowMs;
            this.lastAccessMs = nowMs;
            this.version.incrementAndGet();
            return true;
        }

        synchronized boolean updateFeedbackMatch(
                double timestampVideo,
                String comp,
                String corr,
                Integer puntos,
                Integer marcadorChungReal,
                Integer marcadorHongReal,
                long nowMs
        ) {
            for (int i = 0; i < events.size(); i++) {
                EventoTecnica ev = events.get(i);
                if (ev.timestampVideo() != null
                        && Math.abs(ev.timestampVideo() - timestampVideo) <= 1.2
                        && (ev.competidor() == null || ev.competidor().equalsIgnoreCase(comp))) {
                    int newPts = puntos != null ? puntos : (ev.puntos() != null ? ev.puntos() : 0);
                    Integer newC = marcadorChungReal != null ? marcadorChungReal : ev.marcadorChung();
                    Integer newH = marcadorHongReal != null ? marcadorHongReal : ev.marcadorHong();
                    events.set(i, new EventoTecnica(
                            ev.timestampVideo(),
                            ev.competidor(),
                            corr,
                            newPts,
                            "Corregido manualmente por el usuario (" + corr + ") · usado para entrenar la IA.",
                            newC,
                            newH
                    ));
                    this.updatedAtMs = nowMs;
                    this.lastAccessMs = nowMs;
                    this.version.incrementAndGet();
                    return true;
                }
            }
            return false;
        }

        synchronized List<EventoTecnica> snapshotSorted(double sinceSeconds, long nowMs) {
            this.lastAccessMs = nowMs;
            return events.stream()
                    .filter(e -> sinceSeconds <= 0.0 || (e.timestampVideo() != null && e.timestampVideo() >= sinceSeconds))
                    .sorted(Comparator.comparingDouble(e -> e.timestampVideo() != null ? e.timestampVideo() : 0.0))
                    .toList();
        }

        synchronized int size() {
            return events.size();
        }

        synchronized double maxTimestamp() {
            return events.stream()
                    .mapToDouble(e -> e.timestampVideo() != null ? e.timestampVideo() : 0.0)
                    .max()
                    .orElse(0.0);
        }

        String etag(double sinceSeconds) {
            long sinceKey = Math.max(0L, Math.round(sinceSeconds * 10.0));
            return "\"v" + version.get() + "-" + size() + "-s" + sinceKey + "\"";
        }

        boolean isExpired(long nowMs, long ttlMs) {
            return (nowMs - updatedAtMs) > ttlMs;
        }
    }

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

    // Multicast reactivo no bloqueante: clientes lentos nunca frenan al worker ni al resto de clientes.
    // Separamos eventos de combate (eventSink) de logs de sistema (logSink) para que espectadores no carguen logs.
    private final Sinks.Many<ServerSentEvent<Object>> eventSink =
            Sinks.many().multicast().directBestEffort();
    private final Sinks.Many<ServerSentEvent<Object>> logSink =
            Sinks.many().multicast().directBestEffort();
    private final ConcurrentLinkedDeque<StoredSseEvent> replayBuffer = new ConcurrentLinkedDeque<>();
    private final ConcurrentLinkedDeque<SystemLogEntry> systemLogs = new ConcurrentLinkedDeque<>();
    private final ConcurrentLinkedDeque<FeedbackEntry> feedbackEntries = new ConcurrentLinkedDeque<>();
    private final AtomicLong eventIdSeq = new AtomicLong(0);
    private final AtomicLong logIdSeq = new AtomicLong(0);
    private final AtomicLong feedbackIdSeq = new AtomicLong(0);
    private final AtomicLong totalEventsIngested = new AtomicLong(0);
    private final AtomicInteger activeSseClients = new AtomicInteger(0);
    private final AtomicInteger activeLogClients = new AtomicInteger(0);
    private final long startedAtMs = System.currentTimeMillis();

    private final AtomicInteger testCounter = new AtomicInteger(0);
    private final AtomicReference<SesionVideo> currentSession = new AtomicReference<>();
    private final AtomicLong sessionRevision = new AtomicLong(0);
    private final AtomicReference<WorkerStatus> currentWorkerStatus = new AtomicReference<>(
            new WorkerStatus("IDLE", "Sin análisis activo", "", 0L)
    );
    private final Map<String, VodCacheEntry> vodCache = new ConcurrentHashMap<>();
    private final Map<String, AnalysisWindow> analysisWindows = new ConcurrentHashMap<>();

    private final WebClient webClient;
    private final String workerWebhookUrl;
    private final String workerWebhookSecret;
    private final String brokerPublicUrl;
    private final String adminApiKey;
    private final long vodCacheTtlMs;

    public EventController(
            ObjectProvider<WebClient.Builder> webClientBuilderProvider,
            @Value("${app.worker.webhook-url:}") String workerWebhookUrl,
            @Value("${app.worker.webhook-secret:}") String workerWebhookSecret,
            @Value("${app.broker.public-url:https://tkd-event-broker.onrender.com}") String brokerPublicUrl,
            @Value("${app.admin.api-key:}") String adminApiKey,
            @Value("${app.cache.vod-ttl-ms:1800000}") long vodCacheTtlMs
    ) {
        this.webClient = webClientBuilderProvider.getIfAvailable(WebClient::builder).build();
        this.workerWebhookUrl = workerWebhookUrl != null ? workerWebhookUrl.trim() : "";
        this.workerWebhookSecret = workerWebhookSecret != null ? workerWebhookSecret.trim() : "";
        this.brokerPublicUrl = brokerPublicUrl != null ? brokerPublicUrl.trim().replaceAll("/+$", "") : "";
        this.adminApiKey = adminApiKey != null ? adminApiKey.trim() : "";
        this.vodCacheTtlMs = vodCacheTtlMs > 0 ? vodCacheTtlMs : VOD_CACHE_TTL_MS;
    }

    @GetMapping("/health")
    public Mono<ResponseEntity<Map<String, String>>> health() {
        return Mono.just(ResponseEntity.ok()
                .cacheControl(NO_STORE)
                .body(Map.of(
                        "status", "UP",
                        "engine", "webflux-netty",
                        "cloudWorkerConfigured", String.valueOf(!workerWebhookUrl.isEmpty()),
                        "activeSseClients", String.valueOf(activeSseClients.get()),
                        "activeLogClients", String.valueOf(activeLogClients.get())
                )));
    }

    @GetMapping("/telemetry")
    public Mono<ResponseEntity<Map<String, Object>>> telemetry() {
        evictExpiredAndExcessCache(System.currentTimeMillis());

        Map<String, Integer> cachedCounts = new LinkedHashMap<>();
        Map<String, String> cachedProfiles = new LinkedHashMap<>();
        vodCache.forEach((vid, entry) -> {
            cachedCounts.put(vid, entry.size());
            cachedProfiles.put(vid, entry.scoreboardProfile);
        });

        Map<String, Object> snapshot = new LinkedHashMap<>();
        snapshot.put("status", "UP");
        snapshot.put("engine", "webflux-netty");
        snapshot.put("uptimeSeconds", Math.max(0L, (System.currentTimeMillis() - startedAtMs) / 1000L));
        snapshot.put("cloudWorkerConfigured", !workerWebhookUrl.isEmpty());
        snapshot.put("activeSseClients", activeSseClients.get());
        snapshot.put("activeLogClients", activeLogClients.get());
        snapshot.put("replayBufferSize", replayBuffer.size());
        snapshot.put("totalEventsIngested", totalEventsIngested.get());
        snapshot.put("cachedVideos", cachedCounts);
        snapshot.put("cachedVideoProfiles", cachedProfiles);
        snapshot.put("cacheTtlMinutes", Math.max(1L, vodCacheTtlMs / 60_000L));
        snapshot.put("feedbackCount", feedbackEntries.size());
        snapshot.put("currentSession", currentSession.get());
        snapshot.put("workerStatus", currentWorkerStatus.get());
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(snapshot));
    }

    @GetMapping("/logs")
    public Mono<ResponseEntity<List<SystemLogEntry>>> obtenerLogs(
            @RequestParam(name = "limit", required = false, defaultValue = "120") int limit
    ) {
        int safeLimit = Math.min(MAX_SYSTEM_LOGS, Math.max(1, limit));
        List<SystemLogEntry> latestFirst = new ArrayList<>(systemLogs);
        latestFirst.sort(Comparator.comparingLong(SystemLogEntry::id).reversed());
        if (latestFirst.size() > safeLimit) {
            latestFirst = latestFirst.subList(0, safeLimit);
        }
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(latestFirst));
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
            VodCacheEntry entry = vodCache.get(vid);
            if (entry != null) {
                entry.updateFeedbackMatch(
                        saved.timestampVideo(),
                        comp,
                        corr,
                        saved.puntos(),
                        saved.marcadorChungReal(),
                        saved.marcadorHongReal(),
                        System.currentTimeMillis()
                );
            }
        }

        String msg = saved.triggerRetrain()
                ? "Reentrenamiento IA solicitado manualmente (#" + id + ")"
                : "Feedback humano #" + id + ": " + comp + " " + (orig.isEmpty() ? "" : orig + " → ")
                + (corr.isEmpty() ? label : corr) + " (t=" + saved.timestampVideo() + "s)";
        recordSystemLog("AI", "OK", msg, "label=" + label + " videoId=" + vid);
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(saved));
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
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(out));
    }

    @PostMapping("/sesion")
    public Mono<ResponseEntity<SesionVideo>> actualizarSesion(@RequestBody SesionVideo request) {
        if (request == null || request.url() == null || request.url().isBlank()) {
            return Mono.just(ResponseEntity.badRequest().build());
        }

        long nowMs = System.currentTimeMillis();
        evictExpiredAndExcessCache(nowMs);

        double startSec = request.startSeconds() != null && request.startSeconds() >= 0
                ? request.startSeconds()
                : 0.0;
        String videoId = request.videoId() != null ? request.videoId().trim() : "";
        String profile = normalizeProfile(request.scoreboardProfile());
        boolean forceReanalyze = Boolean.TRUE.equals(request.forceReanalyze());

        VodCacheEntry existingCache = videoId.isEmpty() ? null : vodCache.get(videoId);
        AnalysisWindow existingWindow = videoId.isEmpty() ? null : analysisWindows.get(videoId);

        boolean profileChanged = false;
        if (!videoId.isEmpty()) {
            if (existingCache != null && !existingCache.scoreboardProfile.equals(profile)) {
                profileChanged = true;
            } else if (existingWindow != null && !existingWindow.scoreboardProfile().equals(profile)) {
                profileChanged = true;
            }
        }

        if (!videoId.isEmpty() && (forceReanalyze || profileChanged)) {
            vodCache.remove(videoId);
            analysisWindows.remove(videoId);
            existingCache = null;
            existingWindow = null;
            String reason = forceReanalyze
                    ? "Reanálisis forzado por el usuario"
                    : "Cambio de perfil de marcador a " + profile;
            log.info("[TKD CACHE] Invalidación automática para videoId={} ({})", videoId, reason);
            recordSystemLog("CACHE", "WARN", "Caché invalidada para " + videoId + " (" + reason + ")", "profile=" + profile);
        }

        int cachedCount = existingCache != null ? existingCache.size() : 0;
        WorkerStatus activeStatus = currentWorkerStatus.get();

        boolean windowCoversStart = existingWindow != null
                && existingWindow.startSeconds() <= (startSec + 3.0)
                && startSec <= (existingWindow.startSeconds() + ANALYSIS_WINDOW_SECONDS);

        boolean activeWindowCloseToStart = existingWindow != null
                && existingWindow.startSeconds() <= (startSec + 3.0)
                && startSec <= (existingWindow.startSeconds() + 25.0);

        boolean hasEventsPastStart = existingCache != null
                && cachedCount > 0
                && existingCache.maxTimestamp() >= (startSec + 5.0)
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
                rev,
                profile,
                forceReanalyze ? Boolean.TRUE : null
        );
        currentSession.set(saved);
        log.info("[TKD SESSION] rev={} | videoId={} | profile={} | t={}s | cached={} | active={} | force={} | url={}",
                saved.revision(), saved.videoId(), saved.scoreboardProfile(), saved.startSeconds(),
                coveredByCache, alreadyAnalyzingRange, forceReanalyze, saved.url());
        recordSystemLog(
                "BROKER",
                "INFO",
                "Sesión sincronizada rev=" + saved.revision() + " · " + saved.videoId() + " (" + profile + ", t=" + Math.round(saved.startSeconds()) + "s)",
                "cached=" + coveredByCache + ", active=" + alreadyAnalyzingRange + ", force=" + forceReanalyze
        );
        broadcastEvent("sesion", saved, false, videoId);

        boolean isYouTubeUrl = saved.url().toLowerCase().contains("youtube.com")
                || saved.url().toLowerCase().contains("youtu.be");

        if (coveredByCache) {
            updateWorkerStatus(new WorkerStatus(
                    "CACHED",
                    "Caché VOD lista (" + cachedCount + " técnicas · " + profile + ")",
                    videoId,
                    rev
            ));
        } else if (alreadyAnalyzingRange) {
            log.info("[TKD SESSION] Tramo ya cubierto por análisis en curso (rev={}); sin relanzar Modal.", rev);
        } else if (isYouTubeUrl) {
            updateWorkerStatus(new WorkerStatus(
                    "LOCAL",
                    "YouTube listo · Abre iniciar_youtube_worker.bat/.command para analizar sin bloqueos",
                    videoId,
                    rev
            ));
        } else if (!workerWebhookUrl.isEmpty()) {
            if (!videoId.isEmpty()) {
                analysisWindows.put(videoId, new AnalysisWindow(startSec, rev, nowMs, false, profile));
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

        return Mono.just(ResponseEntity.ok()
                .cacheControl(NO_STORE)
                .eTag("\"rev-" + saved.revision() + "\"")
                .body(saved));
    }

    @GetMapping("/sesion")
    public Mono<ResponseEntity<SesionVideo>> obtenerSesion(
            @RequestHeader(value = "If-None-Match", required = false) String ifNoneMatch
    ) {
        SesionVideo session = currentSession.get();
        if (session == null) {
            return Mono.just(ResponseEntity.noContent().cacheControl(NO_STORE).<SesionVideo>build());
        }
        String etag = "\"rev-" + session.revision() + "\"";
        if (etagMatches(etag, ifNoneMatch)) {
            return Mono.just(ResponseEntity.status(HttpStatus.NOT_MODIFIED)
                    .cacheControl(NO_STORE)
                    .eTag(etag)
                    .<SesionVideo>build());
        }
        return Mono.just(ResponseEntity.ok()
                .cacheControl(NO_STORE)
                .eTag(etag)
                .body(session));
    }

    @GetMapping("/cache/{videoId}")
    public Mono<ResponseEntity<List<EventoTecnica>>> obtenerCacheVideo(
            @PathVariable("videoId") String videoId,
            @RequestParam(name = "since", required = false, defaultValue = "0.0") double sinceSeconds,
            @RequestHeader(value = "If-None-Match", required = false) String ifNoneMatch
    ) {
        if (videoId == null || videoId.isBlank()) {
            return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(List.of()));
        }
        long nowMs = System.currentTimeMillis();
        String key = videoId.trim();
        VodCacheEntry entry = vodCache.get(key);
        if (entry != null && entry.isExpired(nowMs, vodCacheTtlMs)) {
            vodCache.remove(key, entry);
            analysisWindows.remove(key);
            entry = null;
        }
        if (entry == null || entry.size() == 0) {
            String emptyTag = "\"v0-0\"";
            if (etagMatches(emptyTag, ifNoneMatch)) {
                return Mono.just(ResponseEntity.status(HttpStatus.NOT_MODIFIED)
                        .cacheControl(NO_STORE)
                        .eTag(emptyTag)
                        .<List<EventoTecnica>>build());
            }
            return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).eTag(emptyTag).body(List.of()));
        }

        double safeSince = Math.max(0.0, sinceSeconds);
        String etag = entry.etag(safeSince);
        if (etagMatches(etag, ifNoneMatch)) {
            entry.lastAccessMs = nowMs;
            return Mono.just(ResponseEntity.status(HttpStatus.NOT_MODIFIED)
                    .cacheControl(NO_STORE)
                    .eTag(etag)
                    .<List<EventoTecnica>>build());
        }

        List<EventoTecnica> sorted = entry.snapshotSorted(safeSince, nowMs);
        return Mono.just(ResponseEntity.ok()
                .cacheControl(NO_STORE)
                .eTag(etag)
                .body(sorted));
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
        return Mono.just(ResponseEntity.ok()
                .cacheControl(NO_STORE)
                .body(Map.of("cleared", true, "videoId", key)));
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
                        new AnalysisWindow(
                                prev.startSeconds(),
                                prev.revision(),
                                System.currentTimeMillis(),
                                true,
                                prev.scoreboardProfile()
                        ));
            } else if ("ERROR".equals(saved.status())) {
                analysisWindows.remove(saved.videoId());
            }
        }
        updateWorkerStatus(saved);
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(saved));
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
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(currentWorkerStatus.get()));
    }

    @PostMapping("/worker/log")
    public Mono<ResponseEntity<Map<String, Object>>> recibirLogsWorker(@RequestBody WorkerLogBatch batch) {
        if (batch == null || batch.lines() == null || batch.lines().isEmpty()) {
            return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(Map.of("accepted", 0)));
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
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(Map.of("accepted", accepted)));
    }

    @GetMapping(value = "/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<Object>> stream(
            @RequestHeader(value = "Last-Event-ID", required = false) String lastEventId,
            @RequestParam(name = "includeLogs", required = false, defaultValue = "false") boolean includeLogs,
            @RequestParam(name = "videoId", required = false) String filterVideoId
    ) {
        return Flux.defer(() -> {
            int clients = activeSseClients.incrementAndGet();
            if (includeLogs) {
                activeLogClients.incrementAndGet();
            }
            log.info("Nuevo cliente SSE WebFlux conectado (includeLogs={}). Clientes activos: {}", includeLogs, clients);

            ServerSentEvent<Object> connectedEvent = ServerSentEvent.<Object>builder()
                    .event("connected")
                    .data(Map.of(
                            "status", "connected",
                            "clientesActivos", clients,
                            "includeLogs", includeLogs
                    ))
                    .build();

            ServerSentEvent<Object> initialStatus = ServerSentEvent.<Object>builder()
                    .event("worker_status")
                    .data(currentWorkerStatus.get())
                    .build();

            Flux<ServerSentEvent<Object>> missedEvents = replaySince(lastEventId, filterVideoId);

            Flux<ServerSentEvent<Object>> heartbeat = Flux.interval(Duration.ofSeconds(20))
                    .map(tick -> ServerSentEvent.<Object>builder().comment("keep-alive").build());

            Flux<ServerSentEvent<Object>> eventsFlux = eventSink.asFlux().onBackpressureDrop();
            Flux<ServerSentEvent<Object>> liveStream = includeLogs
                    ? Flux.merge(eventsFlux, logSink.asFlux().onBackpressureDrop(), heartbeat)
                    : Flux.merge(eventsFlux, heartbeat);

            return Flux.concat(Flux.just(connectedEvent, initialStatus), missedEvents, liveStream)
                    .doFinally(signal -> {
                        int remaining = Math.max(0, activeSseClients.decrementAndGet());
                        if (includeLogs) {
                            activeLogClients.updateAndGet(v -> Math.max(0, v - 1));
                        }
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

        SesionVideo session = currentSession.get();
        String targetVideoId = (videoId != null && !videoId.isBlank())
                ? videoId.trim()
                : (session != null && session.videoId() != null ? session.videoId() : "");
        String activeProfile = (session != null && session.scoreboardProfile() != null
                && targetVideoId.equals(session.videoId()))
                ? normalizeProfile(session.scoreboardProfile())
                : "AUTO";

        if (!targetVideoId.isBlank()) {
            cacheEvent(targetVideoId, evento, activeProfile);
        }

        totalEventsIngested.incrementAndGet();
        recordSystemLog(
                "AI",
                "OK",
                evento.competidor() + " +" + evento.puntos() + " · " + evento.tecnica() + " (t=" + evento.timestampVideo() + "s)",
                evento.explicacion()
        );
        broadcastEvent("tecnica", evento, true, targetVideoId);
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(evento));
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
        broadcastEvent("tecnica", simulado, true, "");
        return Mono.just(ResponseEntity.ok().cacheControl(NO_STORE).body(simulado));
    }

    private static String normalizeProfile(String raw) {
        if (raw == null || raw.isBlank()) {
            return "AUTO";
        }
        return raw.trim().toUpperCase();
    }

    private static boolean etagMatches(String etag, String ifNoneMatch) {
        if (ifNoneMatch == null || ifNoneMatch.isBlank()) {
            return false;
        }
        String normalizedTarget = stripWeakAndQuotes(etag);
        for (String candidate : ifNoneMatch.split(",")) {
            if (normalizedTarget.equals(stripWeakAndQuotes(candidate))) {
                return true;
            }
        }
        return false;
    }

    private static String stripWeakAndQuotes(String raw) {
        String s = raw == null ? "" : raw.trim();
        if (s.startsWith("W/") || s.startsWith("w/")) {
            s = s.substring(2).trim();
        }
        if (s.length() >= 2 && s.startsWith("\"") && s.endsWith("\"")) {
            s = s.substring(1, s.length() - 1);
        }
        return s;
    }

    private Flux<ServerSentEvent<Object>> replaySince(String lastEventId, String filterVideoId) {
        if (lastEventId == null || lastEventId.isBlank()) {
            return Flux.empty();
        }
        long lastId;
        try {
            lastId = Long.parseLong(lastEventId.trim());
        } catch (NumberFormatException ex) {
            return Flux.empty();
        }
        String cleanVid = filterVideoId != null ? filterVideoId.trim() : "";
        List<ServerSentEvent<Object>> missed = replayBuffer.stream()
                .filter(entry -> entry.id() > lastId)
                .filter(entry -> cleanVid.isEmpty() || entry.videoId().isEmpty() || cleanVid.equals(entry.videoId()))
                .map(StoredSseEvent::sse)
                .toList();
        return Flux.fromIterable(missed);
    }

    private void cacheEvent(String videoId, EventoTecnica evento, String profile) {
        long nowMs = System.currentTimeMillis();
        evictExpiredAndExcessCache(nowMs);

        VodCacheEntry entry = vodCache.compute(videoId, (k, existing) -> {
            if (existing == null || existing.isExpired(nowMs, vodCacheTtlMs)) {
                return new VodCacheEntry(profile, nowMs);
            }
            return existing;
        });
        if (entry != null) {
            entry.addIfAbsent(evento, MAX_CACHED_EVENTS_PER_VIDEO, nowMs);
        }
    }

    private void evictExpiredAndExcessCache(long nowMs) {
        vodCache.entrySet().removeIf(e -> {
            boolean expired = e.getValue().isExpired(nowMs, vodCacheTtlMs);
            if (expired) {
                analysisWindows.remove(e.getKey());
            }
            return expired;
        });
        analysisWindows.entrySet().removeIf(e -> (nowMs - e.getValue().updatedAtMs()) > vodCacheTtlMs);

        while (vodCache.size() > MAX_CACHED_VIDEOS) {
            String lruKey = null;
            long oldestAccess = Long.MAX_VALUE;
            for (Map.Entry<String, VodCacheEntry> e : vodCache.entrySet()) {
                long access = e.getValue().lastAccessMs;
                if (access < oldestAccess) {
                    oldestAccess = access;
                    lruKey = e.getKey();
                }
            }
            if (lruKey == null) {
                break;
            }
            vodCache.remove(lruKey);
            analysisWindows.remove(lruKey);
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
        broadcastEvent("worker_status", status, false, status.videoId());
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

    private void broadcastEvent(String eventName, Object payload, boolean recordReplay, String videoId) {
        long seqId = eventIdSeq.incrementAndGet();
        ServerSentEvent<Object> sse = ServerSentEvent.<Object>builder()
                .id(String.valueOf(seqId))
                .event(eventName)
                .data(payload)
                .build();

        if (recordReplay) {
            replayBuffer.addLast(new StoredSseEvent(seqId, videoId != null ? videoId : "", sse));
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
        // Solo emitir a clientes del Dashboard suscritos a logSink (evita carga innecesaria en espectadores)
        if (activeLogClients.get() > 0) {
            ServerSentEvent<Object> sse = ServerSentEvent.<Object>builder()
                    .id("log-" + id)
                    .event("sys_log")
                    .data(entry)
                    .build();
            logSink.tryEmitNext(sse);
        }
    }
}
