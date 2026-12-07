package com.tkd.poc.controller;

import com.tkd.poc.model.EventoTecnica;
import com.tkd.poc.model.SesionVideo;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.SseEmitter;

import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

@RestController
@RequestMapping("/api/eventos")
public class EventController {

    private static final Logger log = LoggerFactory.getLogger(EventController.class);

    private final List<SseEmitter> emitters = new CopyOnWriteArrayList<>();
    private final AtomicInteger testCounter = new AtomicInteger(0);
    private final AtomicReference<SesionVideo> currentSession = new AtomicReference<>();
    private final AtomicLong sessionRevision = new AtomicLong(0);

    @GetMapping("/health")
    public ResponseEntity<Map<String, String>> health() {
        return ResponseEntity.ok(Map.of("status", "UP"));
    }

    @PostMapping("/sesion")
    public ResponseEntity<SesionVideo> actualizarSesion(@RequestBody SesionVideo request) {
        if (request == null || request.url() == null || request.url().isBlank()) {
            return ResponseEntity.badRequest().build();
        }
        double startSec = request.startSeconds() != null && request.startSeconds() >= 0
                ? request.startSeconds()
                : 0.0;
        long rev = sessionRevision.incrementAndGet();
        SesionVideo saved = new SesionVideo(
                request.url().trim(),
                request.videoId() != null ? request.videoId().trim() : "",
                startSec,
                rev
        );
        currentSession.set(saved);
        log.info("[TKD SESSION] rev={} | videoId={} | t={}s | url={}",
                saved.revision(), saved.videoId(), saved.startSeconds(), saved.url());
        broadcastEvent("sesion", saved);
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
        } catch (IOException ex) {
            emitters.remove(emitter);
        }

        return emitter;
    }

    @PostMapping
    public ResponseEntity<EventoTecnica> recibirEvento(@RequestBody EventoTecnica evento) {
        log.info("[TKD EVENT] t={}s | {} | {} (+{} pts) -> {}",
                evento.timestampVideo(),
                evento.competidor(),
                evento.tecnica(),
                evento.puntos(),
                evento.explicacion());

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
