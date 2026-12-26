package com.tkd.poc.controller;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.reactive.WebFluxTest;
import org.springframework.core.ParameterizedTypeReference;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.test.web.reactive.server.FluxExchangeResult;
import org.springframework.test.web.reactive.server.WebTestClient;
import reactor.test.StepVerifier;

import java.time.Duration;

@WebFluxTest(EventController.class)
class EventControllerTest {

    @Autowired
    private WebTestClient webTestClient;

    @Test
    void postEventoRetornaContratoExacto() {
        String payload = """
                {
                  "timestampVideo": 14.52,
                  "competidor": "CHUNG",
                  "tecnica": "Patada a la cabeza",
                  "puntos": 3,
                  "explicacion": "Impacto válido al casco (+3 pts). Requiere contacto limpio sin agarrar."
                }
                """;

        webTestClient.post()
                .uri("/api/eventos")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(payload)
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.timestampVideo").isEqualTo(14.52)
                .jsonPath("$.competidor").isEqualTo("CHUNG")
                .jsonPath("$.tecnica").isEqualTo("Patada a la cabeza")
                .jsonPath("$.puntos").isEqualTo(3);
    }

    @Test
    void postEventoTestDisparaEventoSimulado() {
        webTestClient.post()
                .uri("/api/eventos/test")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.competidor").exists()
                .jsonPath("$.tecnica").exists()
                .jsonPath("$.puntos").exists()
                .jsonPath("$.explicacion").exists();
    }

    @Test
    void getHealthRetornaUpYWebFlux() {
        webTestClient.get()
                .uri("/api/eventos/health")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.status").isEqualTo("UP")
                .jsonPath("$.engine").isEqualTo("webflux-netty");
    }

    @Test
    void postYGetSesionActualizaRevision() {
        String payload = """
                {
                  "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
                  "videoId": "dQw4w9WgXcQ",
                  "startSeconds": 42.0
                }
                """;

        webTestClient.post()
                .uri("/api/eventos/sesion")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(payload)
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.videoId").isEqualTo("dQw4w9WgXcQ")
                .jsonPath("$.startSeconds").isEqualTo(42.0)
                .jsonPath("$.revision").isNumber();

        webTestClient.get()
                .uri("/api/eventos/sesion")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.videoId").isEqualTo("dQw4w9WgXcQ")
                .jsonPath("$.startSeconds").isEqualTo(42.0);
    }

    @Test
    void cachePorVideoLimpiezaYEstadoWorkerFuncionan() {
        String eventPayload = """
                {
                  "timestampVideo": 21.5,
                  "competidor": "HONG",
                  "tecnica": "Patada al peto",
                  "puntos": 2,
                  "explicacion": "Impacto válido al peto (+2 pts)."
                }
                """;

        webTestClient.post()
                .uri("/api/eventos?videoId=TestVideo01")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(eventPayload)
                .exchange()
                .expectStatus().isOk();

        webTestClient.get()
                .uri("/api/eventos/cache/TestVideo01")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$[0].competidor").isEqualTo("HONG")
                .jsonPath("$[0].timestampVideo").isEqualTo(21.5);

        webTestClient.delete()
                .uri("/api/eventos/cache/TestVideo01")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.cleared").isEqualTo(true);

        webTestClient.get()
                .uri("/api/eventos/cache/TestVideo01")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.length()").isEqualTo(0);

        String statusPayload = """
                {
                  "status": "ANALYZING",
                  "message": "CPU nube analizando TestVideo01",
                  "videoId": "TestVideo01",
                  "revision": 2
                }
                """;

        webTestClient.post()
                .uri("/api/eventos/worker/status")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(statusPayload)
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.status").isEqualTo("ANALYZING");

        webTestClient.get()
                .uri("/api/eventos/worker/status")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.status").isEqualTo("ANALYZING")
                .jsonPath("$.videoId").isEqualTo("TestVideo01");
    }

    @Test
    void seekDentroDeCacheNoReiniciaRevision() {
        String eventPayload = """
                {
                  "timestampVideo": 95.0,
                  "competidor": "CHUNG",
                  "tecnica": "Patada a la cabeza",
                  "puntos": 3,
                  "explicacion": "Impacto válido al casco (+3 pts)."
                }
                """;
        webTestClient.post()
                .uri("/api/eventos?videoId=CachedFight1")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(eventPayload)
                .exchange()
                .expectStatus().isOk();

        String seekPayload = """
                {
                  "url": "modal-vol://CachedFight1.mp4",
                  "videoId": "CachedFight1",
                  "startSeconds": 60.0
                }
                """;
        webTestClient.post()
                .uri("/api/eventos/sesion")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(seekPayload)
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.videoId").isEqualTo("CachedFight1");

        webTestClient.get()
                .uri("/api/eventos/worker/status")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.status").isEqualTo("CACHED");
    }

    @Test
    void getStreamEmiteConnectedWorkerStatusYReplayConLastEventId() {
        // 1) Emitir un evento antes de conectar con Last-Event-ID=0 para validar replay reactivo
        webTestClient.post()
                .uri("/api/eventos/test?timestampVideo=12.5")
                .exchange()
                .expectStatus().isOk();

        FluxExchangeResult<ServerSentEvent<String>> result = webTestClient.get()
                .uri("/api/eventos/stream")
                .header("Last-Event-ID", "0")
                .accept(MediaType.TEXT_EVENT_STREAM)
                .exchange()
                .expectStatus().isOk()
                .returnResult(new ParameterizedTypeReference<>() {});

        StepVerifier.create(result.getResponseBody())
                .expectNextMatches(sse -> "connected".equals(sse.event()))
                .expectNextMatches(sse -> "worker_status".equals(sse.event()))
                .expectNextMatches(sse -> "tecnica".equals(sse.event()) && sse.id() != null)
                .thenCancel()
                .verify(Duration.ofSeconds(5));
    }

    @Test
    void getTelemetryYLogsRetornanObservabilidadEnVivo() {
        webTestClient.post()
                .uri("/api/eventos/test?timestampVideo=33.0")
                .exchange()
                .expectStatus().isOk();

        webTestClient.get()
                .uri("/api/eventos/telemetry")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.status").isEqualTo("UP")
                .jsonPath("$.engine").isEqualTo("webflux-netty")
                .jsonPath("$.totalEventsIngested").isNumber();

        webTestClient.get()
                .uri("/api/eventos/logs")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$[0].id").isNumber()
                .jsonPath("$[0].layer").isNotEmpty()
                .jsonPath("$[0].message").isNotEmpty();
    }

    @Test
    void cambioDePerfilYForceReanalyzeInvalidanCacheYRetornanEtag304() {
        String eventPayload = """
                {
                  "timestampVideo": 120.0,
                  "competidor": "CHUNG",
                  "tecnica": "Patada al peto",
                  "puntos": 2,
                  "explicacion": "Impacto válido al peto (+2 pts)."
                }
                """;
        webTestClient.post()
                .uri("/api/eventos?videoId=ProfileCacheVid")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(eventPayload)
                .exchange()
                .expectStatus().isOk();

        // Verificar ETag y 304 Not Modified en GET /cache/{videoId}
        String etag = webTestClient.get()
                .uri("/api/eventos/cache/ProfileCacheVid")
                .exchange()
                .expectStatus().isOk()
                .expectHeader().exists("ETag")
                .returnResult(String.class)
                .getResponseHeaders()
                .getETag();

        webTestClient.get()
                .uri("/api/eventos/cache/ProfileCacheVid")
                .header("If-None-Match", etag)
                .exchange()
                .expectStatus().isNotModified();

        // Cambiar scoreboardProfile de AUTO a HORIZONTAL_CHILE debe invalidar caché automáticamente
        String switchProfilePayload = """
                {
                  "url": "https://www.youtube.com/watch?v=ProfileCacheVid",
                  "videoId": "ProfileCacheVid",
                  "startSeconds": 10.0,
                  "scoreboardProfile": "HORIZONTAL_CHILE"
                }
                """;
        webTestClient.post()
                .uri("/api/eventos/sesion")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(switchProfilePayload)
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.scoreboardProfile").isEqualTo("HORIZONTAL_CHILE");

        webTestClient.get()
                .uri("/api/eventos/cache/ProfileCacheVid")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.length()").isEqualTo(0);

        // Volver a insertar evento y forzar reanálisis con forceReanalyze=true
        webTestClient.post()
                .uri("/api/eventos?videoId=ProfileCacheVid")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(eventPayload)
                .exchange()
                .expectStatus().isOk();

        String forcePayload = """
                {
                  "url": "https://www.youtube.com/watch?v=ProfileCacheVid",
                  "videoId": "ProfileCacheVid",
                  "startSeconds": 10.0,
                  "scoreboardProfile": "HORIZONTAL_CHILE",
                  "forceReanalyze": true
                }
                """;
        webTestClient.post()
                .uri("/api/eventos/sesion")
                .contentType(MediaType.APPLICATION_JSON)
                .bodyValue(forcePayload)
                .exchange()
                .expectStatus().isOk();

        webTestClient.get()
                .uri("/api/eventos/cache/ProfileCacheVid")
                .exchange()
                .expectStatus().isOk()
                .expectBody()
                .jsonPath("$.length()").isEqualTo(0);
    }
}
