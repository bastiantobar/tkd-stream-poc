package com.tkd.poc.controller;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.WebMvcTest;
import org.springframework.http.MediaType;
import org.springframework.test.web.servlet.MockMvc;

import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.request;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

@WebMvcTest(EventController.class)
class EventControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Test
    void postEventoRetornaContratoExacto() throws Exception {
        String payload = """
                {
                  "timestampVideo": 14.52,
                  "competidor": "CHUNG",
                  "tecnica": "Patada a la cabeza",
                  "puntos": 3,
                  "explicacion": "Impacto válido al casco (+3 pts). Requiere contacto limpio sin agarrar."
                }
                """;

        mockMvc.perform(post("/api/eventos")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(payload))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.timestampVideo").value(14.52))
                .andExpect(jsonPath("$.competidor").value("CHUNG"))
                .andExpect(jsonPath("$.tecnica").value("Patada a la cabeza"))
                .andExpect(jsonPath("$.puntos").value(3));
    }

    @Test
    void postEventoTestDisparaEventoSimulado() throws Exception {
        mockMvc.perform(post("/api/eventos/test"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.competidor").exists())
                .andExpect(jsonPath("$.tecnica").exists())
                .andExpect(jsonPath("$.puntos").exists())
                .andExpect(jsonPath("$.explicacion").exists());
    }

    @Test
    void getHealthRetornaUp() throws Exception {
        mockMvc.perform(get("/api/eventos/health"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("UP"));
    }

    @Test
    void postYGetSesionActualizaRevision() throws Exception {
        String payload = """
                {
                  "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s",
                  "videoId": "dQw4w9WgXcQ",
                  "startSeconds": 42.0
                }
                """;

        mockMvc.perform(post("/api/eventos/sesion")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(payload))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.videoId").value("dQw4w9WgXcQ"))
                .andExpect(jsonPath("$.startSeconds").value(42.0))
                .andExpect(jsonPath("$.revision").isNumber());

        mockMvc.perform(get("/api/eventos/sesion"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.videoId").value("dQw4w9WgXcQ"))
                .andExpect(jsonPath("$.startSeconds").value(42.0));
    }

    @Test
    void cachePorVideoYEstadoWorkerFuncionan() throws Exception {
        String eventPayload = """
                {
                  "timestampVideo": 21.5,
                  "competidor": "HONG",
                  "tecnica": "Patada al peto",
                  "puntos": 2,
                  "explicacion": "Impacto válido al peto (+2 pts)."
                }
                """;

        mockMvc.perform(post("/api/eventos?videoId=TestVideo01")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(eventPayload))
                .andExpect(status().isOk());

        mockMvc.perform(get("/api/eventos/cache/TestVideo01"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$[0].competidor").value("HONG"))
                .andExpect(jsonPath("$[0].timestampVideo").value(21.5));

        String statusPayload = """
                {
                  "status": "ANALYZING",
                  "message": "GPU analizando TestVideo01",
                  "videoId": "TestVideo01",
                  "revision": 2
                }
                """;

        mockMvc.perform(post("/api/eventos/worker/status")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(statusPayload))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ANALYZING"));

        mockMvc.perform(get("/api/eventos/worker/status"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("ANALYZING"))
                .andExpect(jsonPath("$.videoId").value("TestVideo01"));
    }

    @Test
    void getStreamIniciaAsyncSse() throws Exception {
        mockMvc.perform(get("/api/eventos/stream")
                        .accept(MediaType.TEXT_EVENT_STREAM))
                .andExpect(request().asyncStarted())
                .andExpect(status().isOk());
    }

    @Test
    void seekDentroDeCacheNoReiniciaRevision() throws Exception {
        String eventPayload = """
                {
                  "timestampVideo": 95.0,
                  "competidor": "CHUNG",
                  "tecnica": "Patada a la cabeza",
                  "puntos": 3,
                  "explicacion": "Impacto válido al casco (+3 pts)."
                }
                """;
        mockMvc.perform(post("/api/eventos?videoId=CachedFight1")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(eventPayload))
                .andExpect(status().isOk());

        String seekPayload = """
                {
                  "url": "modal-vol://CachedFight1.mp4",
                  "videoId": "CachedFight1",
                  "startSeconds": 60.0
                }
                """;
        mockMvc.perform(post("/api/eventos/sesion")
                        .contentType(MediaType.APPLICATION_JSON)
                        .content(seekPayload))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.videoId").value("CachedFight1"));

        mockMvc.perform(get("/api/eventos/worker/status"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.status").value("CACHED"));
    }
}
