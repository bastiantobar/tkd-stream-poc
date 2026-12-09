package com.tkd.poc.model;

import com.fasterxml.jackson.annotation.JsonInclude;

@JsonInclude(JsonInclude.Include.NON_NULL)
public record EventoTecnica(
        Double timestampVideo,
        String competidor,
        String tecnica,
        Integer puntos,
        String explicacion,
        Integer marcadorChung,
        Integer marcadorHong
) {
    public EventoTecnica(
            Double timestampVideo,
            String competidor,
            String tecnica,
            Integer puntos,
            String explicacion
    ) {
        this(timestampVideo, competidor, tecnica, puntos, explicacion, null, null);
    }
}
