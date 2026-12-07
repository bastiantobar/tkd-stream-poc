package com.tkd.poc.model;

public record EventoTecnica(
        Double timestampVideo,
        String competidor,
        String tecnica,
        Integer puntos,
        String explicacion
) {
}
