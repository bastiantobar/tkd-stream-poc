package com.tkd.poc.model;

public record SesionVideo(
        String url,
        String videoId,
        Double startSeconds,
        Long revision
) {
}
