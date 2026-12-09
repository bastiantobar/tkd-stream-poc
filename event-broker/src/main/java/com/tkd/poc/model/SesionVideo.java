package com.tkd.poc.model;

import com.fasterxml.jackson.annotation.JsonInclude;

@JsonInclude(JsonInclude.Include.NON_NULL)
public record SesionVideo(
        String url,
        String videoId,
        Double startSeconds,
        Long revision,
        String scoreboardProfile
) {
    public SesionVideo(String url, String videoId, Double startSeconds, Long revision) {
        this(url, videoId, startSeconds, revision, "AUTO");
    }
}
