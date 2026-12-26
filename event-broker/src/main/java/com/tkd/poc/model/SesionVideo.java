package com.tkd.poc.model;

import com.fasterxml.jackson.annotation.JsonInclude;

@JsonInclude(JsonInclude.Include.NON_NULL)
public record SesionVideo(
        String url,
        String videoId,
        Double startSeconds,
        Long revision,
        String scoreboardProfile,
        Boolean forceReanalyze
) {
    public SesionVideo(String url, String videoId, Double startSeconds, Long revision) {
        this(url, videoId, startSeconds, revision, "AUTO", null);
    }

    public SesionVideo(String url, String videoId, Double startSeconds, Long revision, String scoreboardProfile) {
        this(url, videoId, startSeconds, revision, scoreboardProfile, null);
    }
}
