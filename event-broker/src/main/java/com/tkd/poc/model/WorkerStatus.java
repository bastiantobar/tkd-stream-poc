package com.tkd.poc.model;

public record WorkerStatus(
        String status,
        String message,
        String videoId,
        Long revision
) {
}
