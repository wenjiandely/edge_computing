from __future__ import annotations

import cv2

from common.schema import InferenceResult


CLASS_COLORS = {
    "person": (64, 220, 255),
    "helmet": (80, 220, 80),
    "safety-vest": (0, 190, 255),
    "head": (80, 80, 255),
    "tools": (255, 160, 0),
}


def _draw_text(frame, text: str, origin: tuple[int, int], color: tuple[int, int, int], scale: float) -> None:
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 4, cv2.LINE_AA)
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def draw_overlay(
    frame,
    result: InferenceResult,
    fps: float,
    threshold: float,
    font_scale: float,
    thickness: int,
    mode_label: str | None = None,
):
    for detection in result.detections:
        color = CLASS_COLORS.get(detection.cls, (200, 200, 200))
        x1, y1, x2, y2 = detection.box.as_int()
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        label = f"{detection.cls} {detection.conf:.2f}"
        if detection.track_id is not None:
            label = f"#{detection.track_id} {label}"
        _draw_text(frame, label, (x1, max(24, y1 - 8)), color, font_scale)

    mode = mode_label or ("DEGRADED" if result.degraded else result.route.upper())
    if mode == "DEGRADED":
        mode_color = (0, 70, 255)
    elif mode == "EDGE":
        mode_color = (60, 220, 60)
    else:
        mode_color = (0, 210, 255)
    _draw_text(frame, f"MODE {mode}", (20, 36), mode_color, 0.85)
    _draw_text(frame, f"FPS {fps:.1f}", (20, 68), (255, 255, 255), font_scale)
    _draw_text(frame, f"EDGE THR {threshold:.2f}", (20, 98), (255, 255, 255), font_scale)
    _draw_text(frame, f"INFER {result.stats.infer_ms:.1f} ms", (20, 128), (255, 255, 255), font_scale)
    if result.stats.roundtrip_ms is not None:
        _draw_text(frame, f"RTT {result.stats.roundtrip_ms:.1f} ms", (20, 158), (255, 255, 255), font_scale)
    if result.stats.blur_score is not None:
        _draw_text(frame, f"BLUR {result.stats.blur_score:.1f}", (20, 188), (255, 255, 255), font_scale)
    _draw_text(frame, f"OFFLOAD {result.stats.offload_ratio * 100:.1f}%", (20, 218), (255, 255, 255), font_scale)

    if result.stats.route_reasons:
        reasons = ", ".join(result.stats.route_reasons[:3])
        _draw_text(frame, f"WHY {reasons}", (20, 248), (180, 240, 255), font_scale)

    base_y = 280
    for status in result.ppe[:4]:
        risk_color = (60, 220, 60)
        if status.risk_level == "medium":
            risk_color = (0, 210, 255)
        elif status.risk_level == "high":
            risk_color = (0, 70, 255)
        message = (
            f"#{status.track_id} helmet={'Y' if status.helmet_ok else 'N'} "
            f"vest={'Y' if status.vest_ok else 'N'} risk={status.risk_level}"
        )
        _draw_text(frame, message, (20, base_y), risk_color, font_scale)
        base_y += 30

    return frame

