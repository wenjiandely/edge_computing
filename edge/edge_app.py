from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

from common.config import ProfileConfig, load_profile
from common.ppe import PPEAnalyzer
from common.routing import RoutingDecider
from common.runtime import UltralyticsDetectorRuntime
from common.schema import FrameStats, InferenceResult
from edge.camera import create_camera
from edge.client import CloudInferenceClient
from edge.gpio import GPIOAlertSink
from edge.ui import draw_overlay


def compute_blur_score(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@dataclass
class RollingMetrics:
    frame_count: int = 0
    cloud_count: int = 0
    started_at: float = time.perf_counter()

    def register(self, route: str) -> None:
        self.frame_count += 1
        if route == "cloud":
            self.cloud_count += 1

    @property
    def fps(self) -> float:
        elapsed = max(time.perf_counter() - self.started_at, 1e-6)
        return self.frame_count / elapsed

    @property
    def offload_ratio(self) -> float:
        if self.frame_count == 0:
            return 0.0
        return self.cloud_count / self.frame_count


class DifficultFrameRecorder:
    def __init__(self, root_dir: str) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def save(self, frame_id: int, frame, result: InferenceResult) -> None:
        image_path = self.root_dir / f"frame_{frame_id:06d}.jpg"
        meta_path = self.root_dir / f"frame_{frame_id:06d}.json"
        cv2.imwrite(str(image_path), frame)
        meta_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


class EdgeApplication:
    def __init__(self, profile: ProfileConfig) -> None:
        self.profile = profile
        self.edge_detector = UltralyticsDetectorRuntime(profile.edge_model)
        self.ppe_analyzer = PPEAnalyzer(
            person_class=profile.ppe.person_class,
            helmet_class=profile.ppe.helmet_class,
            vest_class=profile.ppe.vest_class,
            head_class=profile.ppe.head_class,
            consecutive_missing_frames=profile.alert.consecutive_missing_frames,
        )
        self.router = RoutingDecider(profile.routing, profile.ppe)
        self.camera = create_camera(
            profile.runtime.camera_source,
            profile.runtime.frame_width,
            profile.runtime.frame_height,
        )
        self.gpio = GPIOAlertSink(
            enabled=profile.alert.enable_gpio,
            led_pin=profile.alert.led_pin,
            buzzer_pin=profile.alert.buzzer_pin,
        )
        self.metrics = RollingMetrics()
        self.recorder = DifficultFrameRecorder(profile.runtime.hard_sample_dir)
        self.window_name = profile.scenario_name

    async def run(self) -> None:
        if self.profile.ui.fullscreen:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        async with CloudInferenceClient(
            self.profile.network.cloud_base_url,
            timeout_ms=self.profile.routing.cloud_timeout_ms,
        ) as cloud_client:
            frame_id = 0
            try:
                while True:
                    ok, frame = self.camera.read()
                    if not ok:
                        continue

                    frame_id += 1
                    timestamp = time.time()
                    blur_score = compute_blur_score(frame)
                    detections, infer_ms = self.edge_detector.infer(frame)
                    ppe_statuses = self.ppe_analyzer.analyze(frame_id, detections)
                    decision = self.router.decide(
                        frame_id=frame_id,
                        frame_shape=frame.shape,
                        detections=detections,
                        ppe_statuses=ppe_statuses,
                        blur_score=blur_score,
                    )

                    edge_result = InferenceResult(
                        frame_id=frame_id,
                        route="edge",
                        detections=detections,
                        ppe=ppe_statuses,
                        stats=FrameStats(
                            frame_id=frame_id,
                            timestamp=timestamp,
                            infer_ms=infer_ms,
                            blur_score=blur_score,
                            route_reasons=list(decision.reasons),
                        ),
                        model_name=self.edge_detector.model_name,
                        device=self.edge_detector.device,
                    )

                    final_result = edge_result
                    if decision.route == "cloud":
                        try:
                            cloud_result = await cloud_client.infer(
                                frame_id=frame_id,
                                timestamp=timestamp,
                                frame=frame,
                                edge_summary=edge_result.to_dict(),
                                jpeg_quality=self.profile.routing.jpeg_quality,
                            )
                            cloud_result.stats.blur_score = blur_score
                            cloud_result.stats.route_reasons = list(decision.reasons)
                            final_result = cloud_result
                        except Exception:
                            final_result.degraded = True
                            final_result.stats.route_reasons = list(decision.reasons) + ["cloud_unreachable"]

                    self.metrics.register(final_result.route)
                    final_result.stats.offload_ratio = self.metrics.offload_ratio

                    has_high_risk = any(status.risk_level == "high" for status in final_result.ppe)
                    self.gpio.set_alert(has_high_risk)

                    should_save = self.profile.runtime.save_hard_samples and (
                        decision.route == "cloud" or final_result.degraded or has_high_risk
                    )
                    if should_save:
                        self.recorder.save(frame_id, frame, final_result)

                    canvas = draw_overlay(
                        frame.copy(),
                        final_result,
                        fps=self.metrics.fps,
                        threshold=self.profile.routing.edge_confidence_threshold,
                        font_scale=self.profile.ui.font_scale,
                        thickness=self.profile.ui.box_thickness,
                    )
                    cv2.imshow(self.window_name, canvas)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q")):
                        break
                    if key == ord("["):
                        self.profile.routing.edge_confidence_threshold = max(
                            0.10,
                            self.profile.routing.edge_confidence_threshold - 0.02,
                        )
                    if key == ord("]"):
                        self.profile.routing.edge_confidence_threshold = min(
                            0.95,
                            self.profile.routing.edge_confidence_threshold + 0.02,
                        )
                    if key == ord("s"):
                        self.recorder.save(frame_id, frame, final_result)
            finally:
                self.gpio.cleanup()
                self.camera.release()
                cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Raspberry Pi edge PPE client.")
    parser.add_argument("--profile", default="profiles/ppe.yaml", help="Path to YAML profile.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = load_profile(args.profile)
    app = EdgeApplication(profile)
    asyncio.run(app.run())


if __name__ == "__main__":
    main()

