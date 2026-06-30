from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ProfileConfig, load_profile
from common.ppe import PPEAnalyzer
from common.routing import RoutingDecider
from common.runtime import UltralyticsDetectorRuntime
from common.schema import FrameStats, InferenceResult
from edge.camera import create_camera
from edge.client import CloudInferenceClient
from edge.gpio import GPIOAlertSink
from edge.streaming import MjpegStreamingServer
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
    def __init__(self, root_dir: str, max_samples: int = 0, max_total_bytes: int = 0) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.max_samples = max(0, int(max_samples))
        self.max_total_bytes = max(0, int(max_total_bytes))

    def save(self, frame_id: int, frame, result: InferenceResult) -> None:
        image_path = self.root_dir / f"frame_{frame_id:06d}.jpg"
        meta_path = self.root_dir / f"frame_{frame_id:06d}.json"
        cv2.imwrite(str(image_path), frame)
        meta_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        self.prune()

    def prune(self) -> None:
        if self.max_samples <= 0 and self.max_total_bytes <= 0:
            return

        records: list[tuple[float, Path, Path, int]] = []
        total_bytes = 0
        for image_path in sorted(self.root_dir.glob("frame_*.jpg")):
            meta_path = image_path.with_suffix(".json")
            image_size = image_path.stat().st_size if image_path.exists() else 0
            meta_size = meta_path.stat().st_size if meta_path.exists() else 0
            total_size = image_size + meta_size
            total_bytes += total_size
            modified_at = image_path.stat().st_mtime
            if meta_path.exists():
                modified_at = min(modified_at, meta_path.stat().st_mtime)
            records.append((modified_at, image_path, meta_path, total_size))

        while records and (
            (self.max_samples > 0 and len(records) > self.max_samples)
            or (self.max_total_bytes > 0 and total_bytes > self.max_total_bytes)
        ):
            _, image_path, meta_path, total_size = records.pop(0)
            if image_path.exists():
                image_path.unlink()
            if meta_path.exists():
                meta_path.unlink()
            total_bytes = max(0, total_bytes - total_size)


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
        self.camera_source = profile.runtime.camera_source
        self.frame_width = profile.runtime.frame_width
        self.frame_height = profile.runtime.frame_height
        self.camera = create_camera(
            self.camera_source,
            self.frame_width,
            self.frame_height,
        )
        self.gpio = GPIOAlertSink(
            enabled=profile.alert.enable_gpio,
            led_pin=profile.alert.led_pin,
            buzzer_pin=profile.alert.buzzer_pin,
        )
        self.metrics = RollingMetrics()
        self.recorder = DifficultFrameRecorder(
            profile.runtime.hard_sample_dir,
            max_samples=profile.runtime.max_hard_samples,
            max_total_bytes=profile.runtime.max_hard_sample_mb * 1024 * 1024,
        )
        self.stream_server = MjpegStreamingServer(profile.stream)
        self.window_name = profile.scenario_name
        self.consecutive_read_failures = 0
        self.cloud_task: asyncio.Task[None] | None = None
        self.pending_cloud_frame_id: int | None = None
        self.last_cloud_result: InferenceResult | None = None
        self.last_completed_cloud_frame_id: int | None = None
        self.last_completed_cloud_at: float | None = None
        self.cloud_submitted = 0
        self.cloud_completed = 0
        self.cloud_dropped = 0

    def _reopen_camera(self) -> None:
        try:
            self.camera.release()
        except Exception:
            pass
        self.camera = create_camera(
            self.camera_source,
            self.frame_width,
            self.frame_height,
        )
        self.consecutive_read_failures = 0

    def _finalize_cloud_task(self) -> None:
        if self.cloud_task is None or not self.cloud_task.done():
            return
        try:
            self.cloud_task.result()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            print(f"Unexpected cloud task failure: {exc}", flush=True)
        finally:
            self.cloud_task = None

    async def _offload_in_background(
        self,
        cloud_client: CloudInferenceClient,
        frame_id: int,
        timestamp: float,
        frame,
        edge_result: InferenceResult,
        blur_score: float,
        reasons: list[str],
    ) -> None:
        try:
            cloud_result = await asyncio.to_thread(
                cloud_client.infer_blocking,
                frame_id=frame_id,
                timestamp=timestamp,
                frame=frame,
                edge_summary=edge_result.to_dict(),
                jpeg_quality=self.profile.routing.jpeg_quality,
            )
            cloud_result.stats.blur_score = blur_score
            cloud_result.stats.route_reasons = list(reasons)
            self.last_cloud_result = cloud_result
            self.last_completed_cloud_frame_id = cloud_result.frame_id
            self.last_completed_cloud_at = time.perf_counter()
        except Exception:
            fallback_result = InferenceResult(
                frame_id=edge_result.frame_id,
                route="edge",
                detections=edge_result.detections,
                ppe=edge_result.ppe,
                stats=FrameStats(
                    frame_id=edge_result.frame_id,
                    timestamp=edge_result.stats.timestamp,
                    infer_ms=edge_result.stats.infer_ms,
                    blur_score=blur_score,
                    route_reasons=list(reasons) + ["cloud_unreachable"],
                ),
                model_name=edge_result.model_name,
                device=edge_result.device,
                degraded=True,
            )
            self.last_cloud_result = fallback_result
            self.last_completed_cloud_frame_id = fallback_result.frame_id
            self.last_completed_cloud_at = time.perf_counter()
        finally:
            self.pending_cloud_frame_id = None
            self.cloud_completed += 1

    async def run(self) -> None:
        if self.profile.stream.enabled:
            self.stream_server.start()

        if self.profile.ui.enabled and self.profile.ui.fullscreen:
            cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        async with CloudInferenceClient(
            self.profile.network.cloud_base_url,
            timeout_ms=self.profile.routing.cloud_timeout_ms,
        ) as cloud_client:
            frame_id = 0
            try:
                while True:
                    self._finalize_cloud_task()
                    ok, frame = self.camera.read()
                    if not ok:
                        self.consecutive_read_failures += 1
                        if self.consecutive_read_failures == 1:
                            print("Camera read failed; waiting for recovery...", flush=True)
                        if self.consecutive_read_failures % 30 == 0:
                            print(
                                f"Camera read failed {self.consecutive_read_failures} times; reopening camera...",
                                flush=True,
                            )
                            try:
                                self._reopen_camera()
                                print("Camera reopened successfully.", flush=True)
                            except Exception as exc:
                                print(f"Camera reopen failed: {exc}", flush=True)
                        await asyncio.sleep(0.05)
                        continue
                    self.consecutive_read_failures = 0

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
                    cloud_pending = self.cloud_task is not None
                    cloud_submitted_this_frame = False
                    if decision.route == "cloud":
                        if self.profile.runtime.async_cloud_offload:
                            final_result.stats.route_reasons = list(decision.reasons)
                            if self.cloud_task is None:
                                self.cloud_submitted += 1
                                self.pending_cloud_frame_id = frame_id
                                cloud_pending = True
                                cloud_submitted_this_frame = True
                                self.cloud_task = asyncio.create_task(
                                    self._offload_in_background(
                                        cloud_client=cloud_client,
                                        frame_id=frame_id,
                                        timestamp=timestamp,
                                        frame=frame.copy(),
                                        edge_result=edge_result,
                                        blur_score=blur_score,
                                        reasons=list(decision.reasons),
                                    )
                                )
                            else:
                                self.cloud_dropped += 1
                        else:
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

                    if self.profile.runtime.async_cloud_offload:
                        self.metrics.register("cloud" if cloud_submitted_this_frame else "edge")
                    else:
                        self.metrics.register(final_result.route)
                    final_result.stats.offload_ratio = self.metrics.offload_ratio

                    has_high_risk = any(status.risk_level == "high" for status in final_result.ppe)
                    self.gpio.set_alert(has_high_risk)

                    should_save = self.profile.runtime.save_hard_samples and (
                        decision.route == "cloud" or final_result.degraded or has_high_risk
                    )
                    if should_save:
                        self.recorder.save(frame_id, frame, final_result)

                    if final_result.degraded:
                        mode = "DEGRADED"
                    elif cloud_pending:
                        mode = "CLOUD_PENDING"
                    elif (
                        self.last_completed_cloud_at is not None
                        and (time.perf_counter() - self.last_completed_cloud_at) <= 1.0
                    ):
                        mode = "CLOUD"
                    else:
                        mode = final_result.route.upper()

                    canvas = draw_overlay(
                        frame.copy(),
                        final_result,
                        fps=self.metrics.fps,
                        threshold=self.profile.routing.edge_confidence_threshold,
                        font_scale=self.profile.ui.font_scale,
                        thickness=self.profile.ui.box_thickness,
                        mode_label=mode,
                    )
                    if self.profile.stream.enabled:
                        self.stream_server.publish(
                            canvas,
                            {
                                "frame_id": frame_id,
                                "scenario_name": self.profile.scenario_name,
                                "mode": mode,
                                "fps": round(self.metrics.fps, 2),
                                "infer_ms": round(final_result.stats.infer_ms, 2),
                                "roundtrip_ms": (
                                    round(final_result.stats.roundtrip_ms, 2)
                                    if final_result.stats.roundtrip_ms is not None
                                    else None
                                ),
                                "blur_score": (
                                    round(final_result.stats.blur_score, 2)
                                    if final_result.stats.blur_score is not None
                                    else None
                                ),
                                "offload_ratio": round(final_result.stats.offload_ratio, 4),
                                "route_reasons": list(final_result.stats.route_reasons),
                                "detections": len(final_result.detections),
                                "ppe": len(final_result.ppe),
                                "device": final_result.device,
                                "model_name": final_result.model_name,
                                "cloud_pending": cloud_pending,
                                "cloud_pending_frame_id": self.pending_cloud_frame_id,
                                "cloud_submitted": self.cloud_submitted,
                                "cloud_completed": self.cloud_completed,
                                "cloud_dropped": self.cloud_dropped,
                                "last_cloud_frame_id": self.last_cloud_result.frame_id if self.last_cloud_result else None,
                                "last_completed_cloud_frame_id": self.last_completed_cloud_frame_id,
                                "last_cloud_age_ms": (
                                    round((time.perf_counter() - self.last_completed_cloud_at) * 1000.0, 2)
                                    if self.last_completed_cloud_at is not None
                                    else None
                                ),
                                "last_cloud_roundtrip_ms": (
                                    round(self.last_cloud_result.stats.roundtrip_ms, 2)
                                    if self.last_cloud_result and self.last_cloud_result.stats.roundtrip_ms is not None
                                    else None
                                ),
                            },
                        )

                    if self.profile.ui.enabled:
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

                    await asyncio.sleep(0)
            finally:
                if self.cloud_task is not None and not self.cloud_task.done():
                    self.cloud_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await self.cloud_task
                self.stream_server.stop()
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

