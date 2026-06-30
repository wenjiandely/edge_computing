from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from common.config import ProfileConfig, load_profile
from common.ppe import PPEAnalyzer
from common.runtime import UltralyticsDetectorRuntime
from common.schema import FrameStats, InferenceResult


class CloudInferenceService:
    def __init__(self, profile: ProfileConfig) -> None:
        self.profile = profile
        self.detector = UltralyticsDetectorRuntime(profile.cloud_model)
        self.ppe_analyzer = PPEAnalyzer(
            person_class=profile.ppe.person_class,
            helmet_class=profile.ppe.helmet_class,
            vest_class=profile.ppe.vest_class,
            head_class=profile.ppe.head_class,
            consecutive_missing_frames=profile.alert.consecutive_missing_frames,
        )

    def health(self) -> dict[str, object]:
        return {
            "ready": True,
            "scenario_name": self.profile.scenario_name,
            "model_name": self.detector.model_name,
            "device": self.detector.device,
        }

    def infer(self, frame_id: int, timestamp: float, image_bytes: bytes, edge_summary: dict | None = None) -> InferenceResult:
        image = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to decode JPEG payload.")

        detections, infer_ms = self.detector.infer(image)
        ppe_statuses = self.ppe_analyzer.analyze(frame_id, detections)
        return InferenceResult(
            frame_id=frame_id,
            route="cloud",
            detections=detections,
            ppe=ppe_statuses,
            stats=FrameStats(
                frame_id=frame_id,
                timestamp=timestamp,
                infer_ms=infer_ms,
                route_reasons=["cloud_review"],
            ),
            model_name=self.detector.model_name,
            device=self.detector.device,
        )


def create_app(profile: ProfileConfig) -> FastAPI:
    service = CloudInferenceService(profile)
    app = FastAPI(title="Cloud-Edge PPE Inference Server")

    @app.get("/health")
    async def health() -> dict[str, object]:
        return service.health()

    @app.post("/infer")
    async def infer(
        frame_id: int = Form(...),
        timestamp: float = Form(...),
        edge_summary: str = Form("{}"),
        image: UploadFile = File(...),
    ) -> dict[str, object]:
        try:
            parsed_edge_summary = json.loads(edge_summary)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid edge_summary JSON.") from exc

        image_bytes = await image.read()
        try:
            result = service.infer(
                frame_id=frame_id,
                timestamp=timestamp,
                image_bytes=image_bytes,
                edge_summary=parsed_edge_summary,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return result.to_dict()

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the cloud PPE review server.")
    parser.add_argument("--profile", default="profiles/ppe.yaml", help="Path to YAML profile.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = load_profile(args.profile)
    app = create_app(profile)

    try:
        import uvicorn
    except ImportError as exc:
        raise RuntimeError("uvicorn is required to run the cloud server.") from exc

    uvicorn.run(
        app,
        host=profile.network.bind_host,
        port=profile.network.bind_port,
        log_level="info",
    )


if __name__ == "__main__":
    main()

