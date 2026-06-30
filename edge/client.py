from __future__ import annotations

import json
import time

import cv2
import httpx

from common.schema import InferenceResult


class CloudInferenceClient:
    def __init__(self, base_url: str, timeout_ms: int = 500) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout_ms / 1000.0
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "CloudInferenceClient":
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def infer(self, frame_id: int, timestamp: float, frame, edge_summary: dict, jpeg_quality: int) -> InferenceResult:
        if self._client is None:
            raise RuntimeError("CloudInferenceClient must be used as an async context manager.")

        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode frame before cloud offload.")

        payload = {
            "frame_id": str(frame_id),
            "timestamp": f"{timestamp:.6f}",
            "edge_summary": json.dumps(edge_summary, ensure_ascii=False),
        }
        files = {"image": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

        start = time.perf_counter()
        response = await self._client.post("/infer", data=payload, files=files)
        response.raise_for_status()
        result = InferenceResult.from_dict(response.json())
        result.stats.roundtrip_ms = (time.perf_counter() - start) * 1000.0
        return result

    def infer_blocking(
        self,
        frame_id: int,
        timestamp: float,
        frame,
        edge_summary: dict,
        jpeg_quality: int,
    ) -> InferenceResult:
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        if not ok:
            raise RuntimeError("Failed to encode frame before cloud offload.")

        payload = {
            "frame_id": str(frame_id),
            "timestamp": f"{timestamp:.6f}",
            "edge_summary": json.dumps(edge_summary, ensure_ascii=False),
        }
        files = {"image": ("frame.jpg", encoded.tobytes(), "image/jpeg")}

        start = time.perf_counter()
        with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
            response = client.post("/infer", data=payload, files=files)
            response.raise_for_status()
            result = InferenceResult.from_dict(response.json())
        result.stats.roundtrip_ms = (time.perf_counter() - start) * 1000.0
        return result

