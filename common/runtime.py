from __future__ import annotations

import time
from pathlib import Path

from common.config import ModelConfig
from common.schema import Box, Detection


class UltralyticsDetectorRuntime:
    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.model_name = Path(config.model_path).name
        self.device = config.device
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Ultralytics is not installed. Run `pip install -r requirements.txt` first."
            ) from exc

        self._model = YOLO(self.config.model_path)

    def infer(self, image) -> tuple[list[Detection], float]:
        self._load()
        start = time.perf_counter()
        results = self._model.predict(
            source=image,
            imgsz=self.config.imgsz,
            conf=self.config.conf,
            device=self.config.device,
            half=self.config.half,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        parsed: list[Detection] = []
        names = results[0].names
        whitelist = set(self.config.class_whitelist)
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            cls_name = str(names[cls_id])
            if whitelist and cls_name not in whitelist:
                continue
            xyxy = box.xyxy[0].tolist()
            parsed.append(
                Detection(
                    cls=cls_name,
                    conf=float(box.conf[0].item()),
                    box=Box(x1=xyxy[0], y1=xyxy[1], x2=xyxy[2], y2=xyxy[3]),
                )
            )

        if results and getattr(results[0], "speed", None):
            elapsed_ms = float(results[0].speed.get("inference", elapsed_ms))
        return parsed, elapsed_ms

