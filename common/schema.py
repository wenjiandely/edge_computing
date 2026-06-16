from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def as_int(self) -> tuple[int, int, int, int]:
        return (int(self.x1), int(self.y1), int(self.x2), int(self.y2))

    def to_dict(self) -> dict[str, float]:
        return {"x1": self.x1, "y1": self.y1, "x2": self.x2, "y2": self.y2}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Box":
        return cls(
            x1=float(payload["x1"]),
            y1=float(payload["y1"]),
            x2=float(payload["x2"]),
            y2=float(payload["y2"]),
        )


@dataclass
class Detection:
    cls: str
    conf: float
    box: Box
    source: str = "edge"
    track_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cls": self.cls,
            "conf": self.conf,
            "box": self.box.to_dict(),
            "source": self.source,
            "track_id": self.track_id,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Detection":
        return cls(
            cls=str(payload["cls"]),
            conf=float(payload["conf"]),
            box=Box.from_dict(payload["box"]),
            source=str(payload.get("source", "edge")),
            track_id=payload.get("track_id"),
        )


@dataclass
class PPEStatus:
    track_id: int
    person_box: Box
    helmet_ok: bool
    vest_ok: bool
    head_seen: bool
    risk_level: str
    reasons: list[str] = field(default_factory=list)
    consecutive_missing_helmet: int = 0
    consecutive_missing_vest: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "person_box": self.person_box.to_dict(),
            "helmet_ok": self.helmet_ok,
            "vest_ok": self.vest_ok,
            "head_seen": self.head_seen,
            "risk_level": self.risk_level,
            "reasons": list(self.reasons),
            "consecutive_missing_helmet": self.consecutive_missing_helmet,
            "consecutive_missing_vest": self.consecutive_missing_vest,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PPEStatus":
        return cls(
            track_id=int(payload["track_id"]),
            person_box=Box.from_dict(payload["person_box"]),
            helmet_ok=bool(payload["helmet_ok"]),
            vest_ok=bool(payload["vest_ok"]),
            head_seen=bool(payload["head_seen"]),
            risk_level=str(payload["risk_level"]),
            reasons=list(payload.get("reasons", [])),
            consecutive_missing_helmet=int(payload.get("consecutive_missing_helmet", 0)),
            consecutive_missing_vest=int(payload.get("consecutive_missing_vest", 0)),
        )


@dataclass
class FrameStats:
    frame_id: int
    timestamp: float
    infer_ms: float
    roundtrip_ms: Optional[float] = None
    blur_score: Optional[float] = None
    offload_ratio: float = 0.0
    route_reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "infer_ms": self.infer_ms,
            "roundtrip_ms": self.roundtrip_ms,
            "blur_score": self.blur_score,
            "offload_ratio": self.offload_ratio,
            "route_reasons": list(self.route_reasons),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FrameStats":
        return cls(
            frame_id=int(payload["frame_id"]),
            timestamp=float(payload["timestamp"]),
            infer_ms=float(payload["infer_ms"]),
            roundtrip_ms=float(payload["roundtrip_ms"]) if payload.get("roundtrip_ms") is not None else None,
            blur_score=float(payload["blur_score"]) if payload.get("blur_score") is not None else None,
            offload_ratio=float(payload.get("offload_ratio", 0.0)),
            route_reasons=list(payload.get("route_reasons", [])),
        )


@dataclass
class InferenceResult:
    frame_id: int
    route: str
    detections: list[Detection]
    ppe: list[PPEStatus]
    stats: FrameStats
    model_name: str = ""
    device: str = ""
    degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "route": self.route,
            "detections": [item.to_dict() for item in self.detections],
            "ppe": [item.to_dict() for item in self.ppe],
            "stats": self.stats.to_dict(),
            "model_name": self.model_name,
            "device": self.device,
            "degraded": self.degraded,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "InferenceResult":
        return cls(
            frame_id=int(payload["frame_id"]),
            route=str(payload["route"]),
            detections=[Detection.from_dict(item) for item in payload.get("detections", [])],
            ppe=[PPEStatus.from_dict(item) for item in payload.get("ppe", [])],
            stats=FrameStats.from_dict(payload["stats"]),
            model_name=str(payload.get("model_name", "")),
            device=str(payload.get("device", "")),
            degraded=bool(payload.get("degraded", False)),
        )

