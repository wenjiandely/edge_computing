from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    model_path: str
    imgsz: int
    conf: float
    device: str
    half: bool = False
    class_whitelist: list[str] = field(default_factory=list)


@dataclass
class RoutingConfig:
    edge_confidence_threshold: float
    min_blur_score: float
    min_small_object_area_ratio: float
    periodic_sample_rate: int
    risk_first_review: bool
    cloud_timeout_ms: int
    person_overlap_iou: float
    jpeg_quality: int


@dataclass
class AlertConfig:
    consecutive_missing_frames: int
    enable_gpio: bool = False
    led_pin: int = 18
    buzzer_pin: int = 23


@dataclass
class UIConfig:
    fullscreen: bool
    font_scale: float
    box_thickness: int
    enabled: bool = True
    show_fps: bool = True


@dataclass
class RuntimeConfig:
    camera_source: Any
    frame_width: int
    frame_height: int
    save_hard_samples: bool = True
    hard_sample_dir: str = "artifacts/hard_samples"
    max_hard_samples: int = 0
    max_hard_sample_mb: int = 0
    async_cloud_offload: bool = False


@dataclass
class NetworkConfig:
    bind_host: str
    bind_port: int
    cloud_base_url: str


@dataclass
class StreamConfig:
    enabled: bool = False
    bind_host: str = "0.0.0.0"
    bind_port: int = 8081
    jpeg_quality: int = 80


@dataclass
class PPEConfig:
    person_class: str
    helmet_class: str
    vest_class: str
    head_class: str
    tools_class: str


@dataclass
class ProfileConfig:
    scenario_name: str
    edge_model: ModelConfig
    cloud_model: ModelConfig
    routing: RoutingConfig
    alert: AlertConfig
    ui: UIConfig
    runtime: RuntimeConfig
    network: NetworkConfig
    stream: StreamConfig
    ppe: PPEConfig


def _require(mapping: dict[str, Any], key: str) -> Any:
    if key not in mapping:
        raise KeyError(f"Missing required config key: {key}")
    return mapping[key]


def load_profile(path: str | Path) -> ProfileConfig:
    profile_path = Path(path)
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to load profile files. Install dependencies with `pip install -r requirements.txt`."
        ) from exc

    with profile_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    edge_model = raw["edge_model"]
    cloud_model = raw["cloud_model"]
    routing = raw["routing"]
    alert = raw["alert"]
    ui = raw["ui"]
    runtime = raw["runtime"]
    network = raw["network"]
    stream = raw.get("stream", {})
    ppe = raw["ppe"]

    return ProfileConfig(
        scenario_name=str(_require(raw, "scenario_name")),
        edge_model=ModelConfig(
            model_path=str(_require(edge_model, "model_path")),
            imgsz=int(_require(edge_model, "imgsz")),
            conf=float(_require(edge_model, "conf")),
            device=str(_require(edge_model, "device")),
            half=bool(edge_model.get("half", False)),
            class_whitelist=list(edge_model.get("class_whitelist", [])),
        ),
        cloud_model=ModelConfig(
            model_path=str(_require(cloud_model, "model_path")),
            imgsz=int(_require(cloud_model, "imgsz")),
            conf=float(_require(cloud_model, "conf")),
            device=str(_require(cloud_model, "device")),
            half=bool(cloud_model.get("half", False)),
            class_whitelist=list(cloud_model.get("class_whitelist", [])),
        ),
        routing=RoutingConfig(
            edge_confidence_threshold=float(_require(routing, "edge_confidence_threshold")),
            min_blur_score=float(_require(routing, "min_blur_score")),
            min_small_object_area_ratio=float(_require(routing, "min_small_object_area_ratio")),
            periodic_sample_rate=int(_require(routing, "periodic_sample_rate")),
            risk_first_review=bool(_require(routing, "risk_first_review")),
            cloud_timeout_ms=int(_require(routing, "cloud_timeout_ms")),
            person_overlap_iou=float(_require(routing, "person_overlap_iou")),
            jpeg_quality=int(_require(routing, "jpeg_quality")),
        ),
        alert=AlertConfig(
            consecutive_missing_frames=int(_require(alert, "consecutive_missing_frames")),
            enable_gpio=bool(alert.get("enable_gpio", False)),
            led_pin=int(alert.get("led_pin", 18)),
            buzzer_pin=int(alert.get("buzzer_pin", 23)),
        ),
        ui=UIConfig(
            fullscreen=bool(_require(ui, "fullscreen")),
            font_scale=float(_require(ui, "font_scale")),
            box_thickness=int(_require(ui, "box_thickness")),
            enabled=bool(ui.get("enabled", True)),
            show_fps=bool(ui.get("show_fps", True)),
        ),
        runtime=RuntimeConfig(
            camera_source=runtime.get("camera_source", 0),
            frame_width=int(_require(runtime, "frame_width")),
            frame_height=int(_require(runtime, "frame_height")),
            save_hard_samples=bool(runtime.get("save_hard_samples", True)),
            hard_sample_dir=str(runtime.get("hard_sample_dir", "artifacts/hard_samples")),
            max_hard_samples=int(runtime.get("max_hard_samples", 0)),
            max_hard_sample_mb=int(runtime.get("max_hard_sample_mb", 0)),
            async_cloud_offload=bool(runtime.get("async_cloud_offload", False)),
        ),
        network=NetworkConfig(
            bind_host=str(_require(network, "bind_host")),
            bind_port=int(_require(network, "bind_port")),
            cloud_base_url=str(_require(network, "cloud_base_url")),
        ),
        stream=StreamConfig(
            enabled=bool(stream.get("enabled", False)),
            bind_host=str(stream.get("bind_host", "0.0.0.0")),
            bind_port=int(stream.get("bind_port", 8081)),
            jpeg_quality=int(stream.get("jpeg_quality", 80)),
        ),
        ppe=PPEConfig(
            person_class=str(_require(ppe, "person_class")),
            helmet_class=str(_require(ppe, "helmet_class")),
            vest_class=str(_require(ppe, "vest_class")),
            head_class=str(_require(ppe, "head_class")),
            tools_class=str(_require(ppe, "tools_class")),
        ),
    )
