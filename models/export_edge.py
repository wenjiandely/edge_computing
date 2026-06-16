from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an Ultralytics detection model for Raspberry Pi edge deployment.")
    parser.add_argument("--weights", required=True, help="Path to the source YOLO weights.")
    parser.add_argument("--imgsz", type=int, default=416, help="Inference image size.")
    parser.add_argument("--output-dir", default="weights/exported", help="Directory used by Ultralytics export.")
    parser.add_argument("--format", default="ncnn", choices=["ncnn", "onnx", "engine"], help="Export format.")
    parser.add_argument("--half", action="store_true", help="Use half precision when the backend supports it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics is not installed. Run `pip install -r requirements.txt`.") from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    exported = model.export(
        format=args.format,
        imgsz=args.imgsz,
        half=args.half,
        project=str(output_dir),
        name=Path(args.weights).stem,
    )
    print(exported)


if __name__ == "__main__":
    main()

