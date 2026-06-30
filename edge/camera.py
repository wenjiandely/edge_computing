from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class FrameSource:
    backend: str
    capture: object

    def read(self):
        if self.backend == "picamera2":
            frame = self.capture.capture_array()
            import cv2

            return True, cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return self.capture.read()

    def release(self) -> None:
        if self.backend == "picamera2":
            self.capture.stop()
            return
        self.capture.release()


def create_camera(source, width: int, height: int) -> FrameSource:
    if str(source).lower() == "picamera2":
        try:
            from picamera2 import Picamera2
        except ImportError as exc:
            raise RuntimeError("Picamera2 is not installed on this device.") from exc

        camera = Picamera2()
        config = camera.create_preview_configuration(main={"size": (width, height)})
        camera.configure(config)
        camera.start()
        return FrameSource(backend="picamera2", capture=camera)

    import cv2

    def _open_opencv_camera(camera_source) -> object | None:
        camera = cv2.VideoCapture(camera_source)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if camera.isOpened():
            return camera
        camera.release()
        return None

    camera = _open_opencv_camera(source)
    if camera is not None:
        return FrameSource(backend="opencv", capture=camera)

    fallback_sources: list[int] = []
    if isinstance(source, int) or (isinstance(source, str) and str(source).isdigit()):
        requested = int(source)
        existing_indices = sorted(
            int(path.name.replace("video", ""))
            for path in Path("/dev").glob("video*")
            if path.name.replace("video", "").isdigit()
        )
        fallback_sources = [index for index in existing_indices if 0 <= index <= 9 and index != requested]

    for fallback_source in fallback_sources:
        camera = _open_opencv_camera(fallback_source)
        if camera is not None:
            print(f"Primary camera source {source} unavailable, using fallback source {fallback_source}.", flush=True)
            return FrameSource(backend="opencv", capture=camera)

    raise RuntimeError(f"Failed to open camera source: {source}")

