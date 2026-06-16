from __future__ import annotations

from dataclasses import dataclass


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

    camera = cv2.VideoCapture(source)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not camera.isOpened():
        raise RuntimeError(f"Failed to open camera source: {source}")
    return FrameSource(backend="opencv", capture=camera)

