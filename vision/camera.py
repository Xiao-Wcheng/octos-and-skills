"""USB Camera capture via ffmpeg AVFoundation backend.

USB 2.0 Camera uses UYVY422 pixel format which OpenCV can't decode correctly.
ffmpeg handles the conversion reliably. Camera is at AVFoundation index 1.
"""

import subprocess
import base64
import numpy as np
import cv2

CAMERA_INDEX = "Orbbec Gemini 335 RGB Camera"  # ffmpeg device name


class Camera:
    def __init__(self, index=CAMERA_INDEX, width=640, height=480):
        self.index = index
        self.width = width
        self.height = height

    def open(self):
        pass  # ffmpeg is per-capture, no persistent session needed

    def read(self):
        """Capture a single BGR frame via ffmpeg rawvideo pipe."""
        cmd = [
            "ffmpeg", "-f", "avfoundation",
            "-framerate", "30",
            "-video_size", f"{self.width}x{self.height}",
            "-i", self.index,
            "-vframes", "1",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-"
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=10,
                              stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg capture failed: {proc.stderr.decode()[-200:]}")

        expected = self.width * self.height * 3
        if len(proc.stdout) < expected:
            raise RuntimeError(f"Short frame: {len(proc.stdout)} < {expected} bytes")

        frame = np.frombuffer(proc.stdout[:expected], dtype=np.uint8)
        return frame.reshape((self.height, self.width, 3))

    def read_jpeg_base64(self):
        """Capture a JPEG frame directly via ffmpeg (no decode/re-encode)."""
        cmd = [
            "ffmpeg", "-f", "avfoundation",
            "-framerate", "30",
            "-i", self.index,
            "-vframes", "1",
            "-f", "image2pipe",
            "-vcodec", "mjpeg",
            "-q:v", "5",
            "-"
        ]
        proc = subprocess.run(cmd, capture_output=True, timeout=10,
                              stdin=subprocess.DEVNULL)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg capture failed: {proc.stderr.decode()[-200:]}")

        return base64.b64encode(proc.stdout).decode("utf-8")

    def close(self):
        pass

    def __del__(self):
        pass
