#!/usr/bin/env python3
"""Camera preview with real-time block detection overlay.

Launched by the bridge as a background subprocess.
Uses ffmpeg subprocess for USB camera capture (UYVY422 format support).
Writes PID to /tmp/so101_camera_preview.pid for lifecycle management.
Press 'q' in the window to close, or call stop_preview tool.
"""

import os, sys, signal, atexit, subprocess

PID_FILE = "/tmp/so101_camera_preview.pid"

def cleanup_pid():
    try:
        os.remove(PID_FILE)
    except OSError:
        pass

atexit.register(cleanup_pid)

with open(PID_FILE, "w") as f:
    f.write(str(os.getpid()))

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from block_detector import detect_blocks, annotate_frame

WINDOW_NAME = "SO101 Camera Preview (q to close)"
WIDTH, HEIGHT = 640, 480
FRAME_BYTES = WIDTH * HEIGHT * 3


def main():
    # Launch ffmpeg to stream raw BGR24 frames
    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-f", "avfoundation",
            "-framerate", "30",
            "-video_size", f"{WIDTH}x{HEIGHT}",
            "-i", "Orbbec Gemini 335 RGB Camera",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-"
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WIDTH, HEIGHT)
    print(f"Camera preview started ({WIDTH}x{HEIGHT}). Press 'q' to close.", flush=True)

    buf = b""
    try:
        while True:
            # Read exactly one frame's worth of bytes
            while len(buf) < FRAME_BYTES:
                chunk = ffmpeg.stdout.read(FRAME_BYTES - len(buf))
                if not chunk:
                    print("ffmpeg stream ended.", flush=True)
                    return
                buf += chunk

            raw = buf[:FRAME_BYTES]
            buf = buf[FRAME_BYTES:]

            frame = np.frombuffer(raw, dtype=np.uint8).reshape((HEIGHT, WIDTH, 3))
            blocks = detect_blocks(frame)
            annotated = annotate_frame(frame, blocks)

            cv2.putText(annotated, f"Blocks: {len(blocks)}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(WINDOW_NAME, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        ffmpeg.terminate()
        ffmpeg.wait(timeout=3)
        cv2.destroyAllWindows()
        print("Camera preview stopped.", flush=True)


if __name__ == "__main__":
    main()
