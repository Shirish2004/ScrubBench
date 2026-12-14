import shutil
import subprocess
from pathlib import Path

import numpy as np

from scrubbench import paths


def ffmpeg_bin():
    local = paths.ROOT / ".pixi" / "envs" / "default" / "bin" / "ffmpeg"
    return str(local) if local.exists() else shutil.which("ffmpeg")


class VideoWriter:
    def __init__(self, path, fps, size, crf=20):
        self.path = Path(path)
        self.w, self.h = size
        self.n = 0
        exe = ffmpeg_bin()
        if exe:
            self.proc = subprocess.Popen(
                [exe, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.w}x{self.h}",
                 "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                 "-pix_fmt", "yuv420p", "-g", "2", "-movflags", "+faststart", str(self.path)],
                stdin=subprocess.PIPE, env={"LD_LIBRARY_PATH": str(Path(exe).parent.parent / "lib")})
            self.cv = None
        else:
            import cv2

            self.proc = None
            self.cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))

    def write(self, rgb):
        rgb = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
        if self.proc:
            self.proc.stdin.write(rgb.tobytes())
        else:
            self.cv.write(rgb[..., ::-1])
        self.n += 1

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv:
            self.cv.release()
        return self.n


def read_frames(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f[..., ::-1])
    cap.release()
    return frames
