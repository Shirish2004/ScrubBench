"""Debug snapshots of an attempt: a few camera frames per episode, accepted or not, so a run can be inspected
without recording video.

    build/debug/<date>/<task>_s<seed>_a<attempt>/<step>_<camera>.jpg     frames, every `every` control steps
    .../sheet.jpg                                                        contact sheet of the scene camera
    .../log.txt                                                          step, sub-task and events; the outcome last
"""

import time
from pathlib import Path

import numpy as np

from scrubbench import paths


class DebugFrames:
    def __init__(self, task_id, seed, attempt=0, every=40, cameras=("scene", "wrist"), root=None):
        self.every, self.cams = max(1, int(every)), tuple(cameras)
        self.dir = Path(root or paths.build_dir() / "debug" / time.strftime("%Y-%m-%d")) / f"{task_id}_s{seed}_a{attempt}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.sheet, self.lines, self.n_events = [], [], 0

    def due(self, t):
        return t % self.every == 0

    def add(self, t, images, subtask_text="", events=()):
        from PIL import Image, ImageDraw

        new = list(events)[self.n_events:]
        self.n_events = len(events)
        self.lines.append(f"{t:5d}  {subtask_text}" + ("  | " + "; ".join(f"{e[1]} {e[2]}" for e in new) if new else ""))
        for cam in self.cams:
            img = (images or {}).get(cam)
            if img is None:
                continue
            im = Image.fromarray(np.asarray(img, np.uint8))
            ImageDraw.Draw(im).text((8, 8), f"step {t}  {subtask_text}", fill=(255, 255, 0))
            im.save(self.dir / f"{t:05d}_{cam}.jpg", quality=85)
            if cam == self.cams[0]:
                self.sheet.append(im.resize((320, int(320 * im.height / im.width))))

    def close(self, summary=""):
        from PIL import Image

        if self.sheet:
            cols = 4
            w, h = self.sheet[0].size
            rows = (len(self.sheet) + cols - 1) // cols
            sheet = Image.new("RGB", (cols * w, rows * h))
            for k, im in enumerate(self.sheet):
                sheet.paste(im, ((k % cols) * w, (k // cols) * h))
            sheet.save(self.dir / "sheet.jpg", quality=85)
        (self.dir / "log.txt").write_text("\n".join(self.lines + ["", summary]) + "\n")
        return self.dir
