import subprocess
import threading
import time
from collections import deque


class GpuGovernor:
    def __init__(self, target=85.0, ceiling=90.0, period=1.0, enabled=True):
        self.target, self.ceiling, self.period = target, ceiling, period
        self.util = deque(maxlen=10)
        self.mem = deque(maxlen=10)
        self.throttled_s = 0.0
        self.enabled = enabled
        self._stop = threading.Event()
        if enabled:
            threading.Thread(target=self._poll, daemon=True).start()

    def _poll(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                      "--format=csv,noheader,nounits", "-i", "0"],
                                     capture_output=True, text=True, timeout=5).stdout.split(",")
                u, used, total = (float(x) for x in out[:3])
                self.util.append(u)
                self.mem.append(100.0 * used / total)
            except Exception:
                pass
            time.sleep(self.period)

    def stats(self):
        mean = lambda d: sum(d) / len(d) if d else 0.0
        return {"gpu_util": mean(self.util), "gpu_mem": mean(self.mem), "throttle_s": self.throttled_s}

    def throttle(self):
        if not self.enabled or not self.util:
            return 0.0
        s = self.stats()
        over = max(s["gpu_util"] - self.target, 0.0) + 3 * max((self.util[-1] if self.util else 0) - self.ceiling, 0.0)
        if over <= 0:
            return 0.0
        dt = min(0.002 * over, 0.2)
        time.sleep(dt)
        self.throttled_s += dt
        return dt

    def close(self):
        self._stop.set()
