import sys
import time

SYMBOLS = {"start": "→", "done": "✓", "up": "↑", "down": "↓", "warn": "⚠", "info": "·", "fail": "✗"}


def log(kind, msg):
    print(f"{time.strftime('%H:%M:%S')} {SYMBOLS.get(kind, kind)} {msg}", file=sys.stderr, flush=True)
