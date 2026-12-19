import json
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

import numpy as np

LOG_PATH = Path("logs/predictions.jsonl")


class PredictionMonitor:
    def __init__(self, path=LOG_PATH):
        self.path = path
        self.lock = Lock()
        self.total = 0
        self.errors = 0
        self.recent_flags = deque(maxlen=100)
        self.latencies = deque(maxlen=10_000)

    def record(self, endpoint, version, prediction, confidence, latency_ms, status_code):
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_version": version, "endpoint": endpoint, "prediction": prediction,
            "confidence": confidence, "latency_ms": round(latency_ms, 3), "status_code": status_code,
        }
        with self.lock:
            self.total += 1
            self.errors += int(status_code >= 400)
            self.latencies.append(latency_ms)
            if endpoint == "/predict/cancel-risk" and prediction is not None:
                self.recent_flags.append(prediction["flag"])
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(entry, allow_nan=False, separators=(",", ":")) + "\n")

    def snapshot(self):
        with self.lock:
            latencies = list(self.latencies)
            flags = list(self.recent_flags)
            metrics = {"predictions": self.total, "errors": self.errors,
                       "cancel_flag_share_last_100": sum(flags) / len(flags) if flags else 0.0}
        for percentile in (50, 95, 99):
            metrics[f"P{percentile}_ms"] = float(np.percentile(latencies, percentile)) if latencies else 0.0
        return metrics
