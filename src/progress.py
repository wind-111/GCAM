from __future__ import annotations

from time import perf_counter


class ProgressLogger:
    """Small console logger for long point-cloud processing steps."""

    LEVELS = {"quiet": 0, "info": 1, "debug": 2}

    def __init__(self, level: str = "info", interval: float = 5.0, percent_step: float = 20.0) -> None:
        self.level = self.LEVELS.get(str(level).lower(), 1)
        self.interval = max(float(interval), 0.1)
        self.percent_step = min(max(float(percent_step), 1.0), 100.0)
        self.start_time = perf_counter()
        self._last_progress: dict[str, float] = {}
        self._next_progress_percent: dict[str, float] = {}

    def info(self, message: str) -> None:
        if self.level >= 1:
            print(f"[info +{self.elapsed()}] {message}", flush=True)

    def debug(self, message: str) -> None:
        if self.level >= 2:
            print(f"[debug +{self.elapsed()}] {message}", flush=True)

    def progress(
        self,
        key: str,
        current: int,
        total: int,
        message: str,
        force: bool = False,
    ) -> None:
        if self.level < 1:
            return
        if total > 0:
            percent = 100.0 * min(max(current, 0), total) / total
            done = current >= total
            next_percent = self._next_progress_percent.get(key, self.percent_step)
            if not done and percent < next_percent:
                return
            self._next_progress_percent[key] = (int(percent // self.percent_step) + 1) * self.percent_step
            print(
                f"[progress +{self.elapsed()}] {message}: {current}/{total} ({percent:.1f}%)",
                flush=True,
            )
        else:
            now = perf_counter()
            last = self._last_progress.get(key, 0.0)
            if not force and now - last < self.interval:
                return
            self._last_progress[key] = now
            print(f"[progress +{self.elapsed()}] {message}: {current}", flush=True)

    def elapsed(self) -> str:
        return f"{perf_counter() - self.start_time:.1f}s"
