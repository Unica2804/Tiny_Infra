"""Minimal Prometheus-style metrics without an extra dependency."""

import threading
from collections import defaultdict


class _Summary:
    def __init__(self):
        self.count = 0
        self.total = 0.0

    def observe(self, value: float):
        self.count += 1
        self.total += value


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self.requests: dict[tuple[str, str], int] = defaultdict(int)
        self.duration: dict[str, _Summary] = defaultdict(_Summary)
        self.ttft: _Summary = _Summary()
        self.tokens = 0

    def record_request(self, endpoint: str, status: str, seconds: float, ttft: float | None = None):
        with self._lock:
            self.requests[(endpoint, status)] += 1
            self.duration[endpoint].observe(seconds)
            if ttft is not None:
                self.ttft.observe(ttft)

    def record_tokens(self, n: int):
        with self._lock:
            self.tokens += n

    def render(self, scheduler=None) -> str:
        lines = [
            "# HELP tinyinfra_requests_total HTTP requests by endpoint and status.",
            "# TYPE tinyinfra_requests_total counter",
        ]
        for (endpoint, status), n in sorted(self.requests.items()):
            lines.append(f'tinyinfra_requests_total{{endpoint="{endpoint}",status="{status}"}} {n}')

        lines += [
            "# HELP tinyinfra_request_duration_seconds Request duration by endpoint.",
            "# TYPE tinyinfra_request_duration_seconds summary",
        ]
        for endpoint, s in sorted(self.duration.items()):
            lines.append(f'tinyinfra_request_duration_seconds_count{{endpoint="{endpoint}"}} {s.count}')
            lines.append(f'tinyinfra_request_duration_seconds_sum{{endpoint="{endpoint}"}} {s.total:.6f}')

        lines += [
            "# HELP tinyinfra_ttft_seconds Time to first token.",
            "# TYPE tinyinfra_ttft_seconds summary",
            f"tinyinfra_ttft_seconds_count {self.ttft.count}",
            f"tinyinfra_ttft_seconds_sum {self.ttft.total:.6f}",
            "# HELP tinyinfra_tokens_generated_total Tokens emitted by the engine.",
            "# TYPE tinyinfra_tokens_generated_total counter",
            f"tinyinfra_tokens_generated_total "
            f"{scheduler.total_generated_tokens if scheduler is not None else self.tokens}",
        ]

        if scheduler is not None:
            active = sum(1 for r in scheduler.active_slots if r is not None)
            lines += [
                "# HELP tinyinfra_active_sequences Requests occupying a batch slot.",
                "# TYPE tinyinfra_active_sequences gauge",
                f"tinyinfra_active_sequences {active}",
                "# HELP tinyinfra_queue_depth Requests waiting for a slot.",
                "# TYPE tinyinfra_queue_depth gauge",
                f"tinyinfra_queue_depth {scheduler.requests_queue.qsize()}",
            ]
        return "\n".join(lines) + "\n"


METRICS = Metrics()
