"""Concurrency stress checks for the serving API, using the small Qwen model.

Run:  .venv/bin/python scripts/stress_serve.py
Exits non-zero on any failed check.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

os.environ.update(
    TINYINFRA_MODEL=os.path.join(REPO, "weights", "qwen"),
    TINYINFRA_WARMUP="0",
    TINYINFRA_MAX_SEQ_LEN="256",
    TINYINFRA_MAX_QUEUE="2",
    TINYINFRA_CUDA_GRAPHS="0",
    TINYINFRA_RATE_LIMIT="0",
)
os.environ.pop("TINYINFRA_API_KEY", None)
os.environ.pop("TINYINFRA_GPU_LAYERS", None)

from fastapi.testclient import TestClient  # noqa: E402

from tinyinfra.api.security import RateLimiter  # noqa: E402
from tinyinfra.api.server import app  # noqa: E402

PAYLOAD = {"messages": [{"role": "user", "content": "Hi"}], "max_new_tokens": 2,
           "temperature": 0, "stream": False}
failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        failures.append(name)


def run_many(client, fn, n, workers=8):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, range(n)))


def main():
    with TestClient(app) as client:
        # 1. concurrent generation: only 200/429, never 500, and the engine survives
        def one_gen(i):
            return client.post("/generate", json=PAYLOAD).status_code

        codes = run_many(client, one_gen, 16)
        check("concurrent generation statuses", set(codes) <= {200, 429}, str(sorted(set(codes))))
        check("some requests admitted", 200 in codes, f"200 x{codes.count(200)}")
        check("server healthy after load", client.get("/readyz").status_code == 200)

        # 2. auth: bad/missing keys are 401, good key is accepted
        os.environ["TINYINFRA_API_KEY"] = "secret"
        try:
            bad = run_many(client, lambda i: client.get("/v1/models").status_code, 10)
            good = run_many(
                client,
                lambda i: client.get(
                    "/v1/models", headers={"Authorization": "Bearer secret"}
                ).status_code,
                10,
            )
        finally:
            os.environ.pop("TINYINFRA_API_KEY")
        check("missing key -> 401", set(bad) == {401}, str(sorted(set(bad))))
        check("valid key -> 200", set(good) == {200}, str(sorted(set(good))))

        # 3. rate limiting: exactly `limit` requests pass per window
        app.state.rate_limiter = RateLimiter(3, window=60)
        try:
            limited = run_many(client, lambda i: client.get("/v1/models").status_code, 10)
        finally:
            app.state.rate_limiter = None
        check("rate limit allows exactly 3", limited.count(200) == 3, f"200 x{limited.count(200)}")
        check("rate limit rejects the rest", limited.count(429) == 7, f"429 x{limited.count(429)}")

        # 4. exception mapping
        too_long = "x " * 400
        cases = {
            "invalid body -> 422": client.post("/generate", json={"messages": "bad"}).status_code == 422,
            "overlong prompt -> 400": client.post(
                "/generate",
                json={"messages": [{"role": "user", "content": too_long}],
                      "max_new_tokens": 1, "stream": False},
            ).status_code == 400,
        }
        sched = app.state.scheduler
        sched.draining = True
        try:
            cases["draining -> 503"] = client.post("/generate", json=PAYLOAD).status_code == 503
            cases["readiness while draining -> 503"] = client.get("/readyz").status_code == 503
        finally:
            sched.draining = False
        for name, ok in cases.items():
            check(name, ok)

        # 5. OpenAI streaming still terminates with [DONE] under the same load
        with client.stream("POST", "/v1/chat/completions",
                           json={**PAYLOAD, "max_tokens": 2, "stream": True}) as r:
            lines = [line for line in r.iter_lines() if line.startswith("data: ")]
        check("OpenAI stream terminates", lines[-1] == "data: [DONE]", f"{len(lines)} chunks")

        # 6. server is idle and healthy afterwards
        import time
        deadline = time.time() + 10
        while not app.state.scheduler.is_idle() and time.time() < deadline:
            time.sleep(0.05)
        check("scheduler idle after stress", app.state.scheduler.is_idle())
        check("queues fully drained", app.state.scheduler.requests_queue.empty())

    print(f"\n{'ALL PASSED' if not failures else 'FAILURES: ' + ', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
