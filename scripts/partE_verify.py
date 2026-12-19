import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from src.paths import DOCS
from src.reporting import markdown_table, write_report


def verify(arguments, expected=0):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    result = subprocess.run([sys.executable, *arguments], text=True, encoding="utf-8",
                            capture_output=True, env=env, check=False)
    if result.returncode != expected:
        raise RuntimeError(f"{' '.join(arguments)} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return result.stdout.strip()


def shell_block(command, output, status=0):
    return f"```text\n$ python {' '.join(command)}\n{output}\nexit status: {status}\n```"


def uvicorn_health():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port), "--no-access-log"]
    opener = build_opener(ProxyHandler({}))
    with tempfile.TemporaryFile() as server_log:
        server = subprocess.Popen([sys.executable, *args], stdout=server_log, stderr=server_log)
        try:
            deadline = time.monotonic() + 30
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    with opener.open(f"http://127.0.0.1:{port}/health", timeout=1) as reply:
                        data = reply.read().decode()
                        assert reply.status == 200 and json.loads(data) == {"status": "ok"}
                        return f"```text\n$ python {' '.join(args)}\nGET /health -> {reply.status} {data}\n```"
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(.1)
        finally:
            if server.poll() is None:
                server.terminate()
            server.wait(timeout=10)
        server_log.seek(0)
        raise RuntimeError("Uvicorn health check failed\n" + server_log.read().decode(errors="replace"))


def main():
    api_args = ["-m", "tests.api_checks"]
    gate_args = ["-m", "mlops.pipeline_gates"]
    api = verify(api_args)
    pass_run = verify(gate_args)
    failure = verify([*gate_args, "--demo-failure"], expected=1)
    assert "Constant features: promo_used" in failure
    lines = verify([*api_args, "--simulate"]).splitlines()
    metrics = json.loads(lines[0])
    assert len(lines[1:]) == 20 and metrics["predictions"] == 200
    percentiles = markdown_table(["Metric", "Milliseconds"],
                                 [(key.removesuffix("_ms"), f"{value:.3f}") for key, value in metrics.items()
                                  if key.endswith("_ms")])
    uvicorn = uvicorn_health()
    write_report(
        DOCS / "verification_log.md",
        "# Verification log",
        "Commands were run from the repository root using the pinned Python environment. The load sample contains "
        "100 ETA and 100 cancellation requests through FastAPI TestClient.",
        "## API parity and guards",
        shell_block(api_args, api),
        "## Release gates",
        shell_block(gate_args, pass_run),
        shell_block([*gate_args, "--demo-failure"], failure, 1),
        "The default minimum minority share is 5%. It is configurable because a legitimately rare business event "
        "can fall below the default without a data defect.",
        "## Prediction monitoring",
        f"Counters are {metrics['predictions']} requests and {metrics['errors']} errors. "
        f"The last-100 cancel alert gauge is {metrics['cancel_flag_share_last_100']:.1%}.",
        percentiles,
        "P99 exposes delays affecting the slowest requests, which average latency can hide.",
        "```jsonl\n" + "\n".join(lines[1:]) + "\n```",
        "## Local Uvicorn",
        uvicorn,
    )
    print(f"API parity, both gate runs, Uvicorn health and 200 monitored requests verified. "
          f"P99 {metrics['P99_ms']:.3f} ms.")


if __name__ == "__main__":
    main()
