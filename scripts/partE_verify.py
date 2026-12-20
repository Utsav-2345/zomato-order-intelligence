import argparse
import json
import os
import shutil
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


def container_check(require_docker):
    if not shutil.which("docker"):
        if require_docker:
            raise RuntimeError("Docker CLI is required and was not found on PATH.")
        return "Docker is unavailable on this machine. The slim Dockerfile is included and the API was verified locally with Uvicorn."
    build = ["docker", "build", "--quiet", "-t", "order-intelligence-capstone", "."]
    run = ["docker", "run", "-d", "--rm", "-p", "127.0.0.1::8000", "order-intelligence-capstone"]
    connection_test = subprocess.run(["docker", "info", "--format", "{{.OSType}}"], capture_output=True, text=True)
    if connection_test.returncode or connection_test.stdout.strip() != "linux":
        if require_docker:
            raise RuntimeError(f"A running Linux Docker engine is required. {connection_test.stderr.strip()}")
        return "The Linux Docker engine is unavailable. The API was verified locally with Uvicorn."
    image = subprocess.check_output(build, text=True).strip()
    container = subprocess.check_output(run, text=True).strip()
    try:
        port = subprocess.check_output(["docker", "port", container, "8000/tcp"], text=True).strip().split(":")[-1]
        opener = build_opener(ProxyHandler({}))
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                with opener.open(f"{base_url}/health", timeout=2) as reply:
                    data = reply.read().decode()
                    assert reply.status == 200 and json.loads(data) == {"status": "ok"}
                checks = verify(["-m", "tests.api_checks", "--base-url", base_url])
                return (f"```text\n$ {' '.join(build)}\n{image}\n$ {' '.join(run)}\n"
                        f"GET /health -> 200 {data}\n{checks}\n```")
            except (URLError, TimeoutError, ConnectionError):
                time.sleep(.2)
        raise RuntimeError("The container did not return a healthy response")
    finally:
        subprocess.run(["docker", "stop", container], capture_output=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-docker", action="store_true", help="Fail verification if a Linux Docker engine is unavailable.")
    args = parser.parse_args()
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
    container = container_check(args.require_docker)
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
        "## Container",
        container,
    )
    print(f"API parity, both gate runs, Uvicorn health and 200 monitored requests verified. "
          f"P99 {metrics['P99_ms']:.3f} ms.")


if __name__ == "__main__":
    main()
