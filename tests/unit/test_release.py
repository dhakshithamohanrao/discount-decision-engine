"""A version that does not answer correctly must stop the release."""

import importlib.util
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "infra" / "check_health.py"
spec = importlib.util.spec_from_file_location("check_health", SCRIPT)
assert spec and spec.loader
health = importlib.util.module_from_spec(spec)
spec.loader.exec_module(health)


@pytest.fixture
def server():
    """A small web server whose answer the test can change."""
    answer = {"status": 200, "body": '{"status": "ok"}'}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(answer["status"])
            self.end_headers()
            self.wfile.write(answer["body"].encode())

        def log_message(self, *_):
            pass

    web = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{web.server_port}/health", answer
    web.shutdown()


def test_a_healthy_version_passes(server):
    url, answer = server
    assert health.wait(url, minutes=0.01)
    answer["body"] = "ok"  # Streamlit answers with plain text
    assert health.wait(url, minutes=0.01)


@pytest.mark.parametrize("status, body", [(500, '{"status": "ok"}'), (200, '{"status": "bad"}')])
def test_a_failed_health_check_stops_the_release(server, status, body):
    url, answer = server
    answer.update(status=status, body=body)
    command = [sys.executable, str(SCRIPT), url, "--minutes", "0.01"]
    done = subprocess.run(command, capture_output=True, text=True)
    assert done.returncode == 1
    assert "did not become healthy" in done.stderr


def test_a_version_that_never_starts_fails():
    assert not health.wait("http://127.0.0.1:9/health", minutes=0.001)
