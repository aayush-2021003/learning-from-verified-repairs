"""Local-only trace API, accessible on a rented GPU through SSH port forwarding."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

from .runner import episode


def serve(backend, host="127.0.0.1", port=8000, max_retries=2):
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, value):
            data = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok", "model": backend.info})
            else:
                self.send_json(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/repair":
                self.send_json(404, {"error": "Unknown route"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 1_000_000:
                    raise ValueError("Provide a JSON request smaller than 1 MB")
                body = json.loads(self.rfile.read(length))
                if "expected" in body:
                    raise ValueError("The inference endpoint does not accept expected answers")
                if not isinstance(body.get("query"), str) or not isinstance(body.get("tools"), list):
                    raise ValueError("query (string) and tools (array) are required")
                with lock:
                    trace = episode(body["query"], body["tools"], backend,
                                    policy=body.get("policy", "adaptive"), max_retries=max_retries,
                                    seed=int(body.get("seed", 42)))
                self.send_json(200, trace)
            except (ValueError, KeyError, TypeError) as exc:
                self.send_json(400, {"error": str(exc)})

    print(f"Serving http://{host}:{port}; routes: GET /health, POST /repair", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
