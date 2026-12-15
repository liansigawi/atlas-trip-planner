"""Run Atlas locally: the page and the /api/* functions on one port, no Vercel needed.

    python scripts/dev_server.py              # then open http://127.0.0.1:3000
    python scripts/dev_server.py --port 8080

Vercel runs each api/<name>.py as its own function whose `handler` class is a
BaseHTTPRequestHandler. This server reads the request line, then hands the connection to
that same class, so the endpoint code runs unmodified. Only index.html is served as a
file, so .env and the source tree are never reachable from the browser.

For local use only: it listens on 127.0.0.1, has no 300-second cap, and one process
serves every request.
"""
import argparse
import importlib
import os
import pathlib
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")          # before any agent module reads the environment
except ImportError:
    pass

INDEX = ROOT / "index.html"
ENDPOINTS = {"execute", "agent_info", "team_info", "model_architecture"}


class Router(BaseHTTPRequestHandler):
    def parse_request(self):
        if not super().parse_request():
            return False
        path = self.path.split("?", 1)[0]
        name = path[len("/api/"):].strip("/") if path.startswith("/api/") else None
        if name in ENDPOINTS:
            # The request line and headers are parsed; the endpoint's own class takes over
            # from here, as it would on Vercel. Each connection carries one request (HTTP/1.0),
            # so the swap never outlives it.
            self.__class__ = importlib.import_module(f"api.{name}").handler
        return True

    def do_GET(self):
        if self.path.split("?", 1)[0] not in ("/", "/index.html"):
            return self.send_error(404)
        body = INDEX.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _status():
    """One line per service: configured or not. Never prints a secret, ASCII only."""
    def has(*names):
        return any((os.environ.get(n) or "").strip() for n in names)
    rows = [
        ("LLM", has("LLM_API_KEY", "LLMOD_API_KEY") and has("LLM_BASE_URL", "LLMOD_BASE_URL")
         and has("LLM_MODEL", "LLMOD_MODEL"), "required: every turn fails without it"),
        ("Geoapify", has("GEOAPIFY_API_KEY"), "maps and opening hours are sample data"),
        ("Tavily", has("TAVILY_API_KEY"), "web search and prices are sample data"),
        ("Supabase", has("SUPABASE_URL") and has("SUPABASE_SERVICE_KEY", "SUPABASE_ANON_KEY"),
         "a follow-up re-plans the trip instead of editing it"),
    ]
    for name, ok, without in rows:
        print(f"  {name:<9} {'set' if ok else 'NOT SET - ' + without}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=3000)
    args = ap.parse_args()
    importlib.import_module("api.execute")     # fail now on a missing dependency, not mid-chat
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Router)
    print(f"Atlas running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    _status()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
