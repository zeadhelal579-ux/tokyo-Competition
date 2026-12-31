"""Serve the original aggregate evaluation dashboard on loopback."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
from pathlib import Path

root = Path(__file__).resolve().parent / "public"
with ThreadingHTTPServer(("127.0.0.1", 9320), partial(SimpleHTTPRequestHandler, directory=str(root))) as server:
    print("Tokyo Model Lab — http://127.0.0.1:9320/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
