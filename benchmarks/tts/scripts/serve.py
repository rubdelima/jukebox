"""Loopback-only listening interface with opaque media paths in blind mode."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.path = '/evaluation/index.html'
        if self.path.startswith('/media/'):
            manifest = json.loads((ROOT / 'evaluation/manifest.json').read_text())
            match = next((s for s in manifest['samples'] if s['id'] == self.path.removeprefix('/media/')), None)
            if match is None:
                self.send_error(404)
                return
            self.path = '/' + match['audio']
        return super().do_GET()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8877)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), partial(Handler, directory=str(ROOT)))
    print(f'Abra http://127.0.0.1:{args.port} — Ctrl+C para encerrar', flush=True)
    server.serve_forever()
