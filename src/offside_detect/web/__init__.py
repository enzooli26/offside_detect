"""Public API for the embedded desktop launcher and the offside-web command."""

import argparse
import webbrowser
from pathlib import Path

from .server import AppServer, Handler
from .workspace import Workspace

__all__ = ["AppServer", "Handler", "Workspace", "main"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local offside analysis web UI")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=Path(".local/web-jobs"))
    args = parser.parse_args(argv)
    workspace = Workspace(args.data_dir)
    server = AppServer(("127.0.0.1", args.port), workspace)
    url = f"http://127.0.0.1:{server.server_port}"
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        workspace.executor.shutdown(wait=True)
