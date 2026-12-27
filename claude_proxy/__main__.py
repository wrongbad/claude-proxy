"""claude-proxy [--host HOST] [--port PORT] [--concurrency N]"""

import argparse
import shutil

from aiohttp import web

from .server import app


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="claude-proxy", description="Anthropic's Messages API, served by the claude CLI."
    )
    parser.add_argument("--host", default="127.0.0.1", help="it has no authentication")
    parser.add_argument("--port", type=int, default=8377)
    parser.add_argument("--concurrency", type=int, default=32, help="requests served at once")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if not shutil.which("claude"):
        parser.error("claude is not on the PATH")
    web.run_app(
        app(args.concurrency),
        host=args.host,
        port=args.port,
        handler_cancellation=True,  # a client that hangs up stops its claude
        shutdown_timeout=5,
    )


if __name__ == "__main__":
    main()
