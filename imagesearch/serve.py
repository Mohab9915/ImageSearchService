"""Run the web service and its text-index follower in the same container."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

from imagesearch.config import DATABASE_URL, TEXT_FOLLOW_INTERVAL


def main() -> int:
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    web = subprocess.Popen(["gunicorn", "main:app", "-c", "gunicorn_conf.py"])
    follower = None
    follow = bool(DATABASE_URL) and TEXT_FOLLOW_INTERVAL > 0
    threads = os.environ.get("TEXT_FOLLOW_THREADS", "4")
    environment = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    private_qdrant_url = os.environ.get("TEXT_FOLLOW_QDRANT_URL")
    if private_qdrant_url:
        environment["QDRANT_URL"] = private_qdrant_url
    restart_at = time.monotonic()
    try:
        while not stopping and web.poll() is None:
            if follow and (follower is None or follower.poll() is not None) and time.monotonic() >= restart_at:
                follower = subprocess.Popen([sys.executable, "-m", "imagesearch.text_follow"], env=environment)
                restart_at = time.monotonic() + 15
            time.sleep(1)
    finally:
        if follower is not None and follower.poll() is None:
            follower.terminate()
        if web.poll() is None:
            web.terminate()
        if follower is not None:
            try:
                follower.wait(timeout=8)
            except subprocess.TimeoutExpired:
                follower.kill()
                follower.wait()
    return web.wait()


if __name__ == "__main__":
    raise SystemExit(main())
