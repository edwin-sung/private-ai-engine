"""Check the --page-diagnostics script on a local page (never the game): entries, URL privacy, iframe rule, clock.

Usage: page_diagnostics_check.py (no arguments; harness virtual environment, which has playwright)
It serves a small page on 127.0.0.1, opens it in headless Chrome with a temporary profile, injects the harness
diagnostics script, runs a 350 ms busy loop from a timer in the page and prints what the script recorded. The harness
repository is read, not changed.
"""

import http.server
import json
import tempfile
import threading
import time
from pathlib import Path

import analysis_paths  # noqa: F401  (puts the harness repository on sys.path)
from playwright.sync_api import sync_playwright  # noqa: E402

import browser_env  # noqa: E402
from telemetry import RunRecorder  # noqa: E402

PAGE = b"""<!doctype html><html><body><h1>diag</h1>
<iframe src="http://localhost:%PORT%/frame.html"></iframe>
<img src="/pixel.png">
<script>
setTimeout(() => {
  fetch('/api/ping?token=SECRET');
  const xhr = new XMLHttpRequest(); xhr.open('GET', '/api/xhr?token=SECRET2'); xhr.send();
  navigator.sendBeacon('/api/beacon?token=SECRET3', 'x');
}, 400);
</script></body></html>"""
FRAME = b"<!doctype html><script>fetch('/api/from-frame?token=FRAMESECRET')</script>"


class Handler(http.server.BaseHTTPRequestHandler):
    port = 0

    def do_GET(self):
        path = self.path.split("?")[0]
        body = {"/": PAGE.replace(b"%PORT%", str(self.port).encode()), "/frame.html": FRAME}.get(path, b"{}")
        self.send_response(200)
        self.send_header("Content-Type", "text/html" if path in ("/", "/frame.html") else "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_POST = do_GET

    def log_message(self, *args):
        pass


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Handler.port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{Handler.port}/"

    recorder = RunRecorder(Path(tempfile.mkdtemp()))
    recorder.start()
    env = browser_env.BrowserRacingEnv(page_diagnostics=True, recorder=recorder)
    with tempfile.TemporaryDirectory() as profile, sync_playwright() as playwright:
        context = playwright.chromium.launch_persistent_context(
            user_data_dir=profile, channel=browser_env.config.BROWSER_CHANNEL, headless=True
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.add_init_script(browser_env.page_diagnostics_script("127.0.0.1"))
        page.goto(url, wait_until="load")
        time.sleep(1.0)

        before = recorder.elapsed()
        page.evaluate(
            "() => { setTimeout(() => { const t0 = performance.now(); while (performance.now() - t0 < 350); }, 50); }"
        )
        time.sleep(0.9)
        after = before + 0.05 + 0.35

        env._page = page
        started = time.perf_counter()
        env._capture_diagnostics()
        capture_s = time.perf_counter() - started
        record = env._diagnostics
        context.close()
    server.shutdown()

    print("capture took %.3f s" % capture_s)
    print("clock_offset_s", record["clock_offset_s"], "round_trip_s", record["clock_round_trip_s"])
    print("busy loop ran between recorder %.3f and %.3f s" % (before, after))
    print("long_tasks", json.dumps(record["long_tasks"]))
    print("frame_gaps", json.dumps(record["frame_gaps"]))
    print("resources")
    for resource in record["resources"]:
        print("   ", json.dumps(resource))
    text = json.dumps(record)
    print("query strings leaked:", any(word in text for word in ("SECRET", "token", "?")))
    print("iframe resources kept:", any("from-frame" in r[4] for r in record["resources"]))
    long_in_window = [t for t in record["long_tasks"] if before - 0.05 <= t[0] <= after + 0.05 and t[1] >= 0.3]
    print("long task inside the busy window (+-50 ms):", bool(long_in_window))
    gap_in_window = [g for g in record["frame_gaps"] if before - 0.05 <= g[0] <= after + 0.05 and g[1] >= 0.3]
    print("frame gap inside the busy window (+-50 ms):", bool(gap_in_window))


main()
