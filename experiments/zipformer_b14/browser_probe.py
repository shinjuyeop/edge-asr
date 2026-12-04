"""Use Chromium to compare Listener polling with a deterministic localhost event source."""

import argparse
import io
import json
import subprocess
import time
import wave
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import sync_playwright

from edge_asr.artifacts import write_json
from edge_asr.metrics import distribution

WEB = Path("src/edge_asr/viewer/web")
SOURCE = {
    "id": "fixture",
    "reference": "동일한 브라우저 시험 자막입니다.",
    "start": 0,
    "end": 160000,
}
AUDIO = {"duration_s": 10, "sample_rate_hz": 16000, "frames": 160000}


def script():
    events = []
    for i in range(27):
        at = round(0.35 + 0.26 * i + 0.017 * (i % 5), 3)
        end = round(at * 16000)
        events.append(
            {
                "type": "result",
                "kind": "partial" if i < 26 else "final",
                "job_id": i,
                "revision": i,
                "segment_id": 0,
                "status": "success",
                "displayed": True,
                "start_frame": 0,
                "end_frame": end,
                "published_s": at,
                "hypothesis": "가나다라마!" * (i + 1),
            }
        )
    return events


class Fixture(SimpleHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, data, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def respond_json(self, value):
        self.respond(json.dumps(value).encode(), "application/json")

    def do_POST(self):
        body_size = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(body_size)
        if self.path == "/api/start":
            self.server.origin = time.monotonic() + 0.6
            self.respond_json({"start_monotonic_s": self.server.origin})
        else:
            self.respond_json({"id": "fixture"})

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        if path == "/listener.mjs":
            self.respond(self.server.module, "text/javascript")
        elif path == "/api/catalog":
            self.respond_json(
                {
                    "runs": [],
                    "profiles": [{"id": "fixture", "title": "Fixture", "sources": [SOURCE]}],
                    "datasets": [],
                    "active": None,
                    "allow_microphone": False,
                }
            )
        elif path == "/api/studio":
            self.respond_json([])
        elif path == "/api/clock":
            arrived = time.monotonic()
            self.respond_json({"received_s": arrived, "sent_s": time.monotonic()})
        elif path == "/api/state":
            first = int(parse_qs(url.query).get("cursor", ("0",))[0])
            origin = self.server.origin
            age = time.monotonic() - origin if origin else -1
            ready = [event for event in self.server.events if event["published_s"] <= age]
            complete = age >= 7.5
            self.server.poll_count += origin is not None and not complete
            self.respond_json(
                {
                    "id": "fixture",
                    "kind": "transducer_paced_replay",
                    "settings": {},
                    "input": {"kind": "wav"},
                    "input_pacing": "realtime",
                    "clock": {"t0_monotonic_s": origin} if age >= 0 else None,
                    "scheduled": {"start_monotonic_s": origin} if origin else None,
                    "status": "completed" if complete else "replaying" if age >= 0 else "ready",
                    "terminal": complete,
                    "events": ready[first:],
                    "cursor": len(ready),
                    "sources": [SOURCE],
                    "audio": AUDIO,
                    "end_s": ready[-1]["published_s"] if ready else 0,
                }
            )
        elif path == "/api/audio":
            pcm = io.BytesIO()
            with wave.open(pcm, "wb") as sound:
                sound.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                sound.writeframes(bytes(320000))
            self.respond(pcm.getvalue(), "audio/wav")
        else:
            super().do_GET()


def probe(browser, server, module):
    server.module, server.origin, server.poll_count = module, None, 0
    page = browser.new_page(accept_downloads=True)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"http://127.0.0.1:{server.server_port}", wait_until="domcontentloaded")
    page.locator('button[data-panel="listener"]').click()
    page.locator("#liveTab").click()
    page.locator("#prepare").click()
    page.locator('#runStatus[data-state="ready"]').wait_for()
    page.locator("#play").click()
    page.locator('#runStatus[data-state="completed"]').wait_for(timeout=15000)
    with page.expect_download() as job:
        page.locator("#download").evaluate("button => button.click()")
    trace = json.loads(job.value.path().read_text())
    page.close()
    if errors:
        raise ValueError(errors)
    rows = trace["observations"]
    played = next(row for row in rows if row["type"] == "play")
    arrivals = {r["job_id"]: r for r in rows if r["type"] == "received"}
    dom = [r for r in rows if r["type"] == "dom_caption"]
    if len(arrivals) != len(server.events) or dom[-1]["text"] != server.events[-1]["hypothesis"]:
        raise ValueError("Browser did not receive all events or retain the expected final caption")
    delays = [
        row["browser_applied_s"]
        + played["calibration"]["offset"]
        - played["server_origin_s"]
        - row["published_s"]
        for row in dom
    ]
    return {
        "state_polls_during_play": server.poll_count,
        "dom_updates": len(dom),
        "received": len(arrivals),
        "publish_to_received_ms": distribution(
            [
                1000 * r["forwarding_estimate_s"]
                for r in arrivals.values()
                if r["forwarding_estimate_s"] is not None
            ]
        ),
        "received_to_dom_ms": distribution(
            [
                1000 * (r["browser_applied_s"] - arrivals[r["job_id"]]["browser_received_s"])
                for r in dom
                if r["job_id"] in arrivals
            ]
        ),
        "publish_to_dom_ms": distribution([1000 * t for t in delays]),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--baseline", default="b7156e4")
    cli.add_argument("--chromium", type=Path)
    args = cli.parse_args()
    baseline_module = subprocess.check_output(
        ["git", "show", f"{args.baseline}:{WEB}/listener.mjs"]
    )
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Fixture, directory=WEB)) as server:
        server.events = script()
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with sync_playwright() as runtime:
                browser = runtime.chromium.launch(
                    executable_path=args.chromium, args=["--mute-audio"]
                )
                result = {
                    "scope": "Chromium DOM and cursor polling over local HTTP with simulated published events; no ASR or physical display",
                    "chromium": browser.version,
                    "baseline": probe(browser, server, baseline_module),
                    "candidate": probe(browser, server, (WEB / "listener.mjs").read_bytes()),
                }
                browser.close()
        finally:
            server.shutdown()
            thread.join()
    write_json(args.output, result)


if __name__ == "__main__":
    main()
