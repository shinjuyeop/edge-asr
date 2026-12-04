"""Replay a registered comparison and observe two real Studio WAV live runs."""

import argparse
import json
import subprocess
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright

from edge_asr.artifacts import write_json
from edge_asr.metrics import distribution

WEB = Path("src/edge_asr/viewer/web")


def replay(page, url, primary, peer, screenshot):
    page.goto(url, wait_until="domcontentloaded")
    page.locator('button[data-panel="listener"]').click()
    page.locator("#recordDataset").select_option("paired")
    expect(page.locator("#runSelect")).to_have_value(primary)
    page.locator("#recordResearch").check()
    page.locator("#peerSelect").select_option(peer)
    with page.expect_response(lambda r: "/api/audio" in r.url and r.ok, timeout=30000):
        page.locator("#loadRun").click()
    expect(page.locator("#play")).to_be_enabled(timeout=30000)
    expect(page.locator("#captionView")).to_have_value("live")
    page.locator("#captionView").select_option("raw")
    expect(page.locator("#captionView")).to_have_value("raw")
    page.locator("#captionView").select_option("live")
    page.locator("#play").click()
    page.wait_for_function(
        """() => ['#hypothesis', '#peerText'].every(id => {
            const s=document.querySelector(id).textContent.trim();
            return s && !s.includes('재생하면') && !s.includes('대기');
        })""",
        timeout=20000,
    )
    page.screenshot(path=screenshot)
    return {
        "title": page.locator("#peerTitle").inner_text(),
        "raw_live_toggle": True,
        "played_both": True,
    }


def live(
    page, url, out, label, module=None, *, profile="listener_zipformer_cpu_efficient_blank025"
):
    if module:
        page.route(
            "**/listener.mjs",
            lambda route: route.fulfill(body=module, content_type="text/javascript"),
        )
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.goto(url, wait_until="domcontentloaded")
    page.locator('button[data-panel="listener"]').click()
    page.locator("#liveTab").click()
    if page.locator("#liveResearch").is_visible():
        page.locator("#liveResearch").check()
    page.locator("#profileSelect").select_option(profile)
    page.locator("#liveDataset").select_option("paired")
    first = page.locator("#sourceSelect option").nth(2).get_attribute("value")
    page.locator("#sourceSelect").select_option(first)
    page.locator("#prepare").click()
    page.locator('#runStatus[data-state="ready"]').wait_for(timeout=120000)
    page.locator("#play").click()
    page.locator('#runStatus[data-state="completed"]').wait_for(timeout=45000)
    page.wait_for_function(
        "async () => !(await (await fetch('/api/catalog')).json()).active",
        timeout=15000,
        polling=250,
    )
    with page.expect_download() as job:
        page.locator("#download").evaluate("button => button.click()")
    trace = json.loads(job.value.path().read_text())
    write_json(out / f"studio-live-{label}.json", trace)
    events = trace["observations"]
    last_play = next(event for event in events if event["type"] == "play")
    shift = last_play["calibration"]["offset"] - last_play["server_origin_s"]
    arrivals = {}
    for event in events:
        if event["type"] == "received":
            arrivals[event["job_id"], event["published_s"]] = event
    dom = [event for event in events if event["type"] == "dom_caption" and event["mode"] == "live"]
    if errors or not dom or not arrivals:
        raise ValueError(f"Missing live observations (page errors: {errors})")
    page.screenshot(path=out / f"studio-live-{label}.png")
    return {
        "run": trace["run"],
        "source": first,
        "profile": profile,
        "publish_to_received_ms": distribution(
            [
                1000 * row["forwarding_estimate_s"]
                for row in arrivals.values()
                if row["forwarding_estimate_s"] is not None
            ]
        ),
        "publish_to_dom_ms": distribution(
            [1000 * (row["browser_applied_s"] + shift - row["published_s"]) for row in dom]
        ),
        "received_to_dom_ms": distribution(
            [
                1000
                * (
                    row["browser_applied_s"]
                    - arrivals[row["job_id"], row["published_s"]]["browser_received_s"]
                )
                for row in dom
                if (row["job_id"], row["published_s"]) in arrivals
            ]
        ),
        "clock_round_trip_ms": last_play["calibration"]["rtt"] * 1000,
        "final_visible": page.locator("#captionState").get_attribute("data-state") == "final",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--chromium", type=Path)
    parser.add_argument("--primary", default="edge")
    parser.add_argument("--peer", default="feed80")
    parser.add_argument("--baseline", default="b7156e4")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--candidate-profile", help="추가 검증할 운영 라이브 프로필")
    args = parser.parse_args()
    with urlopen(args.url + "/api/catalog", timeout=10) as response:
        catalog = json.load(response)
    if catalog["active"] or catalog["hailo"]["status"] != "unavailable":
        raise ValueError("Expected idle CPU-only Studio")
    output = args.output
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=args.chromium, args=["--mute-audio"])
        page = browser.new_page(viewport={"width": 1366, "height": 900})
        result = {
            "chromium": browser.version,
            "url": args.url,
            "hailo": catalog["hailo"]["status"],
            "runs": len(catalog["runs"]),
            "replay": replay(page, args.url, args.primary, args.peer, output / "studio-replay.png"),
        }
        page.close()
        if args.live:
            previous = subprocess.check_output(
                ["git", "show", f"{args.baseline}:{WEB}/listener.mjs"]
            )
            for label, module in (("baseline", previous), ("candidate", None)):
                page = browser.new_page(
                    viewport={"width": 1366, "height": 900}, accept_downloads=True
                )
                result[label] = live(page, args.url, output, label, module)
                page.close()
        if args.candidate_profile:
            page = browser.new_page(viewport={"width": 1366, "height": 900}, accept_downloads=True)
            result["operating_profile"] = live(
                page, args.url, output, "operating-profile", profile=args.candidate_profile
            )
            page.close()
        browser.close()
    write_json(output / "studio-verification.json", result)


if __name__ == "__main__":
    main()
