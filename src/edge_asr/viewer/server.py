"""RP5 라이브·저장 결과 청취. 표준 라이브러리 HTTP와 기존 SSH 터널을 사용한다."""

import argparse
import json
import mimetypes
import shlex
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from edge_asr.browser_microphone import UPLOAD_HEADER, UPLOAD_MAX
from edge_asr.viewer.indexer import compare
from edge_asr.viewer.runs import Library

ASSETS = Path(__file__).parent / "web"


def handler(library):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def json(self, value, status=200):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def file(self, path):
            size = path.stat().st_size
            self.send_response(200)
            self.send_header(
                "Content-Type", mimetypes.guess_type(path)[0] or "application/octet-stream"
            )
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-cache")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            with path.open("rb") as stream:
                while block := stream.read(65536):
                    self.wfile.write(block)

        def do_GET(self):
            self.close_connection = True
            received = time.perf_counter()
            try:
                if urlparse("http://" + self.headers.get("Host", "")).hostname not in (
                    "localhost",
                    "127.0.0.1",
                    "::1",
                ):
                    return self.json({"error": "localhost 접속만 지원합니다."}, 403)
                url = urlparse(self.path)
                query = parse_qs(url.query)
                if url.path == "/api/clock":
                    return self.json({"received_s": received, "sent_s": time.perf_counter()})
                if url.path == "/api/catalog":
                    return self.json(library.catalog())
                if url.path == "/api/studio":
                    return self.json(library.studio()["items"])
                if url.path == "/api/inspect":
                    return self.json(library.studio()["details"].get(query["id"][0], {}))
                if url.path == "/api/compare":
                    keys = query.get("id", [])
                    if not 2 <= len(keys) <= 4 or len(set(keys)) != len(keys):
                        raise ValueError("기준과 후보를 포함한 서로 다른 실행 2~4개를 선택하세요.")
                    items = {row["id"]: row for row in library.studio()["items"]}
                    baseline, *candidates = [items[key] for key in keys]
                    return self.json(compare(baseline, candidates))
                if url.path == "/api/devices":
                    if not library.allow_microphone:
                        return self.json({"devices": []})
                    from edge_asr.microphone import devices

                    return self.json({"devices": devices()})
                if url.path in ("/api/state", "/api/audio"):
                    run = library.runs[query["id"][0]]
                    if url.path == "/api/audio":
                        return self.file(library.audio(run))
                    cursor = int(query.get("cursor", ["0"])[0])
                    if cursor < 0:
                        raise ValueError("음수 cursor")
                    return self.json(library.state(run.id, cursor))
                static = {
                    "/": "index.html",
                    "/app.js": "app.js",
                    "/listener.mjs": "listener.mjs",
                    "/browser-mic.mjs": "browser-mic.mjs",
                    "/mic-worklet.mjs": "mic-worklet.mjs",
                    "/pcm-resampler.mjs": "pcm-resampler.mjs",
                    "/review.mjs": "review.mjs",
                    "/captions.mjs": "captions.mjs",
                    "/studio.mjs": "studio.mjs",
                    "/style.css": "style.css",
                }
                if url.path in static:
                    return self.file(ASSETS / static[url.path])
                self.json({"error": "찾을 수 없습니다."}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                self.json({"error": str(error)}, 400)

        def do_POST(self):
            keep_alive = not self.close_connection
            self.close_connection = True
            try:
                if urlparse("http://" + self.headers.get("Host", "")).hostname not in (
                    "localhost",
                    "127.0.0.1",
                    "::1",
                ):
                    return self.json({"error": "localhost 접속만 지원합니다."}, 403)
                # localhost 전용. 다른 웹 사이트가 브라우저를 통해 실행을 요청하지 못하게 한다.
                origin = self.headers.get("Origin")
                same_origin = origin == "http://" + self.headers.get("Host", "")
                if origin and not same_origin:
                    return self.json({"error": "같은 출처 요청만 지원합니다."}, 403)
                url = urlparse(self.path)
                if url.path == "/api/microphone":
                    if not same_origin:
                        return self.json({"error": "같은 출처 요청만 지원합니다."}, 403)
                    if self.headers.get("Content-Type") != "application/octet-stream":
                        return self.json({"error": "PCM 바이너리가 필요합니다."}, 415)
                    size = int(self.headers.get("Content-Length", "0"))
                    if not UPLOAD_HEADER.size + 2 <= size <= UPLOAD_MAX:
                        raise ValueError("요청 크기 오류")
                    self.connection.settimeout(2)
                    pcm = self.rfile.read(size)
                    if len(pcm) != size:
                        raise ValueError("PCM 요청이 전송 도중 종료됐습니다.")
                    receipt = library.upload_microphone(
                        parse_qs(url.query)["id"][0],
                        self.headers.get("X-Microphone-Token"),
                        pcm,
                        time.perf_counter(),
                    )
                    self.close_connection = not keep_alive
                    return self.json(receipt)
                if self.headers.get("Content-Type") != "application/json":
                    return self.json({"error": "application/json이 필요합니다."}, 415)
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 8192:
                    raise ValueError("요청 크기 오류")
                data = json.loads(self.rfile.read(size))
                token = data.get("microphone_token")
                if not same_origin and (
                    token is not None or (data.get("microphone") or {}).get("source") == "browser"
                ):
                    return self.json({"error": "같은 출처 요청만 지원합니다."}, 403)
                if self.path == "/api/launch":
                    return self.json(
                        library.launch_response(
                            data["profile"],
                            data.get("selection", "all"),
                            microphone=data.get("microphone"),
                            dataset=data.get("dataset"),
                        )
                    )
                if self.path == "/api/finish":
                    return self.json(
                        library.finish(
                            data["id"],
                            token=token,
                            frame=data.get("frame"),
                            error=data.get("error"),
                        )
                    )
                if self.path == "/api/start":
                    return self.json(
                        library.start(
                            data["id"], token=token, browser_capture=data.get("browser_capture")
                        )
                    )
                if self.path == "/api/stop":
                    return self.json(
                        library.stop(
                            data["id"], token=token, microphone_error=data.get("microphone_error")
                        )
                    )
                self.json({"error": "찾을 수 없습니다."}, 404)
            except PermissionError as error:
                self.json({"error": str(error)}, 403)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            except Exception as error:
                self.json({"error": str(error)}, 400)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--profile", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--collection", type=Path, help="공통 WAV 자료와 청취 기록 목록")
    parser.add_argument("--ssh", help="개발 PC에서 RP5 서버 실행·localhost 포트 전달")
    parser.add_argument(
        "--ssh-device-session",
        type=Path,
        help="RP5 장치를 임시로 여는 기존 Bash 스크립트. 해당 청취 평가가 끝난 뒤 장치를 반환",
    )
    parser.add_argument("--wait-for-evaluation", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--remote-root", default="/home/deepet/projects/edge-asr")
    parser.add_argument("--stdio-lifetime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("포트는 1024~65535 범위입니다.")
    if args.ssh_device_session and not args.ssh:
        parser.error("--ssh-device-session에는 --ssh가 필요합니다.")
    if args.ssh:
        if args.ssh.startswith("-"):
            parser.error("SSH 별칭 오류")
        argv = [
            ".venv/bin/python",
            "scripts/edge_asr.py",
            "tools",
            "listen-qwen3",
            "--port",
            str(args.port),
            "--stdio-lifetime",
        ]
        for key in ("run", "profile", "manifest"):
            for value in getattr(args, key):
                argv.extend(["--" + key, str(value)])
        if args.collection:
            argv.extend(["--collection", str(args.collection)])
        if args.ssh_device_session:
            argv = ["bash", "--", str(args.ssh_device_session), *argv, "--wait-for-evaluation"]
        remote = "cd " + shlex.quote(args.remote_root) + " && exec " + shlex.join(argv)
        command = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-L",
            f"127.0.0.1:{args.port}:127.0.0.1:{args.port}",
            args.ssh,
            remote,
        ]
        return subprocess.call(command)
    root = Path(__file__).resolve().parents[3]
    library = Library(
        root,
        [root / p for p in args.run],
        [root / p for p in args.profile],
        [root / p for p in args.manifest],
        collection=root / args.collection if args.collection else None,
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(library))
    print(f"청취 도구: http://127.0.0.1:{server.server_port} — 종료 Ctrl+C", flush=True)
    if args.stdio_lifetime:

        def disconnected():
            while sys.stdin.buffer.read(1):
                pass
            server.shutdown()

        threading.Thread(target=disconnected, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if args.wait_for_evaluation:
            library.wait_for_evaluation()


if __name__ == "__main__":
    raise SystemExit(main())
