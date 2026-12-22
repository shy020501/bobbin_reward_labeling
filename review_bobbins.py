#!/usr/bin/env python3
"""Review only unresolved right-gripper release intervals in a local browser."""
import argparse
from datetime import datetime, timezone
import errno
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import secrets
from threading import BoundedSemaphore
from urllib.parse import urlsplit

from PIL import Image

import label_bobbins as labels
from label_bobbins import HERE, read_json, require, video_frames

CLIP_RADIUS = 5
DETAIL_RADIUS = 60


def latest_run():
    return max((p.parent for p in labels.RUNS.glob("*/summary.json")
                if (p.parent / "analysis.json").is_file()), default=None)


class Conflict(Exception):
    pass


class Review:
    def __init__(self, out):
        self.out = out
        data = read_json(out / "analysis.json")
        self.root = Path(data["root"])
        self.info = read_json(self.root / "meta/info.json")
        self.records = data["records"]
        self.token = secrets.token_urlsafe(24)
        self.decoders = BoundedSemaphore(2)
        self.sections = {}
        self.video_meta = {}
        for rec in self.records:
            m = rec["meta"]
            for group in rec["sections"]:
                key = group["key"]
                events = [ev for ev in rec["events"] if ev["review_key"] == key]
                require([ev["frame_index"] for ev in events] == group["frames"], "Bad review frames")
                self.sections[key] = dict(**group, ep=m["episode_index"], source=m["source"],
                                          length=m["length"], events=events)
                self.video_meta[key] = m
        self.decisions = out / "human_reviews.json"
        # Recover any interrupted CSV export from the saved per-section decisions.
        with labels.table_lock(out):
            labels.publish(out, self.records, read_json(self.decisions))

    def _queue(self, reviews):
        last = next(reversed(reviews), None)
        results = labels.codex_data(self.out).get("results", {})
        running = labels.codex_running(self.out)
        items = []
        confirmed = waiting = 0
        for key, group in self.sections.items():
            if key in reviews:
                continue
            vote = results.get(key)
            if running and not labels.sequence_done(group, vote):
                waiting += 1
            elif labels.codex_approved(group, vote):
                confirmed += 1
            else:
                items.append(dict(group, codex=vote))
        return dict(run=self.out.name, token=self.token, total=len(self.sections)-confirmed-waiting,
                    revision=reviews[last]["at"] if last else None, last=last,
                    items=items, codex_confirmed=confirmed, codex_waiting=waiting,
                    exported=read_json(self.out / "summary.json")["exported_rewards"])

    def queue(self):
        with labels.table_lock(self.out):
            return self._queue(read_json(self.decisions))

    def save(self, request):
        require(isinstance(request, dict), "잘못된 요청입니다.")
        key = request.get("key")
        require(isinstance(key, str) and key in self.sections, "검토 대상 구간이 아닙니다.")
        with labels.table_lock(self.out):
            reviews = read_json(self.decisions)
            current = self._queue(reviews)
            if request.get("revision") != current["revision"]:
                raise Conflict("다른 창에서 판정이 변경됐습니다. 목록을 새로고침하세요.")
            if request.get("undo") is True:
                require(key == current["last"], "마지막 확정만 취소할 수 있습니다.")
                del reviews[key]
            else:
                if not any(group["key"] == key for group in current["items"]):
                    raise Conflict("검토 목록이 변경됐습니다. 새로고침하세요.")
                require(key not in reviews and "frame" in request, "이미 처리했거나 선택이 없습니다.")
                f = request["frame"]
                if f is None:
                    require(request.get("confirm_empty") is True, "삽입 없음 확인이 필요합니다.")
                else:
                    require(type(f) is int and f in self.sections[key]["frames"],
                            "이 구간의 열림 프레임만 선택할 수 있습니다.")
                reviews[key] = dict(frame=f, at=datetime.now(timezone.utc).isoformat())
            labels.dump(self.decisions, reviews)
            labels.publish(self.out, self.records, reviews)
            return self._queue(reviews)

    def image(self, key, frame, detail):
        require(key in self.sections, "검토 대상 구간이 아닙니다.")
        options = self.sections[key]["frames"]
        radius = DETAIL_RADIUS if detail else 0
        require(0 <= frame < self.sections[key]["length"] and
                any(abs(f - frame) <= radius for f in options), "해당 구간 범위를 벗어났습니다.")
        vote = labels.codex_data(self.out).get("results", {}).get(key)
        require(key not in read_json(self.decisions) and not labels.codex_approved(self.sections[key], vote)
                and (labels.sequence_done(self.sections[key], vote) or not labels.codex_running(self.out)),
                "검토 대기 중인 구간이 아닙니다.")
        with self.decoders:
            return self._decode(key, frame, detail)

    @lru_cache(maxsize=48)
    def _decode(self, key, t, detail):
        # One row per synchronized front/wrist pair, no full-episode contact sheets.
        m = self.video_meta[key]
        h = 624 if detail else 288
        radius = 0 if detail else CLIP_RADIUS
        start = max(0, t-radius)
        frames = range(start, min(t+radius+1, m["length"]))
        front, wrist = h*4//3, h*3//4
        strip = Image.new("RGB", (front+4+wrist, h*len(frames)), "#101820")
        for cam, x, w in (("front", 0, front), ("right", front+4, wrist)):
            for i, im in video_frames(self.root, self.info, m, cam, frames):
                strip.paste(im.resize((w, h), Image.Resampling.LANCZOS if detail
                                     else Image.Resampling.BILINEAR), (x, (i-start)*h))
        buf = io.BytesIO()
        strip.save(buf, "JPEG", quality=92 if detail else 87)
        return buf.getvalue()


class Handler(BaseHTTPRequestHandler):
    def send_blob(self, data, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, obj, status=200):
        self.send_blob(json.dumps(obj, ensure_ascii=False).encode(), "application/json", status)

    def handle_request(self, post=False):
        app = self.server.review
        if self.headers.get("Host", "").split(":")[0] not in {"localhost", "127.0.0.1"}:
            return self.send_error(403)
        path = urlsplit(self.path).path
        try:
            if post:
                if (path != "/api/save" or self.headers.get("X-Bobbin-Review") != app.token
                        or self.headers.get_content_type() != "application/json"):
                    return self.send_error(403)
                size = int(self.headers.get("Content-Length", -1))
                if not 0 < size <= 8192:
                    return self.send_error(400)
                return self.send_json(app.save(json.loads(self.rfile.read(size))))
            if path in ("/", "/review.js", "/review.css"):
                filename, mime = {"/": ("review.html", "text/html"), "/review.js": ("review.js", "text/javascript"),
                                  "/review.css": ("review.css", "text/css")}[path]
                return self.send_blob((HERE / "ui" / filename).read_bytes(), mime + "; charset=utf-8")
            if path == "/api/queue":
                return self.send_json(app.queue())
            match = re.fullmatch(r"/api/(clip|context)/([0-9]+-[0-9]+)/([0-9]+)", path)
            if match:
                return self.send_blob(app.image(match[2], int(match[3]), match[1] == "context"),
                                      "image/jpeg")
            self.send_error(404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Conflict as exc:
            self.send_json({"error": str(exc)}, 409)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.send_json({"error": str(exc)}, 400)

    def do_GET(self):
        self.handle_request()

    def do_POST(self):
        self.handle_request(post=True)

    def log_message(self, fmt, *args):
        if self.command == "POST":
            super().log_message(fmt, *args)


def open_server(port):
    """Bind directly so there is no race between checking and reserving a port."""
    try:
        return ThreadingHTTPServer(("127.0.0.1", 8765 if port is None else port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or port is not None:
            raise
        print("8765번 포트가 사용 중이어서 빈 포트를 자동으로 선택합니다.", flush=True)
        return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, help="Run directory (default: most recent run)")
    parser.add_argument("--port", type=int, help="Fixed local port, 0 for any free port (default: try 8765 first)")
    args = parser.parse_args()
    if args.port is not None and not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    out = args.run or latest_run()
    if not out:
        out = labels.new_run()
    if not (out / "analysis.json").is_file():
        parser.error("이 프로그램으로 생성한 실행 폴더를 지정하세요.")
    app = Review(out.resolve())
    queue = app.queue()
    with open_server(args.port) as server:
        server.review = app
        print(f"Run: {app.out}", flush=True)
        print(f"검토 대상 {len({item['ep'] for item in queue['items']})}편, "
              f"{len(queue['items'])}구간", flush=True)
        print(f"Bobbin review: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
