#!/usr/bin/env python3
"""Label bobbin_all_5 by right-hand grasp transitions. Optionally review flagged sections with Codex."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
OPEN = 0.15
GRASP = 0.03
EMPTY_GRIP = 0.015
FIRM_GRIP = 0.05
NO_RECLOSE = "열림 뒤 재닫힘 관측 없음"
RETREAT_MISMATCH = "손 회수 신호와 불일치"
REVIEW_METHOD = "sequence_v1"
RAW = Path("/data") / Path.home().name / "rb" / "bobbin_all_5"
CAMERAS = ("front", "right")
RESULT_FIELDS = ("episode_index", "frame_index", "dataset_index", "reward")
# Source order and frame totals from the original dataset card. Fail on a different merge.
SOURCES = (
    ("bobbin_all_2_clean", 182, 537448),
    ("bobbin_recovery_1", 90, 303164),
    ("bobbin_20261202_1", 113, 357545),
    ("bobbin_20261203_1", 93, 265470),
    ("bobbin_20261204_1", 98, 290101),
    ("bobbin_weekend_20261205_163026", 8, 30383),
    ("bobbin_weekend_clipped", 40, 27016),
)
CLIPPED = "bobbin_weekend_clipped"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_metadata(root):
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    require(info["robot_type"] == "rby1" and info["fps"] == 30, "Expected 30 Hz RB-Y1 states")
    columns = ["episode_index", "length", "dataset_from_index", "dataset_to_index",
               "data/chunk_index", "data/file_index"]
    columns += [f"videos/observation.images.{cam}/{field}" for cam in CAMERAS
                for field in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")]
    rows = []
    for path in sorted((root / "meta/episodes").glob("chunk-*/file-*.parquet")):
        with pq.ParquetFile(path) as pf:
            rows.extend(pf.read(columns=columns).to_pylist())
    rows.sort(key=lambda m: m["episode_index"])
    require(len(rows) == info["total_episodes"] == sum(s[1] for s in SOURCES),
            "Unexpected episode count")
    frame, start = 0, 0
    for source, count, frames in SOURCES:
        group = rows[start:start+count]
        require(sum(m["length"] for m in group) == frames, f"Source boundary mismatch: {source}")
        for i, m in enumerate(group, start):
            require(m["episode_index"] == i and m["dataset_from_index"] == frame and m["length"] > 0,
                    f"Episode alignment error at {i}")
            frame += m["length"]
            require(m["dataset_to_index"] == frame, f"Bad episode length at {i}")
            m["source"] = source
            m["expected"] = 1 if source == CLIPPED else 6
        start += count
    require(frame == info["total_frames"], "Incomplete metadata")
    return info, rows


def video_frames(root, info, meta, camera, indices):
    """Use LeRobot camera-specific timestamps and exact video PTS, including clipped episodes."""
    import av

    key = f"observation.images.{camera}"
    prefix = f"videos/{key}/"
    path = root / info["video_path"].format(video_key=key, chunk_index=meta[prefix+"chunk_index"],
                                             file_index=meta[prefix+"file_index"])
    fps = info["fps"]
    first = meta[prefix+"from_timestamp"] * fps
    end = meta[prefix+"to_timestamp"] * fps
    require(abs(round(first)-first) < .01 and abs(end-first-meta["length"]) < .01,
            f"Video offsets not aligned to frames: {path}")
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        require(stream.average_rate == fps, f"Unexpected FPS: {path}")
        previous = None
        for i in sorted(set(indices)):
            require(0 <= i < meta["length"], "Frame outside episode")
            pts = (stream.start_time or 0) + round((round(first)+i)/(fps*stream.time_base))
            # Decode nearby samples together instead of seeking to the same keyframe.
            if previous is None or i - previous > fps:
                video.seek(pts, stream=stream, backward=True, any_frame=False)
                decoder = video.decode(stream)
            previous = i
            for frame in decoder:
                if frame.pts is None or frame.pts < pts:
                    continue
                require(frame.pts == pts, f"Missing frame {i} of EP {meta['episode_index']}: {path}")
                yield i, frame.to_image()
                break
            else:
                raise ValueError(f"Decode failed at frame {i}: {path}")


def eef(q, side):
    """RB-Y1 M v1.3 ee_right / ee_left in link_torso_5, in metres.

    Exact rigid transforms from Rainbow Robotics, with identity origin RPY.
    https://github.com/RainbowRobotics/rby1-sdk/blob/dc2b2c35cfc41f9dc0a2793540e94ec25566e8a1/models/rby1m/urdf/model_v1.3.urdf
    Both arms share the torso transform, which cancels in their distance.
    """
    sign = -1 if side == "right" else 1
    z = 0.080073451539 if side == "right" else 0.080073452
    axes = np.array([[0, .93969262, sign*.34202014], [1, 0, 0], [0, 0, 1],
                     [0, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=float)
    axes[0] /= np.linalg.norm(axes[0])
    origins = np.zeros((7, 3))
    origins[0] = [0, sign*.220, z]
    origins[3] = [.031, 0, -.276]
    origins[4] = [-.031, 0, -.3095]
    p = np.tile([0., 0., -.125], (len(q), 1))  # gripper frame offset from arm_6
    for j in reversed(range(7)):
        p = Rotation.from_rotvec(q[:, j, None] * axes[j]).apply(p) + origins[j]
    return p


def episode_states(root):
    """Read only observation.state, exactly once per data file."""
    info, rows = read_metadata(root)
    names = info["features"]["observation.state"]["names"]
    files = defaultdict(list)
    for meta in rows:
        path = root / info["data_path"].format(chunk_index=meta["data/chunk_index"],
                                               file_index=meta["data/file_index"])
        files[path].append(meta)
    for path, parts in files.items():
        with pq.ParquetFile(path, pre_buffer=False) as pf:
            col = pf.read(columns=["observation.state"]).column(0).combine_chunks()
            require(not col.null_count and not col.values.null_count and
                    (col.value_lengths().to_numpy() == len(names)).all(), f"Bad column: {path}")
            data = col.flatten().to_numpy().reshape(len(col), len(names))
            offset = 0
            for m in parts:
                require(m["dataset_from_index"] == parts[0]["dataset_from_index"] + offset,
                        f"Non-contiguous data: {path}")
                state = data[offset:offset+m["length"]]
                require(len(state) == m["length"] and np.isfinite(state).all(), f"Bad states: {path}")
                yield m, state, names
                offset += len(state)
            require(offset == len(data), f"Data length mismatch: {path}")


def openings(state, names, meta):
    """Measure the closed section before each rising edge, plus the next closure."""
    r = state[:, names.index("right_gripper_0.pos")]
    edges = np.diff((r > OPEN).astype(np.int8))
    opened = np.flatnonzero(edges == 1) + 1
    closed = np.flatnonzero(edges == -1) + 1
    if not len(opened):
        return []

    def position(indices, side):
        cols = [names.index(f"{side}_arm_{j}.pos") for j in range(7)]
        return eef(state[np.ix_(indices, cols)], side)

    # Only these edges need FK. An opening can have no closure at the end of a clip.
    right = position(opened, "right")
    distance = np.linalg.norm(right - position(opened, "left"), axis=1)
    close_pos = position(closed, "right") if len(closed) else []
    result = []
    for j, t in enumerate(opened):
        k = closed.searchsorted(t)
        a = int(closed[k-1]) if k else 0
        c = int(closed[k]) if k < len(closed) else None
        stop = int(opened[j+1]) if j+1 < len(opened) else len(r)
        require(a < t and (c is None or t < c < stop), "Gripper transition mismatch")
        # Exclude the two frames of opening motion. Very short holds are flagged.
        pre = float(np.median(r[max(a, t-15):max(a+1, t-2)]))
        result.append(dict(
            event_id=f"E{j+1:02d}", frame_index=int(t), dataset_index=meta["dataset_from_index"]+int(t),
            time_s=round(float(t)/30, 6), grip_before=pre, closed_frames=int(t)-a,
            distance_m=float(distance[j]), next_close=c,
            min_after=float(r[c:stop].min()) if c is not None else None,
            retreat_m=float(np.linalg.norm(close_pos[k]-right[j])) if c is not None else None,
            next_open_move_m=float(np.linalg.norm(right[j+1]-right[j])) if j+1 < len(opened) else None,
        ))
    return result


def add_review_traces(record, state, names):
    """Keep dense states just around competing openings, while the episode is in memory."""
    if not record["sections"]:
        return
    require(len(state) == record["meta"]["length"], "Episode state length mismatch")
    grip = state[:, names.index("right_gripper_0.pos")]
    joints = [names.index(f"right_arm_{j}.pos") for j in range(7)]
    events = record["events"]
    traces = {}
    for group in record["sections"]:
        first, last = group["frames"][0], group["frames"][-1]
        previous = max((e["frame_index"] for e in events if e["frame_index"] < first), default=-1)
        following = min((e["frame_index"] for e in events if e["frame_index"] > last), default=len(state))
        close = next(e["next_close"] for e in events if e["frame_index"] == last)
        start = max(previous + 1, first - 30)
        # Keep the hand's exit even when the last closure happens late.
        end = min(following - 1, last + 120, max(last + 60, (close or last) + 10))
        xyz = eef(state[start:end+1, joints], "right")
        motion = np.linalg.norm(xyz - xyz[first-start], axis=1) * 100
        traces[group["key"]] = dict(start=start, grip=grip[start:end+1].astype(float).round(5).tolist(),
                                     displacement_cm=motion.round(2).tolist())
    record["review_traces"] = traces


def clear_single_release(event, reasons):
    """Only a missing reclose or short retreat alone can be waived."""
    if (not event["proposed"] or event["grip_before"] < FIRM_GRIP
            or event["distance_m"] < .40):
        return False
    if reasons == [NO_RECLOSE]:
        return True
    return (reasons == [RETREAT_MISMATCH] and event["min_after"] is not None
            and event["min_after"] < EMPTY_GRIP)


def analyze(meta, events):
    """Group consecutive loaded openings. The last release is the proposed reward."""
    groups = []
    for j, ev in enumerate(events):
        nxt = events[j+1] if j+1 < len(events) else None
        pre = ev["grip_before"]
        after = nxt["grip_before"] if nxt else ev["min_after"]

        def release(cut):
            return pre >= cut and (after is None or after < cut)

        if pre >= GRASP and (not j or events[j-1]["grip_before"] < GRASP):
            groups.append([])
        ev["cycle"] = len(groups)
        ev["proposed"] = release(GRASP)
        ev["review_key"] = ""
        if not groups:
            continue
        flags = []
        if release(EMPTY_GRIP) != release(FIRM_GRIP):
            flags.append("파지 기준에 따라 프레임 변경")
        if ev["proposed"] and ev["next_close"] is None:
            flags.append(NO_RECLOSE)
        if ev["proposed"] and ev["closed_frames"] < 5:
            flags.append("직전 닫힘 5프레임 미만")
        if ev["retreat_m"] is not None:
            moved = pre >= GRASP and ev["distance_m"] >= .40 and ev["retreat_m"] >= .10
            if ev["proposed"] != moved:
                flags.append(RETREAT_MISMATCH)
        nearby = (ev["proposed"] and nxt is not None and ev["next_open_move_m"] < .15
                  and nxt["distance_m"] >= .40)
        if nearby:
            flags.append("근처에서 추가 열림")
        groups[-1].append((j, flags, nearby))

    # A clipped handover with a held object at the end has no observable insertion.
    clipped_end = (meta["source"] == CLIPPED and len(events) == 1 and not groups
                   and events[0]["min_after"] is not None and events[0]["min_after"] >= GRASP)
    count = sum(ev["proposed"] for ev in events)
    sections = []
    for cycle, group in enumerate(groups, 1):
        reasons = list(dict.fromkeys(reason for _, flags, _ in group for reason in flags))
        if count != meta["expected"]:
            reasons.append("목표 횟수와 불일치")
        if not reasons:
            continue
        key = f'{meta["episode_index"]}-{cycle}'
        options = set()
        proposal = None
        for j, flags, nearby in group:
            ev = events[j]
            if ev["proposed"]:
                proposal = ev["frame_index"]
            if flags or ev["proposed"] or (ev["grip_before"] >= EMPTY_GRIP and ev["distance_m"] >= .40):
                options.add(j)
            if nearby:
                options.add(j+1)
        # First collect every alternative, including nearby openings. A count
        # mismatch or any additional flag keeps even a single candidate in review.
        if len(options) == 1 and clear_single_release(events[next(iter(options))], reasons):
            continue
        for j in options:
            require(not events[j]["review_key"], "Overlapping review sections")
            events[j]["review_key"] = key
        sections.append(dict(key=key, cycle=cycle, reasons=reasons, proposed=proposal,
                             frames=[events[j]["frame_index"] for j in sorted(options)]))
    require(count or clipped_end or sections, f'No reviewable releases in EP {meta["episode_index"]}')
    return dict(meta=meta, events=events, sections=sections, incomplete=clipped_end)


@contextmanager
def table_lock(out):
    with (out / ".tables.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def codex_data(out):
    path = out / "codex_reviews.json"
    return read_json(path) if path.exists() else {}


def codex_approved(group, result):
    """Validate the chosen opening again before publishing a saved decision."""
    if not result or result.get("status") != "codex_ok":
        return False
    frame = result.get("frame")
    if result.get("method") == REVIEW_METHOD:
        if result.get("decision") == "no_deposit":
            return (result.get("confidence") == "high" and "frame" in result and frame is None
                    and "selected_candidate" in result and result["selected_candidate"] is None)
        if result.get("confidence") not in ("high", "medium"):
            return False
    elif result.get("method") is not None or result.get("confidence") != "high" or frame != group["proposed"]:
        return False  # Old sparse votes remain readable until the sequence review runs.
    return (type(frame) is int and frame in group["frames"] and result.get("decision") == "deposit"
            and result.get("selected_candidate") == chr(65 + group["frames"].index(frame)))


def sequence_done(group, result):
    if not result or result.get("method") != REVIEW_METHOD:
        return False
    return codex_approved(group, result) or (
        result.get("status") == "needs_review" and result.get("stage") == 2)


def codex_running(out):
    path = out / ".codex.lock"
    if not path.exists():
        return False
    with path.open() as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def publish(out, records, reviews):
    """Rebuild sparse rewards from fixed auto selections and individual decisions."""
    tables = {"events": [], "episodes": [], "reward_steps": [], "needs_review": []}
    pending, auto, incomplete = set(), 0, []
    keys = set()
    machine = codex_data(out)
    results = machine.get("results", {})
    approved = {}
    changed = 0
    for rec in records:
        meta = rec["meta"]
        ep = meta["episode_index"]
        base = dict(episode_index=ep, source=meta["source"])
        todo = 0
        has_human = False
        for group in rec["sections"]:
            key = group["key"]
            keys.add(key)
            if key in reviews:
                has_human = True
                choice = reviews[key]["frame"]
                require(choice is None or choice in group["frames"], f"Invalid review {key}")
                continue
            if codex_approved(group, results.get(key)):
                approved[key] = results[key]["frame"]
                changed += int(approved[key] is not None and approved[key] != group["proposed"])
                continue
            todo += 1
            pending.add(ep)
            tables["needs_review"].append(dict(
                **base, cycle=group["cycle"], proposed_frame=group["proposed"],
                inspect_frames=" ".join(map(str, group["frames"])), reasons=" / ".join(group["reasons"])))
        if rec["incomplete"]:
            incomplete.append(ep)
        frames = []
        for ev in rec["events"]:
            key = ev["review_key"]
            if rec["incomplete"]:
                status, reward = "incomplete", None
            elif not key:
                status, reward = "auto", int(ev["proposed"])
                auto += reward
            elif key in reviews:
                status, reward = "human_ok", int(ev["frame_index"] == reviews[key]["frame"])
            elif key in approved:
                status, reward = "codex_ok", int(ev["frame_index"] == approved[key])
            else:
                status, reward = "needs_review", None
            row = dict(**base, **ev, status=status, reward=reward)
            row.pop("last_front_frame", None)
            tables["events"].append(row)
            if reward == 1:
                frames.append(ev["frame_index"])
                tables["reward_steps"].append(row)
        status = ("incomplete" if rec["incomplete"] else "needs_review" if todo
                  else "human_ok" if has_human else "codex_ok" if rec["sections"] else "auto")
        tables["episodes"].append(dict(**base, status=status, expected=meta["expected"],
            openings=len(rec["events"]), proposed_count=sum(v["proposed"] for v in rec["events"]),
            pending_sections=todo, reward_count=len(frames), reward_frames=" ".join(map(str, frames))))
    require(set(reviews) <= keys, "Review belongs to another run")
    require(set(results) <= keys, "Codex review belongs to another run")
    if tables["needs_review"]:
        # Undoing a decision can reopen a previously completed run.
        (out / "results.csv").unlink(missing_ok=True)
    else:
        tables["results"] = [
            {field: row[field] for field in RESULT_FIELDS} for row in tables["reward_steps"]
        ]
    for name, rows in tables.items():
        if name == "needs_review":
            fields = ["episode_index", "source", "cycle", "proposed_frame", "inspect_frames", "reasons"]
        elif name == "results":
            fields = RESULT_FIELDS
        elif name == "reward_steps":
            fields = list(tables["events"][0])
        else:
            fields = list(rows[0])
        path = out / (name+".csv")
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        tmp.replace(path)
    summary = dict(episodes=len(records), openings=len(tables["events"]),
                   proposed_rewards=sum(r["proposed_count"] for r in tables["episodes"]),
                   auto_rewards=auto, exported_rewards=len(tables["reward_steps"]),
                   pending_episodes=len(pending), pending_sections=len(tables["needs_review"]),
                   reviewed_sections=len(reviews), incomplete_episodes=incomplete)
    if machine:
        summary.update(codex_reviewed=len(results), codex_confirmed=len(approved),
                       codex_changed_frame=changed, codex_no_deposit=sum(f is None for f in approved.values()),
                       codex_second_pass=sum(r.get("stage") == 2 for r in results.values()),
                       codex_errors=sum(r["status"] == "error" for r in results.values()))
        if "weekly_limit" in machine:
            summary["weekly_limit"] = machine["weekly_limit"]
    dump(out / "summary.json", summary)
    return summary


def new_run(root=RAW, *, camera_context=False):
    root = Path(root).expanduser().resolve()
    print(f"원본 데이터 경로: {root}", flush=True)
    print("오른손 파지와 열림 구간을 분석합니다.", flush=True)
    records = []
    for m, state, names in episode_states(root):
        rec = analyze(m, openings(state, names, m))
        if camera_context:
            add_review_traces(rec, state, names)
        records.append(rec)
    RUNS.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=RUNS))
    with table_lock(out):
        dump(out / "analysis.json", dict(root=str(root), records=records))
        dump(out / "human_reviews.json", {})
        summary = publish(out, records, {})
    print(f"Result: {summary}\nTables: {out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--root", type=Path, default=RAW, metavar="SOURCE_DIR",
                     help="Source dataset directory containing meta/, data/ and videos/ (default: %(default)s)")
    src.add_argument("--resume", type=Path, metavar="RUN", help="Reuse an existing run with --codex_review")
    parser.add_argument("--codex_review", "--codex-review", action="store_true",
                        help="Review each flagged sequence with Codex and resolve its final release")
    parser.add_argument("--codex", default="codex", help="Path to the Codex CLI")
    parser.add_argument("--model", help="Optional model override (default: local Codex settings)")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--timeout", default=600, type=int, help="Seconds per Codex review (default: %(default)s)")
    args = parser.parse_args()
    if args.resume and (not args.codex_review or not (args.resume / "analysis.json").is_file()):
        parser.error("--resume requires --codex_review and a run folder containing analysis.json")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    run = args.resume.resolve() if args.resume else new_run(args.root, camera_context=args.codex_review)
    if args.codex_review:
        from codex_review import run_reviews
        run_reviews(run, args)
    if (run / "results.csv").is_file():
        print(f"최종 라벨: {run / 'results.csv'}")
    else:
        print(f'./review_bobbins.py --run "{run}"')
