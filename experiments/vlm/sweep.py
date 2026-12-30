"""Ball sweep: read 6 frames a second, ask a vision model where the ball is, write one row per frame.

Usage:
  python sweep.py read  --clip CLIP --backend local|grok [--workers N]
  python sweep.py link  --backend NAME
  python sweep.py draw  --clip CLIP --backend NAME
Rows land in out/<backend>.rows.jsonl. Frames stay in memory; nothing but rows is written.
"""
import argparse, base64, io, json, os, re, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
STEP = 5            # every 5th frame of a 30 fps clip = 6 frames a second = 20 percent
WIN_S, SLIDE_S = 5.0, 3.0
PROMPT = (
    "This is a frame from a basketball game. Find the basketball, the orange game ball. "
    "Answer with JSON only and no other text: {\"ball\": true, \"x\": X, \"y\": Y} where X and Y are the "
    "center of the ball as fractions from 0 to 1 of the image width and height, measured from the top-left corner. "
    "If the ball is not visible, answer {\"ball\": false}."
)
LOCAL_MODEL = "mlx-community/LFM2.5-VL-1.6B-4bit"
GROK_MODEL = "grok-4.20-0309-non-reasoning"


def sampled_frames(clip):
    """Yield (frame index, t seconds, JPEG bytes) for every STEP-th frame."""
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if i % STEP == 0:
            ok2, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            yield i, round(i / fps, 4), jpg.tobytes()
        i += 1
    cap.release()


def parse(text):
    m = re.search(r"\{.*?\}", text or "", re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None
    if d.get("ball") is True:
        try:
            x, y = float(d["x"]), float(d["y"])
        except Exception:
            return None
        if x > 1.0 or y > 1.0:            # some models answer in pixels or per-mille
            return None
        return {"ball": True, "x": x, "y": y}
    if d.get("ball") is False:
        return {"ball": False}
    return None


class Local:
    name = "local"

    def __init__(self):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template
        self.model, self.processor = load(LOCAL_MODEL)
        self.prompt = apply_chat_template(self.processor, self.model.config, PROMPT, num_images=1)

    def ask(self, jpg):
        from mlx_vlm import generate
        from PIL import Image
        img = Image.open(io.BytesIO(jpg)).convert("RGB")
        t0 = time.perf_counter()
        r = generate(self.model, self.processor, self.prompt, image=[img], max_tokens=48, temperature=0.0, verbose=False)
        dt = time.perf_counter() - t0
        text = getattr(r, "text", r)
        return text, dt, {"prompt_tokens": getattr(r, "prompt_tokens", None), "completion_tokens": getattr(r, "generation_tokens", None)}


class Grok:
    name = "grok"

    def token(self):
        if os.environ.get("XAI_API_KEY"):
            return os.environ["XAI_API_KEY"]
        d = json.load(open(os.path.expanduser("~/.hermes/auth.json")))      # Hermes xAI login, if present
        return d["providers"]["xai-oauth"]["tokens"]["access_token"]

    def ask(self, jpg):
        import urllib.request
        body = {
            "model": GROK_MODEL, "temperature": 0, "max_tokens": 48,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpg).decode(), "detail": "high"}},
                {"type": "text", "text": PROMPT}]}],
        }
        req = urllib.request.Request("https://api.x.ai/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.token(), "Content-Type": "application/json"})
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                j = json.load(urllib.request.urlopen(req, timeout=60))
                dt = time.perf_counter() - t0
                return j["choices"][0]["message"]["content"], dt, j.get("usage", {})
            except Exception as ex:
                if attempt == 3:
                    return "ERROR " + str(ex), time.perf_counter() - t0, {}
                time.sleep(2 * (attempt + 1))


def cmd_read(a):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.backend}.rows.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["frame"] for l in open(path)}
    be = Local() if a.backend == "local" else Grok()
    todo = [f for f in sampled_frames(a.clip) if f[0] not in done]
    print(f"{a.backend}: {len(done)} done, {len(todo)} to read", flush=True)
    t_start = time.perf_counter()

    def one(f):
        i, t, jpg = f
        text, dt, usage = be.ask(jpg)
        return {"frame": i, "t": t, "raw": text, "read": parse(text), "latency_s": round(dt, 4), "usage": usage}

    with open(path, "a") as fh:
        if a.workers <= 1:
            for n, f in enumerate(todo, 1):
                fh.write(json.dumps(one(f)) + "\n"); fh.flush()
                if n % 60 == 0:
                    print(f"  {n}/{len(todo)} {time.perf_counter() - t_start:.1f}s", flush=True)
        else:
            with ThreadPoolExecutor(a.workers) as ex:
                for n, row in enumerate(ex.map(one, todo), 1):
                    fh.write(json.dumps(row) + "\n"); fh.flush()
                    if n % 60 == 0:
                        print(f"  {n}/{len(todo)} {time.perf_counter() - t_start:.1f}s", flush=True)
    wall = time.perf_counter() - t_start
    json.dump({"backend": a.backend, "frames_read_this_run": len(todo), "wall_s": round(wall, 2), "workers": a.workers},
              open(os.path.join(OUT, f"{a.backend}.run.json"), "w"), indent=1)
    print(f"wall {wall:.1f}s")


def load_rows(backend):
    rows = [json.loads(l) for l in open(os.path.join(OUT, f"{backend}.rows.jsonl"))]
    return sorted({r["frame"]: r for r in rows}.values(), key=lambda r: r["frame"])


W, H = 1280, 720
MAX_PX_PER_STEP = 150.0     # a pass is about 75 px per sampled step on this camera; double for headroom


def link_window(pts):
    """Within one window keep a sighting only if another sighting within 2 steps is reachable at ball speed."""
    keep = []
    for k, (f, x, y) in enumerate(pts):
        for m, (g, u, v) in enumerate(pts):
            if m == k:
                continue
            steps = abs(g - f) / STEP
            if 0 < steps <= 2 and np.hypot(u - x, v - y) <= MAX_PX_PER_STEP * steps:
                keep.append(f)
                break
    return set(keep)


def cmd_link(a):
    rows = load_rows(a.backend)
    seen = {r["frame"]: (r["read"]["x"] * W, r["read"]["y"] * H) for r in rows if r["read"] and r["read"].get("ball")}
    t_end = max(r["t"] for r in rows)
    windows, votes = [], {}
    s = 0.0
    while s < t_end:
        fr = [r["frame"] for r in rows if s <= r["t"] < s + WIN_S]
        pts = [(f, *seen[f]) for f in fr if f in seen]
        kept = link_window(pts)
        windows.append({"start_s": s, "frames": len(fr), "sightings": len(pts), "kept": len(kept)})
        for f in fr:
            votes.setdefault(f, []).append(f in kept)
        s += SLIDE_S
    # final step: a frame read by two windows is kept only when both windows kept it
    track = [{"frame": f, "x": round(seen[f][0], 1), "y": round(seen[f][1], 1), "windows": len(v)}
             for f, v in sorted(votes.items()) if f in seen and all(v)]
    parsed = sum(1 for r in rows if r["read"] is not None)
    lat = [r["latency_s"] for r in rows]
    summary = {
        "backend": a.backend, "frames_sampled": len(rows), "answers_parsed": parsed,
        "ball_said_visible": len(seen), "kept_after_windows": len(track), "windows": len(windows),
        "latency_median_s": round(statistics.median(lat), 3), "latency_p95_s": round(sorted(lat)[int(0.95 * len(lat)) - 1], 3),
        "latency_sum_s": round(sum(lat), 1),
        "prompt_tokens": sum((r["usage"] or {}).get("prompt_tokens") or 0 for r in rows),
        "completion_tokens": sum((r["usage"] or {}).get("completion_tokens") or 0 for r in rows),
        "cost_usd": round(sum((r["usage"] or {}).get("cost_in_usd_ticks") or 0 for r in rows) * 1e-10, 4),
        "errors": sum(1 for r in rows if str(r["raw"]).startswith("ERROR")),
    }
    run = os.path.join(OUT, f"{a.backend}.run.json")
    if os.path.exists(run):
        summary["wall_s"] = json.load(open(run))["wall_s"]
        summary["workers"] = json.load(open(run))["workers"]
    json.dump({"summary": summary, "windows": windows, "track": track}, open(os.path.join(OUT, f"{a.backend}.track.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def cmd_draw(a):
    d = json.load(open(os.path.join(OUT, f"{a.backend}.track.json")))
    pts = {p["frame"]: (p["x"], p["y"]) for p in d["track"]}
    keys = sorted(pts)
    # streak at full frame rate: join two kept points only when they are at most 3 samples (0.5 s) apart
    path = {}
    for f0, f1 in zip(keys, keys[1:]):
        path[f0] = pts[f0]
        (x0, y0), (x1, y1) = pts[f0], pts[f1]
        steps = (f1 - f0) / STEP
        if f1 - f0 <= 3 * STEP and np.hypot(x1 - x0, y1 - y0) <= MAX_PX_PER_STEP * steps:
            for f in range(f0 + 1, f1):
                u = (f - f0) / (f1 - f0)
                path[f] = (x0 + u * (x1 - x0), y0 + u * (y1 - y0))
    if keys:
        path[keys[-1]] = pts[keys[-1]]
    color = (0, 0, 255) if a.backend == "local" else (255, 200, 0)
    cap = cv2.VideoCapture(a.clip)
    outp = os.path.join(OUT, f"{a.backend}.streak.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30", "-i", "-",
                           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", outp],
                          stdin=subprocess.PIPE)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        trail = [path[f] for f in range(i - 15, i + 1) if f in path]
        run = []
        for f in range(i, i - 16, -1):          # only the unbroken run ending at this frame
            if f in path:
                run.insert(0, path[f])
            else:
                break
        for k in range(1, len(run)):
            a_, b_ = run[k - 1], run[k]
            cv2.line(img, (int(a_[0]), int(a_[1])), (int(b_[0]), int(b_[1])), color, max(1, int(6 * k / len(run))), cv2.LINE_AA)
        if i in pts:
            cv2.circle(img, (int(pts[i][0]), int(pts[i][1])), 14, color, 2, cv2.LINE_AA)
        cv2.putText(img, f"{a.backend} f{i} t{i / 30:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
        i += 1
    ff.stdin.close(); ff.wait()
    print(outp, "frames", i, "with streak", len(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["read", "link", "draw"])
    p.add_argument("--clip", required=False, help="video file (required for read and draw)")
    p.add_argument("--backend", default="local")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    {"read": cmd_read, "link": cmd_link, "draw": cmd_draw}[a.cmd](a)
