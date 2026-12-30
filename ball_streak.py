"""ball_streak: find the basketball in every frame with WASB and draw a streak behind it.

Their HRNet weight (basketball column of MODEL_ZOO.md), their preprocessing (letterbox to 512x288, ImageNet norm,
3 consecutive RGB frames stacked to 9 channels), their concomp heatmap postprocessor at score 0.5, and their online
tracker (max_disp 300 px, quality = -distance to the constant-acceleration prediction). Only the CUDA assert is skipped:
the model is built directly here instead of through their runner.

  python ball_streak.py --clip game.mp4 --threshold 0.15        -> out/game.rows.jsonl, out/game.run.json
  python ball_streak.py draw --clip game.mp4                      -> out/game.streak.mp4

Runs on Apple MPS, NVIDIA CUDA, or CPU (picked automatically).
"""
import json, os, subprocess, sys, time
import cv2, numpy as np, torch, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
WASB_SRC = os.path.join(HERE, "third_party", "WASB-SBDT", "src")


def _load(name, rel):
    """Load one WASB source file by path, skipping its package __init__ (which pulls pandas, hydra and more)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(WASB_SRC, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HRNet = _load("wasb_hrnet", "models/hrnet.py").HRNet
_img = _load("wasb_image", "utils/image.py")
get_affine_transform, affine_transform = _img.get_affine_transform, _img.affine_transform

CLIP = None
WEIGHT = os.path.join(HERE, "weights", "wasb_basketball_best.pth.tar")
OUT = os.path.join(HERE, "out")
IN_W, IN_H = 512, 288
SCORE_T = 0.15
MAX_DISP = 300.0
FPS = 30.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def build():
    cfg = yaml.safe_load(open(os.path.join(WASB_SRC, "configs", "model", "wasb.yaml")))
    cfg.pop("defaults", None)
    from omegaconf import OmegaConf
    model = HRNet(OmegaConf.create(cfg))
    ck = torch.load(WEIGHT, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    return model.to(dev).eval(), dev


def blobs(hm, inv):
    """Their concomp postprocessor: connected components above 0.5, heat-weighted centre, score = heat sum."""
    out = []
    if hm.max() <= SCORE_T:
        return out
    _, th = cv2.threshold(hm, SCORE_T, 1, cv2.THRESH_BINARY)
    n, lab = cv2.connectedComponents(th.astype(np.uint8))
    for m in range(1, n):
        ys, xs = np.where(lab == m)
        w = hm[ys, xs]
        xy = np.array([np.sum(xs * w) / w.sum(), np.sum(ys * w) / w.sum()])
        out.append({"xy": affine_transform(xy, inv), "score": float(w.sum())})
    return out


class Online:
    """Their OnlineTracker, frame ids are absolute frame numbers."""
    def __init__(self):
        self.xy, self.vis = {}, {}

    def update(self, fid, dets):
        if fid - 1 in self.vis and self.vis[fid - 1]:
            dets = [d for d in dets if np.linalg.norm(d["xy"] - self.xy[fid - 1]) < MAX_DISP]
        pred = None
        if all(self.vis.get(fid - k, False) for k in (1, 2, 3)):
            x1, x2, x3 = self.xy[fid - 1], self.xy[fid - 2], self.xy[fid - 3]
            acc = (x1 - x2) - (x2 - x3); vel = (x1 - x2) + acc
            pred = x1 + vel + acc / 2
        best, pick = -np.inf, None
        for d in dets:
            s = d["score"] - (np.linalg.norm(pred - d["xy"]) if pred is not None else 0.0)
            if s > best:
                best, pick = s, d
        self.vis[fid] = pick is not None
        if pick is not None:
            self.xy[fid] = pick["xy"]
        return pick, best


def stem():
    return os.path.splitext(os.path.basename(CLIP))[0]


def run():
    model, dev = build()
    global FPS
    cap = cv2.VideoCapture(CLIP)
    FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    c, s = np.array([W / 2., H / 2.], np.float32), max(H, W) * 1.0
    trans = get_affine_transform(c, s, 0, [IN_W, IN_H])
    inv = get_affine_transform(c, s, 0, [IN_W, IN_H], inv=1)
    trk = Online()
    rows, buf, fid0 = [], [], 0
    t_model = 0.0
    t0 = time.perf_counter()
    fid = 0
    with torch.inference_mode():
        while True:
            ok, bgr = cap.read()
            if ok:
                fid += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                x = cv2.warpAffine(rgb, trans, (IN_W, IN_H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.
                buf.append(((x - MEAN) / STD).transpose(2, 0, 1))
            if len(buf) == 3 or (not ok and buf):
                while len(buf) < 3:              # pad the tail by repeating the last frame
                    buf.append(buf[-1])
                inp = torch.from_numpy(np.concatenate(buf, 0)[None]).to(dev)
                tm = time.perf_counter()
                hms = model(inp)[0].sigmoid()[0].float().cpu().numpy()   # (3, 288, 512)
                t_model += time.perf_counter() - tm
                for k in range(3):
                    f = fid0 + k
                    if f >= fid:
                        break
                    dets = blobs(hms[k], inv)
                    pick, score = trk.update(f, dets)
                    rows.append({"frame": f, "t": round(f / FPS, 4), "cands": len(dets),
                                 "hit": pick is not None,
                                 "x": round(float(pick["xy"][0]), 1) if pick else None,
                                 "y": round(float(pick["xy"][1]), 1) if pick else None,
                                 "score": round(float(pick["score"]), 2) if pick else None,
                                 "peak": round(float(hms[k].max()), 3)})
                fid0 += 3
                buf = []
            if not ok:
                break
    wall = time.perf_counter() - t0
    with open(os.path.join(OUT, stem() + ".rows.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summ = {"frames": len(rows), "hits": sum(r["hit"] for r in rows), "device": dev,
            "wall_s": round(wall, 1), "model_s": round(t_model, 1), "fps_end_to_end": round(len(rows) / wall, 1)}
    json.dump(summ, open(os.path.join(OUT, stem() + ".run.json"), "w"), indent=1)
    print(json.dumps(summ))


def run_tiled():
    """Same model on 4 overlapping 704x396 tiles (2x2, 128 px overlap). Each tile is letterboxed to 512x288 by the same
    affine, so the ball is 512/704 of native instead of 512/1280. Blobs map back to frame pixels, duplicates within 24 px
    keep the higher score, then the same online tracker runs."""
    model, dev = build()
    global FPS
    cap = cv2.VideoCapture(CLIP)
    FPS = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    TW, TH = 704, 396
    offs = [(0, 0), (W - TW, 0), (0, H - TH), (W - TW, H - TH)]
    c, s = np.array([TW / 2., TH / 2.], np.float32), max(TH, TW) * 1.0
    trans = get_affine_transform(c, s, 0, [IN_W, IN_H])
    inv = get_affine_transform(c, s, 0, [IN_W, IN_H], inv=1)
    trk = Online()
    rows, bufs, fid0, fid, t_model = [], [], 0, 0, 0.0
    t0 = time.perf_counter()
    with torch.inference_mode():
        while True:
            ok, bgr = cap.read()
            if ok:
                fid += 1
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                tiles = []
                for ox, oy in offs:
                    x = cv2.warpAffine(rgb[oy:oy + TH, ox:ox + TW], trans, (IN_W, IN_H), flags=cv2.INTER_LINEAR).astype(np.float32) / 255.
                    tiles.append(((x - MEAN) / STD).transpose(2, 0, 1))
                bufs.append(tiles)
            if len(bufs) == 3 or (not ok and bufs):
                while len(bufs) < 3:
                    bufs.append(bufs[-1])
                inp = np.stack([np.concatenate([bufs[k][t] for k in range(3)], 0) for t in range(4)])   # (4, 9, 288, 512)
                tm = time.perf_counter()
                hms = model(torch.from_numpy(inp).to(dev))[0].sigmoid().float().cpu().numpy()      # (4, 3, 288, 512)
                t_model += time.perf_counter() - tm
                for k in range(3):
                    f = fid0 + k
                    if f >= fid:
                        break
                    dets = []
                    for t, (ox, oy) in enumerate(offs):
                        for d in blobs(hms[t, k], inv):
                            d["xy"] = d["xy"] + np.array([ox, oy])
                            j = next((n for n, e in enumerate(dets) if np.linalg.norm(e["xy"] - d["xy"]) < 24), None)
                            if j is None:
                                dets.append(d)
                            elif d["score"] > dets[j]["score"]:
                                dets[j] = d
                    pick, score = trk.update(f, dets)
                    rows.append({"frame": f, "t": round(f / FPS, 4), "cands": len(dets), "hit": pick is not None,
                                 "x": round(float(pick["xy"][0]), 1) if pick else None,
                                 "y": round(float(pick["xy"][1]), 1) if pick else None,
                                 "score": round(float(pick["score"]), 2) if pick else None,
                                 "peak": round(float(hms[:, k].max()), 3)})
                fid0 += 3
                bufs = []
            if not ok:
                break
    wall = time.perf_counter() - t0
    with open(os.path.join(OUT, stem() + ".rows.jsonl"), "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summ = {"frames": len(rows), "hits": sum(r["hit"] for r in rows), "device": dev, "tiles": 4, "threshold": SCORE_T,
            "wall_s": round(wall, 1), "model_s": round(t_model, 1), "fps_end_to_end": round(len(rows) / wall, 1)}
    json.dump(summ, open(os.path.join(OUT, stem() + ".run.json"), "w"), indent=1)
    print(json.dumps(summ))


def keep_runs(rows, min_len=5, min_span=25.0):
    """Streak rule: a run of consecutive hits is drawn only if it lasts >= min_len frames and the mark spans
    >= min_span px. Held or racked balls and one-frame heads fail it; a moving ball passes."""
    keep, i = {}, 0
    while i < len(rows):
        if not rows[i]["hit"]:
            i += 1; continue
        j = i
        while j < len(rows) and rows[j]["hit"]:
            j += 1
        xs = [rows[k]["x"] for k in range(i, j)]; ys = [rows[k]["y"] for k in range(i, j)]
        span = np.hypot(max(xs) - min(xs), max(ys) - min(ys))
        if j - i >= min_len and span >= min_span:
            for k in range(i, j):
                keep[rows[k]["frame"]] = (rows[k]["x"], rows[k]["y"])
        i = j
    return keep


def draw():
    rows = [json.loads(l) for l in open(os.path.join(OUT, stem() + ".rows.jsonl"))]
    pts = keep_runs(rows)
    obs = dict(pts)
    ks = sorted(pts)
    for a, b in zip(ks, ks[1:]):              # bridge gaps of <= 4 frames for the trail only; the circle stays on observed frames
        if 1 < b - a <= 5 and np.hypot(pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]) < MAX_DISP:
            for f in range(a + 1, b):
                u = (f - a) / (b - a)
                pts[f] = (pts[a][0] + u * (pts[b][0] - pts[a][0]), pts[a][1] + u * (pts[b][1] - pts[a][1]))
    cap = cv2.VideoCapture(CLIP)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    outp = os.path.join(OUT, stem() + ".streak.mp4")
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-",
                           "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2:0:0",
                           "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", outp], stdin=subprocess.PIPE)
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        run = []
        for f in range(i, i - 20, -1):           # unbroken run of hits ending here, joined only when one frame apart
            if f in pts and (not run or np.hypot(pts[f][0] - run[0][0], pts[f][1] - run[0][1]) < MAX_DISP):
                run.insert(0, pts[f])
            else:
                break
        for k in range(1, len(run)):
            a, b = run[k - 1], run[k]
            cv2.line(img, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 140, 255), max(1, int(7 * k / len(run))), cv2.LINE_AA)
        if i in obs:
            cv2.circle(img, (int(obs[i][0]), int(obs[i][1])), 13, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, f"f{i} t{i / fps:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        ff.stdin.write(img.tobytes())
        i += 1
    ff.stdin.close(); ff.wait()
    print(outp, i, "frames,", len(pts), "with a ball mark")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Track a basketball with WASB and draw a streak.")
    ap.add_argument("cmd", nargs="?", default="run", choices=["run", "draw"], help="run: write rows; draw: render the streak video")
    ap.add_argument("--clip", required=True, help="video file (any resolution, ideally 25-60 fps)")
    ap.add_argument("--threshold", type=float, default=SCORE_T, help="heatmap cutoff; 0.5 is the paper default, 0.15 measured best here")
    ap.add_argument("--tile", action="store_true", help="also run on 4 overlapping crops (4x slower; did not help in our test)")
    a = ap.parse_args()
    CLIP, SCORE_T = a.clip, a.threshold
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(WEIGHT):
        sys.exit("weights missing: run scripts/setup.sh first")
    if a.cmd == "draw":
        draw()
    elif a.tile:
        run_tiled()
    else:
        run()
