"""WASB marks on the same 40 graded frames (out/check/sample.json). Writes out/check/wasb_NN.jpg."""
import json, os
import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = os.environ["CLIP"]                                     # the clip ball_streak.py ran on
STEM = os.path.splitext(os.path.basename(CLIP))[0]
D = os.path.join(ROOT, "out", "check")
os.makedirs(D, exist_ok=True)
sample = json.load(open(os.path.join(ROOT, "results", "graded_frames.json")))["frames"]
rows = {r["frame"]: r for r in map(json.loads, open(os.path.join(ROOT, "out", STEM + ".rows.jsonl")))}
cap = cv2.VideoCapture(CLIP)
want, panels, i = set(sample), [], 0
while want:
    ok, img = cap.read()
    if not ok:
        break
    if i in want:
        want.discard(i)
        r = rows[i]
        small = cv2.resize(img, (640, 360))
        if r["hit"]:
            x, y = int(r["x"]), int(r["y"])
            cv2.circle(small, (x // 2, y // 2), 12, (0, 255, 0), 2)
            pad = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT)
            c = cv2.resize(pad[y:y + 120, x:x + 120], (360, 360), interpolation=cv2.INTER_NEAREST)
            cv2.circle(c, (180, 180), 40, (0, 255, 0), 1)
        else:
            c = np.zeros((360, 360, 3), np.uint8)
            cv2.putText(c, "no ball", (120, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        p = np.hstack([small, c])
        cv2.putText(p, f"f{i} cands {r['cands']} peak {r['peak']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append((i, p))
    i += 1
panels.sort()
for k in range(0, len(panels), 4):
    cv2.imwrite(os.path.join(D, f"wasb_{k // 4:02d}.jpg"), np.vstack([p for _, p in panels[k:k + 4]]), [cv2.IMWRITE_JPEG_QUALITY, 88])
hits = [f for f in sample if rows[f]["hit"]]
print("sample", len(sample), "wasb marks", len(hits), hits)
