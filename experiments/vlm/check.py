"""Quality check sheets: a fixed random sample of sampled frames, both models' raw marks, zoom crops around each mark.

Writes out/check/sheet_NN.jpg and out/check/sample.json. The grader writes out/check/grades.json by hand.
"""
import json, os, random
import cv2, numpy as np
import sweep

CLIP = os.environ["CLIP"]   # path to the same clip sweep.py read
OUTD = os.path.join(sweep.OUT, "check")
os.makedirs(OUTD, exist_ok=True)
N, SEED = 40, 20261230

rows = {b: {r["frame"]: r for r in sweep.load_rows(b)} for b in ("local", "grok")}
frames = sorted(set(rows["local"]) & set(rows["grok"]))
sample = sorted(random.Random(SEED).sample(frames, N))
json.dump({"seed": SEED, "frames": sample}, open(os.path.join(OUTD, "sample.json"), "w"))

COL = {"local": (0, 0, 255), "grok": (255, 200, 0)}
panels = []
cap = cv2.VideoCapture(CLIP)
want = set(sample)
i = 0
while want:
    ok, img = cap.read()
    if not ok:
        break
    if i in want:
        want.discard(i)
        small = cv2.resize(img, (640, 360))
        crops = []
        for b in ("local", "grok"):
            rd = rows[b][i]["read"]
            if rd and rd.get("ball"):
                x, y = int(rd["x"] * 1280), int(rd["y"] * 720)
                cv2.circle(small, (x // 2, y // 2), 12, COL[b], 2)
                cv2.putText(small, b[0].upper(), (x // 2 + 13, y // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[b], 2)
                pad = cv2.copyMakeBorder(img, 60, 60, 60, 60, cv2.BORDER_CONSTANT)
                c = pad[y:y + 120, x:x + 120]
                c = cv2.resize(c, (180, 180), interpolation=cv2.INTER_NEAREST)
                cv2.circle(c, (90, 90), 20, COL[b], 1)
            else:
                c = np.zeros((180, 180, 3), np.uint8)
                cv2.putText(c, "no ball", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[b], 2)
            cv2.putText(c, b, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[b], 1)
            crops.append(c)
        right = np.vstack(crops)  # 360 tall
        panel = np.hstack([small, right])
        cv2.putText(panel, f"f{i} t{i / 30:.2f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append((i, panel))
    i += 1
panels.sort()
for k in range(0, len(panels), 4):
    sheet = np.vstack([p for _, p in panels[k:k + 4]])
    cv2.imwrite(os.path.join(OUTD, f"sheet_{k // 4:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
print("sheets", (len(panels) + 3) // 4, "frames", [f for f, _ in panels])
