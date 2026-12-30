# Results and method

Test date: December 30, 2026. Machine: MacBook Pro, Apple M3 Max, 36 GB.

## The clip

- A public high-school basketball webcast, second quarter, cut to 180 s with ffmpeg.
- 1280×720, 30 fps, 5,400 frames, fixed gym camera.
- Not included in this repository.

## How accuracy was graded

1. 40 frames were drawn at random (seed `20261230`) from the 1,080 frames sampled at 6 per second.
   The list is in [`results/graded_frames.json`](../results/graded_frames.json).
2. For each method, each frame got a zoomed crop around the mark.
3. A frame counts as **on** only when the circle overlaps the game ball. Anything else is **off**. A "no ball"
   answer is right only when the game ball was not in play.
4. The game ball was in play in 35 of the 40 frames. The other 5 were a timeout.

Grades: [`results/vlm_grades.json`](../results/vlm_grades.json) and [`results/wasb_grades.json`](../results/wasb_grades.json).
Timing and token counts: [`results/run_summaries.json`](../results/run_summaries.json).

## Approach 1: ask a vision-language model about each frame

`experiments/vlm/sweep.py`. Every 5th frame (6 per second, 20 percent) goes to the model with one prompt:
*find the basketball, answer JSON `{"ball": true, "x": …, "y": …}` as fractions of the frame, or `{"ball": false}`.*
Then 5-second windows sliding by 3 seconds keep a sighting only if a neighbouring sighting is reachable at ball speed,
and a frame read by two windows must be kept by both.

| | Local LFM2.5-VL-1.6B 4-bit (MLX) | Grok 4.20 non-reasoning (xAI API) |
|---|---|---|
| Frames read | 1,080 | 1,080 |
| Wall time | 725.8 s, one at a time | 89.5 s, 8 parallel requests |
| Median per frame | 0.656 s | 0.626 s |
| Valid JSON | 1,080 | 1,080 |
| Said a ball was visible | 401 | 1,051 |
| Kept by the windows | 358 | 1,001 |
| Input tokens | 934,200 | 1,319,760 |
| Cost | $0 | $1.56 |
| **On the ball, 40 graded** | **0 of 14 marks** | **5 of 40 marks** |

Every Grok hit was a ball held still: a free-throw shooter, and a referee at an inbound. Its other marks landed on
the crowd, walls, chairs, and shoes. Local said "no ball" on 21 frames where the ball was in play. The windows
removed only 11 and 5 percent, because two wrong marks close together still pass a closeness check.

**Finding:** a general vision-language model reading one downscaled frame cannot find a 20–25 px ball. Speed is not
the limit.

## Approach 2: a model built for small fast balls (adopted)

`ball_streak.py`. WASB (HRNet backbone, 3 frames in, 3 heatmaps out, 512×288 input), the published basketball weight
(sha256 `8d1ba987…b7e948`), the authors' preprocessing, heatmap blob detection, and online tracker. The authors'
runner requires CUDA; this tool builds the model directly so it runs on Apple MPS, CUDA, or CPU.

| Setting | Wall time, 5,400 frames | Frames with a mark | Marks on 40 graded | On the ball |
|---|---|---|---|---|
| Threshold 0.50 (paper default) | 50.3 s | 964 | 4 | 4 |
| Threshold 0.25 | 50.9 s | 1,436 | 9 | not graded |
| Threshold 0.15 | 51.7 s | 1,838 | 13 | 10 |
| **Threshold 0.15 + streak rule** | **51.7 s** | **1,298 drawn** | **8** | **8** |
| 4 overlapping crops, threshold 0.30 | 192.9 s | 1,755 | 13 | 8 |

The 3 wrong marks at 0.15 were a referee's head, a player's head (one frame), and a ball on the rack during the
timeout. The streak rule removes runs shorter than 5 frames or moving less than 25 px. It removed all 3 and kept
the ball in flight at a release, during dribbles, at a shot, and held at a hip.

Splitting the frame into 4 crops made the ball larger to the model but cost 4 times the time and did not add hits.

## Earlier attempts (before this repository)

From the same project's October and November logs, on similar webcast footage:

| Method | Result |
|---|---|
| YOLO26n, COCO "sports ball" class | Boxed a floor logo and a hip |
| Template and colour follow from a seed box | Stuck on the floor, then moved to an orange jersey |
| One click at release, then follow moving orange pixels | Median 5.2 px from hand marks during flight; needs a person's click |
| Parabola fit from release | Median 10 px on one shot; free flight only |
| RF-DETR Small trained on 464 NBA frames + gated linker | Coverage 41–49 percent; held a backboard for about 100 frames |
| YOLOv3 + CSRT (CVBallTracking) | No box at its 0.8 cutoff, so CSRT never started |

The common failure was judging one frame alone. WASB reads three frames, so the ball's motion is part of the evidence.

## Next steps the numbers support

1. **Grade one phone clip** the same way: 40 random frames, zoom crops, on/off.
2. **Train on this gym.** Hand-mark 300–500 frames (ball centre, or "not visible") and train WASB from the published
   weight. WASB-SBDT ships the training code.
3. **Keep the person in the loop.** The rows are measurements; the coach confirms and tags.
