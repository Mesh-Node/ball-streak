# ball-streak

Find the basketball in game video and draw a streak behind it. Runs on a laptop. The video stays on your machine.

ball-streak is a measurement tool. It records where the ball is, frame by frame, as numbers a person can check. It
does not judge a decision. A coach still tags the possession.

## What it does

1. **Finds the ball.** A small published model (WASB, BMVC 2023) reads three frames in a row and marks where a small,
   fast ball is. Reading frames in sequence is what lets it tell the moving ball from a round head or an orange logo.
2. **Keeps one ball.** A tracker predicts the next position from the last three and takes the nearest mark.
3. **Keeps the moving ball.** A run of marks is drawn only when it lasts at least 5 frames and travels at least 25 px.
   A held ball, a ball on the rack, and a one-frame head drop out.
4. **Draws the streak.** A trail follows the ball. The green circle appears only on frames where the ball was seen.

Output per clip, in `out/`:

| File | Contents |
|---|---|
| `<clip>.rows.jsonl` | One row per frame: `frame`, `t` (seconds), `hit`, `x`, `y` (pixels), `score`, `cands`, `peak` |
| `<clip>.run.json` | Frame count, hits, device, time taken |
| `<clip>.streak.mp4` | The clip with the streak drawn on it |

## Quick start

macOS (Apple Silicon), Linux, or Windows with WSL. Needs Python 3.10+, git, and ffmpeg.

```bash
git clone https://github.com/Mesh-Node/ball-streak.git
cd ball-streak
bash scripts/setup.sh                                   # venv, WASB code at a pinned commit, weight checked by sha256
.venv/bin/python ball_streak.py --clip my_game.mp4      # writes out/my_game.rows.jsonl
.venv/bin/python ball_streak.py draw --clip my_game.mp4 # writes out/my_game.streak.mp4
```

Cut a section first if the game is long:

```bash
ffmpeg -ss 00:12:30 -i full_game.mp4 -t 180 -an -c:v libx264 -crf 18 my_game.mp4
```

Options: `--threshold` (default 0.15; lower finds more and risks more wrong marks; 0.5 is the paper's default) and
`--tile` (reads four crops; measured slower with no gain, kept for testing).

## Measured result

One 3-minute high-school webcast clip (1280×720, 30 fps, 5,400 frames), MacBook Pro M3 Max. Accuracy was graded by
eye on the same 40 randomly drawn frames for every method. Full method and numbers: [docs/RESULTS.md](docs/RESULTS.md).

| Method | Time for 3 min | Marks on the ball (40 graded frames) |
|---|---|---|
| Local vision-language model, LFM2.5-VL-1.6B, 6 frames/s | 726 s | 0 of 14 |
| Grok 4.20 via API, 6 frames/s | 90 s, $1.56 | 5 of 40, all a ball held still |
| **ball-streak (WASB, threshold 0.15, streak rule)** | **52 s, every frame** | **8 of 8** |

Speed is about 104 frames a second on the M3 Max GPU, faster than real time.

## What to know before relying on it

- **Coverage.** On this clip the streak covers about a quarter of the frames. The ball was in play in 35 of the 40
  graded frames; ball-streak put a correct mark on 10 of them at threshold 0.15, and 8 survived the streak rule.
  Where it draws, it was right; it also leaves gaps.
- **Trained on NBA broadcasts.** The published weight comes from NBA TV footage. A high-school gym and a phone camera
  look different. Training on a few hundred hand-marked frames from your own gym is the standard way to raise coverage.
- **Phone video is untested.** All numbers above are from a fixed webcast camera. A hand-held phone moves the picture;
  the first phone clip should be graded the same way before anyone relies on it.
- **Pixel settings assume 720p.** The 300 px jump limit and the 25 px streak rule were set on 1280×720. For 4K phone
  video, scale them up (or downscale the video to 720p first).
- **Footage is not in this repo.** The test clip and every frame from it stay off GitHub. The players are minors.

## Repository layout

```
ball_streak.py          the tool
scripts/setup.sh        one-time setup
results/                measured summaries and frame-by-frame grades (numbers only, no images)
docs/RESULTS.md         method, numbers, and what was tried before
experiments/vlm/        the vision-language-model comparison (local LFM2.5-VL and Grok)
experiments/check_wasb.py  builds the zoom sheets used for grading
```

## Credits

WASB-SBDT by NTT Communications (MIT): Tarashima et al., *Widely Applicable Strong Baseline for Sports Ball Detection
and Tracking*, BMVC 2023. See [NOTICE.md](NOTICE.md).

## License

MIT. See [LICENSE](LICENSE).
