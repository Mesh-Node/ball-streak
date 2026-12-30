#!/usr/bin/env bash
# One-time setup: Python env, the WASB code at a pinned commit, and the WASB basketball weight (checked by sha256).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python3}
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q -U pip
.venv/bin/pip install -q -r requirements.txt

WASB_COMMIT=923462c
if [ ! -d third_party/WASB-SBDT ]; then
  mkdir -p third_party
  git clone -q https://github.com/nttcom/WASB-SBDT.git third_party/WASB-SBDT
fi
git -C third_party/WASB-SBDT checkout -q "$WASB_COMMIT"

WEIGHT=weights/wasb_basketball_best.pth.tar
SHA=8d1ba9870d0a6ab37b06ab82bed593c6c09133e713810bac475d0c000bb7e948
mkdir -p weights
if [ ! -f "$WEIGHT" ]; then
  # Google Drive id from MODEL_ZOO.md in nttcom/WASB-SBDT, basketball column, WASB row.
  .venv/bin/gdown -q 1nfECuSyJvPUmz3njZCdFERSQQbERt8FU -O "$WEIGHT"
fi
GOT=$(shasum -a 256 "$WEIGHT" 2>/dev/null || sha256sum "$WEIGHT")
case "$GOT" in
  "$SHA"*) echo "weight ok: $WEIGHT" ;;
  *) echo "weight sha256 mismatch: $GOT" >&2; exit 1 ;;
esac
echo "setup done. Next: .venv/bin/python ball_streak.py --clip your_clip.mp4 && .venv/bin/python ball_streak.py draw --clip your_clip.mp4"
