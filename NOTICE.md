# Third-party notices

## WASB-SBDT (model code and basketball weight)

ball_streak.py imports the HRNet model, the affine helpers, and reimplements the heatmap postprocessor and online
tracker from WASB-SBDT. `scripts/setup.sh` clones that repository at commit `923462c` and downloads the basketball
weight listed in its MODEL_ZOO.md. Neither is copied into this repository.

- Repository: https://github.com/nttcom/WASB-SBDT
- Paper: Tarashima et al., "Widely Applicable Strong Baseline for Sports Ball Detection and Tracking", BMVC 2023, https://arxiv.org/abs/2311.05237
- License: MIT

```
MIT License

Copyright (c) 2023 NTT Communications Corporation
```

## Liquid AI LFM2.5-VL and xAI Grok

Used only in `experiments/vlm/` for the comparison. The LFM2.5-VL weight is downloaded by mlx-vlm from
`mlx-community/LFM2.5-VL-1.6B-4bit`. Grok is called through the xAI API with your own key.
