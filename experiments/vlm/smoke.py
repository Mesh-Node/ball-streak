"""Smoke test: the same 6 sampled frames through both backends."""
import itertools, time, sweep, os

CLIP = os.environ["CLIP"]   # path to the same clip sweep.py read
frames = list(itertools.islice(sweep.sampled_frames(CLIP), 0, 900, 150))
print("frames", [f[0] for f in frames], flush=True)
t = time.perf_counter(); L = sweep.Local(); print("local load", round(time.perf_counter() - t, 1), "s", flush=True)
G = sweep.Grok()
for i, tt, jpg in frames:
    lt, ld, lu = L.ask(jpg)
    gt, gd, gu = G.ask(jpg)
    print(i, "LOCAL", round(ld, 2), repr(lt[:90]), sweep.parse(lt), lu, flush=True)
    print(i, "GROK ", round(gd, 2), repr(gt[:90]), sweep.parse(gt),
          {k: gu.get(k) for k in ("prompt_tokens", "completion_tokens")}, gu.get("cost_in_usd_ticks"), flush=True)
