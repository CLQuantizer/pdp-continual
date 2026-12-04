Re-staged **568 parts**: 16 per baseline life, 55 per keyed life, seeds **156–163**. Bounds with the 1.5× margin: **57.96 / 59.61 minutes**.

256-symbol forgetting probes and 6-of-8 bars applied; T_open unchanged. Short smoke checks 1–4, exact resume, and six offline regressions passed. `results.json`: 1,646 bytes. No scored runs launched; no commit.

Launch from `/root/pdp`:

```sh
setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &
```