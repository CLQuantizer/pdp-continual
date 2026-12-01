Staged **120 private CPU parts** for 24 lives, seeds **144–155**. Experiment code, constants and bars are unchanged.

Both seed-144 resume checks were exact. Layout, isolated imports and five regression tests passed. Pending reports contain **0/24 scored lives**. Local validation exceeded the rough hour budget. No network or commits.

From `/root/pdp`, the orchestrator launches:

```bash
setsid .venv/bin/python kaggle/w11c/dispatch.py > results/w11c/dispatch.log 2>&1 < /dev/null &
```

[Handoff and verification details](/root/pdp/kaggle/w11c/README.md)