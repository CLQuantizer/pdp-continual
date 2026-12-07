Staged **258 private CPU parts**: seeds **172–177**, 15 base + 28 stale4 parts per seed; bars 1–2 require **5 of 6**. Eight seeds required 344 parts.

Removed three overwritten rescoring passes. Exactness, dose, resume and six offline regression checks passed. [Details](/root/pdp/results/w13b/SMOKE.md). Verification exceeded the rough 90-minute budget.

Orchestrator launch from `/root/pdp`:

```sh
setsid .venv/bin/python -u kaggle/w13b/dispatch.py >> results/w13b/dispatch.log 2>&1 < /dev/null &
```

No kernels launched or commits made.