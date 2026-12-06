Implemented and smoke-tested; staged **224 private CPU parts**: **14 per life**, with a **58.06-minute bound at 1.5× margin**. All offline checks passed. Nothing launched or committed.

From `/root/pdp`:

```sh
setsid .venv/bin/python -u kaggle/w13/dispatch.py >> results/w13/dispatch.log 2>&1 < /dev/null &
```

[Smoke report and provenance](/root/pdp/results/w13/SMOKE.md)