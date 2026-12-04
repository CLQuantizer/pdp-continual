Implemented and staged **948 private CPU kernels**. Part bounds: **57.84 / 59.53 minutes**. Six offline tests and smoke checks passed; [scope and timings](/root/pdp/results/w12/SMOKE.md) include baseline’s isolated-copy before-visit check. Local smoke took 2.65 hours. No kernels launched or commits made.

Launch from `/root/pdp`:

```sh
setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &
```