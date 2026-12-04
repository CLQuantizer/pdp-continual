Cause: per-symbol Python room masks/dispatch inflated scoring—309 vs 224 seconds in the 128-decision profiles; full-store benchmark 20.21 vs 4.89 seconds.  
Fixed cached routing and native grouped scoring; optimizers retained. First 256 decisions, including 40 replays: exact bits and choices.  
Measured wall cost: 4.009→2.819 s/decision (0.703×; load varied). Conservative operation-cost ratio: **1.045×**.  
Re-staged **15 baseline / 16 keyed parts per life, 248 total**; bounds ≤57.12 minutes with 1.5× margin. Six offline tests passed. [Evidence](/root/pdp/results/w12/SMOKE.md).  
Launch from `/root/pdp`: `setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &`