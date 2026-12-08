Implemented and staged **240 CPU parts**: seeds **180–185**, with the registered **5-of-6** fallback. Maximum part bound: **59.5 minutes**, including the 1.5× margin.

[Smoke checks passed](/root/pdp/results/w14/SMOKE.md): exact 512-decision forced-one equality, exact resume for both arms, and scale medians **0.484–0.533**. Nothing launched or committed.

Launch from `/root/pdp`:

```bash
setsid .venv/bin/python -u kaggle/w14/dispatch.py >> results/w14/dispatch.log 2>&1 < /dev/null &
```