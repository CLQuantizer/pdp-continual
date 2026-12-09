Implemented, smoke-tested and staged **234 private CPU parts**: 22 base + 17 feature-SI per seed. Exact equality, scale checks, resume and six regression tests passed. Maximum part bound: **59.30 min**, including 1.5× margin.

Details: [SMOKE.md](/root/pdp/results/w14b/SMOKE.md). No network, launches or commits.

Orchestrator launch:

```sh
cd /root/pdp
setsid .venv/bin/python -u kaggle/w14b/dispatch.py >> results/w14b/dispatch.log 2>&1 < /dev/null &
```