| Arm | Parts per life | Maximum decisions per part | Bound minutes (1.5× margin) |
|---|---:|---:|---:|
| deep_norm | 16 | 256 | 57.963982 |
| deep_norm_keyed | 55 | 75 | 59.611856 |

568 private CPU parts total (was 948); 16 lives, seeds 156–163, both arms. No scored lives launched.

Forgetting probes use the first 256 symbols of the original 2048-symbol clean room continuation, preserving native-room generation order. Eligibility and visit frequency are unchanged. T_open checkpoints remain exactly as W11b.

Precondition: baseline mean old-room forgetting ≥0.10. Bars: keyed − baseline forgetting ≤−0.05 on ≥6 of 8; keyed − baseline T_open ≤−0.05 on ≥6 of 8. No verdict assigned.

| Check | Result |
|---|---|
| Frozen-zero equality | Fresh first 8 decisions exact; original 512-decision evidence preserved under original hashes |
| Adapter locality | Fresh 8 decisions plus explicit replay; no unrelated changes; original 512-decision checksum evidence retained |
| Birth reset | All 19 slots: A=0, B=initial, Adam state empty, effective readout exactly zero; original four natural births retained |
| Logging on/off | Both arms exact over decisions 640–648; separate natural visit closes at 577 in a seven-decision continuation, producing one 256-symbol exam per arm |
| Forgetting endpoints | Finite on isolated copies, exact first-256 prefix, no physical-state effect; synthetic pairs never enter scored logs |
| Exact resume | Both arms exact over 640–648, split at 644, including pending buffers and RNGs |
| Offline regressions | Six passed; Kaggle calls mocked, no credentials loaded |
| Stage | 568 folders and 33 code hashes checked; obsolete folders removed; scripts compiled |

Original long smoke was not repeated. Its evidence and source remain in pre-amendment-smoke.json, pre-amendment-source.py and pre-amendment-SMOKE.md. AST checks confirm the learning, controller, adapters and T_open code are unchanged. Only test copies of old smoke checkpoints are migrated; originals retain their hashes.

Fresh short smoke plus timing took 528.8 seconds; the additional natural-visit check is recorded separately in amend-natural.log. Measurements are retained in smoke.json. The newly measured keyed operations were slower than in the original smoke; the stage uses the new measured bounds. Each includes 30 seconds startup and the required 1.5× margin.

results.json: 1,646 bytes, pending results only; no per-glance arrays. Dispatcher cap remains five. No network, no commit.

Launch from /root/pdp; dispatcher loads .env itself:

```sh
setsid .venv/bin/python -u kaggle/w12/dispatch.py > results/w12/dispatch.log 2>&1 < /dev/null &
```
