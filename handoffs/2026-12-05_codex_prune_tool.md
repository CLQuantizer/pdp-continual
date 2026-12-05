# tools/prune_results.py: keep the disk from filling (codex; no network)

Read `/root/pdp/CLAUDE.md`. On 5 Dec the VPS disk filled (50 GB, 96%) and the W12 dispatcher crashed: `results/` held 12 GB, almost all of it fetched mid-run checkpoints of chained
Kaggle parts (`checkpoint.pt` in `results/h34j/kernels/*`, part pickles `results/w11*/<life>-p<k>/*.pkl`). The orchestrator deleted 8.8 GB by hand.

Write `tools/prune_results.py`:
- Dry run by default: lists what it would delete and the total size. `--apply` deletes.
- For each experiment folder under `results/`, find chained parts (folders named `<life>-p<k>`, at any depth); for each life keep the highest `k` (the final part) untouched, and in the
  earlier parts delete only model/state blobs: `*.pt`, `*.pkl`, `*.npz`, `*.safetensors`, and files named `checkpoint*`. Never delete `*.json`, `*.log`, `*.md`, `*.txt`, `*.csv`.
- `--exclude <exp> ...` skips experiments; it must also skip, automatically, any experiment whose `dispatch.lock` is held by a live process (a running dispatcher) or whose
  `dispatch.json` has jobs not yet `complete`.
- `--min-size` (default 1 MB) to ignore small files. Print a per-experiment summary.
- Offline tests on a temporary tree: final parts kept, logs and json kept, a running experiment skipped, dry run deletes nothing.
Add a short "Disk" paragraph to `tools/README.md` (create it if missing) on when to run it. Files you may create or edit: `tools/prune_results.py`, `tools/README.md`, a test file under
`tools/`. Do not run it with `--apply`. Do not touch other code, `docs/`, `.env`. Never print secrets. Do not commit.
