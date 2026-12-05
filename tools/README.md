# Tools

**Disk:** Run `python3 tools/prune_results.py` after chained Kaggle experiments
finish, or when fetched checkpoints are filling the disk. Review the dry-run
file list and per-experiment totals before running again with `--apply`.
The tool keeps each life's highest numbered part, prunes only state blobs in
earlier parts, and skips experiments with a held dispatcher lock or jobs not
yet complete (including failed jobs). Unreadable or malformed dispatcher state
is skipped too. Use `--exclude w12 w11c` to protect additional experiments and
`--min-size 10MB` to change the default 1 MiB threshold. It never follows
symlinks. Run while dispatchers are stopped: experiments without an existing
lock file cannot be protected against a dispatcher starting during pruning.
