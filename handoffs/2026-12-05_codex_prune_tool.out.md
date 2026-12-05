Added [pruning script](/root/pdp/tools/prune_results.py), [Disk documentation](/root/pdp/tools/README.md), and [offline tests](/root/pdp/tools/test_prune_results.py).

Dry run is the default. Final parts and protected files are preserved; locked or unfinished experiments are skipped.

All six tests pass. No network used, no `--apply` invoked, and no commit made.