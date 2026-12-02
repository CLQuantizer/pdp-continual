Gap = deep_4_norm − bank_1, bits/symbol (negative favors deep); Pearson r/p rows correlate the per-seed T_open gap with the named feature.

| Quantity | W11b (6 seeds) | W11c (12 seeds) | Pooled (18 seeds) |
|---|---:|---:|---:|
| T_open gap | -0.094315 | -0.036584 | -0.055828 |
| Checkpoint 512 gap | -0.338589 | -0.121206 | -0.193667 |
| Checkpoint 1024 gap | -0.161713 | -0.156321 | -0.158118 |
| Checkpoint 1536 gap | -0.234581 | +0.012724 | -0.069711 |
| Checkpoint 2048 gap | +0.001850 | -0.065099 | -0.042782 |
| Checkpoint 2560 gap | -0.113594 | -0.004463 | -0.040840 |
| Checkpoint 3072 gap | -0.071670 | +0.061773 | +0.017292 |
| Checkpoint 3584 gap | +0.101572 | +0.039221 | +0.060005 |
| Checkpoint 4096 gap | +0.062201 | -0.059303 | -0.018802 |
| Early (512–2048) | -0.183258 | -0.082475 | -0.116070 |
| Late (2560–4096) | -0.005373 | +0.009307 | +0.004414 |
| Late − early [95% CI] | +0.177885 [+0.042722, +0.313049] | +0.091783 [-0.041097, +0.224662] | +0.120484 [+0.027549, +0.213418] |
| Newborn gap (room-checkpoints) | -0.289940 (149) | -0.189658 (316) | -0.223086 (465) |
| Older gap (room-checkpoints) | -0.026337 (537) | +0.007851 (1068) | -0.003545 (1605) |
| Both arms recent (<256) gap (room-checkpoints) | -0.015644 (429) | +0.019601 (872) | +0.007853 (1301) |
| Both arms stale (≥256), observed since birth gap (room-checkpoints) | -0.058804 (63) | +0.026732 (88) | -0.001780 (151) |
| Neither arm observed since birth gap (room-checkpoints) | -0.538945 (62) | -0.381760 (133) | -0.434155 (195) |
| Only deep recent gap (room-checkpoints) | -0.783222 (65) | -0.295530 (144) | -0.458094 (209) |
| Only bank recent gap (room-checkpoints) | +0.272514 (67) | +0.132800 (147) | +0.179371 (214) |
| Newborn contribution to T_open gap | -0.071812 | -0.041606 | -0.051674 |
| Older contribution to T_open gap | -0.022504 | +0.005022 | -0.004154 |
| Pearson r/p: Deep sleep share | -0.561 / 0.246 | -0.219 / 0.494 | -0.340 / 0.167 |
| Pearson r/p: Bank sleep share | -0.558 / 0.249 | -0.535 / 0.073 | -0.515 / 0.029 |
| Pearson r/p: Δ sleep share | +0.043 / 0.936 | +0.288 / 0.364 | +0.187 / 0.459 |
| Pearson r/p: Deep night sleep share | -0.641 / 0.170 | -0.489 / 0.107 | -0.447 / 0.063 |
| Pearson r/p: Bank night sleep share | +0.619 / 0.190 | +0.018 / 0.956 | +0.023 / 0.927 |
| Pearson r/p: Δ night sleep share | -0.758 / 0.081 | -0.602 / 0.038 | -0.417 / 0.085 |
| Pearson r/p: Birth count | undefined (all 32) | undefined (all 32) | undefined (all 32) |
| Pearson r/p: Learnable birth count | +0.055 / 0.918 | -0.406 / 0.190 | -0.198 / 0.431 |
| Pearson r/p: Mean effective L2–L4 weight | -0.719 / 0.108 | -0.065 / 0.840 | -0.235 / 0.347 |
| Pearson r/p: Final effective L2–L4 weight | +0.425 / 0.401 | -0.225 / 0.481 | -0.081 / 0.749 |
| Pearson r/p: Mean effective L4 weight | -0.797 / 0.057 | -0.496 / 0.101 | -0.558 / 0.016 |
| Pearson r/p: Mean raw interval L2–L4 weight | -0.297 / 0.568 | -0.202 / 0.529 | -0.207 / 0.409 |
| Pearson r/p: Prequential gap | +0.749 / 0.087 | +0.565 / 0.056 | +0.372 / 0.128 |
| Spearman ρ/p: mean effective L4 weight | -0.714 / 0.111 | -0.483 / 0.112 | -0.628 / 0.005 |

1. The advantage fades: early −0.116, late +0.004 pooled; paired late−early +0.120 [0.028, 0.213]; 13/18 seeds fade. W11c alone has the same mean direction, but its change CI crosses zero.
2. Per-room bits are logged in checkpoints[].rooms[].bits, with slot/born/kind/newborn; no new logging is needed. Match by seed/checkpoint/slot/born; rooms agree across arms.
3. Recency comes from input_rooms plus choices: reconstruct recorded travel/stay plans, exclude corridor moves and sleep, and reset at birth. Recent means an awake stay observation completed in the last 256 decisions; never observed since birth is separate.
4. Newborn = born since previous checkpoint (including this checkpoint). Newborn gap −0.223 versus older −0.004 pooled; paired difference −0.220 [−0.342, −0.097]. W11c newborn contribution −0.0416 is partly offset by older +0.0050.
5. Among rooms observed by both arms, recent +0.008 versus stale −0.002 gives no clear stale penalty (paired stale−recent −0.010 [−0.106, 0.086]); neither-observed rooms favor deep (−0.434). Unequal recency follows which arm visited recently, but does not isolate causation.
6. Correlations are exploratory: pooled bank sleep r=−0.515 (p=.029), deep night share r=−0.447 (p=.063), mean L4 weight r=−0.558 (p=.016; ρ=−0.628, p=.005); total upper-layer weight is weak (r=−0.235). Birth count is always 32. No correlation survives Holm correction across 13 varying features at .05.
7. Group gaps average rooms within each nonempty checkpoint, then checkpoints within seed, then seeds; contributions instead divide by all exam rooms and sum to T_open. CIs use seed-level t intervals; room-checkpoints are repeated observations, not independent samples.
8. Weights are normalized at each checkpoint before averaging; night share means night_sleep_decisions/sleep_decisions. All 36 complete arms match fetched JSON (W11b bank reused from W11); analysis.json contains per-seed/per-room values, counts, CIs, and correlations. Different arm histories/stream positions prevent a causal attribution; W11 diagnosis concerns an unnormalized predecessor. No lives run.
