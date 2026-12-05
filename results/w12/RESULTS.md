| Seed | keyed − deep T_open | keyed − deep old late excess | keyed − deep mean forgetting |
|---|---|---|---|
| 156 | -0.075524 | -0.040948 | -0.069458 |
| 157 | 0.037413 | 0.061199 | -0.059008 |
| 158 | -0.026157 | -0.096356 | 0.088304 |
| 159 | -0.188792 | -0.232207 | -0.017471 |
| 160 | 0.065887 | -0.084978 | -0.041388 |
| 161 | -0.040092 | -0.034131 | -0.029589 |
| 162 | -0.140782 | -0.067448 | -0.079956 |
| 163 | 0.007024 | 0.023122 | -0.096766 |

| Quantity | Measured | Bar | Measured N |
|---|---|---|---|
| deep_norm mean old-room forgetting | 0.265775 | ≥ 0.10 | 8 |
| keyed − deep forgetting ≤ −0.05 | 4 | ≥ 6 of 8 | 8 |
| keyed − deep T_open ≤ −0.05 | 3 | ≥ 6 of 8 | 8 |
| Bars void | False | precondition < 0.10 | 8 |

| Seed | Arm | Mean forgetting | Paired visits | Night sleep share | Prequential bits | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|---|---|---|---|
| 156 | deep_norm | 0.275245 | 120 | 0.701299 | 226477.052181 | 2.168323 | 2.955766 |
| 156 | deep_norm_keyed | 0.205788 | 123 | 0.750471 | 225624.037265 | 2.111003 | 2.692245 |
| 157 | deep_norm | 0.276322 | 114 | 0.559150 | 198311.713623 | 1.986295 | 2.753323 |
| 157 | deep_norm_keyed | 0.217314 | 119 | 0.654784 | 168421.039837 | 1.643709 | 2.515874 |
| 158 | deep_norm | 0.193503 | 102 | 0.602612 | 172113.713971 | 1.817079 | 1.587491 |
| 158 | deep_norm_keyed | 0.281807 | 100 | 0.636949 | 161459.590022 | 1.723228 | 1.657325 |
| 159 | deep_norm | 0.255531 | 129 | 0.546630 | 238667.030828 | 2.346867 | 2.012440 |
| 159 | deep_norm_keyed | 0.238060 | 124 | 0.665396 | 218905.587671 | 2.117895 | 1.939420 |
| 160 | deep_norm | 0.269328 | 88 | 0.575560 | 203234.708978 | 2.442725 | 2.152291 |
| 160 | deep_norm_keyed | 0.227940 | 88 | 0.504630 | 210494.364371 | 2.545646 | 2.135607 |
| 161 | deep_norm | 0.220092 | 107 | 0.597948 | 238580.181281 | 2.332801 | 1.979280 |
| 161 | deep_norm_keyed | 0.190503 | 107 | 0.595261 | 238073.288036 | 2.290576 | 1.847767 |
| 162 | deep_norm | 0.318166 | 111 | 0.605672 | 188940.304784 | 1.866114 | 1.767506 |
| 162 | deep_norm_keyed | 0.238210 | 107 | 0.630435 | 178352.785464 | 1.786386 | 1.300472 |
| 163 | deep_norm | 0.318009 | 115 | 0.740848 | 222202.781616 | 2.109306 | 2.178350 |
| 163 | deep_norm_keyed | 0.221244 | 115 | 0.634579 | 239877.467080 | 2.307934 | 2.119215 |

| Arm mean | Night sleep share | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|
| deep_norm | 0.616215 | 2.133689 | 2.173306 |
| deep_norm_keyed | 0.634063 | 2.065797 | 2.025990 |

Scored lives: 16/16. Missing measurements are NA.
T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.
Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.
Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.
Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.
Adapters: rank 8 on [Re(h), Im(h)], per-layer own loss, per-slot Adam at the shared learning rate and clip. Birth resets A to zero, B to its initial N(0,.02²) draw, and Adam state; the effective readout is exactly zero.
Night sleep and prequential bits are report-only. Scoring bars follow the 4 Dec pre-run cost amendment; no verdict is assigned.

| Seed | Arm | Part | Wall s |
|---|---|---|---|
| 156 | deep_norm | 1 | 421.818737 |
| 156 | deep_norm | 2 | 486.218808 |
| 156 | deep_norm | 3 | 551.561662 |
| 156 | deep_norm | 4 | 531.164922 |
| 156 | deep_norm | 5 | 540.932963 |
| 156 | deep_norm | 6 | 557.247989 |
| 156 | deep_norm | 7 | 661.277965 |
| 156 | deep_norm | 8 | 647.680116 |
| 156 | deep_norm | 9 | 778.613018 |
| 156 | deep_norm | 10 | 547.569343 |
| 156 | deep_norm | 11 | 564.423017 |
| 156 | deep_norm | 12 | 756.681252 |
| 156 | deep_norm | 13 | 853.468337 |
| 156 | deep_norm | 14 | 703.043384 |
| 156 | deep_norm | 15 | 868.549027 |
| 156 | deep_norm_keyed | 1 | 414.349765 |
| 156 | deep_norm_keyed | 2 | 426.586176 |
| 156 | deep_norm_keyed | 3 | 529.898450 |
| 156 | deep_norm_keyed | 4 | 507.489983 |
| 156 | deep_norm_keyed | 5 | 628.349952 |
| 156 | deep_norm_keyed | 6 | 558.781570 |
| 156 | deep_norm_keyed | 7 | 556.071204 |
| 156 | deep_norm_keyed | 8 | 775.287826 |
| 156 | deep_norm_keyed | 9 | 410.775553 |
| 156 | deep_norm_keyed | 10 | 731.958191 |
| 156 | deep_norm_keyed | 11 | 691.145690 |
| 156 | deep_norm_keyed | 12 | 444.131545 |
| 156 | deep_norm_keyed | 13 | 738.566104 |
| 156 | deep_norm_keyed | 14 | 676.960354 |
| 156 | deep_norm_keyed | 15 | 764.696761 |
| 156 | deep_norm_keyed | 16 | 705.238166 |
| 157 | deep_norm | 1 | 360.982240 |
| 157 | deep_norm | 2 | 492.110332 |
| 157 | deep_norm | 3 | 472.863420 |
| 157 | deep_norm | 4 | 569.225394 |
| 157 | deep_norm | 5 | 592.433560 |
| 157 | deep_norm | 6 | 683.696396 |
| 157 | deep_norm | 7 | 608.392535 |
| 157 | deep_norm | 8 | 674.936220 |
| 157 | deep_norm | 9 | 722.506897 |
| 157 | deep_norm | 10 | 667.838086 |
| 157 | deep_norm | 11 | 728.764007 |
| 157 | deep_norm | 12 | 969.146237 |
| 157 | deep_norm | 13 | 665.512965 |
| 157 | deep_norm | 14 | 770.349002 |
| 157 | deep_norm | 15 | 778.686524 |
| 157 | deep_norm_keyed | 1 | 441.364772 |
| 157 | deep_norm_keyed | 2 | 491.792754 |
| 157 | deep_norm_keyed | 3 | 599.768458 |
| 157 | deep_norm_keyed | 4 | 525.300674 |
| 157 | deep_norm_keyed | 5 | 576.678868 |
| 157 | deep_norm_keyed | 6 | 639.772938 |
| 157 | deep_norm_keyed | 7 | 632.893419 |
| 157 | deep_norm_keyed | 8 | 373.000098 |
| 157 | deep_norm_keyed | 9 | 781.323926 |
| 157 | deep_norm_keyed | 10 | 422.277034 |
| 157 | deep_norm_keyed | 11 | 672.654748 |
| 157 | deep_norm_keyed | 12 | 642.660678 |
| 157 | deep_norm_keyed | 13 | 721.153050 |
| 157 | deep_norm_keyed | 14 | 755.976194 |
| 157 | deep_norm_keyed | 15 | 701.238920 |
| 157 | deep_norm_keyed | 16 | 788.313921 |
| 158 | deep_norm | 1 | 441.454796 |
| 158 | deep_norm | 2 | 524.282156 |
| 158 | deep_norm | 3 | 520.692905 |
| 158 | deep_norm | 4 | 512.050321 |
| 158 | deep_norm | 5 | 575.011561 |
| 158 | deep_norm | 6 | 563.986493 |
| 158 | deep_norm | 7 | 675.622707 |
| 158 | deep_norm | 8 | 410.019846 |
| 158 | deep_norm | 9 | 684.808462 |
| 158 | deep_norm | 10 | 393.868425 |
| 158 | deep_norm | 11 | 713.697558 |
| 158 | deep_norm | 12 | 877.130992 |
| 158 | deep_norm | 13 | 750.737726 |
| 158 | deep_norm | 14 | 694.094598 |
| 158 | deep_norm | 15 | 806.071497 |
| 158 | deep_norm_keyed | 1 | 433.443840 |
| 158 | deep_norm_keyed | 2 | 564.175413 |
| 158 | deep_norm_keyed | 3 | 577.164558 |
| 158 | deep_norm_keyed | 4 | 560.761714 |
| 158 | deep_norm_keyed | 5 | 526.745130 |
| 158 | deep_norm_keyed | 6 | 591.014672 |
| 158 | deep_norm_keyed | 7 | 615.252620 |
| 158 | deep_norm_keyed | 8 | 616.457949 |
| 158 | deep_norm_keyed | 9 | 759.150608 |
| 158 | deep_norm_keyed | 10 | 608.568351 |
| 158 | deep_norm_keyed | 11 | 674.513941 |
| 158 | deep_norm_keyed | 12 | 809.533134 |
| 158 | deep_norm_keyed | 13 | 684.619900 |
| 158 | deep_norm_keyed | 14 | 723.611239 |
| 158 | deep_norm_keyed | 15 | 803.659632 |
| 158 | deep_norm_keyed | 16 | 809.480740 |
| 159 | deep_norm | 1 | 371.010656 |
| 159 | deep_norm | 2 | 457.578588 |
| 159 | deep_norm | 3 | 514.803022 |
| 159 | deep_norm | 4 | 500.699640 |
| 159 | deep_norm | 5 | 597.778142 |
| 159 | deep_norm | 6 | 588.493857 |
| 159 | deep_norm | 7 | 349.315457 |
| 159 | deep_norm | 8 | 654.500989 |
| 159 | deep_norm | 9 | 420.308109 |
| 159 | deep_norm | 10 | 704.321234 |
| 159 | deep_norm | 11 | 725.035887 |
| 159 | deep_norm | 12 | 725.263101 |
| 159 | deep_norm | 13 | 807.250932 |
| 159 | deep_norm | 14 | 683.228272 |
| 159 | deep_norm | 15 | 846.579816 |
| 159 | deep_norm_keyed | 1 | 452.099419 |
| 159 | deep_norm_keyed | 2 | 441.695503 |
| 159 | deep_norm_keyed | 3 | 495.110922 |
| 159 | deep_norm_keyed | 4 | 477.468665 |
| 159 | deep_norm_keyed | 5 | 583.306288 |
| 159 | deep_norm_keyed | 6 | 356.975150 |
| 159 | deep_norm_keyed | 7 | 378.442654 |
| 159 | deep_norm_keyed | 8 | 648.313371 |
| 159 | deep_norm_keyed | 9 | 689.177188 |
| 159 | deep_norm_keyed | 10 | 738.374836 |
| 159 | deep_norm_keyed | 11 | 422.453628 |
| 159 | deep_norm_keyed | 12 | 683.784987 |
| 159 | deep_norm_keyed | 13 | 749.338273 |
| 159 | deep_norm_keyed | 14 | 696.975989 |
| 159 | deep_norm_keyed | 15 | 779.265558 |
| 159 | deep_norm_keyed | 16 | 758.760940 |
| 160 | deep_norm | 1 | 469.364725 |
| 160 | deep_norm | 2 | 470.052856 |
| 160 | deep_norm | 3 | 523.096782 |
| 160 | deep_norm | 4 | 501.456997 |
| 160 | deep_norm | 5 | 551.113232 |
| 160 | deep_norm | 6 | 590.824712 |
| 160 | deep_norm | 7 | 652.544007 |
| 160 | deep_norm | 8 | 652.772089 |
| 160 | deep_norm | 9 | 687.158715 |
| 160 | deep_norm | 10 | 618.923505 |
| 160 | deep_norm | 11 | 859.232179 |
| 160 | deep_norm | 12 | 648.303199 |
| 160 | deep_norm | 13 | 873.824901 |
| 160 | deep_norm | 14 | 860.222700 |
| 160 | deep_norm | 15 | 451.362524 |
| 160 | deep_norm_keyed | 1 | 402.881077 |
| 160 | deep_norm_keyed | 2 | 440.553763 |
| 160 | deep_norm_keyed | 3 | 560.389059 |
| 160 | deep_norm_keyed | 4 | 580.996154 |
| 160 | deep_norm_keyed | 5 | 571.687637 |
| 160 | deep_norm_keyed | 6 | 614.071850 |
| 160 | deep_norm_keyed | 7 | 661.227145 |
| 160 | deep_norm_keyed | 8 | 659.317307 |
| 160 | deep_norm_keyed | 9 | 649.543509 |
| 160 | deep_norm_keyed | 10 | 769.933043 |
| 160 | deep_norm_keyed | 11 | 606.302365 |
| 160 | deep_norm_keyed | 12 | 741.158000 |
| 160 | deep_norm_keyed | 13 | 848.791441 |
| 160 | deep_norm_keyed | 14 | 676.416256 |
| 160 | deep_norm_keyed | 15 | 586.059409 |
| 160 | deep_norm_keyed | 16 | 844.743471 |
| 161 | deep_norm | 1 | 406.464887 |
| 161 | deep_norm | 2 | 440.052740 |
| 161 | deep_norm | 3 | 510.308549 |
| 161 | deep_norm | 4 | 553.582273 |
| 161 | deep_norm | 5 | 604.632641 |
| 161 | deep_norm | 6 | 615.313722 |
| 161 | deep_norm | 7 | 658.381611 |
| 161 | deep_norm | 8 | 653.953395 |
| 161 | deep_norm | 9 | 645.752171 |
| 161 | deep_norm | 10 | 845.390103 |
| 161 | deep_norm | 11 | 583.628240 |
| 161 | deep_norm | 12 | 796.956101 |
| 161 | deep_norm | 13 | 648.190327 |
| 161 | deep_norm | 14 | 778.666647 |
| 161 | deep_norm | 15 | 687.785002 |
| 161 | deep_norm_keyed | 1 | 230.239624 |
| 161 | deep_norm_keyed | 2 | 444.708395 |
| 161 | deep_norm_keyed | 3 | 477.340273 |
| 161 | deep_norm_keyed | 4 | 617.538445 |
| 161 | deep_norm_keyed | 5 | 554.330776 |
| 161 | deep_norm_keyed | 6 | 665.198766 |
| 161 | deep_norm_keyed | 7 | 674.263668 |
| 161 | deep_norm_keyed | 8 | 634.267714 |
| 161 | deep_norm_keyed | 9 | 645.387278 |
| 161 | deep_norm_keyed | 10 | 683.692215 |
| 161 | deep_norm_keyed | 11 | 431.805376 |
| 161 | deep_norm_keyed | 12 | 405.970202 |
| 161 | deep_norm_keyed | 13 | 796.690275 |
| 161 | deep_norm_keyed | 14 | 693.329504 |
| 161 | deep_norm_keyed | 15 | 720.304410 |
| 161 | deep_norm_keyed | 16 | 395.376756 |
| 162 | deep_norm | 1 | 489.749239 |
| 162 | deep_norm | 2 | 440.693164 |
| 162 | deep_norm | 3 | 477.322577 |
| 162 | deep_norm | 4 | 555.281281 |
| 162 | deep_norm | 5 | 611.215468 |
| 162 | deep_norm | 6 | 589.486804 |
| 162 | deep_norm | 7 | 683.307910 |
| 162 | deep_norm | 8 | 753.132247 |
| 162 | deep_norm | 9 | 609.171341 |
| 162 | deep_norm | 10 | 725.709077 |
| 162 | deep_norm | 11 | 773.957683 |
| 162 | deep_norm | 12 | 727.377909 |
| 162 | deep_norm | 13 | 869.419349 |
| 162 | deep_norm | 14 | 704.768282 |
| 162 | deep_norm | 15 | 766.008014 |
| 162 | deep_norm_keyed | 1 | 444.203632 |
| 162 | deep_norm_keyed | 2 | 446.163172 |
| 162 | deep_norm_keyed | 3 | 287.902663 |
| 162 | deep_norm_keyed | 4 | 499.818217 |
| 162 | deep_norm_keyed | 5 | 617.352073 |
| 162 | deep_norm_keyed | 6 | 688.896329 |
| 162 | deep_norm_keyed | 7 | 584.760582 |
| 162 | deep_norm_keyed | 8 | 571.054269 |
| 162 | deep_norm_keyed | 9 | 711.639628 |
| 162 | deep_norm_keyed | 10 | 722.254289 |
| 162 | deep_norm_keyed | 11 | 686.864676 |
| 162 | deep_norm_keyed | 12 | 798.998347 |
| 162 | deep_norm_keyed | 13 | 720.781511 |
| 162 | deep_norm_keyed | 14 | 716.667442 |
| 162 | deep_norm_keyed | 15 | 727.405867 |
| 162 | deep_norm_keyed | 16 | 431.378817 |
| 163 | deep_norm | 1 | 449.266525 |
| 163 | deep_norm | 2 | 457.826965 |
| 163 | deep_norm | 3 | 500.697297 |
| 163 | deep_norm | 4 | 310.092595 |
| 163 | deep_norm | 5 | 611.252681 |
| 163 | deep_norm | 6 | 600.126398 |
| 163 | deep_norm | 7 | 774.647918 |
| 163 | deep_norm | 8 | 857.005531 |
| 163 | deep_norm | 9 | 649.453177 |
| 163 | deep_norm | 10 | 728.498122 |
| 163 | deep_norm | 11 | 676.962375 |
| 163 | deep_norm | 12 | 869.093250 |
| 163 | deep_norm | 13 | 715.739562 |
| 163 | deep_norm | 14 | 703.532306 |
| 163 | deep_norm | 15 | 767.829210 |
| 163 | deep_norm_keyed | 1 | 432.826888 |
| 163 | deep_norm_keyed | 2 | 528.558520 |
| 163 | deep_norm_keyed | 3 | 578.743307 |
| 163 | deep_norm_keyed | 4 | 493.020346 |
| 163 | deep_norm_keyed | 5 | 568.315916 |
| 163 | deep_norm_keyed | 6 | 591.575317 |
| 163 | deep_norm_keyed | 7 | 614.897277 |
| 163 | deep_norm_keyed | 8 | 767.029223 |
| 163 | deep_norm_keyed | 9 | 647.625559 |
| 163 | deep_norm_keyed | 10 | 778.090122 |
| 163 | deep_norm_keyed | 11 | 646.497008 |
| 163 | deep_norm_keyed | 12 | 737.955566 |
| 163 | deep_norm_keyed | 13 | 738.785905 |
| 163 | deep_norm_keyed | 14 | 791.516121 |
| 163 | deep_norm_keyed | 15 | 461.890518 |
| 163 | deep_norm_keyed | 16 | 696.648388 |
