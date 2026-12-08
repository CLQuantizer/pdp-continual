| Seed | si − base mean forgetting | si − base T_open | si − base old late excess | si − base prequential bits | si − base prequential bits/symbol | si − base newborn exams |
|---|---|---|---|---|---|---|
| 180 | -0.093857 | -0.102477 | -0.127485 | -918.715916 | -0.038211 | -0.084940 |
| 181 | -0.213886 | -0.009707 | -0.141687 | 22460.299418 | 0.211762 | -0.144560 |
| 182 | -0.092976 | -0.115494 | -0.022818 | 28353.955575 | 0.324674 | -0.325247 |
| 183 | -0.076092 | -0.098788 | -0.303398 | 10348.318513 | 0.137219 | 0.000210 |
| 184 | -0.143835 | -0.080140 | 0.009171 | 16841.593972 | 0.169893 | -0.095013 |
| 185 | -0.155294 | -0.177655 | -0.138618 | -12068.423423 | 0.009320 | -0.660099 |

| Quantity | Measured | Bar | Measured N |
|---|---|---|---|
| meta_base mean old-room forgetting | 0.256890 | ≥ 0.10 | 6 |
| si − base forgetting ≤ −0.05 | 6 | ≥ 5 of 6 | 6 |
| si − base T_open ≤ −0.05 | 5 | ≥ 5 of 6 | 6 |
| si − base prequential bits/symbol (mean) | 0.135776 | ≤ +0.02 | 6 |
| Bars void | False | precondition < 0.10 | 6 |

| Seed | Arm | Mean forgetting | Paired visits | Night sleep share | Prequential bits | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|---|---|---|---|
| 180 | meta_base | 0.211832 | 109 | 0.570632 | 198203.297819 | 1.994157 | 1.782498 |
| 180 | meta_si | 0.117975 | 103 | 0.573905 | 197284.581903 | 1.955946 | 1.697558 |
| 181 | meta_base | 0.336721 | 90 | 0.691500 | 188292.830690 | 2.152213 | 2.008129 |
| 181 | meta_si | 0.122835 | 92 | 0.661336 | 210753.130108 | 2.363975 | 1.863569 |
| 182 | meta_base | 0.210200 | 126 | 0.683333 | 221067.045306 | 2.018803 | 2.584478 |
| 182 | meta_si | 0.117225 | 120 | 0.631868 | 249421.000882 | 2.343478 | 2.259231 |
| 183 | meta_base | 0.250416 | 113 | 0.609569 | 211560.318874 | 2.160542 | 2.132388 |
| 183 | meta_si | 0.174324 | 106 | 0.571700 | 221908.637387 | 2.297762 | 2.132598 |
| 184 | meta_base | 0.233671 | 134 | 0.752137 | 204263.817711 | 1.793046 | 2.609687 |
| 184 | meta_si | 0.089836 | 129 | 0.785782 | 221105.411683 | 1.962939 | 2.514674 |
| 185 | meta_base | 0.298499 | 118 | 0.625000 | 227731.193809 | 2.118036 | 2.098587 |
| 185 | meta_si | 0.143205 | 113 | 0.603433 | 215662.770386 | 2.127355 | 1.438488 |

| Arm mean | Night sleep share | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|
| meta_base | 0.655362 | 2.039466 | 2.202628 |
| meta_si | 0.638004 | 2.175243 | 1.984353 |

Scored lives: 12/12. Missing measurements are NA.
T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.
Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.
Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.
Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.
Replay: both arms uniformly sample one 64-symbol stored glance per nonempty sleep decision. W12 world, losses, traces, controller and probes are unchanged. SI scales the inherited optimizer displacement using old importance; importance accumulates abs(clipped gradient times applied displacement). Mixer scaling follows its inherited nonnegative projection.
Night sleep shares are report-only. W14 bars are unchanged; all registered seeds are required for the precondition and mean cost bar. No verdict is assigned.

| Seed | Arm | Layer | End scale median |
|---|---|---|---|
| 180 | meta_base | layer_1 | 1.000000 |
| 180 | meta_base | layer_2 | 1.000000 |
| 180 | meta_base | layer_3 | 1.000000 |
| 180 | meta_base | layer_4 | 1.000000 |
| 180 | meta_base | mixer | 1.000000 |
| 180 | meta_si | layer_1 | 0.514286 |
| 180 | meta_si | layer_2 | 0.529650 |
| 180 | meta_si | layer_3 | 0.530488 |
| 180 | meta_si | layer_4 | 0.532765 |
| 180 | meta_si | mixer | 0.506596 |
| 181 | meta_base | layer_1 | 1.000000 |
| 181 | meta_base | layer_2 | 1.000000 |
| 181 | meta_base | layer_3 | 1.000000 |
| 181 | meta_base | layer_4 | 1.000000 |
| 181 | meta_base | mixer | 1.000000 |
| 181 | meta_si | layer_1 | 0.511470 |
| 181 | meta_si | layer_2 | 0.528205 |
| 181 | meta_si | layer_3 | 0.528337 |
| 181 | meta_si | layer_4 | 0.530389 |
| 181 | meta_si | mixer | 0.502722 |
| 182 | meta_base | layer_1 | 1.000000 |
| 182 | meta_base | layer_2 | 1.000000 |
| 182 | meta_base | layer_3 | 1.000000 |
| 182 | meta_base | layer_4 | 1.000000 |
| 182 | meta_base | mixer | 1.000000 |
| 182 | meta_si | layer_1 | 0.512544 |
| 182 | meta_si | layer_2 | 0.529352 |
| 182 | meta_si | layer_3 | 0.530839 |
| 182 | meta_si | layer_4 | 0.532488 |
| 182 | meta_si | mixer | 0.502394 |
| 183 | meta_base | layer_1 | 1.000000 |
| 183 | meta_base | layer_2 | 1.000000 |
| 183 | meta_base | layer_3 | 1.000000 |
| 183 | meta_base | layer_4 | 1.000000 |
| 183 | meta_base | mixer | 1.000000 |
| 183 | meta_si | layer_1 | 0.511486 |
| 183 | meta_si | layer_2 | 0.527070 |
| 183 | meta_si | layer_3 | 0.527370 |
| 183 | meta_si | layer_4 | 0.528940 |
| 183 | meta_si | mixer | 0.502575 |
| 184 | meta_base | layer_1 | 1.000000 |
| 184 | meta_base | layer_2 | 1.000000 |
| 184 | meta_base | layer_3 | 1.000000 |
| 184 | meta_base | layer_4 | 1.000000 |
| 184 | meta_base | mixer | 1.000000 |
| 184 | meta_si | layer_1 | 0.513041 |
| 184 | meta_si | layer_2 | 0.528976 |
| 184 | meta_si | layer_3 | 0.529928 |
| 184 | meta_si | layer_4 | 0.531003 |
| 184 | meta_si | mixer | 0.504327 |
| 185 | meta_base | layer_1 | 1.000000 |
| 185 | meta_base | layer_2 | 1.000000 |
| 185 | meta_base | layer_3 | 1.000000 |
| 185 | meta_base | layer_4 | 1.000000 |
| 185 | meta_base | mixer | 1.000000 |
| 185 | meta_si | layer_1 | 0.515089 |
| 185 | meta_si | layer_2 | 0.530664 |
| 185 | meta_si | layer_3 | 0.531231 |
| 185 | meta_si | layer_4 | 0.532768 |
| 185 | meta_si | mixer | 0.508289 |

| Seed | Arm | Part | Wall s |
|---|---|---|---|
| 180 | meta_base | 1 | 422.767396 |
| 180 | meta_base | 2 | 507.140178 |
| 180 | meta_base | 3 | 509.905052 |
| 180 | meta_base | 4 | 314.109749 |
| 180 | meta_base | 5 | 558.052145 |
| 180 | meta_base | 6 | 543.324209 |
| 180 | meta_base | 7 | 518.418996 |
| 180 | meta_base | 8 | 645.134286 |
| 180 | meta_base | 9 | 622.009694 |
| 180 | meta_base | 10 | 659.659234 |
| 180 | meta_base | 11 | 673.746850 |
| 180 | meta_base | 12 | 641.053109 |
| 180 | meta_base | 13 | 668.382791 |
| 180 | meta_base | 14 | 390.263376 |
| 180 | meta_base | 15 | 786.514297 |
| 180 | meta_base | 16 | 733.146568 |
| 180 | meta_si | 1 | 150.155578 |
| 180 | meta_si | 2 | 310.965835 |
| 180 | meta_si | 3 | 312.939412 |
| 180 | meta_si | 4 | 181.151329 |
| 180 | meta_si | 5 | 294.506167 |
| 180 | meta_si | 6 | 371.228007 |
| 180 | meta_si | 7 | 313.020853 |
| 180 | meta_si | 8 | 426.064047 |
| 180 | meta_si | 9 | 440.622714 |
| 180 | meta_si | 10 | 286.572123 |
| 180 | meta_si | 11 | 433.022718 |
| 180 | meta_si | 12 | 478.603374 |
| 180 | meta_si | 13 | 353.168353 |
| 180 | meta_si | 14 | 508.130297 |
| 180 | meta_si | 15 | 546.432677 |
| 180 | meta_si | 16 | 453.575524 |
| 180 | meta_si | 17 | 457.584159 |
| 180 | meta_si | 18 | 468.691979 |
| 180 | meta_si | 19 | 269.265313 |
| 180 | meta_si | 20 | 278.870016 |
| 180 | meta_si | 21 | 524.244364 |
| 180 | meta_si | 22 | 530.082230 |
| 180 | meta_si | 23 | 417.071449 |
| 180 | meta_si | 24 | 497.274630 |
| 181 | meta_base | 1 | 369.702242 |
| 181 | meta_base | 2 | 433.477042 |
| 181 | meta_base | 3 | 445.923758 |
| 181 | meta_base | 4 | 479.552023 |
| 181 | meta_base | 5 | 497.441049 |
| 181 | meta_base | 6 | 509.480683 |
| 181 | meta_base | 7 | 650.031197 |
| 181 | meta_base | 8 | 605.392512 |
| 181 | meta_base | 9 | 635.592991 |
| 181 | meta_base | 10 | 570.579933 |
| 181 | meta_base | 11 | 780.746869 |
| 181 | meta_base | 12 | 677.887641 |
| 181 | meta_base | 13 | 754.105981 |
| 181 | meta_base | 14 | 627.370477 |
| 181 | meta_base | 15 | 700.517356 |
| 181 | meta_base | 16 | 699.430140 |
| 181 | meta_si | 1 | 259.841301 |
| 181 | meta_si | 2 | 317.157284 |
| 181 | meta_si | 3 | 296.833194 |
| 181 | meta_si | 4 | 292.793154 |
| 181 | meta_si | 5 | 340.619231 |
| 181 | meta_si | 6 | 355.038734 |
| 181 | meta_si | 7 | 340.467679 |
| 181 | meta_si | 8 | 403.658437 |
| 181 | meta_si | 9 | 410.097938 |
| 181 | meta_si | 10 | 372.820550 |
| 181 | meta_si | 11 | 451.632365 |
| 181 | meta_si | 12 | 495.524367 |
| 181 | meta_si | 13 | 424.467941 |
| 181 | meta_si | 14 | 498.596790 |
| 181 | meta_si | 15 | 529.232426 |
| 181 | meta_si | 16 | 366.557396 |
| 181 | meta_si | 17 | 636.902964 |
| 181 | meta_si | 18 | 444.725386 |
| 181 | meta_si | 19 | 317.744902 |
| 181 | meta_si | 20 | 452.010118 |
| 181 | meta_si | 21 | 609.071977 |
| 181 | meta_si | 22 | 395.212243 |
| 181 | meta_si | 23 | 512.408843 |
| 181 | meta_si | 24 | 463.742035 |
| 182 | meta_base | 1 | 366.315349 |
| 182 | meta_base | 2 | 403.822757 |
| 182 | meta_base | 3 | 507.179486 |
| 182 | meta_base | 4 | 454.706452 |
| 182 | meta_base | 5 | 521.951815 |
| 182 | meta_base | 6 | 331.393322 |
| 182 | meta_base | 7 | 603.067561 |
| 182 | meta_base | 8 | 603.865632 |
| 182 | meta_base | 9 | 680.178126 |
| 182 | meta_base | 10 | 721.940526 |
| 182 | meta_base | 11 | 645.382864 |
| 182 | meta_base | 12 | 746.349494 |
| 182 | meta_base | 13 | 671.023862 |
| 182 | meta_base | 14 | 655.092164 |
| 182 | meta_base | 15 | 648.031307 |
| 182 | meta_base | 16 | 705.904994 |
| 182 | meta_si | 1 | 242.811503 |
| 182 | meta_si | 2 | 262.039845 |
| 182 | meta_si | 3 | 306.282561 |
| 182 | meta_si | 4 | 303.503258 |
| 182 | meta_si | 5 | 323.831000 |
| 182 | meta_si | 6 | 370.970224 |
| 182 | meta_si | 7 | 361.011382 |
| 182 | meta_si | 8 | 356.636557 |
| 182 | meta_si | 9 | 376.851302 |
| 182 | meta_si | 10 | 300.159123 |
| 182 | meta_si | 11 | 499.160144 |
| 182 | meta_si | 12 | 407.313733 |
| 182 | meta_si | 13 | 354.238185 |
| 182 | meta_si | 14 | 510.137218 |
| 182 | meta_si | 15 | 488.191800 |
| 182 | meta_si | 16 | 361.312932 |
| 182 | meta_si | 17 | 416.821126 |
| 182 | meta_si | 18 | 306.051328 |
| 182 | meta_si | 19 | 500.568700 |
| 182 | meta_si | 20 | 440.259715 |
| 182 | meta_si | 21 | 524.914158 |
| 182 | meta_si | 22 | 249.029352 |
| 182 | meta_si | 23 | 593.756345 |
| 182 | meta_si | 24 | 489.275318 |
| 183 | meta_base | 1 | 404.511159 |
| 183 | meta_base | 2 | 453.025346 |
| 183 | meta_base | 3 | 266.696113 |
| 183 | meta_base | 4 | 590.408867 |
| 183 | meta_base | 5 | 598.123678 |
| 183 | meta_base | 6 | 837.039554 |
| 183 | meta_base | 7 | 619.664593 |
| 183 | meta_base | 8 | 598.806340 |
| 183 | meta_base | 9 | 651.333599 |
| 183 | meta_base | 10 | 655.082002 |
| 183 | meta_base | 11 | 864.360669 |
| 183 | meta_base | 12 | 737.628223 |
| 183 | meta_base | 13 | 708.938581 |
| 183 | meta_base | 14 | 639.859291 |
| 183 | meta_base | 15 | 653.962957 |
| 183 | meta_base | 16 | 785.218449 |
| 183 | meta_si | 1 | 269.136674 |
| 183 | meta_si | 2 | 280.627484 |
| 183 | meta_si | 3 | 346.709378 |
| 183 | meta_si | 4 | 272.244757 |
| 183 | meta_si | 5 | 422.948820 |
| 183 | meta_si | 6 | 339.277631 |
| 183 | meta_si | 7 | 413.034823 |
| 183 | meta_si | 8 | 353.783881 |
| 183 | meta_si | 9 | 508.997801 |
| 183 | meta_si | 10 | 298.519362 |
| 183 | meta_si | 11 | 547.058787 |
| 183 | meta_si | 12 | 420.682550 |
| 183 | meta_si | 13 | 326.602181 |
| 183 | meta_si | 14 | 545.098145 |
| 183 | meta_si | 15 | 558.581861 |
| 183 | meta_si | 16 | 414.482012 |
| 183 | meta_si | 17 | 303.910980 |
| 183 | meta_si | 18 | 503.698703 |
| 183 | meta_si | 19 | 503.003450 |
| 183 | meta_si | 20 | 453.666836 |
| 183 | meta_si | 21 | 590.943148 |
| 183 | meta_si | 22 | 188.168316 |
| 183 | meta_si | 23 | 535.058675 |
| 183 | meta_si | 24 | 479.666784 |
| 184 | meta_base | 1 | 397.238835 |
| 184 | meta_base | 2 | 399.808994 |
| 184 | meta_base | 3 | 537.684202 |
| 184 | meta_base | 4 | 517.616753 |
| 184 | meta_base | 5 | 595.286883 |
| 184 | meta_base | 6 | 590.117198 |
| 184 | meta_base | 7 | 633.633459 |
| 184 | meta_base | 8 | 697.894180 |
| 184 | meta_base | 9 | 627.108735 |
| 184 | meta_base | 10 | 697.820029 |
| 184 | meta_base | 11 | 628.589699 |
| 184 | meta_base | 12 | 697.751258 |
| 184 | meta_base | 13 | 701.776513 |
| 184 | meta_base | 14 | 641.147613 |
| 184 | meta_base | 15 | 735.351734 |
| 184 | meta_base | 16 | 402.596639 |
| 184 | meta_si | 1 | 239.007138 |
| 184 | meta_si | 2 | 297.627899 |
| 184 | meta_si | 3 | 358.332636 |
| 184 | meta_si | 4 | 353.509700 |
| 184 | meta_si | 5 | 290.148857 |
| 184 | meta_si | 6 | 392.420250 |
| 184 | meta_si | 7 | 297.316425 |
| 184 | meta_si | 8 | 406.108931 |
| 184 | meta_si | 9 | 450.586827 |
| 184 | meta_si | 10 | 321.834371 |
| 184 | meta_si | 11 | 302.293455 |
| 184 | meta_si | 12 | 427.130576 |
| 184 | meta_si | 13 | 208.680801 |
| 184 | meta_si | 14 | 468.908742 |
| 184 | meta_si | 15 | 495.231494 |
| 184 | meta_si | 16 | 337.181509 |
| 184 | meta_si | 17 | 536.880017 |
| 184 | meta_si | 18 | 544.744924 |
| 184 | meta_si | 19 | 327.148400 |
| 184 | meta_si | 20 | 303.510842 |
| 184 | meta_si | 21 | 524.590370 |
| 184 | meta_si | 22 | 218.232202 |
| 184 | meta_si | 23 | 311.047946 |
| 184 | meta_si | 24 | 529.536740 |
| 185 | meta_base | 1 | 378.380808 |
| 185 | meta_base | 2 | 473.550819 |
| 185 | meta_base | 3 | 453.757354 |
| 185 | meta_base | 4 | 502.112640 |
| 185 | meta_base | 5 | 543.373153 |
| 185 | meta_base | 6 | 552.086443 |
| 185 | meta_base | 7 | 556.347942 |
| 185 | meta_base | 8 | 601.410872 |
| 185 | meta_base | 9 | 808.426580 |
| 185 | meta_base | 10 | 648.158760 |
| 185 | meta_base | 11 | 662.478464 |
| 185 | meta_base | 12 | 648.995691 |
| 185 | meta_base | 13 | 645.941674 |
| 185 | meta_base | 14 | 813.377187 |
| 185 | meta_base | 15 | 642.144421 |
| 185 | meta_base | 16 | 659.215966 |
| 185 | meta_si | 1 | 231.110383 |
| 185 | meta_si | 2 | 264.170090 |
| 185 | meta_si | 3 | 317.553953 |
| 185 | meta_si | 4 | 292.856414 |
| 185 | meta_si | 5 | 307.176467 |
| 185 | meta_si | 6 | 358.092973 |
| 185 | meta_si | 7 | 287.952358 |
| 185 | meta_si | 8 | 366.560381 |
| 185 | meta_si | 9 | 429.833443 |
| 185 | meta_si | 10 | 337.100923 |
| 185 | meta_si | 11 | 476.674249 |
| 185 | meta_si | 12 | 502.062281 |
| 185 | meta_si | 13 | 325.513004 |
| 185 | meta_si | 14 | 538.042599 |
| 185 | meta_si | 15 | 451.098801 |
| 185 | meta_si | 16 | 578.781859 |
| 185 | meta_si | 17 | 408.270191 |
| 185 | meta_si | 18 | 441.848292 |
| 185 | meta_si | 19 | 341.017540 |
| 185 | meta_si | 20 | 502.857265 |
| 185 | meta_si | 21 | 487.301681 |
| 185 | meta_si | 22 | 504.568709 |
| 185 | meta_si | 23 | 432.907906 |
| 185 | meta_si | 24 | 434.719612 |
