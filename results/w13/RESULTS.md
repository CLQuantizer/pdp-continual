| Seed | stale − base mean forgetting | stale − base T_open | stale − base old late excess | stale − base prequential bits | stale − base prequential bits/symbol |
|---|---|---|---|---|---|
| 164 | 0.048941 | -0.032640 | 0.008912 | 15370.157536 | 0.047363 |
| 165 | -0.018274 | 0.043059 | -0.017814 | -12087.462339 | -0.123068 |
| 166 | 0.020264 | -0.054768 | -0.230441 | -23404.034341 | -0.287653 |
| 167 | -0.039789 | 0.075062 | -0.030289 | 12725.601312 | 0.120654 |
| 168 | 0.008234 | -0.087439 | -0.244131 | -3230.661802 | -0.052378 |
| 169 | -0.054914 | 0.009040 | -0.025388 | 8346.143594 | -0.020049 |
| 170 | -0.069684 | 0.033150 | 0.074821 | 14102.888893 | 0.182722 |
| 171 | 0.053042 | 0.015365 | -0.106707 | -29855.017501 | -0.294245 |

| Quantity | Measured | Bar | Measured N |
|---|---|---|---|
| replay_base mean old-room forgetting | 0.274402 | ≥ 0.10 | 8 |
| stale − base forgetting ≤ −0.05 | 2 | ≥ 6 of 8 | 8 |
| stale − base T_open ≤ −0.05 | 2 | ≥ 6 of 8 | 8 |
| stale − base prequential bits/symbol (mean) | -0.053332 | ≤ +0.02 | 8 |
| Bars void | False | precondition < 0.10 | 8 |

| Seed | Arm | Mean forgetting | Paired visits | Night sleep share | Prequential bits | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|---|---|---|---|
| 164 | replay_base | 0.242299 | 114 | 0.619485 | 247344.503387 | 2.328167 | 2.352699 |
| 164 | replay_stale | 0.291240 | 124 | 0.585821 | 262714.660924 | 2.375530 | 2.353374 |
| 165 | replay_base | 0.275414 | 127 | 0.663534 | 255443.758359 | 2.374366 | 2.499327 |
| 165 | replay_stale | 0.257140 | 124 | 0.683752 | 243356.296020 | 2.251298 | 2.531743 |
| 166 | replay_base | 0.221135 | 104 | 0.621495 | 222754.747715 | 2.205667 | 2.116987 |
| 166 | replay_stale | 0.241399 | 107 | 0.710425 | 199350.713374 | 1.918014 | 2.001647 |
| 167 | replay_base | 0.300471 | 116 | 0.707386 | 215641.201257 | 2.044535 | 1.614342 |
| 167 | replay_stale | 0.260682 | 113 | 0.628652 | 228366.802569 | 2.165189 | 1.883951 |
| 168 | replay_base | 0.279675 | 105 | 0.638915 | 204576.456883 | 2.152530 | 2.205248 |
| 168 | replay_stale | 0.287909 | 109 | 0.643054 | 201345.795081 | 2.100152 | 2.371023 |
| 169 | replay_base | 0.354146 | 114 | 0.737441 | 192271.980294 | 1.868314 | 2.844138 |
| 169 | replay_stale | 0.299232 | 121 | 0.682277 | 200618.123888 | 1.848265 | 2.857901 |
| 170 | replay_base | 0.246071 | 114 | 0.683605 | 179818.796266 | 1.839993 | 1.343942 |
| 170 | replay_stale | 0.176388 | 107 | 0.602885 | 193921.685160 | 2.022715 | 1.375863 |
| 171 | replay_base | 0.276001 | 110 | 0.552336 | 262486.278774 | 2.698255 | 2.666012 |
| 171 | replay_stale | 0.329043 | 103 | 0.602444 | 232631.261274 | 2.404010 | 2.499950 |

| Arm mean | Night sleep share | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|
| replay_base | 0.653025 | 2.188978 | 2.205337 |
| replay_stale | 0.642414 | 2.135647 | 2.234432 |

Scored lives: 16/16. Missing measurements are NA.
T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.
Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.
Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.
Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.
Replay: one stored glance per nonempty sleep decision, 64 symbols, same zero-state learning and full exam-store rescore. Base samples uniformly; stale samples proportional to 1 + decisions since actual departure. Current room/corridor have zero staleness. Birth leaves departure clocks and reservoirs intact.
Night sleep shares are report-only. W13 bars are unchanged; all eight seeds are required for the precondition and mean cost bar. No verdict is assigned.

| Seed | Arm | Part | Wall s |
|---|---|---|---|
| 164 | replay_base | 1 | 414.482377 |
| 164 | replay_base | 2 | 506.025193 |
| 164 | replay_base | 3 | 528.719250 |
| 164 | replay_base | 4 | 545.860197 |
| 164 | replay_base | 5 | 701.147106 |
| 164 | replay_base | 6 | 436.355782 |
| 164 | replay_base | 7 | 753.093521 |
| 164 | replay_base | 8 | 767.182989 |
| 164 | replay_base | 9 | 443.096431 |
| 164 | replay_base | 10 | 770.248173 |
| 164 | replay_base | 11 | 876.370710 |
| 164 | replay_base | 12 | 655.282099 |
| 164 | replay_base | 13 | 923.043113 |
| 164 | replay_base | 14 | 469.100931 |
| 164 | replay_stale | 1 | 460.879574 |
| 164 | replay_stale | 2 | 516.087227 |
| 164 | replay_stale | 3 | 318.131972 |
| 164 | replay_stale | 4 | 628.331757 |
| 164 | replay_stale | 5 | 543.242514 |
| 164 | replay_stale | 6 | 441.111552 |
| 164 | replay_stale | 7 | 626.215643 |
| 164 | replay_stale | 8 | 777.983854 |
| 164 | replay_stale | 9 | 757.419763 |
| 164 | replay_stale | 10 | 737.725523 |
| 164 | replay_stale | 11 | 762.270554 |
| 164 | replay_stale | 12 | 894.694953 |
| 164 | replay_stale | 13 | 763.511156 |
| 164 | replay_stale | 14 | 806.364101 |
| 165 | replay_base | 1 | 468.347188 |
| 165 | replay_base | 2 | 479.798139 |
| 165 | replay_base | 3 | 508.873563 |
| 165 | replay_base | 4 | 537.996060 |
| 165 | replay_base | 5 | 643.372616 |
| 165 | replay_base | 6 | 630.476728 |
| 165 | replay_base | 7 | 705.898403 |
| 165 | replay_base | 8 | 709.530143 |
| 165 | replay_base | 9 | 708.181514 |
| 165 | replay_base | 10 | 781.887875 |
| 165 | replay_base | 11 | 788.865727 |
| 165 | replay_base | 12 | 643.138667 |
| 165 | replay_base | 13 | 457.035147 |
| 165 | replay_base | 14 | 849.910408 |
| 165 | replay_stale | 1 | 474.816781 |
| 165 | replay_stale | 2 | 561.195843 |
| 165 | replay_stale | 3 | 523.133128 |
| 165 | replay_stale | 4 | 588.468004 |
| 165 | replay_stale | 5 | 668.215040 |
| 165 | replay_stale | 6 | 712.551914 |
| 165 | replay_stale | 7 | 843.203574 |
| 165 | replay_stale | 8 | 698.003964 |
| 165 | replay_stale | 9 | 663.695237 |
| 165 | replay_stale | 10 | 745.956438 |
| 165 | replay_stale | 11 | 379.356901 |
| 165 | replay_stale | 12 | 705.680491 |
| 165 | replay_stale | 13 | 902.163661 |
| 165 | replay_stale | 14 | 793.141733 |
| 166 | replay_base | 1 | 422.506921 |
| 166 | replay_base | 2 | 468.632037 |
| 166 | replay_base | 3 | 566.260088 |
| 166 | replay_base | 4 | 515.551964 |
| 166 | replay_base | 5 | 596.892738 |
| 166 | replay_base | 6 | 603.749603 |
| 166 | replay_base | 7 | 758.359907 |
| 166 | replay_base | 8 | 650.556939 |
| 166 | replay_base | 9 | 750.532268 |
| 166 | replay_base | 10 | 797.208690 |
| 166 | replay_base | 11 | 753.449309 |
| 166 | replay_base | 12 | 733.742071 |
| 166 | replay_base | 13 | 894.559556 |
| 166 | replay_base | 14 | 492.897386 |
| 166 | replay_stale | 1 | 462.605545 |
| 166 | replay_stale | 2 | 469.974227 |
| 166 | replay_stale | 3 | 538.097927 |
| 166 | replay_stale | 4 | 542.162448 |
| 166 | replay_stale | 5 | 613.581171 |
| 166 | replay_stale | 6 | 343.634798 |
| 166 | replay_stale | 7 | 763.905499 |
| 166 | replay_stale | 8 | 697.470033 |
| 166 | replay_stale | 9 | 631.955362 |
| 166 | replay_stale | 10 | 759.072206 |
| 166 | replay_stale | 11 | 439.037515 |
| 166 | replay_stale | 12 | 807.570238 |
| 166 | replay_stale | 13 | 901.165698 |
| 166 | replay_stale | 14 | 737.087809 |
| 167 | replay_base | 1 | 251.450963 |
| 167 | replay_base | 2 | 518.090851 |
| 167 | replay_base | 3 | 526.546632 |
| 167 | replay_base | 4 | 743.916786 |
| 167 | replay_base | 5 | 671.245620 |
| 167 | replay_base | 6 | 624.818528 |
| 167 | replay_base | 7 | 921.724583 |
| 167 | replay_base | 8 | 822.827988 |
| 167 | replay_base | 9 | 764.672298 |
| 167 | replay_base | 10 | 744.580303 |
| 167 | replay_base | 11 | 428.436834 |
| 167 | replay_base | 12 | 810.351271 |
| 167 | replay_base | 13 | 785.431195 |
| 167 | replay_base | 14 | 884.217689 |
| 167 | replay_stale | 1 | 461.656430 |
| 167 | replay_stale | 2 | 550.965304 |
| 167 | replay_stale | 3 | 512.713885 |
| 167 | replay_stale | 4 | 596.675117 |
| 167 | replay_stale | 5 | 670.313411 |
| 167 | replay_stale | 6 | 727.672585 |
| 167 | replay_stale | 7 | 783.197301 |
| 167 | replay_stale | 8 | 758.964232 |
| 167 | replay_stale | 9 | 800.624975 |
| 167 | replay_stale | 10 | 646.650361 |
| 167 | replay_stale | 11 | 775.784184 |
| 167 | replay_stale | 12 | 814.900472 |
| 167 | replay_stale | 13 | 673.814857 |
| 167 | replay_stale | 14 | 825.066985 |
| 168 | replay_base | 1 | 502.988103 |
| 168 | replay_base | 2 | 483.875522 |
| 168 | replay_base | 3 | 647.904998 |
| 168 | replay_base | 4 | 549.981992 |
| 168 | replay_base | 5 | 655.789356 |
| 168 | replay_base | 6 | 688.466600 |
| 168 | replay_base | 7 | 657.851821 |
| 168 | replay_base | 8 | 727.930722 |
| 168 | replay_base | 9 | 701.140479 |
| 168 | replay_base | 10 | 436.499216 |
| 168 | replay_base | 11 | 433.090636 |
| 168 | replay_base | 12 | 727.636368 |
| 168 | replay_base | 13 | 539.101465 |
| 168 | replay_base | 14 | 765.729236 |
| 168 | replay_stale | 1 | 254.493490 |
| 168 | replay_stale | 2 | 287.211469 |
| 168 | replay_stale | 3 | 563.075983 |
| 168 | replay_stale | 4 | 618.805782 |
| 168 | replay_stale | 5 | 595.771909 |
| 168 | replay_stale | 6 | 730.839399 |
| 168 | replay_stale | 7 | 684.520441 |
| 168 | replay_stale | 8 | 717.637584 |
| 168 | replay_stale | 9 | 706.253230 |
| 168 | replay_stale | 10 | 673.952176 |
| 168 | replay_stale | 11 | 791.595779 |
| 168 | replay_stale | 12 | 836.605202 |
| 168 | replay_stale | 13 | 888.034312 |
| 168 | replay_stale | 14 | 1003.905200 |
| 169 | replay_base | 1 | 442.636332 |
| 169 | replay_base | 2 | 494.176483 |
| 169 | replay_base | 3 | 642.927959 |
| 169 | replay_base | 4 | 605.869989 |
| 169 | replay_base | 5 | 571.747007 |
| 169 | replay_base | 6 | 716.619858 |
| 169 | replay_base | 7 | 734.818254 |
| 169 | replay_base | 8 | 697.624550 |
| 169 | replay_base | 9 | 676.703471 |
| 169 | replay_base | 10 | 752.079020 |
| 169 | replay_base | 11 | 728.432939 |
| 169 | replay_base | 12 | 746.520306 |
| 169 | replay_base | 13 | 694.880834 |
| 169 | replay_base | 14 | 529.507444 |
| 169 | replay_stale | 1 | 405.833425 |
| 169 | replay_stale | 2 | 493.382619 |
| 169 | replay_stale | 3 | 496.782315 |
| 169 | replay_stale | 4 | 786.525647 |
| 169 | replay_stale | 5 | 587.831976 |
| 169 | replay_stale | 6 | 777.955132 |
| 169 | replay_stale | 7 | 688.343715 |
| 169 | replay_stale | 8 | 690.708161 |
| 169 | replay_stale | 9 | 766.283085 |
| 169 | replay_stale | 10 | 906.258190 |
| 169 | replay_stale | 11 | 726.668239 |
| 169 | replay_stale | 12 | 720.929894 |
| 169 | replay_stale | 13 | 798.043777 |
| 169 | replay_stale | 14 | 757.872111 |
| 170 | replay_base | 1 | 473.789758 |
| 170 | replay_base | 2 | 543.569971 |
| 170 | replay_base | 3 | 526.951284 |
| 170 | replay_base | 4 | 630.364589 |
| 170 | replay_base | 5 | 632.673509 |
| 170 | replay_base | 6 | 685.405062 |
| 170 | replay_base | 7 | 604.387398 |
| 170 | replay_base | 8 | 837.289739 |
| 170 | replay_base | 9 | 810.190080 |
| 170 | replay_base | 10 | 477.514644 |
| 170 | replay_base | 11 | 669.576804 |
| 170 | replay_base | 12 | 707.834455 |
| 170 | replay_base | 13 | 811.473637 |
| 170 | replay_base | 14 | 918.682095 |
| 170 | replay_stale | 1 | 428.520736 |
| 170 | replay_stale | 2 | 481.051044 |
| 170 | replay_stale | 3 | 516.928822 |
| 170 | replay_stale | 4 | 538.252300 |
| 170 | replay_stale | 5 | 544.085568 |
| 170 | replay_stale | 6 | 672.624803 |
| 170 | replay_stale | 7 | 777.710684 |
| 170 | replay_stale | 8 | 769.860236 |
| 170 | replay_stale | 9 | 683.317163 |
| 170 | replay_stale | 10 | 845.414948 |
| 170 | replay_stale | 11 | 677.205598 |
| 170 | replay_stale | 12 | 695.090626 |
| 170 | replay_stale | 13 | 1052.839057 |
| 170 | replay_stale | 14 | 928.471163 |
| 171 | replay_base | 1 | 439.356230 |
| 171 | replay_base | 2 | 290.769814 |
| 171 | replay_base | 3 | 532.125421 |
| 171 | replay_base | 4 | 522.548333 |
| 171 | replay_base | 5 | 597.544009 |
| 171 | replay_base | 6 | 589.168891 |
| 171 | replay_base | 7 | 715.936181 |
| 171 | replay_base | 8 | 818.142708 |
| 171 | replay_base | 9 | 690.920996 |
| 171 | replay_base | 10 | 801.305578 |
| 171 | replay_base | 11 | 386.695849 |
| 171 | replay_base | 12 | 433.636714 |
| 171 | replay_base | 13 | 855.678428 |
| 171 | replay_base | 14 | 886.484413 |
| 171 | replay_stale | 1 | 416.971988 |
| 171 | replay_stale | 2 | 542.512045 |
| 171 | replay_stale | 3 | 516.431526 |
| 171 | replay_stale | 4 | 610.283935 |
| 171 | replay_stale | 5 | 586.238715 |
| 171 | replay_stale | 6 | 590.243250 |
| 171 | replay_stale | 7 | 732.209287 |
| 171 | replay_stale | 8 | 689.150232 |
| 171 | replay_stale | 9 | 413.389609 |
| 171 | replay_stale | 10 | 647.008838 |
| 171 | replay_stale | 11 | 732.979829 |
| 171 | replay_stale | 12 | 809.325499 |
| 171 | replay_stale | 13 | 758.458307 |
| 171 | replay_stale | 14 | 974.383000 |
