| Seed | stale4 − base mean forgetting | stale4 − base T_open | stale4 − base old late excess | stale4 − base prequential bits | stale4 − base prequential bits/symbol |
|---|---|---|---|---|---|
| 172 | -0.031085 | 0.077773 | -0.042033 | 41013.534349 | 0.352492 |
| 173 | -0.074479 | -0.144995 | -0.072287 | -6145.543526 | -0.024409 |
| 174 | -0.130428 | -0.077746 | -0.237660 | 2467.240075 | 0.066561 |
| 175 | -0.090152 | -0.124517 | -0.057896 | -9952.399224 | -0.104614 |
| 176 | -0.033089 | 0.028506 | 0.068552 | -2715.539315 | -0.063400 |
| 177 | -0.084593 | 0.083679 | 0.204354 | 10673.126969 | 0.119674 |

| Quantity | Measured | Bar | Measured N |
|---|---|---|---|
| replay_base mean old-room forgetting | 0.302254 | ≥ 0.10 | 6 |
| stale4 − base forgetting ≤ −0.05 | 4 | ≥ 5 of 6 | 6 |
| stale4 − base T_open ≤ −0.05 | 3 | ≥ 5 of 6 | 6 |
| stale4 − base prequential bits/symbol (mean) | 0.057717 | ≤ +0.02 | 6 |
| Bars void | False | precondition < 0.10 | 6 |

| Seed | Arm | Mean forgetting | Paired visits | Night sleep share | Prequential bits | Prequential bits/symbol | Newborn exam bits | Measured cost/life (s) |
|---|---|---|---|---|---|---|---|---|
| 172 | replay_base | 0.291046 | 96 | 0.665743 | 184078.525889 | 1.913657 | 2.652088 | 9392.861476 |
| 172 | replay_stale4 | 0.259962 | 103 | 0.538603 | 225092.060239 | 2.266149 | 3.180287 | 13555.736559 |
| 173 | replay_base | 0.303659 | 109 | 0.615313 | 225351.775885 | 2.245613 | 2.193575 | 9759.018983 |
| 173 | replay_stale4 | 0.229180 | 109 | 0.645985 | 219206.232359 | 2.221205 | 2.161825 | 13409.903890 |
| 174 | replay_base | 0.293081 | 119 | 0.676527 | 185279.468647 | 1.722184 | 1.194570 | 9181.099383 |
| 174 | replay_stale4 | 0.162654 | 112 | 0.674136 | 187746.708722 | 1.788745 | 1.277203 | 12824.484858 |
| 175 | replay_base | 0.258516 | 118 | 0.611996 | 217445.158447 | 2.144937 | 1.791462 | 9448.481856 |
| 175 | replay_stale4 | 0.168364 | 116 | 0.639513 | 207492.759223 | 2.040324 | 1.767718 | 13287.417330 |
| 176 | replay_base | 0.320322 | 117 | 0.596064 | 219374.615622 | 2.050077 | 2.349082 | 8797.947285 |
| 176 | replay_stale4 | 0.287233 | 119 | 0.679922 | 216659.076307 | 1.986677 | 2.774200 | 12223.129642 |
| 177 | replay_base | 0.346902 | 115 | 0.647717 | 218136.814890 | 2.009663 | 2.059262 | 9944.141178 |
| 177 | replay_stale4 | 0.262310 | 115 | 0.634191 | 228809.941859 | 2.129336 | 2.344168 | 13297.289505 |

| Arm mean | Night sleep share | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|
| replay_base | 0.635560 | 2.014355 | 2.040006 |
| replay_stale4 | 0.635392 | 2.072073 | 2.250900 |

Scored lives: 12/12. Missing measurements are NA.
T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.
Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.
Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.
Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.
Replay: base 1 / stale4 4 stored glances per nonempty sleep decision, with replacement, 64 symbols each; same sequential zero-state learning, final exam-store rescore. Base samples uniformly; stale samples proportional to 1 + decisions since actual departure. Current room/corridor have zero staleness. Birth leaves departure clocks and reservoirs intact.
Night sleep shares are report-only. Registered bars are unchanged; all registered seeds are required for the precondition and mean cost bar. No verdict is assigned.

| Seed | Arm | Part | Wall s |
|---|---|---|---|
| 172 | replay_base | 1 | 407.228834 |
| 172 | replay_base | 2 | 299.939195 |
| 172 | replay_base | 3 | 481.076146 |
| 172 | replay_base | 4 | 580.308224 |
| 172 | replay_base | 5 | 596.039016 |
| 172 | replay_base | 6 | 604.875003 |
| 172 | replay_base | 7 | 572.218801 |
| 172 | replay_base | 8 | 706.236194 |
| 172 | replay_base | 9 | 677.305106 |
| 172 | replay_base | 10 | 707.162739 |
| 172 | replay_base | 11 | 652.930823 |
| 172 | replay_base | 12 | 790.779501 |
| 172 | replay_base | 13 | 687.904027 |
| 172 | replay_base | 14 | 751.728064 |
| 172 | replay_base | 15 | 877.129804 |
| 172 | replay_stale4 | 1 | 196.597845 |
| 172 | replay_stale4 | 2 | 394.374973 |
| 172 | replay_stale4 | 3 | 279.082948 |
| 172 | replay_stale4 | 4 | 596.091732 |
| 172 | replay_stale4 | 5 | 308.329328 |
| 172 | replay_stale4 | 6 | 508.302262 |
| 172 | replay_stale4 | 7 | 589.324383 |
| 172 | replay_stale4 | 8 | 439.350862 |
| 172 | replay_stale4 | 9 | 481.219836 |
| 172 | replay_stale4 | 10 | 263.660568 |
| 172 | replay_stale4 | 11 | 515.043800 |
| 172 | replay_stale4 | 12 | 488.222248 |
| 172 | replay_stale4 | 13 | 408.657622 |
| 172 | replay_stale4 | 14 | 622.473693 |
| 172 | replay_stale4 | 15 | 396.249715 |
| 172 | replay_stale4 | 16 | 582.845311 |
| 172 | replay_stale4 | 17 | 271.662380 |
| 172 | replay_stale4 | 18 | 896.881253 |
| 172 | replay_stale4 | 19 | 562.680440 |
| 172 | replay_stale4 | 20 | 420.151667 |
| 172 | replay_stale4 | 21 | 765.725584 |
| 172 | replay_stale4 | 22 | 374.975071 |
| 172 | replay_stale4 | 23 | 425.431983 |
| 172 | replay_stale4 | 24 | 527.959187 |
| 172 | replay_stale4 | 25 | 437.315839 |
| 172 | replay_stale4 | 26 | 315.227814 |
| 172 | replay_stale4 | 27 | 826.600824 |
| 172 | replay_stale4 | 28 | 661.297390 |
| 173 | replay_base | 1 | 411.908302 |
| 173 | replay_base | 2 | 506.463233 |
| 173 | replay_base | 3 | 515.490973 |
| 173 | replay_base | 4 | 601.971722 |
| 173 | replay_base | 5 | 624.742806 |
| 173 | replay_base | 6 | 605.355950 |
| 173 | replay_base | 7 | 579.027763 |
| 173 | replay_base | 8 | 737.853274 |
| 173 | replay_base | 9 | 578.428250 |
| 173 | replay_base | 10 | 882.221450 |
| 173 | replay_base | 11 | 754.192541 |
| 173 | replay_base | 12 | 613.817028 |
| 173 | replay_base | 13 | 892.191056 |
| 173 | replay_base | 14 | 695.120985 |
| 173 | replay_base | 15 | 760.233649 |
| 173 | replay_stale4 | 1 | 343.328664 |
| 173 | replay_stale4 | 2 | 301.690642 |
| 173 | replay_stale4 | 3 | 232.313829 |
| 173 | replay_stale4 | 4 | 617.281994 |
| 173 | replay_stale4 | 5 | 284.586196 |
| 173 | replay_stale4 | 6 | 385.262341 |
| 173 | replay_stale4 | 7 | 439.282284 |
| 173 | replay_stale4 | 8 | 499.157661 |
| 173 | replay_stale4 | 9 | 387.357752 |
| 173 | replay_stale4 | 10 | 246.965493 |
| 173 | replay_stale4 | 11 | 642.171009 |
| 173 | replay_stale4 | 12 | 369.974405 |
| 173 | replay_stale4 | 13 | 725.170234 |
| 173 | replay_stale4 | 14 | 583.542740 |
| 173 | replay_stale4 | 15 | 301.051046 |
| 173 | replay_stale4 | 16 | 796.081322 |
| 173 | replay_stale4 | 17 | 461.621985 |
| 173 | replay_stale4 | 18 | 516.180376 |
| 173 | replay_stale4 | 19 | 372.051875 |
| 173 | replay_stale4 | 20 | 598.084723 |
| 173 | replay_stale4 | 21 | 482.692696 |
| 173 | replay_stale4 | 22 | 280.518874 |
| 173 | replay_stale4 | 23 | 616.170193 |
| 173 | replay_stale4 | 24 | 628.087545 |
| 173 | replay_stale4 | 25 | 509.350177 |
| 173 | replay_stale4 | 26 | 444.624797 |
| 173 | replay_stale4 | 27 | 640.027122 |
| 173 | replay_stale4 | 28 | 705.275913 |
| 174 | replay_base | 1 | 411.437504 |
| 174 | replay_base | 2 | 557.306602 |
| 174 | replay_base | 3 | 553.312651 |
| 174 | replay_base | 4 | 565.677673 |
| 174 | replay_base | 5 | 585.083451 |
| 174 | replay_base | 6 | 564.325564 |
| 174 | replay_base | 7 | 734.067353 |
| 174 | replay_base | 8 | 743.969152 |
| 174 | replay_base | 9 | 648.952693 |
| 174 | replay_base | 10 | 732.809443 |
| 174 | replay_base | 11 | 602.268460 |
| 174 | replay_base | 12 | 428.556397 |
| 174 | replay_base | 13 | 790.548401 |
| 174 | replay_base | 14 | 856.318600 |
| 174 | replay_base | 15 | 406.465439 |
| 174 | replay_stale4 | 1 | 245.469048 |
| 174 | replay_stale4 | 2 | 335.387211 |
| 174 | replay_stale4 | 3 | 390.821501 |
| 174 | replay_stale4 | 4 | 246.983387 |
| 174 | replay_stale4 | 5 | 331.500803 |
| 174 | replay_stale4 | 6 | 454.987875 |
| 174 | replay_stale4 | 7 | 497.065495 |
| 174 | replay_stale4 | 8 | 458.236529 |
| 174 | replay_stale4 | 9 | 527.909082 |
| 174 | replay_stale4 | 10 | 149.024587 |
| 174 | replay_stale4 | 11 | 584.406128 |
| 174 | replay_stale4 | 12 | 519.553896 |
| 174 | replay_stale4 | 13 | 411.209090 |
| 174 | replay_stale4 | 14 | 647.448890 |
| 174 | replay_stale4 | 15 | 368.506259 |
| 174 | replay_stale4 | 16 | 667.258065 |
| 174 | replay_stale4 | 17 | 162.447999 |
| 174 | replay_stale4 | 18 | 702.257775 |
| 174 | replay_stale4 | 19 | 399.377924 |
| 174 | replay_stale4 | 20 | 580.651386 |
| 174 | replay_stale4 | 21 | 518.304734 |
| 174 | replay_stale4 | 22 | 491.929665 |
| 174 | replay_stale4 | 23 | 569.514498 |
| 174 | replay_stale4 | 24 | 155.276613 |
| 174 | replay_stale4 | 25 | 686.317793 |
| 174 | replay_stale4 | 26 | 697.814245 |
| 174 | replay_stale4 | 27 | 403.973995 |
| 174 | replay_stale4 | 28 | 620.850385 |
| 175 | replay_base | 1 | 425.636239 |
| 175 | replay_base | 2 | 479.280832 |
| 175 | replay_base | 3 | 520.576536 |
| 175 | replay_base | 4 | 567.684628 |
| 175 | replay_base | 5 | 588.972567 |
| 175 | replay_base | 6 | 545.644315 |
| 175 | replay_base | 7 | 664.559570 |
| 175 | replay_base | 8 | 650.168598 |
| 175 | replay_base | 9 | 655.557553 |
| 175 | replay_base | 10 | 826.388433 |
| 175 | replay_base | 11 | 576.282451 |
| 175 | replay_base | 12 | 773.964325 |
| 175 | replay_base | 13 | 890.178979 |
| 175 | replay_base | 14 | 750.287799 |
| 175 | replay_base | 15 | 533.299032 |
| 175 | replay_stale4 | 1 | 198.437798 |
| 175 | replay_stale4 | 2 | 372.083640 |
| 175 | replay_stale4 | 3 | 284.670143 |
| 175 | replay_stale4 | 4 | 410.786034 |
| 175 | replay_stale4 | 5 | 447.287306 |
| 175 | replay_stale4 | 6 | 445.877288 |
| 175 | replay_stale4 | 7 | 534.830251 |
| 175 | replay_stale4 | 8 | 414.515581 |
| 175 | replay_stale4 | 9 | 349.215473 |
| 175 | replay_stale4 | 10 | 366.271354 |
| 175 | replay_stale4 | 11 | 488.861684 |
| 175 | replay_stale4 | 12 | 693.489826 |
| 175 | replay_stale4 | 13 | 374.874610 |
| 175 | replay_stale4 | 14 | 523.200901 |
| 175 | replay_stale4 | 15 | 454.898044 |
| 175 | replay_stale4 | 16 | 629.015649 |
| 175 | replay_stale4 | 17 | 304.707933 |
| 175 | replay_stale4 | 18 | 611.213327 |
| 175 | replay_stale4 | 19 | 436.409730 |
| 175 | replay_stale4 | 20 | 584.373530 |
| 175 | replay_stale4 | 21 | 614.333231 |
| 175 | replay_stale4 | 22 | 354.909864 |
| 175 | replay_stale4 | 23 | 723.832216 |
| 175 | replay_stale4 | 24 | 475.337833 |
| 175 | replay_stale4 | 25 | 454.751655 |
| 175 | replay_stale4 | 26 | 551.504433 |
| 175 | replay_stale4 | 27 | 484.133895 |
| 175 | replay_stale4 | 28 | 703.594101 |
| 176 | replay_base | 1 | 435.737652 |
| 176 | replay_base | 2 | 464.835042 |
| 176 | replay_base | 3 | 536.537517 |
| 176 | replay_base | 4 | 540.293349 |
| 176 | replay_base | 5 | 308.704311 |
| 176 | replay_base | 6 | 374.046397 |
| 176 | replay_base | 7 | 627.746382 |
| 176 | replay_base | 8 | 629.911929 |
| 176 | replay_base | 9 | 706.450634 |
| 176 | replay_base | 10 | 711.263487 |
| 176 | replay_base | 11 | 600.171035 |
| 176 | replay_base | 12 | 892.008223 |
| 176 | replay_base | 13 | 690.480128 |
| 176 | replay_base | 14 | 459.362686 |
| 176 | replay_base | 15 | 820.398514 |
| 176 | replay_stale4 | 1 | 198.934702 |
| 176 | replay_stale4 | 2 | 337.465839 |
| 176 | replay_stale4 | 3 | 256.137489 |
| 176 | replay_stale4 | 4 | 568.059071 |
| 176 | replay_stale4 | 5 | 403.114115 |
| 176 | replay_stale4 | 6 | 302.947622 |
| 176 | replay_stale4 | 7 | 492.753171 |
| 176 | replay_stale4 | 8 | 299.414182 |
| 176 | replay_stale4 | 9 | 573.801550 |
| 176 | replay_stale4 | 10 | 407.392883 |
| 176 | replay_stale4 | 11 | 430.083740 |
| 176 | replay_stale4 | 12 | 351.791426 |
| 176 | replay_stale4 | 13 | 488.202288 |
| 176 | replay_stale4 | 14 | 638.810694 |
| 176 | replay_stale4 | 15 | 294.644467 |
| 176 | replay_stale4 | 16 | 624.430973 |
| 176 | replay_stale4 | 17 | 366.428184 |
| 176 | replay_stale4 | 18 | 497.830479 |
| 176 | replay_stale4 | 19 | 534.822922 |
| 176 | replay_stale4 | 20 | 311.305378 |
| 176 | replay_stale4 | 21 | 587.970243 |
| 176 | replay_stale4 | 22 | 683.024525 |
| 176 | replay_stale4 | 23 | 315.939176 |
| 176 | replay_stale4 | 24 | 157.980172 |
| 176 | replay_stale4 | 25 | 617.307405 |
| 176 | replay_stale4 | 26 | 389.155049 |
| 176 | replay_stale4 | 27 | 492.845906 |
| 176 | replay_stale4 | 28 | 600.535993 |
| 177 | replay_base | 1 | 438.606631 |
| 177 | replay_base | 2 | 446.864963 |
| 177 | replay_base | 3 | 487.174706 |
| 177 | replay_base | 4 | 659.083447 |
| 177 | replay_base | 5 | 618.920035 |
| 177 | replay_base | 6 | 699.283816 |
| 177 | replay_base | 7 | 654.398453 |
| 177 | replay_base | 8 | 646.080559 |
| 177 | replay_base | 9 | 631.369167 |
| 177 | replay_base | 10 | 798.544150 |
| 177 | replay_base | 11 | 805.731215 |
| 177 | replay_base | 12 | 874.969078 |
| 177 | replay_base | 13 | 636.479395 |
| 177 | replay_base | 14 | 894.746790 |
| 177 | replay_base | 15 | 651.888770 |
| 177 | replay_stale4 | 1 | 234.880677 |
| 177 | replay_stale4 | 2 | 401.859642 |
| 177 | replay_stale4 | 3 | 262.871107 |
| 177 | replay_stale4 | 4 | 498.452410 |
| 177 | replay_stale4 | 5 | 548.956033 |
| 177 | replay_stale4 | 6 | 312.847642 |
| 177 | replay_stale4 | 7 | 416.529401 |
| 177 | replay_stale4 | 8 | 343.264734 |
| 177 | replay_stale4 | 9 | 465.073453 |
| 177 | replay_stale4 | 10 | 264.382658 |
| 177 | replay_stale4 | 11 | 587.856541 |
| 177 | replay_stale4 | 12 | 488.150490 |
| 177 | replay_stale4 | 13 | 351.549399 |
| 177 | replay_stale4 | 14 | 681.829177 |
| 177 | replay_stale4 | 15 | 315.481349 |
| 177 | replay_stale4 | 16 | 866.374776 |
| 177 | replay_stale4 | 17 | 572.183844 |
| 177 | replay_stale4 | 18 | 521.969734 |
| 177 | replay_stale4 | 19 | 387.128925 |
| 177 | replay_stale4 | 20 | 455.643115 |
| 177 | replay_stale4 | 21 | 529.754883 |
| 177 | replay_stale4 | 22 | 493.903729 |
| 177 | replay_stale4 | 23 | 688.200326 |
| 177 | replay_stale4 | 24 | 307.239765 |
| 177 | replay_stale4 | 25 | 642.706889 |
| 177 | replay_stale4 | 26 | 272.345687 |
| 177 | replay_stale4 | 27 | 788.422263 |
| 177 | replay_stale4 | 28 | 597.430856 |
