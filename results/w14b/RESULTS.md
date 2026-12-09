| Seed | si_features − base mean forgetting | si_features − base T_open | si_features − base old late excess | si_features − base prequential bits | si_features − base prequential bits/symbol | si_features − base newborn exams |
|---|---|---|---|---|---|---|
| 186 | -0.092641 | 0.052485 | 0.078307 | 14596.338031 | 0.171501 | -0.035025 |
| 187 | 0.005320 | -0.031490 | -0.005895 | -11955.849312 | -0.098787 | 0.152395 |
| 188 | -0.063699 | -0.043046 | -0.174543 | -1659.951581 | -0.029773 | -0.030722 |
| 189 | -0.103865 | 0.073274 | -0.071470 | -15286.239728 | -0.211193 | 0.619761 |
| 190 | -0.123888 | -0.007426 | 0.061929 | 3744.365097 | 0.107291 | 0.053802 |
| 191 | 0.044216 | 0.011238 | -0.051459 | 11966.734275 | 0.129233 | 0.027666 |

| Quantity | Measured | Bar | Measured N |
|---|---|---|---|
| meta_base mean old-room forgetting | 0.248708 | ≥ 0.10 | 6 |
| si_features − base forgetting ≤ −0.05 | 4 | ≥ 5 of 6 | 6 |
| si_features − base T_open ≤ −0.05 | 0 | ≥ 5 of 6 | 6 |
| si_features − base prequential bits/symbol (mean) | 0.011379 | ≤ +0.02 | 6 |
| Bars void | False | precondition < 0.10 | 6 |

| Seed | Arm | Mean forgetting | Paired visits | Night sleep share | Prequential bits | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|---|---|---|---|
| 186 | meta_base | 0.318601 | 106 | 0.689239 | 185201.133159 | 1.860944 | 1.444841 |
| 186 | si_features | 0.225961 | 107 | 0.615668 | 199797.471190 | 2.032445 | 1.409816 |
| 187 | meta_base | 0.183490 | 118 | 0.528372 | 194154.294976 | 1.923691 | 1.196256 |
| 187 | si_features | 0.188809 | 108 | 0.521739 | 182198.445664 | 1.824904 | 1.348651 |
| 188 | meta_base | 0.305315 | 105 | 0.605487 | 233671.418640 | 2.414759 | 2.176336 |
| 188 | si_features | 0.241616 | 107 | 0.685927 | 232011.467060 | 2.384986 | 2.145614 |
| 189 | meta_base | 0.201554 | 112 | 0.548417 | 206860.459407 | 2.043107 | 2.069556 |
| 189 | si_features | 0.097689 | 117 | 0.614068 | 191574.219679 | 1.831914 | 2.689317 |
| 190 | meta_base | 0.267381 | 107 | 0.729026 | 204457.405848 | 2.040004 | 1.922349 |
| 190 | si_features | 0.143494 | 97 | 0.658582 | 208201.770945 | 2.147295 | 1.976151 |
| 191 | meta_base | 0.215905 | 103 | 0.655075 | 194453.895822 | 2.008157 | 1.799323 |
| 191 | si_features | 0.260121 | 101 | 0.614391 | 206420.630097 | 2.137391 | 1.826988 |

| Arm mean | Night sleep share | Prequential bits/symbol | Newborn exam bits |
|---|---|---|---|
| meta_base | 0.625936 | 2.048444 | 1.768110 |
| si_features | 0.618396 | 2.059823 | 1.899423 |

Scored lives: 12/12. Missing measurements are NA.
T_open: rooms within checkpoint, then all eight checkpoints. Old late excess: age ≥512 at decisions 3072/3584/4096; W11 oracle floors at each exact exam position.
Mean forgetting: equal weight per completed old-room visit pair, then equal weight per seed for the precondition. Both endpoints score the same first 256 symbols of the 2048-symbol clean continuation, reset state, no learning. Noise/dark rooms have no T_open exam and are excluded.
Visit: consecutive awake stay decisions in the same slot and birth generation; sleep, travel, the end of the eight-stay plan, birth, or life end closes it. One end exam per eligible visit; one before-next exam for the preceding eligible visit. Unreturned/dead-room visits retain null next values.
Other-room decisions count awake stays between the two endpoints; gap_decisions also includes travel and sleep. Newborn exams use the existing born-since-previous-checkpoint flag, with rooms then nonempty checkpoints averaged within each seed.
Replay: both arms uniformly sample one 64-symbol stored glance per nonempty sleep decision. W12 world, losses, traces, controller and probes are unchanged. SI scales the inherited optimizer displacement using old importance; importance accumulates abs(clipped gradient times applied displacement). SI applies only to nu, theta, B_re, B_im, embedding.weight and channel_emb. W/P1/P2/V readouts and the normalized mixer retain unscaled updates.
Night sleep shares are report-only. W14b bars are unchanged; all registered seeds are required for the precondition and mean cost bar. No verdict is assigned.

| Seed | Arm | Layer | End scale median |
|---|---|---|---|
| 186 | meta_base | layer_1/features | 1.000000 |
| 186 | meta_base | layer_1/readouts | 1.000000 |
| 186 | meta_base | layer_2/features | 1.000000 |
| 186 | meta_base | layer_2/readouts | 1.000000 |
| 186 | meta_base | layer_3/features | 1.000000 |
| 186 | meta_base | layer_3/readouts | 1.000000 |
| 186 | meta_base | layer_4/features | 1.000000 |
| 186 | meta_base | layer_4/readouts | 1.000000 |
| 186 | meta_base | mixer/mixer | 1.000000 |
| 186 | si_features | layer_1/features | 0.522407 |
| 186 | si_features | layer_1/readouts | 1.000000 |
| 186 | si_features | layer_2/features | 0.567965 |
| 186 | si_features | layer_2/readouts | 1.000000 |
| 186 | si_features | layer_3/features | 0.568203 |
| 186 | si_features | layer_3/readouts | 1.000000 |
| 186 | si_features | layer_4/features | 0.570962 |
| 186 | si_features | layer_4/readouts | 1.000000 |
| 186 | si_features | mixer/mixer | 1.000000 |
| 187 | meta_base | layer_1/features | 1.000000 |
| 187 | meta_base | layer_1/readouts | 1.000000 |
| 187 | meta_base | layer_2/features | 1.000000 |
| 187 | meta_base | layer_2/readouts | 1.000000 |
| 187 | meta_base | layer_3/features | 1.000000 |
| 187 | meta_base | layer_3/readouts | 1.000000 |
| 187 | meta_base | layer_4/features | 1.000000 |
| 187 | meta_base | layer_4/readouts | 1.000000 |
| 187 | meta_base | mixer/mixer | 1.000000 |
| 187 | si_features | layer_1/features | 0.518365 |
| 187 | si_features | layer_1/readouts | 1.000000 |
| 187 | si_features | layer_2/features | 0.564554 |
| 187 | si_features | layer_2/readouts | 1.000000 |
| 187 | si_features | layer_3/features | 0.566926 |
| 187 | si_features | layer_3/readouts | 1.000000 |
| 187 | si_features | layer_4/features | 0.570181 |
| 187 | si_features | layer_4/readouts | 1.000000 |
| 187 | si_features | mixer/mixer | 1.000000 |
| 188 | meta_base | layer_1/features | 1.000000 |
| 188 | meta_base | layer_1/readouts | 1.000000 |
| 188 | meta_base | layer_2/features | 1.000000 |
| 188 | meta_base | layer_2/readouts | 1.000000 |
| 188 | meta_base | layer_3/features | 1.000000 |
| 188 | meta_base | layer_3/readouts | 1.000000 |
| 188 | meta_base | layer_4/features | 1.000000 |
| 188 | meta_base | layer_4/readouts | 1.000000 |
| 188 | meta_base | mixer/mixer | 1.000000 |
| 188 | si_features | layer_1/features | 0.516717 |
| 188 | si_features | layer_1/readouts | 1.000000 |
| 188 | si_features | layer_2/features | 0.570604 |
| 188 | si_features | layer_2/readouts | 1.000000 |
| 188 | si_features | layer_3/features | 0.569648 |
| 188 | si_features | layer_3/readouts | 1.000000 |
| 188 | si_features | layer_4/features | 0.571811 |
| 188 | si_features | layer_4/readouts | 1.000000 |
| 188 | si_features | mixer/mixer | 1.000000 |
| 189 | meta_base | layer_1/features | 1.000000 |
| 189 | meta_base | layer_1/readouts | 1.000000 |
| 189 | meta_base | layer_2/features | 1.000000 |
| 189 | meta_base | layer_2/readouts | 1.000000 |
| 189 | meta_base | layer_3/features | 1.000000 |
| 189 | meta_base | layer_3/readouts | 1.000000 |
| 189 | meta_base | layer_4/features | 1.000000 |
| 189 | meta_base | layer_4/readouts | 1.000000 |
| 189 | meta_base | mixer/mixer | 1.000000 |
| 189 | si_features | layer_1/features | 0.513594 |
| 189 | si_features | layer_1/readouts | 1.000000 |
| 189 | si_features | layer_2/features | 0.565695 |
| 189 | si_features | layer_2/readouts | 1.000000 |
| 189 | si_features | layer_3/features | 0.566979 |
| 189 | si_features | layer_3/readouts | 1.000000 |
| 189 | si_features | layer_4/features | 0.570765 |
| 189 | si_features | layer_4/readouts | 1.000000 |
| 189 | si_features | mixer/mixer | 1.000000 |
| 190 | meta_base | layer_1/features | 1.000000 |
| 190 | meta_base | layer_1/readouts | 1.000000 |
| 190 | meta_base | layer_2/features | 1.000000 |
| 190 | meta_base | layer_2/readouts | 1.000000 |
| 190 | meta_base | layer_3/features | 1.000000 |
| 190 | meta_base | layer_3/readouts | 1.000000 |
| 190 | meta_base | layer_4/features | 1.000000 |
| 190 | meta_base | layer_4/readouts | 1.000000 |
| 190 | meta_base | mixer/mixer | 1.000000 |
| 190 | si_features | layer_1/features | 0.514082 |
| 190 | si_features | layer_1/readouts | 1.000000 |
| 190 | si_features | layer_2/features | 0.568680 |
| 190 | si_features | layer_2/readouts | 1.000000 |
| 190 | si_features | layer_3/features | 0.568907 |
| 190 | si_features | layer_3/readouts | 1.000000 |
| 190 | si_features | layer_4/features | 0.570730 |
| 190 | si_features | layer_4/readouts | 1.000000 |
| 190 | si_features | mixer/mixer | 1.000000 |
| 191 | meta_base | layer_1/features | 1.000000 |
| 191 | meta_base | layer_1/readouts | 1.000000 |
| 191 | meta_base | layer_2/features | 1.000000 |
| 191 | meta_base | layer_2/readouts | 1.000000 |
| 191 | meta_base | layer_3/features | 1.000000 |
| 191 | meta_base | layer_3/readouts | 1.000000 |
| 191 | meta_base | layer_4/features | 1.000000 |
| 191 | meta_base | layer_4/readouts | 1.000000 |
| 191 | meta_base | mixer/mixer | 1.000000 |
| 191 | si_features | layer_1/features | 0.513422 |
| 191 | si_features | layer_1/readouts | 1.000000 |
| 191 | si_features | layer_2/features | 0.567112 |
| 191 | si_features | layer_2/readouts | 1.000000 |
| 191 | si_features | layer_3/features | 0.567146 |
| 191 | si_features | layer_3/readouts | 1.000000 |
| 191 | si_features | layer_4/features | 0.569639 |
| 191 | si_features | layer_4/readouts | 1.000000 |
| 191 | si_features | mixer/mixer | 1.000000 |

| Seed | Arm | Part | Wall s |
|---|---|---|---|
| 186 | meta_base | 1 | 255.960191 |
| 186 | meta_base | 2 | 328.083428 |
| 186 | meta_base | 3 | 334.221214 |
| 186 | meta_base | 4 | 320.445722 |
| 186 | meta_base | 5 | 361.672412 |
| 186 | meta_base | 6 | 405.619376 |
| 186 | meta_base | 7 | 392.789632 |
| 186 | meta_base | 8 | 369.527127 |
| 186 | meta_base | 9 | 405.795743 |
| 186 | meta_base | 10 | 492.689842 |
| 186 | meta_base | 11 | 495.491720 |
| 186 | meta_base | 12 | 469.090289 |
| 186 | meta_base | 13 | 431.204519 |
| 186 | meta_base | 14 | 317.825224 |
| 186 | meta_base | 15 | 491.736730 |
| 186 | meta_base | 16 | 386.306098 |
| 186 | meta_base | 17 | 547.035361 |
| 186 | meta_base | 18 | 594.132911 |
| 186 | meta_base | 19 | 425.808536 |
| 186 | meta_base | 20 | 574.252886 |
| 186 | meta_base | 21 | 478.147415 |
| 186 | meta_base | 22 | 541.926612 |
| 186 | si_features | 1 | 370.419089 |
| 186 | si_features | 2 | 376.284291 |
| 186 | si_features | 3 | 410.140000 |
| 186 | si_features | 4 | 537.010553 |
| 186 | si_features | 5 | 414.134458 |
| 186 | si_features | 6 | 541.333840 |
| 186 | si_features | 7 | 548.192730 |
| 186 | si_features | 8 | 554.071500 |
| 186 | si_features | 9 | 693.151076 |
| 186 | si_features | 10 | 619.327507 |
| 186 | si_features | 11 | 679.980350 |
| 186 | si_features | 12 | 517.902172 |
| 186 | si_features | 13 | 436.190477 |
| 186 | si_features | 14 | 632.015859 |
| 186 | si_features | 15 | 692.449443 |
| 186 | si_features | 16 | 655.087808 |
| 186 | si_features | 17 | 640.246259 |
| 187 | meta_base | 1 | 245.375133 |
| 187 | meta_base | 2 | 317.161436 |
| 187 | meta_base | 3 | 314.816862 |
| 187 | meta_base | 4 | 309.170352 |
| 187 | meta_base | 5 | 316.826531 |
| 187 | meta_base | 6 | 433.758604 |
| 187 | meta_base | 7 | 411.392797 |
| 187 | meta_base | 8 | 381.215145 |
| 187 | meta_base | 9 | 427.670734 |
| 187 | meta_base | 10 | 505.898483 |
| 187 | meta_base | 11 | 469.759493 |
| 187 | meta_base | 12 | 338.873883 |
| 187 | meta_base | 13 | 539.829706 |
| 187 | meta_base | 14 | 507.016430 |
| 187 | meta_base | 15 | 430.098929 |
| 187 | meta_base | 16 | 454.313721 |
| 187 | meta_base | 17 | 609.802811 |
| 187 | meta_base | 18 | 561.278127 |
| 187 | meta_base | 19 | 468.558154 |
| 187 | meta_base | 20 | 471.570980 |
| 187 | meta_base | 21 | 556.098185 |
| 187 | meta_base | 22 | 533.035151 |
| 187 | si_features | 1 | 337.130671 |
| 187 | si_features | 2 | 398.336143 |
| 187 | si_features | 3 | 460.266125 |
| 187 | si_features | 4 | 464.274995 |
| 187 | si_features | 5 | 517.936007 |
| 187 | si_features | 6 | 461.542043 |
| 187 | si_features | 7 | 599.598616 |
| 187 | si_features | 8 | 681.348079 |
| 187 | si_features | 9 | 497.087200 |
| 187 | si_features | 10 | 694.536943 |
| 187 | si_features | 11 | 402.514750 |
| 187 | si_features | 12 | 702.078570 |
| 187 | si_features | 13 | 625.653977 |
| 187 | si_features | 14 | 747.957713 |
| 187 | si_features | 15 | 717.212857 |
| 187 | si_features | 16 | 651.407348 |
| 187 | si_features | 17 | 706.903265 |
| 188 | meta_base | 1 | 279.256296 |
| 188 | meta_base | 2 | 342.179617 |
| 188 | meta_base | 3 | 355.241723 |
| 188 | meta_base | 4 | 386.377303 |
| 188 | meta_base | 5 | 314.310200 |
| 188 | meta_base | 6 | 423.136168 |
| 188 | meta_base | 7 | 360.003663 |
| 188 | meta_base | 8 | 430.999086 |
| 188 | meta_base | 9 | 368.249994 |
| 188 | meta_base | 10 | 434.464164 |
| 188 | meta_base | 11 | 474.581244 |
| 188 | meta_base | 12 | 399.331434 |
| 188 | meta_base | 13 | 553.307799 |
| 188 | meta_base | 14 | 596.065148 |
| 188 | meta_base | 15 | 431.112714 |
| 188 | meta_base | 16 | 509.026501 |
| 188 | meta_base | 17 | 528.193572 |
| 188 | meta_base | 18 | 601.964883 |
| 188 | meta_base | 19 | 414.104434 |
| 188 | meta_base | 20 | 610.489461 |
| 188 | meta_base | 21 | 449.666434 |
| 188 | meta_base | 22 | 513.373196 |
| 188 | si_features | 1 | 347.216889 |
| 188 | si_features | 2 | 421.332583 |
| 188 | si_features | 3 | 446.505205 |
| 188 | si_features | 4 | 444.850668 |
| 188 | si_features | 5 | 508.867279 |
| 188 | si_features | 6 | 332.467408 |
| 188 | si_features | 7 | 335.506810 |
| 188 | si_features | 8 | 659.948881 |
| 188 | si_features | 9 | 680.617534 |
| 188 | si_features | 10 | 595.844612 |
| 188 | si_features | 11 | 617.346122 |
| 188 | si_features | 12 | 669.594065 |
| 188 | si_features | 13 | 719.822511 |
| 188 | si_features | 14 | 630.938939 |
| 188 | si_features | 15 | 657.806984 |
| 188 | si_features | 16 | 664.598085 |
| 188 | si_features | 17 | 626.797070 |
| 189 | meta_base | 1 | 257.135644 |
| 189 | meta_base | 2 | 307.582002 |
| 189 | meta_base | 3 | 335.608576 |
| 189 | meta_base | 4 | 351.583781 |
| 189 | meta_base | 5 | 193.361147 |
| 189 | meta_base | 6 | 417.446438 |
| 189 | meta_base | 7 | 336.599718 |
| 189 | meta_base | 8 | 350.707417 |
| 189 | meta_base | 9 | 414.508836 |
| 189 | meta_base | 10 | 417.154998 |
| 189 | meta_base | 11 | 442.617848 |
| 189 | meta_base | 12 | 519.238466 |
| 189 | meta_base | 13 | 373.479104 |
| 189 | meta_base | 14 | 492.920473 |
| 189 | meta_base | 15 | 485.799911 |
| 189 | meta_base | 16 | 373.075298 |
| 189 | meta_base | 17 | 548.702228 |
| 189 | meta_base | 18 | 694.556106 |
| 189 | meta_base | 19 | 376.928898 |
| 189 | meta_base | 20 | 516.973662 |
| 189 | meta_base | 21 | 543.587668 |
| 189 | meta_base | 22 | 538.688221 |
| 189 | si_features | 1 | 336.726591 |
| 189 | si_features | 2 | 401.081810 |
| 189 | si_features | 3 | 443.907929 |
| 189 | si_features | 4 | 286.529822 |
| 189 | si_features | 5 | 478.769627 |
| 189 | si_features | 6 | 536.770129 |
| 189 | si_features | 7 | 600.722705 |
| 189 | si_features | 8 | 535.948933 |
| 189 | si_features | 9 | 587.548030 |
| 189 | si_features | 10 | 389.808578 |
| 189 | si_features | 11 | 662.229472 |
| 189 | si_features | 12 | 567.111199 |
| 189 | si_features | 13 | 646.673366 |
| 189 | si_features | 14 | 636.775442 |
| 189 | si_features | 15 | 757.832122 |
| 189 | si_features | 16 | 775.398247 |
| 189 | si_features | 17 | 586.864434 |
| 190 | meta_base | 1 | 257.423094 |
| 190 | meta_base | 2 | 276.017847 |
| 190 | meta_base | 3 | 324.941385 |
| 190 | meta_base | 4 | 277.518242 |
| 190 | meta_base | 5 | 208.129447 |
| 190 | meta_base | 6 | 375.026853 |
| 190 | meta_base | 7 | 431.882475 |
| 190 | meta_base | 8 | 367.904203 |
| 190 | meta_base | 9 | 386.715924 |
| 190 | meta_base | 10 | 451.099333 |
| 190 | meta_base | 11 | 474.650705 |
| 190 | meta_base | 12 | 339.295158 |
| 190 | meta_base | 13 | 470.653185 |
| 190 | meta_base | 14 | 532.178625 |
| 190 | meta_base | 15 | 463.446851 |
| 190 | meta_base | 16 | 541.444032 |
| 190 | meta_base | 17 | 477.478882 |
| 190 | meta_base | 18 | 477.911511 |
| 190 | meta_base | 19 | 486.344112 |
| 190 | meta_base | 20 | 511.628766 |
| 190 | meta_base | 21 | 462.620608 |
| 190 | meta_base | 22 | 506.120993 |
| 190 | si_features | 1 | 351.429244 |
| 190 | si_features | 2 | 403.466723 |
| 190 | si_features | 3 | 416.103390 |
| 190 | si_features | 4 | 466.357114 |
| 190 | si_features | 5 | 432.579859 |
| 190 | si_features | 6 | 490.714069 |
| 190 | si_features | 7 | 660.286907 |
| 190 | si_features | 8 | 346.936956 |
| 190 | si_features | 9 | 701.063832 |
| 190 | si_features | 10 | 551.351119 |
| 190 | si_features | 11 | 809.450737 |
| 190 | si_features | 12 | 706.957792 |
| 190 | si_features | 13 | 636.018078 |
| 190 | si_features | 14 | 673.740106 |
| 190 | si_features | 15 | 634.060861 |
| 190 | si_features | 16 | 675.270954 |
| 190 | si_features | 17 | 375.455505 |
| 191 | meta_base | 1 | 289.987767 |
| 191 | meta_base | 2 | 340.035829 |
| 191 | meta_base | 3 | 190.359633 |
| 191 | meta_base | 4 | 313.919108 |
| 191 | meta_base | 5 | 373.989764 |
| 191 | meta_base | 6 | 425.670470 |
| 191 | meta_base | 7 | 403.948171 |
| 191 | meta_base | 8 | 384.929954 |
| 191 | meta_base | 9 | 272.595844 |
| 191 | meta_base | 10 | 456.576064 |
| 191 | meta_base | 11 | 306.895233 |
| 191 | meta_base | 12 | 513.223043 |
| 191 | meta_base | 13 | 415.765654 |
| 191 | meta_base | 14 | 283.596023 |
| 191 | meta_base | 15 | 526.393728 |
| 191 | meta_base | 16 | 425.444523 |
| 191 | meta_base | 17 | 537.331824 |
| 191 | meta_base | 18 | 584.462045 |
| 191 | meta_base | 19 | 457.843303 |
| 191 | meta_base | 20 | 396.927690 |
| 191 | meta_base | 21 | 624.630393 |
| 191 | meta_base | 22 | 518.031549 |
| 191 | si_features | 1 | 354.326445 |
| 191 | si_features | 2 | 453.189787 |
| 191 | si_features | 3 | 259.667616 |
| 191 | si_features | 4 | 401.334327 |
| 191 | si_features | 5 | 466.496634 |
| 191 | si_features | 6 | 531.547666 |
| 191 | si_features | 7 | 552.952791 |
| 191 | si_features | 8 | 629.953211 |
| 191 | si_features | 9 | 651.053344 |
| 191 | si_features | 10 | 553.410741 |
| 191 | si_features | 11 | 380.812495 |
| 191 | si_features | 12 | 707.021910 |
| 191 | si_features | 13 | 378.855664 |
| 191 | si_features | 14 | 720.744794 |
| 191 | si_features | 15 | 728.002149 |
| 191 | si_features | 16 | 581.068104 |
| 191 | si_features | 17 | 589.952761 |
