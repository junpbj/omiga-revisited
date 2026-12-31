# Table 2: behavior cloning and the reported OMIGA results; Table 10: their difference

BC: mean (standard deviation) over five seeds. Bold: the higher mean when the 95% Welch interval of the difference excludes zero (marked `*`).

| Task | Dataset | Data mean | OMIGA (reported) | BC | Survival | BC - OMIGA |
|---|---|---|---|---|---|---|
| Hopper | expert | 2452 | 860 (709) | **3524 (110)** | 0.99 | +2665 [+1789, +3540]* |
| Hopper | medium-expert | 1191 | 709 (596) | **3308 (568)** | 0.85 | +2599 [+1749, +3448]* |
| Hopper | medium | 724 | 1189 (544) | 824 (54) | 0.00 | -365 [-1039, +309] |
| Hopper | medium-replay | 746 | 774 (494) | 413 (94) | 0.00 | -361 [-970, +247] |
| HalfCheetah | expert | 2785 | 3384 (553) | **4747 (63)** | -- | +1364 [+680, +2047]* |
| HalfCheetah | medium-expert | 2105 | 2948 (519) | **4392 (187)** | -- | +1443 [+810, +2077]* |
| HalfCheetah | medium | 1426 | **3608 (237)** | 2698 (43) | -- | -910 [-1202, -617]* |
| HalfCheetah | medium-replay | 656 | **2505 (83)** | 707 (610) | -- | -1798 [-2552, -1044]* |
| Ant | expert | 2055 | 2055 (2) | 2053 (4) | 1.00 | -3 [-8, +2] |
| Ant | medium-expert | 1737 | 1720 (111) | 1763 (135) | 1.00 | +43 [-139, +224] |
| Ant | medium | 1419 | 1418 (5) | 1418 (5) | 1.00 | -0 [-8, +7] |
| Ant | medium-replay | 1030 | 1105 (89) | 1051 (49) | 1.00 | -54 [-164, +56] |

BC significantly higher on 4 datasets, OMIGA on 2, no significant difference on 6.
