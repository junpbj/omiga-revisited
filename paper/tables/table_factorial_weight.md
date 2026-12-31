# Table 6: latent NLL and action MSE, without and with OMIGA's advantage weights

| Task | Dataset | Latent NLL | Latent NLL, weighted | Action MSE | Action MSE, weighted |
|---|---|---|---|---|---|
| Hopper | E | 438 (373) | 696 (1019) | 3524 (110) | 3447 (242) |
| Hopper | M-E | 170 (71) | 104 (24) | 3308 (568) | 2253 (1711) |
| Hopper | M | 505 (10) | 1117 (299) | 824 (54) | 1563 (64) |
| Hopper | M-R | 178 (31) | 539 (267) | 413 (94) | 1788 (393) |
| HalfCheetah | E | 2660 (131) | 2901 (444) | 4747 (63) | 4729 (125) |
| HalfCheetah | M-E | 2261 (384) | 2426 (402) | 4392 (187) | 4664 (169) |
| HalfCheetah | M | 2269 (146) | 2577 (57) | 2698 (43) | 2834 (67) |
| HalfCheetah | M-R | 2229 (91) | 2415 (152) | 707 (610) | 3435 (96) |
| Ant | E | 2053 (6) | 2055 (6) | 2053 (4) | 2056 (5) |
| Ant | M-E | 1631 (70) | 1751 (111) | 1763 (135) | 1931 (64) |
| Ant | M | 1420 (5) | 1424 (2) | 1418 (5) | 1418 (8) |
| Ant | M-R | 1015 (48) | 1067 (60) | 1051 (49) | 1002 (24) |

# Table 12: weighted action MSE - weighted latent NLL, paired over matched seeds

| Task | Dataset | Seeds | Action MSE - latent NLL |
|---|---|---|---|
| Hopper | E | 5 | +2751 [+1422, +4080]* |
| Hopper | M-E | 5 | +2148 [+41, +4256]* |
| Hopper | M | 5 | +446 [+146, +746]* |
| Hopper | M-R | 5 | +1249 [+718, +1780]* |
| HalfCheetah | E | 5 | +1828 [+1168, +2489]* |
| HalfCheetah | M-E | 5 | +2239 [+1752, +2726]* |
| HalfCheetah | M | 5 | +257 [+207, +308]* |
| HalfCheetah | M-R | 5 | +1020 [+854, +1186]* |
| Ant | E | 5 | +1 [-7, +8] |
| Ant | M-E | 5 | +180 [+106, +255]* |
| Ant | M | 5 | -6 [-17, +5] |
| Ant | M-R | 2 | -65 |
