# Cross-language divergence vs. language distance (train+val, >= 30 shared paintings)

21 languages, 210 pairs, median 376 shared paintings per pair.
Sampling noise is 59% of the raw mean squared difference; painting-specific divergence is 69% of the noise-corrected total.
Painting-specific divergence: same region 0.0218 (23 pairs), different region 0.0261.

| Distance | Divergence | Spearman | Mantel p (one-sided) |
|---|---|---|---|
| geographic | total | +0.049 | 0.2712 |
| geographic | offset | -0.052 | 0.7284 |
| geographic | specific | +0.097 | 0.1404 |
| genetic | total | +0.190 | 0.0061 |
| genetic | offset | -0.011 | 0.5363 |
| genetic | specific | +0.235 | 0.0010 |
| syntactic | total | +0.087 | 0.1218 |
| syntactic | offset | +0.013 | 0.3790 |
| syntactic | specific | +0.129 | 0.0461 |
| phonological | total | +0.179 | 0.0735 |
| phonological | offset | +0.295 | 0.0032 |
| phonological | specific | +0.039 | 0.3620 |
| inventory | total | +0.091 | 0.2520 |
| inventory | offset | +0.130 | 0.1338 |
| inventory | specific | +0.063 | 0.3291 |
| different region | total | +0.083 | 0.1661 |
| different region | offset | +0.108 | 0.0923 |
| different region | specific | +0.061 | 0.2427 |

Least divergent (painting-specific):
- Setswana–Turkish: -0.0180 (offset 0.0014, 100 paintings)
- Burmese–Setswana: -0.0109 (offset 0.0000, 33 paintings)
- Igbo–Setswana: -0.0034 (offset 0.0010, 275 paintings)
- Burmese–Turkish: -0.0024 (offset 0.0000, 103 paintings)
- Burmese–IsiZulu: -0.0022 (offset 0.0016, 111 paintings)
- Igbo–IsiZulu: -0.0022 (offset 0.0129, 675 paintings)
- Arabic–Setswana: -0.0011 (offset 0.0096, 162 paintings)
- Tagalog–Thai: 0.0010 (offset 0.0002, 121 paintings)

Most divergent (painting-specific):
- Hindi–Kyrgyz: 0.0792 (offset 0.0554, 399 paintings)
- Kyrgyz–Setswana: 0.0814 (offset 0.0372, 182 paintings)
- Kyrgyz–Tamil: 0.0843 (offset 0.0322, 281 paintings)
- Kyrgyz–Yoruba: 0.0856 (offset 0.0172, 471 paintings)
- Indonesian–Kyrgyz: 0.0861 (offset 0.0172, 93 paintings)
- Kyrgyz–Swahili: 0.0875 (offset 0.0147, 511 paintings)
- Arabic–Kyrgyz: 0.0904 (offset 0.0829, 258 paintings)
- Kyrgyz–Tagalog: 0.0912 (offset 0.0162, 304 paintings)
