# ST1 image check: size and power (dev; 1000 replicates; test size 5854 pairs)

## Size: image-ignoring runs with random label noise (full dev set)

| Noise rate | McNemar pass rate | Naive rule pass rate |
|---|---|---|
| 0.05 | 0.057 | 0.513 |
| 0.1 | 0.044 | 0.512 |
| 0.2 | 0.053 | 0.504 |
| 0.4 | 0.058 | 0.505 |

## Power: mE5 + CLIP with image logits scaled by alpha

| alpha | dev macro-F1 | gain over alpha=0 | rows changed | passes on dev | power at test size | naive rule at test size |
|---|---|---|---|---|---|---|
| 0.0 | 0.366 | +0.000 | 0.0% | no | 0.000 | 0.000 |
| 0.02 | 0.367 | +0.001 | 0.5% | no | 0.224 | 0.937 |
| 0.05 | 0.368 | +0.002 | 1.3% | yes | 0.472 | 0.981 |
| 0.1 | 0.371 | +0.005 | 2.6% | yes | 0.783 | 0.981 |
| 0.2 | 0.373 | +0.006 | 5.1% | yes | 0.738 | 0.994 |
| 0.3 | 0.379 | +0.013 | 7.8% | yes | 0.964 | 1.000 |
| 0.5 | 0.384 | +0.018 | 12.8% | yes | 0.942 | 1.000 |
| 0.75 | 0.395 | +0.029 | 19.0% | yes | 1.000 | 1.000 |
| 1.0 | 0.396 | +0.029 | 23.9% | yes | 0.999 | 1.000 |
