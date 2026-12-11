# Paired bootstrap over dev paintings (B = 5000, seed 0)

| Comparison | Difference | 95% CI | one-sided p |
|---|---|---|---|
| ST1 fusion gain: ST1 TF-IDF char 2-4 + linear SVM (+ CLIP) | -0.002 | [-0.012, +0.009] | 0.595 |
| ST1 fusion gain: ST1 fine-tuned mSigLIP | +0.011 | [-0.002, +0.020] | 0.051 |
| ST1 fusion gain: ST1 frozen LaBSE + CLIP, logistic regression | +0.004 | [-0.009, +0.015] | 0.291 |
| ST1 fusion gain: ST1 frozen LaBSE + SigLIP, logistic regression | +0.008 | [-0.006, +0.021] | 0.145 |
| ST1 fusion gain: ST1 frozen mE5-base + CLIP, logistic regression | +0.024 | [+0.013, +0.035] | 0.000 |
| ST1 fusion gain: ST1 frozen mE5-base + SigLIP, logistic regression | +0.017 | [+0.004, +0.028] | 0.003 |
| ST1 fusion gain: ST1 zero-shot Gemma 3 12B | +0.021 | [+0.008, +0.032] | 0.000 |
| ST1 fusion gain: ST1 zero-shot Qwen2.5-VL-7B | +0.049 | [+0.028, +0.065] | 0.000 |
| ST1 gain(mE5+CLIP) - gain(LaBSE+CLIP) | +0.020 | [+0.009, +0.033] | 0.000 |
| ST2 log loss: Copy the source vs Predict 0.5 | +0.053 | [-0.070, +0.170] | 0.789 |
| ST2 log loss: Target prior vs Predict 0.5 | -0.119 | [-0.173, -0.063] | 0.000 |
| ST2 log loss: ST2 source/prior blend (official baseline) vs Target prior | -0.086 | [-0.133, -0.048] | 0.000 |
| ST2 log loss: ST2 per-pair calibration vs ST2 source/prior blend (official baseline) | -0.006 | [-0.019, +0.004] | 0.123 |
| ST2 log loss: ST2 multi-source vs ST2 source/prior blend (official baseline) | -0.066 | [-0.089, -0.046] | 0.000 |
| ST2 log loss: ST2 multi-source vs ST2 per-pair calibration | -0.060 | [-0.077, -0.043] | 0.000 |
| ST2 log loss: ST2 multi-source + CLIP image vs ST2 multi-source | -0.015 | [-0.033, -0.002] | 0.013 |
| ST2 log loss: ST2 multi-source + persona Qwen2.5-VL-7B vs ST2 multi-source | -0.002 | [-0.011, +0.003] | 0.184 |
| ST2 log loss: ST2 multi-source + CLIP image + persona Qwen2.5-VL-7B vs ST2 multi-source + CLIP image | +0.001 | [-0.008, +0.008] | 0.514 |
| ST2 log loss: ST2 multi-source + persona Gemma 3 12B vs ST2 multi-source | -0.005 | [-0.012, +0.002] | 0.088 |
| ST2 log loss: ST2 multi-source + CLIP image + persona Gemma 3 12B vs ST2 multi-source + CLIP image | +0.000 | [-0.006, +0.007] | 0.582 |
| ST3 contrast: ST3 CLIP ViT-B/32, shared weights vs ST3 language prior | +0.006 | [-0.004, +0.016] | 0.116 |
| ST3 contrast: ST3 SigLIP B/16, shared weights vs ST3 language prior | +0.005 | [-0.005, +0.016] | 0.156 |
| ST3 contrast: ST3 DINOv2-B, shared weights vs ST3 language prior | +0.006 | [-0.004, +0.016] | 0.121 |
| ST3 contrast: ST3 CLIP ViT-B/32, language-specific vs ST3 CLIP ViT-B/32, shared weights | +0.078 | [+0.036, +0.121] | 0.000 |
| ST3 contrast: ST3 SigLIP B/16, language-specific vs ST3 SigLIP B/16, shared weights | +0.079 | [+0.032, +0.128] | 0.001 |
| ST3 contrast: ST3 DINOv2-B, language-specific vs ST3 DINOv2-B, shared weights | +0.062 | [+0.001, +0.122] | 0.024 |
| ST3 contrast: ST3 SigLIP B/16, language-specific vs ST3 CLIP ViT-B/32, language-specific | +0.000 | [-0.027, +0.027] | 0.499 |
| ST3 contrast: ST3 CLIP ViT-B/32, language-specific vs ST3 DINOv2-B, language-specific | +0.016 | [-0.025, +0.059] | 0.224 |
| ST3 contrast: ST3 style + genre metadata, language-specific vs ST3 language prior | +0.062 | [+0.002, +0.120] | 0.021 |
| ST3 contrast: ST3 CLIP ViT-B/32, language-specific vs ST3 style + genre metadata, language-specific | +0.022 | [-0.024, +0.068] | 0.175 |
| ST3 contrast: ST3 nearest training paintings (CLIP) vs ST3 language prior | +0.029 | [-0.031, +0.090] | 0.172 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (shared) vs ST3 language prior | +0.017 | [-0.005, +0.038] | 0.064 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (by language) vs ST3 language prior | +0.022 | [-0.014, +0.060] | 0.116 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (contrast) vs ST3 language prior | +0.017 | [-0.002, +0.035] | 0.035 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (shared) vs ST3 language prior | -0.021 | [-0.056, +0.011] | 0.894 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (by language) vs ST3 language prior | -0.011 | [-0.053, +0.029] | 0.693 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (contrast) vs ST3 language prior | +0.006 | [-0.001, +0.014] | 0.047 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (shared) vs ST3 CLIP ViT-B/32, language-specific | -0.067 | [-0.113, -0.021] | 0.999 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (by language) vs ST3 CLIP ViT-B/32, language-specific | -0.062 | [-0.111, -0.014] | 0.995 |
| ST3 contrast: ST3 prior + persona Qwen2.5-VL-7B (contrast) vs ST3 CLIP ViT-B/32, language-specific | -0.067 | [-0.112, -0.023] | 0.999 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (shared) vs ST3 CLIP ViT-B/32, language-specific | -0.106 | [-0.159, -0.053] | 1.000 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (by language) vs ST3 CLIP ViT-B/32, language-specific | -0.096 | [-0.153, -0.038] | 0.999 |
| ST3 contrast: ST3 prior + persona Gemma 3 12B (contrast) vs ST3 CLIP ViT-B/32, language-specific | -0.078 | [-0.120, -0.037] | 1.000 |
| ST3 log loss: ST3 CLIP ViT-B/32, shared weights vs ST3 language prior | -0.101 | [-0.157, -0.043] | 0.000 |
| ST3 log loss: ST3 CLIP ViT-B/32, language-specific vs ST3 CLIP ViT-B/32, shared weights | -0.016 | [-0.024, -0.008] | 0.000 |
| ST3 log loss: ST3 prior + persona Qwen2.5-VL-7B (shared) vs ST3 language prior | -0.083 | [-0.133, -0.037] | 0.000 |
| ST3 log loss: ST3 prior + persona Qwen2.5-VL-7B (by language) vs ST3 language prior | -0.083 | [-0.135, -0.033] | 0.001 |
| ST3 log loss: ST3 prior + persona Qwen2.5-VL-7B (contrast) vs ST3 language prior | -0.084 | [-0.134, -0.037] | 0.000 |
| ST3 log loss: ST3 prior + persona Gemma 3 12B (shared) vs ST3 language prior | -0.053 | [-0.093, -0.014] | 0.002 |
| ST3 log loss: ST3 prior + persona Gemma 3 12B (by language) vs ST3 language prior | -0.053 | [-0.093, -0.013] | 0.003 |
| ST3 log loss: ST3 prior + persona Gemma 3 12B (contrast) vs ST3 language prior | -0.064 | [-0.111, -0.017] | 0.004 |

| System | Estimate | 95% CI |
|---|---|---|
| ST2 Predict 0.5 | 1.000 | [1.000, 1.000] |
| ST2 Copy the source | 1.053 | [0.930, 1.170] |
| ST2 Target prior | 0.881 | [0.827, 0.937] |
| ST2 ST2 multi-source + persona Gemma 3 12B | 0.725 | [0.649, 0.790] |
| ST2 ST2 source/prior blend (official baseline) | 0.795 | [0.728, 0.857] |
| ST2 ST2 multi-source + CLIP image + persona Gemma 3 12B | 0.715 | [0.635, 0.781] |
| ST2 ST2 multi-source + CLIP image | 0.715 | [0.633, 0.780] |
| ST2 ST2 multi-source | 0.730 | [0.653, 0.796] |
| ST2 ST2 multi-source + persona Qwen2.5-VL-7B | 0.728 | [0.651, 0.791] |
| ST2 ST2 multi-source + CLIP image + persona Qwen2.5-VL-7B | 0.716 | [0.634, 0.779] |
| ST2 ST2 per-pair calibration | 0.790 | [0.718, 0.853] |
| ST3 ST3 DINOv2-B, shared weights (contrast) | 0.370 | [0.303, 0.432] |
| ST3 ST3 CLIP ViT-B/32, shared weights (contrast) | 0.370 | [0.303, 0.432] |
| ST3 ST3 language prior (contrast) | 0.364 | [0.300, 0.424] |
| ST3 ST3 prior + persona Gemma 3 12B (contrast) (contrast) | 0.371 | [0.305, 0.431] |
| ST3 ST3 prior + persona Gemma 3 12B (shared) (contrast) | 0.343 | [0.277, 0.407] |
| ST3 ST3 prior + persona Qwen2.5-VL-7B (shared) (contrast) | 0.381 | [0.315, 0.445] |
| ST3 ST3 nearest training paintings (CLIP) (contrast) | 0.393 | [0.326, 0.458] |
| ST3 ST3 prior + persona Qwen2.5-VL-7B (contrast) (contrast) | 0.381 | [0.315, 0.443] |
| ST3 ST3 DINOv2-B, language-specific (contrast) | 0.432 | [0.369, 0.494] |
| ST3 ST3 CLIP ViT-B/32, language-specific (contrast) | 0.449 | [0.384, 0.509] |
| ST3 ST3 SigLIP B/16, language-specific (contrast) | 0.449 | [0.386, 0.509] |
| ST3 ST3 style + genre metadata, language-specific (contrast) | 0.426 | [0.358, 0.488] |
| ST3 ST3 prior + persona Gemma 3 12B (by language) (contrast) | 0.353 | [0.284, 0.419] |
| ST3 ST3 prior + persona Qwen2.5-VL-7B (by language) (contrast) | 0.387 | [0.319, 0.451] |
| ST3 ST3 SigLIP B/16, shared weights (contrast) | 0.370 | [0.302, 0.431] |
