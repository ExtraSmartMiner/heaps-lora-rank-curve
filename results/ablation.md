# Placement ablation: where the LoRA adapters go, at about the same parameter count

Same learning rate (tuned on query + value at r = 8, validation only), seed, data, epochs and preprocessing; only the layers that get adapters change. Test evaluated once per run.

| Placement | Layers with LoRA | Rank | LR | Trainable params | Best epoch | Val acc (%) | Test acc (%) | Peak GPU mem (GB) | s/step | Git commit | Log file |
|---|---|---|---|---|---|---|---|---|---|---|---|
| query + value | q_proj, v_proj | 32 | 0.003 | 1,256,548 | 18 | 69.49 | 68.80 | 2.14 | 0.094 | `1a3bc06` | `runs/final/lora_r32_lr0.003.json` |
| all linear layers | q_proj, k_proj, v_proj, o_proj, fc1, fc2 | 8 | 0.003 | 1,404,004 | 18 | 70.00 | 71.35 | 2.99 | 0.130 | `166aae2` | `runs/ablation/lora_all_r8_lr0.003.json` |

**Gap (all linear r = 8 minus query + value r = 32):** +0.51 points on validation, +2.55 points on test. The all-linear run has +147,456 trainable params (+11.7%).
For comparison, query + value at r = 64 has 2,436,196 trainable params (1.7x the all-linear run) and scores 68.44% on test.
Gap to full fine-tuning (74.71% test): query + value r = 32 -5.91, all linear r = 8 -3.36 points.

**Noise:** single seed (0). One accuracy number has about +/-0.8 points of sampling error (sqrt(p(1-p)/n), n = 3,333). A difference of two numbers adds both: sqrt(se1^2 + se2^2) = +/-1.1 points on test (+/-1.1 on validation). That treats the two runs as independent; both are scored on the same images, so the real error of the difference is probably a bit smaller. It does not cover seed-to-seed variation, which a single seed cannot measure.
Test gap +2.55 = 2.3x its standard error; validation gap +0.51 = 0.5x its standard error.
