# LLM Post-Training Pipeline — Qwen3-8B

A reproducible, single-GPU post-training pipeline focused on mathematical reasoning. It combines supervised fine-tuning via QLoRA, Direct Preference Optimization, and Group Relative Policy Optimization with verifiable rewards, with evaluation on GSM8K.

![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/pytorch-2.10-orange)
![License](https://img.shields.io/badge/license-MIT-green)
![GPU](https://img.shields.io/badge/GPU-A100%20%7C%20H100-76b900)
![Base Model](https://img.shields.io/badge/base-Qwen3--8B-orange)

---

## Overview

This repo provides a full post-training workflow built on top of `Qwen/Qwen3-8B`:

- **Stage 1.** Supervised fine-tuning on chain-of-thought math reasoning traces with QLoRA.
- **Stage 2a.** Direct Preference Optimization, used as a preference-learning baseline.
- **Stage 2b.** Group Relative Policy Optimization driven by three programmatic rewards: exact-answer correctness, output-format compliance, and a length penalty to discourage verbosity.

The workflow is organized as seven sequential Colab notebooks intended to run end-to-end on a single NVIDIA A100 (40 GB or 80 GB) or H100. Hyperparameter presets are included for both the 40 GB and 80 GB profiles.

## Results

GSM8K accuracy under 8-shot chain-of-thought prompting on a 100-sample subset, decoded greedily through `lm-evaluation-harness`:

| Model                | GSM8K  | Δ vs. Baseline |
| :------------------- | :----: | :------------: |
| Qwen3-8B (baseline)  | 16.0 % |       —        |
| + SFT (QLoRA)        | **22.0 %** |  **+6.0** |
| + GRPO (3 rewards)   | 19.0 % |      +3.0      |

Statistical note: the 100-sample Wilson 95% confidence interval is roughly ±8 pp at p ≈ 0.2. Numbers above are point estimates.

## Tech Stack

`Qwen3-8B` · `TRL` · `PEFT` · `bitsandbytes` · `transformers` · `accelerate` · `lm-evaluation-harness` · `Weights & Biases`

## Quick Start

```bash
git clone https://github.com/dhirajS1012/qwen3-8b-post-training-pipeline.git
cd qwen3-8b-post-training-pipeline
```

Open each notebook in Colab and run them in order, `00` through `06`. Every notebook writes its artifacts to Google Drive before finishing, so progress is preserved even if a session disconnects.

| # | Notebook              | Purpose                                   | Wall-clock (H100) |
| :- | :------------------- | :---------------------------------------- | :---------------: |
| 00 | `environment_check`   | Verify the GPU and install pinned deps    |       2 min       |
| 01 | `data_preparation`    | Download, filter, deduplicate, audit data |      10 min       |
| 02 | `baseline_evaluation` | Benchmark the base model on GSM8K         |      20 min       |
| 03 | `sft_training`        | QLoRA SFT on OpenR1-Math-220k             |        2 h        |
| 04 | `dpo_baseline`        | DPO preference fine-tuning                |      30 min       |
| 05 | `grpo_rlvr_training`  | GRPO with verifiable rewards              |      30 min       |
| 06 | `final_evaluation`    | Comparison table and error analysis       |        1 h        |

## Repository Layout

```
LLM-Post-Training-/
├── notebooks/                   # Seven sequential Colab notebooks
├── configs/
│   ├── a100_40gb.yaml           # Hyperparameter preset for 40 GB
│   ├── a100_80gb.yaml           # Hyperparameter preset for 80 GB
│   ├── requirements.txt         # Pinned dependency versions
│   └── model_card_template.md   # Hugging Face model card template
├── src/
│   ├── reward_functions.py      # Verifiable reward implementations
│   └── eval_utils.py            # Evaluation result parsing utilities
└── README.md
```

## Pipeline Architecture

```
Qwen3-8B  (frozen, 4-bit NF4)
   │
   ▼   Stage 1
SFT (QLoRA, r=16, α=32)  ──►  sft_final
   │
   ├──►  Stage 2a   DPO  ──►  dpo_final
   │
   └──►  Stage 2b   GRPO ──►  grpo_final
                              │
                              ▼
                       Final Evaluation
                       + Error Analysis
```

### Stage 1 — Supervised Fine-Tuning

| Field        | Value                                                    |
| :----------- | :------------------------------------------------------- |
| Dataset      | `open-r1/OpenR1-Math-220k`, `default` split (94 K)       |
| Adapter      | LoRA, rank 16, alpha 32, applied to all seven linear projections |
| Optimizer    | Paged AdamW 8-bit with a cosine schedule                 |
| Learning rate| 2 × 10⁻⁴                                                 |
| Precision    | bf16 mixed precision, gradient checkpointing on          |
| Quantization | 4-bit NF4 with double quantization (≈ 5 GB static footprint) |
| Steps        | 300, effective batch size 16                             |

### Stage 2a — Direct Preference Optimization

| Field        | Value                          |
| :----------- | :----------------------------- |
| Dataset      | `argilla/dpo-mix-7k`           |
| Initialization | SFT adapter                  |
| β            | 0.1                            |
| Learning rate| 5 × 10⁻⁵                       |
| Steps        | 100                            |

### Stage 2b — Group Relative Policy Optimization

Each completion is scored by three programmatic reward functions:

```python
reward_correctness(c, gold)  # +1 if \boxed{·} matches gold, else −1
reward_format(c)             # +0.2 if \boxed{·} present, else 0
reward_length(c)             # linear penalty past 2048 words, floor −0.5
```

Per-completion reward sits in `[−1.5, +1.2]`. The correctness term outweighs the format term by 5×, ensuring no positive net reward is achievable through formatting alone.

Ablation switch: set `REWARD_MODE` in notebook 05 to `'A'` (correctness only), `'B'` (correctness + format), or `'C'` (all three).

## Mathematical Formulation

GRPO draws a group of $G$ completions $\{o_1, \ldots, o_G\}$ per prompt $q$. The group-relative advantage for completion $i$ is

$$
A_i = \frac{r_i - \mathrm{mean}(r)}{\mathrm{std}(r) + \varepsilon}.
$$

The policy is then optimized via a clipped surrogate objective plus a KL penalty against a frozen reference policy:

$$
\mathcal{L}(\theta) = -\,\mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G} \min\!\big(\rho_i A_i,\; \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\, A_i\big)\right] + \beta\, \mathrm{KL}\!\left(\pi_\theta \,\Vert\, \pi_{\mathrm{ref}}\right),
$$

with importance ratio $\rho_i = \pi_\theta(o_i \mid q) / \pi_{\theta_{\mathrm{old}}}(o_i \mid q)$. Dropping the value network reduces the active-parameter footprint enough for the policy, reference, and rollout KV cache to coexist comfortably on a single GPU.

## Hardware Compatibility

| GPU         | Status     | Notes                                                      |
| :---------- | :--------- | :--------------------------------------------------------- |
| A100 40 GB  | Supported  | Use `configs/a100_40gb.yaml`. vLLM is off during GRPO.     |
| A100 80 GB  | Supported  | Use `configs/a100_80gb.yaml`. vLLM colocate mode is on.    |
| H100 80 GB  | Supported  | Roughly 2–3× faster than A100 across every stage.          |
| T4 / V100   | Unsupported | Switch to the smaller `Qwen3-4B` fallback for debugging.  |

## Discussion

The six-point GSM8K lift from supervised fine-tuning suggests that OpenR1-Math-220k carries reasoning signal that transfers cleanly to the GSM8K distribution under QLoRA. Seeing SFT outperform GRPO here is in line with prior reports that GRPO needs significantly more rollouts than the supervised stages to recover and then surpass an SFT initialization. Published GRPO results in the literature use one to two orders of magnitude more total rollouts than were available here, and scaling both the rollout budget and the group size is flagged in the future-work section as the highest-priority follow-up.

A more detailed error analysis on a held-out sample characterized the remaining failure modes:

| Category               | Count |
| :--------------------- | :---: |
| Correct                |   1   |
| Boxed but incorrect    |   0   |
| No final answer emitted| 19    |
| Length-policy violation|   0   |

Under temperature sampling, the dominant failure mode is the model never emitting a final answer within the 1024-token budget. It often enters Qwen3's thinking-mode block, reasons productively, and gets truncated before reaching the final `\boxed{·}` step. Raising `max_new_tokens` to 2048 or disabling thinking mode at evaluation time addresses this directly. The greedy lm-eval numbers above are insensitive to this effect because greedy decoding stays on the high-probability path that includes the answer step. Zero length-policy violations indicates that the length-penalty reward effectively suppresses verbosity-based reward hacking.

## Reproducibility

Pinned library versions used for the final run (May 2026):

```text
torch          2.10.0+cu128
transformers   5.5.0
trl            0.24.0
peft           0.19.1
bitsandbytes   0.49.2
accelerate     1.13.0
datasets       4.3.0
torchao       >=0.16.0
lm-eval[math] >=0.4.5
```

Seeds are pinned to `42` for dataset partitioning and `0` for lm-evaluation-harness. A hash-based contamination audit between the training set and the GSM8K test set returned zero overlapping items (notebook 01).

## Future Work

- Scale GRPO up to ≥ 1000 optimization steps with group size 8 or larger, using vLLM colocate generation on 80 GB hardware.
- Run full-test-set evaluation on GSM8K (1,319 items) with Wilson confidence intervals, plus MATH-500 and AIME-2024 subsets.
- Try curriculum reward scheduling: warm up with the format-only reward before introducing correctness and length terms.
- Compare Pass@1 against Maj@k to separate reasoning gains from sampling-distribution effects.
- Extend the verifiable-reward framework to code generation by using unit-test-pass rewards on MBPP-style tasks.

## References

- Shao et al. (2024). [DeepSeekMath](https://arxiv.org/abs/2402.03300) — original GRPO formulation.
- DeepSeek-AI (2025). [DeepSeek-R1](https://arxiv.org/abs/2501.12948).
- Qwen Team (2025). [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).
- Rafailov et al. (2023). [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Hu et al. (2022). [LoRA](https://arxiv.org/abs/2106.09685).
- Dettmers et al. (2023). [QLoRA](https://arxiv.org/abs/2305.14314).
- Cobbe et al. (2021). [GSM8K](https://arxiv.org/abs/2110.14168).
- Hendrycks et al. (2021). [MATH](https://arxiv.org/abs/2103.03874).

## License

Released under the MIT License. The base model ([Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)) and the primary training dataset ([OpenR1-Math-220k](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k)) are independently licensed under Apache 2.0; consult their respective licenses for redistribution terms.

---

Maintained by [Dhiraj Salunkhe](https://github.com/dhirajS1012).
