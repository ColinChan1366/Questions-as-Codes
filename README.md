<div align="center">

# Questions as Codes: Correcting Multimodal Reasoning at Test Time

<p><strong>AAAI 2027 (Main Technical Track)</strong></p>

<p>
  <a href="https://openreview.net/profile?id=~Jianfeng_Chen1">Jianfeng Chen</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=Xsgmdf0AAAAJ&hl=en">Meimei Zhang</a><sup>2</sup>,
  <a href="https://scholar.google.com/citations?user=F5DCiFsAAAAJ&hl=en">Shangqing Shi</a><sup>3</sup>,
  <a href="https://scholar.google.com/citations?user=TzSLvYYAAAAJ&hl=en">Haoliang Zhang</a><sup>4</sup>,
  <a href="https://scholar.google.com/citations?user=l8Fc-VwAAAAJ&hl=en">Xiaoxuan Sun</a><sup>5</sup>,
  <a href="https://scholar.google.com/citations?user=dV05n_gAAAAJ&hl=en">Xander Zhang</a><sup>6,7</sup>
</p>

<p>
  <sup>1</sup>Columbia &nbsp;&middot;&nbsp;
  <sup>2</sup>Amazon &nbsp;&middot;&nbsp;
  <sup>3</sup>Southeast Univ. &nbsp;&middot;&nbsp;
  <sup>4</sup>Univ. of Oklahoma &nbsp;&middot;&nbsp;
  <sup>5</sup>USC &nbsp;&middot;&nbsp;
  <sup>6</sup>NUS &nbsp;&middot;&nbsp;
  <sup>7</sup>CMU
</p>

<p>
  <a href="https://openreview.net/forum?id=9WyoiiXwzI"><img src="https://img.shields.io/badge/Paper-AAAI%202027-b31b1b.svg" alt="Paper"></a>
  <a href="https://colinchan1366.github.io/Questions-as-Codes/"><img src="https://img.shields.io/badge/Project-Page-2563eb.svg" alt="Project Page"></a>
  <a href="https://colinchan1366.github.io/Questions-as-Codes/#demo"><img src="https://img.shields.io/badge/Interactive-2D%20Lab-0d9488.svg" alt="Interactive Demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

</div>

**Question-Code Verification (QCV)** is a **training-free** test-time scaling framework for frozen vision-language models (VLMs). Instead of repeatedly sampling the same question—which preserves correlated visual errors—QCV compiles constraint-linked auxiliary questions as structured parity checks, selects complementary probes via covariance whitening, and jointly projects calibrated VLM distributions onto semantically feasible answer codes.

<p align="center">
  <img src="docs/assets/fig3.png" alt="QCV Overview" width="94%" />
</p>

## Highlights

- **16 / 16 pairs improve** across 4 benchmarks (CLEVR, GQA, ChartQA, AGQA-Decomp) and 4 frozen VLM backbones: **+4.5 pp** on `Qwen2.5-VL-7B`, **+4.9 pp** on `LLaVA-OneVision-7B`, and **+4.6 pp** on `InternVL3-8B`.
- **Faster & stronger than search**: beats FLOP-matched MCTS by **+2.6 pp** (`78.4%` vs. `75.8%`) with **−33.7% median latency** (`1.12s` vs. `1.69s` on A100 40GB) via single-pass visual caching.
- **Decorrelated, reliable revision**: cuts error correlation from `0.74 → 0.13` (`B_eff: 1.50 → 4.56` at *B* = 5), correcting **27.3%** of initially wrong answers while changing only **3.6%** of correct ones (**85.7% Error AUROC**).

| Method (*B* = 5, FLOP-matched) | Backbone | CLEVR | GQA | ChartQA | AGQA-Decomp | Macro Avg. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Target-only | `Qwen2.5-VL-7B` | 88.8 | 68.0 | 83.7 | 54.9 | 73.9 |
| Self-Consistency | `Qwen2.5-VL-7B` | 89.6 | 68.7 | 84.5 | 56.4 | 74.8 |
| MCTS (compute-matched) | `Qwen2.5-VL-7B` | 90.6 | 69.8 | 85.5 | 57.3 | 75.8 |
| **QCV (Ours)** | `Qwen2.5-VL-7B` | **93.5** | **72.7** | **87.6** | **59.7** | **78.4 (+4.5)** |
| Target-only → **QCV (Ours)** | `LLaVA-OneVision-7B` | 86.9 → **91.9** | 65.5 → **70.5** | 79.9 → **84.8** | 53.2 → **58.1** | 71.4 → **76.3 (+4.9)** |
| Target-only → **QCV (Ours)** | `InternVL3-8B` | 89.5 → **94.3** | 69.4 → **73.9** | 84.9 → **88.5** | 55.8 → **61.2** | 74.9 → **79.5 (+4.6)** |

> See the [Project Page](https://colinchan1366.github.io/Questions-as-Codes/) for full baseline tables, latency Pareto plots, failure-geometry analyses, and the interactive 2D projection playground.

<details>
<summary><strong>Method Formulation (Core Equations)</strong></summary>

**1. Feasible Codebook** — compiled deterministically from $`q_0`$ alone (no image or test annotations):

```math
\mathcal{C}_{\bar{Q}} = \left\{\, c_{\bar{Q}}(\mathbf{a}) : \mathbf{a} \in \prod_{q_k \in \bar{Q}} \mathcal{Y}_{\tau_k},\; g_r(\mathbf{a}) = 1 \;\forall r \,\right\}, \qquad \mathcal{C}_{\bar{Q}}(y) = \{ c \in \mathcal{C}_{\bar{Q}} : a_0 = y \}.
```

**2. Role-Calibrated Scoring** — reusing a single cached visual forward pass:

```math
\ell_k(a) = \frac{1}{L(a)} \sum_{t=1}^{L(a)} \log p_\theta(a_t \mid I, q_k, a_{\lt t}), \qquad p_k[a] = \frac{\exp(\ell_k(a)/T_{\tau_k})}{\sum_{b \in \mathcal{Y}_{\tau_k}} \exp(\ell_k(b)/T_{\tau_k})}.
```

**3. Covariance-Whitened Selection** — via `float64` Ledoit–Wolf shrinkage $`W_{\bar{Q}} = \tilde{\Sigma}_{\bar{Q}}^{-1/2}`$:

```math
d_{\mathrm{tar}}(\bar{Q}) = \min_{y \neq y'} \min_{\substack{c \in \mathcal{C}_{\bar{Q}}(y) \\ c' \in \mathcal{C}_{\bar{Q}}(y')}} \big\lVert W_{\bar{Q}}(c - c') \big\rVert_2, \qquad Q^\star = \arg\max_{\substack{Q \subseteq \mathcal{P}(u) \\ |Q| = B-1}} d_{\mathrm{tar}}\big(\{q_0\} \cup Q\big).
```

**4. Mahalanobis Projection Decoding** — exact recovery whenever $`\kappa = 2\lVert W_{\bar{Q}}\varepsilon \rVert_2 / d_{\mathrm{tar}}(\bar{Q}) \lt 1`$:

```math
\hat{y}_0 = \arg\min_{y \in \mathcal{Y}_{\tau_0}} \min_{c \in \mathcal{C}_{\bar{Q}}(y)} \big\lVert W_{\bar{Q}}(z_{\bar{Q}} - c) \big\rVert_2^2.
```

</details>

---

## Quickstart

### 1. Verify the Released Calibration Artifacts (CPU-only)

This repo ships **16 SHA-256 verified calibration artifacts** (`calibration_weights/qcv/`) covering 4 backbones × 4 benchmarks. Verify them without downloading models or datasets:

```bash
pip install numpy pillow
python3 eval_reproduce.py --verify-only
```

### 2. Run QCV Inference

Install PyTorch (CUDA or Ascend NPU, runs frozen models in `bfloat16`) and `transformers` (plus `torchvision` for InternVL3, and `decord` or `opencv-python` for video):

```bash
bash scripts/run_eval_qcv.sh \
  --backbone qwen25_vl_7b --dataset gqa --budget-B 5 \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl --media-root /path/to/gqa_images \
  --output-jsonl outputs/qcv_gqa.jsonl
```

- **Model path**: pass `--model-path`, or place weights under `pretrained_models/` (configurable via `QCV_PRETRAINED_ROOT`).
- **Calibration weights**: loads the bundled `calibration_weights/qcv/<backbone>__<dataset>__qcv_calib.json` by default (override with `--calib-path`).

<details>
<summary><strong>Input JSONL Format & Notes</strong></summary>

```json
{"sample_id": "gqa_0001", "split": "test", "question": "Is the umbrella to the left of the bench?", "answer": "yes", "media_path": "images/2345678.jpg", "media_type": "image", "metadata": {"choices": ["yes", "no"]}}
```

- Default split is `--split test`. `media_path` may be absolute or relative to `--media-root`.
- Set `"media_type": "video"` for videos (`agqa_decomp`, uniformly samples 32 frames).
- For **ChartQA**, average the `human` and `augmented` subsplit accuracies separately to obtain the macro average.

</details>

### 3. Fit Calibration Parameters (Optional)

Refit per-role temperatures and residual covariance blocks on a held-out calibration split (default `--split cal`, with auxiliary ground-truth labels in each row's `aux_gt` dict):

```bash
bash scripts/run_train_qcv.sh \
  --backbone qwen25_vl_7b --dataset gqa \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl --media-root /path/to/gqa_images \
  --output outputs/qcv_gqa_calib.json
```

> Use a custom `--output` path to keep `calibration_weights/qcv/` intact. Reference hyperparameters live in `configs/qcv.yaml`; core implementation is in `src/qcv/`.

---

## Supported Backbones

| `--backbone` | Default Model Directory | Released Calibration Datasets |
| :--- | :--- | :--- |
| `qwen25_vl_3b` | `Qwen2.5-VL-3B-Instruct` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `qwen25_vl_7b` | `Qwen2.5-VL-7B-Instruct` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `llava_ov_7b` | `LLaVA-OneVision-7B` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `internvl3_8b` | `InternVL3-8B` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |

---

## Citation

```bibtex
@inproceedings{chen2027questions,
  title={Questions as Codes: Correcting Multimodal Reasoning at Test Time},
  author={Chen, Jianfeng and Zhang, Meimei and Shi, Shangqing and Zhang, Haoliang and Sun, Xiaoxuan and Zhang, Xander},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

## License

Released under the [MIT License](LICENSE).
