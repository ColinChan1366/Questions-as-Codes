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
  <sup>1</sup>Columbia University &nbsp;&middot;&nbsp;
  <sup>2</sup>Amazon &nbsp;&middot;&nbsp;
  <sup>3</sup>Southeast University &nbsp;&middot;&nbsp;
  <sup>4</sup>University of Oklahoma<br />
  <sup>5</sup>University of Southern California &nbsp;&middot;&nbsp;
  <sup>6</sup>National University of Singapore &nbsp;&middot;&nbsp;
  <sup>7</sup>Carnegie Mellon University
</p>

<p>
  <a href="https://openreview.net/forum?id=9WyoiiXwzI"><img src="https://img.shields.io/badge/Paper-AAAI%202027-b31b1b.svg" alt="Paper"></a>
  <a href="https://questions-as-codes.github.io/"><img src="https://img.shields.io/badge/Project-Page-2563eb.svg" alt="Project Page"></a>
  <a href="https://questions-as-codes.github.io/#demo"><img src="https://img.shields.io/badge/Interactive-2D%20Lab-0d9488.svg" alt="Interactive Demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

</div>

**Question-Code Verification (QCV)** is a **training-free** test-time scaling framework for frozen vision-language models (VLMs). Instead of repeatedly sampling the same question—which preserves correlated visual errors—QCV compiles constraint-linked auxiliary questions as structured parity checks, selects complementary probes via covariance whitening, and jointly projects calibrated VLM distributions onto semantically feasible answer codes.

<p align="center">
  <img src="docs/assets/fig3.png" alt="QCV Overview" width="94%" />
</p>

## 🔥 News

- **`[Coming Soon]`** 📄 **arXiv Preprint**: The camera-ready arXiv version will be released soon.
- **`[2026.12]`** 🚀 **Code & Artifacts Released**: Full QCV offline calibration, live inference pipeline (`src/qcv/`), and all **16 SHA-256 verified calibration artifacts** (`calibration_weights/qcv/`) are now open-sourced.
- **`[2026.12]`** 🌐 **Project Page Live**: Demo video, full benchmark analysis, and the interactive 2D Mahalanobis projection lab are live at [questions-as-codes.github.io](https://questions-as-codes.github.io/).
- **`[2026.11]`** 🎉 **AAAI 2027 Acceptance**: *Questions as Codes* has been accepted to the **AAAI 2027 Main Technical Track** ([OpenReview](https://openreview.net/forum?id=9WyoiiXwzI))!

## ✨ Highlights

- **Universal Accuracy Gains Across Models & Benchmarks**: Improves default-backbone macro accuracy by **+4.5 pp** on `Qwen2.5-VL-7B` (`73.9% → 78.4%`), **+4.9 pp** on `LLaVA-OneVision-7B` (`71.4% → 76.3%`), and **+4.6 pp** on `InternVL3-8B` (`74.9% → 79.5%`), outperforming target-only decoding across all **16 / 16** backbone–dataset pairs (`+3.6 pp` to `+5.4 pp`).
- **Stronger Than Search at Lower Wall-Clock Latency**: Beats FLOP-matched MCTS by **+2.6 pp** (`78.4%` vs. `75.8%`) while cutting median latency by **−33.7%** (`1.12s` vs. `1.69s` on 1× NVIDIA A100 40GB) via single-pass visual encoding reuse and batched scoring; even surpasses unmatched nominal MCTS (`76.8%`) using **5.4× fewer FLOPs** and **10.6× lower latency**.
- **Decorrelated Evidence & Effective Test-Time Budget**: Reduces pairwise residual error correlation $`\bar{\rho}_B`$ by **5.7×** (`0.74 → 0.13`), lifting the effective budget $`B_{\mathrm{eff}}`$ from `1.50` to **`4.56`** at *B* = 5 (and scaling smoothly to $`B_{\mathrm{eff}} = 7.23`$ at *B* = 9, with post-failure evidence survival $`S_B`$ rising from `27.5% → 72.7%`).
- **Reliable, Training-Free Revision & Geometric Margin Validation**: Repairs **27.3%** of initially wrong answers while altering only **3.6%** of initially correct ones (**85.7% Error AUROC**), requiring **no verifier training** and **no test-time annotations**. Across **9,600** diagnostic examples, accuracy drops sharply across the theoretical margin boundary $`\kappa = 2\lVert W\varepsilon \rVert_2 / d_{\mathrm{tar}} = 1`$ (`94.0%` for $`\kappa \lt 0.8`$ vs. `57.0%` for $`\kappa \ge 1.2`$).

---

## 📊 Experimental Results

### Main Benchmarks (FLOP-Matched Frozen-Backbone Comparison, *B* = 5)

| Method | Backbone | CLEVR | GQA | ChartQA | AGQA-Decomp | Macro Avg. |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Target-only | `Qwen2.5-VL-7B` | 88.8 | 68.0 | 83.7 | 54.9 | 73.9 |
| Repeated target | `Qwen2.5-VL-7B` | 89.1 | 68.2 | 84.0 | 55.3 | 74.2 |
| Self-Consistency (Wang et al., 2023) | `Qwen2.5-VL-7B` | 89.6 | 68.7 | 84.5 | 56.4 | 74.8 |
| Least-to-Most (Zhou et al., 2023) | `Qwen2.5-VL-7B` | 89.9 | 69.2 | 84.7 | 56.2 | 75.0 |
| Best-of-*N* (Lin et al., 2025) | `Qwen2.5-VL-7B` | 90.1 | 69.3 | 85.0 | 57.2 | 75.4 |
| Visual Question Decomposition (Zhang et al., 2024) | `Qwen2.5-VL-7B` | 90.2 | 69.5 | 85.1 | 57.1 | 75.5 |
| Beam Search (Lin et al., 2025) | `Qwen2.5-VL-7B` | 90.4 | 69.6 | 85.2 | 57.1 | 75.6 |
| MCTS (Lin et al., 2025) | `Qwen2.5-VL-7B` | 90.6 | 69.8 | 85.5 | 57.3 | 75.8 |
| Implication Projection (Tascon-Morales et al., 2023) | `Qwen2.5-VL-7B` | 90.8 | 69.9 | 85.7 | 57.2 | 75.9 |
| Fixed related probes *(QCV control)* | `Qwen2.5-VL-7B` | 91.3 | 70.6 | 86.3 | 58.1 | 76.6 |
| Random-QCV *(QCV control)* | `Qwen2.5-VL-7B` | 91.1 | 70.4 | 86.1 | 58.7 | 76.6 |
| Reliability-QCV *(QCV control)* | `Qwen2.5-VL-7B` | 91.6 | 70.9 | 86.5 | 58.9 | 77.0 |
| Diagonal-QCV *(QCV control)* | `Qwen2.5-VL-7B` | 92.4 | 71.8 | 87.0 | 58.8 | 77.5 |
| **QCV (Ours)** | `Qwen2.5-VL-7B` | **93.5** | **72.7** | **87.6** | **59.7** | **78.4 (+4.5)** |
| Target-only | `LLaVA-OneVision-7B` | 86.9 | 65.5 | 79.9 | 53.2 | 71.4 |
| **QCV (Ours)** | `LLaVA-OneVision-7B` | **91.9** | **70.5** | **84.8** | **58.1** | **76.3 (+4.9)** |
| Target-only | `InternVL3-8B` | 89.5 | 69.4 | 84.9 | 55.8 | 74.9 |
| **QCV (Ours)** | `InternVL3-8B` | **94.3** | **73.9** | **88.5** | **61.2** | **79.5 (+4.6)** |

### Compute, Latency & Failure Geometry (`Qwen2.5-VL-7B`, *B* = 5, 1× A100 40GB)

| Method | FLOPs ($`10^{12}`$) ↓ | Latency (s) ↓ | Corr. (%) ↑ | Corrupt. (%) ↓ | $`\bar{\rho}_B`$ ↓ | $`B_{\mathrm{eff}}`$ ↑ | $`S_B`$ (%) ↑ | Error AUROC (%) ↑ | Macro Acc. (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Repeated target | – | – | 5.6 | **1.7** | 0.80 | 1.42 | 21.9 | 59.0 | 74.2 |
| Self-Consistency | 18.6 | 1.54 | 11.9 | 3.0 | 0.74 | 1.50 | 27.5 | 66.9 | 74.8 |
| Best-of-*N* | 18.7 | 1.67 | 16.8 | 3.9 | 0.71 | 1.55 | 30.2 | 69.6 | 75.4 |
| MCTS (compute-matched) | 18.8 | 1.69 | 19.1 | 4.2 | – | – | – | 70.2 | 75.8 |
| Implication Projection | – | – | 16.2 | 3.1 | 0.23 | 3.39 | 60.8 | 74.9 | 75.9 |
| Diagonal-QCV | – | – | 24.4 | 3.8 | 0.15 | 4.27 | 69.5 | 82.0 | 77.5 |
| **QCV (Ours)** | **18.9** | **1.12 (−33.7%)** | **27.3** | 3.6 | **0.13** | **4.56** | **72.7** | **85.7** | **78.4** |
| *Nominal MCTS (unmatched)* | *5.4× more* | *10.6× slower* | – | – | – | – | – | – | *76.8* |

> See the [Project Page](https://questions-as-codes.github.io/) for budget scaling phase portraits (*B* = 3 → 9), margin geometry plots, demo video, and the interactive 2D projection playground.

---

## 📐 Method Formulation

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

---

## 🚀 Quickstart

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

## 🧩 Supported Backbones

| `--backbone` | Default Model Directory | Released Calibration Datasets |
| :--- | :--- | :--- |
| `qwen25_vl_3b` | `Qwen2.5-VL-3B-Instruct` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `qwen25_vl_7b` | `Qwen2.5-VL-7B-Instruct` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `llava_ov_7b` | `LLaVA-OneVision-7B` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `internvl3_8b` | `InternVL3-8B` | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |

---

## 📖 Citation

```bibtex
@inproceedings{chen2027questions,
  title={Questions as Codes: Correcting Multimodal Reasoning at Test Time},
  author={Chen, Jianfeng and Zhang, Meimei and Shi, Shangqing and Zhang, Haoliang and Sun, Xiaoxuan and Zhang, Xander},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

## 📜 License

Released under the [MIT License](LICENSE).
