<div align="center">

# Questions as Codes: Correcting Multimodal Reasoning at Test Time

<p>
  <strong>Accepted to the 41st Annual AAAI Conference on Artificial Intelligence (AAAI 2027, Main Technical Track)</strong>
</p>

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
  <sup>4</sup>University of Oklahoma &nbsp;&middot;&nbsp;
  <sup>5</sup>University of Southern California &nbsp;&middot;&nbsp;
  <sup>6</sup>National University of Singapore &nbsp;&middot;&nbsp;
  <sup>7</sup>Carnegie Mellon University
</p>

<p>
  <a href="https://openreview.net/forum?id=9WyoiiXwzI"><img src="https://img.shields.io/badge/AAAI%202027-Main%20Track-b31b1b.svg" alt="AAAI 2027"></a>
  <a href="https://openreview.net/forum?id=9WyoiiXwzI"><img src="https://img.shields.io/badge/Paper-OpenReview-8c1b13.svg" alt="OpenReview"></a>
  <a href="https://colinchan1366.github.io/Questions-as-Codes/"><img src="https://img.shields.io/badge/Project-Page-2563eb.svg" alt="Project Page"></a>
  <a href="https://colinchan1366.github.io/Questions-as-Codes/#demo"><img src="https://img.shields.io/badge/Interactive-2D%20Projection%20Lab-0d9488.svg" alt="Interactive Lab"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License"></a>
</p>

</div>

> **TL;DR.** Scaling test-time compute by repeatedly asking the same question (e.g., Self-Consistency, Best-of-*N*, MCTS) preserves correlated perceptual errors in vision-language models (VLMs). **Question-Code Verification (QCV)** reframes test-time verification as coding-theoretic decoding: it deterministically compiles relation-linked auxiliary questions as structured parity checks, selects complementary probes in a covariance-whitened geometry, and jointly projects calibrated distributions from a **frozen** VLM onto semantically feasible answer codes—with **no verifier training** and **no test-time annotations**.

<p align="center">
  <img src="docs/assets/fig3.png" alt="QCV System Architecture" width="96%" />
  <br />
  <em><strong>Overview of Question-Code Verification (QCV).</strong> Starting purely from the target question <i>q</i><sub>0</sub>, a deterministic typed compiler constructs constraint-linked auxiliary checks and a feasible codebook. Offline calibration supplies role-aligned temperatures and Ledoit&ndash;Wolf shrinkage residual covariance blocks; at test time, QCV caches the single visual forward pass, scores the selected complementary probes with a frozen VLM, and performs Mahalanobis projection onto feasible codewords.</em>
</p>

---

## Key Highlights

- **Universal Accuracy Gains Across Models & Benchmarks**: Improves default-backbone macro accuracy by **+4.5 pp** on `Qwen2.5-VL-7B` (`73.9% → 78.4%`), **+4.9 pp** on `LLaVA-OneVision-7B` (`71.4% → 76.3%`), and **+4.6 pp** on `InternVL3-8B` (`74.9% → 79.5%`), outperforming target-only decoding on **16 / 16** backbone–dataset pairs.
- **Higher Accuracy at Lower Wall-Clock Latency**: Outperforms FLOP-matched MCTS by **+2.6 pp** (`78.4%` vs. `75.8%`) while reducing median latency by **−33.7%** (`1.12s` vs. `1.69s` on 1× A100 40GB), and even surpasses unmatched nominal MCTS (`76.8%`) using **5.4× fewer FLOPs** and **10.6× lower latency**.
- **Decorrelated Evidence & Effective Budget**: Reduces pairwise residual error correlation $`\bar{\rho}_B`$ by **5.7×** (`0.74 → 0.13`), increasing the effective test-time budget $`B_{\mathrm{eff}}`$ from `1.50` to **`4.56`** under a nominal budget of $`B=5`$.
- **Reliable Revision Without Verifier Training**: Corrects **27.3%** of initially wrong answers while altering only **3.6%** of initially correct ones (**85.7% Error AUROC**), using strictly frozen VLMs and `float64` offline calibration artifacts.

---

## Method Formulation

Given a visual input $`I`$ (a full image or 32 uniformly sampled video frames), a target question $`q_0`$, and a fixed call budget $`B`$, QCV operates in four stages:

1. **Typed Compilation & Feasible Codebook.** A deterministic, frozen task grammar maps $`q_0`$—without accessing the image, scene graphs, or test annotations—to an auxiliary query pool $`\mathcal{P}(u)`$ with canonical roles $`\tau_k`$, finite answer alphabets $`\mathcal{Y}_{\tau_k}`$, and executable Boolean constraints $`\{g_r\}`$. The feasible codebook and its target-answer partition are:

   ```math
   \mathcal{C}_{\bar{Q}} = \left\{\, c_{\bar{Q}}(\mathbf{a}) : \mathbf{a} \in \prod_{q_k \in \bar{Q}} \mathcal{Y}_{\tau_k},\; g_r(\mathbf{a}) = 1 \;\forall r \,\right\}, \qquad \mathcal{C}_{\bar{Q}}(y) = \{ c \in \mathcal{C}_{\bar{Q}} : a_0 = y \}.
   ```

2. **Role-Aligned Temperature-Calibrated Scoring.** The visual encoding of $`I`$ is computed once and reused across all $`B`$ queries. For each query $`q_k`$ and candidate answer $`a \in \mathcal{Y}_{\tau_k}`$, the frozen VLM scores length-normalized token log-probabilities (excluding prompt, padding, and special/EOS tokens) and applies a role-calibrated temperature $`T_{\tau_k}`$:

   ```math
   \ell_k(a) = \frac{1}{L(a)} \sum_{t=1}^{L(a)} \log p_\theta(a_t \mid I, q_k, a_{<t}), \qquad p_k[a] = \frac{\exp(\ell_k(a)/T_{\tau_k})}{\sum_{b \in \mathcal{Y}_{\tau_k}} \exp(\ell_k(b)/T_{\tau_k})}.
   ```

3. **Covariance-Whitened Question Selection.** On a held-out calibration split, QCV estimates ordered-signature residual covariance blocks $`S_{\bar{Q}}`$ in `float64` with Ledoit–Wolf shrinkage $`\tilde{\Sigma}_{\bar{Q}} = (1-\alpha_{\bar{Q}})S_{\bar{Q}} + \alpha_{\bar{Q}}\mu_{\bar{Q}}I`$ and whitening matrix $`W_{\bar{Q}} = \tilde{\Sigma}_{\bar{Q}}^{-1/2}`$. QCV greedily selects $`B-1`$ auxiliary queries to maximize the minimum whitened inter-class separation:

   ```math
   d_{\mathrm{tar}}(\bar{Q}) = \min_{y \neq y'} \min_{\substack{c \in \mathcal{C}_{\bar{Q}}(y) \\ c' \in \mathcal{C}_{\bar{Q}}(y')}} \big\lVert W_{\bar{Q}}(c - c') \big\rVert_2, \qquad Q^\star = \arg\max_{\substack{Q \subseteq \mathcal{P}(u) \\ |Q| = B-1}} d_{\mathrm{tar}}\big(\{q_0\} \cup Q\big).
   ```

4. **Mahalanobis Feasible-Code Projection & Recovery Condition.** Concatenating calibrated observation vectors into $`z_{\bar{Q}}`$, QCV jointly decodes the target answer by minimizing whitened projection energy:

   ```math
   \hat{y}_0 = \arg\min_{y \in \mathcal{Y}_{\tau_0}} \min_{c \in \mathcal{C}_{\bar{Q}}(y)} \big\lVert W_{\bar{Q}}(z_{\bar{Q}} - c) \big\rVert_2^2.
   ```

   Whenever the normalized whitened noise ratio satisfies $`\kappa = 2\lVert W_{\bar{Q}}\varepsilon \rVert_2 / d_{\mathrm{tar}}(\bar{Q}) < 1`$, exact recovery ($`\hat{y}_0 = y^\star`$) is guaranteed.

---

## Experimental Results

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
| *QCV Controls:* Fixed / Random / Reliability / Diagonal | `Qwen2.5-VL-7B` | 91.3 / 91.1 / 91.6 / 92.4 | 70.6 / 70.4 / 70.9 / 71.8 | 86.3 / 86.1 / 86.5 / 87.0 | 58.1 / 58.7 / 58.9 / 58.8 | 76.6 / 76.6 / 77.0 / 77.5 |
| **QCV (Ours)** | `Qwen2.5-VL-7B` | **93.5** | **72.7** | **87.6** | **59.7** | **78.4 (+4.5)** |
| Target-only | `LLaVA-OneVision-7B` | 86.9 | 65.5 | 79.9 | 53.2 | 71.4 |
| **QCV (Ours)** | `LLaVA-OneVision-7B` | **91.9** | **70.5** | **84.8** | **58.1** | **76.3 (+4.9)** |
| Target-only | `InternVL3-8B` | 89.5 | 69.4 | 84.9 | 55.8 | 74.9 |
| **QCV (Ours)** | `InternVL3-8B` | **94.3** | **73.9** | **88.5** | **61.2** | **79.5 (+4.6)** |

### Efficiency & Failure Geometry (`Qwen2.5-VL-7B`, *B* = 5, 1× A100 40GB)

| Method | FLOPs ($`10^{12}`$) ↓ | Latency (s) ↓ | Corr. (%) ↑ | Corrupt. (%) ↓ | $`\bar{\rho}_B`$ ↓ | $`B_{\mathrm{eff}}`$ ↑ | Error AUROC (%) ↑ | Macro Acc. (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Self-Consistency | 18.6 | 1.54 | 11.9 | 3.0 | 0.74 | 1.50 | 66.9 | 74.8 |
| Best-of-*N* | 18.7 | 1.67 | 16.8 | 3.9 | 0.71 | 1.55 | 69.6 | 75.4 |
| MCTS (compute-matched) | 18.8 | 1.69 | 19.1 | 4.2 | – | – | 70.2 | 75.8 |
| Diagonal-QCV | – | – | 24.4 | 3.8 | 0.15 | 4.27 | 82.0 | 77.5 |
| **QCV (Ours)** | **18.9** | **1.12 (−33.7%)** | **27.3** | **3.6** | **0.13** | **4.56** | **85.7** | **78.4** |

<details>
<summary><strong>Additional Paper Figures (Evidence Quality, Failure Geometry, Margin & Budget Scaling)</strong></summary>

<p align="center">
  <img src="docs/assets/fig1.png" alt="Figure 1: Evidence quality and 16/16 accuracy gains" width="62%" />
  <br />
  <em><strong>Figure 1.</strong> Matched-FLOP evidence quality radar (<i>B</i> = 5) and accuracy gains across all 16 backbone&ndash;dataset pairs.</em>
</p>

<p align="center">
  <img src="docs/assets/fig2.png" alt="Figure 2: Failure geometry by dataset across budgets" width="85%" />
  <br />
  <em><strong>Figure 2.</strong> Failure geometry across datasets and budgets: QCV moves from high-correlation repeated sampling to low-correlation, high-survival complementary probes.</em>
</p>

<p align="center">
  <img src="docs/assets/fig4.png" alt="Figure 4: Target separation and empirical correction geometry" width="85%" />
  <br />
  <em><strong>Figure 4.</strong> Empirical validation of the whitened margin boundary &kappa; = 2&#8214;<i>W</i>&varepsilon;&#8214;<sub>2</sub> / <i>d</i><sub>tar</sub> = 1 across 9,600 diagnostic examples.</em>
</p>

<p align="center">
  <img src="docs/assets/fig5.png" alt="Figure 5: Failure-geometry phase portraits across test-time budgets" width="85%" />
  <br />
  <em><strong>Figure 5.</strong> Phase portraits across test-time budgets (<i>B</i> = 3 &rarr; 9): effective budget <i>B</i><sub>eff</sub> scales from 2.66 &rarr; 7.23 and error correction rises from 22.8% &rarr; 32.5%.</em>
</p>

</details>

---

## Released Calibration Artifacts & Supported Backbones

This repository releases **16 SHA-256 verified offline calibration artifacts** under `calibration_weights/qcv/`, covering all combinations of **4 frozen VLM backbones** × **4 benchmarks** (`clevr`, `gqa`, `chartqa`, `agqa_decomp`), along with the manifest `calibration_weights/qcv/calibration_config.json`.

| `--backbone` | Default Model Directory Name | Modality | Released Benchmarks |
| :--- | :--- | :---: | :--- |
| `qwen25_vl_3b` | `Qwen2.5-VL-3B-Instruct` | Image & Video | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `qwen25_vl_7b` | `Qwen2.5-VL-7B-Instruct` | Image & Video | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `llava_ov_7b` | `LLaVA-OneVision-7B` | Image & Video | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |
| `internvl3_8b` | `InternVL3-8B` | Image & Video | `clevr`, `gqa`, `chartqa`, `agqa_decomp` |

---

## Quickstart & Reproducibility

### 1. Environment Setup

- **Artifact Verification Only** (CPU-only, no model weights or benchmark data required):
  ```bash
  pip install numpy pillow
  ```
- **Live VLM Scoring & Calibration**:
  Install a device-appropriate build of `torch` (supports CUDA and Ascend NPU via `torch_npu`; runs in `bfloat16` with zero quantization and zero parameter updates), plus:
  ```bash
  pip install numpy pillow transformers pyyaml
  ```
  - `InternVL3-8B` additionally requires `torchvision` and its model-specific tokenizer dependencies.
  - Video benchmarks (`agqa_decomp`) require `decord` (preferred) or `opencv-python` for uniform 32-frame sampling.

### 2. Verify Released Calibration Artifacts

Validate file sizes, SHA-256 checksums, temperature counts, and `float64` positive-definite whitening blocks for all 16 released calibration artifacts:

```bash
python3 eval_reproduce.py --verify-only
# Equivalently:
bash scripts/run_eval.sh --verify-only
```

### 3. Live Inference & Evaluation

Place pretrained model directories under `pretrained_models/` at the repository root (or override the root via `QCV_PRETRAINED_ROOT`), or pass `--model-path` directly. By default, inference automatically loads the matching artifact from `calibration_weights/qcv/` (override with `--calib-path` or `QCV_CALIBRATION_DIR`).

```bash
bash scripts/run_eval_qcv.sh \
  --backbone qwen25_vl_7b \
  --dataset gqa \
  --budget-B 5 \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl \
  --media-root /path/to/gqa_images \
  --output-jsonl outputs/qcv_gqa.jsonl
```

<details>
<summary><strong>Input JSONL Schema & Evaluation Notes</strong></summary>

Each line in `--data-jsonl` is a JSON object:

```json
{
  "sample_id": "gqa_0001",
  "split": "test",
  "question": "Is the umbrella to the left of the bench?",
  "answer": "yes",
  "media_path": "images/2345678.jpg",
  "media_type": "image",
  "metadata": {
    "choices": ["yes", "no"]
  }
}
```

- `media_path` may be absolute or relative to `--media-root`.
- Set `"media_type": "video"` for video datasets (`agqa_decomp`); the loader uniformly samples 32 RGB frames.
- Provide `metadata.choices` for multiple-choice questions where applicable.
- The default evaluation split is `--split test`. Output JSONL records per-sample `initial_pred`, `final_pred`, `correct`, `covered`, `num_calls`, `flops_total`, and `latency_ms`, and prints a JSON accuracy/TFLOPs summary.
- For **ChartQA**, compute the `human` and `augmented` subsplit means separately and average the two means to obtain the standard macro average.

</details>

### 4. Fit Offline Calibration Parameters

To refit role-aligned temperatures and Ledoit–Wolf shrinkage residual covariance blocks on a held-out calibration split (default `--split cal`), provide auxiliary ground-truth labels keyed by compiled question IDs (e.g., `"q1"`, `"q2"`) inside each row's `aux_gt` dictionary (the target label defaults to `answer` if omitted from `aux_gt`):

```bash
bash scripts/run_train_qcv.sh \
  --backbone qwen25_vl_7b \
  --dataset gqa \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl \
  --media-root /path/to/gqa_images \
  --output outputs/qcv_gqa_calib.json
```

> Write custom calibration outputs to a separate `--output` path so the bundled artifacts in `calibration_weights/qcv/` remain intact for manifest verification. Reference calibration hyperparameters (`budget_B: 5`, `tau_bounds: [0.1, 6.0]`, `shrinkage_alpha_min: 0.05`, `precision: float64`) are defined in `configs/qcv.yaml`.

---

## Repository Structure

```text
Questions-as-Codes/
├── calibration_weights/qcv/   # 16 released float64 calibration artifacts + SHA-256 manifest
├── configs/
│   └── qcv.yaml               # Reference QCV budget and offline calibration configuration
├── docs/                      # Project page, interactive 2D projection lab, demo video & paper figures
├── scripts/
│   ├── run_eval.sh            # Wrapper for eval_reproduce.py (artifact verification & evaluation)
│   ├── run_eval_qcv.sh        # Wrapper for infer_qcv.py (live online QCV inference)
│   ├── run_train.sh           # Wrapper for train_qcv.py
│   └── run_train_qcv.sh       # Wrapper for train_qcv.py (offline calibration fitting)
├── src/qcv/
│   ├── compiler.py            # Deterministic typed grammar compiler & feasible codebook enumerator
│   ├── calibration.py         # Per-signature NLL temperature scaling & Ledoit–Wolf shrinkage covariance
│   ├── qcv.py                 # Greedy max-min whitened separation selector & Mahalanobis joint decoder
│   ├── scoring.py             # Unified frozen VLM log-probability scorer & analytical FLOPs accounting
│   ├── evaluator.py           # Answer normalization & stratified paired bootstrap evaluation
│   ├── media_utils.py         # JSONL loader, full-image and uniform 32-frame video loader
│   └── data_types.py          # Immutable inference/calibration data structures
├── eval_reproduce.py          # Checksum/metadata verifier and evaluation entrypoint
├── infer_qcv.py               # Live online QCV inference script
├── train_qcv.py               # Offline calibration fitting script
└── LICENSE                    # MIT License
```

---

## Citation

If you find **Questions as Codes (QCV)** useful in your research, please consider citing our AAAI 2027 paper:

```bibtex
@inproceedings{chen2027questions,
  title={Questions as Codes: Correcting Multimodal Reasoning at Test Time},
  author={Chen, Jianfeng and Zhang, Meimei and Shi, Shangqing and Zhang, Haoliang and Sun, Xiaoxuan and Zhang, Xander},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

## License

This project is released under the [MIT License](LICENSE).
