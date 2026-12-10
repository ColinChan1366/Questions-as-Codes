# Questions as Codes: Correcting Multimodal Reasoning at Test Time

[![AAAI 2027](https://img.shields.io/badge/AAAI%202027-Accepted-00369f?style=flat-square)](https://openreview.net/forum?id=9WyoiiXwzI)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-8c1b13?style=flat-square)](https://openreview.net/forum?id=9WyoiiXwzI)
[![License: MIT](https://img.shields.io/badge/License-MIT-2d3748?style=flat-square)](LICENSE)

**Authors:** [Jianfeng Chen](https://colinchan1366.github.io/), Meimei Zhang, Shangqing Shi, Haoliang Zhang, Xiaoxuan Sun, Xander Zhang

Official repository for the **AAAI 2027** paper *"Questions as Codes: Correcting Multimodal Reasoning at Test Time"*.

---

## Overview

Scaling test-time compute in vision-language models (VLMs) via repeated sampling or tree search often plateaus because sampled reasoning paths exhibit **strongly correlated errors**, causing naive redundancy to amplify shared blind spots.

We introduce **Question-Code Verification (QCV)**, a **training-free** test-time scaling framework grounded in statistical coding theory that treats auxiliary verification questions as structured parity checks:

1. **Covariance-Whitened Question Selection** — Selects informative, mutually decorrelated auxiliary verification queries, sharply reducing error correlation (`0.74 → 0.13`).
2. **Mahalanobis Feasible-Code Projection** — Projects noisy verification responses onto the feasible code space of candidate answers to reliably correct initial reasoning errors without modifying any model parameters.

---

## Key Results

| Highlight | Result |
| :--- | :--- |
| **Generality** | Consistent gains across **16 / 16** VLM–benchmark pairs |
| **Macro Accuracy** | **+4.5 pp** improvement (reaching **78.4%**) |
| **vs. Compute-Matched MCTS** | **+2.6 pp** higher accuracy at **−33.7%** lower latency |
| **Error Correction** | Corrects **27.3%** of initial reasoning errors |
| **Error Decorrelation** | Reduces verification error correlation from **0.74 → 0.13** |

---

## Release Roadmap

- [x] Paper accepted to **AAAI 2027** ([OpenReview](https://openreview.net/forum?id=9WyoiiXwzI))
- [ ] Camera-ready paper & arXiv preprint link
- [ ] Full **QCV** inference and verification codebase
- [ ] Benchmark evaluation scripts & reproducibility configs

> **Note:** We are currently cleaning and packaging the codebase for public release. Please star or watch this repository to be notified when the full implementation is published.

---

## Planned Structure

```text
Questions-as-Codes/
├── qcv/
│   ├── selection.py      # Covariance-whitened auxiliary question selection
│   ├── projection.py     # Mahalanobis feasible-code projection
│   └── verifier.py       # End-to-end training-free QCV pipeline
├── configs/              # VLM and benchmark evaluation configs
├── scripts/              # Reproducibility and ablation scripts
├── LICENSE
└── README.md
```

---

## Citation

If you find this work helpful in your research, please consider citing:

```bibtex
@inproceedings{chen2027questions,
  title={Questions as Codes: Correcting Multimodal Reasoning at Test Time},
  author={Chen, Jianfeng and Zhang, Meimei and Shi, Shangqing and Zhang, Haoliang and Sun, Xiaoxuan and Zhang, Xander},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```

---

## Contact

For questions or collaboration inquiries, please contact **Jianfeng Chen** at `jc6175@columbia.edu` or visit [colinchan1366.github.io](https://colinchan1366.github.io/).
