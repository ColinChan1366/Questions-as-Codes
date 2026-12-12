<a href="https://colinchan1366.github.io/Questions-as-Codes/"><img src="docs/assets/banner.svg" width="100%" alt="Questions as Codes: Correcting Multimodal Reasoning at Test Time · AAAI 2027" /></a>

<p align="center">
  <a href="https://openreview.net/forum?id=9WyoiiXwzI"><b>Paper</b></a> ·
  <a href="https://colinchan1366.github.io/Questions-as-Codes/"><b>Project page</b></a> ·
  <a href="https://colinchan1366.github.io/Questions-as-Codes/#demo">Interactive demo</a> ·
  <a href="https://colinchan1366.github.io/Questions-as-Codes/#results">Results</a> ·
  <a href="https://colinchan1366.github.io/Questions-as-Codes/#video">Video</a> ·
  <a href="#citation">BibTeX</a>
</p>

**Questions as Codes: Correcting Multimodal Reasoning at Test Time**<br>
AAAI 2027 · Main Technical Track

**Jianfeng Chen**<sup>1</sup>, Meimei Zhang<sup>2</sup>, Shangqing Shi<sup>3</sup>, Haoliang Zhang<sup>4</sup>, Xiaoxuan Sun<sup>5</sup>, Xander Zhang<sup>6,7</sup>

<sup>1</sup>Columbia University · <sup>2</sup>Amazon · <sup>3</sup>Southeast University · <sup>4</sup>University of Oklahoma · <sup>5</sup>University of Southern California · <sup>6</sup>National University of Singapore · <sup>7</sup>Carnegie Mellon University

## What if the model makes the same mistake twice?

A vision-language model can give the same wrong answer every time it sees a question. **Question-Code Verification (QCV)** asks related questions, then checks which answers can be true together. It uses a frozen model and needs no trained verifier.

<a href="https://colinchan1366.github.io/Questions-as-Codes/#demo"><img src="docs/assets/checks.svg" width="100%" alt="The model initially answers 2. Counting 5 bicycles and 2 motorcycles separately gives a difference of 3." /></a>

[Try the counting example](https://colinchan1366.github.io/Questions-as-Codes/#demo) to see when a second question helps and when it can lead to the wrong answer.

## Results

With Qwen2.5-VL-7B and a budget of five calls, QCV corrected **27.3%** of initially wrong answers and changed **3.6%** of initially right answers to wrong ones.

| Method | Macro accuracy | Median latency |
| :--- | ---: | ---: |
| Target-only | 73.9% | — |
| Self-Consistency | 74.8% | 1.54 s |
| Best-of-N | 75.4% | 1.67 s |
| Compute-matched MCTS | 75.8% | 1.69 s |
| **QCV** | **78.4%** | **1.12 s** |

Accuracy is averaged across CLEVR, GQA, ChartQA and AGQA-Decomp. Latency was measured per example on one NVIDIA A100 40 GB. Compared with compute-matched MCTS, QCV improved accuracy by **2.6 percentage points** and reduced median latency by **33.7%**.

[Compare all methods and models](https://colinchan1366.github.io/Questions-as-Codes/#results) · [Inspect the compute budget](https://colinchan1366.github.io/Questions-as-Codes/#tab-eff)

## Code

The project page and interactive example are available in [docs](docs/). The research implementation and evaluation scripts are pending release.

<details>
<summary><strong>Abstract</strong></summary>

We introduce **Question-Code Verification (QCV)**, a training-free test-time scaling framework that treats auxiliary questions as error-correcting codes for multimodal reasoning. By combining covariance-whitened question selection with Mahalanobis feasible-code projection, QCV reliably corrects initial reasoning errors across vision-language models at substantially lower latency than search-based baselines.

</details>

## Citation

```bibtex
@inproceedings{chen2027questions,
  title={Questions as Codes: Correcting Multimodal Reasoning at Test Time},
  author={Chen, Jianfeng and Zhang, Meimei and Shi, Shangqing and Zhang, Haoliang and Sun, Xiaoxuan and Zhang, Xander},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year={2027}
}
```
