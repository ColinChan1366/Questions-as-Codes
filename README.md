# Query-Consistency Verification (QCV)

QCV compiles a target question into a finite constraint system, selects auxiliary queries using covariance-whitened class separation, and jointly decodes the target answer. All queries use the full image or uniformly sampled video frames with a frozen vision-language model.

This package includes offline calibration, live inference, and 16 released calibration artifacts in `calibration_weights/qcv/`. The artifacts cover CLEVR, GQA Balanced, ChartQA, and AGQA-Decomp on four backbones.

| `--backbone` | Model directory name |
|---|---|
| `qwen25_vl_3b` | `Qwen2.5-VL-3B-Instruct` |
| `qwen25_vl_7b` | `Qwen2.5-VL-7B-Instruct` |
| `llava_ov_7b` | `LLaVA-OneVision-7B` |
| `internvl3_8b` | `InternVL3-8B` |

## Verify the release

Install NumPy and Pillow in your Python environment, then run:

```bash
python3 eval_reproduce.py --verify-only
```

This checks file sizes and SHA-256 hashes against the bundled manifest, loads every calibration artifact, and checks its metadata and covariance blocks. Verification runs without model weights or benchmark data.

## Run inference

Supply the pretrained model, benchmark JSONL, and media separately. Live scoring uses PyTorch and Transformers. InternVL3 also uses TorchVision and its model-specific tokenizer dependencies. Video input requires Decord or OpenCV. Use a PyTorch build appropriate for your device.

Pass the model directory with `--model-path`, or place the model directories under `pretrained_models/` at the package root. You can change the parent directory with `QCV_PRETRAINED_ROOT`. Inference loads the bundled calibration by default. Use `--calib-path` to select another calibration file.

```bash
bash scripts/run_eval_qcv.sh \
  --backbone qwen25_vl_7b --dataset gqa --budget-B 5 \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl --media-root /path/to/gqa_images \
  --output-jsonl outputs/qcv_gqa.jsonl
```

Each JSONL row supplies `sample_id`, `split`, `question`, `answer`, and `media_path`. The default evaluation split is `test`. Paths may be absolute or relative to `--media-root`. Set `media_type` to `video` for videos and use `metadata.choices` for applicable multiple-choice questions. The command writes per-sample predictions, coverage, call counts, and FLOPs, and prints a per-row accuracy summary. To obtain a ChartQA human/augmented macro average, compute a mean for each subsplit and average the two means.

## Fit calibration parameters

Use a held-out calibration split. Label compiled auxiliary questions by their IDs (for example, `q1`, `q2`) in the row's `aux_gt` object. The target label comes from `answer` when it is absent from `aux_gt`. The default calibration split is `cal`.

```bash
bash scripts/run_train_qcv.sh \
  --backbone qwen25_vl_7b --dataset gqa \
  --model-path /path/to/Qwen2.5-VL-7B-Instruct \
  --data-jsonl /path/to/gqa.jsonl --media-root /path/to/gqa_images \
  --output outputs/qcv_gqa_calib.json
```

Use a separate `--output` path to keep the bundled calibration files available for verification. Reference parameters are in `configs/qcv.yaml`. The QCV compiler, calibration, scorer, and decoder are in `src/qcv/`.
