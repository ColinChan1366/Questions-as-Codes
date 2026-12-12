#!/usr/bin/env python3
"""Verify the released QCV calibration artifacts or run QCV evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from infer_qcv import run_qcv_inference
from qcv.calibration import CalibrationArtifact
from qcv.media_utils import BACKBONE_MODEL_PATHS, QCV_CALIBRATION_DIR

DATASETS = ("clevr", "gqa", "chartqa", "agqa_decomp")


def verify_checkpoint_artifacts(directory: Path) -> dict:
    """Check every released file against the manifest and load its calibration."""
    expected_pairs = {(backbone, dataset) for backbone in BACKBONE_MODEL_PATHS for dataset in DATASETS}
    manifest = json.loads((directory / "calibration_config.json").read_text(encoding="utf-8"))
    entries = manifest["artifacts"]
    entries_by_pair = {(entry["backbone"], entry["dataset"]): entry for entry in entries}
    if set(entries_by_pair) != expected_pairs or len(entries) != len(expected_pairs):
        raise ValueError("The QCV manifest must contain one artifact for each supported backbone and dataset.")

    files = []
    total_bytes = 0
    for backbone, dataset in sorted(expected_pairs):
        entry = entries_by_pair[(backbone, dataset)]
        name = f"{backbone}__{dataset}__qcv_calib.json"
        if entry["file"] != name:
            raise ValueError(f"Unexpected filename for {backbone}/{dataset}: {entry['file']}")
        path = directory / name
        contents = path.read_bytes()
        if len(contents) != entry["bytes"] or hashlib.sha256(contents).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum or file size mismatch: {path}")
        artifact = CalibrationArtifact.load(str(path))
        if (
            artifact.backbone != backbone
            or artifact.dataset != dataset
            or len(artifact.temperatures) != entry["n_temperatures"]
            or len(artifact.blocks) != entry["n_blocks"]
            or not any(block.valid and block.whitener is not None for block in artifact.blocks.values())
        ):
            raise ValueError(f"Calibration metadata or covariance blocks failed validation: {path}")
        files.append(name)
        total_bytes += len(contents)

    return {
        "qcv_checkpoint_path": str(directory),
        "qcv_file_count": len(files),
        "total_bytes": total_bytes,
        "has_loadable_weights": True,
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", "--verify_only", action="store_true",
                        help="Verify all shipped calibration files without loading a vision-language model.")
    parser.add_argument("--method", choices=("qcv",), default="qcv")
    parser.add_argument("--qcv-checkpoint-path", "--qcv_checkpoint_path", type=Path, default=QCV_CALIBRATION_DIR)
    parser.add_argument("--backbone", choices=sorted(BACKBONE_MODEL_PATHS), default="qwen25_vl_7b")
    parser.add_argument("--dataset", choices=DATASETS, default="gqa")
    parser.add_argument("--data-jsonl", "--data_jsonl")
    parser.add_argument("--media-root", "--media_root")
    parser.add_argument("--output-jsonl", "--output_jsonl")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--split", default="test")
    parser.add_argument("--budget-B", type=int, default=5)
    parser.add_argument("--device-id", "--device_id", type=int, default=0)
    parser.add_argument("--max-samples", "--max_samples", type=int, default=0)
    args = parser.parse_args()

    if args.verify_only:
        try:
            info = verify_checkpoint_artifacts(args.qcv_checkpoint_path)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.exit(1, f"QCV calibration verification failed: {exc}\n")
        print(json.dumps(info, indent=2))
        return

    if not args.data_jsonl or not args.media_root or not args.output_jsonl:
        parser.error("Evaluation requires --data-jsonl, --media-root and --output-jsonl.")
    name = f"{args.backbone}__{args.dataset}__qcv_calib.json"
    run_qcv_inference(
        backbone=args.backbone,
        dataset=args.dataset,
        data_jsonl=args.data_jsonl,
        media_root=args.media_root,
        calib_path=str(args.qcv_checkpoint_path / name),
        output_jsonl=args.output_jsonl,
        model_path=args.model_path,
        split=args.split,
        budget_B=args.budget_B,
        device_id=args.device_id,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
