#!/usr/bin/env python3
"""Offline Calibration (Training Stage) for QCV Baseline.

Scores full-image semantic constraint queries on a held-out calibration split using a
frozen VLM backbone, then fits per-signature temperature scaling and Ledoit-Wolf
shrinkage residual covariance blocks in float64.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qcv.calibration import OrderedSig, SigItem, fit_calibration_from_records
from qcv.compiler import compile_chartqa_numeric_dynamic, compile_question
from qcv.media_utils import (
    BACKBONE_MODEL_PATHS,
    QCV_CALIBRATION_DIR,
    load_jsonl_samples,
    load_media_for_sample,
)


def collect_and_fit_qcv(
    backbone: str,
    dataset: str,
    data_jsonl: str,
    media_root: str,
    output_path: str,
    model_path: str = "",
    split: str = "cal",
    device_id: int = 0,
    max_samples: int = 0,
) -> Path:
    from qcv.scoring import FrozenVLMScorer
    samples = load_jsonl_samples(data_jsonl, split_filter=split)
    if max_samples > 0:
        samples = samples[:max_samples]
    resolved_model = model_path or BACKBONE_MODEL_PATHS[backbone]
    scorer = FrozenVLMScorer(backbone, resolved_model, device_id=device_id)
    mroot = Path(media_root)

    records: List[Dict[str, Any]] = []
    single_sigs = set()
    family_full_sigs: Dict[str, set] = defaultdict(set)
    obs_full_cnt: Dict[str, Counter] = defaultdict(Counter)

    for row in samples:
        scorer.clear_sample_cache()
        choices = row.get("metadata", {}).get("choices")
        spec = compile_question(row["sample_id"], dataset, row["question"], choices=choices)
        media, is_video = load_media_for_sample(row, mroot)
        if dataset == "chartqa" and spec.compile_ok and spec.task_family in ("chart_numeric", "chart_percent"):
            dyn_cands, _, _ = scorer.generate_numeric_candidates([media], row["question"], dataset="chartqa", num_beams=4)
            spec = compile_chartqa_numeric_dynamic(row["sample_id"], row["question"], dyn_cands, family_name=spec.task_family)
        if not spec.compile_ok:
            continue

        images = list(media) if is_video else [media]
        aux_gt = row.get("aux_gt", {})
        items: Dict[SigItem, Dict[str, Any]] = {}

        seen_qids = set()
        for question in spec.questions:
            if question.qid in seen_qids:
                continue
            seen_qids.add(question.qid)
            gt_ans = aux_gt.get(question.qid, row["answer"] if question.qid == spec.target_qid else None)
            if gt_ans is None or gt_ans not in question.domain:
                continue
            logprobs, _, _ = scorer.score_candidates(
                images, question.question, question.domain, dataset=dataset, is_video=is_video
            )
            sig_item: SigItem = (question.role, "full", question.domain_sig)
            items[sig_item] = {
                "logprobs": [float(x) for x in logprobs],
                "gt_idx": question.domain.index(gt_ans),
            }
            single_sigs.add((sig_item,))
            family_full_sigs[spec.task_family].add(sig_item)

        if items:
            records.append({"sample_id": row["sample_id"], "task_family": spec.task_family, "items": items})
            ks = tuple(sorted(items.keys()))
            if len(ks) >= 2:
                obs_full_cnt[spec.task_family][ks] += 1

    cand_sigs: List[OrderedSig] = list(single_sigs)
    for fam, sset in family_full_sigs.items():
        s_ord = tuple(sorted(sset))
        if len(s_ord) >= 2:
            cand_sigs.append(s_ord)
        targets = [s for s in s_ord if s[0].endswith("_target")]
        others = [s for s in s_ord if s not in targets]
        for t in targets:
            for o in others:
                cand_sigs.append((t, o))
        for sig_t, freq in obs_full_cnt[fam].most_common(12):
            if freq >= 10:
                cand_sigs.append(sig_t)

    art = fit_calibration_from_records(
        records=records,
        candidate_signatures=cand_sigs,
        dataset=dataset,
        backbone=backbone,
        version="v1_locked",
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sha = art.save(str(out_p))
    print(json.dumps({
        "method": "qcv",
        "backbone": backbone,
        "dataset": dataset,
        "output": str(out_p),
        "n_temperatures": len(art.temperatures),
        "n_blocks": len(art.blocks),
        "sha256": sha,
    }, indent=2))
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit offline full-view calibration weights for QCV baseline.")
    ap.add_argument("--backbone", required=True, choices=sorted(BACKBONE_MODEL_PATHS.keys()))
    ap.add_argument("--dataset", required=True, choices=["clevr", "gqa", "chartqa", "agqa_decomp"])
    ap.add_argument("--data-jsonl", required=True, help="Path to benchmark JSONL with calibration split.")
    ap.add_argument("--media-root", required=True, help="Directory containing benchmark images or videos.")
    ap.add_argument("--model-path", default="", help="Override frozen VLM path (defaults to the configured pretrained-model directory).")
    ap.add_argument("--split", default="cal")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--output", default="", help="Output calibration JSON path.")
    args = ap.parse_args()
    out = args.output or str(QCV_CALIBRATION_DIR / f"{args.backbone}__{args.dataset}__qcv_calib.json")
    collect_and_fit_qcv(
        backbone=args.backbone,
        dataset=args.dataset,
        data_jsonl=args.data_jsonl,
        media_root=args.media_root,
        output_path=out,
        model_path=args.model_path,
        split=args.split,
        device_id=args.device_id,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
