#!/usr/bin/env python3
"""Live Online Inference & Evaluation for QCV Baseline."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from qcv.calibration import CalibrationArtifact, softmax_1d
from qcv.compiler import compile_chartqa_numeric_dynamic, compile_question, enumerate_feasible
from qcv.data_types import AuxQuestion, Observation
from qcv.evaluator import is_correct
from qcv.media_utils import (
    BACKBONE_MODEL_PATHS,
    QCV_CALIBRATION_DIR,
    load_jsonl_samples,
    load_media_for_sample,
)
from qcv.qcv import build_codebook_matrix, decode_joint, select_qcv


def run_qcv_inference(
    backbone: str,
    dataset: str,
    data_jsonl: str,
    media_root: str,
    calib_path: str,
    output_jsonl: str,
    model_path: str = "",
    split: str = "test",
    budget_B: int = 5,
    device_id: int = 0,
    max_samples: int = 0,
) -> Dict[str, Any]:
    from qcv.scoring import FrozenVLMScorer
    samples = load_jsonl_samples(data_jsonl, split_filter=split)
    if max_samples > 0:
        samples = samples[:max_samples]
    calib = CalibrationArtifact.load(calib_path)
    resolved_model = model_path or BACKBONE_MODEL_PATHS[backbone]
    scorer = FrozenVLMScorer(backbone, resolved_model, device_id=device_id)
    mroot = Path(media_root)

    out_p = Path(output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    n_correct = 0
    total_flops = 0.0

    with open(out_p, "w", encoding="utf-8") as fout:
        for row in samples:
            t0 = time.perf_counter()
            scorer.clear_sample_cache()
            choices = row.get("metadata", {}).get("choices")
            spec = compile_question(row["sample_id"], dataset, row["question"], choices=choices)
            media, is_video = load_media_for_sample(row, mroot)
            dyn_gen_flops = 0.0
            if dataset == "chartqa" and spec.compile_ok and spec.task_family in ("chart_numeric", "chart_percent"):
                dcands, dyn_gen_flops, _ = scorer.generate_numeric_candidates([media], row["question"], dataset="chartqa", num_beams=4)
                spec = compile_chartqa_numeric_dynamic(row["sample_id"], row["question"], dcands, family_name=spec.task_family)
            codebook = enumerate_feasible(spec, max_codebook_size=512) if spec.compile_ok else None

            images = list(media) if is_video else [media]

            def score_full(question: AuxQuestion) -> Observation:
                logprobs, flops, latency_ms = scorer.score_candidates(
                    images, question.question, question.domain, dataset=dataset, is_video=is_video
                )
                signature = (question.role, "full", question.domain_sig)
                tau = calib.get_temperature(signature)
                probs = softmax_1d(np.asarray(logprobs, dtype=np.float64), 1.0 if tau is None else tau)
                return Observation(
                    action_id=f"{question.qid}@full",
                    qid=question.qid,
                    role=question.role,
                    view_type="full",
                    domain=question.domain,
                    raw_logprobs=tuple(float(x) for x in logprobs),
                    calibrated_probs=tuple(float(x) for x in probs),
                    flops=float(flops),
                    latency_ms=float(latency_ms),
                )

            q0 = spec.questions[0]
            obs0 = score_full(q0)
            init_pred = q0.domain[int(np.argmax(obs0.calibrated_probs))]
            final_pred = init_pred
            obs_list: List[Observation] = [obs0]
            covered = False

            if spec.compile_ok and codebook is not None and codebook.num_hypotheses > 0:
                sel_qids, ok, _, _ = select_qcv(spec, codebook, calib, budget_B=budget_B)
                if ok and len(sel_qids) > 1:
                    q_by_id = {q.qid: q for q in spec.questions}
                    for qid in sel_qids[1:]:
                        obs_list.append(score_full(q_by_id[qid]))
                    sig = tuple((q_by_id[qid].role, "full", q_by_id[qid].domain_sig) for qid in sel_qids)
                    blk = calib.get_block(sig)
                    if blk is not None and blk.whitener is not None:
                        q_domains = {q.qid: q.domain for q in spec.questions}
                        C_mat = build_codebook_matrix(codebook, sel_qids, q_domains)
                        z_vec = np.concatenate([np.asarray(o.calibrated_probs, dtype=np.float64) for o in obs_list], axis=0)
                        final_pred, _, _, _ = decode_joint(
                            z_vec, C_mat, codebook.target_indices, codebook.target_domain, blk.whitener
                        )
                        covered = True

            flops_s = float(dyn_gen_flops) + float(sum(o.flops for o in obs_list))
            ok_ans = bool(is_correct(final_pred, row["answer"], dataset))
            n_correct += int(ok_ans)
            total_flops += flops_s
            fout.write(json.dumps({
                "sample_id": row["sample_id"],
                "dataset": dataset,
                "method": "qcv",
                "initial_pred": init_pred,
                "final_pred": final_pred,
                "answer": row["answer"],
                "correct": ok_ans,
                "covered": covered,
                "num_calls": len(obs_list),
                "flops_total": flops_s,
                "latency_ms": (time.perf_counter() - t0) * 1000.0,
            }) + "\n")

    n = max(1, len(samples))
    summary = {
        "method": "qcv",
        "backbone": backbone,
        "dataset": dataset,
        "n_samples": len(samples),
        "accuracy_pct": round(100.0 * n_correct / n, 2),
        "mean_tflops": round((total_flops / n) / 1e12, 3),
        "output_jsonl": str(out_p),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run QCV baseline live online inference.")
    ap.add_argument("--backbone", required=True, choices=sorted(BACKBONE_MODEL_PATHS.keys()))
    ap.add_argument("--dataset", required=True, choices=["clevr", "gqa", "chartqa", "agqa_decomp"])
    ap.add_argument("--data-jsonl", required=True)
    ap.add_argument("--media-root", required=True)
    ap.add_argument("--calib-path", default="")
    ap.add_argument("--model-path", default="")
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget-B", type=int, default=5)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--output-jsonl", required=True)
    args = ap.parse_args()
    calib = args.calib_path or str(QCV_CALIBRATION_DIR / f"{args.backbone}__{args.dataset}__qcv_calib.json")
    run_qcv_inference(
        backbone=args.backbone,
        dataset=args.dataset,
        data_jsonl=args.data_jsonl,
        media_root=args.media_root,
        calib_path=calib,
        output_jsonl=args.output_jsonl,
        model_path=args.model_path,
        split=args.split,
        budget_B=args.budget_B,
        device_id=args.device_id,
        max_samples=args.max_samples,
    )


if __name__ == "__main__":
    main()
