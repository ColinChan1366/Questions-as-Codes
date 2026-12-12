"""Independent evaluator & 10,000-resample media-grouped stratified paired bootstrap (Section 4.10).
Strictly separated from inference; holds ground-truth answers and computes all Section 3 tables.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def normalize_answer(ans: Any) -> str:
    s = str(ans).strip().lower()
    s = re.sub(r"[\.\!\?,;:]+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    if s == "true":
        return "yes"
    if s == "false":
        return "no"
    return s


def parse_float(s: str) -> Optional[float]:
    t = str(s).strip().replace(",", "")
    if t.endswith("%"):
        t = t[:-1].strip()
    try:
        v = float(t)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def is_correct(pred: Any, gt: Any, dataset: str) -> bool:
    """Section 3.1 & 4.5 scoring protocol."""
    p_norm = normalize_answer(pred)
    g_norm = normalize_answer(gt)
    if dataset == "chartqa":
        gv = parse_float(g_norm)
        if gv is not None:
            pv = parse_float(p_norm)
            if pv is None:
                return False
            if abs(gv) == 0.0:
                return abs(pv) == 0.0
            return abs(pv - gv) / abs(gv) <= 0.05
    return p_norm == g_norm


def compute_auroc(labels_err: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (positive class = initial prediction is wrong)."""
    y = np.asarray(labels_err, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i
        while j + 1 < n and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = float(np.sum(ranks[y == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def stratified_paired_bootstrap(
    records_by_method: Dict[str, Dict[str, Dict[str, Any]]],
    gt_by_id: Dict[str, Dict[str, Any]],
    datasets: Sequence[str],
    n_boot: int = 10000,
    seed: int = 20261209,
    comparisons: Sequence[Tuple[str, str]] = (),
) -> Dict[str, Any]:
    """Section 4.10 media-grouped stratified paired bootstrap (10,000 resamples)."""
    strata_media: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    all_ids = sorted(gt_by_id.keys())
    for sid in all_ids:
        g = gt_by_id[sid]
        ds = g["dataset"]
        if ds not in datasets:
            continue
        sub = g.get("subsplit", "default") if ds == "chartqa" else "default"
        strata_media[f"{ds}::{sub}"][g["media_id"]].append(sid)

    methods = sorted(records_by_method.keys())
    corr: Dict[str, Dict[str, int]] = {}
    for m in methods:
        cm: Dict[str, int] = {}
        recs = records_by_method[m]
        for sid in all_ids:
            g = gt_by_id[sid]
            if g["dataset"] not in datasets:
                continue
            pred = recs[sid]["final_pred"]
            cm[sid] = 1 if is_correct(pred, g["answer"], g["dataset"]) else 0
        corr[m] = cm

    stratum_keys = sorted(strata_media.keys())
    stratum_clusters: Dict[str, Dict[str, np.ndarray]] = {}
    stratum_counts: Dict[str, np.ndarray] = {}
    for sk in stratum_keys:
        mids = sorted(strata_media[sk].keys())
        cnts = np.array([len(strata_media[sk][mid]) for mid in mids], dtype=np.float64)
        stratum_counts[sk] = cnts
        stratum_clusters[sk] = {}
        for m in methods:
            stratum_clusters[sk][m] = np.array(
                [sum(corr[m][sid] for sid in strata_media[sk][mid]) for mid in mids],
                dtype=np.float64,
            )

    def macro_from_stratum_accs(s_accs: Dict[str, float]) -> float:
        ds_vals = []
        for ds in datasets:
            if ds == "chartqa":
                sub_vals = [s_accs[f"chartqa::{s}"] for s in ("human", "augmented") if f"chartqa::{s}" in s_accs]
                if sub_vals:
                    ds_vals.append(float(np.mean(sub_vals)))
            else:
                k = f"{ds}::default"
                if k in s_accs:
                    ds_vals.append(s_accs[k])
        return float(np.mean(ds_vals)) if ds_vals else 0.0

    point_stratum: Dict[str, Dict[str, float]] = {m: {} for m in methods}
    for sk in stratum_keys:
        tot = float(np.sum(stratum_counts[sk]))
        for m in methods:
            point_stratum[m][sk] = float(np.sum(stratum_clusters[sk][m]) / tot) * 100.0

    point_macro = {m: macro_from_stratum_accs(point_stratum[m]) for m in methods}

    rng = np.random.default_rng(seed)
    boot_stratum: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in methods}
    for sk in stratum_keys:
        cnts = stratum_counts[sk]
        n_cl = len(cnts)
        boot_totals = np.zeros(n_boot, dtype=np.float64)
        boot_hits = {m: np.zeros(n_boot, dtype=np.float64) for m in methods}
        chunk = 1000
        for start in range(0, n_boot, chunk):
            end = min(n_boot, start + chunk)
            bs = end - start
            idx = rng.integers(0, n_cl, size=(bs, n_cl))
            boot_totals[start:end] = np.sum(cnts[idx], axis=1)
            for m in methods:
                arr = stratum_clusters[sk][m]
                boot_hits[m][start:end] = np.sum(arr[idx], axis=1)
        for m in methods:
            boot_stratum[m][sk] = (boot_hits[m] / boot_totals) * 100.0

    boot_macro: Dict[str, np.ndarray] = {}
    for m in methods:
        ds_arrays = []
        for ds in datasets:
            if ds == "chartqa":
                subs = [boot_stratum[m][f"chartqa::{s}"] for s in ("human", "augmented") if f"chartqa::{s}" in boot_stratum[m]]
                if subs:
                    ds_arrays.append(sum(subs) / len(subs))
            else:
                k = f"{ds}::default"
                if k in boot_stratum[m]:
                    ds_arrays.append(boot_stratum[m][k])
        if ds_arrays:
            boot_macro[m] = sum(ds_arrays) / len(ds_arrays)

    comp_out = {}
    for m_hi, m_lo in comparisons:
        if m_hi not in boot_macro or m_lo not in boot_macro:
            continue
        diff_pt = point_macro[m_hi] - point_macro[m_lo]
        diff_boot = boot_macro[m_hi] - boot_macro[m_lo]
        lo95, hi95 = np.percentile(diff_boot, [2.5, 97.5])
        wl_detail = {}
        for sk in stratum_keys:
            W = L = N = 0
            for mid, sids in strata_media[sk].items():
                for sid in sids:
                    N += 1
                    c_hi = corr[m_hi][sid]
                    c_lo = corr[m_lo][sid]
                    if c_lo == 0 and c_hi == 1:
                        W += 1
                    elif c_lo == 1 and c_hi == 0:
                        L += 1
            wl_detail[sk] = {"W": W, "L": L, "N": N, "diff_pp": 100.0 * (W - L) / max(N, 1)}
        comp_out[f"{m_hi} - {m_lo}"] = {
            "point_diff_pp": float(diff_pt),
            "ci95_low_pp": float(lo95),
            "ci95_high_pp": float(hi95),
            "wl_by_stratum": wl_detail,
        }

    return {
        "macro_accuracy_pct": point_macro,
        "stratum_accuracy_pct": point_stratum,
        "comparisons": comp_out,
    }
