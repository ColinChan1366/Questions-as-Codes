"""QCV core: minimum whitened inter-class distance greedy selection & joint projection (float64).
Strictly follows Sections 1.3, 1.4, 4.3, 4.4.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import CalibrationArtifact, OrderedSig
from .data_types import AuxQuestion, FeasibleCodebook, SemanticSpec


def build_codebook_matrix(
    codebook: FeasibleCodebook,
    selected_qids: Sequence[str],
    q_domains: Dict[str, Tuple[str, ...]],
) -> np.ndarray:
    """Build [M, D] one-hot concatenated matrix for selected_qids in float64."""
    qid_to_col = {q: i for i, q in enumerate(codebook.qids)}
    cols = [qid_to_col[q] for q in selected_qids]
    dims = [len(q_domains[q]) for q in selected_qids]
    total_d = sum(dims)
    M = codebook.num_hypotheses
    C = np.zeros((M, total_d), dtype=np.float64)
    offset = 0
    for col_idx, d in zip(cols, dims):
        for h_idx, assign in enumerate(codebook.assignments):
            C[h_idx, offset + assign[col_idx]] = 1.0
        offset += d
    return C


def compute_d_tar(
    C: np.ndarray,
    target_indices: Sequence[int],
    W: np.ndarray,
) -> float:
    """Compute d_tar = min_{y != y'} min_{c in C(y), c' in C(y')} || W (c - c') ||_2 in float64."""
    M = C.shape[0]
    if M < 2:
        return 0.0
    y = np.asarray(target_indices, dtype=np.int64)
    if len(np.unique(y)) < 2:
        return 0.0
    Z = C @ W.T  # [M, D]
    norms = np.sum(Z * Z, axis=1)
    dist2 = norms[:, None] + norms[None, :] - 2.0 * (Z @ Z.T)
    dist2 = np.maximum(dist2, 0.0)
    diff_mask = y[:, None] != y[None, :]
    min_d2 = float(np.min(dist2[diff_mask]))
    return float(np.sqrt(max(min_d2, 0.0)))


def select_qcv(
    spec: SemanticSpec,
    codebook: FeasibleCodebook,
    calib: CalibrationArtifact,
    budget_B: int = 5,
    view_type: str = "full",
) -> Tuple[List[str], bool, str, List[float]]:
    """Greedily select exactly B-1 auxiliary questions maximizing d_tar.
    NEVER reads test-time VLM scores! Deterministic tie-breaking by candidate pool order.
    """
    if not spec.compile_ok or codebook.num_hypotheses == 0:
        return [spec.target_qid], False, spec.fallback_reason or "empty_codebook", []
    if len(set(codebook.target_indices)) < 2:
        return [spec.target_qid], False, "single_target_class", []

    q_map: Dict[str, AuxQuestion] = {q.qid: q for q in spec.questions}
    q_domains: Dict[str, Tuple[str, ...]] = {q.qid: q.domain for q in spec.questions}

    selected: List[str] = [spec.target_qid]
    pool: List[str] = [q.qid for q in spec.questions if q.qid != spec.target_qid]
    d_tar_history: List[float] = []

    def sig_of(qids: Sequence[str]) -> OrderedSig:
        return tuple((q_map[qid].role, view_type, q_map[qid].domain_sig) for qid in qids)

    base_blk = calib.get_block(sig_of(selected))
    if base_blk is None or base_blk.whitener is None:
        return [spec.target_qid], False, "missing_target_calibration", []

    if budget_B <= 1:
        C0 = build_codebook_matrix(codebook, selected, q_domains)
        return selected, True, "ok", [compute_d_tar(C0, codebook.target_indices, base_blk.whitener)]

    need_aux = min(budget_B - 1, len(pool))
    if need_aux < 1:
        return [spec.target_qid], False, f"insufficient_aux_pool({len(pool)}<1)", []

    for step in range(need_aux):
        best_qid: Optional[str] = None
        best_score: float = -1.0
        for cand in pool:
            if cand in selected:
                continue
            trial = selected + [cand]
            blk = calib.get_block(sig_of(trial))
            if blk is None or blk.whitener is None:
                continue
            C = build_codebook_matrix(codebook, trial, q_domains)
            score = compute_d_tar(C, codebook.target_indices, blk.whitener)
            if score > best_score + 1e-12:
                best_score = score
                best_qid = cand
        if best_qid is None:
            if len(selected) >= 4:
                return selected, True, f"ok_max_calibrated({len(selected)})", d_tar_history
            return [spec.target_qid], False, f"no_calibrated_aux_at_step_{step + 1}", d_tar_history
        selected.append(best_qid)
        d_tar_history.append(best_score)

    return selected, True, "ok", d_tar_history


def decode_joint(
    z_concat: np.ndarray,
    C: np.ndarray,
    target_indices: Sequence[int],
    target_domain: Tuple[str, ...],
    W: np.ndarray,
) -> Tuple[str, int, float, np.ndarray]:
    """Find feasible codeword minimizing || W (z - c) ||_2^2 in float64."""
    z = np.asarray(z_concat, dtype=np.float64)
    diff = C - z[None, :]
    whitened = diff @ W.T
    energies = np.sum(whitened * whitened, axis=1)
    min_e = float(np.min(energies))
    best_h = int(np.where(energies <= min_e + 1e-12)[0][0])
    best_y_idx = int(target_indices[best_h])
    return target_domain[best_y_idx], best_h, float(energies[best_h]), energies
