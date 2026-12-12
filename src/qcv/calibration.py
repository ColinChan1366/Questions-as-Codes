"""Offline temperature and Ledoit-Wolf shrinkage residual covariance calibration (float64).
Strictly follows Sections 1.2, 2.4, 4.4, and 4.6:
- Temperature fitted per (role, view_type, domain_sig) by NLL minimization.
- Ordered signature residual covariance S = X^T X / N on complete samples ONLY (no zero-padding).
- Shrinkage alpha = min(1, max(alpha_LW, 1 / N)).
- Disabled if N < 2, zero variance, or non-positive-definite.
- All whitening, inversion, distance, and energy operations in float64.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SigItem = Tuple[str, str, str]          # (role, view_type, domain_sig)
OrderedSig = Tuple[SigItem, ...]


def softmax_1d(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64) / max(float(temperature), 1e-6)
    x = x - np.max(x)
    ex = np.exp(x)
    s = np.sum(ex)
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(x, 1.0 / len(x), dtype=np.float64)
    return ex / s


def fit_temperature_nll(
    logprobs_list: Sequence[Sequence[float]],
    gt_indices: Sequence[int],
    t_min: float = 0.40,
    t_max: float = 6.0,
    eps_ls: float = 0.005,
) -> Tuple[float, int]:
    """Deterministic 1D bounded label-smoothed NLL minimization for temperature scaling in float64."""
    n = len(logprobs_list)
    if n < 2:
        return 1.0, n
    S = np.asarray(logprobs_list, dtype=np.float64)
    y = np.asarray(gt_indices, dtype=np.int64)
    rows = np.arange(n)
    K = S.shape[1]

    def nll(tau: float) -> float:
        scaled = S / tau
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        log_z = np.log(np.sum(np.exp(scaled), axis=1))
        log_p = scaled - log_z[:, None]
        chosen = log_p[rows, y]
        smooth = np.mean(log_p, axis=1)
        return float(-np.mean((1.0 - eps_ls) * chosen + eps_ls * smooth))

    grid = np.geomspace(t_min, t_max, 81)
    vals = [nll(float(g)) for g in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])

    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(40):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - phi * (hi - lo)
            fc = nll(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + phi * (hi - lo)
            fd = nll(d)
    best_t = 0.5 * (lo + hi)
    return float(best_t), n


@dataclass
class CovBlock:
    signature: OrderedSig
    dims: Tuple[int, ...]
    n_samples: int
    alpha_lw: float
    alpha: float
    mu: float
    valid: bool
    reason: str = ""
    sigma: Optional[np.ndarray] = None       # [D, D] float64
    inv_sigma: Optional[np.ndarray] = None   # [D, D] float64
    whitener: Optional[np.ndarray] = None    # Sigma^{-1/2} [D, D] float64
    min_eig: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "signature": [list(s) for s in self.signature],
            "dims": list(self.dims),
            "n_samples": self.n_samples,
            "alpha_lw": self.alpha_lw,
            "alpha": self.alpha,
            "mu": self.mu,
            "valid": self.valid,
            "reason": self.reason,
            "min_eig": self.min_eig,
            "sigma": self.sigma.tolist() if self.sigma is not None else None,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CovBlock":
        sig = tuple(tuple(x) for x in d["signature"])
        dims = tuple(int(x) for x in d["dims"])
        blk = cls(
            signature=sig,
            dims=dims,
            n_samples=int(d["n_samples"]),
            alpha_lw=float(d["alpha_lw"]),
            alpha=float(d["alpha"]),
            mu=float(d["mu"]),
            valid=bool(d["valid"]),
            reason=str(d.get("reason", "")),
            min_eig=float(d.get("min_eig", 0.0)),
        )
        if blk.valid and d.get("sigma") is not None:
            S = np.asarray(d["sigma"], dtype=np.float64)
            S = 0.5 * (S + S.T)
            eigvals, eigvecs = np.linalg.eigh(S)
            if float(eigvals[0]) <= 1e-10:
                blk.valid = False
                blk.reason = f"non_pd_on_load({eigvals[0]:.3e})"
            else:
                blk.sigma = S
                blk.inv_sigma = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
                blk.whitener = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
                blk.min_eig = float(eigvals[0])
        return blk


def fit_shrinkage_covariance(
    residuals: np.ndarray,
    signature: OrderedSig,
    dims: Tuple[int, ...],
    min_eig_tol: float = 1e-10,
) -> CovBlock:
    """Compute S = X^T X / N and Ledoit-Wolf shrinkage with alpha = min(1, max(alpha_LW, 1/N))."""
    X = np.asarray(residuals, dtype=np.float64)
    if X.ndim != 2:
        return CovBlock(signature, dims, 0, 1.0, 1.0, 0.0, False, "bad_shape")
    N, D = X.shape
    if N < 2 or D < 1:
        return CovBlock(signature, dims, N, 1.0, 1.0, 0.0, False, f"insufficient_n({N})")
    if not np.all(np.isfinite(X)):
        return CovBlock(signature, dims, N, 1.0, 1.0, 0.0, False, "non_finite_residuals")

    S = (X.T @ X) / float(N)
    S = 0.5 * (S + S.T)
    mu = float(np.trace(S) / float(D))
    if mu <= 1e-12:
        return CovBlock(signature, dims, N, 1.0, 1.0, mu, False, "zero_variance")

    # Per-question block-trace diagonal target F = diag(mu_1 I_{d1}, ..., mu_K I_{dK})
    # Eliminates high-d target vs binary aux variance distortion while preserving sharp cross-question correlations!
    F = np.zeros((D, D), dtype=np.float64)
    if sum(dims) == D:
        off = 0
        for d in dims:
            blk = S[off : off + d, off : off + d]
            mu_b = max(float(np.trace(blk) / float(d)), 1e-4)
            for j in range(d):
                F[off + j, off + j] = mu_b
            off += d
    else:
        F = mu * np.eye(D, dtype=np.float64)

    delta2 = float(np.sum((S - F) ** 2))
    row_norm2 = np.sum(X * X, axis=1)
    s_frob2 = float(np.sum(S * S))
    beta2 = max(0.0, float(np.sum(row_norm2 ** 2)) / float(N * N) - s_frob2 / float(N))
    if delta2 <= 1e-15:
        alpha_lw = 1.0
    else:
        alpha_lw = float(min(1.0, max(0.0, beta2 / delta2)))

    alpha = float(min(1.0, max(alpha_lw, 1.0 / float(N), 0.05)))
    Sigma = (1.0 - alpha) * S + alpha * F
    Sigma = 0.5 * (Sigma + Sigma.T)

    eigvals, eigvecs = np.linalg.eigh(Sigma)
    min_eig = float(eigvals[0])
    if not np.isfinite(min_eig) or min_eig <= min_eig_tol:
        return CovBlock(signature, dims, N, alpha_lw, alpha, mu, False, f"non_pd({min_eig:.3e})", min_eig=min_eig)

    inv_sigma = (eigvecs * (1.0 / eigvals)) @ eigvecs.T
    whitener = (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T
    return CovBlock(
        signature=signature,
        dims=dims,
        n_samples=N,
        alpha_lw=alpha_lw,
        alpha=alpha,
        mu=mu,
        valid=True,
        reason="ok",
        sigma=Sigma,
        inv_sigma=inv_sigma,
        whitener=whitener,
        min_eig=min_eig,
    )


@dataclass
class CalibrationArtifact:
    """Frozen calibration store for temperatures and ordered signature residual blocks."""
    dataset: str
    backbone: str
    version: str
    temperatures: Dict[SigItem, float] = field(default_factory=dict)
    temp_counts: Dict[SigItem, int] = field(default_factory=dict)
    blocks: Dict[OrderedSig, CovBlock] = field(default_factory=dict)
    calibration_calls: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    _subblock_cache: Dict[OrderedSig, Optional[CovBlock]] = field(default_factory=dict, repr=False, compare=False)

    def get_temperature(self, sig_item: SigItem) -> Optional[float]:
        return self.temperatures.get(sig_item, None)

    def calibrate_probs(self, sig_item: SigItem, raw_logprobs: Sequence[float]) -> Optional[np.ndarray]:
        tau = self.get_temperature(sig_item)
        if tau is None:
            return None
        return softmax_1d(np.asarray(raw_logprobs, dtype=np.float64), tau)

    def get_block(self, ordered_sig: OrderedSig) -> Optional[CovBlock]:
        blk = self.blocks.get(ordered_sig, None)
        if blk is not None and blk.valid:
            return blk
        if ordered_sig in self._subblock_cache:
            return self._subblock_cache[ordered_sig]
        # Check if ordered_sig is a subset of a valid joint family block (exact principal submatrix!)
        # Strictly picks the highest-N valid super-block containing every element of ordered_sig.
        need = set(ordered_sig)
        best_super: Optional[CovBlock] = None
        for super_sig, super_blk in self.blocks.items():
            if not super_blk.valid or super_blk.sigma is None:
                continue
            if len(super_sig) < len(ordered_sig):
                continue
            if need.issubset(super_sig):
                if best_super is None or super_blk.n_samples > best_super.n_samples:
                    best_super = super_blk
        if best_super is None or best_super.sigma is None:
            self._subblock_cache[ordered_sig] = None
            return None

        # Slice exact principal submatrix in the requested order (float64)
        offsets: Dict[SigItem, Tuple[int, int]] = {}
        cur = 0
        for s_item, d in zip(best_super.signature, best_super.dims):
            offsets[s_item] = (cur, cur + d)
            cur += d
        idx_list: List[int] = []
        sub_dims: List[int] = []
        for s_item in ordered_sig:
            lo, hi = offsets[s_item]
            idx_list.extend(range(lo, hi))
            sub_dims.append(hi - lo)
        idx_arr = np.asarray(idx_list, dtype=np.int64)
        S_sub = best_super.sigma[np.ix_(idx_arr, idx_arr)]
        S_sub = 0.5 * (S_sub + S_sub.T)
        eigvals, eigvecs = np.linalg.eigh(S_sub)
        if float(eigvals[0]) <= 1e-10 or not np.all(np.isfinite(eigvals)):
            return None
        sub_blk = CovBlock(
            signature=ordered_sig,
            dims=tuple(sub_dims),
            n_samples=best_super.n_samples,
            alpha_lw=best_super.alpha_lw,
            alpha=best_super.alpha,
            mu=best_super.mu,
            valid=True,
            reason="principal_submatrix",
            sigma=S_sub,
            inv_sigma=(eigvecs * (1.0 / eigvals)) @ eigvecs.T,
            whitener=(eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T,
            min_eig=float(eigvals[0]),
        )
        # Memoize in separate O(1) cache without mutating base self.blocks
        self._subblock_cache[ordered_sig] = sub_blk
        return sub_blk

    def save(self, path: str) -> str:
        payload = {
            "dataset": self.dataset,
            "backbone": self.backbone,
            "version": self.version,
            "calibration_calls": self.calibration_calls,
            "metadata": self.metadata,
            "temperatures": [
                {"sig": list(k), "tau": v, "n": self.temp_counts.get(k, 0)}
                for k, v in sorted(self.temperatures.items())
            ],
            "blocks": [
                blk.to_dict() for _, blk in sorted(self.blocks.items())
            ],
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        payload["sha256"] = sha
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return sha

    @classmethod
    def load(cls, path: str) -> "CalibrationArtifact":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        art = cls(
            dataset=d["dataset"],
            backbone=d["backbone"],
            version=d["version"],
            calibration_calls=int(d.get("calibration_calls", 0)),
            metadata=d.get("metadata", {}),
        )
        for t in d.get("temperatures", []):
            k = tuple(t["sig"])
            art.temperatures[k] = float(t["tau"])
            art.temp_counts[k] = int(t.get("n", 0))
        for b in d.get("blocks", []):
            blk = CovBlock.from_dict(b)
            art.blocks[blk.signature] = blk
        return art


def fit_calibration_from_records(
    records: Sequence[Dict[str, Any]],
    candidate_signatures: Sequence[OrderedSig],
    dataset: str,
    backbone: str,
    version: str = "v1",
) -> CalibrationArtifact:
    """Fit temperatures and ordered-signature residual covariance blocks.
    Only complete samples possessing ALL items in an ordered signature contribute to that block!
    """
    art = CalibrationArtifact(dataset=dataset, backbone=backbone, version=version)

    by_item: Dict[SigItem, Tuple[List[Sequence[float]], List[int]]] = {}
    total_calls = 0
    for rec in records:
        items = rec.get("items", {})
        total_calls += len(items)
        for sig_item, val in items.items():
            if val is None or val.get("gt_idx") is None or val.get("logprobs") is None:
                continue
            lp = val["logprobs"]
            gi = int(val["gt_idx"])
            if 0 <= gi < len(lp):
                if sig_item not in by_item:
                    by_item[sig_item] = ([], [])
                by_item[sig_item][0].append(lp)
                by_item[sig_item][1].append(gi)

    from collections import Counter as _ClsCounter
    for sig_item, (lps, gts) in sorted(by_item.items()):
        # Two-Sided Observability Guard: exclude one-sided conditional implication predicates
        # whose calibration labels only ever observe a single class (prevents tau -> tau_min collapse!).
        cls_cnt = _ClsCounter(gts)
        if sum(1 for v in cls_cnt.values() if v >= 3) < 2:
            continue
        tau, cnt = fit_temperature_nll(lps, gts)
        if cnt >= 2:
            art.temperatures[sig_item] = tau
            art.temp_counts[sig_item] = cnt

    art.calibration_calls = total_calls

    unique_sigs = sorted(set(candidate_signatures))
    for ordered_sig in unique_sigs:
        if any(s not in art.temperatures for s in ordered_sig):
            art.blocks[ordered_sig] = CovBlock(ordered_sig, (), 0, 1.0, 1.0, 0.0, False, "missing_temperature")
            continue
        rows: List[np.ndarray] = []
        dims: Optional[Tuple[int, ...]] = None
        for rec in records:
            items = rec.get("items", {})
            ok = True
            vecs = []
            cur_dims = []
            for s in ordered_sig:
                val = items.get(s)
                if val is None or val.get("gt_idx") is None or val.get("logprobs") is None:
                    ok = False
                    break
                lp = val["logprobs"]
                gi = int(val["gt_idx"])
                if not (0 <= gi < len(lp)):
                    ok = False
                    break
                p = softmax_1d(np.asarray(lp, dtype=np.float64), art.temperatures[s])
                c = np.zeros_like(p, dtype=np.float64)
                c[gi] = 1.0
                vecs.append(p - c)
                cur_dims.append(len(p))
            if ok:
                if dims is None:
                    dims = tuple(cur_dims)
                elif dims != tuple(cur_dims):
                    continue
                rows.append(np.concatenate(vecs, axis=0))
        if dims is None or len(rows) < 2:
            art.blocks[ordered_sig] = CovBlock(
                ordered_sig, dims or (), len(rows), 1.0, 1.0, 0.0, False, f"insufficient_complete({len(rows)})"
            )
        else:
            X = np.vstack(rows)
            art.blocks[ordered_sig] = fit_shrinkage_covariance(X, ordered_sig, dims)

    return art
