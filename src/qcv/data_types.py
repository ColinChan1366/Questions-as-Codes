"""Core data structures enforcing strict information boundaries (Section 4.2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class Sample:
    """Inference-side sample: strictly NO target or auxiliary ground truth."""
    sample_id: str
    media_id: str
    dataset: str          # clevr | gqa | chartqa | agqa_decomp | mathvista_struct
    split: str            # cal | dev | test | fold_k
    subsplit: str         # e.g. human | augmented | balanced | default
    task_family: str      # count | compare_int | verify_attr | ...
    question: str
    media_path: str
    media_type: str = "image"  # image | video
    metadata: Dict[str, Any] = field(default_factory=dict)


PARAMETRIC_BINARY_ROLES = frozenset({
    "gqa_choose_target", "gqa_choose_rev", "gqa_vattr_alt",
    "chart_yn_which_hi", "chart_yn_which_lo",
    "agqa_ch_target", "agqa_ch_rev", "agqa_ch_conf",
})

PARAMETRIC_DYN4_ROLES = frozenset({
    "chart_num_dyn_target", "chart_num_dyn_reread", "chart_num_dyn_verify",
    "chart_pct_dyn_target", "chart_pct_dyn_reread", "chart_pct_dyn_verify",
})


def canonical_domain_sig(role: str, domain: Tuple[str, ...]) -> str:
    """Canonical domain signature for calibration pooling (Section 2.4 & 4.4).
    Fixed-vocabulary domains keep their exact sorted strings; parametric 2-way choice
    domains share '__binary2__' and dynamic K=4 ordered numeric domains share '__dyn4__'.
    """
    if role in PARAMETRIC_BINARY_ROLES and len(domain) == 2:
        return "__binary2__"
    if role in PARAMETRIC_DYN4_ROLES and len(domain) == 4:
        return "__dyn4__"
    return "|".join(domain)


@dataclass(frozen=True)
class AuxQuestion:
    """A compiled question (target or auxiliary) in the finite semantic specification."""
    qid: str
    role: str
    question: str
    domain: Tuple[str, ...]
    fact_var: str
    is_target: bool = False

    @property
    def domain_sig(self) -> str:
        return canonical_domain_sig(self.role, self.domain)


@dataclass
class SemanticSpec:
    """Output of compile_question(q0, grammar) -- strictly NO media annotation input."""
    sample_id: str
    dataset: str
    task_family: str
    target_qid: str
    questions: List[AuxQuestion]          # questions[0] is ALWAYS target q0
    fact_vars: Tuple[str, ...]
    constraints: List[Dict[str, Any]]
    compile_ok: bool = True
    fallback_reason: str = ""

    def q_by_id(self, qid: str) -> AuxQuestion:
        for q in self.questions:
            if q.qid == qid:
                return q
        raise KeyError(qid)


@dataclass
class FeasibleCodebook:
    """Enumerated feasible assignments satisfying all semantic constraints."""
    target_domain: Tuple[str, ...]
    qids: Tuple[str, ...]                          # ordered question IDs covered
    fact_vars: Tuple[str, ...]
    assignments: List[Tuple[int, ...]]             # each entry: domain index per qid in qids
    target_indices: List[int]                      # y(h) index in target_domain
    truncated: bool = False
    max_codebook_size: int = 512

    @property
    def num_hypotheses(self) -> int:
        return len(self.assignments)


@dataclass
class Observation:
    """Recorded model scores for a full-view question."""
    action_id: str
    qid: str
    role: str
    view_type: str
    domain: Tuple[str, ...]
    raw_logprobs: Tuple[float, ...]
    calibrated_probs: Tuple[float, ...]
    flops: float
    latency_ms: float
    executed: bool = True
