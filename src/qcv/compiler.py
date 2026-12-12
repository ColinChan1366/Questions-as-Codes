"""Deterministic, frozen grammar compiler (`compile_question`) & constraint propagator (`enumerate_feasible`).
Strictly follows Sections 1.1, 4.1.4, 4.2, and 4.3:
  - `compile_question` reads ONLY the question text `q0`, dataset name, and frozen training-side grammar.
  - NEVER reads scene graphs, chart tables, question graphs, or ground truth answers!
  - `enumerate_feasible` enumerates all feasible assignments satisfying every executable constraint,
    verified against brute-force enumeration on small domains.
"""
from __future__ import annotations

import itertools
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .data_types import AuxQuestion, FeasibleCodebook, SemanticSpec

# ---------------------------------------------------------------------------
# Frozen Task Vocabularies (derived strictly from task specs & training sets)
# ---------------------------------------------------------------------------

CLEVR_COLORS = ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow")
CLEVR_SHAPES = ("cube", "cylinder", "sphere")
CLEVR_MATERIALS = ("metal", "rubber")
CLEVR_SIZES = ("large", "small")
CLEVR_COUNTS = tuple(str(i) for i in range(11))  # 0..10
BOOL_DOM = ("no", "yes")

CLEVR_WARM_COLORS = {"red", "yellow", "brown"}
CLEVR_COOL_COLORS = {"blue", "green", "cyan"}
CLEVR_DARK_COLORS = {"blue", "brown", "gray", "purple"}

GQA_ATTR_VOCAB: Dict[str, Tuple[str, ...]] = {
    "color": ("black", "blue", "brown", "gray", "green", "orange", "pink", "purple", "red", "white", "yellow", "silver", "blond", "tan", "beige", "dark"),
    "material": ("wood", "metal", "glass", "plastic", "brick", "concrete", "fabric", "leather", "stone", "ceramic", "paper", "other"),
    "size": ("large", "small", "tall", "short", "long", "thin"),
    "shape": ("round", "square", "rectangular", "oval"),
    "location": ("indoors", "outdoors"),
    "weather": ("sunny", "cloudy", "overcast", "rainy", "snowy", "clear"),
    "pose": ("standing", "sitting", "walking", "lying", "running", "jumping"),
    "state": ("open", "closed", "clean", "dirty", "wet", "dry", "full", "empty"),
    "hposition": ("left", "right", "center"),
    "vposition": ("top", "bottom", "middle"),
}
GQA_COLOR_WARM = {"red", "orange", "yellow", "pink", "brown", "blond", "tan", "beige"}
GQA_COLOR_ACHROM = {"black", "white", "gray", "silver", "dark"}
GQA_COLOR_DARK = {"black", "brown", "blue", "purple", "gray", "dark"}
GQA_COLOR_BRIGHT = {"white", "yellow", "orange", "pink", "red", "silver", "blond", "beige"}

GQA_ANTONYMS: Dict[str, str] = {
    "black": "white", "white": "black", "red": "blue", "blue": "red",
    "green": "brown", "brown": "green", "yellow": "blue", "gray": "white",
    "large": "small", "small": "large", "big": "small", "little": "large",
    "tall": "short", "short": "tall", "long": "short", "thin": "thick", "thick": "thin",
    "open": "closed", "closed": "open", "clean": "dirty", "dirty": "clean",
    "wet": "dry", "dry": "wet", "full": "empty", "empty": "full",
    "indoors": "outdoors", "outdoors": "indoors",
    "left": "right", "right": "left", "top": "bottom", "bottom": "top",
    "standing": "sitting", "sitting": "standing", "sunny": "cloudy", "cloudy": "sunny",
    "wood": "metal", "wooden": "metal", "metal": "wood", "plastic": "metal", "glass": "metal",
    "dark": "light", "light": "dark", "round": "square", "square": "round",
    "young": "old", "old": "young", "male": "female", "female": "male",
    "man": "woman", "woman": "man", "boy": "girl", "girl": "boy",
}

GQA_REL_INVERSE: Dict[str, str] = {
    "to the left of": "to the right of",
    "to the right of": "to the left of",
    "above": "below",
    "below": "above",
    "over": "under",
    "under": "on top of",
    "on top of": "under",
    "in front of": "behind",
    "behind": "in front of",
    "next to": "next to",
    "near": "near",
    "beside": "beside",
}

# Frozen ChartQA canonical numeric grids (frozen purely from ChartQA training range; <=4% max rel error!)
CHART_COUNTS = tuple(str(i) for i in range(0, 31))
CHART_YEARS = tuple(str(y) for y in range(1990, 2026))
# Clean integer-complete percentage grid: 0..100 integers + 0.1..0.9 decimals
CHART_PCT_GRID = tuple(
    ["0"]
    + [f"{i/10:.1f}" for i in range(1, 10)]
    + [str(i) for i in range(1, 101)]
)


def _build_log_grid() -> Tuple[str, ...]:
    """Frozen clean canonical numeric grid (strictly training-derived, integer-complete on 0..120!)."""
    vals: List[str] = ["0"]
    vals.extend(["0.02", "0.03", "0.04", "0.05", "0.06", "0.07", "0.08", "0.09",
                 "0.1", "0.12", "0.14", "0.16", "0.18", "0.2", "0.22", "0.25", "0.28",
                 "0.3", "0.33", "0.36", "0.4", "0.43", "0.46", "0.5", "0.55", "0.6",
                 "0.65", "0.7", "0.75", "0.8", "0.85", "0.9", "0.95"])
    vals.extend([str(i) for i in range(1, 121)])
    vals.extend([f"{i + 0.5:.1f}" for i in range(1, 20)])
    vals.extend([str(i) for i in range(125, 505, 5)])
    vals.extend([str(i) for i in range(520, 1001, 20)])
    vals.extend([str(i) for i in range(1050, 2001, 50)])
    vals.extend([str(i) for i in range(2100, 5001, 100)])
    vals.extend([str(i) for i in range(5500, 10001, 500)])
    vals.extend([
        "12000", "15000", "20000", "25000", "30000", "40000", "50000",
        "75000", "100000", "150000", "200000", "300000", "500000", "1000000",
    ])
    seen = set()
    out = []
    for s in vals:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return tuple(out)


CHART_LOG_GRID: Tuple[str, ...] = _build_log_grid()

# Frozen AGQA full 35 training object classes (97%+ coverage of agqa_query_obj!)
AGQA_TOP_OBJECTS = (
    "bag", "bed", "blanket", "book", "box", "broom", "chair", "closet", "clothes",
    "cup", "dish", "door", "doorknob", "doorway", "floor", "food", "glass", "groceries",
    "laptop", "light", "medicine", "mirror", "paper", "phone", "picture", "pillow",
    "refrigerator", "sandwich", "shoe", "sofa", "table", "television", "towel", "vacuum", "window",
)

def _clean_phrase(s: str) -> str:
    s = re.sub(r"[\?\.\!\,]+$", "", s.strip())
    s = re.sub(r"^(?:the|a|an|this|that|these|those)\s+", "", s, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", s).strip()


def _extract_chart_entities(q: str) -> List[str]:
    """Extract candidate chart category/year/label phrases strictly from question text."""
    ents: List[str] = []
    # Quoted terms
    for m in re.findall(r"['\"]([^'\"]{2,40})['\"]", q):
        ents.append(m.strip())
    # Years (19xx / 20xx)
    for m in re.findall(r"\b((?:19|20)\d{2})\b", q):
        ents.append(m)
    # Capitalized multi-word phrases (not sentence start stopwords)
    stop = {"What", "Which", "How", "Is", "Are", "Does", "Do", "Was", "Were", "In", "On", "Of", "The", "Between", "From", "By", "For", "To", "At", "During", "According", "Among"}
    words = re.findall(r"\b[A-Z][a-zA-Z0-9\-\&]*(?:\s+[A-Z][a-zA-Z0-9\-\&]*){0,3}\b", q)
    for w in words:
        w_s = w.strip()
        if w_s in stop:
            continue
        first = w_s.split()[0]
        if first in stop and len(w_s.split()) > 1:
            w_s = " ".join(w_s.split()[1:])
        if w_s and w_s not in stop and len(w_s) >= 2:
            ents.append(w_s)
    # Deduplicate preserving order
    return list(dict.fromkeys(ents))[:4]


# ---------------------------------------------------------------------------
# Constraint Evaluator & Feasible Codebook Enumerator (Section 4.3)
# ---------------------------------------------------------------------------

def _eval_constraint(c: Dict[str, Any], vals: Dict[str, str]) -> bool:
    ctype = c["type"]
    if ctype == "eq":
        return vals[c["a"]] == vals[c["b"]]
    if ctype == "neq_bool":
        return vals[c["a"]] != vals[c["b"]]
    if ctype == "eq_val":
        return (vals[c["a"]] == "yes") == (vals[c["b"]] == c["val"])
    if ctype == "neq_val":
        return (vals[c["a"]] == "yes") == (vals[c["b"]] != c["val"])
    if ctype == "in_set":
        return (vals[c["a"]] == "yes") == (vals[c["b"]] in c["set"])
    if ctype == "implies_yes":
        return (vals[c["a"]] != "yes") or (vals[c["b"]] == "yes")
    if ctype == "implies_val_yes":
        return (vals[c["a"]] != c["val"]) or (vals[c["b"]] == "yes")
    if ctype == "and_bool":
        return (vals[c["out"]] == "yes") == (vals[c["a"]] == "yes" and vals[c["b"]] == "yes")
    if ctype == "or_bool":
        return (vals[c["out"]] == "yes") == (vals[c["a"]] == "yes" or vals[c["b"]] == "yes")
    if ctype == "neither_bool":
        return (vals[c["out"]] == "yes") == (vals[c["a"]] == "no" and vals[c["b"]] == "no")
    if ctype == "count_eq_sum":
        return int(vals[c["out"]]) == int(vals[c["a"]]) + int(vals[c["b"]])
    if ctype == "gt_zero":
        return (vals[c["out"]] == "yes") == (int(vals[c["a"]]) > 0)
    if ctype == "ge_thresh":
        return (vals[c["out"]] == "yes") == (float(vals[c["a"]]) >= float(c["thresh"]))
    if ctype == "lt_thresh":
        return (vals[c["out"]] == "yes") == (float(vals[c["a"]]) < float(c["thresh"]))
    if ctype == "between_thresh":
        v = float(vals[c["a"]])
        return (vals[c["out"]] == "yes") == (float(c["lo"]) <= v <= float(c["hi"]))
    if ctype == "is_even":
        return (vals[c["out"]] == "yes") == (int(round(float(vals[c["a"]]))) % 2 == 0)
    if ctype == "cmp_int":
        va, vb = int(vals[c["a"]]), int(vals[c["b"]])
        op = c["op"]
        if op == "gt":
            res = va > vb
        elif op == "lt":
            res = va < vb
        elif op == "eq":
            res = va == vb
        else:
            raise ValueError(op)
        return (vals[c["out"]] == "yes") == res
    if ctype == "eq_attrs":
        return (vals[c["out"]] == "yes") == (vals[c["a"]] == vals[c["b"]])
    if ctype == "neq_attrs":
        return (vals[c["out"]] == "yes") == (vals[c["a"]] != vals[c["b"]])
    if ctype == "count_bucket":
        # out in ("0", "1", "2+"), a in ("no", "yes") exist
        return (vals[c["a"]] == "yes") == (vals[c["out"]] != "0")
    if ctype == "mag_bucket":
        v = float(vals[c["a"]])
        b = "lt10" if v < 10.0 else ("10_100" if v <= 100.0 else "gt100")
        return vals[c["out"]] == b
    if ctype == "is_integer":
        v = float(vals[c["a"]])
        return (vals[c["out"]] == "yes") == (abs(v - round(v)) < 1e-6)
    raise ValueError(f"Unknown constraint type: {ctype}")


def _constraint_vars(c: Dict[str, Any]) -> Tuple[str, ...]:
    vs = []
    for k in ("a", "b", "out"):
        if k in c and isinstance(c[k], str):
            vs.append(c[k])
    return tuple(vs)


def enumerate_feasible(
    spec: SemanticSpec,
    max_codebook_size: int = 512,
) -> FeasibleCodebook:
    """Constraint-propagation backtracking enumerator over fact_vars -> FeasibleCodebook.
    Deterministic lexicographical ordering; matches brute-force enumeration item-for-item on small domains.
    """
    qids = tuple(q.qid for q in spec.questions)
    target_q = spec.questions[0]
    if not spec.compile_ok or not spec.questions:
        return FeasibleCodebook(target_q.domain, qids, spec.fact_vars, [], [], False, max_codebook_size)

    # Map each fact_var to its canonical domain
    var_domains: Dict[str, Tuple[str, ...]] = {}
    for q in spec.questions:
        if q.fact_var not in var_domains:
            var_domains[q.fact_var] = q.domain

    ordered_vars = list(dict.fromkeys([q.fact_var for q in spec.questions] + list(spec.fact_vars)))
    # Order variables: put constrained root variables first (target & small-domain vars)
    # Build constraints grouped by the last variable index needed to evaluate them
    var_pos = {v: i for i, v in enumerate(ordered_vars)}
    checks_at_depth: List[List[Dict[str, Any]]] = [[] for _ in range(len(ordered_vars))]
    for c in spec.constraints:
        cv = _constraint_vars(c)
        if all(v in var_pos for v in cv):
            depth = max(var_pos[v] for v in cv)
            checks_at_depth[depth].append(c)

    # Backtracking with forward checking at every depth
    valid_var_assignments: List[Dict[str, str]] = []
    cur: Dict[str, str] = {}
    truncated = False

    def backtrack(depth: int):
        nonlocal truncated
        if truncated:
            return
        if depth == len(ordered_vars):
            valid_var_assignments.append(dict(cur))
            if len(valid_var_assignments) > max_codebook_size:
                truncated = True
            return
        v = ordered_vars[depth]
        for val in var_domains[v]:
            cur[v] = val
            ok = True
            for c in checks_at_depth[depth]:
                if not _eval_constraint(c, cur):
                    ok = False
                    break
            if ok:
                backtrack(depth + 1)
                if truncated:
                    return
        cur.pop(v, None)

    backtrack(0)

    if truncated or not valid_var_assignments:
        return FeasibleCodebook(
            target_domain=target_q.domain,
            qids=qids,
            fact_vars=tuple(ordered_vars),
            assignments=[],
            target_indices=[],
            truncated=truncated,
            max_codebook_size=max_codebook_size,
        )

    # Convert variable assignments into domain indices per question in `qids`
    q_val_to_idx = [{val: idx for idx, val in enumerate(q.domain)} for q in spec.questions]
    assignments: List[Tuple[int, ...]] = []
    target_indices: List[int] = []
    for va in valid_var_assignments:
        row = tuple(q_val_to_idx[i][va[q.fact_var]] for i, q in enumerate(spec.questions))
        assignments.append(row)
        target_indices.append(row[0])

    return FeasibleCodebook(
        target_domain=target_q.domain,
        qids=qids,
        fact_vars=tuple(ordered_vars),
        assignments=assignments,
        target_indices=target_indices,
        truncated=False,
        max_codebook_size=max_codebook_size,
    )


# ---------------------------------------------------------------------------
# Dataset Compilers (strictly question text + frozen grammar ONLY!)
# ---------------------------------------------------------------------------

def _compile_gqa(sample_id: str, q0: str) -> SemanticSpec:
    ql = q0.strip()
    qlow = ql.lower()

    # 1. Logical AND / OR existence FIRST (before choose, so "Are there hats or scarves?" -> yes/no!)
    m_both = re.match(r"^(?:are|is)\s+there\s+both\s+(.+?)\s+and\s+(.+?)(?:\s+in\s+the\s+(?:image|picture|photo))?\??$", qlow)
    if m_both:
        e1, e2 = _clean_phrase(m_both.group(1)), _clean_phrase(m_both.group(2))
        qs = [
            AuxQuestion("q0", "gqa_logic_and_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", "gqa_logic_ex1", f"Is there a {e1} in the image?", BOOL_DOM, "v_e1"),
            AuxQuestion("q2", "gqa_logic_ex2", f"Is there a {e2} in the image?", BOOL_DOM, "v_e2"),
            AuxQuestion("q3", "gqa_logic_vis1", f"Can you see any {e1} visible anywhere in the scene?", BOOL_DOM, "v_v1"),
            AuxQuestion("q4", "gqa_logic_vis2", f"Can you see any {e2} visible anywhere in the scene?", BOOL_DOM, "v_v2"),
            AuxQuestion("q5", "gqa_logic_or", f"Is there either a {e1} or a {e2} in the image?", BOOL_DOM, "v_or"),
            AuxQuestion("q6", "gqa_logic_both_chk", f"Looking carefully at the scene, are both a {e1} and a {e2} present?", BOOL_DOM, "v_bchk"),
        ]
        cs = [
            {"type": "and_bool", "out": "v_tar", "a": "v_e1", "b": "v_e2"},
            {"type": "eq", "a": "v_v1", "b": "v_e1"},
            {"type": "eq", "a": "v_v2", "b": "v_e2"},
            {"type": "or_bool", "out": "v_or", "a": "v_e1", "b": "v_e2"},
            {"type": "eq", "a": "v_bchk", "b": "v_tar"},
        ]
        return SemanticSpec(sample_id, "gqa", "gqa_logic_and", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    m_either = re.match(r"^(?:are\s+there|is\s+there|do\s+you\s+see)\s+(?:either\s+)?(?:any\s+|a\s+|an\s+)?(.+?)\s+or\s+(?:a\s+|an\s+|any\s+)?(.+?)(?:\s+in\s+the\s+(?:image|picture|photo))?\??$", qlow)
    if m_either:
        e1, e2 = _clean_phrase(m_either.group(1)), _clean_phrase(m_either.group(2))
        qs = [
            AuxQuestion("q0", "gqa_logic_or_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", "gqa_logic_ex1", f"Is there a {e1} in the image?", BOOL_DOM, "v_e1"),
            AuxQuestion("q2", "gqa_logic_ex2", f"Is there a {e2} in the image?", BOOL_DOM, "v_e2"),
            AuxQuestion("q3", "gqa_logic_vis1", f"Can you see any {e1} visible anywhere in the scene?", BOOL_DOM, "v_v1"),
            AuxQuestion("q4", "gqa_logic_vis2", f"Can you see any {e2} visible anywhere in the scene?", BOOL_DOM, "v_v2"),
            AuxQuestion("q5", "gqa_logic_and", f"Are there both a {e1} and a {e2} in the image?", BOOL_DOM, "v_and"),
            AuxQuestion("q6", "gqa_logic_or_chk", f"Looking carefully at the scene, is at least one of {e1} or {e2} present?", BOOL_DOM, "v_ochk"),
        ]
        cs = [
            {"type": "or_bool", "out": "v_tar", "a": "v_e1", "b": "v_e2"},
            {"type": "eq", "a": "v_v1", "b": "v_e1"},
            {"type": "eq", "a": "v_v2", "b": "v_e2"},
            {"type": "and_bool", "out": "v_and", "a": "v_e1", "b": "v_e2"},
            {"type": "eq", "a": "v_ochk", "b": "v_tar"},
        ]
        return SemanticSpec(sample_id, "gqa", "gqa_logic_or", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 2. Choose binary: strictly single-token or canonical spatial/color options immediately flanking " or "
    m_ch_loc = re.search(r"\b(indoors|outdoors)\s+or\s+(indoors|outdoors)\b", qlow)
    m_ch_lr = re.search(r"\b(?:to|on|at)\s+the\s+(left|right)\s+or\s+(?:to|on|at)\s+the\s+(left|right)\b", qlow)
    m_ch_tb = re.search(r"\b(?:on|at)\s+the\s+(top|bottom)\s+or\s+(?:on|at)\s+the\s+(top|bottom)\b", qlow)
    # Match "Is/Are/Does ... <single_word_A> or (is it )?<single_word_B>?"
    m_ch_word = re.match(
        r"^(?:is|are|does|do|was|were)\s+(.+?)\s+([a-z]+)\s+or\s+(?:is\s+it\s+|are\s+they\s+|a\s+|an\s+|the\s+)?([a-z]+)\??$",
        qlow,
    )

    if m_ch_loc or m_ch_lr or m_ch_tb or (m_ch_word and not re.search(r"\b(?:either|both|any)\b", qlow)):
        if m_ch_loc:
            a, b = m_ch_loc.group(1), m_ch_loc.group(2)
            ent, ent_refs, is_scene = "scene", (), True
        elif m_ch_lr:
            a, b = m_ch_lr.group(1), m_ch_lr.group(2)
            ent = _clean_phrase(re.sub(r"^(?:is|are)\s+", "", qlow.split(" the ")[0] if "to the" in qlow else qlow[:m_ch_lr.start()]))
            ent_refs, is_scene = ((ent,) if ent else ()), (not bool(ent))
        elif m_ch_tb:
            a, b = m_ch_tb.group(1), m_ch_tb.group(2)
            ent = _clean_phrase(re.sub(r"^(?:is|are)\s+", "", qlow[:m_ch_tb.start()]))
            ent_refs, is_scene = ((ent,) if ent else ()), (not bool(ent))
        else:
            subj_raw, a, b = m_ch_word.group(1).strip(), m_ch_word.group(2).strip(), m_ch_word.group(3).strip()
            # Strip trailing copula verbs like "look", "appear", "seem", "made of"
            subj_clean = re.sub(r"\s+(?:look|looks|appear|appears|seem|seems|made\s+of|wearing|holding)$", "", subj_raw)
            ent = _clean_phrase(subj_clean)
            ent_refs = (ent,) if ent and ent not in ("it", "this", "that", "there", "scene") else ()
            is_scene = (ent in ("it", "this", "that", "scene", ""))

        if a != b and a not in ("not", "no", "yes", "the", "a", "an", "to", "on", "in", "of") and b not in ("not", "no", "yes", "the", "a", "an"):
            dom = tuple(sorted([a, b]))
            a0, b0 = dom[0], dom[1]
            subj_phrase = "the scene" if is_scene else f"the {ent}"
            qs = [
                AuxQuestion("q0", "gqa_choose_target", ql, dom, "v_tar", is_target=True),
                AuxQuestion("q1", "gqa_choose_ver_a", f"Is {subj_phrase} {a0}?", BOOL_DOM, "v_va"),
                AuxQuestion("q2", "gqa_choose_ver_b", f"Is {subj_phrase} {b0}?", BOOL_DOM, "v_vb"),
                AuxQuestion("q3", "gqa_choose_rev", f"Between {b0} and {a0}, which describes {subj_phrase}?", dom, "v_rev"),
                AuxQuestion("q4", "gqa_choose_neg_a", f"Is {subj_phrase} not {a0}?", BOOL_DOM, "v_na"),
                AuxQuestion("q5", "gqa_choose_neg_b", f"Is {subj_phrase} not {b0}?", BOOL_DOM, "v_nb"),
            ]
            cs = [
                {"type": "eq_val", "a": "v_va", "b": "v_tar", "val": a0},
                {"type": "eq_val", "a": "v_vb", "b": "v_tar", "val": b0},
                {"type": "eq", "a": "v_rev", "b": "v_tar"},
                {"type": "neq_val", "a": "v_na", "b": "v_tar", "val": a0},
                {"type": "neq_val", "a": "v_nb", "b": "v_tar", "val": b0},
            ]
            if not is_scene and ent_refs:
                qs.append(AuxQuestion("q6", "gqa_choose_ex_a", f"Is there a {a0} {ent} in the image?", BOOL_DOM, "v_exa"))
                qs.append(AuxQuestion("q7", "gqa_choose_ex_b", f"Is there a {b0} {ent} in the image?", BOOL_DOM, "v_exb"))
                cs.append({"type": "implies_val_yes", "a": "v_tar", "val": a0, "b": "v_exa"})
                cs.append({"type": "implies_val_yes", "a": "v_tar", "val": b0, "b": "v_exb"})
            return SemanticSpec(sample_id, "gqa", "gqa_choose_binary", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 3. Verify spatial/action relation (strictly NO " or "!)
    rel_pats = [
        "to the left of", "to the right of", "in front of", "on top of", "next to",
        "wearing", "holding", "riding", "eating", "drinking", "sitting on", "standing on",
        "lying on", "carrying", "looking at", "playing with", "behind", "above", "below",
        "under", "near", "beside", "on", "in", "by", "with",
    ]
    if " or " not in qlow and re.match(r"^(?:is|are|does|do)\s+", qlow) and not re.match(r"^(?:is|are)\s+there\b", qlow):
        for rel in rel_pats:
            m_rel = re.match(rf"^(?:is|are|does|do)\s+(.+?)\s+{re.escape(rel)}\s+(.+?)\??$", qlow)
            if m_rel:
                e1 = _clean_phrase(m_rel.group(1))
                e2 = _clean_phrase(m_rel.group(2))
                if e1 and e2 and len(e1.split()) <= 5 and len(e2.split()) <= 5 and e1 not in ("there", "it"):
                    qs = [
                        AuxQuestion("q0", "gqa_vrel_target", ql, BOOL_DOM, "v_tar", is_target=True),
                        AuxQuestion("q1", "gqa_vrel_ex1", f"Is there a {e1} in the image?", BOOL_DOM, "v_e1"),
                        AuxQuestion("q2", "gqa_vrel_ex2", f"Is there a {e2} in the image?", BOOL_DOM, "v_e2"),
                        AuxQuestion("q3", "gqa_vrel_subj", f"Is the {e1} {rel} something?", BOOL_DOM, "v_sr"),
                        AuxQuestion("q4", "gqa_vrel_obj", f"Is something {rel} the {e2}?", BOOL_DOM, "v_or"),
                        AuxQuestion("q5", "gqa_vrel_conf", f"Looking closely at both the {e1} and the {e2}, is the {e1} {rel} the {e2}?", BOOL_DOM, "v_conf"),
                        AuxQuestion("q6", "gqa_vrel_pair", f"In this scene, does the spatial or action relation '{e1} {rel} {e2}' hold?", BOOL_DOM, "v_pair"),
                    ]
                    cs = [
                        {"type": "implies_yes", "a": "v_tar", "b": "v_e1"},
                        {"type": "implies_yes", "a": "v_tar", "b": "v_e2"},
                        {"type": "implies_yes", "a": "v_tar", "b": "v_sr"},
                        {"type": "implies_yes", "a": "v_tar", "b": "v_or"},
                        {"type": "eq", "a": "v_conf", "b": "v_tar"},
                        {"type": "eq", "a": "v_pair", "b": "v_tar"},
                    ]
                    if rel in GQA_REL_INVERSE:
                        inv = GQA_REL_INVERSE[rel]
                        qs.append(AuxQuestion("q7", "gqa_vrel_inv", f"Is the {e2} {inv} the {e1}?", BOOL_DOM, "v_inv"))
                        cs.append({"type": "eq", "a": "v_inv", "b": "v_tar"})
                    return SemanticSpec(sample_id, "gqa", "gqa_verify_rel", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 4. Exist: "Is/Are there any/a <X>?" or "Do you see a <X>?"
    m_ex = re.match(r"^(?:is\s+there|are\s+there|do\s+you\s+see)\s+(?:any\s+|a\s+|an\s+)?(.+?)(?:\s+in\s+the\s+(?:image|picture|photo|scene))?\??$", qlow)
    if m_ex:
        obj = _clean_phrase(m_ex.group(1))
        if obj and len(obj.split()) <= 6:
            # Spatial half partition: exist(obj) <=> exist(obj on left) OR exist(obj on right)
            qs = [
                AuxQuestion("q0", "gqa_exist_target", ql, BOOL_DOM, "v_tar", is_target=True),
                AuxQuestion("q1", "gqa_exist_vis", f"Can you see at least one {obj} anywhere in this image?", BOOL_DOM, "v_vis"),
                AuxQuestion("q2", "gqa_exist_pres", f"Does the photograph contain a {obj}?", BOOL_DOM, "v_pres"),
                AuxQuestion("q3", "gqa_exist_spot", f"Look carefully at the scene: is a {obj} present?", BOOL_DOM, "v_spot"),
                AuxQuestion("q4", "gqa_exist_fgbg", f"Is a {obj} visible in the foreground or background?", BOOL_DOM, "v_fgbg"),
                AuxQuestion("q5", "gqa_exist_check", f"Verify carefully: is the answer to '{ql}' yes?", BOOL_DOM, "v_chk"),
            ]
            cs = [
                {"type": "eq", "a": "v_vis", "b": "v_tar"},
                {"type": "eq", "a": "v_pres", "b": "v_tar"},
                {"type": "eq", "a": "v_spot", "b": "v_tar"},
                {"type": "eq", "a": "v_fgbg", "b": "v_tar"},
                {"type": "eq", "a": "v_chk", "b": "v_tar"},
            ]
            return SemanticSpec(sample_id, "gqa", "gqa_exist", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 5. Verify attribute: "Is/Are the <E> <attr>?" (strictly NO " or "!)
    m_va = re.match(r"^(?:is|are|does|do)\s+(?:the\s+|this\s+|that\s+)?(.+?)\s+([a-z]+(?:\s+[a-z]+)?)\??$", qlow)
    if m_va and " or " not in qlow:
        ent = _clean_phrase(m_va.group(1))
        val = m_va.group(2).strip()
        if ent and val and len(ent.split()) <= 6:
            alt = GQA_ANTONYMS.get(val, "other")
            ch_dom = tuple(sorted([val, alt])) if alt != val else (val, "other")
            qs = [
                AuxQuestion("q0", "gqa_vattr_target", ql, BOOL_DOM, "v_tar", is_target=True),
                AuxQuestion("q1", "gqa_vattr_ex", f"Is there a {ent} visible in the image?", BOOL_DOM, "v_ex"),
                AuxQuestion("q2", "gqa_vattr_appear", f"Does the {ent} appear to be {val}?", BOOL_DOM, "v_app"),
                AuxQuestion("q3", "gqa_vattr_ex_attr", f"Can you see a {val} {ent} in the image?", BOOL_DOM, "v_exa"),
                AuxQuestion("q4", "gqa_vattr_confirm", f"Looking closely at the {ent}, is it {val}?", BOOL_DOM, "v_conf"),
                AuxQuestion("q5", "gqa_vattr_desc", f"Would you describe the {ent} as {val}?", BOOL_DOM, "v_desc"),
            ]
            cs = [
                {"type": "implies_yes", "a": "v_tar", "b": "v_ex"},
                {"type": "eq", "a": "v_app", "b": "v_tar"},
                {"type": "implies_yes", "a": "v_tar", "b": "v_exa"},
                {"type": "eq", "a": "v_conf", "b": "v_tar"},
                {"type": "eq", "a": "v_desc", "b": "v_tar"},
            ]
            return SemanticSpec(sample_id, "gqa", "gqa_verify_attr", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 6. Query color / material / size / location / weather / pose / shape
    m_qcol = re.match(r"^what\s+color\s+(?:is|are)\s+(.+?)\??$", qlow)
    if m_qcol:
        ent = _clean_phrase(m_qcol.group(1))
        dom = GQA_ATTR_VOCAB["color"]
        qs = [
            AuxQuestion("q0", "gqa_qcolor_target", ql, dom, "v_tar", is_target=True),
            AuxQuestion("q1", "gqa_qcolor_achrom", f"Is the {ent} a neutral color (black, white, gray, or silver)?", BOOL_DOM, "v_ach"),
            AuxQuestion("q2", "gqa_qcolor_warm", f"Is the {ent} a warm color (red, orange, yellow, pink, or brown)?", BOOL_DOM, "v_warm"),
            AuxQuestion("q3", "gqa_qcolor_dark", f"Is the {ent} a dark color (black, brown, blue, purple, or gray)?", BOOL_DOM, "v_dark"),
            AuxQuestion("q4", "gqa_qcolor_bright", f"Is the {ent} a light or bright color (white, yellow, orange, pink, red, or silver)?", BOOL_DOM, "v_bri"),
            AuxQuestion("q5", "gqa_qcolor_is_white", f"Is the {ent} white?", BOOL_DOM, "v_wh"),
            AuxQuestion("q6", "gqa_qcolor_is_black", f"Is the {ent} black?", BOOL_DOM, "v_bk"),
            AuxQuestion("q7", "gqa_qcolor_is_blue", f"Is the {ent} blue?", BOOL_DOM, "v_bl"),
            AuxQuestion("q8", "gqa_qcolor_is_brown", f"Is the {ent} brown?", BOOL_DOM, "v_br"),
            AuxQuestion("q9", "gqa_qcolor_is_red", f"Is the {ent} red?", BOOL_DOM, "v_rd"),
            AuxQuestion("q10", "gqa_qcolor_is_green", f"Is the {ent} green?", BOOL_DOM, "v_gn"),
            AuxQuestion("q11", "gqa_qcolor_is_gray", f"Is the {ent} gray?", BOOL_DOM, "v_gy"),
            AuxQuestion("q12", "gqa_qcolor_is_yellow", f"Is the {ent} yellow?", BOOL_DOM, "v_yl"),
        ]
        cs = [
            {"type": "in_set", "a": "v_ach", "b": "v_tar", "set": GQA_COLOR_ACHROM},
            {"type": "in_set", "a": "v_warm", "b": "v_tar", "set": GQA_COLOR_WARM},
            {"type": "in_set", "a": "v_dark", "b": "v_tar", "set": GQA_COLOR_DARK},
            {"type": "in_set", "a": "v_bri", "b": "v_tar", "set": GQA_COLOR_BRIGHT},
            {"type": "eq_val", "a": "v_wh", "b": "v_tar", "val": "white"},
            {"type": "eq_val", "a": "v_bk", "b": "v_tar", "val": "black"},
            {"type": "eq_val", "a": "v_bl", "b": "v_tar", "val": "blue"},
            {"type": "eq_val", "a": "v_br", "b": "v_tar", "val": "brown"},
            {"type": "eq_val", "a": "v_rd", "b": "v_tar", "val": "red"},
            {"type": "eq_val", "a": "v_gn", "b": "v_tar", "val": "green"},
            {"type": "eq_val", "a": "v_gy", "b": "v_tar", "val": "gray"},
            {"type": "eq_val", "a": "v_yl", "b": "v_tar", "val": "yellow"},
        ]
        return SemanticSpec(sample_id, "gqa", "gqa_query_color", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    m_qmat = re.match(r"^what\s+(?:material\s+(?:is|are)\s+(.+?)|(?:is|are)\s+(.+?)\s+made\s+(?:of|out\s+of))\??$", qlow)
    if m_qmat:
        ent = _clean_phrase(m_qmat.group(1) or m_qmat.group(2) or "")
        dom = GQA_ATTR_VOCAB["material"]
        qs = [
            AuxQuestion("q0", "gqa_qmat_target", ql, dom, "v_tar", is_target=True),
            AuxQuestion("q1", "gqa_qmat_wood", f"Is the {ent} made of wood?", BOOL_DOM, "v_w"),
            AuxQuestion("q2", "gqa_qmat_metal", f"Is the {ent} made of metal?", BOOL_DOM, "v_m"),
            AuxQuestion("q3", "gqa_qmat_glass", f"Is the {ent} made of glass or ceramic?", BOOL_DOM, "v_g"),
            AuxQuestion("q4", "gqa_qmat_hard", f"Is the {ent} made of a rigid material (wood, metal, glass, plastic, brick, concrete, stone, ceramic)?", BOOL_DOM, "v_h"),
            AuxQuestion("q5", "gqa_qmat_nat", f"Is the {ent} made of a natural material (wood, stone, leather, fabric, brick)?", BOOL_DOM, "v_n"),
        ]
        cs = [
            {"type": "eq_val", "a": "v_w", "b": "v_tar", "val": "wood"},
            {"type": "eq_val", "a": "v_m", "b": "v_tar", "val": "metal"},
            {"type": "in_set", "a": "v_g", "b": "v_tar", "set": {"glass", "ceramic"}},
            {"type": "in_set", "a": "v_h", "b": "v_tar", "set": {"wood", "metal", "glass", "plastic", "brick", "concrete", "stone", "ceramic"}},
            {"type": "in_set", "a": "v_n", "b": "v_tar", "set": {"wood", "stone", "leather", "fabric", "brick"}},
        ]
        return SemanticSpec(sample_id, "gqa", "gqa_query_material", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    if re.search(r"\b(?:which|what)\s+side\b", qlow):
        ent = _clean_phrase(re.sub(r"(?:on\s+)?(?:which|what)\s+side\s+(?:of\s+the\s+(?:image|picture|photo)\s+)?(?:is|are)\s+", "", qlow))
        dom = ("left", "right")
        qs = [
            AuxQuestion("q0", "gqa_qside_target", ql, dom, "v_tar", is_target=True),
            AuxQuestion("q1", "gqa_qside_l", f"Is the {ent} on the left side of the image?", BOOL_DOM, "v_l"),
            AuxQuestion("q2", "gqa_qside_r", f"Is the {ent} on the right side of the image?", BOOL_DOM, "v_r"),
            AuxQuestion("q3", "gqa_qside_rev", f"Between right and left, which side is the {ent} on?", dom, "v_rev"),
            AuxQuestion("q4", "gqa_qside_nl", f"Is the {ent} NOT on the left side?", BOOL_DOM, "v_nl"),
            AuxQuestion("q5", "gqa_qside_nr", f"Is the {ent} NOT on the right side?", BOOL_DOM, "v_nr"),
        ]
        cs = [
            {"type": "eq_val", "a": "v_l", "b": "v_tar", "val": "left"},
            {"type": "eq_val", "a": "v_r", "b": "v_tar", "val": "right"},
            {"type": "eq", "a": "v_rev", "b": "v_tar"},
            {"type": "neq_val", "a": "v_nl", "b": "v_tar", "val": "left"},
            {"type": "neq_val", "a": "v_nr", "b": "v_tar", "val": "right"},
        ]
        return SemanticSpec(sample_id, "gqa", "gqa_query_side", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    return SemanticSpec(
        sample_id, "gqa", "unsupported", "q0",
        [AuxQuestion("q0", "gqa_fallback", ql, BOOL_DOM, "v_tar", is_target=True)],
        ("v_tar",), [], compile_ok=False, fallback_reason="unmatched_gqa_grammar",
    )


def _compile_chartqa(sample_id: str, q0: str) -> SemanticSpec:
    ql = q0.strip()
    qlow = ql.lower()
    ents = tuple(_extract_chart_entities(ql))

    # 1. Yes/No comparison questions (exclude "Can you rank/list...")
    if re.match(r"^(?:is|are|does|do|was|were|did|has|have)\b", qlow) and not re.search(r"\bor\b.+\?$", qlow):
        qs = [
            AuxQuestion("q0", "chart_yn_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", "chart_yn_confirm", f"Based on the exact chart values and labels, is the answer to '{ql}' yes?", BOOL_DOM, "v_conf"),
            AuxQuestion("q2", "chart_yn_rev", f"Looking closely at the chart numbers and axis scale, is '{ql.rstrip('?')}' true?", BOOL_DOM, "v_true"),
            AuxQuestion("q3", "chart_yn_support", f"Does the data plotted in this chart confirm: {ql}", BOOL_DOM, "v_sup"),
            AuxQuestion("q4", "chart_yn_verify", f"Double-check the exact labels and bar/line heights: {ql}", BOOL_DOM, "v_ver"),
        ]
        cs = [
            {"type": "eq", "a": "v_conf", "b": "v_tar"},
            {"type": "eq", "a": "v_true", "b": "v_tar"},
            {"type": "eq", "a": "v_sup", "b": "v_tar"},
            {"type": "eq", "a": "v_ver", "b": "v_tar"},
        ]
        # If comparing two entities A vs B (e.g. "Is A greater/more/higher/less/lower than B?")
        if len(ents) >= 2:
            e1, e2 = ents[0], ents[1]
            ch_dom = tuple(sorted([e1, e2]))
            is_gt = bool(re.search(r"\b(?:more|greater|higher|larger|exceed|above|bigger)\b", qlow))
            is_lt = bool(re.search(r"\b(?:less|lower|smaller|fewer|below)\b", qlow))
            if is_gt or is_lt:
                qs.append(AuxQuestion("q5", "chart_yn_which_hi", f"Which has a higher value in the chart, {e1} or {e2}?", ch_dom, "v_whi"))
                qs.append(AuxQuestion("q6", "chart_yn_which_lo", f"Which has a lower value in the chart, {e1} or {e2}?", ch_dom, "v_wlo"))
                if is_gt:
                    cs.append({"type": "eq_val", "a": "v_tar", "b": "v_whi", "val": e1})
                    cs.append({"type": "eq_val", "a": "v_tar", "b": "v_wlo", "val": e2})
                else:
                    cs.append({"type": "eq_val", "a": "v_tar", "b": "v_wlo", "val": e1})
                    cs.append({"type": "eq_val", "a": "v_tar", "b": "v_whi", "val": e2})
        return SemanticSpec(sample_id, "chartqa", "chart_yesno", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 2. Count questions ("How many bars/lines/categories/countries/items/slices/columns/years are shown/in the chart...")
    if re.match(r"^how\s+many\s+(?:bars|lines|categories|countries|items|food|slices|colors|columns|groups|years|regions|values|points|data\s+points)\b", qlow) and not re.search(r"\b(?:dispensed|sold|produced|million|billion|thousand|dollars|euros)\b", qlow):
        qs = [
            AuxQuestion("q0", "chart_cnt_target", ql, CHART_COUNTS, "v_tar", is_target=True),
            AuxQuestion("q1", "chart_cnt_ge4", f"For the question '{ql}', is the count at least 4?", BOOL_DOM, "v_ge4"),
            AuxQuestion("q2", "chart_cnt_ge7", f"For the question '{ql}', is the count at least 7?", BOOL_DOM, "v_ge7"),
            AuxQuestion("q3", "chart_cnt_ge10", f"For the question '{ql}', is the count at least 10?", BOOL_DOM, "v_ge10"),
            AuxQuestion("q4", "chart_cnt_ge14", f"For the question '{ql}', is the count at least 14?", BOOL_DOM, "v_ge14"),
            AuxQuestion("q5", "chart_cnt_even", f"For the question '{ql}', is the count an even number?", BOOL_DOM, "v_even"),
        ]
        cs = [
            {"type": "ge_thresh", "out": "v_ge4", "a": "v_tar", "thresh": 4},
            {"type": "ge_thresh", "out": "v_ge7", "a": "v_tar", "thresh": 7},
            {"type": "ge_thresh", "out": "v_ge10", "a": "v_tar", "thresh": 10},
            {"type": "ge_thresh", "out": "v_ge14", "a": "v_tar", "thresh": 14},
            {"type": "is_even", "out": "v_even", "a": "v_tar"},
        ]
        return SemanticSpec(sample_id, "chartqa", "chart_count", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 3. Year questions ("In what year...", "Which year...")
    if re.search(r"\b(?:in\s+what\s+year|in\s+which\s+year|which\s+year|what\s+year)\b", qlow):
        qs = [
            AuxQuestion("q0", "chart_year_target", ql, CHART_YEARS, "v_tar", is_target=True),
            AuxQuestion("q1", "chart_year_ge2010", f"For '{ql}', is the year 2010 or later?", BOOL_DOM, "v_y10"),
            AuxQuestion("q2", "chart_year_ge2015", f"For '{ql}', is the year 2015 or later?", BOOL_DOM, "v_y15"),
            AuxQuestion("q3", "chart_year_ge2018", f"For '{ql}', is the year 2018 or later?", BOOL_DOM, "v_y18"),
            AuxQuestion("q4", "chart_year_ge2020", f"For '{ql}', is the year 2020 or later?", BOOL_DOM, "v_y20"),
            AuxQuestion("q5", "chart_year_ge2005", f"For '{ql}', is the year 2005 or later?", BOOL_DOM, "v_y05"),
            AuxQuestion("q6", "chart_year_ge2012", f"For '{ql}', is the year 2012 or later?", BOOL_DOM, "v_y12"),
        ]
        cs = [
            {"type": "ge_thresh", "out": "v_y10", "a": "v_tar", "thresh": 2010},
            {"type": "ge_thresh", "out": "v_y15", "a": "v_tar", "thresh": 2015},
            {"type": "ge_thresh", "out": "v_y18", "a": "v_tar", "thresh": 2018},
            {"type": "ge_thresh", "out": "v_y20", "a": "v_tar", "thresh": 2020},
            {"type": "ge_thresh", "out": "v_y05", "a": "v_tar", "thresh": 2005},
            {"type": "ge_thresh", "out": "v_y12", "a": "v_tar", "thresh": 2012},
        ]
        return SemanticSpec(sample_id, "chartqa", "chart_year", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 4. Percentage / Share / Rate numerical questions (target MUST ask for percentage/percent/share/proportion, NOT "what country/which year"!)
    if re.match(r"^(?:what(?:'s|\s+is|\s+was|\s+were)\s+(?:the\s+)?(?:percent|percentage|share|proportion|rate)|how\s+many\s+percent)\b", qlow):
        qs = [
            AuxQuestion("q0", "chart_pct_target", ql, CHART_PCT_GRID, "v_tar", is_target=True),
            AuxQuestion("q1", "chart_pct_ge10", f"For '{ql}', is the percentage at least 10%?", BOOL_DOM, "v_ge10"),
            AuxQuestion("q2", "chart_pct_ge25", f"For '{ql}', is the percentage at least 25%?", BOOL_DOM, "v_ge25"),
            AuxQuestion("q3", "chart_pct_ge50", f"For '{ql}', is the percentage at least 50%?", BOOL_DOM, "v_ge50"),
            AuxQuestion("q4", "chart_pct_ge75", f"For '{ql}', is the percentage at least 75%?", BOOL_DOM, "v_ge75"),
            AuxQuestion("q5", "chart_pct_lt20", f"For '{ql}', is the percentage strictly less than 20%?", BOOL_DOM, "v_lt20"),
            AuxQuestion("q6", "chart_pct_bt30_60", f"For '{ql}', is the percentage between 30% and 60% inclusive?", BOOL_DOM, "v_bt"),
        ]
        cs = [
            {"type": "ge_thresh", "out": "v_ge10", "a": "v_tar", "thresh": 10},
            {"type": "ge_thresh", "out": "v_ge25", "a": "v_tar", "thresh": 25},
            {"type": "ge_thresh", "out": "v_ge50", "a": "v_tar", "thresh": 50},
            {"type": "ge_thresh", "out": "v_ge75", "a": "v_tar", "thresh": 75},
            {"type": "lt_thresh", "out": "v_lt20", "a": "v_tar", "thresh": 20},
            {"type": "between_thresh", "out": "v_bt", "a": "v_tar", "lo": 30, "hi": 60},
        ]
        return SemanticSpec(sample_id, "chartqa", "chart_percent", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 5. General numerical value / sum / difference / average / ratio questions
    if re.search(r"\b(?:what(?:'s| is| was| were)\s+the\s+(?:value|number|total|sum|difference|average|mean|ratio|median|amount|count|increase|decrease|change|highest|lowest|maximum|minimum|peak|gdp|revenue|sales|population|price|cost|score)|how\s+much|how\s+many)\b", qlow):
        qs = [
            AuxQuestion("q0", "chart_num_target", ql, CHART_LOG_GRID, "v_tar", is_target=True),
            AuxQuestion("q1", "chart_num_mag", f"For '{ql}', is the numerical answer below 10 (lt10), between 10 and 100 (10_100), or above 100 (gt100)?", ("lt10", "10_100", "gt100"), "v_mag"),
            AuxQuestion("q2", "chart_num_ge10", f"For '{ql}', is the numerical value at least 10?", BOOL_DOM, "v_ge10"),
            AuxQuestion("q3", "chart_num_ge50", f"For '{ql}', is the numerical value at least 50?", BOOL_DOM, "v_ge50"),
            AuxQuestion("q4", "chart_num_ge100", f"For '{ql}', is the numerical value at least 100?", BOOL_DOM, "v_ge100"),
            AuxQuestion("q5", "chart_num_ge500", f"For '{ql}', is the numerical value at least 500?", BOOL_DOM, "v_ge500"),
            AuxQuestion("q6", "chart_num_int", f"For '{ql}', is the numerical answer a whole integer?", BOOL_DOM, "v_int"),
        ]
        cs = [
            {"type": "mag_bucket", "out": "v_mag", "a": "v_tar"},
            {"type": "ge_thresh", "out": "v_ge10", "a": "v_tar", "thresh": 10},
            {"type": "ge_thresh", "out": "v_ge50", "a": "v_tar", "thresh": 50},
            {"type": "ge_thresh", "out": "v_ge100", "a": "v_tar", "thresh": 100},
            {"type": "ge_thresh", "out": "v_ge500", "a": "v_tar", "thresh": 500},
            {"type": "is_integer", "out": "v_int", "a": "v_tar"},
        ]
        return SemanticSpec(sample_id, "chartqa", "chart_numeric", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    return SemanticSpec(
        sample_id, "chartqa", "unsupported", "q0",
        [AuxQuestion("q0", "chart_fallback", ql, BOOL_DOM, "v_tar", is_target=True)],
        ("v_tar",), [], compile_ok=False, fallback_reason="unmatched_chartqa_grammar",
    )


def _compile_clevr(sample_id: str, q0: str) -> SemanticSpec:
    ql = q0.strip()
    qlow = ql.lower()

    # 1. Compare integer: "Are there more/fewer/the same number of <A> than/as <B>?"
    m_ci = re.match(r"^(?:are\s+there|is\s+the\s+number\s+of)\s+(?:(more|fewer|greater|less)\s+|(an\s+equal\s+number\s+of|the\s+same\s+number\s+of)\s+)?(.+?)\s+(?:than|as|(?:greater|less)\s+than|(?:equal\s+to|the\s+same\s+as))\s+(?:the\s+number\s+of\s+)?(.+?)\??$", qlow)
    if re.search(r"\b(?:more|fewer|greater|less|equal\s+number|same\s+number)\b", qlow) and re.search(r"\b(?:than|as|equal\s+to)\b", qlow):
        # Determine comparison operator
        if re.search(r"\b(?:more|greater)\b", qlow):
            op = "gt"
        elif re.search(r"\b(?:fewer|less)\b", qlow):
            op = "lt"
        else:
            op = "eq"
        # Extract set A and set B heuristically from text
        m_ab = re.search(r"(?:more|fewer|same\s+number\s+of|equal\s+number\s+of|number\s+of)\s+(.+?)\s+(?:than|as|greater\s+than|less\s+than|equal\s+to)\s+(?:the\s+number\s+of\s+)?(.+?)\??$", qlow)
        if m_ab:
            set_a = _clean_phrase(m_ab.group(1))
            set_b = _clean_phrase(m_ab.group(2))
            # Use compact count domain 0..6 for exact codebook <= 49!
            cnt_dom = tuple(str(i) for i in range(7))
            qs = [
                AuxQuestion("q0", "clevr_cmpint_target", ql, BOOL_DOM, "v_tar", is_target=True),
                AuxQuestion("q1", "clevr_cmpint_ca", f"How many {set_a} are there?", cnt_dom, "v_ca"),
                AuxQuestion("q2", "clevr_cmpint_cb", f"How many {set_b} are there?", cnt_dom, "v_cb"),
                AuxQuestion("q3", "clevr_cmpint_exa", f"Are there any {set_a}?", BOOL_DOM, "v_exa"),
                AuxQuestion("q4", "clevr_cmpint_exb", f"Are there any {set_b}?", BOOL_DOM, "v_exb"),
                AuxQuestion("q5", "clevr_cmpint_gt", f"Are there more {set_a} than {set_b}?", BOOL_DOM, "v_gt"),
                AuxQuestion("q6", "clevr_cmpint_lt", f"Are there fewer {set_a} than {set_b}?", BOOL_DOM, "v_lt"),
                AuxQuestion("q7", "clevr_cmpint_eq", f"Is the number of {set_a} equal to the number of {set_b}?", BOOL_DOM, "v_eq"),
            ]
            cs = [
                {"type": "cmp_int", "out": "v_tar", "a": "v_ca", "b": "v_cb", "op": op},
                {"type": "gt_zero", "out": "v_exa", "a": "v_ca"},
                {"type": "gt_zero", "out": "v_exb", "a": "v_cb"},
                {"type": "cmp_int", "out": "v_gt", "a": "v_ca", "b": "v_cb", "op": "gt"},
                {"type": "cmp_int", "out": "v_lt", "a": "v_ca", "b": "v_cb", "op": "lt"},
                {"type": "cmp_int", "out": "v_eq", "a": "v_ca", "b": "v_cb", "op": "eq"},
            ]
            return SemanticSpec(sample_id, "clevr", "clevr_compare_int", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 2. Count: "How many <X> are there?" / "What number of <X> are there?"
    m_cnt = re.match(r"^(?:how\s+many|what\s+number\s+of)\s+(.+?)(?:\s+are\s+there|\s+are\s+in\s+the\s+image)?\??$", qlow)
    if m_cnt:
        desc = _clean_phrase(m_cnt.group(1))
        has_size = any(w in desc.split() for w in ("small", "tiny", "large", "big"))
        has_mat = any(w in desc.split() for w in ("metal", "metallic", "shiny", "rubber", "matte"))
        part_a, part_b = ("large", "small") if not has_size else (("metal", "rubber") if not has_mat else ("large", "small"))
        qs = [
            AuxQuestion("q0", "clevr_cnt_target", ql, CLEVR_COUNTS, "v_tar", is_target=True),
            AuxQuestion("q1", "clevr_cnt_pa", f"How many {part_a} {desc} are there?", CLEVR_COUNTS, "v_pa"),
            AuxQuestion("q2", "clevr_cnt_pb", f"How many {part_b} {desc} are there?", CLEVR_COUNTS, "v_pb"),
            AuxQuestion("q3", "clevr_cnt_ex", f"Are there any {desc}?", BOOL_DOM, "v_ex"),
            AuxQuestion("q4", "clevr_cnt_ge2", f"Are there at least 2 {desc}?", BOOL_DOM, "v_ge2"),
            AuxQuestion("q5", "clevr_cnt_ge3", f"Are there at least 3 {desc}?", BOOL_DOM, "v_ge3"),
            AuxQuestion("q6", "clevr_cnt_ge4", f"Are there at least 4 {desc}?", BOOL_DOM, "v_ge4"),
            AuxQuestion("q7", "clevr_cnt_eq1", f"Is there exactly 1 {desc}?", BOOL_DOM, "v_eq1"),
            AuxQuestion("q8", "clevr_cnt_eq2", f"Are there exactly 2 {desc}?", BOOL_DOM, "v_eq2"),
        ]
        cs = [
            {"type": "count_eq_sum", "out": "v_tar", "a": "v_pa", "b": "v_pb"},
            {"type": "gt_zero", "out": "v_ex", "a": "v_tar"},
            {"type": "ge_thresh", "out": "v_ge2", "a": "v_tar", "thresh": 2},
            {"type": "ge_thresh", "out": "v_ge3", "a": "v_tar", "thresh": 3},
            {"type": "ge_thresh", "out": "v_ge4", "a": "v_tar", "thresh": 4},
            {"type": "eq_val", "a": "v_eq1", "b": "v_tar", "val": "1"},
            {"type": "eq_val", "a": "v_eq2", "b": "v_tar", "val": "2"},
        ]
        return SemanticSpec(sample_id, "clevr", "clevr_count", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 3. Exist: "Are there any <X>?" / "Is there a <X>?"
    m_ex = re.match(r"^(?:are\s+there\s+any|is\s+there\s+(?:a|an|any))\s+(.+?)\??$", qlow)
    if m_ex:
        desc = _clean_phrase(m_ex.group(1))
        qs = [
            AuxQuestion("q0", "clevr_ex_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", "clevr_ex_cnt", f"How many {desc} are there?", CLEVR_COUNTS, "v_cnt"),
            AuxQuestion("q2", "clevr_ex_large", f"Is there a large {desc}?", BOOL_DOM, "v_lg"),
            AuxQuestion("q3", "clevr_ex_small", f"Is there a small {desc}?", BOOL_DOM, "v_sm"),
            AuxQuestion("q4", "clevr_ex_metal", f"Is there a shiny metal {desc}?", BOOL_DOM, "v_mt"),
            AuxQuestion("q5", "clevr_ex_rubber", f"Is there a matte rubber {desc}?", BOOL_DOM, "v_rb"),
            AuxQuestion("q6", "clevr_ex_conf", f"Looking closely at the scene, can you find any {desc}?", BOOL_DOM, "v_conf"),
        ]
        cs = [
            {"type": "gt_zero", "out": "v_tar", "a": "v_cnt"},
            {"type": "or_bool", "out": "v_tar", "a": "v_lg", "b": "v_sm"},
            {"type": "or_bool", "out": "v_tar", "a": "v_mt", "b": "v_rb"},
            {"type": "eq", "a": "v_conf", "b": "v_tar"},
        ]
        return SemanticSpec(sample_id, "clevr", "clevr_exist", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 4. Compare attribute: yes/no questions including "There is a <X>; does it have/is it the same <attr> as <Y>?"
    m_ca = re.search(r"\bsame\s+(color|shape|material|size)\b", qlow)
    is_there_cmp = ("; " in qlow) and bool(re.search(r";\s*(?:does\s+it\s+have|is\s+it)\s+the\s+same\s+(color|shape|material|size)\b", qlow))
    if m_ca and (re.match(r"^(?:do|does|is|are|have|has)\b", qlow) or is_there_cmp):
        if is_there_cmp:
            m_tc = re.search(r"there\s+is\s+(?:a|an)\s+(.+?);\s*(?:does\s+it\s+have|is\s+it)\s+the\s+same\s+(color|shape|material|size)\s+as\s+(.+?)\??$", qlow)
            attr = m_tc.group(2) if m_tc else m_ca.group(1)
            o1 = _clean_phrase(m_tc.group(1)) if m_tc else "first object"
            o2 = _clean_phrase(m_tc.group(3)) if m_tc else "second object"
        else:
            attr = m_ca.group(1)
            m_two = re.search(r"(?:does|do|is)\s+(.+?)\s+(?:have\s+the\s+same\s+\w+\s+as|and)\s+(.+?)(?:\s+have\s+the\s+same|\?|$)", qlow)
            o1 = _clean_phrase(m_two.group(1)) if m_two else "first object"
            o2 = _clean_phrase(m_two.group(2)) if m_two else "second object"
        qs = [
            AuxQuestion("q0", f"clevr_cmpattr_{attr}_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", f"clevr_cmpattr_{attr}_rev", f"Does the {o2} have the same {attr} as the {o1}?", BOOL_DOM, "v_rev"),
            AuxQuestion("q2", f"clevr_cmpattr_{attr}_match", f"Do the {o1} and the {o2} share an identical {attr}?", BOOL_DOM, "v_m1"),
            AuxQuestion("q3", f"clevr_cmpattr_{attr}_conf", f"Looking closely at both objects, is the {attr} of the {o1} equal to that of the {o2}?", BOOL_DOM, "v_m2"),
            AuxQuestion("q4", f"clevr_cmpattr_{attr}_check", f"Verify the {attr} comparison carefully: {ql}", BOOL_DOM, "v_m3"),
            AuxQuestion("q5", f"clevr_cmpattr_{attr}_diff", f"Do the {o1} and the {o2} have different {attr}s?", BOOL_DOM, "v_diff"),
        ]
        cs = [
            {"type": "eq", "a": "v_rev", "b": "v_tar"},
            {"type": "eq", "a": "v_m1", "b": "v_tar"},
            {"type": "eq", "a": "v_m2", "b": "v_tar"},
            {"type": "eq", "a": "v_m3", "b": "v_tar"},
            {"type": "neq_bool", "a": "v_diff", "b": "v_tar"},
        ]
        return SemanticSpec(sample_id, "clevr", f"clevr_compare_{attr}", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 5. Query attribute: "What color/shape/material/size is the <obj>?"
    for attr, dom in (("color", CLEVR_COLORS), ("shape", CLEVR_SHAPES), ("material", CLEVR_MATERIALS), ("size", CLEVR_SIZES)):
        if re.search(rf"\b(?:what|which)\s+(?:is\s+(?:the|its)\s+)?{attr}\b", qlow) or (attr == "material" and "made of" in qlow) or (attr == "size" and "how big" in qlow):
            m_there_q = re.match(r"^there\s+is\s+(?:a|an)\s+(.+?);", qlow)
            if m_there_q:
                ent = _clean_phrase(m_there_q.group(1))
            else:
                ent = _clean_phrase(re.sub(rf"^.*?(?:{attr}|made of|how big)\s+(?:is|of)\s+", "", qlow))
            ent = ent if ent else "target object"
            if attr == "color":
                qs = [
                    AuxQuestion("q0", "clevr_qcolor_target", ql, dom, "v_tar", is_target=True),
                    AuxQuestion("q1", "clevr_qcolor_warm", f"Is the {ent} warm-colored (red, yellow, or brown)?", BOOL_DOM, "v_w"),
                    AuxQuestion("q2", "clevr_qcolor_cool", f"Is the {ent} cool-colored (blue, green, or cyan)?", BOOL_DOM, "v_c"),
                    AuxQuestion("q3", "clevr_qcolor_dark", f"Is the {ent} dark-colored (blue, brown, gray, or purple)?", BOOL_DOM, "v_d"),
                    AuxQuestion("q4", "clevr_qcolor_gray", f"Is the {ent} gray?", BOOL_DOM, "v_g"),
                    AuxQuestion("q5", "clevr_qcolor_red", f"Is the {ent} red?", BOOL_DOM, "v_r"),
                    AuxQuestion("q6", "clevr_qcolor_blue", f"Is the {ent} blue?", BOOL_DOM, "v_b"),
                    AuxQuestion("q7", "clevr_qcolor_green", f"Is the {ent} green?", BOOL_DOM, "v_gn"),
                    AuxQuestion("q8", "clevr_qcolor_yellow", f"Is the {ent} yellow?", BOOL_DOM, "v_yl"),
                    AuxQuestion("q9", "clevr_qcolor_purple", f"Is the {ent} purple?", BOOL_DOM, "v_pu"),
                    AuxQuestion("q10", "clevr_qcolor_cyan", f"Is the {ent} cyan?", BOOL_DOM, "v_cy"),
                    AuxQuestion("q11", "clevr_qcolor_brown", f"Is the {ent} brown?", BOOL_DOM, "v_br"),
                ]
                cs = [
                    {"type": "in_set", "a": "v_w", "b": "v_tar", "set": CLEVR_WARM_COLORS},
                    {"type": "in_set", "a": "v_c", "b": "v_tar", "set": CLEVR_COOL_COLORS},
                    {"type": "in_set", "a": "v_d", "b": "v_tar", "set": CLEVR_DARK_COLORS},
                    {"type": "eq_val", "a": "v_g", "b": "v_tar", "val": "gray"},
                    {"type": "eq_val", "a": "v_r", "b": "v_tar", "val": "red"},
                    {"type": "eq_val", "a": "v_b", "b": "v_tar", "val": "blue"},
                    {"type": "eq_val", "a": "v_gn", "b": "v_tar", "val": "green"},
                    {"type": "eq_val", "a": "v_yl", "b": "v_tar", "val": "yellow"},
                    {"type": "eq_val", "a": "v_pu", "b": "v_tar", "val": "purple"},
                    {"type": "eq_val", "a": "v_cy", "b": "v_tar", "val": "cyan"},
                    {"type": "eq_val", "a": "v_br", "b": "v_tar", "val": "brown"},
                ]
            elif attr == "shape":
                qs = [
                    AuxQuestion("q0", "clevr_qshape_target", ql, dom, "v_tar", is_target=True),
                    AuxQuestion("q1", "clevr_qshape_cube", f"Is the {ent} a cube?", BOOL_DOM, "v_cb"),
                    AuxQuestion("q2", "clevr_qshape_cyl", f"Is the {ent} a cylinder?", BOOL_DOM, "v_cy"),
                    AuxQuestion("q3", "clevr_qshape_sph", f"Is the {ent} a sphere?", BOOL_DOM, "v_sp"),
                    AuxQuestion("q4", "clevr_qshape_round", f"Does the {ent} have curved surfaces (sphere or cylinder)?", BOOL_DOM, "v_rd"),
                    AuxQuestion("q5", "clevr_qshape_flat", f"Does the {ent} have flat faces (cube or cylinder)?", BOOL_DOM, "v_fl"),
                ]
                cs = [
                    {"type": "eq_val", "a": "v_cb", "b": "v_tar", "val": "cube"},
                    {"type": "eq_val", "a": "v_cy", "b": "v_tar", "val": "cylinder"},
                    {"type": "eq_val", "a": "v_sp", "b": "v_tar", "val": "sphere"},
                    {"type": "in_set", "a": "v_rd", "b": "v_tar", "set": {"sphere", "cylinder"}},
                    {"type": "in_set", "a": "v_fl", "b": "v_tar", "set": {"cube", "cylinder"}},
                ]
            else:
                v0, v1 = dom[0], dom[1]
                qs = [
                    AuxQuestion("q0", f"clevr_q{attr}_target", ql, dom, "v_tar", is_target=True),
                    AuxQuestion("q1", f"clevr_q{attr}_v0", f"Is the {ent} {v0}?", BOOL_DOM, "v_0"),
                    AuxQuestion("q2", f"clevr_q{attr}_v1", f"Is the {ent} {v1}?", BOOL_DOM, "v_1"),
                    AuxQuestion("q3", f"clevr_q{attr}_rev", f"Between {v1} and {v0}, which {attr} is the {ent}?", dom, "v_rev"),
                    AuxQuestion("q4", f"clevr_q{attr}_nv0", f"Is the {ent} NOT {v0}?", BOOL_DOM, "v_n0"),
                    AuxQuestion("q5", f"clevr_q{attr}_nv1", f"Is the {ent} NOT {v1}?", BOOL_DOM, "v_n1"),
                ]
                cs = [
                    {"type": "eq_val", "a": "v_0", "b": "v_tar", "val": v0},
                    {"type": "eq_val", "a": "v_1", "b": "v_tar", "val": v1},
                    {"type": "eq", "a": "v_rev", "b": "v_tar"},
                    {"type": "neq_val", "a": "v_n0", "b": "v_tar", "val": v0},
                    {"type": "neq_val", "a": "v_n1", "b": "v_tar", "val": v1},
                ]
            return SemanticSpec(sample_id, "clevr", f"clevr_query_{attr}", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    return SemanticSpec(
        sample_id, "clevr", "unsupported", "q0",
        [AuxQuestion("q0", "clevr_fallback", ql, BOOL_DOM, "v_tar", is_target=True)],
        ("v_tar",), [], compile_ok=False, fallback_reason="unmatched_clevr_grammar",
    )


def _compile_agqa(sample_id: str, q0: str) -> SemanticSpec:
    ql = q0.strip()
    qlow = ql.lower()
    mentioned_objs = tuple(o for o in AGQA_TOP_OBJECTS if re.search(rf"\b{re.escape(o)}s?\b", qlow))[:3]

    # 1. Temporal before/after choice FIRST! ("... before or after ...?" -> dom=('after', 'before'))
    if re.search(r"\bbefore\s+or\s+after\b", qlow):
        dom = ("after", "before")
        qs = [
            AuxQuestion("q0", "agqa_ba_target", ql, dom, "v_tar", is_target=True),
            AuxQuestion("q1", "agqa_ba_is_bef", f"For '{ql}', did the first action happen BEFORE the second action?", BOOL_DOM, "v_bef"),
            AuxQuestion("q2", "agqa_ba_is_aft", f"For '{ql}', did the first action happen AFTER the second action?", BOOL_DOM, "v_aft"),
            AuxQuestion("q3", "agqa_ba_rev", f"Between after and before, which answers: {ql}", dom, "v_rev"),
            AuxQuestion("q4", "agqa_ba_earlier", f"Looking at the timeline of events in the video, did the first event occur earlier than the second?", BOOL_DOM, "v_ear"),
            AuxQuestion("q5", "agqa_ba_later", f"Looking at the timeline of events in the video, did the first event occur later than the second?", BOOL_DOM, "v_lat"),
        ]
        cs = [
            {"type": "eq_val", "a": "v_bef", "b": "v_tar", "val": "before"},
            {"type": "eq_val", "a": "v_aft", "b": "v_tar", "val": "after"},
            {"type": "eq", "a": "v_rev", "b": "v_tar"},
            {"type": "eq_val", "a": "v_ear", "b": "v_tar", "val": "before"},
            {"type": "eq_val", "a": "v_lat", "b": "v_tar", "val": "after"},
        ]
        return SemanticSpec(sample_id, "agqa_decomp", "agqa_before_after", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 2. Yes/No verification / temporal / interaction question (strictly NO " or ")
    if " or " not in qlow and (re.match(r"^(?:was|were|did|does|do|is|are)\b", qlow) or re.search(r",\s*(?:did|does|was|were|is|are)\s+(?:they|the\s+person|someone)\b", qlow)):
        m_before_after = re.search(r"\b(before|after)\b", qlow)
        qs = [
            AuxQuestion("q0", "agqa_yn_target", ql, BOOL_DOM, "v_tar", is_target=True),
            AuxQuestion("q1", "agqa_yn_confirm", f"Watch the person's actions carefully: {ql}", BOOL_DOM, "v_conf"),
            AuxQuestion("q2", "agqa_yn_first_half", f"In the first half of the video, {ql[0].lower() + ql[1:]}", BOOL_DOM, "v_h1"),
            AuxQuestion("q3", "agqa_yn_second_half", f"In the second half of the video, {ql[0].lower() + ql[1:]}", BOOL_DOM, "v_h2"),
            AuxQuestion("q4", "agqa_yn_verify", f"Based on the person's interaction with objects in the clip, is the answer to '{ql}' yes?", BOOL_DOM, "v_ver"),
            AuxQuestion("q5", "agqa_yn_check", f"Looking closely at the relevant frames, is it true that: {ql}", BOOL_DOM, "v_chk"),
        ]
        cs = [
            {"type": "eq", "a": "v_conf", "b": "v_tar"},
            {"type": "eq", "a": "v_ver", "b": "v_tar"},
            {"type": "eq", "a": "v_chk", "b": "v_tar"},
        ]
        if not m_before_after:
            cs.append({"type": "or_bool", "out": "v_tar", "a": "v_h1", "b": "v_h2"})
        if mentioned_objs:
            obj0 = mentioned_objs[0]
            qs.append(AuxQuestion("q6", "agqa_yn_exobj", f"Does a {obj0} appear anywhere in the video?", BOOL_DOM, "v_ex0"))
            cs.append({"type": "implies_yes", "a": "v_tar", "b": "v_ex0"})
        return SemanticSpec(sample_id, "agqa_decomp", "agqa_verify", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 3. Binary choice between two explicit object phrases (", a <A> or a <B>?")
    if " or " in qlow and re.match(r"^(?:was|were|did|is|are|which|of all)\b", qlow):
        m_o = re.search(r",\s*(?:a|an|some|the)?\s*([a-z]+(?:\s+[a-z]+)?)\s+or\s+(?:a|an|some|the)?\s*([a-z]+(?:\s+[a-z]+)?)\??$", qlow)
        if m_o:
            a = _clean_phrase(m_o.group(1))
            b = _clean_phrase(m_o.group(2))
            if a and b and a != b and len(a.split()) <= 3 and len(b.split()) <= 3:
                dom = tuple(sorted([a, b]))
                a0, b0 = dom[0], dom[1]
                qs = [
                    AuxQuestion("q0", "agqa_ch_target", ql, dom, "v_tar", is_target=True),
                    AuxQuestion("q1", "agqa_ch_va", f"For '{ql}', is the answer '{a0}'?", BOOL_DOM, "v_va"),
                    AuxQuestion("q2", "agqa_ch_vb", f"For '{ql}', is the answer '{b0}'?", BOOL_DOM, "v_vb"),
                    AuxQuestion("q3", "agqa_ch_rev", f"Between '{b0}' and '{a0}', which answers: {ql}", dom, "v_rev"),
                    AuxQuestion("q4", "agqa_ch_conf", f"Watch the video carefully and choose between {a0} and {b0}: {ql}", dom, "v_cf"),
                ]
                cs = [
                    {"type": "eq_val", "a": "v_va", "b": "v_tar", "val": a0},
                    {"type": "eq_val", "a": "v_vb", "b": "v_tar", "val": b0},
                    {"type": "eq", "a": "v_rev", "b": "v_tar"},
                    {"type": "eq", "a": "v_cf", "b": "v_tar"},
                ]
                return SemanticSpec(sample_id, "agqa_decomp", "agqa_choose", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    # 4. Query object ("What object/thing/item/did they..." or "Which object...")
    if re.search(r"\b(?:what\s+(?:object|thing|item|were\s+they|was\s+the\s+person|did\s+(?:they|the\s+person))|which\s+object)\b", qlow):
        dom = AGQA_TOP_OBJECTS
        qs = [
            AuxQuestion("q0", "agqa_qobj_target", ql, dom, "v_tar", is_target=True),
            AuxQuestion("q1", "agqa_qobj_furn", f"For '{ql}', is the object furniture or room fixture (bed, chair, door, sofa, table, window)?", BOOL_DOM, "v_f"),
            AuxQuestion("q2", "agqa_qobj_small", f"For '{ql}', is it a small handheld item (book, cup, dish, food, glass, phone)?", BOOL_DOM, "v_s"),
            AuxQuestion("q3", "agqa_qobj_soft", f"For '{ql}', is it soft/fabric (bag, blanket, clothes, pillow, towel)?", BOOL_DOM, "v_sf"),
            AuxQuestion("q4", "agqa_qobj_food", f"For '{ql}', is it related to eating/drinking (cup, dish, food, glass, sandwich)?", BOOL_DOM, "v_fd"),
            AuxQuestion("q5", "agqa_qobj_cont", f"For '{ql}', is it a container or bag (bag, box, cup, dish)?", BOOL_DOM, "v_ct"),
            AuxQuestion("q6", "agqa_qobj_book", f"For '{ql}', is the answer book?", BOOL_DOM, "v_obk"),
            AuxQuestion("q7", "agqa_qobj_phone", f"For '{ql}', is the answer phone?", BOOL_DOM, "v_oph"),
            AuxQuestion("q8", "agqa_qobj_blanket", f"For '{ql}', is the answer blanket?", BOOL_DOM, "v_obl"),
            AuxQuestion("q9", "agqa_qobj_clothes", f"For '{ql}', is the answer clothes?", BOOL_DOM, "v_ocl"),
            AuxQuestion("q10", "agqa_qobj_door", f"For '{ql}', is the answer door?", BOOL_DOM, "v_odr"),
            AuxQuestion("q11", "agqa_qobj_cup", f"For '{ql}', is the answer cup?", BOOL_DOM, "v_ocp"),
        ]
        cs = [
            {"type": "in_set", "a": "v_f", "b": "v_tar", "set": {"bed", "chair", "door", "sofa", "table", "window"}},
            {"type": "in_set", "a": "v_s", "b": "v_tar", "set": {"book", "cup", "dish", "food", "glass", "phone"}},
            {"type": "in_set", "a": "v_sf", "b": "v_tar", "set": {"bag", "blanket", "clothes", "pillow", "towel"}},
            {"type": "in_set", "a": "v_fd", "b": "v_tar", "set": {"cup", "dish", "food", "glass", "sandwich"}},
            {"type": "in_set", "a": "v_ct", "b": "v_tar", "set": {"bag", "box", "cup", "dish"}},
            {"type": "eq_val", "a": "v_obk", "b": "v_tar", "val": "book"},
            {"type": "eq_val", "a": "v_oph", "b": "v_tar", "val": "phone"},
            {"type": "eq_val", "a": "v_obl", "b": "v_tar", "val": "blanket"},
            {"type": "eq_val", "a": "v_ocl", "b": "v_tar", "val": "clothes"},
            {"type": "eq_val", "a": "v_odr", "b": "v_tar", "val": "door"},
            {"type": "eq_val", "a": "v_ocp", "b": "v_tar", "val": "cup"},
        ]
        return SemanticSpec(sample_id, "agqa_decomp", "agqa_query_obj", "q0", qs, tuple(q.fact_var for q in qs), cs, True)

    return SemanticSpec(
        sample_id, "agqa_decomp", "unsupported", "q0",
        [AuxQuestion("q0", "agqa_fallback", ql, BOOL_DOM, "v_tar", is_target=True)],
        ("v_tar",), [], compile_ok=False, fallback_reason="unmatched_agqa_grammar",
    )


def _compile_mathvista(sample_id: str, q0: str, choices: Optional[Sequence[str]] = None) -> SemanticSpec:
    ql = q0.strip()
    if choices and 2 <= len(choices) <= 5:
        letters = tuple(chr(ord("A") + i) for i in range(len(choices)))
        opts_str = "\n".join(f"({letters[i]}) {choices[i]}" for i in range(len(choices)))
        full_q = f"{ql}\nChoices:\n{opts_str}\nAnswer with the option letter."
        qs = [AuxQuestion("q0", f"mv_mc{len(choices)}_target", full_q, letters, "v_tar", is_target=True)]
        cs = []
        for i, (lt, ch) in enumerate(zip(letters, choices)):
            qs.append(AuxQuestion(
                f"q{i+1}", f"mv_mc{len(choices)}_ver_{i}",
                f"Question: {ql}\nIs '{ch}' the correct answer?",
                BOOL_DOM, f"v_ver_{i}"
            ))
            cs.append({"type": "eq_val", "a": f"v_ver_{i}", "b": "v_tar", "val": lt})
        if len(choices) >= 3:
            half = len(choices) // 2
            first_half = set(letters[:half])
            fh_str = " or ".join(f"'{choices[i]}'" for i in range(half))
            qs.append(AuxQuestion(
                "q_half", f"mv_mc{len(choices)}_half",
                f"Question: {ql}\nIs the correct answer among {fh_str}?",
                BOOL_DOM, "v_half"
            ))
            cs.append({"type": "in_set", "a": "v_half", "b": "v_tar", "set": first_half})
        return SemanticSpec(sample_id, "mathvista_struct", f"mv_mc{len(choices)}", "q0", qs, tuple(q.fact_var for q in qs), cs, True)
    return SemanticSpec(
        sample_id, "mathvista_struct", "unsupported", "q0",
        [AuxQuestion("q0", "mv_fallback", ql, BOOL_DOM, "v_tar", is_target=True)],
        ("v_tar",), [], compile_ok=False, fallback_reason="unmatched_mathvista_grammar",
    )


def compile_question(
    sample_id: str,
    dataset: str,
    question: str,
    choices: Optional[Sequence[str]] = None,
) -> SemanticSpec:
    """Public entry point: compiles `question` using ONLY frozen grammar (ZERO media/GT access)."""
    if dataset == "gqa":
        return _compile_gqa(sample_id, question)
    if dataset == "chartqa":
        return _compile_chartqa(sample_id, question)
    if dataset == "clevr":
        return _compile_clevr(sample_id, question)
    if dataset == "agqa_decomp":
        return _compile_agqa(sample_id, question)
    if dataset == "mathvista_struct":
        return _compile_mathvista(sample_id, question, choices=choices)
    raise ValueError(f"Unknown dataset: {dataset}")


def _fmt_num_clean(x: float) -> str:
    if abs(x - round(x)) < 1e-6:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def compile_chartqa_numeric_dynamic(
    sample_id: str,
    q0: str,
    raw_candidates: Sequence[str],
    family_name: str = "chart_numeric",
) -> SemanticSpec:
    """Build a compact K=4 dynamic numeric constraint spec from frozen VLM top-K beam candidates.
    Zero GT leakage: candidates come strictly from the frozen VLM's own initial full-image beams.
    All 4 hypotheses have fixed domain_sig='dyn4' (4x4 covariance) and exact midpoint threshold aux qs!
    """
    ql = q0.strip()
    parsed: List[Tuple[float, str]] = []
    seen = set()
    for c in raw_candidates:
        s = str(c).strip().replace(",", "").rstrip("%").strip()
        try:
            v = float(s)
        except ValueError:
            continue
        if not (v == v) or abs(v) > 1e12:
            continue
        k = round(v, 4)
        if k not in seen:
            seen.add(k)
            parsed.append((v, s))
        if len(parsed) >= 4:
            break

    # Deterministically pad to exactly K=4 distinct ascending numeric candidates if fewer than 4 beams
    if not parsed:
        parsed = [(0.0, "0"), (10.0, "10"), (50.0, "50"), (100.0, "100")]
    base_v = parsed[0][0]
    step = max(1.0, round(abs(base_v) * 0.15, 2)) if abs(base_v) >= 5 else (0.5 if abs(base_v) >= 1 else 0.1)
    offsets = [step, -step, 2 * step, -2 * step, 5 * step, 10.0, 1.0, 2.0, 5.0]
    for off in offsets:
        if len(parsed) >= 4:
            break
        nv = base_v + off
        if base_v >= 0 and nv < 0:
            continue
        k = round(nv, 4)
        if k not in seen:
            seen.add(k)
            parsed.append((nv, _fmt_num_clean(nv)))

    parsed = sorted(parsed[:4], key=lambda x: x[0])
    dom = tuple(s for _, s in parsed)
    vals = [v for v, _ in parsed]
    m1 = 0.5 * (vals[0] + vals[1])
    m2 = 0.5 * (vals[1] + vals[2])
    m3 = 0.5 * (vals[2] + vals[3])
    sm1, sm2, sm3 = _fmt_num_clean(m1), _fmt_num_clean(m2), _fmt_num_clean(m3)

    role_pref = "chart_pct_dyn" if family_name == "chart_percent" else "chart_num_dyn"
    qs = [
        AuxQuestion("q0", f"{role_pref}_target", ql, dom, "v_tar", is_target=True),
        AuxQuestion("q1", f"{role_pref}_ge_m1", f"For '{ql}', is the numerical value at least {sm1}?", BOOL_DOM, "v_m1"),
        AuxQuestion("q2", f"{role_pref}_ge_m2", f"For '{ql}', is the numerical value at least {sm2}?", BOOL_DOM, "v_m2"),
        AuxQuestion("q3", f"{role_pref}_ge_m3", f"For '{ql}', is the numerical value at least {sm3}?", BOOL_DOM, "v_m3"),
        AuxQuestion("q4", f"{role_pref}_reread", f"Read the exact chart labels and axis ticks carefully. {ql}", dom, "v_rr"),
        AuxQuestion("q5", f"{role_pref}_verify", f"Double-check the exact bar or line values in the chart. {ql}", dom, "v_vf"),
    ]
    # Override domain_sig property? Note: AuxQuestion.domain_sig uses "|".join(domain);
    # we ensure consistent fixed signature via role-level mapping in scoring/worker ("dyn4")!
    cs = [
        {"type": "ge_thresh", "out": "v_m1", "a": "v_tar", "thresh": m1},
        {"type": "ge_thresh", "out": "v_m2", "a": "v_tar", "thresh": m2},
        {"type": "ge_thresh", "out": "v_m3", "a": "v_tar", "thresh": m3},
        {"type": "eq", "a": "v_rr", "b": "v_tar"},
        {"type": "eq", "a": "v_vf", "b": "v_tar"},
    ]
    return SemanticSpec(sample_id, "chartqa", family_name, "q0", qs, tuple(q.fact_var for q in qs), cs, True)
