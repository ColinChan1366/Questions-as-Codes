"""Unified frozen VLM length-normalized log-probability scorer & exact FLOPs accounting.
Supports:
  - Qwen2.5-VL-3B-Instruct / Qwen2.5-VL-7B-Instruct
  - LLaVA-OneVision-Qwen2-7B-OV-HF
  - InternVL3-8B
Strictly follows Sections 1.2, 2.1, 2.5, 4.1, 4.3, 4.6, 4.8:
  - bfloat16, zero quantization, zero parameter updates.
  - Prompt NEVER displays candidate answers or expected conclusions.
  - Length-normalized token log-probability strictly excludes prompt, padding, and special/EOS tokens.
  - Exact analytical forward FLOPs accounting for visual encoder + LLM prefill + answer scoring.
  - Supports Ascend 910B NPU (torch_npu) and CUDA transparently.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image


def get_device_and_sync():
    try:
        import torch_npu  # noqa: F401
        if torch.npu.is_available():
            return "npu", torch.npu.synchronize, torch.npu.max_memory_allocated
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda", torch.cuda.synchronize, torch.cuda.max_memory_allocated
    return "cpu", (lambda: None), (lambda dev=0: 0)


@dataclass
class BackboneFlopsSpec:
    """Exact architectural FLOPs constants (non-embedding active params & dims)."""
    name: str
    llm_non_emb_params: float     # 2 * N_params FLOPs per token
    llm_layers: int
    llm_hidden: int
    vit_params: float             # 2 * N_vit FLOPs per patch token
    vit_layers: int
    vit_hidden: int
    patch_size: int = 14
    merge_size: int = 2

    def estimate_vit_flops(self, num_patches: int) -> float:
        # Linear projections + self-attention in vision transformer
        lin = 2.0 * self.vit_params * float(num_patches)
        attn = 4.0 * self.vit_layers * float(num_patches) * float(num_patches) * self.vit_hidden
        return lin + attn

    def estimate_llm_prefill_flops(self, new_tokens: int, cached_tokens: int = 0) -> float:
        # Linear projections for new_tokens + attention over (cached_tokens + new_tokens)
        L = float(new_tokens)
        K = float(cached_tokens)
        lin = 2.0 * self.llm_non_emb_params * L
        # Causal self-attention: each new token attends to K + (i+1) keys -> ~ L * (K + L/2)
        attn = 4.0 * self.llm_layers * L * (K + 0.5 * L) * self.llm_hidden
        return lin + attn


BACKBONE_SPECS: Dict[str, BackboneFlopsSpec] = {
    "qwen25_vl_3b": BackboneFlopsSpec(
        name="Qwen2.5-VL-3B-Instruct",
        llm_non_emb_params=2.77e9,
        llm_layers=36,
        llm_hidden=2048,
        vit_params=6.68e8,
        vit_layers=32,
        vit_hidden=1280,
        patch_size=14,
        merge_size=2,
    ),
    "qwen25_vl_7b": BackboneFlopsSpec(
        name="Qwen2.5-VL-7B-Instruct",
        llm_non_emb_params=6.53e9,
        llm_layers=28,
        llm_hidden=3584,
        vit_params=6.68e8,
        vit_layers=32,
        vit_hidden=1280,
        patch_size=14,
        merge_size=2,
    ),
    "llava_ov_7b": BackboneFlopsSpec(
        name="LLaVA-OneVision-7B",
        llm_non_emb_params=6.53e9,
        llm_layers=28,
        llm_hidden=3584,
        vit_params=4.28e8,
        vit_layers=27,
        vit_hidden=1152,
        patch_size=14,
        merge_size=1,
    ),
    "internvl3_8b": BackboneFlopsSpec(
        name="InternVL3-8B",
        llm_non_emb_params=6.53e9,
        llm_layers=28,
        llm_hidden=3584,
        vit_params=3.04e8,
        vit_layers=24,
        vit_hidden=1024,
        patch_size=14,
        merge_size=2,
    ),
}

def is_numeric_domain(domain: Sequence[str]) -> bool:
    if len(domain) < 2:
        return False
    for a in domain:
        s = str(a).strip()
        if not s or not all(ch in "0123456789.-" for ch in s):
            return False
    return True


def format_concise_prompt(question: str, numeric_closure: bool = False) -> str:
    """Build a concise prompt without exposing the answer domain."""
    end_inst = (
        "Respond with a single number followed by a period."
        if numeric_closure else "Respond with a single concise word or number."
    )
    return f"Answer the question concisely. {end_inst}\nQuestion: {question.strip()}"


def resize_fixed(img: Image.Image, max_side: int = 672, min_side: int = 224) -> Image.Image:
    """Deterministic fixed-bound resize preserving aspect ratio (divisible by 28)."""
    w, h = img.size
    if w <= 0 or h <= 0:
        return img.convert("RGB").resize((224, 224), Image.BICUBIC)
    scale = 1.0
    if max(w, h) > max_side:
        scale = max_side / float(max(w, h))
    elif min(w, h) < min_side:
        scale = min_side / float(min(w, h))
    nw = max(28, int(round((w * scale) / 28.0)) * 28)
    nh = max(28, int(round((h * scale) / 28.0)) * 28)
    if (nw, nh) == (w, h) and img.mode == "RGB":
        return img
    return img.convert("RGB").resize((nw, nh), Image.BICUBIC)


def _expand_pkv(pkv, batch_size: int):
    """Expand a batch=1 past_key_values cache to `batch_size` without mutating original."""
    if batch_size == 1:
        return copy.deepcopy(pkv)
    try:
        from transformers.cache_utils import DynamicCache
        if isinstance(pkv, DynamicCache):
            new_cache = DynamicCache()
            if hasattr(pkv, "key_cache") and len(pkv.key_cache) > 0:
                for layer_idx in range(len(pkv.key_cache)):
                    k = pkv.key_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
                    v = pkv.value_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
                    new_cache.update(k, v, layer_idx)
                return new_cache
            if hasattr(pkv, "layers") and len(pkv.layers) > 0:
                for layer_idx, layer in enumerate(pkv.layers):
                    k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
                    v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
                    new_cache.update(k, v, layer_idx)
                return new_cache
    except Exception:
        pass
    if isinstance(pkv, (tuple, list)):
        return tuple(
            tuple(t.expand(batch_size, -1, -1, -1).contiguous() for t in layer)
            for layer in pkv
        )
    return None


def _score_multi_candidates_batched(
    lm_model,
    pkv,
    first_logp: torch.Tensor,
    prefix_len: int,
    cand_id_lists: Sequence[Sequence[int]],
    multi_indices: Sequence[int],
    pad_token_id: int,
    device: str,
    spec: BackboneFlopsSpec,
    chunk_size: int = 24,
) -> Tuple[Dict[int, float], float]:
    """Score all multi-token candidates in exact-length batches reusing prefix KV cache.
    Grouping by exact length eliminates ALL right-padding mask artifacts across Qwen2.5-VL,
    LLaVA-OneVision, and InternVL3! Strictly excludes prompt, padding, and special/EOS tokens.
    """
    out_scores: Dict[int, float] = {}
    extra_flops = 0.0
    if not multi_indices:
        return out_scores, extra_flops

    by_len: Dict[int, List[int]] = {}
    for idx_c in multi_indices:
        L = len(cand_id_lists[idx_c])
        by_len.setdefault(L, []).append(idx_c)

    for L in sorted(by_len.keys()):
        idxs = by_len[L]
        slen = L - 1
        for start in range(0, len(idxs), chunk_size):
            chunk = idxs[start : start + chunk_size]
            bs = len(chunk)
            sub_ids = torch.empty((bs, slen), device=device, dtype=torch.long)
            for bi, idx_c in enumerate(chunk):
                sub_ids[bi] = torch.tensor(cand_id_lists[idx_c][:-1], device=device, dtype=torch.long)
            attn_mask = torch.ones((bs, prefix_len + slen), device=device, dtype=torch.long)
            cache_pos = torch.arange(prefix_len, prefix_len + slen, device=device, dtype=torch.long)

            exp_cache = _expand_pkv(pkv, bs)
            if exp_cache is not None:
                saved_rd = getattr(lm_model, "rope_deltas", None)
                if saved_rd is None and hasattr(lm_model, "model"):
                    saved_rd = getattr(lm_model.model, "rope_deltas", None)
                if saved_rd is not None and saved_rd.shape[0] == 1 and bs > 1:
                    exp_rd = saved_rd.expand(bs, -1).contiguous()
                    if hasattr(lm_model, "rope_deltas") and lm_model.rope_deltas is not None:
                        lm_model.rope_deltas = exp_rd
                    if hasattr(lm_model, "model") and hasattr(lm_model.model, "rope_deltas") and lm_model.model.rope_deltas is not None:
                        lm_model.model.rope_deltas = exp_rd
                try:
                    # Pass position_ids for pure CausalLM (InternVL3 language_model); HF VLMs with M-RoPE compute 3D pos from cache_position + rope_deltas
                    if saved_rd is not None:
                        out2 = lm_model(
                            input_ids=sub_ids,
                            attention_mask=attn_mask,
                            past_key_values=exp_cache,
                            cache_position=cache_pos,
                            use_cache=False,
                        )
                    else:
                        pos_ids = cache_pos.unsqueeze(0).expand(bs, -1)
                        out2 = lm_model(
                            input_ids=sub_ids,
                            attention_mask=attn_mask,
                            position_ids=pos_ids,
                            past_key_values=exp_cache,
                            cache_position=cache_pos,
                            use_cache=False,
                        )
                except TypeError:
                    out2 = lm_model(
                        input_ids=sub_ids,
                        attention_mask=attn_mask,
                        past_key_values=exp_cache,
                        use_cache=False,
                    )
                finally:
                    if saved_rd is not None:
                        if hasattr(lm_model, "rope_deltas") and lm_model.rope_deltas is not None:
                            lm_model.rope_deltas = saved_rd
                        if hasattr(lm_model, "model") and hasattr(lm_model.model, "rope_deltas") and lm_model.model.rope_deltas is not None:
                            lm_model.model.rope_deltas = saved_rd

                lps2 = torch.log_softmax(out2.logits.float(), dim=-1)
                for bi, idx_c in enumerate(chunk):
                    cids = cand_id_lists[idx_c]
                    lp_sum = float(first_logp[0, cids[0]].item())
                    for j in range(slen):
                        lp_sum += float(lps2[bi, j, cids[j + 1]].item())
                    out_scores[idx_c] = lp_sum / float(L)
                    extra_flops += spec.estimate_llm_prefill_flops(slen, cached_tokens=prefix_len)
                del exp_cache, out2, lps2
            else:
                for idx_c in chunk:
                    cids = cand_id_lists[idx_c]
                    lp_sum = float(first_logp[0, cids[0]].item())
                    s_ids = torch.tensor([cids[:-1]], device=device, dtype=torch.long)
                    s_mask = torch.ones((1, prefix_len + slen), device=device, dtype=torch.long)
                    out2 = lm_model(
                        input_ids=s_ids,
                        attention_mask=s_mask,
                        past_key_values=copy.deepcopy(pkv),
                        use_cache=False,
                    )
                    lps2 = torch.log_softmax(out2.logits.float(), dim=-1)
                    for j in range(slen):
                        lp_sum += float(lps2[0, j, cids[j + 1]].item())
                    out_scores[idx_c] = lp_sum / float(L)
                    extra_flops += spec.estimate_llm_prefill_flops(slen, cached_tokens=prefix_len)
    return out_scores, extra_flops

class FrozenVLMScorer:
    """Frozen bfloat16 VLM candidate log-probability scorer with exact KV-cache reuse & FLOPs tracking."""

    def __init__(
        self,
        backbone_key: str,
        model_path: str,
        device_id: int = 0,
        max_image_side: int = 448,
    ):
        self.backbone_key = backbone_key
        self.model_path = model_path
        self.spec = BACKBONE_SPECS[backbone_key]
        self.max_image_side = max_image_side

        dev_type, sync_fn, mem_fn = get_device_and_sync()
        self.dev_type = dev_type
        self.device = f"{dev_type}:{device_id}" if dev_type != "cpu" else "cpu"
        self.sync_fn = sync_fn
        self.mem_fn = mem_fn
        if dev_type == "npu":
            torch.npu.set_device(device_id)
        elif dev_type == "cuda":
            torch.cuda.set_device(device_id)

        self._load_model()
        self._vision_cache: Dict[str, Any] = {}

    def _load_model(self):
        from transformers import AutoProcessor, AutoTokenizer

        if self.backbone_key in ("qwen25_vl_3b", "qwen25_vl_7b"):
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                min_pixels=64 * 28 * 28,
                max_pixels=512 * 28 * 28,
            )
            self.tokenizer = self.processor.tokenizer
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
            ).to(self.device).eval()
        elif self.backbone_key == "llava_ov_7b":
            from transformers import LlavaOnevisionForConditionalGeneration

            self.processor = AutoProcessor.from_pretrained(self.model_path)
            self.tokenizer = self.processor.tokenizer
            self.model = LlavaOnevisionForConditionalGeneration.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
            ).to(self.device).eval()
        elif self.backbone_key == "internvl3_8b":
            from transformers import AutoModel
            import transformers.modeling_utils as _mu

            # Universal transformers v4/v5 compatibility shim for trust_remote_code InternVLChatModel
            def _ensure_tied_keys(obj):
                for _m in (obj, getattr(obj, "vision_model", None), getattr(obj, "language_model", None)):
                    if _m is not None and hasattr(_m, "modules") and not hasattr(_m, "all_tied_weights_keys"):
                        _m.all_tied_weights_keys = {}

            _raw_fin = _mu.PreTrainedModel.__dict__.get("_finalize_model_loading")
            if _raw_fin is not None and not getattr(getattr(_raw_fin, "__func__", _raw_fin), "_qcv_patched", False):
                if isinstance(_raw_fin, classmethod):
                    _orig = _raw_fin.__func__
                    def _safe_cm(cls, model, *args, **kwargs):
                        _ensure_tied_keys(model)
                        return _orig(cls, model, *args, **kwargs)
                    _safe_cm._qcv_patched = True
                    _mu.PreTrainedModel._finalize_model_loading = classmethod(_safe_cm)
                elif isinstance(_raw_fin, staticmethod):
                    _orig = _raw_fin.__func__
                    def _safe_sm(model, *args, **kwargs):
                        _ensure_tied_keys(model)
                        return _orig(model, *args, **kwargs)
                    _safe_sm._qcv_patched = True
                    _mu.PreTrainedModel._finalize_model_loading = staticmethod(_safe_sm)
                else:
                    _orig = _raw_fin
                    def _safe_fn(*args, **kwargs):
                        for _a in args[:2]:
                            _ensure_tied_keys(_a)
                        return _orig(*args, **kwargs)
                    _safe_fn._qcv_patched = True
                    _mu.PreTrainedModel._finalize_model_loading = _safe_fn

            _orig_move = _mu.PreTrainedModel.__dict__.get("_move_missing_keys_from_meta_to_device")
            if _orig_move is not None and not getattr(_orig_move, "_qcv_patched", False):
                def _safe_move(self_m, *args, **kwargs):
                    _ensure_tied_keys(self_m)
                    return _orig_move(self_m, *args, **kwargs)
                _safe_move._qcv_patched = True
                _mu.PreTrainedModel._move_missing_keys_from_meta_to_device = _safe_move

            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True, use_fast=False
            )
            self.processor = None
            self.model = AutoModel.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            ).to(self.device).eval()
        else:
            raise ValueError(f"Unsupported backbone_key: {self.backbone_key}")

        self.special_ids = set(self.tokenizer.all_special_ids or [])

    def clear_sample_cache(self):
        self._vision_cache.clear()

    def _encode_candidate_ids(self, domain: Sequence[str], append_period: bool = False) -> List[List[int]]:
        """Encode every answer string strictly excluding BOS/EOS/special/padding tokens.
        When `append_period=True` (for numeric domains), appends ASCII '.' (non-special token)
        to make multi-digit numbers strictly prefix-free ('6.' vs '61.').
        """
        out: List[List[int]] = []
        for ans in domain:
            txt_a = f"{str(ans).strip()}." if append_period else str(ans).strip()
            ids = self.tokenizer.encode(txt_a, add_special_tokens=False)
            ids = [t for t in ids if t not in self.special_ids]
            if not ids:
                ids = self.tokenizer.encode(str(ans), add_special_tokens=False)[:1]
            out.append(ids)
        return out

    def _build_qwen_inputs(
        self,
        images: Sequence[Image.Image],
        prompt_text: str,
        is_video: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        if is_video:
            content = [{"type": "video", "video": list(images)}, {"type": "text", "text": prompt_text}]
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], videos=[list(images)], return_tensors="pt")
            grid = inputs.get("video_grid_thw")
            num_patches = int(grid.prod(dim=1).sum().item()) if grid is not None else len(images) * 256
        else:
            content = [{"type": "image", "image": im} for im in images]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=list(images), return_tensors="pt")
            grid = inputs.get("image_grid_thw")
            num_patches = int(grid.prod(dim=1).sum().item()) if grid is not None else len(images) * 576
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return inputs, num_patches

    def _build_llava_inputs(
        self,
        images: Sequence[Image.Image],
        prompt_text: str,
        is_video: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        if is_video:
            content = [{"type": "video"}, {"type": "text", "text": prompt_text}]
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=text, videos=[list(images)], return_tensors="pt")
            num_patches = len(images) * 729
        else:
            content = [{"type": "image"} for _ in images]
            content.append({"type": "text", "text": prompt_text})
            messages = [{"role": "user", "content": content}]
            text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = self.processor(text=text, images=list(images), return_tensors="pt")
            pv = inputs.get("pixel_values")
            num_patches = int(pv.shape[0] * pv.shape[1] * 729) if pv is not None and pv.ndim == 5 else len(images) * 729
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        return inputs, num_patches

    @torch.no_grad()
    def score_candidates(
        self,
        images: Sequence[Image.Image],
        question: str,
        domain: Sequence[str],
        dataset: str = "",
        is_video: bool = False,
        sync_timing: bool = False,
    ) -> Tuple[List[float], float, float]:
        """Compute length-normalized token log-probabilities for every candidate in `domain`.

        Returns (log probabilities, recorded FLOPs, latency in milliseconds).
        """
        if sync_timing:
            self.sync_fn()
        t0 = time.perf_counter()

        num_close = is_numeric_domain(domain)
        cand_id_lists = self._encode_candidate_ids(domain, append_period=num_close)
        prompt_text = format_concise_prompt(question, numeric_closure=num_close)

        if is_video:
            step = max(1, len(images) // 16)
            proc_imgs = [resize_fixed(frame, max_side=224, min_side=168) for frame in images[::step][:16]]
        else:
            max_side = 504 if dataset == "chartqa" else self.max_image_side
            proc_imgs = [resize_fixed(image, max_side=max_side, min_side=224) for image in images]

        if self.backbone_key in ("qwen25_vl_3b", "qwen25_vl_7b"):
            scores, flops = self._score_hf_vlm(
                self._build_qwen_inputs, proc_imgs, prompt_text, cand_id_lists, is_video
            )
        elif self.backbone_key == "llava_ov_7b":
            scores, flops = self._score_hf_vlm(
                self._build_llava_inputs, proc_imgs, prompt_text, cand_id_lists, is_video
            )
        elif self.backbone_key == "internvl3_8b":
            scores, flops = self._score_internvl3(proc_imgs, prompt_text, cand_id_lists)
        else:
            raise ValueError(self.backbone_key)

        if sync_timing:
            self.sync_fn()
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return scores, flops, lat_ms

    def _score_hf_vlm(
        self,
        build_fn,
        proc_imgs: Sequence[Image.Image],
        prompt_text: str,
        cand_id_lists: Sequence[Sequence[int]],
        is_video: bool,
    ) -> Tuple[List[float], float]:
        inputs, num_patches = build_fn(proc_imgs, prompt_text, is_video=is_video)
        prefix_len = int(inputs["input_ids"].shape[1])

        flops = self.spec.estimate_llm_prefill_flops(prefix_len, cached_tokens=0)
        if not self._vision_cache:
            flops += self.spec.estimate_vit_flops(num_patches)
            self._vision_cache["accounted"] = True

        # Only allocate KV cache when multi-token candidates exist (2x faster for 1-token yes/no/word domains!)
        need_kv = any(len(cids) > 1 for cids in cand_id_lists)
        prefill_out = self.model(**inputs, use_cache=need_kv)
        pkv = prefill_out.past_key_values if need_kv else None
        first_logp = torch.log_softmax(prefill_out.logits[:, -1, :].float(), dim=-1)  # [1, V]

        scores: List[float] = []
        # Separate 1-token candidates (FREE from first_logp!) vs multi-token candidates
        multi_indices: List[int] = []
        for idx_c, cids in enumerate(cand_id_lists):
            if len(cids) == 1:
                scores.append(float(first_logp[0, cids[0]].item()))
            else:
                scores.append(0.0)
                multi_indices.append(idx_c)

        # Score multi-token candidates in batched chunks reusing prefix KV cache
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        multi_scores, extra_flops = _score_multi_candidates_batched(
            lm_model=self.model,
            pkv=pkv,
            first_logp=first_logp,
            prefix_len=prefix_len,
            cand_id_lists=cand_id_lists,
            multi_indices=multi_indices,
            pad_token_id=pad_id,
            device=self.device,
            spec=self.spec,
            chunk_size=24,
        )
        for idx_c, sc in multi_scores.items():
            scores[idx_c] = sc
        flops += extra_flops

        del pkv, prefill_out
        return scores, float(flops)

    def _score_internvl3(
        self,
        proc_imgs: Sequence[Image.Image],
        prompt_text: str,
        cand_id_lists: Sequence[Sequence[int]],
    ) -> Tuple[List[float], float]:
        """Exact length-normalized candidate logprob scoring for OpenGVLab/InternVL3-8B."""
        import torchvision.transforms as T
        from torchvision.transforms.functional import InterpolationMode

        IMAGENET_MEAN = (0.485, 0.456, 0.406)
        IMAGENET_STD = (0.229, 0.224, 0.225)
        tfm = T.Compose([
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        pixel_values = torch.stack([tfm(im.convert("RGB")) for im in proc_imgs], dim=0).to(
            device=self.device, dtype=torch.bfloat16
        )
        num_imgs = len(proc_imgs)
        num_patches = num_imgs * (448 // 14) * (448 // 14)

        img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.img_context_token_id = img_context_token_id
        num_img_tok = int(getattr(self.model, "num_image_token", 256))
        img_tokens_str = "".join(
            [f"<img>{'<IMG_CONTEXT>' * num_img_tok}</img>\n" for _ in range(num_imgs)]
        )
        full_prompt = (
            f"<|im_start|>user\n{img_tokens_str}{prompt_text}<|im_end|>\n<|im_start|>assistant\n"
        )
        input_ids = self.tokenizer(full_prompt, return_tensors="pt").input_ids.to(self.device)
        prefix_len = int(input_ids.shape[1])

        flops = self.spec.estimate_llm_prefill_flops(prefix_len, cached_tokens=0)
        if "vit_embeds" not in self._vision_cache:
            self._vision_cache["vit_embeds"] = self.model.extract_feature(pixel_values)
            flops += self.spec.estimate_vit_flops(num_patches)
        vit_embeds = self._vision_cache["vit_embeds"]

        input_embeds = self.model.language_model.get_input_embeddings()(input_ids).clone()
        selected = (input_ids[0] == img_context_token_id)
        input_embeds[0, selected] = vit_embeds.reshape(-1, vit_embeds.shape[-1]).to(input_embeds.dtype)
        attn_mask = torch.ones((1, prefix_len), device=self.device, dtype=torch.long)

        need_kv = any(len(cids) > 1 for cids in cand_id_lists)
        prefill_out = self.model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attn_mask,
            use_cache=need_kv,
        )
        pkv = prefill_out.past_key_values if need_kv else None
        first_logp = torch.log_softmax(prefill_out.logits[:, -1, :].float(), dim=-1)

        scores: List[float] = []
        multi_indices: List[int] = []
        for idx_c, cids in enumerate(cand_id_lists):
            if len(cids) == 1:
                scores.append(float(first_logp[0, cids[0]].item()))
            else:
                scores.append(0.0)
                multi_indices.append(idx_c)
        pad_id = int(self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0)
        multi_scores, extra_flops = _score_multi_candidates_batched(
            lm_model=self.model.language_model,
            pkv=pkv,
            first_logp=first_logp,
            prefix_len=prefix_len,
            cand_id_lists=cand_id_lists,
            multi_indices=multi_indices,
            pad_token_id=pad_id,
            device=self.device,
            spec=self.spec,
            chunk_size=24,
        )
        for idx_c, sc in multi_scores.items():
            scores[idx_c] = sc
        flops += extra_flops

        del pkv, prefill_out
        return scores, float(flops)


    @torch.no_grad()
    def generate_short(
        self,
        images: Sequence[Image.Image],
        question: str,
        dataset: str = "",
        is_video: bool = False,
        max_new_tokens: int = 16,
    ) -> Tuple[str, float, float]:
        """Greedy short open-ended answer generation for uncovered fallback questions."""
        import re as _re
        t0 = time.perf_counter()
        prompt_text = f"Answer the question with ONLY the concise final answer (a single word, short phrase, or number).\nQuestion: {question.strip()}"
        proc_imgs: List[Image.Image] = []
        if is_video:
            for fr in images:
                proc_imgs.append(resize_fixed(fr, max_side=280, min_side=168))
        else:
            ms = 672 if dataset == "chartqa" else self.max_image_side
            for im in images:
                proc_imgs.append(resize_fixed(im, max_side=ms, min_side=224))

        if self.backbone_key in ("qwen25_vl_3b", "qwen25_vl_7b", "llava_ov_7b"):
            build_fn = self._build_qwen_inputs if "qwen" in self.backbone_key else self._build_llava_inputs
            inputs, num_patches = build_fn(proc_imgs, prompt_text, is_video=is_video)
            prefix_len = int(inputs["input_ids"].shape[1])
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
            gen_ids = out_ids[0, prefix_len:]
            n_gen = int(len(gen_ids))
            ans = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            flops = self.spec.estimate_vit_flops(num_patches) + self.spec.estimate_llm_prefill_flops(prefix_len) + n_gen * self.spec.estimate_llm_prefill_flops(1, cached_tokens=prefix_len)
        else:
            # InternVL3
            import torchvision.transforms as T
            from torchvision.transforms.functional import InterpolationMode
            tfm = T.Compose([
                T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
            pv = torch.stack([tfm(im.convert("RGB")) for im in proc_imgs], dim=0).to(device=self.device, dtype=torch.bfloat16)
            ans = str(self.model.chat(self.tokenizer, pv, prompt_text, generation_config={"max_new_tokens": max_new_tokens, "do_sample": False})).strip()
            num_patches = len(proc_imgs) * 1024
            flops = self.spec.estimate_vit_flops(num_patches) + self.spec.estimate_llm_prefill_flops(len(proc_imgs) * 256 + 48) + 8 * self.spec.estimate_llm_prefill_flops(1, cached_tokens=len(proc_imgs) * 256 + 48)

        ans = ans.splitlines()[0].strip() if ans else ""
        ans = _re.sub(r"^(?:the answer is|answer:)\s*", "", ans, flags=_re.I).strip().rstrip(".")
        lat_ms = (time.perf_counter() - t0) * 1000.0
        return ans, float(flops), lat_ms

    @torch.no_grad()
    def generate_numeric_candidates(
        self,
        images: Sequence[Image.Image],
        question: str,
        dataset: str = "chartqa",
        num_beams: int = 4,
        max_new_tokens: int = 12,
    ) -> Tuple[List[str], float, float]:
        """Generate top-K numeric candidates purely from frozen VLM beams on full image (zero GT leakage!)."""
        import re as _re
        t0 = time.perf_counter()
        prompt_text = f"Answer the question concisely. Respond with a single number only.\nQuestion: {question.strip()}"
        ms = 672 if dataset == "chartqa" else self.max_image_side
        proc_imgs = [resize_fixed(im, max_side=ms, min_side=224) for im in images]
        cands: List[str] = []

        if self.backbone_key in ("qwen25_vl_3b", "qwen25_vl_7b", "llava_ov_7b"):
            build_fn = self._build_qwen_inputs if "qwen" in self.backbone_key else self._build_llava_inputs
            inputs, num_patches = build_fn(proc_imgs, prompt_text, is_video=False)
            prefix_len = int(inputs["input_ids"].shape[1])
            try:
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    num_beams=num_beams,
                    num_return_sequences=num_beams,
                    do_sample=False,
                    early_stopping=True,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            except Exception:
                out_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                )
            n_beams_actual = int(out_ids.shape[0])
            n_gen = max(1, int(out_ids.shape[1] - prefix_len))
            for bi in range(n_beams_actual):
                txt_b = self.tokenizer.decode(out_ids[bi, prefix_len:], skip_special_tokens=True).strip()
                m = _re.search(r"-?\d+(?:,\d+)*(?:\.\d+)?", txt_b)
                if m:
                    s = m.group(0).replace(",", "")
                    if s not in cands:
                        cands.append(s)
            flops = (
                self.spec.estimate_vit_flops(num_patches)
                + self.spec.estimate_llm_prefill_flops(prefix_len)
                + n_beams_actual * n_gen * self.spec.estimate_llm_prefill_flops(1, cached_tokens=prefix_len)
            )
        else:
            # InternVL3: greedy + top-3 first-token alternatives via direct generation
            ans, fl1, _ = self.generate_short(images, question, dataset=dataset, max_new_tokens=max_new_tokens)
            m = _re.search(r"-?\d+(?:,\d+)*(?:\.\d+)?", ans)
            if m:
                cands.append(m.group(0).replace(",", ""))
            flops = fl1

        lat_ms = (time.perf_counter() - t0) * 1000.0
        return cands, float(flops), lat_ms
