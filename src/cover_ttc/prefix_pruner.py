"""Mid-prefix branch pruning & native Qwen CPU hidden-state / log-prob rollout engine.

Core pruning primitives (`prune_prefix_pool`, `prune_prefix_texts`, `PrefixPruneResult`)
are 100% torch-free and run in CI with zero optional LLM dependencies.
`QwenCpuPrefixEngine` lazily imports `torch` and `transformers` only when invoked, enforcing
strictly offline (`local_files_only=True`) and strictly `0 B` GPU (`CUDA_VISIBLE_DEVICES='-1'`,
CPU-only tensors) execution.
"""

from __future__ import annotations

import importlib
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from cover_ttc.algorithms import (
    MetricKind,
    SelectionResult,
    celf_qcover,
    logdet_dpp,
    normalize_rows,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)
from cover_ttc.native_bridge import native_celf_qcover, native_support_gated_fp

PruneMode = Literal[
    "support_gated_fp",
    "celf_qcover",
    "weighted_k_center",
    "pure_gonzalez",
    "top_prm",
    "logdet_dpp",
]
PruneBackend = Literal["auto", "native", "python"]


@dataclass(frozen=True, slots=True)
class PrefixPruneResult:
    """Structured output of mid-prefix branch pruning."""

    method: str
    kept_indices: tuple[int, ...]
    pruned_indices: tuple[int, ...]
    selection: SelectionResult
    estimated_token_savings_frac: float
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class QwenRolloutBatch:
    """Paired prefix + full continuation rollouts for one prompt on CPU (`0 B` GPU)."""

    prompt: str
    prefix_texts: tuple[str, ...]
    full_texts: tuple[str, ...]
    prefix_embeddings: np.ndarray  # (M, hidden_dim) FP64 L2-normalized
    full_embeddings: np.ndarray  # (M, hidden_dim) FP64 L2-normalized
    prefix_mean_logprobs: np.ndarray  # (M,) FP64 in (-inf, 0]
    full_mean_logprobs: np.ndarray  # (M,) FP64 in (-inf, 0]
    prefix_qualities: np.ndarray  # (M,) FP64 exp(mean_logprob) in (0, 1]
    full_qualities: np.ndarray  # (M,) FP64 exp(mean_logprob) in (0, 1]
    prefix_token_counts: tuple[int, ...]
    total_token_counts: tuple[int, ...]


def compute_prefix_token_savings(
    n_branches: int,
    k_kept: int,
    prefix_tokens: int,
    max_new_tokens: int,
    *,
    actual_prefix_lens: Sequence[int] | None = None,
    actual_total_lens: Sequence[int] | None = None,
    kept_indices: Sequence[int] | None = None,
) -> float:
    """Compute fraction of decode tokens saved by terminating `M - k` branches early."""
    if n_branches <= 0 or k_kept <= 0 or k_kept > n_branches:
        msg = f"Invalid branch counts: n_branches={n_branches}, k_kept={k_kept}"
        raise ValueError(msg)
    if (
        actual_prefix_lens is not None
        and actual_total_lens is not None
        and kept_indices is not None
    ):
        total_unpruned = sum(max(0, int(t)) for t in actual_total_lens)
        if total_unpruned <= 0:
            return 0.0
        kept_set = set(int(i) for i in kept_indices)
        pruned_cost = 0
        for idx, (plen, tlen) in enumerate(zip(actual_prefix_lens, actual_total_lens, strict=True)):
            pruned_cost += int(tlen) if idx in kept_set else min(int(plen), int(tlen))
        return float(max(0.0, 1.0 - float(pruned_cost) / float(total_unpruned)))

    if max_new_tokens <= 0 or prefix_tokens < 0 or prefix_tokens > max_new_tokens:
        msg = (
            f"Require 0 <= prefix_tokens <= max_new_tokens > 0, "
            f"got prefix_tokens={prefix_tokens}, max_new_tokens={max_new_tokens}"
        )
        raise ValueError(msg)
    full_tokens = float(n_branches * max_new_tokens)
    kept_tokens = float(n_branches * prefix_tokens + k_kept * (max_new_tokens - prefix_tokens))
    return float(max(0.0, 1.0 - kept_tokens / full_tokens))


def prune_prefix_pool(
    prefix_embeddings: np.ndarray,
    prefix_qualities: np.ndarray,
    k: int,
    *,
    mode: PruneMode = "support_gated_fp",
    tau: float = 0.0,
    sigma: float = 0.65,
    metric: MetricKind = "angular",
    backend: PruneBackend = "auto",
    prefix_tokens: int = 48,
    max_new_tokens: int = 256,
    strict: bool = False,
) -> PrefixPruneResult:
    """Prune `M` active prefixes down to `k` diverse plausible survivors."""
    x = np.asarray(prefix_embeddings, dtype=np.float64)
    q = np.asarray(prefix_qualities, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0:
        msg = f"prefix_embeddings must be non-empty 2D array, got {x.shape}"
        raise ValueError(msg)
    if q.ndim != 1 or q.shape[0] != x.shape[0]:
        msg = f"prefix_qualities must have shape ({x.shape[0]},), got {q.shape}"
        raise ValueError(msg)
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(q)):
        msg = "prefix_embeddings and prefix_qualities must be finite"
        raise ValueError(msg)
    if not math.isfinite(tau):
        msg = f"tau must be finite, got {tau}"
        raise ValueError(msg)
    m = x.shape[0]
    if k < 1 or k > m:
        msg = f"k must satisfy 1 <= k <= {m}, got {k}"
        raise ValueError(msg)
    if strict and tau > float(np.max(q)):
        msg = f"Strict mode rejected empty support: tau={tau:.6g} > max(qualities)={np.max(q):.6g}"
        raise ValueError(msg)
    if backend not in ("auto", "native", "python"):
        msg = f"Unsupported backend: {backend!r}"
        raise ValueError(msg)

    require_native = backend == "native"
    use_native = backend in ("auto", "native")

    if mode == "support_gated_fp":
        sel = (
            native_support_gated_fp(x, q, k, tau=tau, metric=metric, require_native=require_native)
            if use_native
            else support_gated_fp(x, q, k, tau=tau, metric=metric)
        )
    elif mode == "celf_qcover":
        sel = (
            native_celf_qcover(
                x, q, k, sigma=sigma, tau=tau, metric=metric, require_native=require_native
            )
            if use_native
            else celf_qcover(x, q, k, sigma=sigma, tau=tau, metric=metric)
        )
    elif mode == "weighted_k_center":
        sel = weighted_k_center(x, q, k, tau=tau, metric=metric)
    elif mode == "pure_gonzalez":
        sel = (
            native_support_gated_fp(
                x,
                q,
                k,
                tau=tau,
                metric=metric,
                unweighted_mode=True,
                require_native=require_native,
            )
            if use_native
            else pure_gonzalez(x, q, k, tau=tau, metric=metric)
        )
    elif mode == "top_prm":
        sel = top_prm(x, q, k, tau=tau, metric=metric)
    elif mode == "logdet_dpp":
        sel = logdet_dpp(x, q, k, sigma=sigma, tau=tau, metric=metric)
    else:
        msg = f"Unsupported pruning mode: {mode!r}"
        raise ValueError(msg)

    kept_set = set(sel.indices)
    pruned = tuple(i for i in range(m) if i not in kept_set)
    savings = compute_prefix_token_savings(m, k, prefix_tokens, max_new_tokens)
    return PrefixPruneResult(
        method=sel.method,
        kept_indices=sel.indices,
        pruned_indices=pruned,
        selection=sel,
        estimated_token_savings_frac=savings,
        diagnostics={
            "n_branches": m,
            "k_kept": k,
            "prefix_tokens": prefix_tokens,
            "max_new_tokens": max_new_tokens,
            "trash_count": sel.trash_count,
            "covering_radius_plausible_rad": sel.covering_radius_plausible,
            **sel.diagnostics,
        },
    )


def prune_prefix_texts(
    prefix_texts: Sequence[str],
    k: int,
    *,
    embedder: Callable[[Sequence[str]], np.ndarray],
    scorer: Callable[[Sequence[str]], Sequence[float] | np.ndarray],
    mode: PruneMode = "support_gated_fp",
    tau: float = 0.0,
    sigma: float = 0.65,
    metric: MetricKind = "angular",
    backend: PruneBackend = "auto",
    prefix_tokens: int = 48,
    max_new_tokens: int = 256,
    strict: bool = False,
) -> PrefixPruneResult:
    """Prune raw prefix text strings using pluggable embedder & quality scorer callbacks."""
    if not prefix_texts:
        msg = "prefix_texts must be non-empty"
        raise ValueError(msg)
    embs = np.asarray(embedder(prefix_texts), dtype=np.float64)
    quals = np.asarray(scorer(prefix_texts), dtype=np.float64)
    return prune_prefix_pool(
        embs,
        quals,
        k,
        mode=mode,
        tau=tau,
        sigma=sigma,
        metric=metric,
        backend=backend,
        prefix_tokens=prefix_tokens,
        max_new_tokens=max_new_tokens,
        strict=strict,
    )


def _resolve_local_hf_snapshot(model_id: str, hf_hub_root: Path | None = None) -> Path:
    """Resolve locally cached HuggingFace model snapshot directory (strictly offline)."""
    root = hf_hub_root or (Path.home() / ".cache" / "huggingface" / "hub")
    cache_name = f"models--{model_id.replace('/', '--')}"
    snap_dir = root / cache_name / "snapshots"
    if not snap_dir.is_dir():
        msg = f"Local HF snapshot directory not found for {model_id!r} under {snap_dir}"
        raise FileNotFoundError(msg)
    snaps = sorted([p for p in snap_dir.iterdir() if p.is_dir()])
    if not snaps:
        msg = f"No snapshots found under {snap_dir}"
        raise FileNotFoundError(msg)
    return snaps[-1]


class QwenCpuPrefixEngine:
    """Strictly offline 0 B-GPU CPU rollout engine for Qwen2.5-Instruct models.

    Generates `M` sampled prefixes (`prefix_tokens`), extracts native last-hidden-state
    mean-pooled embeddings (`896d` for `Qwen2.5-0.5B-Instruct`) + exact length-normalized
    log-prob quality priors in one forward pass, and continues to `max_new_tokens` for
    paired zero-lookahead evaluation of mid-prefix pruning vs post-pool selection.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        *,
        hf_hub_root: Path | None = None,
        dtype: Literal["bfloat16", "float32"] = "bfloat16",
        num_threads: int | None = None,
    ) -> None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        torch_mod: Any = importlib.import_module("torch")
        tf_mod: Any = importlib.import_module("transformers")

        if torch_mod.cuda.is_available():
            msg = "Refusing QwenCpuPrefixEngine: CUDA is visible (violates strict 0 B GPU wall)"
            raise RuntimeError(msg)

        if num_threads is not None and num_threads > 0:
            torch_mod.set_num_threads(int(num_threads))

        snap_path = _resolve_local_hf_snapshot(model_id, hf_hub_root=hf_hub_root)
        torch_dtype = torch_mod.bfloat16 if dtype == "bfloat16" else torch_mod.float32

        self._torch: Any = torch_mod
        self.model_id: str = model_id
        self.snapshot_name: str = snap_path.name
        self.dtype_name: str = dtype
        self.tokenizer: Any = tf_mod.AutoTokenizer.from_pretrained(
            str(snap_path), local_files_only=True
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        self.model: Any = tf_mod.AutoModelForCausalLM.from_pretrained(
            str(snap_path),
            local_files_only=True,
            dtype=torch_dtype,
            device_map=None,
        )
        self.model.to("cpu")
        self.model.eval()
        self.hidden_size: int = int(self.model.config.hidden_size)

    def _format_prompt(self, user_prompt: str, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return str(
            self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    def _embed_and_score_paired(
        self,
        seq_ids: Any,
        prompt_len: int,
        prefix_lengths: list[int],
        total_lengths: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Single strictly-causal forward pass returning prefix & full embeddings + log-probs.

        Because Qwen2.5 uses strictly causal self-attention, hidden states and logits at
        positions `t < prompt_len + prefix_len` are invariant to tokens after `prefix_len`,
        yielding zero-lookahead prefix states and full-sequence states in one forward pass.
        """
        torch = self._torch
        pad_id = int(self.tokenizer.pad_token_id)
        batch_size, total_len = seq_ids.shape
        attn_mask = torch.zeros((batch_size, total_len), dtype=torch.long)
        for i in range(batch_size):
            valid_end = min(total_len, prompt_len + max(1, total_lengths[i]))
            attn_mask[i, :valid_end] = 1
            if valid_end < total_len:
                seq_ids[i, valid_end:] = pad_id

        with torch.no_grad():
            outputs = self.model(
                input_ids=seq_ids,
                attention_mask=attn_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            last_h = outputs.hidden_states[-1].to(torch.float32)  # (M, L, H)
            logits = outputs.logits.to(torch.float32)  # (M, L, V)

            pref_embs = np.zeros((batch_size, self.hidden_size), dtype=np.float64)
            full_embs = np.zeros((batch_size, self.hidden_size), dtype=np.float64)
            pref_lps = np.zeros(batch_size, dtype=np.float64)
            full_lps = np.zeros(batch_size, dtype=np.float64)

            for i in range(batch_size):
                tlen = max(1, min(total_lengths[i], total_len - prompt_len))
                plen = max(1, min(prefix_lengths[i], tlen))
                end_p = prompt_len + plen
                end_t = prompt_len + tlen

                pref_embs[i] = last_h[i, prompt_len:end_p, :].mean(dim=0).cpu().numpy()
                full_embs[i] = last_h[i, prompt_len:end_t, :].mean(dim=0).cpu().numpy()

                pred_logits = logits[i, prompt_len - 1 : end_t - 1, :]
                target_toks = seq_ids[i, prompt_len:end_t]
                log_probs = torch.log_softmax(pred_logits, dim=-1)
                tok_lps = log_probs.gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
                pref_lps[i] = float(tok_lps[:plen].mean().item())
                full_lps[i] = float(tok_lps.mean().item())

        return normalize_rows(pref_embs), pref_lps, normalize_rows(full_embs), full_lps

    def generate_paired_rollouts(
        self,
        user_prompt: str,
        *,
        n_rollouts: int = 16,
        prefix_tokens: int = 48,
        max_new_tokens: int = 256,
        temperature: float = 0.85,
        top_p: float = 0.95,
        seed: int = 0,
        system_prompt: str | None = None,
    ) -> QwenRolloutBatch:
        """Generate `M` paired CPU rollouts capturing both prefix and full-completion states."""
        torch = self._torch
        eos_id = int(self.tokenizer.eos_token_id)
        pad_id = int(self.tokenizer.pad_token_id)

        chat_text = self._format_prompt(user_prompt, system_prompt=system_prompt)
        enc = self.tokenizer(chat_text, return_tensors="pt")
        prompt_ids = enc["input_ids"]  # (1, L_p)
        prompt_len = int(prompt_ids.shape[1])

        batch_prompt = prompt_ids.repeat(n_rollouts, 1)
        batch_mask = torch.ones_like(batch_prompt)

        torch.manual_seed(int(seed))
        with torch.no_grad():
            full_ids = self.model.generate(
                input_ids=batch_prompt,
                attention_mask=batch_mask,
                do_sample=True,
                temperature=float(temperature),
                top_p=float(top_p),
                max_new_tokens=int(max_new_tokens),
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        gen_part = full_ids[:, prompt_len:]
        total_gen_len = int(gen_part.shape[1])
        actual_total_lens: list[int] = []
        actual_prefix_lens: list[int] = []
        prefix_texts: list[str] = []
        full_texts: list[str] = []

        for i in range(n_rollouts):
            row_toks = gen_part[i].tolist()
            # Find first EOS token to get exact generated token length
            tlen = total_gen_len
            for pos, tid in enumerate(row_toks):
                if tid == eos_id:
                    tlen = pos + 1
                    break
            plen = min(int(prefix_tokens), tlen)
            actual_total_lens.append(tlen)
            actual_prefix_lens.append(plen)
            prefix_texts.append(
                str(self.tokenizer.decode(row_toks[:plen], skip_special_tokens=True))
            )
            full_texts.append(str(self.tokenizer.decode(row_toks[:tlen], skip_special_tokens=True)))

        # Single strictly-causal pass extracts zero-lookahead prefix + full states & log-probs
        prefix_embs, prefix_lps, full_embs, full_lps = self._embed_and_score_paired(
            full_ids.clone(), prompt_len, actual_prefix_lens, actual_total_lens
        )

        # Map mean log-prob in (-inf, 0] -> geometric mean token probability in (0, 1]
        prefix_q = np.exp(np.clip(prefix_lps, -30.0, 0.0))
        full_q = np.exp(np.clip(full_lps, -30.0, 0.0))

        return QwenRolloutBatch(
            prompt=user_prompt,
            prefix_texts=tuple(prefix_texts),
            full_texts=tuple(full_texts),
            prefix_embeddings=prefix_embs,
            full_embeddings=full_embs,
            prefix_mean_logprobs=prefix_lps,
            full_mean_logprobs=full_lps,
            prefix_qualities=prefix_q,
            full_qualities=full_q,
            prefix_token_counts=tuple(actual_prefix_lens),
            total_token_counts=tuple(actual_total_lens),
        )
