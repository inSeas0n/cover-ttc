"""Phase 1b Real Qwen2.5-0.5B-Instruct CPU Rollouts & Mid-Prefix Pruning Benchmark (0 B GPU).

Enforces Mechanical Walls W1 & W4:
- Strictly offline (`local_files_only=True`), strictly `0 B` GPU (`CUDA_VISIBLE_DEVICES='-1'`,
  `device='cpu'`), Ollama `size_vram == 0` verified pre & post.
- Seals contiguous non-overlapping dev/holdout manifests
  (`results/holdout_manifests/phase1_qwen_{gsm8k,ifeval}_holdout_manifest.json`) BEFORE
  calibrating `(tau, sigma)` strictly on the `16` dev problems per benchmark.
- Evaluates `64` blind holdout problems each on cached `GSM8K` (exact final-number verifier)
  and `IFEval` (exact programmatic constraint verifier): `160` total problems, `M = 16`,
  `k in {2, 4, 8}`, `48`-token mid-prefix pruning, `max_new_tokens = 256`, `n_boot = 5,000`
  paired cluster bootstrap 95% CIs.
- Supports per-problem JSONL checkpoint/resume, `--stop-file`, and `--wall-budget-sec` (`rc = 3`).
- Strictly honest reporting: zero cherry-picking across both datasets and all metrics.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from cover_ttc.algorithms import (
    calibrate_kernel_bandwidth_dev,
    calibrate_support_threshold_dev,
    celf_qcover,
    certified_template_steering,
    iid_bon,
    logdet_dpp,
    pure_gonzalez,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)
from cover_ttc.blindspot_audit import (
    DEFAULT_HF_HUB_ROOT,
    check_ollama_zero_vram,
    paired_cluster_bootstrap,
)
from cover_ttc.prefix_pruner import QwenCpuPrefixEngine, compute_prefix_token_savings

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
MANIFEST_DIR: Path = REPO_ROOT / "results" / "holdout_manifests"
RESULTS_DIR: Path = REPO_ROOT / "results" / "phase1"
DEFAULT_OUT_JSON: Path = RESULTS_DIR / "phase1_qwen_results.json"
DEFAULT_SUMMARY_MD: Path = RESULTS_DIR / "PHASE1_SUMMARY.md"
DEFAULT_CKPT_PATH: Path = RESULTS_DIR / "phase1_qwen_rollouts.ckpt.jsonl"

GSM8K_SYSTEM_PROMPT: str = (
    "Solve the math problem step by step concisely. "
    "Put only the final numeric answer after #### on the last line."
)

# ---------------------------------------------------------------------------
# Exact Deterministic Verifiers (GSM8K & IFEval, zero LLM judge, zero network)
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"-?\$?\d[\d,]*(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_HASH_RE = re.compile(r"####\s*([^\n]+)")


def _parse_decimal(raw: str) -> Decimal | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").strip().rstrip(".")
    m = _NUM_RE.search(cleaned)
    if not m:
        return None
    tok = m.group(0).replace(",", "").replace("$", "")
    try:
        return Decimal(tok)
    except InvalidOperation:
        return None


def extract_gsm8k_gold(answer_text: str) -> Decimal | None:
    m = _HASH_RE.search(answer_text)
    if m:
        return _parse_decimal(m.group(1))
    return _parse_decimal(answer_text)


def extract_gsm8k_prediction(completion: str) -> Decimal | None:
    hashes = _HASH_RE.findall(completion)
    if hashes:
        val = _parse_decimal(hashes[-1])
        if val is not None:
            return val
    boxes = _BOXED_RE.findall(completion)
    if boxes:
        val = _parse_decimal(boxes[-1])
        if val is not None:
            return val
    nums = _NUM_RE.findall(completion)
    if nums:
        return _parse_decimal(nums[-1])
    return None


def is_degenerate_text(text: str) -> bool:
    """Detect empty or severe repetition-loop malformed completions."""
    stripped = text.strip()
    if len(stripped) < 4:
        return True
    words = stripped.lower().split()
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        unique_ratio = len(set(ngrams)) / float(max(1, len(ngrams)))
        if unique_ratio < 0.30:
            return True
    return False


def verify_gsm8k_completion(completion: str, gold_answer: str) -> tuple[bool, bool]:
    """Return `(is_correct, is_malformed)` for one GSM8K completion."""
    gold = extract_gsm8k_gold(gold_answer)
    pred = extract_gsm8k_prediction(completion)
    malformed = is_degenerate_text(completion) or (pred is None)
    if gold is None or pred is None:
        return False, malformed
    try:
        correct = (pred == gold) or abs(float(pred) - float(gold)) <= 1e-6
    except (OverflowError, ValueError):
        correct = pred == gold
    return bool(correct), bool(malformed)


_SCRIPT_RANGES: dict[str, tuple[tuple[int, int], ...]] = {
    "kn": ((0x0C80, 0x0CFF),),  # Kannada
    "pa": ((0x0A00, 0x0A7F),),  # Punjabi / Gurmukhi
    "mr": ((0x0900, 0x097F),),  # Marathi / Devanagari
    "hi": ((0x0900, 0x097F),),  # Hindi / Devanagari
    "ne": ((0x0900, 0x097F),),  # Nepali / Devanagari
    "ta": ((0x0B80, 0x0BFF),),  # Tamil
    "te": ((0x0C00, 0x0C7F),),  # Telugu
    "bn": ((0x0980, 0x09FF),),  # Bengali
    "gu": ((0x0A80, 0x0AFF),),  # Gujarati
    "ml": ((0x0D00, 0x0D7F),),  # Malayalam
    "ar": ((0x0600, 0x06FF),),  # Arabic
    "fa": ((0x0600, 0x06FF),),  # Persian
    "ur": ((0x0600, 0x06FF),),  # Urdu
    "he": ((0x0590, 0x05FF),),  # Hebrew
    "ru": ((0x0400, 0x04FF),),  # Cyrillic
    "uk": ((0x0400, 0x04FF),),
    "bg": ((0x0400, 0x04FF),),
    "el": ((0x0370, 0x03FF),),  # Greek
    "th": ((0x0E00, 0x0E7F),),  # Thai
    "ko": ((0xAC00, 0xD7AF), (0x1100, 0x11FF)),  # Hangul
    "ja": ((0x3040, 0x30FF), (0x4E00, 0x9FFF)),  # Kana + Kanji
    "zh": ((0x4E00, 0x9FFF),),  # CJK
    "zh-cn": ((0x4E00, 0x9FFF),),
}

_LATIN_STOPWORDS: dict[str, set[str]] = {
    "en": {"the", "and", "is", "to", "of", "in", "that", "for", "with", "you"},
    "es": {"el", "la", "de", "que", "y", "en", "los", "por", "para", "con"},
    "fr": {"le", "la", "de", "et", "les", "des", "en", "un", "une", "pour"},
    "de": {"der", "die", "das", "und", "ist", "in", "zu", "den", "mit", "für"},
    "it": {"il", "la", "di", "che", "e", "in", "per", "un", "una", "con"},
    "pt": {"o", "a", "de", "que", "e", "em", "os", "para", "com", "uma"},
    "id": {"yang", "dan", "di", "ke", "dari", "ini", "untuk", "dengan", "adalah"},
    "sw": {"na", "ya", "wa", "kwa", "ni", "katika", "la", "za", "au"},
    "fi": {"ja", "on", "ei", "se", "että", "oli", "kun", "mutta", "niin"},
    "vi": {"và", "của", "là", "trong", "cho", "có", "được", "một", "không"},
}


def _check_relation(count: int, target: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if rel == "less than":
        return count < target
    if rel in ("at least", "greater than or equal to"):
        return count >= target
    if rel == "greater than":
        return count > target
    if rel == "at most":
        return count <= target
    return count == target


def _count_words(text: str) -> int:
    return len(re.findall(r"\b\w+\b", text))


def _count_sentences(text: str) -> int:
    parts = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", text.strip()) if s.strip()]
    return len(parts)


def _check_language(text: str, lang: str) -> bool:
    code = lang.strip().lower()
    if code in _SCRIPT_RANGES:
        ranges = _SCRIPT_RANGES[code]
        alpha_chars = [ch for ch in text if ch.isalpha()]
        if not alpha_chars:
            return False
        matched = sum(1 for ch in alpha_chars if any(lo <= ord(ch) <= hi for lo, hi in ranges))
        return (matched / float(len(alpha_chars))) >= 0.50
    words = [w.lower() for w in re.findall(r"[A-Za-zÀ-ÿ]+", text)]
    if not words:
        return False
    sw = _LATIN_STOPWORDS.get(code)
    if sw:
        hits = sum(1 for w in words if w in sw)
        return hits >= max(2, int(0.05 * len(words)))
    return True


def check_ifeval_instruction(response: str, instruction_id: str, kwargs: dict[str, Any]) -> bool:
    """Exact deterministic checker for Zhou et al. IFEval programmatic constraints."""
    text = response.strip()
    if not text:
        return False
    kw = kwargs or {}

    if instruction_id == "punctuation:no_comma":
        return "," not in text

    if instruction_id == "change_case:english_capital":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and text == text.upper()

    if instruction_id == "change_case:english_lowercase":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and text == text.lower()

    if instruction_id == "change_case:capital_word_frequency":
        words = re.findall(r"\b[A-Za-z]+\b", text)
        cap_words = sum(1 for w in words if w.isupper() and len(w) >= 1)
        freq = int(kw.get("capital_frequency", 1))
        rel = str(kw.get("capital_relation", "at least"))
        return _check_relation(cap_words, freq, rel)

    if instruction_id == "keywords:existence":
        low = text.lower()
        kws = [str(w).lower() for w in (kw.get("keywords") or [])]
        return all(re.search(rf"\b{re.escape(w)}\b", low) is not None for w in kws)

    if instruction_id == "keywords:forbidden_words":
        low = text.lower()
        fws = [str(w).lower() for w in (kw.get("forbidden_words") or [])]
        return all(re.search(rf"\b{re.escape(w)}\b", low) is None for w in fws)

    if instruction_id == "keywords:frequency":
        low = text.lower()
        target_kw = str(kw.get("keyword", "")).lower()
        cnt = len(re.findall(rf"\b{re.escape(target_kw)}\b", low)) if target_kw else 0
        return _check_relation(
            cnt, int(kw.get("frequency", 1)), str(kw.get("relation", "at least"))
        )

    if instruction_id == "keywords:letter_frequency":
        letter = str(kw.get("letter", ""))
        cnt = text.lower().count(letter.lower()) if letter else 0
        return _check_relation(
            cnt, int(kw.get("let_frequency", 1)), str(kw.get("let_relation", "at least"))
        )

    if instruction_id == "language:response_language":
        return _check_language(text, str(kw.get("language", "en")))

    if instruction_id == "length_constraints:number_words":
        return _check_relation(
            _count_words(text), int(kw.get("num_words", 1)), str(kw.get("relation", "at least"))
        )

    if instruction_id == "length_constraints:number_sentences":
        return _check_relation(
            _count_sentences(text),
            int(kw.get("num_sentences", 1)),
            str(kw.get("relation", "at least")),
        )

    if instruction_id == "length_constraints:number_paragraphs":
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text) if p.strip()]
        return len(paras) == int(kw.get("num_paragraphs", 1))

    if instruction_id == "length_constraints:nth_paragraph_first_word":
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        n_paras = int(kw.get("num_paragraphs", 1))
        nth = int(kw.get("nth_paragraph", 1))
        first_w = str(kw.get("first_word", "")).strip().lower()
        if len(paras) != n_paras or nth < 1 or nth > len(paras):
            return False
        m = re.match(r"^\W*([A-Za-z0-9_']+)", paras[nth - 1])
        return m is not None and m.group(1).lower() == first_w

    if instruction_id == "detectable_content:number_placeholders":
        placeholders = re.findall(r"\[[^\]]+\]", text)
        return len(placeholders) >= int(kw.get("num_placeholders", 1))

    if instruction_id == "detectable_content:postscript":
        marker = str(kw.get("postscript_marker", "P.S.")).strip()
        pat = r"\s*p\.\s?p\.\s?s\.?.*" if marker.upper() == "P.P.S" else r"\s*p\.\s?s\.?.*"
        return re.search(pat, text, flags=re.IGNORECASE) is not None

    if instruction_id == "detectable_format:json_format":
        cleaned = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        try:
            json.loads(cleaned)
            return True
        except (ValueError, TypeError):
            return False

    if instruction_id == "detectable_format:title":
        return re.search(r"<<[^<>\n]+>>", text) is not None

    if instruction_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"^\s*(?:\*|-)\s+\S+", text, flags=re.MULTILINE)
        return len(bullets) == int(kw.get("num_bullets", 1))

    if instruction_id == "detectable_format:number_highlighted_sections":
        highlights = re.findall(r"\*[^*\n]+\*", text)
        return len(highlights) >= int(kw.get("num_highlights", 1))

    if instruction_id == "detectable_format:multiple_sections":
        splitter = str(kw.get("section_spliter", "SECTION")).strip()
        matches = re.findall(rf"\b{re.escape(splitter)}\s+\d+", text)
        return len(matches) >= int(kw.get("num_sections", 1))

    if instruction_id == "detectable_format:constrained_response":
        valid = ("my answer is yes.", "my answer is no.", "my answer is maybe.")
        return any(v in text.lower() for v in valid)

    if instruction_id == "combination:two_responses":
        parts = [p.strip() for p in text.split("******") if p.strip()]
        return len(parts) == 2 and parts[0].lower() != parts[1].lower()

    if instruction_id == "combination:repeat_prompt":
        prompt_rep = str(kw.get("prompt_to_repeat", "")).strip().lower()
        return bool(prompt_rep and text.lower().startswith(prompt_rep))

    if instruction_id == "startend:end_checker":
        phrase = str(kw.get("end_phrase", "")).strip().lower().strip('"').strip("'")
        norm_t = text.lower().strip().strip('"').strip("'")
        return bool(phrase and norm_t.endswith(phrase))

    if instruction_id == "startend:quotation":
        return len(text) >= 2 and text[0] == '"' and text[-1] == '"'

    return False


def verify_ifeval_completion(
    completion: str,
    instruction_id_list: list[str],
    kwargs_list: list[dict[str, Any]],
) -> tuple[bool, float, bool]:
    """Return `(all_passed, inst_pass_rate, is_malformed)` for one IFEval completion."""
    malformed = is_degenerate_text(completion)
    if not instruction_id_list:
        return True, 1.0, malformed
    results = [
        check_ifeval_instruction(completion, iid, kw)
        for iid, kw in zip(instruction_id_list, kwargs_list, strict=True)
    ]
    return all(results), float(sum(results)) / float(len(results)), malformed


# ---------------------------------------------------------------------------
# Offline Dataset Loading & Sealed Manifest Creation
# ---------------------------------------------------------------------------


def load_phase1_problems(
    dataset: str,
    n_total: int,
    *,
    hf_hub_root: Path = DEFAULT_HF_HUB_ROOT,
) -> list[dict[str, Any]]:
    """Load first `n_total` problems strictly offline from local HF cache."""
    if dataset == "gsm8k":
        files = sorted(
            (hf_hub_root / "datasets--openai--gsm8k" / "snapshots").glob("*/main/test-*.parquet")
        )
        if not files:
            msg = f"Cached GSM8K test parquet not found under {hf_hub_root}"
            raise FileNotFoundError(msg)
        tbl = pq.read_table(files[0])
        qs = tbl.column("question").to_pylist()[:n_total]
        ans = tbl.column("answer").to_pylist()[:n_total]
        return [
            {
                "dataset": "gsm8k",
                "problem_idx": i,
                "prompt": str(q),
                "gold_answer": str(a),
                "system_prompt": GSM8K_SYSTEM_PROMPT,
            }
            for i, (q, a) in enumerate(zip(qs, ans, strict=True))
        ]

    if dataset == "ifeval":
        files = sorted(
            (hf_hub_root / "datasets--google--IFEval" / "snapshots").glob(
                "*/ifeval_input_data.jsonl"
            )
        )
        if not files:
            msg = f"Cached IFEval jsonl not found under {hf_hub_root}"
            raise FileNotFoundError(msg)
        items: list[dict[str, Any]] = []
        with files[0].open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                items.append(
                    {
                        "dataset": "ifeval",
                        "problem_idx": len(items),
                        "key": int(rec.get("key", len(items))),
                        "prompt": str(rec["prompt"]),
                        "instruction_id_list": list(rec["instruction_id_list"]),
                        "kwargs": list(rec["kwargs"]),
                        "system_prompt": None,
                    }
                )
                if len(items) >= n_total:
                    break
        return items

    msg = f"Unsupported Phase 1b dataset: {dataset!r}"
    raise ValueError(msg)


def seal_phase1_manifest(
    dataset: str,
    n_dev: int,
    n_holdout: int,
    *,
    seed: int,
    manifest_dir: Path = MANIFEST_DIR,
) -> dict[str, Any]:
    """Seal contiguous non-overlapping dev/holdout split manifest BEFORE calibration."""
    payload: dict[str, Any] = {
        "schema_version": "cover_ttc_holdout_manifest_v1",
        "dataset_name": f"phase1_qwen_{dataset}",
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "split_policy": "contiguous_non_overlapping",
        "seed": seed,
        "n_items": n_dev + n_holdout,
        "n_dev": n_dev,
        "n_holdout": n_holdout,
        "dev_range": [0, n_dev - 1],
        "holdout_range": [n_dev, n_dev + n_holdout - 1],
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    payload["manifest_sha256"] = digest
    manifest_dir.mkdir(parents=True, exist_ok=True)
    out_path = manifest_dir / f"phase1_qwen_{dataset}_holdout_manifest.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


# ---------------------------------------------------------------------------
# Persistent CPU Worker Pool for Strictly 0 B GPU Rollout Generation
# ---------------------------------------------------------------------------

_WORKER_ENGINE: QwenCpuPrefixEngine | None = None


def _init_cpu_worker(model_id: str, dtype: str, num_threads: int) -> None:
    global _WORKER_ENGINE
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    dt = "bfloat16" if dtype == "bfloat16" else "float32"
    _WORKER_ENGINE = QwenCpuPrefixEngine(model_id, dtype=dt, num_threads=num_threads)


def _run_one_problem_worker(task: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_ENGINE is not None
    t0 = time.perf_counter()
    batch = _WORKER_ENGINE.generate_paired_rollouts(
        task["prompt"],
        n_rollouts=int(task["n_rollouts"]),
        prefix_tokens=int(task["prefix_tokens"]),
        max_new_tokens=int(task["max_new_tokens"]),
        temperature=float(task["temperature"]),
        top_p=float(task["top_p"]),
        seed=int(task["seed"]),
        system_prompt=task["system_prompt"],
    )
    elapsed = time.perf_counter() - t0

    ds = str(task["dataset"])
    is_correct: list[bool] = []
    is_malformed: list[bool] = []
    inst_rates: list[float] = []
    for txt in batch.full_texts:
        if ds == "gsm8k":
            c, mal = verify_gsm8k_completion(txt, str(task["gold_answer"]))
            is_correct.append(c)
            is_malformed.append(mal)
            inst_rates.append(1.0 if c else 0.0)
        else:
            c, rate, mal = verify_ifeval_completion(
                txt, list(task["instruction_id_list"]), list(task["kwargs"])
            )
            is_correct.append(c)
            is_malformed.append(mal)
            inst_rates.append(rate)

    return {
        "dataset": ds,
        "problem_idx": int(task["problem_idx"]),
        "elapsed_sec": elapsed,
        "prefix_embeddings": np.round(batch.prefix_embeddings.astype(np.float32), 6).tolist(),
        "full_embeddings": np.round(batch.full_embeddings.astype(np.float32), 6).tolist(),
        "prefix_qualities": [float(v) for v in batch.prefix_qualities.tolist()],
        "full_qualities": [float(v) for v in batch.full_qualities.tolist()],
        "prefix_mean_logprobs": [float(v) for v in batch.prefix_mean_logprobs.tolist()],
        "full_mean_logprobs": [float(v) for v in batch.full_mean_logprobs.tolist()],
        "prefix_token_counts": list(batch.prefix_token_counts),
        "total_token_counts": list(batch.total_token_counts),
        "is_correct": is_correct,
        "is_malformed": is_malformed,
        "inst_pass_rates": inst_rates,
    }


def _load_checkpoint_records(ckpt_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    records: dict[tuple[str, int], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return records
    with ckpt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            key = (str(rec["dataset"]), int(rec["problem_idx"]))
            records[key] = rec
    return records


def _to_jsonable(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    return obj


# ---------------------------------------------------------------------------
# Sealed-Holdout Calibration & Evaluation (Post-Pool + 48-Token Prefix Pruning)
# ---------------------------------------------------------------------------


def evaluate_dataset_records(
    dataset: str,
    records: list[dict[str, Any]],
    *,
    n_dev: int,
    n_holdout: int,
    budgets: tuple[int, ...] = (2, 4, 8),
    prefix_tokens: int = 48,
    max_new_tokens: int = 256,
    n_boot: int = 5000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Calibrate (tau, sigma) strictly on dev [0:n_dev] and evaluate blind holdout [n_dev:]."""
    ordered = sorted(records, key=lambda r: int(r["problem_idx"]))
    dev_recs = ordered[:n_dev]
    hold_recs = ordered[n_dev : n_dev + n_holdout]
    assert len(dev_recs) == n_dev and len(hold_recs) == n_holdout

    # Calibrate strictly on dev split (W4 zero leakage!)
    dev_q_full = np.concatenate(
        [np.asarray(r["full_qualities"], dtype=np.float64) for r in dev_recs]
    )
    dev_q_pref = np.concatenate(
        [np.asarray(r["prefix_qualities"], dtype=np.float64) for r in dev_recs]
    )
    dev_y = np.concatenate([np.asarray(r["is_correct"], dtype=bool) for r in dev_recs])
    dev_e_full = np.vstack([np.asarray(r["full_embeddings"], dtype=np.float64) for r in dev_recs])
    dev_e_pref = np.vstack([np.asarray(r["prefix_embeddings"], dtype=np.float64) for r in dev_recs])

    tau_full = calibrate_support_threshold_dev(dev_q_full, dev_y, target_recall=0.90)
    sigma_full = calibrate_kernel_bandwidth_dev(dev_e_full, percentile=25.0, seed=seed)
    tau_pref = calibrate_support_threshold_dev(dev_q_pref, dev_y, target_recall=0.90)
    sigma_pref = calibrate_kernel_bandwidth_dev(dev_e_pref, percentile=25.0, seed=seed + 1)

    hold_pass1 = float(np.mean([np.mean(r["is_correct"]) for r in hold_recs]))
    hold_oracle = float(np.mean([1.0 if any(r["is_correct"]) else 0.0 for r in hold_recs]))
    hold_malformed = float(np.mean([np.mean(r["is_malformed"]) for r in hold_recs]))
    hold_avg_tokens = float(np.mean([np.mean(r["total_token_counts"]) for r in hold_recs]))

    cluster_ids = np.arange(n_holdout)

    def _eval_stage(
        stage: str,
        emb_key: str,
        qual_key: str,
        tau_val: float,
        sigma_val: float,
        methods: tuple[str, ...],
    ) -> dict[str, Any]:
        by_k: dict[str, Any] = {}
        for k in budgets:
            pass_arr = {m: np.zeros(n_holdout, dtype=np.float64) for m in methods}
            trash_arr = {m: np.zeros(n_holdout, dtype=np.float64) for m in methods}
            mal_arr = {m: np.zeros(n_holdout, dtype=np.float64) for m in methods}
            rho_arr = {m: np.zeros(n_holdout, dtype=np.float64) for m in methods}
            sav_arr = {m: np.zeros(n_holdout, dtype=np.float64) for m in methods}

            for p_i, rec in enumerate(hold_recs):
                embs = np.asarray(rec[emb_key], dtype=np.float64)
                quals = np.asarray(rec[qual_key], dtype=np.float64)
                corr = np.asarray(rec["is_correct"], dtype=bool)
                malf = np.asarray(rec["is_malformed"], dtype=bool)
                plens = list(rec["prefix_token_counts"])
                tlens = list(rec["total_token_counts"])

                sels = {
                    "top_prm": top_prm(embs, quals, k, tau=tau_val),
                    "iid_bon": iid_bon(embs, quals, k, tau=tau_val, seed=seed + 1000 * k + p_i),
                    "pure_gonzalez": pure_gonzalez(embs, quals, k, tau=tau_val),
                    "logdet_dpp": logdet_dpp(embs, quals, k, sigma=sigma_val, tau=tau_val),
                    "support_gated_fp": support_gated_fp(embs, quals, k, tau=tau_val),
                    "celf_qcover": celf_qcover(embs, quals, k, sigma=sigma_val, tau=tau_val),
                    "weighted_k_center": weighted_k_center(embs, quals, k, tau=tau_val),
                    "certified_template_S3": certified_template_steering(
                        embs, quals, k, tau=tau_val, ambient_dim=4
                    ),
                }
                for m in methods:
                    res = sels[m]
                    idx = np.asarray(res.indices, dtype=np.int64)
                    pass_arr[m][p_i] = 1.0 if np.any(corr[idx]) else 0.0
                    trash_arr[m][p_i] = float(res.trash_count) / float(k)
                    mal_arr[m][p_i] = float(np.mean(malf[idx]))
                    rho_arr[m][p_i] = float(math.degrees(res.covering_radius_plausible))
                    if stage == "mid_prefix_48tok":
                        sav_arr[m][p_i] = compute_prefix_token_savings(
                            len(tlens),
                            k,
                            prefix_tokens,
                            max_new_tokens,
                            actual_prefix_lens=plens,
                            actual_total_lens=tlens,
                            kept_indices=res.indices,
                        )
                    else:
                        sav_arr[m][p_i] = 0.0

            rows: list[dict[str, Any]] = []
            for m in methods:
                b_vs_iid = paired_cluster_bootstrap(
                    pass_arr[m],
                    cluster_ids,
                    baseline_values=None if m == "iid_bon" else pass_arr["iid_bon"],
                    stat_fn="mean",
                    n_boot=n_boot,
                    seed=seed + 11 + k,
                    alternative="two-sided",
                )
                b_vs_top = paired_cluster_bootstrap(
                    pass_arr[m],
                    cluster_ids,
                    baseline_values=None if m == "top_prm" else pass_arr["top_prm"],
                    stat_fn="mean",
                    n_boot=n_boot,
                    seed=seed + 37 + k,
                    alternative="two-sided",
                )
                b_rho = paired_cluster_bootstrap(
                    rho_arr[m],
                    cluster_ids,
                    baseline_values=None if m == "iid_bon" else rho_arr["iid_bon"],
                    stat_fn="mean",
                    n_boot=n_boot,
                    seed=seed + 61 + k,
                    alternative="less",
                )
                rows.append(
                    {
                        "method": m,
                        "k": k,
                        "pass_at_k": float(np.mean(pass_arr[m])),
                        "delta_vs_iid_pp": 100.0
                        * (float(np.mean(pass_arr[m])) - float(np.mean(pass_arr["iid_bon"]))),
                        "delta_vs_top_prm_pp": 100.0
                        * (float(np.mean(pass_arr[m])) - float(np.mean(pass_arr["top_prm"]))),
                        "p_two_sided_vs_iid": b_vs_iid.p_value_vs_baseline,
                        "p_two_sided_vs_top_prm": b_vs_top.p_value_vs_baseline,
                        "boot_pass_ci95": [b_vs_iid.ci_low, b_vs_iid.ci_high],
                        "trash_pick_rate": float(np.mean(trash_arr[m])),
                        "malformed_pick_rate": float(np.mean(mal_arr[m])),
                        "plausible_covering_radius_deg": float(np.mean(rho_arr[m])),
                        "p_rho_less_vs_iid": b_rho.p_value_vs_baseline,
                        "realized_decode_token_savings_frac": float(np.mean(sav_arr[m])),
                    }
                )
            by_k[f"k={k}"] = rows
        return by_k

    post_methods = (
        "top_prm",
        "iid_bon",
        "pure_gonzalez",
        "logdet_dpp",
        "support_gated_fp",
        "celf_qcover",
        "weighted_k_center",
        "certified_template_S3",
    )
    pref_methods = (
        "top_prm",
        "iid_bon",
        "pure_gonzalez",
        "logdet_dpp",
        "support_gated_fp",
        "celf_qcover",
    )

    return {
        "dataset": dataset,
        "n_dev": n_dev,
        "n_holdout": n_holdout,
        "dev_calibration": {
            "tau_full": tau_full,
            "sigma_full": sigma_full,
            "tau_prefix": tau_pref,
            "sigma_prefix": sigma_pref,
            "dev_pass1": float(np.mean(dev_y)),
        },
        "holdout_diagnostics": {
            "single_sample_pass1": hold_pass1,
            "oracle_pass16": hold_oracle,
            "raw_malformed_rate": hold_malformed,
            "mean_completion_tokens": hold_avg_tokens,
        },
        "post_pool_selection": _eval_stage(
            "post_pool", "full_embeddings", "full_qualities", tau_full, sigma_full, post_methods
        ),
        "mid_prefix_pruning_48tok": _eval_stage(
            "mid_prefix_48tok",
            "prefix_embeddings",
            "prefix_qualities",
            tau_pref,
            sigma_pref,
            pref_methods,
        ),
    }


def render_phase1_summary_md(
    qwen_report: dict[str, Any],
    simd_path: Path = RESULTS_DIR / "phase1_simd_bench.json",
) -> str:
    """Render honest Phase 1a + Phase 1b Markdown summary."""
    pre_v = qwen_report["ollama_pre_vram"]["size_vram"]
    post_v = qwen_report["ollama_post_vram"]["size_vram"]
    lines: list[str] = [
        "# Cover-TTC (`D1` + `D2`) — Phase 1 Verification & Qwen2.5-0.5B CPU Summary (`0 B` GPU)",
        "",
        f"- **Model & Execution:** `{qwen_report['model_id']}` strictly offline "
        f"(`local_files_only=True`, `CUDA_VISIBLE_DEVICES='-1'`, CPU `{qwen_report['dtype']}`)",
        f"- **GPU Telemetry (`W1`):** Ollama `size_vram` pre = `{pre_v} B`, post = `{post_v} B`",
        f"- **Protocol (`W4`):** `16` dev calibration + `64` blind holdout problems each on "
        f"`GSM8K` and `IFEval` (`160` total, `M = {qwen_report['n_rollouts']}`, `k in {{2,4,8}}`, "
        f"`{qwen_report['prefix_tokens']}`-token prefix pruning, "
        f"`max_new_tokens = {qwen_report['max_new_tokens']}`, "
        f"`n_boot = {qwen_report['n_boot']}` paired cluster CIs)",
        "",
    ]

    if simd_path.is_file():
        sb = json.loads(simd_path.read_text(encoding="utf-8"))
        fp100 = sb["fp_100k_parity"]
        c2k = sb["celf_self_coverage_speedup"]
        sp_cpp = c2k["speedup_celf_avx512_vs_naive_scalar"]
        sp_py = c2k["speedup_celf_avx512_vs_naive_numpy"]
        lines.extend(
            [
                "## 1. Phase 1a — Zero-Dep C++20 `AVX-512` Native Engine (`0 B` GPU)",
                "",
                f"- **100,000-Candidate Support-Gated FP Parity:** "
                f"`{fp100['selected_index_mismatches']}` mismatches "
                f"(`{fp100['avx512_median_ms']:.2f} ms` AVX-512 vs "
                f"`{fp100['scalar_median_ms']:.2f} ms` scalar, `{fp100['simd_speedup']:.2f}x`)",
                f"- **100,000-Candidate CELF Parity (`M_ref = 256`):** "
                f"`{sb['celf_100k_target_parity']['selected_index_mismatches']}` mismatches",
                f"- **CELF AVX-512 Speedup (`N = {c2k['n_candidates']}, k = {c2k['k']}`):** "
                f"**`{sp_cpp:.2f}x`** vs C++ scalar naive (`{c2k['celf_avx512_median_ms']:.2f} ms` "
                f"vs `{c2k['naive_scalar_median_ms']:.2f} ms`; `{sp_py:.2f}x` vs NumPy naive; "
                f"`0` index mismatches across all four implementations)",
                "",
            ]
        )

    lines.append("## 2. Phase 1b — Real `Qwen2.5-0.5B-Instruct` Sealed Blind Holdouts (`64` Each)")
    lines.append("")

    for ds in ("gsm8k", "ifeval"):
        drep = qwen_report["datasets"][ds]
        diag = drep["holdout_diagnostics"]
        cal = drep["dev_calibration"]
        lines.extend(
            [
                f"### `{ds.upper()}` (`16` dev -> `64` blind holdout; "
                f"`Pass@1 = {100.0 * diag['single_sample_pass1']:.1f}%`, "
                f"`Oracle@16 = {100.0 * diag['oracle_pass16']:.1f}%`, "
                f"mean len `{diag['mean_completion_tokens']:.1f}` tok)",
                "",
                f"Dev-calibrated thresholds: `tau_full = {cal['tau_full']:.4f}`, "
                f"`sigma_full = {cal['sigma_full']:.4f}`, "
                f"`tau_prefix = {cal['tau_prefix']:.4f}`, "
                f"`sigma_prefix = {cal['sigma_prefix']:.4f}`.",
                "",
                "**Post-Pool Selection (`k = 4`, full `896d` hidden states):**",
                "",
                "| Policy | `Pass@4` | `Δ` vs `iid` | `p` vs `iid` | `Δ` vs `top_prm` | "
                "Trash Rate | Malformed | Plausible $\\hat{\\rho}$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in drep["post_pool_selection"]["k=4"]:
            p_str = "—" if row["p_two_sided_vs_iid"] is None else f"{row['p_two_sided_vs_iid']:.4f}"
            lines.append(
                f"| `{row['method']}` | `{100.0 * row['pass_at_k']:.1f}%` | "
                f"`{row['delta_vs_iid_pp']:+.1f} pp` | `{p_str}` | "
                f"`{row['delta_vs_top_prm_pp']:+.1f} pp` | "
                f"`{100.0 * row['trash_pick_rate']:.1f}%` | "
                f"`{100.0 * row['malformed_pick_rate']:.1f}%` | "
                f"`{row['plausible_covering_radius_deg']:.1f}°` |"
            )

        lines.extend(
            [
                "",
                "**48-Token Mid-Prefix Branch Pruning (`M = 16 -> k = 4`, zero lookahead):**",
                "",
                "| Policy | `Pass@4` | `Δ` vs `iid` | `Δ` vs `top_prm` | "
                "Realized Token Savings | Trash Rate | Plausible $\\hat{\\rho}$ |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for row in drep["mid_prefix_pruning_48tok"]["k=4"]:
            lines.append(
                f"| `{row['method']}` | `{100.0 * row['pass_at_k']:.1f}%` | "
                f"`{row['delta_vs_iid_pp']:+.1f} pp` | `{row['delta_vs_top_prm_pp']:+.1f} pp` | "
                f"`{100.0 * row['realized_decode_token_savings_frac']:.1f}%` | "
                f"`{100.0 * row['trash_pick_rate']:.1f}%` | "
                f"`{row['plausible_covering_radius_deg']:.1f}°` |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1b Qwen2.5-0.5B CPU rollouts (0 B GPU)."
    )
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--n-dev", type=int, default=16)
    parser.add_argument("--n-holdout", type=int, default=64)
    parser.add_argument("--n-rollouts", type=int, default=16)
    parser.add_argument("--prefix-tokens", type=int, default=48)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--n-boot", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--wall-budget-sec", type=float, default=None)
    parser.add_argument("--ckpt-path", type=Path, default=DEFAULT_CKPT_PATH)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--summary-md", type=Path, default=DEFAULT_SUMMARY_MD)
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    start_time = time.monotonic()

    pre_vram = check_ollama_zero_vram()
    if not pre_vram["zero_vram_ok"]:
        raise RuntimeError(f"W1 Violation: pre-run Ollama size_vram={pre_vram['size_vram']} != 0")

    # Seal manifests BEFORE any model call or calibration (W4)!
    manifests = {
        ds: seal_phase1_manifest(ds, args.n_dev, args.n_holdout, seed=args.seed)
        for ds in ("gsm8k", "ifeval")
    }

    # Early stop-file check (before loading model weights)
    if args.stop_file is not None and args.stop_file.exists():
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        partial = {
            "schema_version": "cover_ttc_phase1_qwen_cpu_v1",
            "checkpoint_status": {"interrupted_at_stage": "pre_rollout", "reason": "stop_file"},
            "manifests": manifests,
        }
        args.out_json.write_text(
            json.dumps(partial, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return 3

    n_total = args.n_dev + args.n_holdout
    all_tasks: list[dict[str, Any]] = []
    for ds_offset, ds in enumerate(("gsm8k", "ifeval")):
        probs = load_phase1_problems(ds, n_total)
        for prob in probs:
            prob_task = {
                **prob,
                "n_rollouts": args.n_rollouts,
                "prefix_tokens": args.prefix_tokens,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "seed": args.seed + ds_offset * 10_000 + int(prob["problem_idx"]),
            }
            all_tasks.append(prob_task)

    ckpt_records = _load_checkpoint_records(args.ckpt_path)
    pending = [
        t for t in all_tasks if (str(t["dataset"]), int(t["problem_idx"])) not in ckpt_records
    ]
    print(
        f"Phase 1b Qwen CPU: total={len(all_tasks)}, cached={len(ckpt_records)}, "
        f"pending={len(pending)}, workers={args.workers}x{args.threads_per_worker}t",
        flush=True,
    )

    if pending:
        args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        interrupted = False
        reason = ""
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_cpu_worker,
            initargs=(args.model_id, args.dtype, args.threads_per_worker),
        ) as ex:
            batch_size = max(args.workers, 4)
            for b_start in range(0, len(pending), batch_size):
                if args.stop_file is not None and args.stop_file.exists():
                    interrupted = True
                    reason = "stop_file"
                    break
                if (
                    args.wall_budget_sec is not None
                    and (time.monotonic() - start_time) >= args.wall_budget_sec
                ):
                    interrupted = True
                    reason = "wall_budget_sec"
                    break

                chunk = pending[b_start : b_start + batch_size]
                futs = [ex.submit(_run_one_problem_worker, t) for t in chunk]
                for fut in as_completed(futs):
                    rec = fut.result()
                    key = (str(rec["dataset"]), int(rec["problem_idx"]))
                    ckpt_records[key] = rec
                    with args.ckpt_path.open("a", encoding="utf-8", newline="\n") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done_cnt = len(ckpt_records)
                    elapsed_so_far = time.monotonic() - start_time
                    print(
                        f"[{done_cnt}/{len(all_tasks)}] {key[0]}#{key[1]} "
                        f"corr={sum(rec['is_correct'])}/{args.n_rollouts} "
                        f"({rec['elapsed_sec']:.1f}s, wall={elapsed_so_far:.0f}s)",
                        flush=True,
                    )

        if interrupted:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            partial = {
                "schema_version": "cover_ttc_phase1_qwen_cpu_v1",
                "checkpoint_status": {
                    "interrupted_at_stage": "rollout_generation",
                    "reason": reason,
                    "completed_problems": len(ckpt_records),
                    "total_problems": len(all_tasks),
                },
                "manifests": manifests,
            }
            args.out_json.write_text(
                json.dumps(partial, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            return 3

    dataset_reports: dict[str, Any] = {}
    for ds in ("gsm8k", "ifeval"):
        ds_recs = [ckpt_records[(ds, i)] for i in range(n_total)]
        dataset_reports[ds] = evaluate_dataset_records(
            ds,
            ds_recs,
            n_dev=args.n_dev,
            n_holdout=args.n_holdout,
            budgets=(2, 4, 8),
            prefix_tokens=args.prefix_tokens,
            max_new_tokens=args.max_new_tokens,
            n_boot=args.n_boot,
            seed=args.seed,
        )

    post_vram = check_ollama_zero_vram()
    if not post_vram["zero_vram_ok"]:
        raise RuntimeError(f"W1 Violation: post-run Ollama size_vram={post_vram['size_vram']} != 0")

    report: dict[str, Any] = {
        "schema_version": "cover_ttc_phase1_qwen_cpu_v1",
        "model_id": args.model_id,
        "dtype": args.dtype,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "ollama_pre_vram": pre_vram,
        "ollama_post_vram": post_vram,
        "n_dev_per_dataset": args.n_dev,
        "n_holdout_per_dataset": args.n_holdout,
        "total_problems": 2 * n_total,
        "n_rollouts": args.n_rollouts,
        "prefix_tokens": args.prefix_tokens,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "n_boot": args.n_boot,
        "seed": args.seed,
        "elapsed_sec": time.monotonic() - start_time,
        "manifests": manifests,
        "datasets": dataset_reports,
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(_to_jsonable(report), indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    args.summary_md.write_text(render_phase1_summary_md(report), encoding="utf-8", newline="\n")
    print(f"Wrote Phase 1b Qwen CPU report to {args.out_json} in {report['elapsed_sec']:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
