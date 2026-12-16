"""Standalone drop-in Cover-TTC adapter contract for optional future AgentEvolve wiring.

Strictly zero edits to `AgentEvolve`: this adapter lives cleanly inside
`cover_ttc.adapters` and honors AgentEvolve's island roles (`explorer` / `exploiter` /
`polisher`), mandatory evidence-backed `EXEMPT_SOURCES`, and Stage-1 behavioral
fingerprint deduplication before applying Q-Cover-TTC selection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from cover_ttc.algorithms import (
    DEFAULT_SPHERICAL_CERT_ROOT,
    SelectionResult,
    celf_qcover,
    certified_template_steering,
    support_gated_fp,
    top_prm,
    weighted_k_center,
)

IslandRole = Literal["explorer", "exploiter", "polisher"]
CoverMode = Literal["support_gated_fp", "celf_qcover", "weighted_k_center", "certified_template"]

DEFAULT_EXEMPT_SOURCES: tuple[str, ...] = (
    "vise",
    "s_code",
    "i2s",
    "rule_immune_xpass",
    "optuna",
    "constant_polish",
)


def is_exempt_source(
    mutation_source: str | None,
    *,
    exempt_sources: Sequence[str] = DEFAULT_EXEMPT_SOURCES,
) -> bool:
    """Return True iff `mutation_source` is exempt from diversity gating."""
    if not mutation_source:
        return False
    norm = str(mutation_source).strip().lower()
    return norm in {s.lower() for s in exempt_sources}


def infer_island_role(island: str, explicit_role: IslandRole | None = None) -> IslandRole:
    """Resolve AgentEvolve island role (explorer vs exploiter vs polisher)."""
    if explicit_role is not None:
        return explicit_role
    low = str(island).strip().lower()
    if "explor" in low:
        return "explorer"
    if "polish" in low or "optuna" in low:
        return "polisher"
    return "exploiter"


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    """Single evolutionary candidate record passed into the Cover-TTC adapter."""

    candidate_id: str
    embedding: Sequence[float] | np.ndarray
    prior_score: float
    mutation_source: str = "diff_edit"
    island: str = "explorer_0"
    behavior_fingerprint: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class AdapterConfig:
    """Configuration for AgentEvolveCoverAdapter (strictly dev-calibrated thresholds)."""

    mode: CoverMode = "support_gated_fp"
    tau: float = 0.35
    sigma: float = 0.65
    ambient_dim: int = 4
    dedup_by_fingerprint: bool = True
    explorer_only_diversity: bool = True
    exempt_sources: tuple[str, ...] = DEFAULT_EXEMPT_SOURCES


@dataclass(frozen=True, slots=True)
class AdapterSelectionReceipt:
    """Auditable JSON-serializable selection receipt returned to AgentEvolve callers."""

    selected_ids: tuple[str, ...]
    exempt_preserved_ids: tuple[str, ...]
    dedup_dropped_ids: tuple[str, ...]
    island_role: IslandRole
    mode_used: str
    trash_count: int
    covering_radius_plausible: float
    diagnostics: dict[str, float | int | bool | str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_ids": list(self.selected_ids),
            "exempt_preserved_ids": list(self.exempt_preserved_ids),
            "dedup_dropped_ids": list(self.dedup_dropped_ids),
            "island_role": self.island_role,
            "mode_used": self.mode_used,
            "trash_count": self.trash_count,
            "covering_radius_plausible": self.covering_radius_plausible,
            "diagnostics": dict(self.diagnostics),
        }


class AgentEvolveCoverAdapter:
    """Drop-in Q-Cover-TTC parent/candidate pool selector for AgentEvolve."""

    def __init__(self, config: AdapterConfig | None = None) -> None:
        self.config = config or AdapterConfig()

    def select(
        self,
        candidates: Sequence[CandidateRecord],
        budget_k: int,
        *,
        island: str | None = None,
        explicit_role: IslandRole | None = None,
    ) -> AdapterSelectionReceipt:
        """Select up to `budget_k` candidates respecting AgentEvolve invariants."""
        if budget_k < 1:
            msg = f"budget_k must be >= 1, got {budget_k}"
            raise ValueError(msg)
        if not candidates:
            msg = "candidates must be non-empty"
            raise ValueError(msg)

        eff_island = island if island is not None else candidates[0].island
        role = infer_island_role(eff_island, explicit_role=explicit_role)

        # 1. Stage-1 behavioral fingerprint deduplication (keep highest prior_score, lowest index)
        dedup_kept: list[CandidateRecord] = []
        dedup_dropped: list[str] = []
        if self.config.dedup_by_fingerprint:
            best_by_fp: dict[str, int] = {}
            for cand in candidates:
                fp = cand.behavior_fingerprint
                if not fp:
                    dedup_kept.append(cand)
                    continue
                if fp not in best_by_fp:
                    best_by_fp[fp] = len(dedup_kept)
                    dedup_kept.append(cand)
                else:
                    prev_pos = best_by_fp[fp]
                    if cand.prior_score > dedup_kept[prev_pos].prior_score:
                        dedup_dropped.append(dedup_kept[prev_pos].candidate_id)
                        dedup_kept[prev_pos] = cand
                    else:
                        dedup_dropped.append(cand.candidate_id)
        else:
            dedup_kept = list(candidates)

        # 2. Separate mandatory exempt sources (always preserved up to budget_k, sorted by prior)
        exempt_cands = [
            c
            for c in dedup_kept
            if is_exempt_source(c.mutation_source, exempt_sources=self.config.exempt_sources)
        ]
        regular_cands = [
            c
            for c in dedup_kept
            if not is_exempt_source(c.mutation_source, exempt_sources=self.config.exempt_sources)
        ]
        exempt_cands.sort(key=lambda c: -float(c.prior_score))
        chosen_exempt = exempt_cands[:budget_k]
        exempt_ids = tuple(c.candidate_id for c in chosen_exempt)
        remaining_k = min(budget_k - len(chosen_exempt), len(regular_cands))

        if remaining_k <= 0 or not regular_cands:
            return AdapterSelectionReceipt(
                selected_ids=exempt_ids,
                exempt_preserved_ids=exempt_ids,
                dedup_dropped_ids=tuple(dedup_dropped),
                island_role=role,
                mode_used="exempt_only",
                trash_count=0,
                covering_radius_plausible=0.0,
                diagnostics={"pool_after_dedup": len(dedup_kept)},
            )

        embs = np.vstack([np.asarray(c.embedding, dtype=np.float64) for c in regular_cands])
        quals = np.array([float(c.prior_score) for c in regular_cands], dtype=np.float64)

        # 3. Island-role dispatch: exploiter/polisher islands stay pure quality unless overridden
        if self.config.explorer_only_diversity and role != "explorer":
            sel_res: SelectionResult = top_prm(embs, quals, remaining_k, tau=self.config.tau)
        elif self.config.mode == "support_gated_fp":
            sel_res = support_gated_fp(embs, quals, remaining_k, tau=self.config.tau)
        elif self.config.mode == "celf_qcover":
            sel_res = celf_qcover(
                embs, quals, remaining_k, sigma=self.config.sigma, tau=self.config.tau
            )
        elif self.config.mode == "weighted_k_center":
            sel_res = weighted_k_center(embs, quals, remaining_k, tau=self.config.tau)
        elif self.config.mode == "certified_template":
            sel_res = certified_template_steering(
                embs,
                quals,
                remaining_k,
                tau=self.config.tau,
                ambient_dim=self.config.ambient_dim,
                cert_root=DEFAULT_SPHERICAL_CERT_ROOT,
            )
        else:
            msg = f"Unsupported adapter mode: {self.config.mode!r}"
            raise ValueError(msg)

        regular_selected_ids = tuple(regular_cands[i].candidate_id for i in sel_res.indices)
        all_selected = exempt_ids + regular_selected_ids
        return AdapterSelectionReceipt(
            selected_ids=all_selected,
            exempt_preserved_ids=exempt_ids,
            dedup_dropped_ids=tuple(dedup_dropped),
            island_role=role,
            mode_used=sel_res.method,
            trash_count=sel_res.trash_count,
            covering_radius_plausible=sel_res.covering_radius_plausible,
            diagnostics={
                **sel_res.diagnostics,
                "pool_after_dedup": len(dedup_kept),
                "regular_pool_size": len(regular_cands),
            },
        )
