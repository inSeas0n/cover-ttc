"""Standalone external adapter contracts exported by Cover-TTC."""

from cover_ttc.adapters.agent_evolve_adapter import (
    DEFAULT_EXEMPT_SOURCES,
    AdapterConfig,
    AdapterSelectionReceipt,
    AgentEvolveCoverAdapter,
    CandidateRecord,
    infer_island_role,
    is_exempt_source,
)

__all__ = [
    "DEFAULT_EXEMPT_SOURCES",
    "AdapterConfig",
    "AdapterSelectionReceipt",
    "AgentEvolveCoverAdapter",
    "CandidateRecord",
    "infer_island_role",
    "is_exempt_source",
]
