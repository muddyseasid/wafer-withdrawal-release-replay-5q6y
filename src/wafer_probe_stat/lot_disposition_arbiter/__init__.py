"""Public API for lot_disposition_arbiter."""

from .contracts import (
    DispositionAction,
    DispositionContext,
    DispositionDecision,
    DispositionRuleSpec,
)
from .service import (
    DEFAULT_RULE_REGISTRY,
    LotDispositionArbiter,
    compute_decision_idempotency_key,
)

__all__ = [
    "DEFAULT_RULE_REGISTRY",
    "DispositionAction",
    "DispositionContext",
    "DispositionDecision",
    "DispositionRuleSpec",
    "LotDispositionArbiter",
    "compute_decision_idempotency_key",
]
