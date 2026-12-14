"""Redundancy removal for MP-Declare constraint catalogs.

Public API
----------

:class:`IncrementalSFAReducer`
    The incremental SFA-product reducer described in the paper.
    Run :meth:`~IncrementalSFAReducer.reduce` on a list of
    :class:`~mpdeclare.constraints.AnnotatedConstraint` instances to
    obtain a :class:`ReductionReport`.

:func:`load_catalog`
    Load a JSON catalog file (e.g. from ``catalogs_conflict_free/``) into a list
    of :class:`~mpdeclare.constraints.AnnotatedConstraint` instances.

:class:`ReductionReport`
    Algorithm-agnostic output of a reduction run: kept constraints,
    dropped constraints, held-back constraints (out of scope), and
    runtime.
"""

from mpdeclare.redundancy.base import ReductionReport, StrategyCapabilities
from mpdeclare.redundancy.io import load_catalog
from mpdeclare.redundancy.reducer import IncrementalSFAReducer

__all__ = [
    "IncrementalSFAReducer",
    "ReductionReport",
    "StrategyCapabilities",
    "load_catalog",
]
