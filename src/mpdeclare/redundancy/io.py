"""I/O helpers for constraint catalogs.

The constraint catalogs in ``catalogs_base/`` and ``catalogs_conflict_free/`` are JSON files where each record
has the shape::

    {
        "constraint": {
            "kind": "binary_constraint" | "unary_constraint",
            ...fields...
        },
        "support": float,
        "activation_support": float | null,
        "confidence": float | null,
        "population_support": float | null,
        "tags": [str, ...],
        "index": int
    }

Use :func:`load_catalog` to deserialise a catalog file into a list of
:class:`~mpdeclare.constraints.AnnotatedConstraint` instances that can be
fed directly into :class:`~mpdeclare.redundancy.IncrementalSFAReducer`.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from mpdeclare.constraints import (
    AnnotatedConstraint,
    BinaryConstraint,
    UnaryConstraint,
)

_adapter: TypeAdapter | None = None


def _get_adapter() -> TypeAdapter:
    global _adapter
    if _adapter is None:
        from typing import Annotated, Union
        from pydantic import Field
        ConstraintUnion = Annotated[
            Union[BinaryConstraint, UnaryConstraint],
            Field(discriminator="kind"),
        ]
        _adapter = TypeAdapter(ConstraintUnion)
    return _adapter


def load_catalog(path: str | Path) -> list[AnnotatedConstraint]:
    """Load a constraint catalog JSON file into a list of :class:`~mpdeclare.constraints.AnnotatedConstraint`.

    The catalog format is a JSON list of records as described in the
    module docstring. Each record is validated against the Pydantic
    model; unknown fields are ignored.

    Each loaded constraint is assigned ``index`` equal to its
    position in the JSON list (0-based). If the record already has an
    ``index`` field, that value is used instead.

    Parameters
    ----------
    path:
        Path to the JSON catalog file (e.g. ``catalogs_conflict_free/bpic_2012.json``).

    Returns
    -------
    list[AnnotatedConstraint]
        The loaded constraints with all support metrics populated.

    Raises
    ------
    ValueError
        If the file is not a JSON list, or if a record is missing the
        required ``support`` field.
    """
    path = Path(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(
            f"expected a JSON list at top level of {path}, got {type(records).__name__}"
        )

    adapter = _get_adapter()
    out: list[AnnotatedConstraint] = []
    for i, rec in enumerate(records):
        constraint_payload = rec.get("constraint")
        if constraint_payload is None:
            raise ValueError(f"record {i} in {path} has no 'constraint' field")
        constraint = adapter.validate_python(constraint_payload)

        # Accept "support" (new) or "plain_support" (legacy) field.
        if "support" in rec:
            support_val = float(rec["support"])
        elif "plain_support" in rec:
            support_val = float(rec["plain_support"])
        else:
            raise ValueError(f"record {i} in {path} has no 'support' field")

        # Accept "index" (new) or "emit_idx" (legacy) field.
        index_raw = rec.get("index") if "index" in rec else rec.get("emit_idx")
        record_index = int(index_raw) if index_raw is not None else i

        # Accept new field names with legacy fallbacks.
        act_sup = rec.get("activation_support") if "activation_support" in rec else rec.get("conditional_support")
        conf = rec.get("confidence") if "confidence" in rec else rec.get("conditional_confidence")
        pop_sup = rec.get("population_support") if "population_support" in rec else rec.get("case_support")
        tags_raw = rec.get("tags") if "tags" in rec else rec.get("triggers", [])

        out.append(
            AnnotatedConstraint(
                constraint=constraint,
                support=support_val,
                activation_support=(None if act_sup is None else float(act_sup)),
                confidence=(None if conf is None else float(conf)),
                population_support=(None if pop_sup is None else float(pop_sup)),
                tags=frozenset(tags_raw),
                index=record_index,
            )
        )
    return out


__all__ = ["load_catalog"]
