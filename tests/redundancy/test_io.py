"""Tests for catalog loading and JSON schema validation."""

import json
import tempfile
from pathlib import Path

import pytest

from mpdeclare.constraints import AnnotatedConstraint, BinaryConstraint, UnaryConstraint
from mpdeclare.redundancy import load_catalog


def _write_catalog(records: list, tmp_path: Path) -> Path:
    p = tmp_path / "test_catalog.json"
    p.write_text(json.dumps(records))
    return p


def test_load_binary_constraint(tmp_path):
    records = [
        {
            "constraint": {
                "kind": "binary_constraint",
                "type": "Indirect",
                "source_events": ["A"],
                "target_events": ["B"],
                "activity_activation": "Source",
                "activation_condition": None,
                "time_condition_min_sec": None,
                "time_condition_max_sec": None,
            },
            "support": 0.8,
            "index": 0,
        }
    ]
    path = _write_catalog(records, tmp_path)
    loaded = load_catalog(path)
    assert len(loaded) == 1
    assert isinstance(loaded[0], AnnotatedConstraint)
    assert isinstance(loaded[0].constraint, BinaryConstraint)
    assert loaded[0].constraint.kind == "binary_constraint"
    assert loaded[0].support == 0.8


def test_load_unary_constraint(tmp_path):
    records = [
        {
            "constraint": {
                "kind": "unary_constraint",
                "type": "VacuousExistence",
                "events": ["A"],
                "n": 1,
                "activation_condition": None,
            },
            "support": 1.0,
        }
    ]
    path = _write_catalog(records, tmp_path)
    loaded = load_catalog(path)
    assert isinstance(loaded[0].constraint, UnaryConstraint)
    assert loaded[0].constraint.kind == "unary_constraint"


def test_load_assigns_index(tmp_path):
    records = [
        {"constraint": {"kind": "binary_constraint", "type": "Direct", "source_events": ["A"],
                        "target_events": ["B"], "activity_activation": "Source",
                        "activation_condition": None,
                        "time_condition_min_sec": None, "time_condition_max_sec": None},
         "support": 0.5},
        {"constraint": {"kind": "unary_constraint", "type": "Existence", "events": ["A"], "n": 1,
                        "activation_condition": None},
         "support": 0.9},
    ]
    path = _write_catalog(records, tmp_path)
    loaded = load_catalog(path)
    assert loaded[0].index == 0
    assert loaded[1].index == 1


def test_load_missing_support_raises(tmp_path):
    records = [{"constraint": {"kind": "unary_constraint", "type": "Existence",
                                "events": ["A"], "n": 1, "activation_condition": None}}]
    path = _write_catalog(records, tmp_path)
    with pytest.raises(ValueError, match="support"):
        load_catalog(path)


def test_load_not_a_list_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text('{"not": "a list"}')
    with pytest.raises(ValueError, match="JSON list"):
        load_catalog(path)


def test_load_example_catalog():
    """Integration: load one of the included catalogs from the catalogs_base/ dir."""
    catalog_dir = Path(__file__).parent.parent.parent / "catalogs_base"
    path = catalog_dir / "bpic_2013_open_problems.json"
    if not path.exists():
        pytest.skip("catalog file not found")
    loaded = load_catalog(path)
    assert len(loaded) > 0
    for m in loaded:
        assert m.constraint.kind in ("binary_constraint", "unary_constraint")
        assert 0.0 <= m.support <= 1.0
