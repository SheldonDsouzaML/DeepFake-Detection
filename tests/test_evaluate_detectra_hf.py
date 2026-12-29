from types import SimpleNamespace

import pytest

from scripts.evaluate_detectra_hf import LABELS, resolve_label


@pytest.mark.parametrize(
    ("value", "expected"),
    [("real", 0), ("nature", 0), ("authentic", 0),
     ("fake", 1), ("ai", 1), ("ai_generated", 1), ("synthetic", 1)],
)
def test_resolve_string_labels(value, expected):
    assert resolve_label(value, None) == expected


def test_resolve_integer_class_label():
    feature = SimpleNamespace(names=["nature", "ai"])
    assert resolve_label(0, feature) == 0
    assert resolve_label(1, feature) == 1


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError, match="Unsupported dataset label"):
        resolve_label("edited", None)


def test_integer_label_requires_class_names():
    with pytest.raises(ValueError, match="cannot be mapped"):
        resolve_label(0, None)
