import pytest

from bench import freeze


def test_nothing_has_changed_since_the_freeze():
    assert freeze.changed() == []


def test_a_change_is_noticed(monkeypatch):
    now = freeze.hashes()
    monkeypatch.setattr(freeze, "hashes", lambda: {**now, "lyapunov/policy.yaml": "other"})
    with pytest.raises(freeze.NotFrozen, match="policy.yaml"):
        freeze.require_frozen()
