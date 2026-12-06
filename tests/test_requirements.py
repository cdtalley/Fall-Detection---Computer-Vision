"""Guardrails for dependency hygiene (the CV stack is exercised in notebooks, not CI)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_pickle_mixin_removed():
    req = (ROOT / "requirements.txt").read_text().lower()
    assert "pickle-mixin" not in req


def test_requests_is_patched():
    pins = [line.strip() for line in (ROOT / "requirements.txt").read_text().splitlines() if line.startswith("requests")]
    assert pins, "requests must stay declared"
    assert any("2.32.4" in line or (">=" in line and "2.32" in line) for line in pins)
