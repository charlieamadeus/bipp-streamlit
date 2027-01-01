from unittest.mock import patch

import pandas as pd
import pytest

from bipp import ccir
from scripts import snapshot


@pytest.fixture
def healthy(monkeypatch):
    frame = pd.DataFrame({"as_of_date": ["2026-12-30"], "h100": [1.0], "h200": [1.0], "b200": [1.0]})
    monkeypatch.setattr(snapshot, "fetch_ornn_panel", lambda: frame)
    for name in ("fetch_hardware", "fetch_tokens", "fetch_credit"):
        monkeypatch.setattr(snapshot.ccir_pages, name, lambda: frame)
    monkeypatch.setattr(snapshot.store, "append",
                        lambda name, frame: {"added": 0, "already_present": 1, "total": 1})
    monkeypatch.setattr(snapshot.store, "coverage", lambda: pd.DataFrame({"series": ["x"]}))


def test_known_rates_closure_warns_and_passes(healthy, capsys):
    with patch.object(ccir, "fetch_catalog", side_effect=ccir.RatesWithdrawn("web page.")):
        assert snapshot.main() == 0
    assert "::warning title=Known feed closure::rates" in capsys.readouterr().out


def test_other_rates_error_still_fails(healthy):
    with patch.object(ccir, "fetch_catalog", side_effect=KeyError("as_of_date")):
        assert snapshot.main() == 1


def test_other_feed_failure_still_fails_during_the_closure(healthy, monkeypatch):
    monkeypatch.setattr(snapshot.ccir_pages, "fetch_credit", lambda: pd.DataFrame())
    with patch.object(ccir, "fetch_catalog", side_effect=ccir.RatesWithdrawn("web page.")):
        assert snapshot.main() == 1
