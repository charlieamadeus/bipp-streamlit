"""Observed-series and credit-label regressions, with no live feed requests."""

import numpy as np
import pandas as pd
import pytest

import app_v4 as app


def observations(days, values):
    return pd.DataFrame({"as_of_date": days, "compute_per_btc": values})


def observed_traces(figure):
    return [trace for trace in figure.data if trace.showlegend is not False]


def test_power_rebases_on_first_exact_shared_day_and_keeps_both_histories():
    ccir = observations(["2026-07-03", "2026-07-05"], [10, 20])
    ornn = observations(["2026-07-01", "2026-07-04", "2026-07-05", "2026-07-06"], [2, 4, 5, 10])
    traces = observed_traces(app.chart_power(ccir, ornn))
    assert len(traces) == 2
    assert list(traces[0].y) == [50, 100]
    assert list(traces[1].y) == [40, 80, 100, 200]
    assert len(traces[1].x) == len(ornn)
    assert "5 July 2026" in app.power_basis(ccir, ornn)[1]


def test_disjoint_power_dates_use_explicit_own_start_without_borrowing_an_anchor():
    ccir = observations(["2026-07-03", "2026-07-05"], [10, 20])
    ornn = observations(["2026-07-01", "2026-07-04"], [2, 4])
    traces = observed_traces(app.chart_power(ccir, ornn))
    assert len(traces) == 2
    assert all(list(trace.y) == [100, 200] for trace in traces)
    assert all("own start = 100" in trace.name for trace in traces)
    assert "No shared observation date" in app.power_basis(ccir, ornn)[1]


@pytest.mark.parametrize("ornn", [None, pd.DataFrame()])
def test_missing_ornn_retains_ccir(ornn):
    ccir = observations(["2026-07-03"], [10])
    traces = observed_traces(app.chart_power(ccir, ornn))
    assert len(traces) == 1
    assert list(traces[0].y) == [100]
    assert "Only CCIR" in app.power_basis(ccir, ornn)[1]


def test_power_ignores_invalid_values_and_survives_empty_series():
    invalid = observations(["2026-07-03", "bad", "2026-07-05", "2026-07-06"], [0, 10, np.inf, np.nan])
    assert not observed_traces(app.chart_power(invalid, None))
    assert "No positive" in app.power_basis(invalid, None)[1]


def test_credit_chart_labels_match_commitment_method_and_handle_empty():
    shares = pd.DataFrame({"date": pd.to_datetime(["2026-07-01"]), "committed": [.1], "marked": [.2]})
    traces = observed_traces(app.chart_stack(shares))
    assert traces[0].name == "Cumulative committed credit, as listed by CCIR"
    assert list(traces[0].y) == [10]
    assert "on each day" in traces[1].name
    assert "no principal run-off" in traces[1].name
    assert not app.chart_stack(pd.DataFrame()).data


def test_credit_card_uses_summed_shares_and_same_label(monkeypatch):
    captured = []
    monkeypatch.setattr(app.st, "markdown", lambda text, **kwargs: captured.append(text))
    stack = pd.DataFrame({"share_at_issue": [.1, .2]})
    app.card_borrow(pd.DataFrame(), stack)
    assert "30.0%" in captured[0]
    assert app.CREDIT_LABEL in captured[0]
    assert "2 dated listed commitments" in captured[0]


def test_selection_excludes_optional_and_contingent_by_default():
    credit = pd.DataFrame({
        "instrument": ["Term loan", "Unsecured notes", "Convertible secured notes", "Guarantee"],
        "type": ["Loan", "Bond", "Convertible", "Guarantee"],
        "seniority": ["secured", "unsecured", "secured", "contingent"],
        "size_musd": [1., 2., 3., 4.],
    })
    assert list(app.select_credit(credit).index) == [0]
    assert list(app.select_credit(credit, include_unsecured=True).index) == [0, 1, 2]
    assert list(app.select_credit(credit, "Secured only").index) == [0]
    assert list(app.select_credit(credit, "Secured only", include_unsecured=True).index) == [0, 2]
    assert list(app.select_credit(credit, "Contingent guarantees").index) == [3]
    assert list(app.select_credit(credit, "Contingent guarantees", include_unsecured=True).index) == [3]


def test_secured_selection_normalizes_rank_and_preserves_source_order():
    credit = pd.DataFrame({
        "type": ["Convertible", "Loan", "Bond", "Loan", "Loan"],
        "instrument": ["Convertible", "Facility", "Notes", "Facility", "Facility"],
        "seniority": [" SecUred ", "SECURED", "unsecured", None, "unknown"],
    }, index=[5, 3, 5, 2, 1])
    assert list(app.select_credit(credit, "Secured only").index) == [3]
    assert list(app.select_credit(credit, "Secured only", True).index) == [5, 3]
    assert list(app.select_credit(credit, include_unsecured=True).index) == [5, 3, 5, 2, 1]


def test_legacy_missing_seniority_never_implies_secured():
    credit = pd.DataFrame({"instrument": ["Facility", "Convertible"], "type": ["Loan", "Convertible"]})
    assert app.select_credit(credit, "Secured only").empty
    assert app.select_credit(credit, "Secured only", True).empty
    assert app.select_credit(pd.DataFrame(), "Secured only", True).empty


def test_empty_credit_card_is_readable(monkeypatch):
    captured = []
    monkeypatch.setattr(app.st, "markdown", lambda text, **kwargs: captured.append(text))
    app.card_borrow(pd.DataFrame(), pd.DataFrame())
    assert "no dated commitments" in captured[0]
    assert app.CREDIT_LABEL in captured[0]


@pytest.mark.parametrize("issued", [None, "-"])
def test_normal_entry_handles_empty_or_undated_credit_without_live_calls(monkeypatch, issued, tmp_path):
    import tempfile
    from types import SimpleNamespace

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from streamlit.testing.v1 import AppTest, app_test
    monkeypatch.setattr(app_test, "TMP_DIR", SimpleNamespace(name=str(tmp_path)))

    dates = pd.to_datetime(["2026-07-03"], utc=True)
    panel = pd.DataFrame({"as_of_date": dates})
    series = pd.DataFrame({"as_of_date": dates, "btc_usd": [100_000.],
                           "hardware_basket": [5.], "compute_per_btc": [20_000.]})
    credit = pd.DataFrame(columns=["type", "instrument", "seniority", "issued", "size_musd"])
    if issued is not None:
        credit.loc[0] = ["Loan", "Term loan", "secured", issued, 100.]
    # load_rates() returns (panel, archive_only). False is the normal entry:
    # rates came from the feed, not from the saved copy used in an outage.
    monkeypatch.setattr(app, "load_rates", lambda: (panel, False))
    monkeypatch.setattr(app, "load_btc_window", lambda *args: pd.DataFrame())
    monkeypatch.setattr(app.ccir, "select_surface", lambda *args, **kwargs: panel)
    monkeypatch.setattr(app.ccir, "build_basket", lambda *args: series)
    monkeypatch.setattr(app.ccir, "attach_btc", lambda *args: series)
    monkeypatch.setattr(app, "load_hardware", pd.DataFrame)
    monkeypatch.setattr(app, "load_tokens", pd.DataFrame)
    monkeypatch.setattr(app, "load_credit", lambda: credit)
    monkeypatch.setattr(app, "load_ornn", lambda: None)
    monkeypatch.setattr(app, "load_btc_long", lambda: pd.Series([100_000.], index=pd.to_datetime(["2026-07-03"])))
    monkeypatch.setattr(app, "card_rent", lambda *args: None)
    at = AppTest.from_string("import app_v4\napp_v4.main()")
    at.run()
    assert not at.exception
    assert any("No dated commitments" in message.value for message in at.info)
    assert at.toggle[0].value is False
    at.selectbox[0].select("Secured only").run()
    assert not at.exception
    assert not at.toggle[0].disabled
    at.toggle[0].set_value(True).run()
    assert not at.exception
    at.selectbox[0].select("Contingent guarantees").run()
    assert not at.exception


# ---- guarantee wording: only the guarantees view changes its nouns ----------

COMMITTED_NAME = "Cumulative committed credit, as listed by CCIR"
GUARANTEE_NAME = "Contingent guarantees, as listed by CCIR"
GUARANTEE_LEGEND = "Cumulative contingent guarantees, as listed by CCIR"


def test_guarantee_chart_legend_uses_guarantee_words_and_other_views_keep_theirs():
    shares = pd.DataFrame({"date": pd.to_datetime(["2026-07-01"]), "committed": [.1], "marked": [.2]})
    guarantees = observed_traces(app.chart_stack(shares, "Contingent guarantees"))
    assert guarantees[0].name == GUARANTEE_LEGEND
    assert guarantees[1].name == "Listed guarantees / Bitcoin market cap on each day (no run-off)"
    assert list(guarantees[0].y) == [10]
    for view in ["", "Core listed commitments", "Secured only"]:
        traces = observed_traces(app.chart_stack(shares, view))
        assert traces[0].name == COMMITTED_NAME
        assert traces[1].name == ("Listed commitments / Bitcoin market cap on each day "
                                  "(no principal run-off)")


def test_guarantee_card_uses_guarantee_words_and_other_views_keep_theirs(monkeypatch):
    captured = []
    monkeypatch.setattr(app.st, "markdown", lambda text, **kwargs: captured.append(text))
    stack = pd.DataFrame({"share_at_issue": [.1, .2]})
    app.card_borrow(pd.DataFrame(), stack, "Contingent guarantees")
    assert GUARANTEE_NAME in captured[0]
    assert COMMITTED_NAME not in captured[0]
    assert "2 dated listed guarantees; sum of issuance-day shares of Bitcoin market cap" in captured[0]
    assert "commitment" not in captured[0]
    for view in ["Core listed commitments", "Secured only"]:
        captured.clear()
        app.card_borrow(pd.DataFrame(), stack, view)
        assert COMMITTED_NAME in captured[0]
        assert "2 dated listed commitments; sum of issuance-day shares of Bitcoin market cap" in captured[0]
        assert "guarantee" not in captured[0]
    captured.clear()
    app.card_borrow(pd.DataFrame(), pd.DataFrame(), "Contingent guarantees")
    assert "no dated guarantees" in captured[0]
    assert GUARANTEE_NAME in captured[0]


def credit_page(monkeypatch, tmp_path):
    """The page with stand-in data: one secured loan and one guarantee, both dated."""
    import tempfile
    from types import SimpleNamespace

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    from streamlit.testing.v1 import AppTest, app_test
    monkeypatch.setattr(app_test, "TMP_DIR", SimpleNamespace(name=str(tmp_path)))

    dates = pd.to_datetime(["2026-07-03"], utc=True)
    panel = pd.DataFrame({"as_of_date": dates})
    series = pd.DataFrame({"as_of_date": dates, "btc_usd": [100_000.],
                           "hardware_basket": [5.], "compute_per_btc": [20_000.]})
    credit = pd.DataFrame(columns=["type", "instrument", "seniority", "issued", "size_musd"])
    credit.loc[0] = ["Loan", "Term loan", "secured", "2026-07-01", 100.]
    credit.loc[1] = ["Other", "Residual value guarantee", "unsecured", "2026-07-02", 200.]
    history = pd.Series([100_000., 100_000., 100_000.],
                        index=pd.to_datetime(["2026-07-01", "2026-07-02", "2026-07-03"]))
    monkeypatch.setattr(app, "load_rates", lambda: (panel, False))
    monkeypatch.setattr(app, "load_btc_window", lambda *args: pd.DataFrame())
    monkeypatch.setattr(app.ccir, "select_surface", lambda *args, **kwargs: panel)
    monkeypatch.setattr(app.ccir, "build_basket", lambda *args: series)
    monkeypatch.setattr(app.ccir, "attach_btc", lambda *args: series)
    monkeypatch.setattr(app, "load_hardware", pd.DataFrame)
    monkeypatch.setattr(app, "load_tokens", pd.DataFrame)
    monkeypatch.setattr(app, "load_credit", lambda: credit)
    monkeypatch.setattr(app, "load_ornn", lambda: None)
    monkeypatch.setattr(app, "load_btc_long", lambda: history)
    monkeypatch.setattr(app, "card_rent", lambda *args: None)
    return AppTest.from_string("import app_v4\napp_v4.main()")


def page_text(at):
    parts = [h.value for h in at.subheader]
    # The Sources note is fixed text for every view; leave it out.
    parts += [m.value for m in at.markdown if "uses the source's listed" not in m.value]
    parts += [c.value for c in at.caption]
    return "\n".join(parts)


def test_page_guarantees_view_says_guarantees_and_other_views_say_committed_credit(monkeypatch, tmp_path):
    at = credit_page(monkeypatch, tmp_path)
    at.run()
    assert not at.exception
    for view in ["Core listed commitments", "Secured only"]:
        at.selectbox[0].select(view).run()
        assert not at.exception
        assert [h.value for h in at.subheader][-1] == COMMITTED_NAME
        text = page_text(at)
        assert "Listed commitments since 2023, read two ways" in text
        assert any("Core excludes unsecured notes, convertible debt and contingent guarantees. "
                   "Unsecured bank loans and credit lines stay in core." in c.value for c in at.caption)
        assert "1 dated listed commitments; sum of issuance-day shares of Bitcoin market cap" in text
        assert "listed commitments with no principal run-off are" in text
        assert "guarantees, as listed" not in text.lower()

    at.selectbox[0].select("Contingent guarantees").run()
    assert not at.exception
    assert [h.value for h in at.subheader][-1] == GUARANTEE_NAME
    text = page_text(at)
    assert "CONTINGENT GUARANTEES, AS LISTED BY CCIR" in text.upper()
    assert "1 dated listed guarantees; sum of issuance-day shares of Bitcoin market cap" in text
    assert "Listed guarantees since 2023, read two ways. Blue adds each guarantee's share" in text
    assert "assuming no run-off." in text
    assert f"{GUARANTEE_NAME}: <b>" in text
    assert "listed guarantees are <b>" in text
    assert "cumulative listed guarantees," in text
    assert COMMITTED_NAME not in text
    assert "listed commitments" not in text.replace("listed credit commitments", "")
    assert "principal run-off" not in text
