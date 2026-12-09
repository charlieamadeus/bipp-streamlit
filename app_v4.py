"""What one Bitcoin buys.

Everything on this page is denominated in Bitcoin. No dollars, no percent
yields, no assumption dials. Two questions, in order:

  Is one Bitcoin buying more or less computing power than it used to?
  And is that because money moved, or because computing power did?

Financial methodology and visualization tooling, not investment advice.
Compute rates, residuals, token prices and debt: CCIR (ccir.io).
"""

from __future__ import annotations

from datetime import timedelta

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bipp import btc as btc_history
from bipp import ccir, ccir_pages, display_rates, store, theme
from bipp.pipeline import fetch_coinbase_btc_usd, fetch_ornn_panel
from bipp.theme import MONEY, PLOT_CONFIG, POWER, fact

BASKET = {"H100": 0.5, "H200": 0.3, "B200": 0.2}
CREDIT_LABEL = "Cumulative committed credit, as listed by CCIR"
GUARANTEE_VIEW = "Contingent guarantees"


def credit_words(view: str = "") -> dict:
    """The nouns the credit card, chart and text use for the selected population.
    Guarantees are promises, not committed credit, so they get their own words.
    Every other population keeps the committed-credit wording."""
    if view == GUARANTEE_VIEW:
        return dict(label="Contingent guarantees, as listed by CCIR",
                    line="Cumulative contingent guarantees, as listed by CCIR",
                    noun="guarantees", one="guarantee", runoff="no run-off", marked_tail="")
    return dict(label=CREDIT_LABEL, line=CREDIT_LABEL, noun="commitments", one="commitment",
                runoff="no principal run-off", marked_tail=" with no principal run-off")


SURFACE = dict(operator_tier="T2", form_factor="SXM", interruptibility="GTD",
               commitment_term="OnDemand", region="ALL")
# interruptibility="GTD", not "ALL". The page says "on demand", and pooling
# interruptible capacity into that is a different product: spot GPUs can be
# evicted, and they price about a third cheaper. CCIR uses guaranteed as its
# own on-demand anchor on /term. The pooled surface also carried much of the
# apparent panel dispersion: the guaranteed basket band is $3.86-$5.50 against
# the pooled $2.82-$5.16, so most of that width was the spot mix, not provider
# disagreement about the same product.


# --------------------------------------------------------------------- data

@st.cache_data(ttl=3600, show_spinner=False)
def load_rates() -> tuple[pd.DataFrame, bool]:
    return display_rates.load_panel(include_history=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_ornn() -> pd.DataFrame | None:
    """Ornn's marketplace index as compute-per-BTC, stored history winning."""
    live = pd.DataFrame()
    try:
        live = fetch_ornn_panel()
    except Exception:  # noqa: BLE001 - live feed down is not fatal if we have a store
        pass
    try:
        frame = store.merge_ornn(live)
    except Exception:  # noqa: BLE001
        frame = live
    if frame.empty:
        return None
    start = str(pd.Timestamp(frame["as_of_date"].min()).date())
    end = str(pd.Timestamp(frame["as_of_date"].max()).date() + timedelta(days=1))
    try:
        btc = btc_history.fetch_daily(start, end)
    except Exception:  # noqa: BLE001
        return None
    frame = frame.rename(columns={"h100": "H100", "h200": "H200", "b200": "B200"}).copy()
    days = pd.to_datetime(frame["as_of_date"], utc=True).dt.strftime("%Y-%m-%d")
    frame["btc_usd"] = [btc_history.price_at(btc, day) for day in days]
    frame["hardware_basket"] = sum(frame[c] * w for c, w in BASKET.items())
    frame["compute_per_btc"] = frame["btc_usd"] / frame["hardware_basket"]
    frame["as_of_date"] = pd.to_datetime(frame["as_of_date"], utc=True)
    return frame.sort_values("as_of_date").reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def load_btc_window(start: str, end: str) -> pd.DataFrame:
    return fetch_coinbase_btc_usd(start, end)


@st.cache_data(ttl=3600, show_spinner=False)
def load_btc_long() -> pd.Series:
    return btc_history.fetch_daily("2023-01-01", str(pd.Timestamp.utcnow().date()))


@st.cache_data(ttl=3600, show_spinner=False)
def load_hardware() -> pd.DataFrame:
    return ccir_pages.fetch_hardware()


@st.cache_data(ttl=3600, show_spinner=False)
def load_tokens() -> pd.DataFrame:
    return ccir_pages.fetch_tokens()


@st.cache_data(ttl=3600, show_spinner=False)
def load_credit() -> pd.DataFrame:
    return ccir_pages.fetch_credit()


def picker(key: str, options: list[str], help_text: str, default: int = 0) -> str:
    """Card dropdown. Widget first, headline second, CSS flips the visual order.

    Reading session_state before the selectbox exists worked on some Streamlit
    builds and failed silently on others: the menu moved, the headline stayed
    on the default. Declaring the widget first binds the user's choice; CSS
    order in theme.py keeps the number above the menu.
    """
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = options[min(default, len(options) - 1)]
    st.selectbox(key, options, key=key, label_visibility="collapsed", help=help_text)
    return st.session_state[key]


# -------------------------------------------------------------------- cards

# Symbols this page needs from the package. Streamlit reruns the entry script
# but keeps imported modules in sys.modules, so a deploy can land a new
# app_v4.py against a cached bipp.* from before a function existed. That
# surfaced as a redacted AttributeError with the whole page blank below the
# title, which tells a reader nothing and tells the owner nothing either.
# Checking up front turns it into one sentence naming the fix.
REQUIRED = {
    "bipp.ccir": (ccir, ["basket_band", "price_band", "best_rate", "build_basket",
                         "attach_btc", "select_surface", "INDICATIVE_BELOW"]),
    "bipp.btc": (btc_history, ["debt_in_btc", "debt_share_series", "debt_coverage",
                               "supply_at", "parse_issue_date", "split_contingent",
                               "SUPPLY_FALLBACK_DATE", "fetch_daily", "price_at",
                               "split_credit_population"]),
    "bipp.ccir_pages": (ccir_pages, ["CHIPS", "OWN_KEYS", "fetch_credit",
                                     "fetch_hardware", "frontier_models"]),
    "bipp.store": (store, ["merge_rates", "merge_ornn", "read"]),
}


def check_deployment() -> list[str]:
    """Names the page expects but the loaded modules do not have."""
    missing = []
    for module_name, (module, names) in REQUIRED.items():
        for name in names:
            if not hasattr(module, name):
                missing.append(f"{module_name}.{name}")
    return missing


def _band(compute):
    """Run an optional dispersion lookup, or give up quietly.

    The band is an adornment on a number that is correct without it. It has no
    business taking the page down, and it did: a deployed container ran a new
    app_v4 against a cached bipp.ccir from before basket_band existed, and the
    AttributeError blanked everything below the title. Streamlit reruns the
    entry script but keeps imported modules in sys.modules, so that mismatch is
    reachable whenever a deploy only half-lands.
    """
    try:
        return compute()
    except Exception:  # noqa: BLE001
        return None


def _two_figures(value: float) -> str:
    """16,979 -> "17,000". For panel bands only: providers disagree by ~40%,
    so two figures is enough for a range label."""
    if value <= 0:
        return "0"
    step = 10 ** (math.floor(math.log10(value)) - 1)
    return f"{round(value / step) * step:,.0f}"


def _headline_hours(value: float) -> str:
    """Whole GPU-hours for the card headline.

    Two-sig-fig rounding made every day since late August read 17,000 even
    while BTC and the basket moved daily between roughly 16,900 and 17,500.
    Cross-provider disagreement belongs in the footer band, not in collapsing
    the time series to one digit every two weeks.
    """
    if value <= 0:
        return "0"
    return f"{round(value):,}"


def card_rent(panel, series, latest_btc) -> None:
    # Curated list, same order as the card beside it. Anything CCIR cannot
    # price today simply drops out rather than showing a dead option.
    priced = []
    for label, rent, _ in ccir_pages.CHIPS:
        answer = ccir.best_rate(panel, rent) if rent else None
        if answer:
            priced.append((label, answer[0], answer[2], answer[3], answer[1]))
    options = ["The 50/30/20 basket"] + [label for label, _, _, _, _ in priced]
    help_text = (
        "Hours of one chip that a Bitcoin rents. Data centre parts price on the "
        "neocloud SXM market; consumer cards are only listed by marketplaces, so "
        "those are used where nothing better exists. Same chips as the card beside "
        "this one wherever both markets carry them."
    )
    choice = picker("rent", options, help_text)
    as_of = series["as_of_date"].iloc[-1]
    if choice == "The 50/30/20 basket":
        hours, foot = series["compute_per_btc"].iloc[-1], "three chips, blended"
        band = _band(lambda: ccir.basket_band(ccir.select_surface(panel, **SURFACE), BASKET))
    else:
        rate, market, sources, series_id = next(
            (r, m, n, sid) for label, r, m, n, sid in priced if label == choice)
        hours = latest_btc / rate
        # A thin cell says so on the card. Showing a 4-source price identically
        # to a 10-source one is the part that would mislead.
        foot = (f"${rate:.2f} an hour, {sources} sources, indicative"
                if sources < ccir.INDICATIVE_BELOW
                else f"${rate:.2f} an hour, {market.lower()}")
        band = _band(lambda: ccir.price_band(panel, series_id))
    foot = f"as of {_day(as_of)} · {foot}"
    # The panel's own middle half, beside the headline. CCIR publishes p25 and
    # p75 next to every price because the headline alone hides how far providers
    # disagree; on the basket that is roughly 15,000 to 21,000 hours.
    if band:
        foot += f" · {_two_figures(latest_btc / band[1])} to {_two_figures(latest_btc / band[0])} across the panel"
    st.markdown(fact(_headline_hours(hours), "GPU-hours per Bitcoin", foot),
                unsafe_allow_html=True)


def card_own(hardware, latest_btc, btc_date) -> None:
    if hardware.empty:
        st.markdown(fact("n/a", "Cards per Bitcoin", "table unavailable"), unsafe_allow_html=True)
        return
    available = set(hardware["model"].astype(str))
    options = [label for label, _, own in ccir_pages.CHIPS if own and own in available]
    if not options:
        st.markdown(fact("n/a", "Cards per Bitcoin", "no curated chip priced"),
                    unsafe_allow_html=True)
        return
    default = options.index("H100") if "H100" in options else 0
    help_text = (
        "Whole chips a Bitcoin buys outright, at prices actually transacted second "
        "hand. Fewer choices than renting, and deliberately: this table values used "
        "data centre hardware as loan collateral, so it carries no consumer cards. "
        "A 5090 can be rented here and not bought here for that reason, and a B200 "
        "is too new to have a second-hand price at all."
    )
    choice = picker("own", options, help_text, default)
    row = hardware[hardware["model"].astype(str) == ccir_pages.OWN_KEYS[choice]].iloc[0]
    st.markdown(
        fact(f"{latest_btc / float(row['executed_median_usd']):,.1f}", "Cards per Bitcoin",
             f"${row['executed_median_usd']:,.0f} used, {row['age_years']:.1f} years old · BTC/USD {btc_date:%Y-%m-%d}"),
        unsafe_allow_html=True,
    )


def card_produce(tokens, latest_btc, btc_date) -> None:
    if tokens.empty:
        st.markdown(fact("n/a", "Tokens per Bitcoin", "table unavailable"), unsafe_allow_html=True)
        return
    flagships = ccir_pages.frontier_models(tokens)
    if flagships.empty:
        st.markdown(fact("n/a", "Tokens per Bitcoin", "no flagship priced"), unsafe_allow_html=True)
        return
    # Curated order, strongest lab first, so the head of the list is the
    # standard rather than whatever happens to be priciest.
    # The lab goes in the footer, not the label: the card is too narrow to show
    # "Claude Fable 5 - Anthropic" without truncating it mid-word.
    labels = [str(r.model) for r in flagships.itertuples()]
    help_text = (
        "Words out of an AI model that a Bitcoin pays for. One flagship from each "
        "frontier lab. This is what output costs, not what it is worth."
    )
    choice = picker("produce", labels, help_text)
    row = flagships.iloc[labels.index(choice)]
    price = float(row["output_usd_per_mtok"])
    billions = latest_btc / price / 1000
    shown = f"{billions:,.1f}B" if billions < 1000 else f"{billions / 1000:,.1f}T"
    st.markdown(fact(shown, "Output tokens per Bitcoin",
                     f"${price:,.2f} a million · {row['lab']} · BTC/USD {btc_date:%Y-%m-%d}"),
                unsafe_allow_html=True)


def card_borrow(credit, stack, view: str = "") -> None:
    words = credit_words(view)
    if stack.empty:
        st.markdown(fact("n/a", words["label"], f"no dated {words['noun']} in this selection"),
                    unsafe_allow_html=True)
        return
    share = stack["share_at_issue"].sum()
    foot = f"{len(stack)} dated listed {words['noun']}; sum of issuance-day shares of Bitcoin market cap"
    st.markdown(fact(f"{share * 100:,.1f}%", words["label"], foot),
                unsafe_allow_html=True)


def select_credit(credit, view="Core listed commitments", include_unsecured=False):
    populations = btc_history.split_credit_population(credit)
    if view == "Contingent guarantees":
        return populations.contingent
    selected = populations.headline
    if include_unsecured:
        # Select original positions rather than concatenate groups, preserving
        # source order even when indices are duplicated.
        selected, _ = btc_history.split_contingent(credit)
    if view == "Secured only":
        rank = (selected["seniority"].fillna("").astype(str).str.strip().str.lower()
                if "seniority" in selected else pd.Series("", index=selected.index))
        return selected[rank.eq("secured")]
    return selected


# ------------------------------------------------------------------- charts

def _power_observations(frame) -> pd.DataFrame:
    """Keep observed, finite positive daily values; never fill a missing date."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["as_of_date", "compute_per_btc"])
    clean = frame[["as_of_date", "compute_per_btc"]].copy()
    clean["as_of_date"] = pd.to_datetime(clean["as_of_date"], utc=True, errors="coerce").dt.normalize()
    clean["compute_per_btc"] = pd.to_numeric(clean["compute_per_btc"], errors="coerce")
    clean = clean.dropna()
    clean = clean[clean["compute_per_btc"].map(lambda v: math.isfinite(v) and v > 0)]
    return clean.sort_values("as_of_date").drop_duplicates("as_of_date", keep="last")


def power_basis(series, ornn) -> tuple[list, str]:
    ccir_observed, ornn_observed = _power_observations(series), _power_observations(ornn)
    available = [("CCIR advertised prices", ccir_observed, POWER, 2.9),
                 ("Ornn marketplace index", ornn_observed, MONEY, 1.5)]
    available = [item for item in available if not item[1].empty]
    common = (pd.Index(ccir_observed["as_of_date"]).intersection(ornn_observed["as_of_date"]))
    anchor = common.min() if len(common) else None
    if anchor is not None:
        note = f"Both observed series are rebased to 100 on {_day(anchor)}, a shared observation date."
    elif len(available) > 1:
        note = "No shared observation date: each series is rebased to its own first observation. Levels are not aligned across sources."
    elif available:
        note = f"Only {available[0][0]} is available, rebased to its first observation."
    else:
        note = "No positive observed compute values are available."
    lines = []
    for name, frame, colour, width in available:
        base = frame.loc[frame["as_of_date"] == anchor, "compute_per_btc"].iloc[0] if anchor is not None else frame["compute_per_btc"].iloc[0]
        label = name if anchor is not None or len(available) == 1 else f"{name} (own start = 100)"
        lines.append((label, frame["as_of_date"], 100 * frame["compute_per_btc"] / base, colour, width))
    return lines, note


def chart_power(series, ornn) -> go.Figure:
    figure = go.Figure()
    lines, _ = power_basis(series, ornn)
    for name, x, y, colour, width in lines:
        figure.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers", connectgaps=False,
                                    line=dict(width=width, color=colour)))
        figure.add_trace(go.Scatter(
            x=[x.iloc[-1]], y=[y.iloc[-1]], mode="markers+text",
            marker=dict(size=7, color=colour), text=[f"  {y.iloc[-1]:.0f}"],
            textposition="middle right",
            textfont=dict(color=colour, size=12, family="JetBrains Mono, monospace"),
            showlegend=False, hoverinfo="skip",
        ))
    figure.add_hline(y=100, line_dash="dot", line_color="rgba(150,148,140,0.22)")
    return figure


def _day(ts) -> str:
    """'30 June 2026'. Built by hand because %-d is glibc-only and %#d is
    Windows-only, so either literal breaks on the other platform."""
    return f"{ts.day} {ts:%B %Y}"


def chart_stack(shares, view: str = "") -> go.Figure:
    """Two readings of one pile of debt. The gap is the message, so both lines
    carry a legend entry and an end label rather than relying on colour alone."""
    figure = go.Figure()
    if shares.empty:
        return figure
    words = credit_words(view)
    committed = shares["committed"] * 100
    marked = shares["marked"] * 100
    figure.add_trace(go.Scatter(
        x=shares["date"], y=committed, mode="lines", name=words["line"],
        line=dict(width=2.2, color=POWER, shape="hv"),
        fill="tozeroy", fillcolor="rgba(57,135,229,0.09)",
    ))
    figure.add_trace(go.Scatter(
        x=shares["date"], y=marked, mode="lines", name=f"Listed {words['noun']} / Bitcoin market cap on each day ({words['runoff']})",
        line=dict(width=1.8, color=MONEY),
    ))
    for series, colour in ((committed, POWER), (marked, MONEY)):
        figure.add_trace(go.Scatter(
            x=[shares["date"].iloc[-1]], y=[series.iloc[-1]], mode="markers+text",
            marker=dict(size=7, color=colour), text=[f"  {series.iloc[-1]:.1f}%"],
            textposition="middle right",
            textfont=dict(color=colour, size=12, family="JetBrains Mono, monospace"),
            showlegend=False, hoverinfo="skip",
            # Without this the label is clipped to the plot area and vanishes.
            # chart_power gets away without it only because it sets no explicit
            # x range, so plotly auto-pads instead.
            cliponaxis=False,
        ))
    figure.update_yaxes(ticksuffix="%")
    return figure


# --------------------------------------------------------------------- page

def main() -> None:
    st.set_page_config(page_title="What one Bitcoin buys", layout="wide",
                       initial_sidebar_state="collapsed")
    theme.apply(st)
    st.title("What one Bitcoin buys")

    stale = check_deployment()
    if stale:
        st.error(
            "This deployment is inconsistent: the page was updated but the "
            "supporting modules were not reloaded, so "
            f"{len(stale)} function(s) it needs are missing ({', '.join(stale[:3])}"
            f"{', ...' if len(stale) > 3 else ''}). Reboot the app from Manage app "
            "to force a fresh import. Nothing is wrong with the data."
        )
        st.stop()
    st.markdown(
        '<p class="standfirst">Bitcoin has a hard limit: 21 million coins, ever. '
        '<b>Computing power has none.</b> The world keeps building more chips, and it is '
        'borrowing heavily to do it. This page uses the fixed thing as a ruler for the '
        'growing one.</p>',
        unsafe_allow_html=True,
    )

    with st.spinner(""):
        try:
            panel, archive_only = load_rates()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not load compute rates: {exc}")
            st.stop()

    if panel.empty or "as_of_date" not in panel or pd.to_datetime(panel["as_of_date"], errors="coerce").dropna().empty:
        st.info("No dated compute rates are available.")
        return
    first, last = panel["as_of_date"].min().date(), panel["as_of_date"].max().date()
    if archive_only:
        st.warning(f"Live CCIR compute rates are unavailable. Showing archived rates through {last:%Y-%m-%d}.")
    window = load_btc_window((first - timedelta(days=2)).isoformat(),
                             (last + timedelta(days=1)).isoformat())
    try:
        series = ccir.attach_btc(
            ccir.build_basket(ccir.select_surface(panel, **SURFACE), BASKET), window)
    except ValueError as exc:
        st.error(f"Could not build the compute basket: {exc}")
        st.stop()

    if series.empty:
        st.info("No complete compute basket observations are available.")
        return
    latest_btc = float(series["btc_usd"].iloc[-1])
    btc_date = series["as_of_date"].iloc[-1].date()
    hardware, tokens, credit = load_hardware(), load_tokens(), load_credit()
    credit_view = st.selectbox("Listed credit population", ["Core listed commitments", "Secured only", "Contingent guarantees"])
    include_unsecured = st.toggle("Include unsecured notes and convertible debt", value=False,
                                  disabled=credit_view == "Contingent guarantees",
                                  help="Adds optional notes and convertible debt before applying the view. Secured only retains secured instruments, including secured convertibles when enabled. Guarantees remain separate.")
    selected_credit = select_credit(credit, credit_view, include_unsecured)
    st.caption(f"Credit card, chart and coverage use: {credit_view.lower()}"
               + (" plus secured convertible debt; unsecured instruments stay excluded." if include_unsecured and credit_view == "Secured only"
                  else " plus unsecured notes and convertible debt." if include_unsecured and credit_view == "Core listed commitments" else ".")
               + " Core excludes unsecured notes, convertible debt and contingent guarantees. Unsecured bank loans and credit lines stay in core. Listed collateral types vary; this is not a total of GPU-backed loans.")
    history = load_btc_long() if not selected_credit.empty else pd.Series(dtype=float)
    stack = btc_history.debt_in_btc(selected_credit, history, exclude_contingent=False) if not selected_credit.empty else pd.DataFrame()

    slots = st.columns(4, gap="medium")
    with slots[0]:
        with st.container(border=True):
            card_rent(panel, series, latest_btc)
    with slots[1]:
        with st.container(border=True):
            card_own(hardware, latest_btc, btc_date)
    with slots[2]:
        with st.container(border=True):
            card_produce(tokens, latest_btc, btc_date)
    with slots[3]:
        with st.container(border=True):
            card_borrow(selected_credit, stack, credit_view)

    # -------------------------------------------------------- purchasing power
    st.subheader("Is it buying more, or less")
    st.markdown(
        '<p class="dek">A GPU-hour is one hour of one AI chip, rented from a data centre. '
        'CCIR and Ornn are separate observed price series. Rising means a Bitcoin '
        'commands more computing power than it did.</p>',
        unsafe_allow_html=True,
    )
    ornn = load_ornn()
    st.plotly_chart(theme.chart(chart_power(series, ornn), 360),
                    use_container_width=True, config=PLOT_CONFIG)
    st.caption(power_basis(series, ornn)[1] + " Full available histories are shown separately; the sources are not spliced into one index.")
    st.caption("Illustrative basket: 50% H100, 30% H200, 20% B200. These weights are unmeasured judgment, not observed rental shares.")

    try:
        split = btc_history.decompose(series["compute_per_btc"], series["btc_usd"],
                                      series["hardware_basket"])
    except ValueError:
        st.info("At least two valid CCIR observations with a nonzero starting value are needed to describe a change.")
    else:
        direction = "more" if split["purchasing_power_pct"] >= 0 else "less"
        driver = "Bitcoin moving" if split["driver"] == "money" else "compute prices moving"
        st.markdown(
            f'<div class="readout">From {_day(series["as_of_date"].iloc[0])} to {_day(series["as_of_date"].iloc[-1])}, '
            f'the CCIR basket gives one Bitcoin <b>{abs(split["purchasing_power_pct"]):.1f}% {direction}</b> computing power.'
            f'<span class="aside">Bitcoin moved {split["btc_pct"]:+.1f}% and compute '
            f'{split["compute_price_pct"]:+.1f}%, so this is mostly {driver}.</span></div>',
            unsafe_allow_html=True,
        )

    with st.expander("Why 50/30/20, and what that basket hides"):
        st.markdown(BASKET_NOTE)

    # ------------------------------------------------------------------ stack
    words = credit_words(credit_view)
    st.subheader(words["label"])
    st.caption("Selected population: " + credit_view
               + (" including secured convertible debt" if include_unsecured and credit_view == "Secured only"
                  else " plus optional unsecured/convertible debt" if include_unsecured and credit_view == "Core listed commitments" else ""))
    if credit_view == "Contingent guarantees":
        st.info("Contingent guarantees are promises, not drawn loans. This view stays separate from listed credit commitments.")
    if not stack.empty:
        st.markdown(
            f'<p class="dek">Listed {words["noun"]} since 2023, read two ways. Blue adds each '
            f"{words['one']}'s share of Bitcoin market cap on its issuance day. Those shares "
            'have different denominators; their sum has no single market-cap denominator. '
            "Orange divides cumulative listed dollars by Bitcoin market cap on each plotted day, "
            f'assuming {words["runoff"]}. Neither line measures outstanding loans.</p>',
            unsafe_allow_html=True,
        )
        shares = btc_history.debt_share_series(stack, history)
        st.plotly_chart(theme.chart(chart_stack(shares, credit_view), 340, right=62),
                        use_container_width=True, config=PLOT_CONFIG)

        committed = shares["committed"].iloc[-1] * 100
        marked = shares["marked"].iloc[-1] * 100
        gap = marked - committed
        # Deliberately not "the borrowing grew faster". Debt growth moves both
        # lines, so the gap cannot attribute itself. What it measures is where
        # Bitcoin's market cap sits now against the deal-size-weighted level
        # that prevailed when the money was raised.
        # The widest the two readings have ever been apart, and the last time
        # they swapped places. Both are computed, never written down, because
        # the answer changes every time Bitcoin moves.
        spread = (shares["marked"] - shares["committed"]) * 100
        peak_at = spread.abs().idxmax()
        crossings = spread[(spread.shift() * spread) < 0]
        headline = (f'{words["label"]}: <b>{committed:.1f}% summed issuance-day shares</b>. '
                    f"Using Bitcoin market cap on {_day(shares['date'].iloc[-1])}, listed "
                    f"{words['noun']}{words['marked_tail']} are <b>{marked:.1f}%</b>.")

        aside = (f"The gap is {abs(gap):.1f} percentage points. These compare cumulative listed {words['noun']}, "
                 f'not a current loan balance. No drawdown, repayment, amortisation or refinancing is netted. '
                 f'Widest gap in this selection: {abs(spread[peak_at]):.1f} points on '
                 f'{_day(shares["date"].iloc[peak_at])}.')
        if len(crossings):
            aside += (f' The two readings last swapped places in '
                      f'{shares["date"].iloc[crossings.index[-1]]:%B %Y}.')

        # Coverage stated on the page, not assumed. Silently dropping rows that
        # failed to parse once cut this chart to 53% of the tracker while the
        # text claimed it showed everything.
        cov = btc_history.debt_coverage(selected_credit, exclude_contingent=False)
        aside += (f' Covers {len(stack)} of the {cov["rows_total"]} rows in this selected population '
                  f'and ${stack["size_musd"].sum() / 1000:,.1f}B of ${cov["usd_total"] / 1000:,.1f}B.')
        parts = [f'${usd / 1000:,.1f}B {reason}' for reason, (n, usd) in cov["excluded"].items()
                 if n]
        if parts:
            aside += ' Left out: ' + '; '.join(parts) + '.'
        missing_amounts = cov["rows_shown"] - len(stack)
        if missing_amounts:
            aside += f' {missing_amounts} otherwise dated rows have no usable amount.'
        vague = sum(v for k, v in cov["precision"].items() if k != "day")
        if vague:
            aside += (f' {vague} included rows carry only a month or a year for their issue '
                      f'date, so their step lands on the first of that period.')
        st.markdown(
            f'<div class="readout">{headline}'
            f'<span class="aside">{aside}</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.info(f"No dated {words['noun']} since 2023 are available in this selected population.")
        cov = btc_history.debt_coverage(selected_credit, exclude_contingent=False)
        st.caption(f"Coverage: 0 of {cov['rows_total']} selected rows. "
                   + "; ".join(f"{n} rows {reason}" for reason, (n, _) in cov["excluded"].items() if n))

    # ------------------------------------------------------------- fine print
    ornn_first = ornn["as_of_date"].min().date() if ornn is not None and not ornn.empty else "the live window"
    with st.expander("New here? Start with this"):
        st.markdown(PRIMER)
    with st.expander("Sources, and what these numbers cannot tell you"):
        st.markdown(SOURCES.format(first=first, last=last, ornn_first=ornn_first))


BASKET_NOTE = """
Chips are not interchangeable. An H100 is the workhorse of the last training
cycle, an H200 its higher-memory successor, a B200 the current generation at
roughly twice the hourly price. Quoting any one alone would make the chart a
story about that chip rather than about computing power. So three are blended:

**basket price = 0.5 x H100 + 0.3 x H200 + 0.2 x B200**

**The 50/30/20 weights are illustrative, unmeasured judgment.** They are not
observed rental shares, deployment shares or a measured industry mix. The
result depends on those choices. The first card also lets you inspect a single
chip; no weighting choice is reranked or fitted to the resulting trend.

One technical note. The basket averages *prices* and then converts, which is how
a price index normally works. Averaging the *hours* instead gives a slightly
higher number, because the average of several reciprocals is not the reciprocal
of their average. Both are defensible; this page does the first.
"""

PRIMER = """
**Bitcoin** is money with a hard cap. Twenty-one million coins will ever exist,
about 20.1 million have been mined, and nobody can decide to make more. That is
the only reason it works as a ruler here: a measuring stick has to hold still.

**A GPU** is the specialised chip AI models are trained and run on. NVIDIA makes
almost all the ones that matter. Unlike Bitcoin, the supply of them keeps
growing.

**A GPU-hour** is renting one of those chips for an hour, the way you rent a
server. Three to six dollars, depending on the chip and the deal. It is the unit
the industry buys computing power in.

**A token** is roughly three quarters of a word. Using an AI model costs a price
per million tokens it reads and writes. That is the *finished product* of all
this hardware, so its price is a different question from what the chips cost,
and the two need not move together.

**A neocloud** is a company that does nothing but rent out GPUs, like CoreWeave
or Nebius, rather than Amazon or Microsoft renting them alongside everything
else. Their prices are the cleanest read on what computing power actually costs.

**Why this matters.** Building AI takes enormous borrowed money, secured against
chips that lose value fast. If computing power keeps getting cheaper faster than
the debt is repaid, somebody eventually eats the difference. Watching what a
fixed quantity of money buys is one way of watching that race.
"""

SOURCES = """
**Compute rates** are CCIR (ccir.io) advertised prices, US dollars per chip per
hour, neocloud SXM, guaranteed on demand. Interruptible capacity is excluded
because it is a different product. The headline shows whole GPU-hours, with
the panel's interquartile range where available. The CCIR record here runs
{first} to {last}. Ornn marketplace observations begin at {ornn_first} when
available. These are separate price observations, not a continuous history of
one identical market. Each keeps its available dates. A shared observed date
sets the common rebase when one exists; otherwise the chart explicitly uses
each series' own starting observation. No value is borrowed from an earlier
Ornn day to manufacture a shared base. Lines connect observations for display;
they do not establish prices on unobserved dates.

**Card prices** are transacted secondary-market medians. Samples are thin, often
under ten sales in 90 days.

**Token prices** are posted output prices, not model quality and not a measure of
intelligence. The card reports available prices; it does not establish a trend.

**Cumulative committed credit, as listed by CCIR** uses the source's listed
notionals. It does not deduplicate amendments, incremental tranches, upsizes or
refinancings into unique facilities. A listed-row total can overlap economically.
The default core population excludes unsecured notes, all convertible debt and
contingent guarantees. Core still counts unsecured bank loans and credit lines;
only unsecured notes and convertible debt are set apart. Unsecured notes and convertible debt can be added with
an optional toggle, off by default. Guarantees have a separate view; the
secured-only view also remains available. Its optional toggle admits secured
convertibles while continuing to exclude unsecured instruments. Missing or
unclassified seniority does not qualify for the secured view. None of these categories establishes
that every instrument is secured by GPUs. Coverage is calculated for the
selected population, with missing dates and other exclusions stated there.

The blue line sums notional divided by Bitcoin market cap at each issue date.
It has no single denominator and is not a percentage of Bitcoin's current
market cap. The orange line divides cumulative listed notional by Bitcoin
market cap on each day, assuming no principal run-off. Neither measures drawn
balances or outstanding loans. Nothing models drawdown, amortisation,
repayment, cancellation or refinancing. Month-only and year-only issue dates
land on the first day of that period.

Compute data: CCIR (ccir.io). Marketplace index: Ornn OCPI. Bitcoin price:
Coinbase. Supply: computed from block height. Not investment advice.
"""


if __name__ == "__main__":
    main()
