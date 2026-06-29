import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime

import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Pravar.AI", layout="wide", page_icon="📈")

# Professional color scheme
COLORS = {
    "primary": "#1B4F72",
    "secondary": "#2E86AB",
    "accent": "#F18F01",
    "success": "#27AE60",
    "warning": "#F39C12",
    "danger": "#E74C3C",
    "background": "#F0F4F8",
    "card": "#FFFFFF",
    "text_primary": "#2C3E50",
    "text_secondary": "#5D6D7E",
    "border": "#D5D8DC",
    "conservative": "#1A5276",
    "moderate": "#B7770D",
    "aggressive": "#922B21",
}

# ── Constants ─────────────────────────────────────────────────────────────────

RISK_DOT = {"Aggressive": "🔴", "Moderate": "🟡", "Conservative": "🔵"}
RISK_COLOR = {"Aggressive": "#E74C3C", "Moderate": "#F39C12", "Conservative": "#27AE60"}
DEBT_SECTORS = {"Government Securities", "PSU Bonds", "AAA Corporate Bonds"}
GOLD_SECTORS = {"Gold"}
PRICE_MOVE_THRESHOLD = 1.5

# ── CSS ───────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    .stApp {
        background-color: #F0F4F8;
    }

    [data-testid="stExpander"] {
        background-color: white;
        border: 1px solid #D5D8DC;
        border-radius: 8px;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #D5D8DC;
    }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────

if "current_view" not in st.session_state:
    st.session_state.current_view = "RM Dashboard"
if "selected_investor_id" not in st.session_state:
    st.session_state.selected_investor_id = None
if "impact_results" not in st.session_state:
    st.session_state.impact_results = {}
if "copilot_messages" not in st.session_state:
    st.session_state.copilot_messages = []
if "exposure_threshold" not in st.session_state:
    st.session_state.exposure_threshold = 15

for _k, _v in {
    "active_view": "overview",
    "active_tab": 0,
    "selected_event_id": None,
    "event_meta": {},
    "copilot_investor_id": None,
    "copilot_event_title": None,
    "copilot_exposure": None,
    "pending_question": None,
}.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def load_portfolios() -> list[dict]:
    try:
        r = requests.get(f"{BACKEND_URL}/portfolios", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return []


@st.cache_data(ttl=300)
def load_investor_detail(investor_id: str) -> dict:
    try:
        r = requests.get(f"{BACKEND_URL}/portfolios/{investor_id}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {}


@st.cache_data(ttl=300)
def load_preloaded_events() -> list[dict] | None:
    try:
        r = requests.get(f"{BACKEND_URL}/preloaded-events", timeout=10)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json() or None
    except Exception:
        return None


@st.cache_data(ttl=60)
def load_signals() -> dict:
    try:
        r = requests.get(f"{BACKEND_URL}/events", timeout=15)
        r.raise_for_status()
        signals = r.json()
        if isinstance(signals, list):
            signals = {"combined_news": signals, "upcoming_events": [], "price_signals": []}
        return signals
    except Exception:
        return {}


@st.cache_data(ttl=60)
def load_eval() -> dict | None:
    try:
        r = requests.get(f"{BACKEND_URL}/evals/latest", timeout=10)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sector_color(sector: str) -> str:
    if sector in DEBT_SECTORS:
        return "#1E8449"
    if sector in GOLD_SECTORS:
        return "#B7950B"
    return "#1B4F72"


def _call_impact(event_id: str, event_text: str) -> dict | None:
    try:
        resp = requests.post(
            f"{BACKEND_URL}/impact",
            json={"event_text": event_text},
            timeout=300,
        )
        resp.raise_for_status()
        result = resp.json()
        st.session_state.impact_results[event_id] = result
        return result
    except Exception as exc:
        st.warning(f"Impact analysis unavailable: {exc}")
        return None


# ── render_impact_results ─────────────────────────────────────────────────────

def render_impact_results(result: dict, prefix: str = "") -> None:
    affected = result.get("rm_cards", [])
    sectors = result.get("sectors", {})
    threshold = st.session_state.get("exposure_threshold", 15)

    filtered = [inv for inv in affected if inv.get("exposure_pct", 0) >= threshold]

    if not filtered:
        st.info(f"No investors above {threshold}% exposure threshold")
        return

    if sectors:
        method = sectors.get("method", "unknown")
        confidence = sectors.get("confidence", 0)
        direct = sectors.get("direct_sectors", [])
        second_order = sectors.get("second_order_sectors", [])

        col1, col2 = st.columns(2)
        with col1:
            if method == "keyword":
                st.success(f"⚡ Keyword match · {confidence:.0%} confidence")
            else:
                st.info(f"🤖 AI analysis · {confidence:.0%} confidence")
        with col2:
            if direct:
                st.caption(f"🎯 Direct: {', '.join(direct[:3])}")
            if second_order:
                st.caption(f"🔗 2nd order: {', '.join(second_order[:3])}")

    st.markdown(
        f"**{len(filtered)} investors above {threshold}% threshold** · sorted by exposure"
    )
    st.caption(
        "⚙️ Exposure = holding weight × sector overlap ratio. "
        "Equal sector weights assumed within fund."
    )

    for inv in sorted(filtered, key=lambda x: x.get("exposure_pct", 0), reverse=True):
        inv_holdings = inv.get("affected_holdings", [])
        inv_exposure = inv.get("exposure_pct", 0)
        inv_direct = sectors.get("direct_sectors", []) if sectors else []
        inv_second = sectors.get("second_order_sectors", []) if sectors else []
        inv_name = inv.get("investor_name", "this investor")
        inv_risk = inv.get("risk_profile", "")
        inv_id = inv.get("investor_id", "")

        exposure = inv_exposure
        risk = inv_risk

        if exposure >= 30:
            dot = "🔴"
        elif exposure >= 15:
            dot = "🟡"
        else:
            dot = "🟢"

        with st.expander(
            f"{dot} {inv_name} · "
            f"{risk} · "
            f"₹{inv.get('portfolio_value_inr', 0) / 100000:.0f}L · "
            f"**{exposure:.1f}% exposed**"
        ):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.progress(min(exposure / 100, 1.0), text=f"{exposure:.1f}% portfolio exposure")
            with col2:
                if st.button(
                    "💬 Copilot",
                    key=f"{prefix}_cop_{inv_id}",
                    type="primary",
                ):
                    event_text = st.session_state.get("current_event_text", "recent market event")
                    st.session_state.copilot_messages = []
                    st.session_state.copilot_investor_id = inv_id
                    st.session_state.pending_copilot_question = (
                        f"Market event: {event_text[:150]}. "
                        f"{inv_name} has {inv_exposure:.1f}% portfolio exposure. "
                        f"Direct sectors: {', '.join(inv_direct[:3])}. "
                        f"Affected holdings: {', '.join([h['fund_name'] for h in inv_holdings[:3]])}. "
                        f"Risk profile: {inv_risk}. "
                        f"Give specific RM recommendation with action items."
                    )
                    st.session_state.current_view = "Portfolio Copilot"
                    st.rerun()

            holdings = inv_holdings
            direct_h = [h for h in holdings if h.get("impact_type") == "direct"]
            second_h = [h for h in holdings if h.get("impact_type") == "second_order"]

            if direct_h:
                st.markdown(
                    f"**🎯 Direct Impact** ({inv.get('direct_exposure_pct', 0):.1f}%)"
                )
                st.dataframe(
                    [{"Fund": h["fund_name"],
                      "Weight": f"{h.get('weight_pct', 0):.1f}%",
                      "Value": f"₹{h.get('current_value_inr', 0) / 100000:.1f}L"}
                     for h in direct_h],
                    hide_index=True,
                    use_container_width=True,
                )

            if second_h:
                st.markdown(
                    f"**🔗 Second Order** ({inv.get('second_order_exposure_pct', 0):.1f}%)"
                )
                st.dataframe(
                    [{"Fund": h["fund_name"],
                      "Weight": f"{h.get('weight_pct', 0):.1f}%",
                      "Value": f"₹{h.get('current_value_inr', 0) / 100000:.1f}L"}
                     for h in second_h],
                    hide_index=True,
                    use_container_width=True,
                )

            st.caption("💬 Open in Copilot for personalised recommendation")


# ── render_news_section ───────────────────────────────────────────────────────

def render_news_section(signals: dict) -> None:
    combined_news = signals.get("combined_news", [])

    if combined_news:
        st.markdown("##### 📰 Market News")
        for i, article in enumerate(combined_news):
            evt_title = article["title"]
            tag = article.get("tag", "national")
            tag_label = "🌍 Global" if tag == "global" else "🇮🇳 National"
            url = article.get("url", "")

            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                with col1:
                    if url:
                        st.markdown(f"**[{article['title'][:120]}]({url})**")
                    else:
                        st.markdown(f"**{article['title'][:120]}**")
                    st.caption(
                        f"{tag_label} · {article.get('source', '')} · "
                        f"{str(article.get('published_at', ''))[:10]}"
                    )
                    if article.get("description"):
                        st.markdown(
                            f"<small>{article['description'][:200]}...</small>",
                            unsafe_allow_html=True,
                        )
                with col2:
                    if st.button(
                        "🔍 Analyse",
                        key=f"news_{i}_{abs(hash(evt_title)) % 99999}",
                        use_container_width=True,
                    ):
                        st.session_state.impact_results[evt_title] = "pending"

                if evt_title in st.session_state.get("impact_results", {}):
                    result = st.session_state.impact_results[evt_title]
                    if result == "pending":
                        with st.spinner("Identifying affected portfolios..."):
                            try:
                                _r = requests.post(
                                    f"{BACKEND_URL}/impact",
                                    json={"event_text": evt_title + " " + article.get("description", "")},
                                    timeout=60,
                                )
                                result = _r.json()
                                st.session_state.impact_results[evt_title] = result
                                st.session_state.current_event_text = evt_title + " " + article.get("description", "")
                            except Exception as exc:
                                st.warning(f"Analysis failed: {exc}")
                                del st.session_state.impact_results[evt_title]
                                result = None
                    if result and result != "pending":
                        render_impact_results(result, prefix=f"news_{i}")
    else:
        st.info("Loading market news...")


# ── render_book_overview ──────────────────────────────────────────────────────

def render_book_overview() -> None:
    portfolios = load_portfolios()
    if portfolios:
        total_aum = sum(p.get("portfolio_value_inr", 0) for p in portfolios)
        risk_counts: dict[str, int] = {}
        risk_aum: dict[str, float] = {}
        for p in portfolios:
            r = p.get("risk_profile", "Unknown")
            risk_counts[r] = risk_counts.get(r, 0) + 1
            risk_aum[r] = risk_aum.get(r, 0) + p.get("portfolio_value_inr", 0)

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(
                f"""<div style="background:#1B4F72;color:white;padding:16px;
                border-radius:8px;text-align:center;">
                <div style="font-size:12px;opacity:0.8;">TOTAL BOOK</div>
                <div style="font-size:24px;font-weight:700;">₹{total_aum/10000000:.1f} Cr</div>
                <div style="font-size:12px;opacity:0.8;">{len(portfolios)} investors</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with col2:
            agg = risk_counts.get("Aggressive", 0)
            agg_aum = risk_aum.get("Aggressive", 0)
            st.markdown(
                f"""<div style="background:#922B21;color:white;padding:16px;
                border-radius:8px;text-align:center;">
                <div style="font-size:12px;opacity:0.8;">AGGRESSIVE</div>
                <div style="font-size:24px;font-weight:700;">{agg}</div>
                <div style="font-size:12px;opacity:0.8;">₹{agg_aum/10000000:.1f} Cr</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with col3:
            mod = risk_counts.get("Moderate", 0)
            mod_aum = risk_aum.get("Moderate", 0)
            st.markdown(
                f"""<div style="background:#B7770D;color:white;padding:16px;
                border-radius:8px;text-align:center;">
                <div style="font-size:12px;opacity:0.8;">MODERATE</div>
                <div style="font-size:24px;font-weight:700;">{mod}</div>
                <div style="font-size:12px;opacity:0.8;">₹{mod_aum/10000000:.1f} Cr</div>
                </div>""",
                unsafe_allow_html=True,
            )
        with col4:
            con = risk_counts.get("Conservative", 0)
            con_aum = risk_aum.get("Conservative", 0)
            st.markdown(
                f"""<div style="background:#1A5276;color:white;padding:16px;
                border-radius:8px;text-align:center;">
                <div style="font-size:12px;opacity:0.8;">CONSERVATIVE</div>
                <div style="font-size:24px;font-weight:700;">{con}</div>
                <div style="font-size:12px;opacity:0.8;">₹{con_aum/10000000:.1f} Cr</div>
                </div>""",
                unsafe_allow_html=True,
            )
        st.markdown("<br>", unsafe_allow_html=True)

    render_news_section(load_signals())


# ── render_investor_detail ────────────────────────────────────────────────────

def render_investor_detail(investor_id: str) -> None:
    if st.button("← Back to Overview", type="secondary"):
        st.session_state.selected_investor_id = None
        st.rerun()

    investor = load_investor_detail(investor_id)
    if not investor:
        st.error("Could not load investor details")
        return

    risk = investor.get("risk_profile", "")
    color = {
        "Aggressive": COLORS["aggressive"],
        "Moderate": COLORS["moderate"],
        "Conservative": COLORS["conservative"],
    }.get(risk, "#666")

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"## {investor['name']}")
        st.markdown(
            f'<span style="background:{color};color:white;padding:3px 10px;'
            f'border-radius:4px;font-size:13px;font-weight:600;">{risk}</span>  '
            f'Age {investor.get("age")} · {investor.get("life_stage", "")}',
            unsafe_allow_html=True,
        )
    with col2:
        st.metric("Portfolio Value", f"₹{investor.get('portfolio_value_inr', 0) / 100000:.1f}L")
    with col3:
        if st.button("💬 Open in Copilot", type="primary", key=f"det_copilot_{investor_id}"):
            st.session_state.copilot_investor_id = investor_id
            st.session_state.current_view = "Portfolio Copilot"
            st.rerun()

    holdings = investor.get("holdings", [])
    if holdings:
        st.markdown("#### Holdings")
        holdings_data = [
            {
                "Fund": h["fund_name"],
                "Category": h.get("category", ""),
                "Weight %": f"{h.get('weight_pct', 0):.1f}%",
                "Value": f"₹{h.get('current_value_inr', 0) / 100000:.1f}L",
            }
            for h in sorted(holdings, key=lambda x: x.get("weight_pct", 0), reverse=True)
        ]
        st.dataframe(holdings_data, hide_index=True, use_container_width=True)

        sector_weights: dict[str, float] = {}
        for h in holdings:
            sectors = h.get("primary_sectors", [])
            if sectors:
                weight_per_sector = h.get("weight_pct", 0) / len(sectors)
                for s in sectors:
                    sector_weights[s] = sector_weights.get(s, 0) + weight_per_sector

        if sector_weights:
            top_sectors = sorted(sector_weights.items(), key=lambda x: x[1], reverse=True)[:6]
            st.markdown("#### Sector Exposure")
            fig = go.Figure(go.Bar(
                x=[v for _, v in top_sectors],
                y=[s for s, _ in top_sectors],
                orientation="h",
                marker_color=COLORS["primary"],
                text=[f"{v:.1f}%" for _, v in top_sectors],
                textposition="inside",
            ))
            fig.update_layout(
                height=250,
                margin=dict(l=0, r=0, t=0, b=0),
                paper_bgcolor="white",
                plot_bgcolor="white",
                showlegend=False,
                xaxis=dict(showgrid=False, showticklabels=False),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(fig, use_container_width=True)


# ── render_rm_dashboard ───────────────────────────────────────────────────────

def render_rm_dashboard() -> None:
    if st.session_state.selected_investor_id:
        render_investor_detail(st.session_state.selected_investor_id)
    else:
        render_book_overview()


# ── render_copilot ────────────────────────────────────────────────────────────

def render_copilot() -> None:
    # 1. Investor dropdown + Clear button in same row
    portfolios = load_portfolios()
    investor_options: dict[str, str | None] = {"All Investors": None}
    investor_options.update({
        inv["name"]: inv["investor_id"]
        for inv in sorted(portfolios, key=lambda x: x["name"])
    })

    default_investor_id = st.session_state.get("copilot_investor_id")
    default_index = 0
    if default_investor_id:
        for i, (name, inv_id) in enumerate(investor_options.items()):
            if inv_id == default_investor_id:
                default_index = i
                break

    col_dd, col_clr = st.columns([4, 1])
    with col_dd:
        selected_name = st.selectbox(
            "Investor",
            options=list(investor_options.keys()),
            index=default_index,
            key="copilot_investor_select",
        )
    with col_clr:
        st.markdown("<div style='margin-top:28px'>", unsafe_allow_html=True)
        if st.button("🗑️ Clear", key="clear_copilot", help="Clear conversation history"):
            st.session_state.copilot_messages = []
            st.session_state.pending_copilot_question = None
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
    st.session_state.copilot_investor_id = investor_options[selected_name]

    st.markdown("---")

    # 2. Chat input (prominent, at top)
    st.markdown("""
<style>
.stChatInput { border: 2px solid #1B4F72 !important; border-radius: 8px !important; }
.stChatInput textarea { font-size: 15px !important; }
</style>
""", unsafe_allow_html=True)
    if prompt := st.chat_input("💬 Ask about portfolio impact, risk or recommendations..."):
        if "copilot_messages" not in st.session_state:
            st.session_state.copilot_messages = []
        st.session_state.copilot_messages.append({"role": "user", "content": prompt})
        st.session_state.pending_copilot_question = prompt
        st.rerun()

    # 3. Message history
    for msg in st.session_state.get("copilot_messages", []):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # 4. Contextual suggested questions as compact 2-column pills
    selected_id = st.session_state.get("copilot_investor_id")
    investor_name = "this investor"
    if selected_id:
        try:
            _inv_detail = load_investor_detail(selected_id)
            investor_name = _inv_detail.get("name", "this investor") if _inv_detail else "this investor"
        except Exception:
            investor_name = "this investor"

    if selected_id:
        suggestions = [
            f"Summarise {investor_name}'s portfolio risk",
            f"What should I tell {investor_name} about current markets?",
            f"Is {investor_name}'s portfolio well diversified?",
            f"What is {investor_name}'s biggest risk right now?",
        ]
    else:
        suggestions = [
            "Which investor has highest equity exposure?",
            "Which conservative investors hold risky funds?",
            "Summarise the overall book risk",
            "Which investor needs rebalancing most urgently?",
        ]

    st.markdown("**Quick questions:**")
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        with cols[i % 2]:
            if st.button(
                suggestion,
                key=f"sq_{abs(hash(suggestion)) % 99999}",
                use_container_width=True,
            ):
                if "copilot_messages" not in st.session_state:
                    st.session_state.copilot_messages = []
                st.session_state.copilot_messages.append({"role": "user", "content": suggestion})
                st.session_state.pending_copilot_question = suggestion
                st.rerun()


# ── render_eval_results ───────────────────────────────────────────────────────

def render_eval_results() -> None:
    st.title("Eval Results")

    eval_data = load_eval()

    if eval_data is None:
        st.info("No eval runs yet. Click 'Run Eval Suite' to start.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Examples", eval_data.get("total_examples", 0))
        m2.metric(
            "Unit Test Pass Rate",
            f"{eval_data.get('unit_test_pass_rate', 0) * 100:.1f}%",
        )
        m3.metric("Avg Judge Score", f"{eval_data.get('avg_judge_score', 0):.2f} / 5.0")
        m4.metric("Constraint Violations", eval_data.get("constraint_violations", 0))

        if eval_data.get("meets_all_thresholds"):
            st.success("All thresholds met. Pipeline is production-ready.")
        else:
            st.error("One or more thresholds not met. Review failures below.")

        st.caption(f"Last run: {eval_data.get('timestamp', '')}")

        per_example = eval_data.get("per_example_results", [])
        if per_example:
            st.dataframe(
                [
                    {
                        "ID": r.get("id", ""),
                        "Investor": r.get("investor_id", ""),
                        "Event": r.get("event_text", "")[:60],
                        "Unit Pass": (
                            f"{r['unit_pass_rate'] * 100:.0f}%"
                            if r.get("unit_pass_rate") is not None else "N/A"
                        ),
                        "Judge Score": (
                            f"{r['judge_score']:.2f}"
                            if r.get("judge_score") is not None else "N/A"
                        ),
                        "Status": "✅" if r.get("status") == "PASS" else "❌",
                    }
                    for r in per_example
                ],
                use_container_width=True,
                hide_index=True,
            )

            score_keys = [
                "relevance", "constraint", "personalisation", "actionability", "accuracy"
            ]
            all_scores: dict[str, list[float]] = {k: [] for k in score_keys}
            for entry in per_example:
                for k in score_keys:
                    v = (entry.get("scores") or {}).get(k)
                    if v is not None:
                        all_scores[k].append(float(v))

            avgs = [
                round(sum(v) / len(v), 2) if v else 0.0
                for v in all_scores.values()
            ]
            fig_bar = go.Figure(go.Bar(
                x=[k.capitalize() for k in score_keys],
                y=avgs,
                marker_color=[
                    "#27AE60" if a >= 4.0 else ("#F39C12" if a >= 3.0 else "#E74C3C")
                    for a in avgs
                ],
                text=avgs,
                textposition="outside",
            ))
            fig_bar.update_layout(
                title="LLM Judge Scores by Dimension",
                yaxis=dict(range=[0, 5.5]),
                showlegend=False,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    if st.button("Run Eval Suite"):
        try:
            r = requests.post(f"{BACKEND_URL}/evals/run", timeout=10)
            r.raise_for_status()
            st.info("Eval suite started. Refresh this tab in 2–3 minutes to see results.")
        except Exception as exc:
            st.warning(f"Failed to trigger eval: {exc}")


# ══════════════════════════════════════════════════════════════════════════════
# Process pending copilot question BEFORE columns render
# ══════════════════════════════════════════════════════════════════════════════

if st.session_state.get("pending_copilot_question"):
    _question = st.session_state.pop("pending_copilot_question")
    print(f"DEBUG: Processing copilot question: {_question}")
    print(f"DEBUG: Messages count: {len(st.session_state.get('copilot_messages', []))}")
    print(f"DEBUG: Investor ID: {st.session_state.get('copilot_investor_id')}")
    with st.spinner("Thinking..."):
        try:
            _resp = requests.post(
                f"{BACKEND_URL}/copilot",
                json={
                    "messages": st.session_state.get("copilot_messages", []),
                    "investor_id": st.session_state.get("copilot_investor_id"),
                },
                timeout=60,
            )
            print(f"DEBUG: Response status: {_resp.status_code}")
            print(f"DEBUG: Response body: {_resp.text[:200]}")
            if _resp.status_code != 200:
                _reply = f"Server error {_resp.status_code}: {_resp.text[:200]}"
            elif not _resp.text.strip():
                _reply = "Empty response from server. Check uvicorn logs."
            else:
                try:
                    _result = _resp.json()
                    _reply = _result.get("response", "No response received")
                except Exception as _parse_err:
                    _reply = f"Parse error: {_parse_err}. Raw: {_resp.text[:200]}"
            if "copilot_messages" not in st.session_state:
                st.session_state.copilot_messages = []
            st.session_state.copilot_messages.append({"role": "assistant", "content": _reply})
        except Exception as _exc:
            if "copilot_messages" not in st.session_state:
                st.session_state.copilot_messages = []
            st.session_state.copilot_messages.append(
                {"role": "assistant", "content": f"Error contacting API: {_exc}"}
            )

# ══════════════════════════════════════════════════════════════════════════════
# Three-column layout
# ══════════════════════════════════════════════════════════════════════════════

left_col, main_col, right_col = st.columns([1, 3, 1])

# ── LEFT COLUMN — Navigation + Clients ───────────────────────────────────────

with left_col:
    st.markdown("## 📈 Pravar.AI")
    st.markdown("*Wealth Management OS*")
    st.markdown("---")

    st.markdown("**Navigation**")
    views = ["RM Dashboard", "Portfolio Copilot", "Eval Results"]
    icons = {"RM Dashboard": "🏦", "Portfolio Copilot": "💬", "Eval Results": "🔬"}
    for view in views:
        if st.button(
            f"{icons[view]} {view}",
            key=f"nav_{view}",
            use_container_width=True,
            type="primary" if st.session_state.current_view == view else "secondary",
        ):
            st.session_state.current_view = view
            st.rerun()

    st.markdown("---")
    st.markdown("**👥 Clients**")

    portfolios = load_portfolios()
    if portfolios:
        for inv in sorted(
            portfolios, key=lambda x: x.get("portfolio_value_inr", 0), reverse=True
        ):
            if st.button(
                inv["name"] + f" · ₹{inv.get('portfolio_value_inr', 0) / 100000:.0f}L",
                key=f"client_{inv['investor_id']}",
                use_container_width=True,
                type="primary" if st.session_state.get("selected_investor_id") == inv["investor_id"] else "secondary",
            ):
                st.session_state.selected_investor_id = inv["investor_id"]
                st.session_state.current_view = "RM Dashboard"
                st.rerun()

# ── MIDDLE COLUMN — Main content ──────────────────────────────────────────────

with main_col:
    if st.session_state.current_view == "RM Dashboard":
        if st.session_state.get("selected_investor_id"):
            render_investor_detail(st.session_state.selected_investor_id)
        else:
            render_book_overview()
    elif st.session_state.current_view == "Portfolio Copilot":
        render_copilot()
    elif st.session_state.current_view == "Eval Results":
        render_eval_results()

# ── RIGHT COLUMN — Contextual info panel ─────────────────────────────────────

with right_col:
    signals = load_signals()
    portfolios = load_portfolios()

    # 1. LIVE SIGNALS
    st.markdown("**⚡ Live Signals**")
    price_signals = signals.get("price_signals", []) if signals else []

    if price_signals:
        for signal in price_signals:
            change = signal.get("change_pct", 0)
            value = signal.get("current_value", 0)
            last_date = signal.get("last_date", "")
            is_alert = signal.get("is_alert", False)
            if change > 0:
                arrow, color = "▲", "#27AE60"
            elif change < 0:
                arrow, color = "▼", "#E74C3C"
            else:
                arrow, color = "→", "#7F8C8D"
            alert_badge = " 🔔" if is_alert else ""
            st.markdown(
                f'<div style="margin:4px 0;padding:6px 8px;'
                f'background:white;border-radius:6px;'
                f'border-left:3px solid {color};">'
                f'<span style="font-size:11px;color:#5D6D7E;">{signal["index"]}</span><br>'
                f'<span style="font-weight:700;font-size:14px;">{value:,.0f}</span> '
                f'<span style="color:{color};font-size:12px;">'
                f'{arrow}{abs(change):.1f}%{alert_badge}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.caption(f"As of {price_signals[0].get('last_date', '')}")
        st.caption(f"🔔 Alert threshold: >{PRICE_MOVE_THRESHOLD}%")
    else:
        st.caption("Unable to fetch market data")

    st.markdown("---")

    # 2. ALERT SETTINGS
    st.markdown("**⚙️ Alert Settings**")
    st.session_state.exposure_threshold = st.slider(
        "Min exposure %",
        min_value=0,
        max_value=100,
        value=st.session_state.get("exposure_threshold", 15),
        step=5,
        help="Show investors above this exposure threshold",
    )

    st.markdown("---")

    # 4. NEXT EVENTS
    st.markdown("**📅 Next Events**")
    upcoming = signals.get("upcoming_events", [])[:4] if signals else []

    if upcoming:
        for event in upcoming:
            impact_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(
                event.get("impact", "medium"), "🟡"
            )
            days = event.get("days_away", 0)
            label = event["label"][:35]
            st.markdown(
                f"{impact_icon} **{label}**  \n"
                f"<small style='color:gray'>{event['date']} · {days}d</small>",
                unsafe_allow_html=True,
            )
            st.markdown("")
    else:
        st.caption("No events in next 60 days")
