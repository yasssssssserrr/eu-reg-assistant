"""Google Research–inspired dual-mode (Dark/Light) Streamlit UI for EU AI Act & GDPR Q&A."""

from __future__ import annotations

import os
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from eu_reg_assistant.ingest.cellar import EUR_LEX_REUSE_NOTICE
from eu_reg_assistant.ui.theme import build_css, esc, safe_https_url

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "1000"))
LOGO_PATH = Path(__file__).resolve().parents[3] / "docs" / "assets" / "logo.png"

EXAMPLE_QUERIES: list[tuple[str, str, str]] = [
    (
        "2026 Amendment Deadlines",
        "AI Act · EN",
        "Under the AI Act as amended by Regulation (EU) 2026/1744, when do the rules for "
        "Annex III and Annex I high-risk AI systems start to apply?",
    ),
    (
        "Right to Erasure (Art. 17)",
        "DSGVO · DE",
        "Was regelt Art. 17 Abs. 1 DSGVO zum Recht auf Löschung?",
    ),
    (
        "Cross-Language DPIA",
        "GDPR · EN/DE",
        "Under the GDPR, when is a 'Datenschutz-Folgenabschätzung' mandatory?",
    ),
    (
        "Out-of-Scope Refusal",
        "Guardrail · EN",
        "What penalties does the California Consumer Privacy Act (CCPA) impose?",
    ),
]


def _error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except ValueError:
        pass
    return resp.text


def _check_api_health(api_url: str) -> tuple[bool, str]:
    try:
        resp = httpx.get(f"{api_url}/health", timeout=2.5)
        if resp.status_code == 200:
            return True, "API & Qdrant online"
        return False, f"API degraded ({resp.status_code})"
    except httpx.HTTPError:
        return False, "API offline"


def _render_answer(data: dict[str, Any]) -> None:
    """Render a VerifiedAnswer using Google Research's offset-two-up editorial rhythm."""
    claims = data.get("claims", [])
    sources = data.get("sources", [])
    timings = data.get("timings", {})
    total_s = float(timings.get("total_ms", 0.0)) / 1000.0
    cost = float(data.get("estimated_cost_usd", 0.0))
    status_val = "Refused" if data.get("refused") else f"{len(claims)} Verified"
    gr = data.get("guardrails") or {}
    gr_action = str(gr.get("input_action", "allow"))
    gr_flags = [str(f) for f in gr.get("flags", [])]
    if gr_action == "block":
        gr_label = "Blocked"
    elif gr_action == "sanitize" or not gr.get("output_checks_passed", True) or gr_flags:
        gr_label = f"Filtered ({len(gr_flags)})"
    else:
        gr_label = "Passed"

    stats_html = (
        f'<div class="gr-stat-stack">'
        f'<div class="gr-stat-row"><span class="gr-stat-k">Status</span>'
        f'<span class="gr-stat-v">{esc(status_val)}</span></div>'
        f'<div class="gr-stat-row"><span class="gr-stat-k">Guardrails</span>'
        f'<span class="gr-stat-v">{esc(gr_label)}</span></div>'
        f'<div class="gr-stat-row"><span class="gr-stat-k">Sources</span>'
        f'<span class="gr-stat-v">{len(sources)}</span></div>'
        f'<div class="gr-stat-row"><span class="gr-stat-k">Latency</span>'
        f'<span class="gr-stat-v">{total_s:.2f}s</span></div>'
        f'<div class="gr-stat-row"><span class="gr-stat-k">Est. cost</span>'
        f'<span class="gr-stat-v">${cost:.4f}</span></div>'
        f"</div>"
    )

    if data.get("refused"):
        reason = esc(data.get("refusal_reason") or "Insufficient evidence in indexed texts.")
        missing = esc(data.get("missing_information") or "")
        missing_html = (
            f'<div class="refusal-missing"><strong>Missing from indexed sources:</strong> '
            f"{missing}</div>"
            if missing
            else ""
        )
        st.markdown(
            f'<div class="gr-two-up">'
            f'<div><div class="gr-two-up-title">Grounded Refusal</div>{stats_html}</div>'
            f'<div><div class="refusal-box"><div class="refusal-body">{reason}</div>'
            f"{missing_html}</div></div></div>",
            unsafe_allow_html=True,
        )
    else:
        url_by_cid = {
            str(s.get("chunk_id", "")): safe_https_url(str(s.get("eurlex_url", "")))
            for s in sources
        }
        claim_cards: list[str] = []
        for idx, claim in enumerate(claims, start=1):
            cids = list(claim.get("chunk_ids", []))
            pills = []
            for pos, lbl in enumerate(claim.get("citation_labels", [])):
                href = url_by_cid.get(cids[pos] if pos < len(cids) else "")
                if href:
                    pills.append(
                        f'<a class="cite-pill" href="{esc(href)}" target="_blank" '
                        f'rel="noopener noreferrer">{esc(lbl)} &#8599;</a>'
                    )
                else:
                    pills.append(f'<span class="cite-pill">{esc(lbl)}</span>')
            claim_cards.append(
                f'<div class="gr-claim"><div class="gr-claim-idx">{idx:02d}</div>'
                f'<div class="gr-claim-body">'
                f'<div class="gr-claim-text">{esc(claim.get("statement", ""))}</div>'
                f'<div class="cite-row">{"".join(pills)}</div></div></div>'
            )

        st.markdown(
            f'<div class="gr-two-up">'
            f'<div><div class="gr-two-up-title">Grounded Summary</div>{stats_html}</div>'
            f"<div>{''.join(claim_cards)}</div></div>",
            unsafe_allow_html=True,
        )

        if sources:
            st.markdown(f"### Verified Retrieved Provisions ({len(sources)})")
            for src in sources:
                badge = f"{src['citation_label']}  ·  {src['source_act']} ({src['version_date']})"
                safe_url = esc(safe_https_url(str(src.get("eurlex_url", ""))))
                with st.expander(badge, expanded=False):
                    st.markdown(
                        f'<div class="source-meta">'
                        f'<span class="meta-pill">{esc(src["provision_id"])}</span>'
                        f'<span class="meta-pill">{esc(src["chunk_id"])}</span>'
                        f'<span class="meta-pill">{esc(str(src["language"]).upper())}</span>'
                        f'<a class="source-link" href="{safe_url}" target="_blank" '
                        f'rel="noopener noreferrer">Open official text on EUR-Lex &#8599;</a>'
                        f"</div>"
                        f'<div class="source-excerpt">{esc(src["excerpt"])}</div>',
                        unsafe_allow_html=True,
                    )

    st.markdown(
        f'<div class="telemetry-bar">'
        f'<span><span class="dim">REQ</span> {esc(str(data.get("request_id", ""))[:8])}</span>'
        f'<span class="gr-dot-sep"></span>'
        f'<span><span class="dim">MODEL</span> '
        f"{esc(data.get('provider', ''))}/{esc(data.get('model', ''))}</span>"
        f'<span class="gr-dot-sep"></span>'
        f'<span><span class="dim">RETRIEVAL</span> '
        f"{float(timings.get('retrieval_ms', 0.0)):.0f}ms</span>"
        f'<span class="gr-dot-sep"></span>'
        f'<span><span class="dim">GENERATION</span> '
        f"{float(timings.get('generation_ms', 0.0)):.0f}ms</span>"
        f'<span class="gr-dot-sep"></span>'
        f'<span><span class="dim">TOKENS</span> '
        f"{int(data.get('prompt_tokens', 0))}&#8594;{int(data.get('completion_tokens', 0))}</span>"
        f'<span class="gr-dot-sep"></span>'
        f'<span><span class="dim">DROPPED</span> {int(data.get("dropped_claims_count", 0))}</span>'
        + (
            f'<span class="gr-dot-sep"></span>'
            f'<span><span class="dim">GUARD</span> {esc(", ".join(gr_flags))}</span>'
            if gr_flags
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the public Dark/Light EU Regulation Assistant."""
    st.set_page_config(
        page_title="EU Regulation Assistant · AI Act & GDPR",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "§",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    st.session_state.setdefault("dark_mode", True)
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_answer", None)
    st.session_state.setdefault("session_id", str(uuid.uuid4()))

    api_url = DEFAULT_API_URL.rstrip("/")
    session_headers = {"X-Client-Session": str(st.session_state["session_id"])}

    with st.sidebar:
        st.markdown("### Workbench")
        dark_mode = st.toggle("Dark mode", key="dark_mode")
        lang_choice = st.selectbox("Answer language", ["Auto", "en", "de"], index=0)

        st.divider()
        st.markdown("#### Session History")
        history: list[tuple[str, dict[str, Any]]] = st.session_state["history"]
        if not history:
            st.caption("Queries asked in this session appear here.")
        else:
            for h_idx, (h_q, h_ans) in enumerate(reversed(history[-5:])):
                short_q = h_q if len(h_q) <= 44 else h_q[:41] + "..."
                if st.button(short_q, key=f"hist_{h_idx}", use_container_width=True):
                    st.session_state["question_input"] = h_q
                    st.session_state["last_answer"] = h_ans

        st.divider()
        st.markdown("#### Indexed Corpus")
        st.caption(
            "• **EU AI Act:** `02024R1689-20260727` (incl. Reg. 2026/1744 & DE corrigendum) "
            "+ recitals (`32024R1689`, `32026R1744`)\n"
            "• **GDPR:** `02016R0679-20160504` + recitals (`32016R0679`)\n"
            "• **Parity:** 1,609 EN / 1,609 DE provisions"
        )
        st.caption(EUR_LEX_REUSE_NOTICE)

    st.markdown(build_css(dark_mode), unsafe_allow_html=True)

    healthy, health_label = _check_api_health(api_url)
    dot_cls = "dot-ok" if healthy else "dot-down"
    st.markdown(
        f'<div class="gr-hero">'
        f'<div class="gr-hero-top">'
        f'<div class="gr-breadcrumbs"><span>EU Regulatory Research</span><span>/</span>'
        f'<span class="current">AI Act &amp; GDPR</span></div>'
        f'<div class="health-badge"><span class="{dot_cls}"></span>{esc(health_label)}</div>'
        f"</div>"
        f'<h1 class="gr-hero-title">EU Regulation Assistant</h1>'
        f'<div class="gr-meta-inline">'
        f"<span>AI Act 02024R1689-20260727</span><span class='gr-dot-sep'></span>"
        f"<span>GDPR 02016R0679</span><span class='gr-dot-sep'></span>"
        f"<span>1,609 EN &amp; DE Provisions</span><span class='gr-dot-sep'></span>"
        f"<span>Deterministic Citation Verification</span>"
        f"</div>"
        f'<p class="gr-disclaimer">'
        f"<strong>Not legal advice / Keine Rechtsberatung.</strong> "
        f"Grounded informational summaries strictly verified against indexed EU AI Act "
        f"(as amended by Regulation (EU) 2026/1744) and GDPR statutory text. "
        f"Confirm obligations against the authentic Official Journal of the European Union."
        f"</p></div>",
        unsafe_allow_html=True,
    )

    tab_qa, tab_lookup = st.tabs(["Ask a Question", "Direct Provision Lookup"])

    with tab_qa:
        question = st.text_area(
            "Question (English or German)",
            key="question_input",
            max_chars=MAX_QUERY_CHARS,
            height=110,
            placeholder=(
                "Ask in English or German — e.g. What does Art. 4a AI Act say about bias "
                "detection? / Was regelt Art. 17 Abs. 1 DSGVO?"
            ),
            label_visibility="collapsed",
        )
        col_btn, col_hint = st.columns([1.25, 3.75])
        ask_clicked = col_btn.button("Ask Assistant", type="primary", use_container_width=True)
        col_hint.caption(
            f"{len(question)}/{MAX_QUERY_CHARS} chars · Direct citations "
            "(`Art. 6(2) AI Act`, `Art. 17 Abs. 1 DSGVO`) resolve via metadata lookup."
        )

        if ask_clicked:
            cleaned = question.strip()
            if not cleaned:
                st.error("Please enter a question.")
            else:
                payload: dict[str, Any] = {"question": cleaned}
                if lang_choice in ("en", "de"):
                    payload["language"] = lang_choice
                with st.spinner("Retrieving provisions and verifying citations..."):
                    try:
                        resp = httpx.post(
                            f"{api_url}/ask",
                            json=payload,
                            headers=session_headers,
                            timeout=120.0,
                        )
                    except httpx.HTTPError as exc:
                        st.error(f"Could not reach API at {api_url}: {exc}")
                    else:
                        if resp.status_code == 200:
                            ans_data = resp.json()
                            st.session_state["last_answer"] = ans_data
                            st.session_state["history"].append((cleaned, ans_data))
                        else:
                            st.error(f"API error ({resp.status_code}): {_error_detail(resp)}")

        if st.session_state["last_answer"] is not None:
            _render_answer(st.session_state["last_answer"])
        else:
            st.divider()
            left_col, right_col = st.columns([1.15, 2.85], gap="large")
            with left_col:
                st.markdown("#### Example queries")
                st.caption(
                    "Select a sample prompt to inspect amended 2026 deadlines, German lookup, "
                    "cross-language retrieval, or grounded refusal."
                )
            with right_col:
                q_cols = st.columns(2)
                for idx, (title, tag, sample_q) in enumerate(EXAMPLE_QUERIES):
                    if q_cols[idx % 2].button(
                        f"{title}\n{tag}  →",
                        key=f"sample_card_{idx}",
                        use_container_width=True,
                    ):
                        st.session_state["question_input"] = sample_q
                        st.rerun()

    with tab_lookup:
        col_id, col_lang = st.columns([3, 1])
        prov_id = col_id.text_input(
            "Canonical provision ID",
            value="ai_act:art_113",
            help="Examples: ai_act:art_4a:1, ai_act:art_6:2, ai_act:anx_III:p1, gdpr:art_17:1",
        )
        lookup_lang = col_lang.selectbox("Language", ["Both", "en", "de"], index=0)

        if st.button("Lookup provision", type="primary"):
            params = {"language": lookup_lang} if lookup_lang in ("en", "de") else {}
            encoded_pid = urllib.parse.quote(prov_id.strip(), safe=":")
            try:
                resp = httpx.get(
                    f"{api_url}/provision/{encoded_pid}",
                    params=params,
                    headers=session_headers,
                    timeout=15.0,
                )
            except httpx.HTTPError as exc:
                st.error(f"Could not reach API at {api_url}: {exc}")
            else:
                if resp.status_code == 200:
                    for src in resp.json().get("sources", []):
                        safe_url = esc(safe_https_url(str(src.get("eurlex_url", ""))))
                        st.markdown(
                            f'<div class="gr-claim"><div class="gr-claim-body">'
                            f'<div class="source-meta">'
                            f'<span class="cite-pill">{esc(src["citation_label"])}</span>'
                            f'<span class="meta-pill">{esc(str(src["language"]).upper())}</span>'
                            f'<span class="meta-pill">{esc(src["source_act"])} '
                            f"({esc(src['version_date'])})</span>"
                            f'<a class="source-link" href="{safe_url}" target="_blank" '
                            f'rel="noopener noreferrer">Open on EUR-Lex &#8599;</a>'
                            f"</div>"
                            f'<div class="source-excerpt">{esc(src["excerpt"])}</div>'
                            f"</div></div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.error(f"Lookup error ({resp.status_code}): {_error_detail(resp)}")


if __name__ == "__main__":
    main()
