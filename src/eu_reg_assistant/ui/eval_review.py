"""Local-only developer tool for human verification of eval/questions.jsonl and judge calibration.

Run separately from the public Q&A app so public deployments never expose repo file writes:
    uv run streamlit run src/eu_reg_assistant/ui/eval_review.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from eu_reg_assistant.eval.judge_agreement import compute_judge_agreement
from eu_reg_assistant.eval.review_io import load_jsonl, load_provision_lookup, save_jsonl_atomic
from eu_reg_assistant.ui.theme import build_css, esc, safe_https_url

REPO_ROOT = Path(__file__).resolve().parents[3]
QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.jsonl"
LABELS_TEMPLATE_PATH = REPO_ROOT / "eval" / "human_labels_template.jsonl"
LABELS_OUT_PATH = REPO_ROOT / "eval" / "human_labels.jsonl"
STRUCTURAL_CHUNKS_PATH = REPO_ROOT / "data" / "processed" / "chunks_structural.jsonl"


@st.cache_data(show_spinner=False)
def _provision_lookup() -> dict[tuple[str, str], dict[str, str]]:
    return load_provision_lookup(STRUCTURAL_CHUNKS_PATH)


def _render_provision_box(
    pid: str, lang: str, lookup: dict[tuple[str, str], dict[str, str]]
) -> None:
    item = lookup.get((pid, lang)) or lookup.get((pid, "en")) or lookup.get((pid, "de"))
    if not item:
        st.caption(f"Provision `{pid}` not found in local `chunks_structural.jsonl`.")
        return
    url = esc(safe_https_url(item["eurlex_url"]))
    st.markdown(
        f'<div class="gr-claim"><div class="gr-claim-body">'
        f'<div class="source-meta">'
        f'<span class="cite-pill">{esc(item["citation_label"])}</span>'
        f'<span class="meta-pill">{esc(pid)}</span>'
        f'<span class="meta-pill">{esc(item["source_act"])} ({esc(item["version_date"])})</span>'
        f'<a class="source-link" href="{url}" target="_blank" '
        f'rel="noopener noreferrer">EUR-Lex &#8599;</a>'
        f"</div>"
        f'<div class="source-excerpt">{esc(item["text"])}</div>'
        f"</div></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title="Eval Review · EU Regulation Assistant", layout="centered")
    dark_mode = st.sidebar.toggle("Dark mode", value=True)
    st.markdown(build_css(dark_mode), unsafe_allow_html=True)

    st.markdown("## Evaluation Review & Human Labeling (Local Only)")
    mode = st.radio(
        "Review mode",
        ["1. Verify Questions (eval/questions.jsonl)", "2. Blind Judge Calibration (30 samples)"],
        horizontal=True,
    )
    lookup = _provision_lookup()

    if mode.startswith("1."):
        rows = load_jsonl(QUESTIONS_PATH)
        if not rows:
            st.warning(f"No questions found at `{QUESTIONS_PATH}`.")
            return
        verified_n = sum(1 for r in rows if r.get("verified_by_human"))
        st.progress(verified_n / len(rows), text=f"Verified {verified_n} / {len(rows)} questions")

        c1, c2 = st.columns(2)
        split_filter = c1.selectbox("Split", ["all", "dev", "test"], index=0)
        only_unverified = c2.checkbox("Show unverified only", value=True)

        filtered = [
            i
            for i, r in enumerate(rows)
            if (split_filter == "all" or r.get("split") == split_filter)
            and (not only_unverified or not r.get("verified_by_human"))
        ]
        if not filtered:
            st.success("All matching questions are verified.")
            return

        labels = [
            f"{rows[i]['id']} · {rows[i]['split']} · {rows[i]['category']} "
            f"({rows[i]['language'].upper()})" + (" ✓" if rows[i].get("verified_by_human") else "")
            for i in filtered
        ]
        row_idx = filtered[
            st.selectbox("Select question", range(len(filtered)), format_func=lambda p: labels[p])
        ]
        row = rows[row_idx]
        edited_q = st.text_area("Question text", value=str(row["question"]), key=f"vq_{row['id']}")
        edited_pts = st.text_area(
            "Gold key answer points (one per line)",
            value="\n".join(str(p) for p in row.get("key_answer_points", [])),
            key=f"vp_{row['id']}",
        )
        for pid in row.get("gold_provision_ids", []):
            _render_provision_box(str(pid), str(row["language"]), lookup)

        b1, b2 = st.columns(2)
        if b1.button("Save & Mark Verified", type="primary", use_container_width=True):
            rows[row_idx]["question"] = edited_q.strip()
            rows[row_idx]["key_answer_points"] = [
                ln.strip() for ln in edited_pts.splitlines() if ln.strip()
            ]
            rows[row_idx]["verified_by_human"] = True
            save_jsonl_atomic(QUESTIONS_PATH, rows)
            st.toast(f"Verified {row['id']}")
            st.rerun()
        if b2.button("Mark Unverified", use_container_width=True):
            rows[row_idx]["verified_by_human"] = False
            save_jsonl_atomic(QUESTIONS_PATH, rows)
            st.rerun()
        return

    cal_rows = load_jsonl(LABELS_OUT_PATH if LABELS_OUT_PATH.exists() else LABELS_TEMPLATE_PATH)
    if not cal_rows:
        st.warning("No calibration template found. Run `run_full_eval` first.")
        return

    labeled_n = sum(
        1
        for r in cal_rows
        if r.get("human_faithful") is not None and r.get("human_correct") is not None
    )
    st.progress(labeled_n / len(cal_rows), text=f"Labeled {labeled_n} / {len(cal_rows)} samples")

    if LABELS_OUT_PATH.exists() and labeled_n > 0:
        agr = compute_judge_agreement(LABELS_OUT_PATH)
        f_agr = agr["faithfulness"]
        c_agr = agr["correctness"]
        st.caption(
            f"Faithfulness agree/κ: {f_agr.get('percent_agreement', '—')} / "
            f"{f_agr.get('cohens_kappa', '—')} · Correctness agree/κ: "
            f"{c_agr.get('percent_agreement', '—')} / {c_agr.get('cohens_kappa', '—')}"
        )

    only_unlabeled = st.checkbox("Show unlabeled only", value=True)
    cal_idx = [
        i
        for i, r in enumerate(cal_rows)
        if not only_unlabeled or r.get("human_faithful") is None or r.get("human_correct") is None
    ]
    if not cal_idx:
        st.success("All 30 calibration samples labeled.")
        return

    cal_labels = [
        f"{cal_rows[i]['id']} · {cal_rows[i]['category']} ({cal_rows[i]['language'].upper()})"
        for i in cal_idx
    ]
    idx = cal_idx[
        st.selectbox("Select sample", range(len(cal_idx)), format_func=lambda p: cal_labels[p])
    ]
    sample = cal_rows[idx]

    st.markdown(f"**Question ({sample['language'].upper()}):** {sample['question']}")
    for pt in sample.get("key_answer_points", []):
        st.markdown(f"- {pt}")
    for c_num, cl in enumerate(sample.get("claims", []), start=1):
        pills = "".join(
            f'<span class="cite-pill">{esc(lbl)}</span>' for lbl in cl.get("citation_labels", [])
        )
        st.markdown(
            f'<div class="gr-claim"><div class="gr-claim-idx">{c_num:02d}</div>'
            f'<div class="gr-claim-body"><div class="gr-claim-text">{esc(cl["statement"])}</div>'
            f'<div class="cite-row">{pills}</div></div></div>',
            unsafe_allow_html=True,
        )
    for pid in sample.get("cited_provisions", []):
        _render_provision_box(str(pid), str(sample["language"]), lookup)

    with st.expander("Peek at LLM judge verdict (hidden for blind labeling)", expanded=False):
        st.write(
            f"Faithful: `{sample.get('judge_faithful')}` · "
            f"Correct: `{sample.get('judge_correct')}` — {sample.get('judge_rationale', '')}"
        )

    col_f, col_c = st.columns(2)
    h_faith = col_f.radio(
        "Human: Faithful?",
        [True, False],
        index=0 if sample.get("human_faithful", True) is not False else 1,
        key=f"hf_{sample['id']}",
    )
    h_corr = col_c.radio(
        "Human: Correct?",
        [True, False],
        index=0 if sample.get("human_correct", True) is not False else 1,
        key=f"hc_{sample['id']}",
    )
    h_note = st.text_input(
        "Optional note",
        value=str(sample.get("human_notes", "")),
        key=f"hn_{sample['id']}",
    )
    if st.button("Save Human Label", type="primary"):
        cal_rows[idx]["human_faithful"] = h_faith
        cal_rows[idx]["human_correct"] = h_corr
        cal_rows[idx]["human_notes"] = h_note.strip()
        save_jsonl_atomic(LABELS_OUT_PATH, cal_rows)
        st.toast(f"Saved label for {sample['id']}")
        st.rerun()


if __name__ == "__main__":
    main()
