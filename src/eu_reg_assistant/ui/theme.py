"""Google Research Glue–inspired Dark/Light CSS tokens and HTML escaping helpers."""

from __future__ import annotations

import html
from functools import lru_cache
from pathlib import Path

STYLES_PATH = Path(__file__).with_name("styles.css")

DARK_TOKENS: dict[str, str] = {
    "scheme": "dark",
    "canvas": "#121317",
    "sidebar": "#18191d",
    "surface": "#18191d",
    "wash": "#212226",
    "divider": "rgba(230, 234, 240, 0.09)",
    "border": "rgba(230, 234, 240, 0.14)",
    "border_strong": "rgba(230, 234, 240, 0.24)",
    "ink": "#f8f9fc",
    "body": "#cdd4dc",
    "muted": "#9aa0a6",
    "cta_bg": "#f8f9fc",
    "cta_hover": "#e1e6ec",
    "cta_text": "#121317",
    "blue": "#4fa0ff",
    "blue_hover": "#76bbff",
    "cite_bg": "rgba(79, 160, 255, 0.12)",
    "cite_border": "rgba(79, 160, 255, 0.28)",
    "cite_text": "#9dd2ff",
    "refusal_bg": "rgba(242, 139, 130, 0.08)",
    "refusal_border": "#f28b82",
    "ok": "#42c868",
    "err": "#f28b82",
}

LIGHT_TOKENS: dict[str, str] = {
    "scheme": "light",
    "canvas": "#ffffff",
    "sidebar": "#f8f9fc",
    "surface": "#ffffff",
    "wash": "#f8f9fc",
    "divider": "rgba(33, 34, 38, 0.08)",
    "border": "rgba(33, 34, 38, 0.13)",
    "border_strong": "rgba(33, 34, 38, 0.26)",
    "ink": "#121317",
    "body": "#45474d",
    "muted": "#5f6368",
    "cta_bg": "#121317",
    "cta_hover": "#2f3034",
    "cta_text": "#ffffff",
    "blue": "#3279f9",
    "blue_hover": "#1a73e8",
    "cite_bg": "#eff6ff",
    "cite_border": "#d2e3fc",
    "cite_text": "#1a73e8",
    "refusal_bg": "#fef3f2",
    "refusal_border": "#d93025",
    "ok": "#009954",
    "err": "#d93025",
}


def esc(val: object) -> str:
    """HTML-escape dynamic strings before embedding in styled Streamlit markdown."""
    return html.escape(str(val), quote=True)


def safe_https_url(url: str) -> str:
    """Allow only HTTPS external links; fall back to EUR-Lex homepage otherwise."""
    cleaned = url.strip()
    return cleaned if cleaned.startswith("https://") else "https://eur-lex.europa.eu/"


@lru_cache(maxsize=1)
def _base_css() -> str:
    return STYLES_PATH.read_text(encoding="utf-8")


def build_css(dark_mode: bool) -> str:
    """Return scoped Google Research Glue CSS for Dark or Light mode."""
    t = DARK_TOKENS if dark_mode else LIGHT_TOKENS
    vars_css = "\n  ".join(f"--{k.replace('_', '-')}: {v};" for k, v in t.items() if k != "scheme")
    return (
        "<style>\n"
        f":root {{\n"
        f"  color-scheme: {t['scheme']};\n"
        f"  {vars_css}\n"
        f"  --radius-card: 16px;\n"
        f"  --radius-pill: 9999px;\n"
        f"}}\n"
        f"{_base_css()}\n"
        "</style>"
    )
