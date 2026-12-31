"""UI theme, escaping, and Streamlit AppTest smoke tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from eu_reg_assistant.ui.app import _error_detail
from eu_reg_assistant.ui.theme import build_css, esc, safe_https_url

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "eu_reg_assistant" / "ui" / "app.py"
EVAL_REVIEW_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "eu_reg_assistant" / "ui" / "eval_review.py"
)


def test_build_css_dark_and_light_tokens_and_scoped_rules() -> None:
    dark_css = build_css(dark_mode=True)
    light_css = build_css(dark_mode=False)

    assert "Google Sans Flex" in dark_css
    assert "color-scheme: dark;" in dark_css
    assert "#121317" in dark_css
    assert "#4fa0ff" in dark_css

    assert "color-scheme: light;" in light_css
    assert "#ffffff" in light_css
    assert "#3279f9" in light_css

    for css in (dark_css, light_css):
        assert 'button[data-testid="stBaseButton-primary"]' in css
        assert 'button[data-testid="stBaseButton-secondary"]' in css
        assert "p, li, span, label" not in css
        assert 'section[data-testid="stSidebar"] *' not in css


def test_html_escape_and_https_url_guard() -> None:
    assert esc('<script>"x"</script>') == "&lt;script&gt;&quot;x&quot;&lt;/script&gt;"
    assert safe_https_url("https://eur-lex.europa.eu/eli/reg/2024/1689/oj") == (
        "https://eur-lex.europa.eu/eli/reg/2024/1689/oj"
    )
    assert safe_https_url("javascript:alert(1)") == "https://eur-lex.europa.eu/"
    assert safe_https_url("http://insecure.example") == "https://eur-lex.europa.eu/"


def test_streamlit_app_renders_dark_and_light_without_error() -> None:
    with patch("eu_reg_assistant.ui.app._check_api_health", return_value=(True, "API online")):
        at = AppTest.from_file(str(APP_PATH), default_timeout=15)
        at.run()
        assert not at.exception
        assert at.session_state["dark_mode"] is True

        at.sidebar.toggle[0].set_value(False).run()
        assert not at.exception
        assert at.session_state["dark_mode"] is False


def test_error_detail_handles_json_and_non_json_responses() -> None:
    json_resp = httpx.Response(422, json={"detail": "Question too long."})
    html_resp = httpx.Response(502, text="<html>Bad Gateway</html>")
    assert _error_detail(json_resp) == "Question too long."
    assert _error_detail(html_resp) == "<html>Bad Gateway</html>"


def test_eval_review_ui_renders_without_error() -> None:
    at = AppTest.from_file(str(EVAL_REVIEW_PATH), default_timeout=15)
    at.run()
    assert not at.exception
