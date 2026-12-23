"""Layout primitives: theme loading, page header, KPI cards, status pills and callouts. All dynamic text is HTML-escaped."""
from __future__ import annotations

import html
from typing import Iterable, Sequence

import streamlit as st

from dashboard import config


def esc(value: object) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def load_theme() -> None:
    """Inject theme.css (once per script run). A missing file leaves the default dark theme from .streamlit/config.toml."""
    try:
        css = config.THEME_CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def sidebar_brand() -> None:
    st.sidebar.markdown(
        f'<div class="rf-brand"><div class="rf-brand-mark">RF</div><div><div class="rf-brand-name">{esc(config.APP_NAME)}</div>'
        f'<div class="rf-brand-sub">Research Intelligence Engine</div></div></div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str, eyebrow: str | None = None) -> None:
    eyebrow_html = f'<div class="rf-eyebrow">{esc(eyebrow)}</div>' if eyebrow else ""
    st.markdown(f'<div class="rf-header">{eyebrow_html}<div class="rf-title">{esc(title)}</div>'
                f'<div class="rf-subtitle">{esc(subtitle)}</div></div>', unsafe_allow_html=True)


def kpi_card_html(label: str, value: object, caption: str | None = None, accent: str = "purple") -> str:
    cap = f'<div class="rf-kpi-caption">{esc(caption)}</div>' if caption else ""
    return (f'<div class="rf-card rf-accent-{esc(accent)}"><div class="rf-kpi-label">{esc(label)}</div>'
            f'<div class="rf-kpi-value">{esc(value)}</div>{cap}</div>')


def kpi_row(items: Sequence[tuple[str, object, str | None]], accents: Iterable[str] = ("purple", "cyan", "green", "amber")) -> None:
    """``items`` = (label, value, caption). Uses one column per card; Streamlit stacks them on narrow screens."""
    cols = st.columns(len(items))
    palette = list(accents)
    for i, (col, (label, value, caption)) in enumerate(zip(cols, items)):
        col.markdown(kpi_card_html(label, value, caption, palette[i % len(palette)]), unsafe_allow_html=True)


def pill_html(text: str, tone: str = "off") -> str:
    return f'<span class="rf-pill rf-pill-{esc(tone)}">{esc(text)}</span>'


def callout(text: str, tone: str = "info") -> None:
    cls = {"info": "", "warn": " rf-callout-warn", "bad": " rf-callout-bad", "good": " rf-callout-good"}.get(tone, "")
    st.markdown(f'<div class="rf-callout{cls}">{esc(text)}</div>', unsafe_allow_html=True)


def fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.0f} ms"
