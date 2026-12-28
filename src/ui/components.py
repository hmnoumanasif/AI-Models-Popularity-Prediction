"""Small HTML building blocks (brand, number cards, chips, headings).

Everything is plain markup styled by `src/ui/styles.py`, so it follows the light/dark
theme automatically. All text that comes from data is escaped.
"""
import html

import streamlit as st


def logo_svg(size=38):
    """The brand mark: three rising bars. The favicon in assets/ is the same drawing."""
    return (
        f'<svg class="logo" width="{size}" height="{size}" viewBox="0 0 40 40" role="img" aria-label="logo">'
        '<rect width="40" height="40" rx="10" style="fill:var(--accent)"/>'
        '<rect x="8" y="22" width="6" height="9" rx="2" style="fill:var(--accent-ink)"/>'
        '<rect x="17" y="16" width="6" height="15" rx="2" style="fill:var(--accent-ink)"/>'
        '<rect x="26" y="9" width="6" height="22" rx="2" style="fill:var(--accent-ink)"/></svg>'
    )


def brand_html():
    return (f'<div class="brand">{logo_svg()}<div><div class="brand-name">AI Models Popularity Predictor</div>'
            '<div class="brand-sub">Intelligence Hub</div></div></div>')


def label_html(text):
    return f'<div class="side-label">{html.escape(text)}</div>'


def loader_html(text):
    return (f'<div class="loader" role="status"><div class="loader-box"><div class="loader-bar"></div>'
            f'<p>{html.escape(text)}</p></div></div>')


def pill_html(kind, text):
    """Status pill. kind: ok | info | bad"""
    return f'<span class="pill {kind}">{html.escape(text)}</span>'


def chip_html(label, value):
    return f'<span class="chip">{html.escape(label)}<b>{html.escape(str(value))}</b></span>'


def hero_details(subtitle, badges):
    """Subtitle and status badges under the page title. `badges` is ready HTML."""
    st.markdown(f'<div class="hero-sub">{html.escape(subtitle)}</div>'
                f'<div class="chips">{"".join(badges)}</div>', unsafe_allow_html=True)


def kpis(items, columns=4):
    """A row of key numbers. items: (label, value)"""
    cards = []
    for label, value in items:
        size = " long" if len(str(value)) > 11 else ""
        cards.append(f'<div class="kpi"><div class="kpi-label">{html.escape(label)}</div>'
                     f'<div class="kpi-value{size}">{html.escape(str(value))}</div></div>')
    st.markdown(f'<div class="kpis" style="--cols:{int(columns)}">{"".join(cards)}</div>', unsafe_allow_html=True)


def facts(items, title="Key facts, calculated from the data"):
    rows = "".join(f"<li>{html.escape(str(text))}</li>" for text in items)
    st.markdown(f'<div class="facts"><div class="facts-title">{html.escape(title)}</div>'
                f'<ul>{rows}</ul></div>', unsafe_allow_html=True)


def subhead(title, note=""):
    """A heading for a table that is not inside a card."""
    note_html = f'<span class="subhead-note">{html.escape(note)}</span>' if note else ""
    st.markdown(f'<div class="subhead"><span class="subhead-title">{html.escape(title)}</span>{note_html}</div>',
                unsafe_allow_html=True)


def section(title, question=""):
    """A card with a title and the question its content answers."""
    number = st.session_state.get("_cards", 0)
    st.session_state["_cards"] = number + 1
    box = st.container(key=f"card_{number}")
    question_html = f'<div class="card-q">{html.escape(question)}</div>' if question else ""
    box.markdown(f'<div class="card-head"><span class="swatch"></span>'
                 f'<span class="card-title">{html.escape(title)}</span></div>{question_html}',
                 unsafe_allow_html=True)
    return box
