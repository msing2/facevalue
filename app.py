import html
from pathlib import Path

import pandas as pd
import streamlit as st

from dupe_model import ACTIVE_WEIGHT, MIN_SAVINGS, TIERS, DupeEngine, load_products

DATA_PATH = (
    Path(__file__).parent.parent / "data" / "processed" / "02_skincare_model_ready.csv"
)

INITIAL_RESULTS = 6
STAGGER_MS = 40

TIER_CLASSES = {TIERS[0]: "close", TIERS[1]: "similar", TIERS[2]: "closest"}

st.set_page_config(page_title="Face Value", layout="centered")

# Streamlit reruns re-render every card, so entrance animations are keyed to
# containers named fv-enter-<rank>-<product> and only added for a new product.
_stagger = "".join(
    f'[class*="st-key-fv-enter-{i}-"] {{ --fv-delay: {i * STAGGER_MS}ms; }}'
    for i in range(INITIAL_RESULTS)
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anton&family=Inter:wght@400;500;800&family=Instrument+Serif:ital@0;1&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --fv-page: #2E2E56;
  --fv-paper: #FFFFFF;
  --fv-ink: #2E2E56;
  --fv-muted-page: #9A98D7;
  --fv-muted-paper: #7F6070;
  --fv-original: #7F6070;
  --fv-accent: #FF8FC7;
  --fv-accent-paper: #6865C1;
  --fv-display: Anton, Impact, 'Arial Narrow Bold', sans-serif;
  --fv-sans: Inter, system-ui, sans-serif;
  --fv-serif: 'Instrument Serif', Georgia, serif;
  --fv-mono: 'IBM Plex Mono', ui-monospace, Menlo, monospace;
  --fv-ease-enter: cubic-bezier(0.2, 0, 0, 1);
}

.stApp, .stApp button, .stApp input { font-family: var(--fv-sans); }
[data-testid="stHeader"] { background: var(--fv-page); }
[data-testid="stMainBlockContainer"] { max-width: 820px; padding-top: 2.5rem; }

[data-testid="stWidgetLabel"] p {
  font-size: 11px; font-weight: 800; letter-spacing: 0.16em; text-transform: uppercase;
}

[data-testid="stSelectbox"] [role="group"],
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  border: 2px solid var(--fv-paper); border-radius: 0; color: var(--fv-paper);
}

[data-testid="stBaseButton-primary"] {
  background: var(--fv-accent); color: var(--fv-ink);
  border: 2px solid var(--fv-accent); border-radius: 0; box-shadow: none;
  transition: background-color 100ms, border-color 100ms, color 100ms, transform 100ms;
}
[data-testid="stBaseButton-primary"] p {
  font-size: 13px; font-weight: 800; letter-spacing: 0.14em; text-transform: uppercase;
}
[data-testid="stBaseButton-primary"]:hover {
  background: var(--fv-accent-paper); border-color: var(--fv-accent-paper); color: var(--fv-paper);
}
[data-testid="stBaseButton-primary"]:active { transform: translateY(1px); }
[data-testid="stBaseButton-primary"]:focus-visible,
[data-testid="stExpander"] summary:focus-visible {
  outline: 2px solid var(--fv-paper); outline-offset: 2px; box-shadow: none;
}

[data-testid="stExpander"] details { border-radius: 0; border-top: none; }
[data-testid="stExpander"] summary p { font-size: 13px; }

.fv-label {
  font-family: var(--fv-sans); font-size: 11px; font-weight: 800;
  letter-spacing: 0.16em; text-transform: uppercase; line-height: 1.3;
}

.fv-masthead {
  display: flex; justify-content: space-between; gap: 16px;
  padding-bottom: 8px; border-bottom: 3px solid var(--fv-paper);
}

.fv-hero { text-align: center; padding: 32px 0 24px; }
.fv-hero-stack { position: relative; display: inline-block; }
.fv-hero-word {
  font-family: var(--fv-display); font-size: clamp(64px, 12vw, 128px);
  line-height: 0.8; letter-spacing: -0.035em; text-transform: uppercase;
  color: var(--fv-paper);
}
.fv-strip {
  position: absolute; left: 50%; top: 50%;
  transform: translate(-50%, -50%) rotate(-4deg);
  background: var(--fv-accent); color: var(--fv-ink);
  font-family: var(--fv-serif); font-style: italic;
  font-size: clamp(18px, 2.6vw, 26px); line-height: 1.2;
  padding: 4px 12px; white-space: nowrap;
}

.fv-card {
  background: var(--fv-paper); color: var(--fv-ink);
  border: 2px solid var(--fv-ink); padding: 16px;
}
.fv-card-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; }
.fv-name { font-family: var(--fv-serif); font-size: 22px; line-height: 1.15; margin: 6px 0 4px; }
.fv-meta { font-size: 13px; color: var(--fv-muted-paper); }
.fv-price { font-family: var(--fv-display); font-size: 40px; line-height: 1; white-space: nowrap; }
.fv-price-struck {
  text-decoration: line-through; text-decoration-color: var(--fv-original);
  text-decoration-thickness: 3px;
}
.fv-original { margin-top: 8px; }
.fv-original .fv-card-label { color: var(--fv-original); }

.fv-tier-close { border: 4px solid var(--fv-accent-paper); }
.fv-tier-close .fv-card-label { color: var(--fv-accent-paper); }
.fv-tier-similar { border: 2px solid var(--fv-ink); }
.fv-tier-similar .fv-card-label { color: var(--fv-ink); }
.fv-tier-closest { border: 2px dashed var(--fv-muted-paper); }
.fv-tier-closest .fv-card-label { color: var(--fv-muted-paper); }

.fv-block { margin-top: 16px; }
.fv-meter-track {
  box-sizing: border-box; height: 10px; margin-top: 6px;
  border: 2px solid var(--fv-ink);
}
.fv-meter-fill { height: 100%; background: var(--fv-accent-paper); transform-origin: left; }

.fv-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.fv-chip { font-family: var(--fv-mono); font-size: 12px; line-height: 1.5; }
.fv-chip-match { border: 2px solid var(--fv-accent-paper); color: var(--fv-ink); padding: 1px 7px; }
.fv-chip-miss { border: 1px solid var(--fv-muted-paper); color: var(--fv-muted-paper); padding: 2px 8px; }
.fv-chips-page .fv-chip-match { border-color: var(--fv-accent); color: var(--fv-paper); }
.fv-chips-page .fv-chip-miss { border-color: var(--fv-muted-page); color: var(--fv-muted-page); }

.fv-diff {
  display: flex; flex-wrap: wrap; align-items: baseline; gap: 10px;
  margin-top: 16px; padding-top: 10px; border-top: 1px solid var(--fv-ink);
}
.fv-diff-value { font-size: 13px; font-weight: 500; }
.fv-caveat { font-size: 13px; color: var(--fv-muted-paper); margin-top: 10px; }

.fv-section {
  display: flex; justify-content: space-between; gap: 16px;
  border-top: 3px solid var(--fv-paper); padding-top: 8px; margin-top: 24px;
}
.fv-note { font-size: 13px; line-height: 1.5; color: var(--fv-muted-page); margin-top: 4px; }
.fv-empty { font-family: var(--fv-serif); font-style: italic; font-size: 22px; line-height: 1.3; margin-top: 8px; }

[class*="st-key-fv-enter-"], [class*="st-key-fv-card-"] { gap: 0; }
[class*="st-key-fv-enter-"] [data-testid="stMarkdownContainer"],
[class*="st-key-fv-card-"] [data-testid="stMarkdownContainer"] { margin-bottom: 0; }

@keyframes fv-rise {
  from { opacity: 0; transform: translateY(8px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes fv-fill {
  from { transform: scaleX(0); }
  to { transform: scaleX(1); }
}
[class*="st-key-fv-enter-"] {
  --fv-delay: STAGGER_LASTms;
  animation: fv-rise 240ms var(--fv-ease-enter) both;
  animation-delay: var(--fv-delay);
}
STAGGER_RULES
[class*="st-key-fv-enter-"] .fv-meter-fill {
  animation: fv-fill 400ms var(--fv-ease-enter) both;
  animation-delay: calc(var(--fv-delay) + 240ms);
}

@media (prefers-reduced-motion: reduce) {
  [class*="st-key-fv-enter-"],
  [class*="st-key-fv-enter-"] .fv-meter-fill,
  [data-testid="stBaseButton-primary"] {
    animation: none !important;
    transition: none !important;
  }
}
</style>
""".replace("STAGGER_LAST", str((INITIAL_RESULTS - 1) * STAGGER_MS)).replace(
    "STAGGER_RULES", _stagger
)

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_engine(path):
    return DupeEngine(load_products(path))


@st.cache_data(show_spinner=False)
def get_dupes(_engine, product_id, min_savings, active_weight):
    return _engine.find_dupes(
        product_id, min_savings=min_savings, active_weight=active_weight
    )


def esc(value):
    # "$" is escaped too so Streamlit's markdown never reads prices as LaTeX
    return html.escape(str(value)).replace("$", "&#36;")


def money(value):
    text = f"{value:,.0f}" if round(value, 2) == round(value) else f"{value:,.2f}"
    return f"&#36;{text}"


def category_label(category):
    return "All categories" if category == "all" else category.capitalize()


def html_block(markup):
    st.markdown(markup, unsafe_allow_html=True)


def chips(items, matched, on_page=False):
    spans = "".join(
        f'<span class="fv-chip fv-chip-{"match" if item in matched else "miss"}">'
        f"{esc(item)}</span>"
        for item in items
    )
    return f'<div class="fv-chips{" fv-chips-page" if on_page else ""}">{spans}</div>'


def section(left, right=""):
    html_block(
        f'<div class="fv-section"><span class="fv-label">{esc(left)}</span>'
        f'<span class="fv-label">{esc(right)}</span></div>'
    )


def original_card(row):
    meta = f"{esc(row['brand_name'])} · {esc(category_label(row['category']))}"
    return (
        '<div class="fv-card fv-original"><div class="fv-card-top"><div>'
        '<div class="fv-label fv-card-label">The original</div>'
        f'<div class="fv-name">{esc(row["product_name"])}</div>'
        f'<div class="fv-meta">{meta}</div></div>'
        f'<div class="fv-price fv-price-struck">{money(row["price"])}</div>'
        "</div></div>"
    )


def dupe_card(dupe, original_actives, shared_actives):
    meta = esc(dupe["brand_name"])
    if pd.notna(dupe.get("rating")):
        meta += f" · Rated {dupe['rating']:.1f} / 5"

    match = min(max(float(dupe["match_score"]), 0.0), 1.0)
    meter = (
        f'<div class="fv-block"><div class="fv-label">{match:.0%} ingredient match</div>'
        f'<div class="fv-meter-track"><div class="fv-meter-fill" style="width:{match * 100:.1f}%">'
        "</div></div></div>"
    )

    key_ingredients = ""
    if original_actives:
        ordered = sorted(original_actives, key=lambda a: a not in shared_actives)
        key_ingredients = (
            '<div class="fv-block"><div class="fv-label">Key ingredients · '
            f"{len(shared_actives)} of {len(original_actives)} shared</div>"
            f"{chips(ordered, shared_actives)}</div>"
        )

    difference = (
        '<div class="fv-diff"><span class="fv-label">Price difference</span>'
        f'<span class="fv-diff-value">{money(dupe["savings_usd"])} less · '
        f'{dupe["savings_pct"]:.0f}% lower price</span></div>'
    )

    caveat = ""
    if dupe["tier"] == TIERS[2]:
        caveat = (
            '<div class="fv-caveat">A weaker match. Nothing closer was found '
            "at this price difference, so compare the ingredient lists below.</div>"
        )

    return (
        f'<div class="fv-card fv-tier-{TIER_CLASSES[dupe["tier"]]}">'
        '<div class="fv-card-top"><div>'
        f'<div class="fv-label fv-card-label">{esc(dupe["tier"])}</div>'
        f'<div class="fv-name">{esc(dupe["product_name"])}</div>'
        f'<div class="fv-meta">{meta}</div></div>'
        f'<div class="fv-price">{money(dupe["price"])}</div></div>'
        f"{meter}{key_ingredients}{difference}{caveat}</div>"
    )


masthead = st.empty()
html_block(
    '<div class="fv-hero"><div class="fv-hero-stack">'
    '<div class="fv-hero-word">Face</div><div class="fv-hero-word">Value</div>'
    '<div class="fv-strip">same formula, not the same price</div>'
    "</div></div>"
)

if not DATA_PATH.exists():
    st.error(
        f"Couldn't find `data/processed/{DATA_PATH.name}`. Run the data prep "
        "cells in `notebooks/02_dupe_model.ipynb` to create it."
    )
    st.stop()

engine = get_engine(str(DATA_PATH))
products = engine.products

with st.sidebar:
    html_block('<div class="fv-label">Model settings</div>')
    min_savings = st.slider(
        "Minimum price difference (%)", 0, 90, MIN_SAVINGS, 5,
        help="Only show products at least this much cheaper than the original.",
    )
    active_weight = st.slider(
        "Weight on key ingredients", 0.0, 1.0, ACTIVE_WEIGHT, 0.05,
        help="Share of the match score that comes from shared key ingredients. "
             "The rest comes from overall formula similarity.",
    )

category_col, search_col = st.columns([1, 2.2])
categories = ["all"] + sorted(products["category"].unique())
category = category_col.selectbox("Category", categories, format_func=category_label)

masthead.markdown(
    '<div class="fv-masthead"><span class="fv-label">The dupe engine</span>'
    f'<span class="fv-label">{esc(category_label(category))}</span></div>',
    unsafe_allow_html=True,
)

pool = products if category == "all" else products[products["category"] == category]
pool = pool.sort_values(["brand_name", "product_name"])
labels = {
    idx: f"{row.brand_name} — {row.product_name} (${row.price:.2f})"
    for idx, row in pool.iterrows()
}

product_id = search_col.selectbox(
    "Original product",
    options=list(labels),
    format_func=labels.get,
    index=None,
    placeholder="Start typing a brand or product name...",
)

if product_id is None:
    st.session_state["animated_product"] = None
    html_block(
        '<div class="fv-note">Pick a product to see cheaper formulas built on '
        "the same key ingredients.</div>"
    )
    st.stop()

is_new_product = st.session_state.get("animated_product") != product_id
if is_new_product:
    st.session_state["animated_product"] = product_id
    st.session_state["show_all"] = False

original = products.loc[product_id]
html_block(original_card(original))

with st.spinner("Comparing ingredient lists…"):
    dupes = get_dupes(engine, product_id, min_savings, active_weight)

if dupes.empty:
    section("Cheaper alternatives", "None found")
    html_block(
        f'<div class="fv-empty">Nothing in {esc(category_label(original["category"]).lower())} '
        f"costs at least {min_savings}% less than this.</div>"
        '<div class="fv-note">Try another product or category, or lower the '
        "minimum price difference in the sidebar.</div>"
    )
    st.stop()

section("Cheaper alternatives", f"{len(dupes)} found")
html_block(
    '<div class="fv-note">Similar ingredients don\'t guarantee the same performance. '
    "Some prices are historical or converted from other currencies.</div>"
)

original_actives = engine.actives(product_id)
original_ingredients = set(original["ingredients"])
show_all = st.session_state.get("show_all", False)
shown = dupes if show_all else dupes.head(INITIAL_RESULTS)

for rank, (dupe_id, dupe) in enumerate(shown.iterrows()):
    animate = is_new_product and rank < INITIAL_RESULTS
    key = f"fv-{'enter' if animate else 'card'}-{rank}-{product_id}"
    with st.container(key=key):
        shared_actives = set(engine.shared_actives(product_id, dupe_id))
        html_block(dupe_card(dupe, original_actives, shared_actives))

        n_shared = sum(i in original_ingredients for i in set(dupe["ingredients"]))
        with st.expander(
            f"Ingredient overlap: {n_shared} of the original's "
            f"{len(original_ingredients)} ingredients"
        ):
            html_block(
                '<div class="fv-note">Full list for this product. Outlined '
                "ingredients also appear in the original.</div>"
                + chips(dupe["ingredients"], original_ingredients, on_page=True)
            )

if not show_all and len(dupes) > INITIAL_RESULTS:
    st.button(
        f"See all {len(dupes)} dupes",
        type="primary",
        on_click=lambda: st.session_state.update(show_all=True),
    )
