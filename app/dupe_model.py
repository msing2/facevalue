"""Dupe engine model (v2), used by the app and by notebooks/02_dupe_model.ipynb.

A cheaper product is a dupe when it contains most of the original's actives
(what the product does) and has a similar formula (what it's made of).
"""

import ast
import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

MIN_SAVINGS = 25

# Score = ACTIVE_WEIGHT * share of the original's actives the dupe has
#       + (1 - ACTIVE_WEIGHT) * formula similarity (TF-IDF)
ACTIVE_WEIGHT = 0.6
MIN_ACTIVE_MATCH = 0.5
# TF-IDF similarities are naturally low (a typical product's best match is
# about 0.22), so formula similarity at or above this counts as a full match.
# Without it, active match alone decides the score.
FORMULA_SCALE = 0.5
# Products with none of the tracked actives are matched on formula alone
MIN_FORMULA_NO_ACTIVES = 0.25

CLOSE_SCORE = 0.65
SIMILAR_SCORE = 0.45
FALLBACK_COUNT = 3

# Ingredients are listed by concentration, so the first ones define the base
TOP_N_INGREDIENTS = 12

# Same-brand products this alike are the same formula listed twice
SAME_BRAND_MAX_FORMULA = 0.8

TIERS = ["Close dupe", "Similar alternative", "Closest option"]

# Sephora's "treatments" category is mostly serums, and the other sources
# label the same products "serum", so the two are compared together
COMPARISON_GROUPS = {"serum": "serum & treatments", "treatments": "serum & treatments"}

EXCLUDED_CATEGORIES = ["value and gift sets", "wellness", "mini size"]

BAD_NAME_PATTERNS = (
    r"\bmini\b|"
    r"\btravel[\s-]?size\b|"
    r"\bwipes?\b|"
    r"\bgift[\s-]?sets?\b|"
    r"\bstarter[\s-]?kits?\b|"
    r"\btrial[\s-]?sets?\b"
)

# Glycerin and tocopherol are left out on purpose: they're in most products,
# so sharing them says nothing about whether two products are alike
ACTIVE_INGREDIENTS = [
    # treatment actives
    "niacinamide", "salicylic acid", "glycolic acid", "lactic acid",
    "mandelic acid", "azelaic acid", "tranexamic acid", "benzoyl peroxide",
    "bakuchiol", "ferulic acid", "resveratrol", "alpha arbutin", "kojic acid",
    "adapalene", "sulfur", "caffeine", "zinc pca",
    # soothing / barrier
    "squalane", "squalene", "panthenol", "cholesterol", "allantoin", "urea",
    "colloidal oatmeal", "bisabolol", "madecassoside",
    # occlusives and emollients
    "petrolatum", "dimethicone", "lanolin",
    # mineral and chemical sunscreen filters
    "zinc oxide", "titanium dioxide", "octocrylene", "homosalate", "oxybenzone",
    # clays
    "kaolin", "bentonite",
    # self-tanning
    "dihydroxyacetone", "erythrulose",
    # cleansing agents
    "cocamidopropyl betaine", "sodium laureth sulfate", "sodium lauryl sulfate",
    "decyl glucoside", "coco-glucoside", "sodium cocoyl isethionate",
    "sodium lauroyl sarcosinate",
]

INGREDIENT_GROUPS = {
    "ceramides": ["ceramide"],
    "hyaluronic acid": ["hyaluronic acid", "hyaluronate"],
    "vitamin c": ["ascorbic acid", "ascorbyl", "ascorbate"],
    "retinoids": ["retinol", "retinal", "retinyl", "hydroxypinacolone retinoate"],
    "peptides": ["peptide"],
    "centella": ["centella asiatica"],
    "aloe": ["aloe barbadensis", "aloe vera"],
    "shea butter": ["shea butter", "butyrospermum parkii butter"],
    "cocoa butter": ["cocoa butter", "theobroma cacao seed butter"],
    "beeswax": ["beeswax", "cera alba"],
    "castor oil": ["castor oil", "ricinus communis seed oil"],
    "jojoba oil": ["jojoba oil", "simmondsia chinensis seed oil"],
    "witch hazel": ["witch hazel", "hamamelis virginiana"],
    "rose water": ["rose water", "rosa damascena flower water"],
    "charcoal": ["charcoal", "charcoal powder"],
    "avobenzone": ["avobenzone", "butyl methoxydibenzoylmethane"],
    "octinoxate": ["octinoxate", "ethylhexyl methoxycinnamate"],
    "octisalate": ["octisalate", "ethylhexyl salicylate"],
}

FEATURE_COLUMNS = ACTIVE_INGREDIENTS + list(INGREDIENT_GROUPS.keys())

# Headline actives are the ones a product is marketed on ("Niacinamide 10%
# Serum"). Expensive products often add several extra actives, so a cheap
# dupe that only shares the headline one would otherwise score too low.
HEADLINE_WEIGHT = 0.7
HEADLINE_KEYWORDS = {
    "salicylic acid": ["salicylic", "bha"],
    "glycolic acid": ["glycolic"],
    "lactic acid": ["lactic"],
    "mandelic acid": ["mandelic"],
    "azelaic acid": ["azelaic"],
    "tranexamic acid": ["tranexamic"],
    "alpha arbutin": ["arbutin"],
    "kojic acid": ["kojic"],
    "zinc oxide": ["zinc oxide"],
    "shea butter": ["shea"],
    "centella": ["centella", "cica"],
    "hyaluronic acid": ["hyaluronic"],
    "vitamin c": ["vitamin c", "vitamin-c", "ascorbic"],
    "retinoids": ["retinol", "retinoid", "retinal"],
    "peptides": ["peptide"],
    "ceramides": ["ceramide"],
}


def parse_ingredients(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            result = parser(value)
            return result if isinstance(result, list) else []
        except (ValueError, SyntaxError):
            continue
    return []


def load_products(path):
    df = pd.read_csv(path)
    df["ingredients"] = df["ingredients"].apply(parse_ingredients)
    df["category"] = df["category"].str.strip().str.lower()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    df = df[
        (df["price"] > 0)
        & (df["ingredients"].apply(len) > 0)
        & (~df["category"].isin(EXCLUDED_CATEGORIES))
    ]
    flagged = df["product_name"].fillna("").str.contains(
        BAD_NAME_PATTERNS, case=False, regex=True
    )
    return df.loc[~flagged].reset_index(drop=True)


def active_flags(ingredients):
    """One True/False flag per active ingredient / ingredient group."""
    flags = [name in ingredients for name in ACTIVE_INGREDIENTS]
    for patterns in INGREDIENT_GROUPS.values():
        flags.append(any(
            pattern in ingredient
            for ingredient in ingredients
            for pattern in patterns
        ))
    return flags


def headline_flags(product_name):
    name = str(product_name).lower()
    return [
        any(keyword in name for keyword in HEADLINE_KEYWORDS.get(feature, [feature]))
        for feature in FEATURE_COLUMNS
    ]


def _tfidf(ingredient_lists):
    # min_df=2 ignores ingredients that appear in only one product
    # (mostly typos and garbled text), which would otherwise dilute every score
    return TfidfVectorizer(
        analyzer=lambda ingredients: ingredients,
        lowercase=False,
        min_df=2,
    ).fit_transform(ingredient_lists)


class DupeEngine:
    def __init__(self, products):
        self.products = products.reset_index(drop=True)
        ingredients = self.products["ingredients"]

        self.tfidf_all = _tfidf(ingredients)
        self.tfidf_top = _tfidf(ingredients.apply(lambda l: l[:TOP_N_INGREDIENTS]))
        self.active_matrix = np.array(ingredients.apply(active_flags).tolist())
        # Only counts as a headline active if the product actually contains it
        self.headline_matrix = self.active_matrix & np.array(
            self.products["product_name"].apply(headline_flags).tolist()
        )
        self.comparison_group = (
            self.products["category"].map(COMPARISON_GROUPS)
            .fillna(self.products["category"])
        )

    def actives(self, product_id):
        return [FEATURE_COLUMNS[i] for i in np.flatnonzero(self.active_matrix[product_id])]

    def headline_actives(self, product_id):
        return [FEATURE_COLUMNS[i] for i in np.flatnonzero(self.headline_matrix[product_id])]

    def shared_actives(self, product_id, other_id):
        both = self.active_matrix[product_id] & self.active_matrix[other_id]
        return [FEATURE_COLUMNS[i] for i in np.flatnonzero(both)]

    def score(self, product_id, candidate_ids, active_weight=ACTIVE_WEIGHT):
        """Returns match score, active match, formula similarity, and whether
        each candidate passes the minimum bar to count as a dupe."""
        formula = 0.5 * cosine_similarity(
            self.tfidf_top[product_id], self.tfidf_top[candidate_ids]
        ).ravel() + 0.5 * cosine_similarity(
            self.tfidf_all[product_id], self.tfidf_all[candidate_ids]
        ).ravel()
        formula_match = np.minimum(formula / FORMULA_SCALE, 1)

        original_actives = self.active_matrix[product_id]
        n_actives = original_actives.sum()
        if n_actives == 0:
            active = np.full(len(candidate_ids), np.nan)
            return formula_match, active, formula, formula >= MIN_FORMULA_NO_ACTIVES

        candidate_actives = self.active_matrix[candidate_ids]
        active = (candidate_actives & original_actives).sum(axis=1) / n_actives

        headline = self.headline_matrix[product_id]
        if headline.any():
            headline_match = (candidate_actives & headline).sum(axis=1) / headline.sum()
            active = HEADLINE_WEIGHT * headline_match + (1 - HEADLINE_WEIGHT) * active

        score = active_weight * active + (1 - active_weight) * formula_match
        return score, active, formula, active >= MIN_ACTIVE_MATCH

    def cheaper_candidates(self, product_id, min_savings=MIN_SAVINGS):
        df = self.products
        original = df.loc[product_id]
        return df[
            (self.comparison_group == self.comparison_group[product_id])
            & (df["price"] <= original["price"] * (1 - min_savings / 100))
            & (df.index != product_id)
        ].copy()

    def find_dupes(
        self,
        product_id,
        min_savings=MIN_SAVINGS,
        active_weight=ACTIVE_WEIGHT,
        include_fallback=True,
    ):
        """Cheaper products ranked by match, each labeled with a tier.

        Closest options are only returned when there are no close dupes or
        similar alternatives, so every product gets at least some results.
        """
        original = self.products.loc[product_id]
        candidates = self.cheaper_candidates(product_id, min_savings)
        if candidates.empty:
            return candidates.reindex(columns=[
                *candidates.columns, "match_score", "active_match",
                "formula_similarity", "savings_usd", "savings_pct", "tier",
            ])

        ids = candidates.index.to_numpy()
        score, active, formula, passes = self.score(product_id, ids, active_weight)
        candidates["match_score"] = score
        candidates["active_match"] = active
        candidates["formula_similarity"] = formula
        candidates["savings_usd"] = original["price"] - candidates["price"]
        candidates["savings_pct"] = candidates["savings_usd"] / original["price"] * 100

        same_product = (
            (candidates["brand_name"] == original["brand_name"])
            & (candidates["formula_similarity"] >= SAME_BRAND_MAX_FORMULA)
        )
        candidates = candidates[~same_product]
        passes = passes[~same_product.to_numpy()]

        candidates["tier"] = None
        candidates.loc[passes & (candidates["match_score"] >= SIMILAR_SCORE), "tier"] = TIERS[1]
        candidates.loc[passes & (candidates["match_score"] >= CLOSE_SCORE), "tier"] = TIERS[0]

        matches = candidates[candidates["tier"].notna()]
        if matches.empty and include_fallback:
            matches = (
                candidates[candidates["match_score"] > 0]
                .nlargest(FALLBACK_COUNT, "match_score")
                .assign(tier=TIERS[2])
            )

        return matches.sort_values(
            ["tier", "match_score", "savings_pct"],
            key=lambda col: col.map(TIERS.index) if col.name == "tier" else col,
            ascending=[True, False, False],
        )
