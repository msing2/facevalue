# Team Face Value: Skincare Dupe Finder

IDSC Data Dive Fall 2026.

## Project Overview

A luxury serum can cost $370 while a drugstore serum with most of the same ingredients costs $10. Shoppers have no easy way to tell which cheap products are real dupes, and most "dupe lists" online are based on opinion rather than what's in the bottle.

Face Value answers one question: **given a skincare product, which cheaper products are actually made of the same things?**

We built an ingredient-based recommender over 3,633 products from 284 brands. Pick a product, and it returns cheaper products in the same category that share its active ingredients and overall formula, each at least 25% cheaper. Results are sorted into confidence tiers and shown in a Streamlit app.

## Team Members
Huda Siraj (hudas2@illinois.edu)

Sinchana Goundalkar (sgoun6@illinois.edu)

Danghong Liu (danhong3@illinois.edu)

Manya Singh (msing84@illinois.edu)

Emily Chou (emilyc13@illinois.edu)

<!-- TODO: add full names -->

## Data Description

We combined three public datasets into one master file, `data/raw/skincare_master.csv` (4,382 products).

| Dataset | Products in final data | Description |
|---|---|---|
| Sephora (2023) | 1,798 | Names, brands, ingredient lists, USD prices, ratings, reviews, categories |
| Sephora Skincare (2018) | 940 | Older Sephora listings with the same fields |
| E-commerce Cosmetics (US-labelled) | 895 | US-labelled products; prices converted from INR to USD |

**Limitations:** some prices are historical or currency-converted, and formulas change over time. A small number of products have incomplete ingredient lists (1 to 4 items), which can produce overly confident matches.

## Data Cleaning and Preprocessing

All cleaning is in `notebooks/01_cleaning_and_eda.ipynb`. Major steps:

- **Removed products that aren't comparable:** high-tech tools, supplements (`wellness`), gift sets (their ingredient lists merge several products), and placeholder rows with no ingredients.
- **Merged categories:** combined spelling variants (`Moisturizers`, `moisturizer`) and similar types (`face wash`, `cleansers`) into 11 categories.
- **Unified brand names:** each brand uses one spelling, so `Fresh` and `fresh` are treated as the same brand.
- **Standardized ingredients:**
  - Parsed every list into clean, lowercase tokens.
  - Stripped bracket codes and "may contain" lists.
  - Kept the English name from `water\aqua\eau`.
  - Merged synonyms (`aqua` → `water`, `parfum` → `fragrance`).
  - Dropped marketing sentences.
  - Split on commas without breaking names like `1,2-hexanediol`, `caprylic/capric triglyceride` and `peg/ppg`.
- **Parsed sizes:** read product sizes, handling multipliers like `3 x 0.17 oz`, and computed a unit price.
- **Removed duplicate formulas:** minis and travel sizes are dropped when the full size exists, and same-brand listings with identical ingredients are collapsed into one. Identical formulas from *different* brands are kept, since those are exactly the dupes we want.
- **Adjusted ratings:** `0` ratings became missing values. We also added a Bayesian-adjusted rating (`rating_adj`) so a 5.0 with 3 reviews doesn't outrank a 4.7 with 3,000.

`notebooks/02_dupe_model.ipynb` then drops leftover kits, wipes and minis, and moves misfiled toners out of cleansers.

| Step | Reads | Writes | Rows |
|---|---|---|---|
| 1. Cleaning (`01_cleaning_and_eda.ipynb`) | `raw/skincare_master.csv` | `processed/01_skincare_cleaned.csv` | 4,382 → 3,668 |
| 2. Model prep (`02_dupe_model.ipynb`) | `processed/01_skincare_cleaned.csv` | `processed/02_skincare_model_ready.csv` | 3,668 → 3,633 |

## Key Variables

`data/processed/02_skincare_model_ready.csv` has 17 columns and 3,633 rows, one per product. Ingredient lists are stored as JSON.

| Variable | Description |
|---|---|
| `product_name`, `brand_name` | Product and brand |
| `category` | One of 11: moisturizer, cleanser, treatments, face mask, eye cream, serum, sunscreen, toner, lip balm, self tanners, spray |
| `ingredients` | Cleaned ingredient list, in label order (highest concentration first) |
| `price` | Price in USD (median $39, range $1.61 to $425) |
| `rating`, `reviews` | Customer rating out of 5 and review count |
| `rating_adj` | Rating adjusted for review count |
| `unit_price` | Price per mL, g or count |

## Methodology

### Exploratory Data Analysis

EDA is in the second half of notebook 01. Charts are saved to `figures/eda/`.

- **Price:** heavily right-skewed. The middle 50% of products cost $25 to $62, with a long tail up to $425.
- **Ratings:** bunched together. 75% of products are rated above 4/5, so raw rating separates products poorly. That's why we use `rating_adj`.
- **Categories:** moisturizers (887), cleansers (644) and treatments (614) dominate; spray (19) and self tanners (47) have small pools to match against.
- **Ingredients:** a handful of ingredients (water, glycerin, phenoxyethanol and similar) appear in most products. Sharing them says nothing about whether two products are alike, which shaped the model below.

### The Dupe Model

The model is in `app/dupe_model.py`. The app uses it, and notebook 02 imports the same file.

**1. Candidates.** For the chosen product, consider only products in the same category that are at least 25% cheaper. Serum and treatments are compared as one group, since the sources label the same products both ways. Same-brand products with a near-identical formula are skipped, because they're the same product listed twice.

**2. Active match: does it do the same thing?** We track 45 active ingredients and 18 ingredient families (for example, any form of vitamin C, hyaluronic acid, retinoids, peptides or ceramides). Active match is the share of the original product's actives that the candidate also contains. If the product name advertises an active (for example, "Niacinamide Serum"), matching that headline active counts for 70% of the active match. A candidate must have at least half of the original's actives to qualify.

**3. Formula similarity: is it made of the same things?** We use TF-IDF cosine similarity on the ingredient lists, which down-weights ubiquitous ingredients and rewards rare shared ones. It's computed on the full list and on the first 12 ingredients (the base of the product), and the two are averaged. Cross-brand similarity rarely exceeds 0.5, so formula similarity is rescaled so that 0.5 or higher counts as a full match.

**4. Score and tiers.**

```
match score = 0.6 × active match + 0.4 × formula similarity (rescaled)
```

| Tier | Rule |
|---|---|
| Close dupe | match score ≥ 0.65 |
| Similar alternative | match score ≥ 0.45 |
| Closest option | Neither of the above exists; show the 3 best cheaper products, clearly labelled |

Products with none of the tracked actives (for example, plain moisturizers) are matched on formula similarity alone.

### Evaluation

We ran every product through the model.

| Metric | v1 (first model) | v2 (final) |
|---|---|---|
| Products with at least one real dupe (Close or Similar) | 31.4% | 76.3% |
| Products with 3+ real dupes | 12.3% | 57.9% |
| Median dupes per product | 0 | 4 |

- **v1** was plain TF-IDF plus active flags, weighted 20/80, with a single 0.70 cutoff.
- **Known dupes:** we listed 6 widely cited dupes (for example, Drunk Elephant B-Hydra → The Ordinary Hyaluronic Acid 2% + B5). v2 finds all 6.
- **Savings:** the best real dupe for each product is on average **48% cheaper** (about $30 saved). For products with a Close dupe, it's 49% (about $34).
- **No results:** 2.6% of products get none at all. These are mostly products that are already the cheapest in their category.

## Key Findings

- **Real dupes are common:** 76% of products have at least one cheaper real dupe, and 43% have a Close dupe.
- **Biggest saving with a strong match:** Dr. Barbara Sturm Super Anti-Aging Serum ($370) → The INKEY List Hyaluronic Acid Hydrating Serum ($9.99). They share the hyaluronic acid active and 7 of 12 ingredients. Match score 0.88, $360 saved (97%).
- **Best balance of accuracy and savings:** Dr. Lara Devgan Vitamin C+B+E Ferulic Serum ($145) → Paula's Choice C15 Vitamin C Super Booster ($55). Same vitamin C, ferulic acid and hyaluronic acid actives; match score 0.97, $90 saved (62%).
- **Most accurate:** Exuviance AGE REVERSE Rebuild-5 cream ($82) → Neutrogena Rapid Firming Peptide Contour Lift ($43). 45 of 48 ingredients shared.
- **Sister brands:** many of the closest matches are probably brands owned by the same parent company (for example, SK-II and Olay, or La Mer and Clinique). Part of what you pay for is the label, not the formula.

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/UIUC-DSC/team-face-value.git
cd team-face-value
```

**2. Install packages**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**3. Run the app**

```bash
streamlit run app/app.py
```

**4. Reproduce the pipeline (optional).** The processed CSVs are already included. To rebuild them, run from `notebooks/`, in order:

1. `01_cleaning_and_eda.ipynb`
2. `02_dupe_model.ipynb`

## Project Structure

```
team-face-value/
├── data/
│   ├── raw/skincare_master.csv               # combined raw data (4,382 products)
│   └── processed/
│       ├── 01_skincare_cleaned.csv           # output of notebook 01 (3,668)
│       └── 02_skincare_model_ready.csv       # output of notebook 02 (3,633), used by the app
├── notebooks/
│   ├── 01_cleaning_and_eda.ipynb             # cleaning and EDA
│   └── 02_dupe_model.ipynb                   # model prep, model development, evaluation
├── figures/eda/                              # EDA charts
├── app/
│   ├── app.py                                # Streamlit app
│   ├── dupe_model.py                         # dupe model (shared by app and notebook 02)
│   └── design.json                           # app design spec (colors, type)
├── .streamlit/config.toml                    # app theme
├── requirements.txt
└── README.md
```

## Future Work

- **Fix data artifacts:** repair garbled brand names (which let duplicate listings slip through) and flag products with incomplete ingredient lists.
- **Use concentrations:** weight actives by how much is in the product (for example, 2% vs 10% niacinamide), not just whether it's present.
- **Add texture and skin type:** compare product form (gel vs cream) and skin-type suitability so dupes also feel the same.
- **Check prices:** compare against current retail prices instead of historical and converted ones.
- **Validate with users:** collect feedback on whether recommended dupes really perform alike.

## Acknowledgements

- **Data:** Sephora product datasets (2018 and 2023) and an E-commerce cosmetics dataset (US-labelled products).
- **Tools:** pandas, NumPy, scikit-learn, Matplotlib, seaborn, Streamlit.
