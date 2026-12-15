# Can the Package Tell? Predicting Ultra-Processed Foods from Nutrition Labels and Health Claims

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)

A supervised machine learning project that predicts whether a U.S. grocery product is **ultra-processed (NOVA group 4)** using only what is printed on the package: the **Nutrition Facts panel** and **front-of-package claims**.

| Final model | Test ROC AUC | UPF products caught | Error cost vs. baseline | Products it can newly score |
|:--:|:--:|:--:|:--:|:--:|
| Random Forest | **0.922** (95% CI 0.920–0.924) | **98.3%** | **−39%** | **490,984** |

---

## Contents
[Business problem](#business-problem) · [Key results](#key-results) · [Data](#data) · [Approach](#approach) · [Model comparison](#model-comparison) · [What the model learned](#what-the-model-learned) · [Business impact](#business-impact) · [Limitations](#limitations) · [Skills](#skills-demonstrated) · [Repository](#repository-structure) · [Team](#team)

---

## Business Problem

Ultra-processed foods make up a large share of the U.S. diet, yet shoppers cannot see a product's processing level on the package. The NOVA classification is computed from the **ingredient list**, but **603,693 U.S. products (about 60%)** in the Open Food Facts database have no NOVA group because that list is missing.

**Question:** Can the Nutrition Facts and front-of-package claims alone tell us whether a U.S. grocery product is ultra-processed?

---

## Key Results

**Final test set** (74,534 products, used once):

| Metric | Cutoff 0.5 | Cost-tuned cutoff 0.34 |
|:--|:--:|:--:|
| ROC AUC | 0.922 | 0.922 |
| Accuracy | 86.4% | 84.3% |
| Recall (UPF caught) | 94.8% | **98.3%** |
| Precision | 87.0% | 82.6% |
| Average error cost (baseline 0.299) | 0.209 | **0.181** |

- Test ROC AUC (0.922) matches cross-validation (0.918), so model selection **did not overfit**.
- Average precision (area under the precision–recall curve): **0.961**.
- On **brands never seen in training**, ROC AUC dropped by at most **0.008**.

![Confusion matrices on the test set](confusion_matrices.png)

**Headline findings**
- **70%** of labelled U.S. products are ultra-processed.
- **82%** of products claiming *"No artificial flavors"* are ultra-processed, while "Organic" and "Non-GMO" products are less likely to be. Some claims mislead.
- **Sugars, sodium and carbohydrates** are the strongest signals; claims add only a small gain.

![UPF rate by front-of-package claim](upf_rate_by_claim.png)

---

## Data

| | |
|:--|:--|
| **Source** | [Open Food Facts](https://world.openfoodfacts.org/): open, crowd-sourced food product database (ODbL) |
| **Sample** | 372,669 U.S. products with a NOVA group, after cleaning (298,135 train / 74,534 test, stratified) |
| **Target** | 1 = ultra-processed (NOVA 4), 0 = NOVA 1–3 · class balance 70 / 30 |
| **Features (18)** | 8 nutrients per 100 g + 9 claim flags + an "any claim" indicator |

> The raw file is several GB and is not included here. Download it from Open Food Facts.

---

## Approach

**1. Data engineering**
- Loaded the multi-GB raw file in 200,000-row chunks, filtered to U.S. products and 17 relevant columns.
- Removed duplicates and set impossible values to missing (more than 100 g per 100 g, sugars above carbohydrates, saturated fat above total fat, energy above 900 kcal), converted sodium to mg, and dropped products with no nutrition data.

**2. Feature engineering and leakage control**
- Turned the free-text claims field into 0/1 flags with keyword matching, grouping synonyms (e.g., "Organic" / "USDA Organic"), plus a `has_any_label` indicator.
- **Excluded the ingredient list**, because NOVA is computed from it.
- Tested product category separately: +0.016 ROC AUC, but it is not printed on the package and may leak how NOVA is assigned, so it stays out of the final model.
- Compared feature groups: nutrients only 0.897 → + claims 0.900 → + missing-value flags 0.901 (dropped as no real gain).

**3. Validation framework**
- All preprocessing (median imputation, log transform, scaling) inside **scikit-learn pipelines**.
- **Stratified 5-fold cross-validation** plus a **brand-grouped split** (`GroupKFold`) to test generalization to unseen brands.
- Models judged by **ROC AUC** and **balanced accuracy**, since accuracy and F1 look good for any model that predicts "UPF" often.

**4. From pruned decision trees to a random forest**
- An unpruned decision tree scored 1.00 on training but 0.80 on validation: clear overfitting.
- **Cost-complexity pruning**, with `ccp_alpha` tuned by cross-validation, raised validation ROC AUC to **0.860** and cut the tree from ~78,600 to ~9,400 nodes.
- A **random forest** of bootstrapped trees then reduced variance further and reached **0.918** cross-validated ROC AUC. It was tuned with grid, random and halving search and selected as the final model.

![Bias–variance tradeoff when pruning the tree](pruning_bias_variance.png)

**5. Cost-sensitive decisions**
- Missing an ultra-processed product was treated as **3× as costly** as a false alarm.
- `class_weight='balanced'` made the cost worse (0.251 → 0.415) because it pushes predictions toward the minority class.
- Tuning the **decision threshold** on cross-validated predictions instead set the cutoff at **0.34**, cutting the forest's cost from 0.216 to 0.186 on training folds and to **0.181 on the test set**.

**6. Robustness checks**
- **Missing values:** median, iterative and native-NaN handling differed by at most 0.003 ROC AUC.
- **Confidence:** 95% bootstrap interval for test ROC AUC (200 resamples): 0.920–0.924.

---

## Model Comparison

Every model was evaluated on the same folds, from a majority-class baseline to ensembles.

![Cross-validated ROC AUC for every model](model_comparison_roc_auc.png)

![ROC curves of the main models](roc_curves_all_models.png)

Tree ensembles beat linear models by about **0.15 ROC AUC**, because the relationship between nutrients and processing is non-linear.

---

## What the Model Learned

- **Permutation importance:** sugars (0.083), sodium (0.079) and carbohydrates (0.078) drive predictions; all claims together contribute 0.015.
- **Partial dependence:** for fat and protein, the chance of UPF rises and then falls: oils, nuts and plain meat are rarely ultra-processed. A simple rule like "more fat = more processed" does not hold.
- **Error analysis:** errors concentrate in mixed categories such as salted snacks (32% error rate), groceries (30%) and plant-based beverages (28%). The correlation between a category's error rate and how evenly it is split between UPF and non-UPF products is **0.83**.

![Permutation importance](permutation_importance.png)

![Partial dependence of the main nutrients](partial_dependence.png)

---

## Business Impact

- **Open Food Facts and nutrition apps:** the model can score **490,984** U.S. products that have no NOVA group today, giving consumers a processing signal where none exists.
- **Retailers:** screen product ranges for ultra-processed items and support healthier assortments and labelling.
- **Regulators and brands:** health claims do not reliably indicate less processing, which raises questions about how claims are used on packaging.

---

## Limitations

- At the cost-tuned cutoff, **48.5% of non-UPF products are flagged** as false alarms, the price of catching 98% of UPF products.
- Unlabelled products differ from labelled ones (e.g., more missing nutrients, 84% with unknown category), so their scores are estimates and should be spot-checked.
- Open Food Facts is crowd-sourced, so some entries are incomplete or noisy; predicted probabilities are not calibrated.

---

## Skills Demonstrated

| Area | Skills |
|:--|:--|
| **Tools** | Python, pandas, NumPy, scikit-learn, Matplotlib, Google Colab |
| **Data engineering** | Chunked loading of a multi-GB file, validation rules for impossible values, unit conversion, missing-data analysis |
| **Modeling** | Feature engineering, pipelines and `ColumnTransformer`, leakage prevention, decision trees with cost-complexity pruning, random forests, bias–variance tradeoff |
| **Validation and tuning** | Stratified and grouped cross-validation, grid / random / halving / Bayesian search, bootstrap confidence intervals |
| **Decision making** | Class imbalance handling, cost matrix, threshold tuning (`TunedThresholdClassifierCV`) |
| **Interpretation** | Permutation importance, partial dependence, error analysis |

---

## Repository Structure

```
├── README.md
├── B1-07-Final_Notebook-2.ipynb   # full analysis: cleaning → EDA → modeling → evaluation
└── *.png                          # figures used in this README
```

**To run:** download the product export from [Open Food Facts](https://world.openfoodfacts.org/data), open the notebook in Google Colab, update the data path in the setup cell, and run all cells (about 2–3 hours, mainly hyperparameter tuning).

---

## Team

Final project for **BA810 Supervised Machine Learning**, Boston University Questrom School of Business (Fall 2026).

- **Filip Handjiski**: data loading and cleaning, target construction, descriptive analysis
- **Muhammad Rafi**: feature engineering, data splits, preprocessing pipeline, first models
- **Alice Yen**: decision trees, random forest, tuning methods, model comparison
- **Sanjana Tanna**: experiments, cost-sensitive thresholds, final evaluation, interpretation
