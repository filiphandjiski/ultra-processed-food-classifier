# Can the Package Tell? Predicting Ultra-Processed Foods from Nutrition Labels and Health Claims

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?logo=googlecolab&logoColor=white)

A supervised machine learning project that predicts whether a U.S. grocery product is **ultra-processed** using only the information printed on its package: the **Nutrition Facts panel** and **front-of-package claims**.

> **Final model:** Random Forest Classifier · **Test ROC AUC: 0.922** · **98% of ultra-processed products identified** at a cost-tuned cutoff

---

## Table of Contents
- [Business Problem](#business-problem)
- [Key Results](#key-results)
- [Data](#data)
- [Approach](#approach)
- [Model Comparison](#model-comparison)
- [What the Model Learned](#what-the-model-learned)
- [Business Implications](#business-implications)
- [Limitations](#limitations)
- [Skills Demonstrated](#skills-demonstrated)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Team](#team)

---

## Business Problem

Ultra-processed foods (NOVA group 4) make up a large share of the U.S. diet, yet most shoppers cannot tell which products are ultra-processed. The NOVA classification is assigned from a product's **ingredient list**, but about **604,000 U.S. products (60%)** in the Open Food Facts database have no NOVA group because that list is missing.

**Question:** Can the Nutrition Facts and front-of-package claims alone tell us whether a U.S. grocery product is ultra-processed?

If they can, a model can give consumers, apps and retailers a processing signal for products that have none today.

---

## Key Results

| Metric (held-out test set, 74,534 products) | Value |
|:--|:--:|
| ROC AUC | **0.922** |
| Accuracy (cutoff 0.5) | 86.4% |
| Balanced accuracy (cutoff 0.5) | 0.807 |
| Recall of ultra-processed products (cost-tuned cutoff 0.34) | **98.3%** |
| Average error cost vs. "always predict UPF" baseline | **0.181 vs. 0.299 (about 40% lower)** |
| ROC AUC drop on brands never seen in training | below 0.01 |

**Headline findings**
- **70%** of labelled U.S. products are ultra-processed.
- **82%** of products labelled *"No artificial flavors"* are ultra-processed: some health claims mislead consumers.
- The **Nutrition Facts panel carries most of the signal**; front-of-package claims add only a small gain.

![UPF rate by claim](images/upf_rate_by_claim.png)

---

## Data

- **Source:** [Open Food Facts](https://world.openfoodfacts.org/), a free, open, crowd-sourced food product database (ODbL license).
- **Scope:** U.S. products with a NOVA group, after cleaning: **372,669 products**.
- **Target:** `1` = ultra-processed (NOVA 4), `0` = NOVA 1–3. Class balance: 70% / 30%.
- **Features (18):** 8 nutrients per 100 g (energy, fat, saturated fat, carbohydrates, sugars, fiber, protein, sodium), 9 claim flags (Organic, Gluten-free, Non-GMO, Vegan, Vegetarian, Kosher, No artificial flavors, No preservatives, No added sugar) and an "any claim" indicator.

> The raw dataset is several GB and is not included in this repository. Download it from Open Food Facts.

---

## Approach

**1. Data loading and cleaning**
- Read the multi-GB raw file in chunks with pandas, keeping U.S. products and 17 relevant columns.
- Removed duplicates, set physically impossible values to missing (e.g., more than 100 g of a nutrient per 100 g, sugars above total carbohydrates), converted sodium to mg, and dropped products with no nutrition data.

**2. Feature engineering**
- Turned the free-text claims field into 0/1 claim flags with keyword matching, grouping synonyms (e.g., "Organic" and "USDA Organic").
- **Excluded the ingredient list** to prevent data leakage, since NOVA is computed from it.
- Tested the product category separately: it adds +0.016 ROC AUC but may leak how NOVA is assigned, so it is left out of the final model.

**3. Modeling framework**
- Stratified train/test split; all preprocessing (imputation, log transforms, scaling) inside **scikit-learn pipelines** to avoid leakage.
- **Stratified 5-fold cross-validation**, plus a **grouped split by brand** (`GroupKFold`) to check that the model generalizes to unseen brands.
- Models judged by **ROC AUC** and **balanced accuracy**, because accuracy and F1 are misleading when 70% of products are UPF.

**4. From decision trees to a random forest**
- Grew decision trees and applied **cost-complexity pruning**, tuning `ccp_alpha` by cross-validation to balance bias and variance. The unpruned tree scored 1.00 on training but 0.80 on validation; pruning raised validation ROC AUC to 0.86 with about 9,400 nodes instead of 78,600.
- Combined many trees into a **random forest**, tuned with grid, random and halving search, and selected it as the final model by cross-validated ROC AUC.

**5. Cost-sensitive decision threshold**
- Missing an ultra-processed product was treated as 3× as costly as a false alarm.
- Tuned the cutoff with `TunedThresholdClassifierCV` instead of class weights, which worked against the cost structure. The cost-tuned cutoff of 0.34 catches 98.3% of UPF products.

---

## Model Comparison

ROC curves from 5-fold cross-validated predictions (50,000-product sample):

![ROC curves of all models](images/roc_curves_all_models.png)

Cross-validated ROC AUC of every model tested, from a majority-class baseline to ensembles:

![Model comparison by ROC AUC](images/model_comparison_roc_auc.png)

| Model | CV ROC AUC |
|:--|:--:|
| Majority-class baseline | 0.500 |
| Logistic regression (Ridge / Lasso) | 0.771 |
| Decision tree, cost-complexity pruned | 0.860 |
| Gradient boosting | 0.900 |
| **Random forest (final model)** | **0.918** |

---

## What the Model Learned

Permutation importance on the test set shows that **sugars, sodium and carbohydrates** carry most of the signal, while the claims contribute a small part.

![Permutation importance](images/permutation_importance.png)

---

## Business Implications

- **Databases and apps:** the model can estimate a processing level for the ~604,000 U.S. products with no NOVA group, giving consumers a signal where none exists today.
- **Retailers:** stores can screen product ranges for ultra-processed items and support healthier assortments and labelling.
- **Regulators and brands:** health claims do not reliably indicate less processing, which raises questions about how claims are used on packaging.

---

## Limitations

- At the cost-tuned cutoff, about **48.5% of non-UPF products are flagged** (false alarms), the price of catching 98% of UPF products.
- Open Food Facts is crowd-sourced, so some entries are incomplete or noisy.
- Products without a NOVA group may differ from the labelled ones (for example, more missing nutrients), so predictions for them are estimates and should be spot-checked.
- Predicted probabilities are not calibrated.

---

## Skills Demonstrated

**Languages and libraries:** Python, pandas, NumPy, scikit-learn, Matplotlib, Google Colab

**Machine learning:** supervised classification · feature engineering · scikit-learn pipelines and `ColumnTransformer` · data-leakage prevention · stratified and grouped (brand) cross-validation · decision trees with cost-complexity pruning · random forests and ensemble learning · bias–variance tradeoff · hyperparameter tuning (grid, random, halving and Bayesian search) · class imbalance handling · cost-sensitive threshold tuning · model interpretation (feature importance, permutation importance, partial dependence) · error analysis

**Data engineering:** chunked loading of a multi-GB file · data cleaning and validation rules · unit conversion · missing-data analysis

---

## Repository Structure

```
├── README.md
├── B1_07_Final_Notebook.ipynb    # full analysis: cleaning → EDA → modeling → evaluation
└── images/
    ├── upf_rate_by_claim.png
    ├── roc_curves_all_models.png
    ├── model_comparison_roc_auc.png
    └── permutation_importance.png
```

---

## How to Run

1. Download the U.S./world product export from [Open Food Facts](https://world.openfoodfacts.org/data).
2. Open the notebook in Google Colab or Jupyter.
3. Update the data path in the setup cell to point to your copy of the file.
4. Run all cells. The full notebook takes about 2–3 hours, mainly for hyperparameter tuning.

---

## Team

Built as the final project for **BA810 Supervised Machine Learning**, Boston University Questrom School of Business (Fall 2026).

- **Filip Handjiski**: data loading and cleaning, target construction, descriptive analysis
- **Muhammad Rafi**: feature engineering, data splits, preprocessing pipeline, first models
- **Alice Yen**: decision trees, random forest, tuning methods, model comparison
- **Sanjana Tanna**: experiments, cost-sensitive thresholds, final evaluation, interpretation
