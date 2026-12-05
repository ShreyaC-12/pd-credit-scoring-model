"""
Probability of Default (PD) model - logistic regression scorecard
Data: Kaggle "Credit Risk Dataset" (laotse), ~32,500 borrowers, 1 = default

Pipeline:
 1. Clean data (impossible ages / employment lengths, missing values)
 2. Drop leakage columns (loan_grade, loan_int_rate are the lender's own risk grading)
 3. Bin each feature and compute Weight of Evidence (WoE) and Information Value (IV)
 4. Logistic regression on WoE-transformed features
 5. Validate on a hold-out test set: AUC, Gini, KS
 6. Scale to a credit score (600 points = 50:1 good:bad odds, 20 points to double the odds)
"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve

TARGET = "loan_status"
NUMERIC = ["person_age", "person_income", "person_emp_length", "loan_amnt",
           "loan_percent_income", "cb_person_cred_hist_length"]
CATEGORICAL = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]


def load_and_clean(path="data/credit_risk_dataset.csv"):
    df = pd.read_csv(path)
    df = df[(df.person_age <= 100) & ((df.person_emp_length <= 60) | df.person_emp_length.isna())]
    df["person_emp_length"] = df.person_emp_length.fillna(df.person_emp_length.median())
    return df.drop(columns=["loan_grade", "loan_int_rate"]).reset_index(drop=True)


def make_bins(train):
    """Quantile bins for numeric features; categories as they are."""
    edges = {}
    for col in NUMERIC:
        q = np.unique(np.quantile(train[col], np.linspace(0, 1, 6)))
        q[0], q[-1] = -np.inf, np.inf
        edges[col] = q
    return edges


def apply_bins(df, edges):
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        out[col] = pd.cut(df[col], edges[col], include_lowest=True).astype(str)
    for col in CATEGORICAL:
        out[col] = df[col].astype(str)
    return out


def woe_iv(binned, y):
    """WoE = ln(%good / %bad) per bin; IV = sum((%good - %bad) * WoE)."""
    tables, iv = {}, {}
    for col in binned.columns:
        t = pd.crosstab(binned[col], y)
        good = (t[0] + 0.5) / (t[0].sum() + 0.5)
        bad = (t[1] + 0.5) / (t[1].sum() + 0.5)
        woe = np.log(good / bad)
        tables[col] = woe.to_dict()
        iv[col] = float(((good - bad) * woe).sum())
    return tables, iv


def to_woe(binned, tables):
    return pd.DataFrame({c: binned[c].map(tables[c]).fillna(0.0) for c in binned.columns})


def ks_stat(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def score_from_pd(pd_, base=600, base_odds=50, pdo=20):
    factor = pdo / np.log(2)
    offset = base - factor * np.log(base_odds)
    odds_good = (1 - pd_) / pd_
    return offset + factor * np.log(odds_good)


def main():
    df = load_and_clean()
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

    edges = make_bins(X_tr)
    b_tr, b_te = apply_bins(X_tr, edges), apply_bins(X_te, edges)
    tables, iv = woe_iv(b_tr, y_tr)

    keep = [c for c, v in iv.items() if v >= 0.02]        # drop useless predictors (IV < 0.02)
    W_tr, W_te = to_woe(b_tr, tables)[keep], to_woe(b_te, tables)[keep]

    model = LogisticRegression(max_iter=1000).fit(W_tr, y_tr)
    p_tr, p_te = model.predict_proba(W_tr)[:, 1], model.predict_proba(W_te)[:, 1]

    results = {
        "rows_after_cleaning": int(len(df)),
        "default_rate": round(float(y.mean()), 4),
        "features_used": keep,
        "IV": {k: round(v, 3) for k, v in sorted(iv.items(), key=lambda x: -x[1])},
        "train_AUC": round(roc_auc_score(y_tr, p_tr), 4),
        "test_AUC": round(roc_auc_score(y_te, p_te), 4),
        "test_Gini": round(2 * roc_auc_score(y_te, p_te) - 1, 4),
        "test_KS": round(ks_stat(y_te, p_te), 4),
        "coefficients": {c: round(float(b), 3) for c, b in zip(keep, model.coef_[0])},
    }
    scores = score_from_pd(p_te)
    band = pd.qcut(scores, 5, labels=["Very high risk", "High", "Medium", "Low", "Very low risk"])
    results["observed_default_rate_by_score_band"] = (
        pd.Series(y_te.values).groupby(np.asarray(band), sort=False).mean().round(3).to_dict())

    with open("outputs/results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

    # Charts
    fpr, tpr, _ = roc_curve(y_te, p_te)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot(fpr, tpr, label=f"Model (AUC = {results['test_AUC']:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Random")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve - test set"); ax.legend(); fig.tight_layout()
    fig.savefig("outputs/roc_curve.png", dpi=150)

    ivs = pd.Series(results["IV"]).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(ivs.index, ivs.values, color="#4C72B0")
    ax.axvline(0.02, color="grey", ls="--"); ax.set_xlabel("Information Value")
    ax.set_title("Predictive power of each feature (IV)"); fig.tight_layout()
    fig.savefig("outputs/information_value.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(scores[y_te.values == 0], bins=40, alpha=0.6, label="Repaid")
    ax.hist(scores[y_te.values == 1], bins=40, alpha=0.6, label="Defaulted")
    ax.set_xlabel("Credit score"); ax.set_ylabel("Borrowers")
    ax.set_title("Score distribution - defaulters score lower"); ax.legend(); fig.tight_layout()
    fig.savefig("outputs/score_distribution.png", dpi=150)


if __name__ == "__main__":
    main()
