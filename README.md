# Probability of Default (PD) Model – Credit Scorecard

A Python credit risk model that estimates each borrower's **probability of default (PD)** and turns it into a credit score, the way banks build application scorecards.

## Data

Kaggle **Credit Risk Dataset** (by laotse): 32,581 personal-loan borrowers with income, employment length, home ownership, loan amount and purpose, past default flag and credit history length. Target: `loan_status` (1 = defaulted). The default rate is about 21.8%.

Download `credit_risk_dataset.csv` from Kaggle and place it in `data/`. The data file isn't included in this repository.

## Method

1. **Cleaning:** removed 7 records with impossible values (age over 100, employment over 60 years) and filled missing employment length with the median.
2. **No data leakage:** dropped `loan_grade` and `loan_int_rate`, because they are the lender's own risk grading. Using them would let the model copy the lender's answer instead of learning from the borrower.
3. **Weight of Evidence (WoE) binning:** each variable is split into bins, and each bin gets a WoE value = ln(% of good borrowers / % of bad borrowers).
4. **Information Value (IV):** measures each variable's predictive power. Variables with IV below 0.02 are dropped (age and credit history length).
5. **Logistic regression** on the WoE values, trained on 70% of borrowers and tested on the other 30%.
6. **Validation** on the hold-out test set: AUC, Gini and KS.
7. **Scorecard scaling:** PD is converted to a score where 600 points = 50:1 good-to-bad odds and every 20 points doubles the odds.

## Results (test set)

| Metric | Value | Meaning |
|---|---|---|
| AUC | **0.810** | 81% chance the model ranks a random defaulter as riskier than a random good borrower |
| Gini | **0.620** | 2 × AUC − 1, the usual scorecard benchmark |
| KS | **0.467** | Maximum separation between good and bad borrowers |
| Train AUC | 0.815 | Close to test AUC, so the model isn't overfitting |

**Most predictive variables (IV):** loan as % of income (0.71), income (0.48), home ownership (0.39), past default on file (0.17).

**Observed default rate by score band:**

| Score band | Default rate |
|---|---|
| Very low risk | 3.6% |
| Low | 9.7% |
| Medium | 13.8% |
| High | 23.0% |
| Very high risk | 58.9% |

The default rate rises steadily as the score falls, so the scorecard ranks risk correctly.

![ROC curve](outputs/roc_curve.png)
![Information value](outputs/information_value.png)
![Score distribution](outputs/score_distribution.png)

## How to run

```bash
pip install -r requirements.txt
python pd_model.py
```

Results are saved to `outputs/results.json` along with the charts.

## Next steps

- Add Loss Given Default (LGD) and Exposure at Default (EAD) to estimate Expected Loss = PD × LGD × EAD and an ECL-style provision
- Calibrate PD to a long-run average default rate
- Feed the PDs into my [Monte Carlo Credit VaR model](https://github.com/ShreyaC-12/credit-var-monte-carlo)

## How I built this

I built this project with an AI assistant (Claude) as a coding partner, applying credit risk concepts from my FRM studies (PD, scorecards, model validation).

*Shreya Chaurasia · FRM Part I & II passed · CFA Level I candidate*
