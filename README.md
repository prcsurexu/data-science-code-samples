# Data Science Code Samples

Two short projects in Python and R. The code is also in `Code_Supplement.pdf`, which shows the code and its output.

## 1. NSR model of S&P 500 regime dynamics (Python)

A three-state compartmental model (Normal → Stress → Recovery), adapted from the SIR model in epidemiology. A market-stress index drives the transitions.

**Pipeline**
1. Read daily closes for the S&P 500, gold, USD/JPY and the 10-year Treasury yield from `market_data.csv`. The first run downloads the data from Yahoo Finance and caches it.
2. Build a composite StressIndex: the equal-weighted average of four 20-day rolling z-scores (gold return, JPY return, absolute change in yield, S&P 500 realized volatility).
3. Label a day as a stress day if the next 5 days show a cumulative drop of more than 5%, or volatility above 2× the 1-year level.
4. Estimate the stress-transmission parameters (α₀, α₁) with a logit-linear fit: OLS of logit(p̂) on the mean StressIndex over 10 quantile bins.
5. Simulate the model with Euler steps and check that N + S + R = 1 at every step.

**Result on data from 2005-01-03 to 2026-03-31 (5,302 trading days)**
- α₀ = −2.794, α₁ = 0.657 (SE 0.142), R² = 0.728 for the binned fit.
- The average model-implied stress share across six historical crisis windows is 0.114, against 0.085 for the full sample.

![NSR figure](nsr_figure.png)

**Run it**
```
pip install numpy pandas scipy matplotlib yfinance
python nsr_portfolio.py
```
`yfinance` is only needed if `market_data.csv` is missing.

## 2. Naive Bayes for failure category and warranty cost (R)

Code from the Airedale Challenge, a team data challenge (my part: the naive Bayes models). It predicts the failure category (Controls / Leak / Wiring) of a product unit and its warranty cost.

- Naive Bayes classifiers with Laplace smoothing, using two feature sets.
- Own functions for one-vs-rest AUC (from ranks), log loss, Brier score, and 90% prediction intervals for cost. An interval is built from the quantiles of the mixture Σₖ P(k | x) · Fₖ(cost), where Fₖ is the empirical cost distribution of category k.
- Evaluation on a held-out 20% test set, against a baseline that uses the training class shares.

**Test-set results (best model, NB2)**

| | Baseline | NB2 |
|---|---|---|
| Log loss | 0.861 | 0.487 |
| Macro AUC | 0.500 | 0.870 |
| 90% interval coverage | 0.903 | 0.900 |
| Mean interval width | 8463 | 5243 |

The interval width falls by about 38% at the same coverage.

**Data:** the challenge data is not included here because of the competition rules. The script expects a data frame with a `Set` column (`train` or `test`), `Failure_Category`, `Warranty_Cost`, `Product_Family`, `Facility`, `Fac_Sup`, `Coil_Supplier` and `Controls_Revision`. The train/test split was prepared by a teammate's script, which is not included.

## Files

| File | Description |
|---|---|
| `nsr_portfolio.py` | NSR model (Python) |
| `market_data.csv` | Daily market data used by the NSR script |
| `nsr_figure.png` | Output figure of the NSR script |
| `airedale_portfolio.R` | Naive Bayes code (R) |
| `Code_Supplement.pdf` | Two-page PDF with the code and its output |
