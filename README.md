# Data Science Code Samples

Two Python projects with code, output and figures. `Jiashuo Xu-Code Supplement.pdf` is a two-page print of project 1, with its code and output.

## 1. Monthly price forecasting: do external stock-market signals help? (Python)

From an internship project. The goal was to forecast the monthly price of a memory-chip product and to test whether lagged returns of related stocks (NVDA, AMZN, GOOGL) improve the forecast. The price series is de-identified and is not included in this repository.

**Pipeline** (`memory_price_forecast.py`)
1. Read quote-level price rows from a csv and build a monthly mean price. Read daily stock files and turn them into monthly returns.
2. Build features: lagged price, a lagged log price change (AR-type), a 6-month moving average of the log change, the position of the price in its 12-month range, and stock returns lagged by k months.
3. `lag_scan`: correlate the price change with each stock's return k = 0..12 months earlier, and pick the lag with the largest absolute correlation.
4. `rolling_eval`: expanding-window evaluation on 45 monthly observations, with six 3-month test windows (s1-s4 flat market, s5 turning point, s6 surge). Metric: MAPE.
5. `forecast_next`: recursive 3-month forecast, where each predicted price feeds the next month's features.

![Price vs GOOGL, lag correlations, and forecast](report_figure.png)

*Top left: price (blue) and GOOGL monthly mean close (orange). Top right: correlation of the price change with each stock's return k months earlier; the gray band is +/-2/sqrt(n). Bottom: actual price, out-of-sample predictions in the six test windows, and the 3-month forecast of the random forest without and with external features.*

**Selected lags** (strongest absolute correlation): NVDA 3 months (+0.228), AMZN 9 months (+0.268), GOOGL 9 months (+0.315).

**Rolling-window MAPE (%)**

| Model | Flat windows (s1-s4) | Turning point (s5) | Mean of six windows |
|---|---|---|---|
| Random forest, raw price level | 4.47 | 38.43 | 13.09 |
| No-change (last month's price) | 3.67 | 34.97 | 11.10 |
| OLS, log change, internal features | 10.98 | 36.86 | 16.24 |
| Random forest, log change, internal features | 4.19 | 34.88 | 12.44 |
| OLS, log change, + external features | 13.97 | 35.89 | 17.45 |
| Random forest, log change, + external features | 4.23 | 34.50 | 11.13 |

**What the results show**
- Modeling the log price change instead of the price level lowers the mean MAPE only a little (13.09 to 12.44).
- Adding the three stock-return features brings the random forest to 11.13, about the same as the no-change forecast (11.10). The gain over the internal-only forest comes mainly from windows 2 and 6; the flat windows are unchanged (4.19 to 4.23).
- OLS does worse: with 18-40 training months and up to 7 features, the linear fit is unstable.
- All models miss the turning point (MAPE of about 35%).
- With 45 months and six 3-month windows, differences of about one MAPE point are within noise. The lags were chosen on the full sample by taking the maximum over 13 lags and 3 stocks, and the selected correlations (0.23 to 0.32) only just exceed the +/-0.27 noise band, so they are hypotheses, not confirmed effects.

**Data**
- The de-identified monthly price series is not included. The script expects `ddr4_1g_prices.csv` with columns `year`, `month`, `price` (one row per price quote).
- External series: daily files from the public Kaggle "Huge Stock Market Dataset" (`data/nvda.us.txt`, `data/amzn.us.txt`, `data/googl.us.txt`).

**Run it**
```
pip install numpy pandas matplotlib scikit-learn
python memory_price_forecast.py
```

## 2. NSR model of S&P 500 regime dynamics (Python)

A three-state compartmental model (Normal -> Stress -> Recovery), adapted from the SIR model in epidemiology. A market-stress index drives the transitions.

**Pipeline** (`nsr_portfolio.py`)
1. Read daily closes for the S&P 500, gold, USD/JPY and the 10-year Treasury yield from `market_data.csv`. The first run downloads the data from Yahoo Finance and caches it.
2. Build a composite StressIndex: the equal-weighted average of four 20-day rolling z-scores (gold return, JPY return, absolute change in yield, S&P 500 realized volatility).
3. Label a day as a stress day if the next 5 days show a cumulative drop of more than 5%, or volatility above 2x the 1-year level.
4. Estimate the stress-transmission parameters (alpha_0, alpha_1) with a logit-linear fit: OLS of logit(p-hat) on the mean StressIndex over 10 quantile bins.
5. Simulate the model with Euler steps and check that N + S + R = 1 at every step.

![NSR figure](nsr_figure.png)

**Result on data from 2005-01-03 to 2026-03-31 (5,302 trading days)**
- alpha_0 = -2.794, alpha_1 = 0.657 (SE 0.142), R-squared = 0.728 for the binned fit.
- The average model-implied stress share across six historical crisis windows is 0.114, against 0.085 for the full sample.

**Run it**
```
pip install numpy pandas scipy matplotlib yfinance
python nsr_portfolio.py
```
`yfinance` is only needed if `market_data.csv` is missing.

## 3. Earlier R sample

`airedale_portfolio.R` is an earlier R sample from a team data challenge (Airedale Challenge, my part: naive Bayes models for failure category and warranty cost, with own functions for AUC, log loss, Brier score and 90% prediction intervals). The challenge data and the teammate's data-preparation script are not included.

## Files

| File | Description |
|---|---|
| `memory_price_forecast.py` | Price forecasting with external stock signals (project 1) |
| `report_figure.png` | Output figure of project 1 |
| `nsr_portfolio.py` | NSR model (project 2) |
| `market_data.csv` | Daily market data used by the NSR script |
| `nsr_figure.png` | Output figure of project 2 |
| `Jiashuo Xu-Code Supplement.pdf` | Two-page print of project 1 with code and output |
| `airedale_portfolio.R` | Earlier R sample (see section 3) |
