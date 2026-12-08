# https://github.com/prcsurexu
# Python: monthly price forecasting - do external stock-market signals help?
# Data: de-identified monthly price series (ddr4_1g_prices.csv: year, month, price) and
#       public daily stock files (Kaggle "Huge Stock Market Dataset", data/*.us.txt)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

TRAIN_ENDS = pd.to_datetime(["2024-01-01", "2024-06-01", "2024-12-01",
                             "2025-03-01", "2025-06-01", "2025-11-01"])

def load_target(path="ddr4_1g_prices.csv"):
    """Quote-level rows -> monthly mean price indexed by month start."""
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["year"].astype(int).astype(str) + "-" + d["month"].astype(int).astype(str))
    return d.groupby("date")["price"].mean()

def load_stock(path):
    """Daily closes (columns like <CLOSE>, dates like 20240131) -> monthly mean close."""
    s = pd.read_csv(path)
    s.columns = [c.strip("<>").lower() for c in s.columns]
    s["date"] = pd.to_datetime(s["date"], format="%Y%m%d")
    return s.groupby(s["date"].dt.to_period("M").dt.to_timestamp())["close"].mean()

def lag_scan(x, y, max_lag=12):
    """Correlation of y_t with x_{t-k}, k = 0..max_lag (months present in both series)."""
    d = pd.concat([x.rename("x"), y.rename("y")], axis=1, join="inner").dropna()
    return pd.Series({k: d["y"].corr(d["x"].shift(k)) for k in range(max_lag + 1)})

def build_features(price, ext, lags, drop=True):
    """Price lags, log-change lag / moving-average features, 12-month position, lagged stock returns."""
    f = pd.DataFrame({"price": price, "lag_1": price.shift(1)})
    f["lag_2"], f["lag_3"] = price.shift(2), price.shift(3)
    f["y"] = np.log(price).diff()                              # target: monthly log price change
    f["ret_lag_2"] = f["y"].shift(2)                           # lagged-change (AR-type) feature
    f["ret_ma6"] = f["y"].shift(1).rolling(6).mean()           # moving-average feature
    hi, lo = price.shift(1).rolling(12).max(), price.shift(1).rolling(12).min()
    f["position_12m"] = (f["lag_1"] - lo) / (hi - lo + 1e-6)   # position in the 12-month range
    for n, r in ext.items():
        f[f"{n}_ret_lag_{lags[n]}"] = r.shift(lags[n]).reindex(f.index)
    return f.dropna() if drop else f

def forecast_next(price, ext, lags, feats, model, steps=3):
    """Recursive forecast: each predicted price feeds the next month's features."""
    p = price.copy()
    for _ in range(steps):
        p.loc[p.index[-1] + pd.DateOffset(months=1)] = p.iloc[-1]    # placeholder for the new month
        row = build_features(p, ext, lags, drop=False).iloc[[-1]]
        p.iloc[-1] = p.iloc[-2] * np.exp(model.predict(row[feats])[0])
    return p.iloc[-steps:]

def rolling_eval(f, feats, make_model, level=False):
    """Expanding window: fit up to train_end, predict the next 3 months. Returns MAPE (%) and predictions."""
    out, preds = [], []
    for t in TRAIN_ENDS:
        tr, te = f[f.index <= t], f[(f.index > t) & (f.index <= t + pd.DateOffset(months=3))]
        p = make_model().fit(tr[feats], tr["price"] if level else tr["y"]).predict(te[feats])
        p = pd.Series(p, te.index) if level else te["lag_1"] * np.exp(p)    # log change -> price level
        out.append(100 * np.mean(np.abs((te["price"] - p) / te["price"]))); preds.append(p)
    return out, pd.concat(preds)

price = load_target()
close = {n: load_stock(f"data/{n}.us.txt") for n in ["nvda", "amzn", "googl"]}
ext = {n: c.pct_change() for n, c in close.items()}               # monthly stock returns
scans = {n: lag_scan(r, price.pct_change()) for n, r in ext.items()}
lags = {n: int(s.abs().idxmax()) for n, s in scans.items()}    # lag with strongest |corr|, full sample
for n, s in scans.items():
    print(f"{n:6s} best lag = {lags[n]:2d} months, corr = {s[lags[n]]:+.3f}")
f = build_features(price, ext, lags)
print(f"{len(f)} monthly observations, {f.index.min():%Y-%m} to {f.index.max():%Y-%m}")

rf = lambda: RandomForestRegressor(n_estimators=500, max_depth=8, min_samples_leaf=5,
                                   max_features=0.7, random_state=42, n_jobs=-1)
LEVEL = ["lag_1", "lag_2", "lag_3", "position_12m"]       # same information, price-level target
INT = ["ret_lag_2", "ret_ma6", "lag_1", "position_12m"]
EXT = [c for c in f.columns if "_ret_lag_" in c]
MODELS = {"RF, raw price level":        (LEVEL, rf, True),
          "No-change (last month)":     (INT, lambda: DummyRegressor(strategy="constant", constant=0.0)),
          "OLS, log change, internal":  (INT, LinearRegression),
          "RF,  log change, internal":  (INT, rf),
          "OLS, log change, +external": (INT + EXT, LinearRegression),
          "RF,  log change, +external": (INT + EXT, rf)}
runs = {k: rolling_eval(f, *v) for k, v in MODELS.items()}
res = pd.DataFrame({k: r[0] for k, r in runs.items()}, index=range(1, 7)).T
res["Flat s1-4"], res["Turn s5"], res["Mean"] = res[[1, 2, 3, 4]].mean(axis=1), res[5], res[range(1, 7)].mean(axis=1)
print("\nMAPE (%) per rolling split (s1-s4 flat market, s5 turning point, s6 surge)")
print(res.round(2).to_string())

fcs = {k: forecast_next(price, ext, lags, MODELS[k][0], MODELS[k][1]().fit(f[MODELS[k][0]], f["y"]))
       for k in ["RF,  log change, internal", "RF,  log change, +external"]}
print("\nForecast, next 3 months:"); print(pd.DataFrame(fcs).round(0).to_string())

plt.rcParams.update({"font.size": 6})
fig = plt.figure(figsize=(8, 5.2)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.3])
a1, a2, a3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
a1.plot(price, "o-", ms=2, c="steelblue"); a1.set_title("Price (blue) vs GOOGL (orange), monthly mean")
a1.twinx().plot(close["googl"].loc[price.index[0]:], c="coral")
for n, s in scans.items():
    a2.plot(s, "o-", ms=2, lw=0.8, label=n.upper())
b = 2 / np.sqrt(len(price) - 1); a2.axhspan(-b, b, color="gray", alpha=0.2)
a2.set_title("Price change vs stock return k months earlier (gray: +/-2/sqrt(n))"); a2.set_xlabel("lag k (months)"); a2.legend()
a3.plot(price, c="black", lw=1.2, label="actual")
for (k, fc), c in zip(fcs.items(), ["tab:blue", "tab:red"]):
    a3.plot(runs[k][1], "o-", ms=2, lw=0.6, c=c, alpha=0.7)
    a3.plot(pd.concat([price.iloc[[-1]], fc]), "s--", ms=3, c=c, label=k + " (out-of-sample, forecast)")
a3.axvline(price.index[-1], c="gray", ls=":"); a3.legend(); a3.set_title("Actual, out-of-sample predictions and 3-month forecast")
plt.tight_layout(); plt.savefig("report_figure.png", dpi=220)

# Reading the table (45 months, six 3-month test windows: gaps of about 1 MAPE point are within noise):
# log change vs raw level: mean MAPE 13.09 -> 12.44; RF + external: 11.13, about equal to no-change (11.10).
# The external-feature gain comes mainly from windows 2 and 6; flat windows are unchanged (4.19 -> 4.23).
