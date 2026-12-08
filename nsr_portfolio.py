# https://github.com/prcsurexu
# Part A (Python): NSR (Normal-Stress-Recovery) model of S&P 500 regimes
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

CRISES = [("2008-09-01", "2009-06-30", "2008 Financial Crisis"),
          ("2011-08-01", "2011-10-31", "2011 EU Debt Crisis"),
          ("2015-08-01", "2016-02-29", "2015-16 China/Oil"),
          ("2018-10-01", "2018-12-31", "2018 Q4 Selloff"),
          ("2020-02-20", "2020-04-30", "COVID-19 Crash"),
          ("2022-01-01", "2022-10-31", "2022 Rate Shock")]

def load_market_data(path="market_data.csv", start="2005-01-01", end="2026-04-01"):
    """Ingest daily closes (S&P 500, gold, USD/JPY, 10Y yield) from a csv cache."""
    if not os.path.exists(path):              # first run only: download once
        import yfinance as yf
        names = {"^GSPC": "sp500", "GC=F": "gold", "JPY=X": "jpy", "^TNX": "tnx"}
        px = yf.download(list(names), start=start, end=end,
                         progress=False, auto_adjust=False)["Close"]
        px.rename(columns=names).to_csv(path)
    df = pd.read_csv(path, index_col=0, parse_dates=True)   # dates -> DatetimeIndex
    df = df.apply(pd.to_numeric, errors="coerce")           # force numeric dtypes
    return df.dropna().sort_index()                         # drop non-aligned days

def build_stress_index(df, w=20):
    """X_t = 0.25 * (Z_gold + Z_-jpy + Z_|d tnx| + Z_vol), rolling w-day z-scores."""
    z = lambda s: (s - s.rolling(w).mean()) / s.rolling(w).std()
    gold, jpy = np.log(df["gold"]).diff(), np.log(df["jpy"]).diff()
    tnx = df["tnx"].diff().abs()                            # absolute rate shock
    vol = np.log(df["sp500"]).diff().rolling(w).std()       # realized volatility
    return (0.25 * (z(gold) - z(jpy) + z(tnx) + z(vol))).rename("StressIndex")

def label_stress_days(df, h=5, dd=-0.05, k=2.0):
    """Y_t = 1 if next h days drop > 5% in total or are > k x 1-year volatility."""
    r = np.log(df["sp500"]).diff()
    fwd_ret = r.rolling(h).sum().shift(-h)
    fwd_vol = r.rolling(h).std().shift(-h)
    return ((fwd_ret < dd) | (fwd_vol > k * r.rolling(252).std())).astype(int)

def estimate_alpha(X, Y, n_bins=10):
    """Logit-linear fit: OLS of logit(p_hat) on mean X over 10 quantile bins."""
    d = pd.concat([X, Y.rename("Y")], axis=1).dropna()
    d["bin"] = pd.qcut(d["StressIndex"], n_bins, labels=False, duplicates="drop")
    g = d.groupby("bin").agg(x=("StressIndex", "mean"), p=("Y", "mean"), n=("Y", "size"))
    p = g["p"].clip(0.5 / g["n"], 1 - 0.5 / g["n"])         # avoid logit(0), logit(1)
    fit = stats.linregress(g["x"], np.log(p / (1 - p)))
    return dict(a0=fit.intercept, a1=fit.slope, se=fit.stderr, r2=fit.rvalue**2)

def simulate_nsr(X, a0, a1, gamma=0.08, sigma=0.05, lam0=0.025, init=(0.98, 0.01, 0.01)):
    """Euler steps of N -> S -> R -> N, driven by X_t (conserves N + S + R = 1)."""
    x = X.fillna(0).to_numpy()
    s = np.zeros((len(x), 3)); s[0] = init
    for t in range(len(x) - 1):
        N, S, R = s[t]
        beta = 1 / (1 + np.exp(-(a0 + a1 * x[t])))          # logistic infection rate
        flow = (lam0 * max(x[t], 0) + beta * S) * N         # N -> S
        s[t + 1] = [N - flow + sigma * R, S + flow - gamma * S, R + gamma * S - sigma * R]
    return pd.DataFrame(s, index=X.index, columns=["N", "S", "R"])

df = load_market_data()
print(f"{df.shape[0]} days, {df.index.min().date()} to {df.index.max().date()}")
print(df.describe().loc[["mean", "std", "min", "max"]].round(2))
X_raw = build_stress_index(df)
X = X_raw.rolling(5, min_periods=1).mean()                  # 5-day smoothing
Y = label_stress_days(df)
print(f"stress days: {Y.sum()} of {Y.count()} ({100 * Y.mean():.1f}%)")
est = estimate_alpha(X_raw, Y)
print("alpha_0 = {a0:.4f}, alpha_1 = {a1:.4f} (SE {se:.4f}), R^2 = {r2:.3f}".format(**est))
states = simulate_nsr(X, est["a0"], est["a1"])
print("max |N+S+R-1| =", f"{abs(states.sum(axis=1) - 1).max():.1e}")
for a, b, name in CRISES:
    print(f"{name:<24s} mean S_t = {states.loc[a:b, 'S'].mean():.3f}")
print(f"{'Full sample':<24s} mean S_t = {states['S'].mean():.3f}")

fig, ax = plt.subplots(2, 1, figsize=(7, 3.4), sharex=True)
ax[0].plot(X, lw=0.6, c="gray"); ax[0].set_ylabel("StressIndex $X_t$")
ax[1].plot(states["S"], lw=0.9, c="firebrick"); ax[1].set_ylabel("$S_t$")
for a, b, _ in CRISES:                                      # shade known crises
    for axis in ax: axis.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="orange", alpha=0.2)
plt.tight_layout(); plt.savefig("nsr_figure.png", dpi=200)
