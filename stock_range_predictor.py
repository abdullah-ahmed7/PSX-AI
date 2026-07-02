"""
Stock Price RANGE Predictor - N trading days ahead
====================================================

WHAT THIS DOES
---------------
Daily_Prices.csv has one row per stock per DAY (Open/High/Low/Close/Volume).
This script predicts a PRICE RANGE for N trading days ahead (default N=5)
for any stock in Stocks.csv, e.g.:

    "5 trading days from 2026-06-25, CCE will likely close between
     290.4 and 312.7 (80% confidence interval)"

DATASET NOTE (read this first)
--------------------------------
This is a SYNTHETIC dataset (see Stock_Data_Generator): the tickers,
company names, sectors and prices are generated, not real companies on a
real exchange. Earlier drafts of this script pulled in real-world USD/PKR
FX rates, Brent oil prices, and Google News sentiment about Pakistan --
none of that has any actual relationship to a fake company's fake price
series, and it also made the script depend on flaky internet calls and
scrapes it didn't need. That whole layer has been removed.

Instead, every feature below comes from data that's actually IN these
CSVs: price/volume technicals, sector cross-sectional signals (a stock's
return vs. its own sector's average return that day), and static company
attributes (market cap, shares outstanding, currency, how long it's been
listed). This is both more honest and produces a model that trains fully
offline in seconds.

HOW THE "RANGE" IS PRODUCED
----------------------------
Two LightGBM quantile-regression models are trained per target horizon:
  - one predicts the 10th percentile of the future close price
  - one predicts the 90th percentile
Together these form an 80% prediction interval. Change LOWER_Q/UPPER_Q
below for a different interval (e.g. 0.05/0.95 for 90%).

RUNNING THIS LOCALLY
----------------------
    pip install pandas numpy scikit-learn lightgbm
    python stock_range_predictor.py

Needs Daily_Prices.csv and Stocks.csv in the same folder (or set DATA_DIR).
No internet connection required.

OUTPUT
------
  - outputs/models/global_lower.txt, global_upper.txt  (LightGBM boosters)
  - outputs/predictions_sample.csv -- range predictions for the latest
    available date per stock
  - outputs/evaluation_report.txt -- backtested coverage % and range width
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ======================================================================
# CONFIG -- tweak these
# ======================================================================
DATA_DIR = Path(__file__).parent          # folder containing the CSVs (same as this script)
OUTPUT_DIR = Path("outputs")
N_DAYS_AHEAD = 5                          # how far ahead to predict the range
LOWER_Q = 0.10                            # lower quantile -> ~80% interval
UPPER_Q = 0.90                            # upper quantile
MIN_HISTORY_DAYS = 60                     # skip stocks with too little history
TEST_FRACTION = 0.15                      # holdout fraction (time-based split)
RANDOM_STATE = 42

OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / "models").mkdir(exist_ok=True)


# ======================================================================
# 1. LOAD CORE DATASET
# ======================================================================
def load_core_data():
    prices = pd.read_csv(DATA_DIR / "Daily_Prices.csv", parse_dates=["trade_date"])
    stocks = pd.read_csv(DATA_DIR / "Stocks.csv", parse_dates=["listing_date"])
    prices = prices.sort_values(["stock_id", "trade_date"]).reset_index(drop=True)
    # normalize to the column names the rest of this script expects
    prices = prices.rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close",
        "adjusted_close": "Adj_Close", "volume": "Volume",
    })
    df = prices.merge(stocks, on="stock_id", how="left")
    return df


# ======================================================================
# 2. TECHNICAL / STATISTICAL FEATURES (per stock)
# ======================================================================
def rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_technical_features(df):
    out = []
    for sid, g in df.groupby("stock_id"):
        g = g.sort_values("trade_date").copy()
        g["ret_1d"] = g["Adj_Close"].pct_change()
        g["log_ret_1d"] = np.log(g["Adj_Close"]).diff()
        g["sma_5"] = g["Adj_Close"].rolling(5).mean()
        g["sma_20"] = g["Adj_Close"].rolling(20).mean()
        g["ema_10"] = g["Adj_Close"].ewm(span=10, adjust=False).mean()
        g["volatility_10d"] = g["log_ret_1d"].rolling(10).std()
        g["volatility_20d"] = g["log_ret_1d"].rolling(20).std()
        g["momentum_10d"] = g["Adj_Close"] / g["Adj_Close"].shift(10) - 1
        g["rsi_14"] = rsi(g["Adj_Close"], 14)
        g["hl_spread"] = (g["High"] - g["Low"]) / g["Adj_Close"]
        g["vol_chg_5d"] = g["Volume"].pct_change(5)
        g["vol_avg_20d"] = g["Volume"].rolling(20).mean()
        g["price_to_sma20"] = g["Adj_Close"] / g["sma_20"] - 1
        g["dow"] = g["trade_date"].dt.dayofweek
        g["month"] = g["trade_date"].dt.month
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ======================================================================
# 3. CROSS-SECTIONAL SECTOR FEATURES (a stock's move vs. its sector's
#    average move that day) -- entirely intrinsic to the dataset, no
#    external data needed.
# ======================================================================
def add_sector_features(df):
    sector_ret = (df.groupby(["sector", "trade_date"])["ret_1d"]
                  .mean().rename("sector_ret_1d").reset_index())
    df = df.merge(sector_ret, on=["sector", "trade_date"], how="left")
    df["rel_strength_vs_sector"] = df["ret_1d"] - df["sector_ret_1d"]
    return df


# ======================================================================
# 4. STATIC COMPANY ATTRIBUTES -> per-row features
# ======================================================================
def add_static_features(df):
    df["days_since_listing"] = (df["trade_date"] - df["listing_date"]).dt.days.clip(lower=0)
    df["log_market_cap"] = np.log1p(df["market_cap"])
    df["log_shares_outstanding"] = np.log1p(df["shares_outstanding"])
    return df


# ======================================================================
# 5. BUILD DATASET + TARGET (future close, N days ahead)
# ======================================================================
def build_dataset():
    df = load_core_data()
    df = add_technical_features(df)
    df = add_sector_features(df)
    df = add_static_features(df)

    # ---- TARGET: close price N trading days ahead, per stock ----
    df["target_close_fwd"] = df.groupby("stock_id")["Adj_Close"].shift(-N_DAYS_AHEAD)

    return df


# ======================================================================
# 6. MODEL: LightGBM QUANTILE REGRESSION (lower + upper bound)
# ======================================================================
FEATURE_COLS = [
    "Open", "High", "Low", "Adj_Close", "Volume",
    "ret_1d", "log_ret_1d", "sma_5", "sma_20", "ema_10",
    "volatility_10d", "volatility_20d", "momentum_10d", "rsi_14",
    "hl_spread", "vol_chg_5d", "vol_avg_20d", "price_to_sma20",
    "dow", "month",
    "sector_ret_1d", "rel_strength_vs_sector",
    "days_since_listing", "log_market_cap", "log_shares_outstanding",
    "stock_id", "sector", "industry", "exchange", "currency",
]
CATEGORICAL_COLS = ["stock_id", "sector", "industry", "exchange", "currency"]


def prep_features(df):
    data = df.dropna(subset=["target_close_fwd"]).copy()
    # require minimum technical-feature history to be valid
    data = data.dropna(subset=["sma_20", "volatility_20d", "rsi_14"])

    counts = data.groupby("stock_id").size()
    keep_ids = counts[counts >= MIN_HISTORY_DAYS].index
    data = data[data["stock_id"].isin(keep_ids)]

    for c in CATEGORICAL_COLS:
        data[c] = data[c].astype("category")

    return data


def time_based_split(data):
    data = data.sort_values("trade_date")
    cutoff_idx = int(len(data) * (1 - TEST_FRACTION))
    cutoff_date = data.iloc[cutoff_idx]["trade_date"]
    train = data[data["trade_date"] < cutoff_date]
    test = data[data["trade_date"] >= cutoff_date]
    return train, test


def train_quantile_model(train, test, quantile):
    import lightgbm as lgb
    train_set = lgb.Dataset(train[FEATURE_COLS], label=train["target_close_fwd"],
                             categorical_feature=CATEGORICAL_COLS)
    params = {
        "objective": "quantile",
        "alpha": quantile,
        "metric": "quantile",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_data_in_leaf": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbose": -1,
        "seed": RANDOM_STATE,
    }
    model = lgb.train(params, train_set, num_boost_round=400)
    return model


def evaluate(lower_model, upper_model, test):
    preds_lo = lower_model.predict(test[FEATURE_COLS])
    preds_hi = upper_model.predict(test[FEATURE_COLS])
    preds_hi = np.maximum(preds_hi, preds_lo)  # safety: never invert the band

    actual = test["target_close_fwd"].values
    coverage = np.mean((actual >= preds_lo) & (actual <= preds_hi))
    avg_width = np.mean(preds_hi - preds_lo)
    avg_width_pct = np.mean((preds_hi - preds_lo) / test["Adj_Close"].values)

    def pinball(y, pred, q):
        diff = y - pred
        return np.mean(np.maximum(q * diff, (q - 1) * diff))

    report = (
        f"Backtest results ({N_DAYS_AHEAD}-trading-day-ahead close range)\n"
        f"{'='*60}\n"
        f"Test samples         : {len(test)}\n"
        f"Target interval       : [{LOWER_Q*100:.0f}th, {UPPER_Q*100:.0f}th] "
        f"percentile (~{(UPPER_Q-LOWER_Q)*100:.0f}% nominal coverage)\n"
        f"Empirical coverage    : {coverage*100:.1f}%  "
        f"(actual close fell inside predicted range this often)\n"
        f"Avg range width       : {avg_width:.2f}\n"
        f"Avg range width (%)   : {avg_width_pct*100:.1f}% of price\n"
        f"Pinball loss (lower)  : {pinball(actual, preds_lo, LOWER_Q):.4f}\n"
        f"Pinball loss (upper)  : {pinball(actual, preds_hi, UPPER_Q):.4f}\n"
    )
    print(report)
    with open(OUTPUT_DIR / "evaluation_report.txt", "w") as f:
        f.write(report)
    return coverage, avg_width


# ======================================================================
# 7. PREDICT helper: latest range for every stock
# ======================================================================
def predict_latest(lower_model, upper_model, data, stocks_meta):
    latest = data.sort_values("trade_date").groupby("stock_id").tail(1).copy()
    latest["pred_low"] = lower_model.predict(latest[FEATURE_COLS])
    latest["pred_high"] = upper_model.predict(latest[FEATURE_COLS])
    latest["pred_high"] = np.maximum(latest["pred_high"], latest["pred_low"])
    latest["target_date"] = latest["trade_date"] + pd.tseries.offsets.BDay(N_DAYS_AHEAD)

    out = latest.merge(stocks_meta[["stock_id", "ticker", "company_name"]],
                        on="stock_id", how="left", suffixes=("", "_dup"))
    cols = ["stock_id", "ticker", "company_name", "trade_date",
            "Adj_Close", "target_date", "pred_low", "pred_high"]
    out = out[cols].rename(columns={"Adj_Close": "last_close"})
    out.to_csv(OUTPUT_DIR / "predictions_sample.csv", index=False)
    print(f"\nSample predictions written to {OUTPUT_DIR/'predictions_sample.csv'}")
    print(out.head(10).to_string(index=False))
    return out


# ======================================================================
# MAIN
# ======================================================================
def main():
    print(f"Loading data and building features (N_DAYS_AHEAD={N_DAYS_AHEAD})...")
    df = build_dataset()
    data = prep_features(df)
    print(f"Usable rows after feature/target prep: {len(data)}")

    train, test = time_based_split(data)
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")

    print(f"\nTraining lower-bound model (q={LOWER_Q})...")
    lower_model = train_quantile_model(train, test, LOWER_Q)
    print(f"Training upper-bound model (q={UPPER_Q})...")
    upper_model = train_quantile_model(train, test, UPPER_Q)

    lower_model.save_model(str(OUTPUT_DIR / "models" / "global_lower.txt"))
    upper_model.save_model(str(OUTPUT_DIR / "models" / "global_upper.txt"))

    evaluate(lower_model, upper_model, test)

    stocks_meta = pd.read_csv(DATA_DIR / "Stocks.csv")
    predict_latest(lower_model, upper_model, data, stocks_meta)

    print("\nDone. Models saved in outputs/models/, predictions in "
          "outputs/predictions_sample.csv, report in outputs/evaluation_report.txt")


if __name__ == "__main__":
    main()