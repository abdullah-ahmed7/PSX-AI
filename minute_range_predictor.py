import warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# CONFIG
DATA_DIR = Path(__file__).parent
OUTPUT_DIR = DATA_DIR / "outputs_minute"
BAR_FREQ = "1min"          
M_BARS_AHEAD = 3            
LOWER_Q = 0.10
UPPER_Q = 0.90
MIN_BARS_PER_STOCK = 500    
TEST_FRACTION = 0.15
RANDOM_STATE = 42
SESSION_START = "09:30"    
SESSION_END = "15:30"
OUTPUT_DIR.mkdir(exist_ok=True)
(OUTPUT_DIR / "models").mkdir(exist_ok=True)
# 1. LOAD + RESAMPLE INTRADAY DATA ONTO A REGULAR GRID
def load_intraday():
    df = pd.read_csv(DATA_DIR / "Intraday_Prices.csv", parse_dates=["datetime"])
    stocks = pd.read_csv(DATA_DIR / "Stocks.csv", parse_dates=["listing_date"])
    df = df.sort_values(["stock_id", "datetime"])

    # downcast to float32 to halve memory
    for col in ["open", "high", "low", "close", "volume", "vwap",
                "bid_price", "ask_price", "spread", "number_of_trades"]:
        if col in df.columns:
            df[col] = df[col].astype("float32")

    return df, stocks


def resample_one_stock(g):
    g = g.set_index("datetime").sort_index()
    agg = {
        "open": "first", "high": "max", "low": "min", "close": "last",
        "volume": "sum", "vwap": "mean", "bid_price": "last",
        "ask_price": "last", "spread": "mean", "number_of_trades": "sum",
    }
    bars = g.resample(BAR_FREQ).agg(agg)
    # price columns: forward fill across gaps (no trades happened, price didn't move)
    price_cols = ["open", "high", "low", "close", "vwap", "bid_price", "ask_price"]
    bars[price_cols] = bars[price_cols].ffill()
    bars["spread"] = bars["spread"].ffill()
    # volume/trade count: no trades in a gap bar = 0, not NaN
    bars["volume"] = bars["volume"].fillna(0)
    bars["number_of_trades"] = bars["number_of_trades"].fillna(0)
    bars = bars.dropna(subset=["close"])  # drop leading bars before first trade
    return bars.reset_index()


def resample_all(df):
    out = []
    for sid, g in df.groupby("stock_id"):
        bars = resample_one_stock(g)
        bars["stock_id"] = sid
        out.append(bars)
    return pd.concat(out, ignore_index=True)


# ======================================================================
# 2. ORDER-FLOW FEATURES FROM Trades.csv, AGGREGATED PER BAR
# ======================================================================
def load_and_aggregate_trades():
    trades = pd.read_csv(
        DATA_DIR / "Trades.csv",
        usecols=["stock_id", "trade_datetime", "trade_type", "quantity",
                 "total_value", "order_type", "execution_time_ms"],
        parse_dates=["trade_datetime"],
    )
    trades["bar"] = trades["trade_datetime"].dt.floor(BAR_FREQ)
    trades["buy_qty"] = np.where(trades["trade_type"] == "Buy", trades["quantity"], 0)
    trades["sell_qty"] = np.where(trades["trade_type"] == "Sell", trades["quantity"], 0)
    trades["is_market"] = (trades["order_type"] == "Market").astype(int)

    grp = trades.groupby(["stock_id", "bar"])
    agg = grp.agg(
        trade_count=("quantity", "size"),
        total_qty=("quantity", "sum"),
        buy_qty=("buy_qty", "sum"),
        sell_qty=("sell_qty", "sum"),
        avg_trade_value=("total_value", "mean"),
        market_order_share=("is_market", "mean"),
        avg_exec_time_ms=("execution_time_ms", "mean"),
    ).reset_index()

    agg["order_imbalance"] = (
        (agg["buy_qty"] - agg["sell_qty"]) /
        (agg["buy_qty"] + agg["sell_qty"]).replace(0, np.nan)
    ).fillna(0.0)
    agg["avg_trade_size"] = agg["total_qty"] / agg["trade_count"].replace(0, np.nan)
    agg = agg.rename(columns={"bar": "datetime"})
    return agg[["stock_id", "datetime", "trade_count", "total_qty",
                "order_imbalance", "avg_trade_size", "market_order_share",
                "avg_exec_time_ms"]]


# ======================================================================
# 3. RESTRICT TO TRADING SESSION + INTRADAY FEATURES
# ======================================================================
def rsi(series, window=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def add_intraday_features(df):
    df = df[(df["datetime"].dt.time >= pd.to_datetime(SESSION_START).time()) &
            (df["datetime"].dt.time <= pd.to_datetime(SESSION_END).time())].copy()

    out = []
    for sid, g in df.groupby("stock_id"):
        g = g.sort_values("datetime").copy()

        g["ret_1m"] = g["close"].pct_change()
        g["log_ret_1m"] = np.log(g["close"]).diff()
        g["sma_5m"] = g["close"].rolling(5).mean()
        g["sma_15m"] = g["close"].rolling(15).mean()
        g["sma_60m"] = g["close"].rolling(60).mean()
        g["ema_10m"] = g["close"].ewm(span=10, adjust=False).mean()
        g["volatility_15m"] = g["log_ret_1m"].rolling(15).std()
        g["volatility_60m"] = g["log_ret_1m"].rolling(60).std()
        g["momentum_15m"] = g["close"] / g["close"].shift(15) - 1
        g["momentum_60m"] = g["close"] / g["close"].shift(60) - 1
        g["rsi_14m"] = rsi(g["close"], 14)
        g["price_to_sma60"] = g["close"] / g["sma_60m"] - 1
        g["hl_spread"] = (g["high"] - g["low"]) / g["close"]

        # microstructure features from Intraday_Prices.csv itself
        g["vwap_dev"] = g["close"] / g["vwap"] - 1
        g["quoted_spread"] = (g["ask_price"] - g["bid_price"]) / g["close"]
        g["trade_intensity"] = g["number_of_trades"].rolling(5).mean()
        g["vol_chg_15m"] = g["volume"].rolling(15).sum().pct_change(15)
        g["vol_avg_60m"] = g["volume"].rolling(60).mean()

        # time-of-day features: volatility/behavior near open & close differs
        session_start_dt = g["datetime"].dt.normalize() + pd.to_timedelta(SESSION_START + ":00")
        g["minutes_since_open"] = (g["datetime"] - session_start_dt).dt.total_seconds() / 60
        g["dow"] = g["datetime"].dt.dayofweek
        g["hour"] = g["datetime"].dt.hour

        # order-flow features rolled up a bit (smooth out single-bar noise)
        g["order_imbalance_5bar"] = g["order_imbalance"].rolling(5).mean()
        g["trade_count_5bar"] = g["trade_count"].rolling(5).mean()

        out.append(g)

    return pd.concat(out, ignore_index=True)


# ======================================================================
# 4. STATIC COMPANY ATTRIBUTES
# ======================================================================
def add_static_features(df):
    df["log_market_cap"] = np.log1p(df["market_cap"])
    df["log_shares_outstanding"] = np.log1p(df["shares_outstanding"])
    return df


# ======================================================================
# 5. BUILD DATASET + TARGET (close, M bars ahead)
# ======================================================================
def build_dataset():
    raw, stocks = load_intraday()
    bars = resample_all(raw)

    order_flow = load_and_aggregate_trades()
    bars = bars.merge(order_flow, on=["stock_id", "datetime"], how="left")
    for col in ["trade_count", "total_qty", "order_imbalance", "avg_trade_size",
                "market_order_share", "avg_exec_time_ms"]:
        bars[col] = bars[col].fillna(0.0)

    bars = bars.merge(stocks, on="stock_id", how="left")
    feats = add_intraday_features(bars)
    feats = add_static_features(feats)

    # ---- TARGET: close price M bars ahead, per stock ----
    feats["target_close_fwd"] = feats.groupby("stock_id")["close"].shift(-M_BARS_AHEAD)

    return feats


# ======================================================================
# 6. MODEL: LightGBM QUANTILE REGRESSION
# ======================================================================
FEATURE_COLS = [
    "open", "high", "low", "close", "volume",
    "ret_1m", "log_ret_1m", "sma_5m", "sma_15m", "sma_60m", "ema_10m",
    "volatility_15m", "volatility_60m", "momentum_15m", "momentum_60m",
    "rsi_14m", "price_to_sma60", "hl_spread",
    "vwap_dev", "quoted_spread", "trade_intensity", "vol_chg_15m", "vol_avg_60m",
    "minutes_since_open", "dow", "hour",
    "order_imbalance", "order_imbalance_5bar", "trade_count_5bar",
    "avg_trade_size", "market_order_share", "avg_exec_time_ms",
    "log_market_cap", "log_shares_outstanding",
    "stock_id", "sector", "industry", "exchange", "currency",
]
CATEGORICAL_COLS = ["stock_id", "sector", "industry", "exchange", "currency"]


def prep_features(df):
    data = df.dropna(subset=["target_close_fwd"]).copy()
    data = data.dropna(subset=["sma_60m", "volatility_60m", "rsi_14m"])

    counts = data.groupby("stock_id").size()
    keep_ids = counts[counts >= MIN_BARS_PER_STOCK].index
    data = data[data["stock_id"].isin(keep_ids)]

    for c in CATEGORICAL_COLS:
        data[c] = data[c].astype("category")

    return data


def time_based_split(data):
    data = data.sort_values("datetime")
    cutoff_idx = int(len(data) * (1 - TEST_FRACTION))
    cutoff_date = data.iloc[cutoff_idx]["datetime"]
    train = data[data["datetime"] < cutoff_date]
    test = data[data["datetime"] >= cutoff_date]
    return train, test


def train_quantile_model(train, quantile):
    import lightgbm as lgb
    train_set = lgb.Dataset(train[FEATURE_COLS], label=train["target_close_fwd"],
                             categorical_feature=CATEGORICAL_COLS)
    params = {
        "objective": "quantile", "alpha": quantile, "metric": "quantile",
        "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "verbose": -1, "seed": RANDOM_STATE,
    }
    return lgb.train(params, train_set, num_boost_round=500)


def evaluate(lower_model, upper_model, test):
    preds_lo = lower_model.predict(test[FEATURE_COLS])
    preds_hi = upper_model.predict(test[FEATURE_COLS])
    preds_hi = np.maximum(preds_hi, preds_lo)

    actual = test["target_close_fwd"].values
    coverage = np.mean((actual >= preds_lo) & (actual <= preds_hi))
    avg_width = np.mean(preds_hi - preds_lo)
    avg_width_pct = np.mean((preds_hi - preds_lo) / test["close"].values)

    def pinball(y, pred, q):
        diff = y - pred
        return np.mean(np.maximum(q * diff, (q - 1) * diff))

    report = (
        f"Backtest results ({M_BARS_AHEAD}-bar-ahead close range, "
        f"bar size={BAR_FREQ})\n{'='*60}\n"
        f"Test samples         : {len(test)}\n"
        f"Target interval       : [{LOWER_Q*100:.0f}th, {UPPER_Q*100:.0f}th] percentile\n"
        f"Empirical coverage    : {coverage*100:.1f}%\n"
        f"Avg range width       : {avg_width:.4f}\n"
        f"Avg range width (%)   : {avg_width_pct*100:.2f}% of price\n"
        f"Pinball loss (lower)  : {pinball(actual, preds_lo, LOWER_Q):.5f}\n"
        f"Pinball loss (upper)  : {pinball(actual, preds_hi, UPPER_Q):.5f}\n"
    )
    print(report)
    with open(OUTPUT_DIR / "evaluation_report.txt", "w") as f:
        f.write(report)
    return coverage, avg_width


def predict_latest(lower_model, upper_model, data, stocks_meta):
    latest = data.sort_values("datetime").groupby("stock_id").tail(1).copy()
    latest["pred_low"] = lower_model.predict(latest[FEATURE_COLS])
    latest["pred_high"] = upper_model.predict(latest[FEATURE_COLS])
    latest["pred_high"] = np.maximum(latest["pred_high"], latest["pred_low"])
    bar_minutes = pd.Timedelta(BAR_FREQ).total_seconds() / 60
    latest["target_time"] = latest["datetime"] + pd.Timedelta(minutes=bar_minutes * M_BARS_AHEAD)

    out = latest.merge(stocks_meta[["stock_id", "ticker", "company_name"]],
                        on="stock_id", how="left", suffixes=("", "_dup"))
    cols = ["stock_id", "ticker", "company_name", "datetime", "close",
            "target_time", "pred_low", "pred_high"]
    out = out[cols].rename(columns={"close": "last_price"})
    out.to_csv(OUTPUT_DIR / "predictions_sample.csv", index=False)
    print(f"\nSample predictions written to {OUTPUT_DIR/'predictions_sample.csv'}")
    print(out.head(10).to_string(index=False))
    return out


# ======================================================================
# MAIN
# ======================================================================
def main():
    print(f"Loading + resampling intraday data onto {BAR_FREQ} bars, "
          f"predicting {M_BARS_AHEAD} bars ahead...")
    df = build_dataset()
    data = prep_features(df)
    print(f"Usable bars after feature/target prep: {len(data)}")

    train, test = time_based_split(data)
    print(f"Train bars: {len(train)} | Test bars: {len(test)}")

    print(f"\nTraining lower-bound model (q={LOWER_Q})...")
    lower_model = train_quantile_model(train, LOWER_Q)
    print(f"Training upper-bound model (q={UPPER_Q})...")
    upper_model = train_quantile_model(train, UPPER_Q)

    lower_model.save_model(str(OUTPUT_DIR / "models" / "global_lower.txt"))
    upper_model.save_model(str(OUTPUT_DIR / "models" / "global_upper.txt"))

    evaluate(lower_model, upper_model, test)

    stocks_meta = pd.read_csv(DATA_DIR / "Stocks.csv")
    predict_latest(lower_model, upper_model, data, stocks_meta)

    print("\nDone. Models in outputs_minute/models/, predictions in "
          "outputs_minute/predictions_sample.csv, report in "
          "outputs_minute/evaluation_report.txt")


if __name__ == "__main__":
    main()