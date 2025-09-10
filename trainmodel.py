# trainmodel.py  (full, fixed)
import argparse, os, json, pickle
import numpy as np, pandas as pd
import ccxt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import precision_score, accuracy_score
from lightgbm import LGBMClassifier

def fetch_ohlcv(ex, symbol, timeframe, limit):
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["ts","open","high","low","close","volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df.set_index("ts")

def ta_features(df):
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high  = df["high"].astype(float)
    low   = df["low"].astype(float)
    ret = close.pct_change().fillna(0)
    out["ret1"] = ret
    out["vol20"] = ret.rolling(20).std()
    # RSI
    win=14
    delta = close.diff()
    up = (delta.clip(lower=0)).ewm(alpha=1/win, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/win, adjust=False).mean()
    rs = up / (down + 1e-12)
    out["rsi14"] = 100 - (100/(1+rs))
    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd
    out["macd_sig"] = sig
    # BB position
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    lb = ma20 - 2*sd20
    ub = ma20 + 2*sd20
    out["bb_pos"] = (close - lb) / (ub - lb + 1e-12)
    # Slow trend slope
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["slope50"] = ema50.pct_change().rolling(5).mean()
    # ATR14
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()
    return out.replace([np.inf,-np.inf], np.nan).fillna(method="ffill").fillna(0)

def make_label(df, fee_bps=4):
    # Next-bar up after fees?
    r_next = df["close"].pct_change().shift(-1)
    thr = fee_bps/10000.0
    return (r_next > thr).astype(int)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--candles", type=int, default=3000)
    ap.add_argument("--fee_bps", type=float, default=4.0)
    args = ap.parse_args()

    # 1) Fetch data from the exchange (via CCXT)
    ex = ccxt.binance({"enableRateLimit": True})
    df = fetch_ohlcv(ex, args.symbol, args.timeframe, args.candles)

    # 2) Build features + labels
    feats = ta_features(df)
    y = make_label(df, fee_bps=args.fee_bps)
    data = pd.concat([feats, y.rename("y")], axis=1).dropna()
    X = data.drop(columns=["y"]).astype(float)
    y = data["y"].astype(int)

    # 3) Time-series cross-validation + out-of-fold predictions
    tscv = TimeSeriesSplit(n_splits=5)
    preds = pd.Series(index=X.index, dtype=float)
    accs, precs = [], []
    for tr, te in tscv.split(X):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        Xte, yte = X.iloc[te], y.iloc[te]
        clf = LGBMClassifier(
            n_estimators=600, learning_rate=0.03,
            subsample=0.9, colsample_bytree=0.9,
            max_depth=-1, random_state=42
        )
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:,1]
        yhat = (p > 0.5).astype(int)
        accs.append(accuracy_score(yte, yhat))
        precs.append(precision_score(yte, yhat, zero_division=0))
        preds.iloc[te] = p

    print(f"CV Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}")
    print(f"CV Precision(@0.50): {np.mean(precs):.3f} ± {np.std(precs):.3f}")

    # 4) Validation precision on the last 20% slice (strict threshold)
    valid = preds.dropna()
    if len(valid) > 0:
        last_slice_start = valid.index[int(len(valid) * 0.8)]
        mask = X.index >= last_slice_start           # mask built on full index
        valid_last = preds[mask].dropna()            # select available preds
        idx_last = valid_last.index
        p_last = valid_last.values
        y_last = y.loc[idx_last].values

        thr = 0.60
        yhat_last = (p_last > thr).astype(int)
        if yhat_last.sum() > 0:
            prec_last = precision_score(y_last, yhat_last, zero_division=0)
            print(f"Validation Precision(@{thr:.2f}) on last slice: {prec_last:.3f} (signals: {yhat_last.sum()})")
        else:
            print(f"Validation Precision(@{thr:.2f}): no signals on last slice")
    else:
        print("Validation check skipped (no valid predictions).")

    # 5) Fit on full data and save model + feature columns
    clf = LGBMClassifier(
        n_estimators=800, learning_rate=0.03,
        subsample=0.9, colsample_bytree=0.9,
        max_depth=-1, random_state=42
    )
    clf.fit(X, y)
    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open("models/feature_columns.json", "w") as f:
        json.dump(list(X.columns), f, indent=2)
    print("Saved models/model.pkl and models/feature_columns.json")

if __name__ == "__main__":
    main()
