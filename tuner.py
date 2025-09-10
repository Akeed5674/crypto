# Precision-first threshold tuner (robust to model feature mismatch)
import argparse, numpy as np, pandas as pd, ccxt, json, pickle

def fetch_ohlcv(ex, symbol, timeframe, limit):
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["ts","open","high","low","close","volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df.set_index("ts")

def ta_block(df):
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high  = df["high"].astype(float)
    low   = df["low"].astype(float)
    ret = close.pct_change().fillna(0.0)
    out["ret1"] = ret
    out["vol20"] = ret.rolling(20).std()

    # RSI(14)
    win=14
    d = close.diff()
    up = (d.clip(lower=0)).ewm(alpha=1/win, adjust=False).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1/win, adjust=False).mean()
    rs = up / (down + 1e-12)
    out["rsi14"] = 100 - (100/(1+rs))

    # MACD (12,26,9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd
    out["macd_sig"] = sig

    # BB pos (20,2)
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    lb = ma20 - 2*sd20
    ub = ma20 + 2*sd20
    out["bb_pos"] = (close - lb) / (ub - lb + 1e-12)

    # Slow slope proxy
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["slope50"] = ema50.pct_change().rolling(5).mean()

    # Clean
    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.ffill().fillna(0.0)
    return out

def assemble_features(df_fast, df_slow):
    f_fast = ta_block(df_fast).add_prefix("f_")
    s_slow = ta_block(df_slow).add_prefix("s_")
    s_slow = s_slow.reindex(f_fast.index, method="ffill")
    feat = pd.concat([f_fast, s_slow], axis=1)
    feat = feat.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return feat

def main():
    ap = argparse.ArgumentParser("Precision-first threshold tuner")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--candles", type=int, default=5000)
    ap.add_argument("--model", default="models/model.pkl")
    ap.add_argument("--feature_cols", default="models/feature_columns.json")
    ap.add_argument("--min_signals_per_week", type=float, default=5.0)
    ap.add_argument("--trend_sensitivity", type=float, default=1e-5)
    args = ap.parse_args()

    ex = ccxt.binance({"enableRateLimit": True})
    df_fast = fetch_ohlcv(ex, args.symbol, args.timeframe, args.candles)

    # Slow TF ≈ 4x fast
    slow_map = {"1m":"5m","3m":"15m","5m":"30m","15m":"1h","30m":"2h","1h":"4h","2h":"8h","4h":"1d"}
    tf_slow = slow_map.get(args.timeframe, "4h")
    df_slow = fetch_ohlcv(ex, args.symbol, tf_slow, max(300, args.candles//4))

    # Full feature set for confirmations (keep separate so s_slope50 is available)
    feats_all = assemble_features(df_fast, df_slow)

    # Label: next-bar up after a small fee buffer (4 bps)
    r_next = df_fast["close"].pct_change().shift(-1)
    y = (r_next > 0.0004).astype(int)

    # Model inputs: start from feats_all, then align to model columns if present
    X_full = feats_all.copy()
    try:
        with open(args.feature_cols, "r") as f:
            cols = json.load(f)
    except Exception:
        cols = None

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    if cols:
        # Make sure all expected cols exist
        for c in cols:
            if c not in X_full.columns:
                X_full[c] = 0.0
        X_model = X_full[cols]
    else:
        X_model = X_full

    # Drop rows with NaNs in model inputs or labels
    data = pd.concat([X_model, y.rename("y")], axis=1).dropna()
    X_model = data.drop(columns=["y"]).astype(float)
    y = data["y"].astype(int)

    # Probabilities from the model
    p_up = model.predict_proba(X_model)[:, 1]

    # Signals/week estimate
    tf_map_min = {"1m":1,"3m":3,"5m":5,"15m":15,"30m":30,"1h":60,"2h":120,"4h":240,"1d":1440}
    step_min = tf_map_min.get(args.timeframe, 60)
    bars_per_week = int((7*24*60)/step_min)

    # Confirmations computed from the un-reduced feature set (always present if slow TF fetched)
    slope_slow = feats_all.loc[X_model.index, "s_slope50"] if "s_slope50" in feats_all.columns else pd.Series(0.0, index=X_model.index)
    macd_fast = (feats_all.loc[X_model.index, "f_macd"] - feats_all.loc[X_model.index, "f_macd_sig"]) if {"f_macd","f_macd_sig"}.issubset(feats_all.columns) else pd.Series(0.0, index=X_model.index)

    conf_mask_up = (slope_slow > args.trend_sensitivity) & (macd_fast > 0)
    conf_mask_dn = (slope_slow < -args.trend_sensitivity) & (macd_fast < 0)

    results = []
    for thr in np.linspace(0.55, 0.75, 21):
        yhat_buy = (p_up >= thr)
        sig_mask = yhat_buy & conf_mask_up
        n_signals = int(sig_mask.sum())
        if n_signals > 0:
            precision = float(y.loc[sig_mask].sum()) / n_signals
        else:
            precision = 0.0
        sigs_per_week = n_signals / max(1, len(X_model)/bars_per_week)
        results.append((thr, precision, sigs_per_week))

    dfres = pd.DataFrame(results, columns=["threshold","precision","signals_per_week"])
    eligible = dfres[dfres["signals_per_week"] >= args.min_signals_per_week]
    best = (eligible if not eligible.empty else dfres).sort_values(
        ["precision","threshold"], ascending=[False, True]
    ).iloc[0]

    print("Threshold  Precision  Signals/week")
    for _, r in dfres.iterrows():
        print(f"{r.threshold:.2f}       {r.precision:.3f}      {r.signals_per_week:.2f}")
    print("\nSuggested threshold:", f"{best.threshold:.2f}",
          "| Precision≈", f"{best.precision:.3f}",
          "| Signals/week≈", f"{best.signals_per_week:.2f}",
          "| Slow TF:", tf_slow)

if __name__ == "__main__":
    main()
