# signal_once.py — Always prints a trade plan.
# Modes:
#   precision (spot/swing): with-trend only, stricter gates -> fewer but cleaner calls.
#   futures   (scalp): always gives a plan (best-side), tighter TP/SL; mark clearly as FUTURES.
import argparse, os, json, pickle, csv, math, datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import ccxt

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

# ----------------------------
# Data helpers
# ----------------------------
def fetch_ohlcv(ex, symbol, timeframe, limit):
    raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["ts","open","high","low","close","volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df.set_index("ts")

def true_range(high, low, close):
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr

def ta_block(df):
    out = pd.DataFrame(index=df.index)
    close = df["close"].astype(float)
    high  = df["high"].astype(float)
    low   = df["low"].astype(float)

    # Returns & vol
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

    # Bollinger pos (20,2)
    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    lb = ma20 - 2*sd20
    ub = ma20 + 2*sd20
    out["bb_pos"] = (close - lb) / (ub - lb + 1e-12)
    out["ma20"]   = ma20

    # Slow trend proxy
    ema50 = close.ewm(span=50, adjust=False).mean()
    out["slope50"] = ema50.pct_change().rolling(5).mean()

    # ATR14 (price units)
    out["atr14"] = true_range(high, low, close).rolling(14).mean()

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.ffill().fillna(0.0)
    return out

def assemble_features(df_fast, df_slow):
    f = ta_block(df_fast).add_prefix("f_")
    s = ta_block(df_slow).add_prefix("s_").reindex(f.index, method="ffill")
    feat = pd.concat([f, s], axis=1)
    feat = feat.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return feat

def tf_minutes(tf):
    if tf.endswith("m"): return int(tf[:-1])
    if tf.endswith("h"): return int(tf[:-1]) * 60
    if tf.endswith("d"): return int(tf[:-1]) * 1440
    return 60

# ----------------------------
# Model helpers
# ----------------------------
def load_model_and_cols(model_path, cols_path):
    model = None; cols = None
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    if os.path.exists(cols_path):
        with open(cols_path, "r") as f:
            cols = json.load(f)
    return model, cols

def proba_from_fallback(xrow):
    # simple, conservative pseudo-probability
    rsi = float(xrow["f_rsi14"])
    macd = float(xrow["f_macd"] - xrow["f_macd_sig"])
    slope = float(xrow["s_slope50"])
    score = 0.0
    score += np.tanh(slope*200) * 0.5
    score += ((50 - rsi)/50.0) * 0.25 * -1
    score += np.tanh(macd*200) * 0.25
    p_up = 0.5 + 0.5*np.tanh(score)
    return float(np.clip(p_up, 0.05, 0.95))

# ----------------------------
# Core decision
# ----------------------------
def with_trend_plan(last_close, ma20, atr, direction, pullback_frac, atr_tp, atr_sl):
    if direction == "BUY":
        entry_now = last_close
        target_pull = entry_now - pullback_frac * atr
        if (ma20 is not None) and (entry_now > ma20) and ((entry_now - ma20) > 0.2*atr):
            entry = max(target_pull, ma20); etype="pullback"
        else:
            entry = entry_now; etype="now"
        tp = entry + atr_tp * atr
        sl = entry - atr_sl * atr
    else:
        entry_now = last_close
        target_pull = entry_now + pullback_frac * atr
        if (ma20 is not None) and (entry_now < ma20) and ((ma20 - entry_now) > 0.2*atr):
            entry = min(target_pull, ma20); etype="pullback"
        else:
            entry = entry_now; etype="now"
        tp = entry - atr_tp * atr
        sl = entry + atr_sl * atr
    rr = abs((tp - entry) / max(1e-12, (entry - sl)))
    dist = abs(tp - entry)
    return entry, etype, tp, sl, rr, dist

def make_call(xrow, p_up, args):
    """
    Returns tuple: (trade_type, action, conf, reasons, plan_dict)
    trade_type: 'Spot Long', 'Futures Long', 'Futures Short'
    action: BUY/SELL (for futures short we still show 'SELL')
    plan: {entry, entry_type, tp, sl, rr, bars_to_tp}
    """
    reasons=[]
    p_dn = 1 - p_up
    last_close = float(xrow["last_close"])
    bb = float(xrow["f_bb_pos"])
    vol = float(xrow["f_vol20"])
    slope = float(xrow["s_slope50"])
    macd_fast = float(xrow["f_macd"] - xrow["f_macd_sig"])
    atr = float(xrow["f_atr14"])
    ma20 = float(xrow["f_ma20"]) if "f_ma20" in xrow else None

    # Trend & momentum flags
    up_trend = slope >  args.trend_sensitivity
    dn_trend = slope < -args.trend_sensitivity
    macd_up  = macd_fast > 0
    macd_dn  = macd_fast < 0

    # Regime diagnostics
    regime_ok = (args.min_vol <= vol <= args.max_vol) and (1-args.max_bb_dist <= bb <= args.max_bb_dist)

    # ---------- PRECISION MODE ----------
    if args.mode == "precision":
        if not regime_ok:
            return ("Spot Long", "WAIT", int(round(max(p_up,p_dn)*100)), ["Regime filters failed"], None)
        if p_up >= args.prob_buy and up_trend and macd_up:
            entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "BUY",
                                                             args.pullback_frac, args.atr_mult_tp, args.atr_mult_sl)
            bars = dist / max(atr,1e-8)
            reasons += [f"p_up={p_up:.2f}", "Slow trend up", "MACD up"]
            return ("Spot Long","BUY", int(round(p_up*100)), reasons,
                    {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})
        if p_dn >= args.prob_sell and dn_trend and macd_dn:
            entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "SELL",
                                                             args.pullback_frac, args.atr_mult_tp, args.atr_mult_sl)
            bars = dist / max(atr,1e-8)
            reasons += [f"p_down={p_dn:.2f}", "Slow trend down", "MACD down"]
            return ("Spot Long","SELL", int(round(p_dn*100)), reasons,
                    {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})
        return ("Spot Long","WAIT", int(round(max(p_up,p_dn)*100)),
                ["No with-trend setup at current thresholds"], None)

    # ---------- FUTURES MODE (always propose a side) ----------
    # Pick best side by probability and momentum sign
    prefer_long = (p_up >= p_dn and macd_up) or (up_trend and macd_up)
    prefer_short= (p_dn >  p_up and macd_dn) or (dn_trend and macd_dn)

    if prefer_long and (regime_ok or args.ignore_regime_for_futures):
        # tighter targets for scalp
        entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "BUY",
                                                         args.ct_pullback_frac, args.ct_atr_mult_tp, args.ct_atr_mult_sl)
        bars = dist / max(atr,1e-8)
        reasons += [f"Futures LONG (p_up={p_up:.2f})", f"trend={'up' if up_trend else 'flat/down'}",
                    f"MACD={'up' if macd_up else 'down'}", f"regime={'OK' if regime_ok else 'loose'}"]
        return ("Futures Long","BUY", int(round(p_up*100)), reasons,
                {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})

    if prefer_short and (regime_ok or args.ignore_regime_for_futures):
        entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "SELL",
                                                         args.ct_pullback_frac, args.ct_atr_mult_tp, args.ct_atr_mult_sl)
        bars = dist / max(atr,1e-8)
        reasons += [f"Futures SHORT (p_dn={p_dn:.2f})", f"trend={'down' if dn_trend else 'flat/up'}",
                    f"MACD={'down' if macd_dn else 'up'}", f"regime={'OK' if regime_ok else 'loose'}"]
        return ("Futures Short","SELL", int(round(p_dn*100)), reasons,
                {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})

    # fallback: choose higher probability side anyway (explicitly mark as weak)
    if p_up >= p_dn:
        entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "BUY",
                                                         args.ct_pullback_frac, args.ct_atr_mult_tp, args.ct_atr_mult_sl)
        bars = dist / max(atr,1e-8)
        reasons += [f"Weak LONG (p_up={p_up:.2f})", "Filters not ideal"]
        return ("Futures Long","BUY", int(round(p_up*100)), reasons,
                {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})
    else:
        entry, etype, tp, sl, rr, dist = with_trend_plan(last_close, ma20, atr, "SELL",
                                                         args.ct_pullback_frac, args.ct_atr_mult_tp, args.ct_atr_mult_sl)
        bars = dist / max(atr,1e-8)
        reasons += [f"Weak SHORT (p_dn={p_dn:.2f})", "Filters not ideal"]
        return ("Futures Short","SELL", int(round(p_dn*100)), reasons,
                {"entry":entry,"entry_type":etype,"tp":tp,"sl":sl,"rr":rr,"bars_to_tp":bars})

# ----------------------------
# Logging
# ----------------------------
def maybe_log(path, row):
    if not path: return
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row)

# ----------------------------
# Main
# ----------------------------
def main():
    ap = argparse.ArgumentParser("Signal with clear entry/TP/SL every time")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--tf_fast", default="1h")
    ap.add_argument("--tf_slow", default="4h")
    ap.add_argument("--candles", type=int, default=600)

    ap.add_argument("--model", default="models/model.pkl")
    ap.add_argument("--feature_cols", default="models/feature_columns.json")

    # Modes
    ap.add_argument("--mode", choices=["precision","futures"], default="precision",
                    help="precision = stricter with-trend spot/swing; futures = scalp, always propose a plan")
    ap.add_argument("--ignore_regime_for_futures", action="store_true",
                    help="If set, futures mode can give a plan even when regime filters fail")

    # Precision gates
    ap.add_argument("--prob_buy", type=float, default=0.70)
    ap.add_argument("--prob_sell", type=float, default=0.70)
    ap.add_argument("--max_bb_dist", type=float, default=0.80)
    ap.add_argument("--min_vol", type=float, default=0.0008)
    ap.add_argument("--max_vol", type=float, default=0.02)
    ap.add_argument("--trend_sensitivity", type=float, default=1e-5)

    # Spot/swing risk
    ap.add_argument("--atr_mult_tp", type=float, default=1.5)
    ap.add_argument("--atr_mult_sl", type=float, default=1.0)
    ap.add_argument("--pullback_frac", type=float, default=0.25)

    # Futures/scalp risk (tighter)
    ap.add_argument("--ct_atr_mult_tp", type=float, default=0.9)
    ap.add_argument("--ct_atr_mult_sl", type=float, default=0.7)
    ap.add_argument("--ct_pullback_frac", type=float, default=0.20)

    # Output
    ap.add_argument("--tz", default="Asia/Colombo")
    ap.add_argument("--log", default="")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    ex = ccxt.binance({"enableRateLimit": True})
    df_fast = fetch_ohlcv(ex, args.symbol, args.tf_fast, args.candles)
    df_slow = fetch_ohlcv(ex, args.symbol, args.tf_slow, max(300, args.candles//4))
    feats = assemble_features(df_fast, df_slow)

    x = feats.iloc[[-1]].copy()
    last_close = float(df_fast["close"].iloc[-1])
    x["last_close"] = last_close

    model, cols = load_model_and_cols(args.model, args.feature_cols)
    source = "fallback"
    if model is not None and hasattr(model, "predict_proba"):
        Xm = x.drop(columns=["last_close"]).copy()
        if cols is not None:
            for c in cols:
                if c not in Xm.columns: Xm[c] = 0.0
            Xm = Xm[cols]
        p_up = float(model.predict_proba(Xm)[:,1][0])
        source = "model"
    else:
        p_up = proba_from_fallback(x.iloc[0])

    trade_type, action, conf, reasons, plan = make_call(x.iloc[0], p_up, args)

    # Times
    now_utc = dt.datetime.now(dt.timezone.utc)
    try:
        local_tz = ZoneInfo(args.tz)
    except Exception:
        local_tz = ZoneInfo("Asia/Colombo")
    now_local = now_utc.astimezone(local_tz)

    # Trend/momentum summary
    slope = float(x.iloc[0]["s_slope50"])
    macd_fast = float(x.iloc[0]["f_macd"] - x.iloc[0]["f_macd_sig"])
    trend_text = "Uptrend" if slope > args.trend_sensitivity else ("Downtrend" if slope < -args.trend_sensitivity else "Sideways")
    mom_text   = "Up" if macd_fast > 0 else ("Down" if macd_fast < 0 else "Flat")

    # -------- pretty table --------
    tbl = Table(title="Crypto Signal (Local & UTC)", expand=True)
    for col in ["Local Time","UTC","Symbol","TF","Trade Type","Regime","Momentum","Action","Conf","Entry","TP","SL","R:R","ETA→TP"]:
        tbl.add_column(col)

    entry_str = tp_str = sl_str = rr_str = eta_str = "-"
    if plan:
        entry_str = f"{plan['entry_type'].upper()} @ {plan['entry']:.2f}"
        tp_str = f"{plan['tp']:.2f}"
        sl_str = f"{plan['sl']:.2f}"
        rr_str = f"{plan['rr']:.2f}"
        eta_str = f"~{tf_minutes(args.tf_fast)*plan['bars_to_tp']:.0f}m"

    tbl.add_row(
        now_local.strftime('%Y-%m-%d %H:%M:%S %Z'),
        now_utc.strftime('%Y-%m-%d %H:%M:%S UTC'),
        args.symbol, args.tf_fast,
        trade_type,
        f"{trend_text} ({slope:.6f})",
        f"{mom_text} ({macd_fast:.6f})",
        action, f"{conf}/100",
        entry_str, tp_str, sl_str, rr_str, eta_str
    )
    console.print(tbl)
    console.print(Panel.fit("\n".join(f"• {r}" for r in reasons) or "—", title="Reasons"))

    # Log
    row = {
        "time_utc": now_utc.isoformat(),
        "time_local": now_local.strftime('%Y-%m-%d %H:%M:%S %Z'),
        "symbol": args.symbol, "tf_fast": args.tf_fast,
        "price": last_close, "source": source,
        "trade_type": trade_type, "action": action, "confidence": conf,
        "trend": trend_text, "momentum": mom_text, "reasons": "; ".join(reasons)
    }
    if plan:
        row.update({"entry_type": plan["entry_type"], "entry": plan["entry"],
                    "tp": plan["tp"], "sl": plan["sl"], "rr": plan["rr"],
                    "eta_mins": tf_minutes(args.tf_fast)*plan["bars_to_tp"]})
    if args.log: maybe_log(args.log, row)

    # Practical note (risk)
    console.print(Panel.fit(
        "[b]Note[/b]: Futures plans assume small, tight stops. Size conservatively (risk a fixed amount per trade). "
        "Past data doesn’t guarantee future results.", title="Risk"
    ))

if __name__ == "__main__":
    main()
