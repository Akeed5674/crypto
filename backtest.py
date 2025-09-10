# backtest.py — Replay the same logic as signal_once.py on historical bars.
# Outputs precision (win rate), avg R:R, expectancy, signals/week, max DD, etc.
import argparse, os, json, pickle, math
import datetime as dt
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import ccxt

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
except Exception:
    Console = None

# ---------- Helpers (same as signal_once) ----------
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

    ret = close.pct_change().fillna(0.0)
    out["ret1"] = ret
    out["vol20"] = ret.rolling(20).std()

    win=14
    delta = close.diff()
    up = (delta.clip(lower=0)).ewm(alpha=1/win, adjust=False).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1/win, adjust=False).mean()
    rs = up / (down + 1e-12)
    out["rsi14"] = 100 - (100/(1+rs))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd
    out["macd_sig"] = sig

    ma20 = close.rolling(20).mean()
    sd20 = close.rolling(20).std()
    lb = ma20 - 2*sd20
    ub = ma20 + 2*sd20
    out["bb_pos"] = (close - lb) / (ub - lb + 1e-12)
    out["ma20"] = ma20

    ema50 = close.ewm(span=50, adjust=False).mean()
    out["slope50"] = ema50.pct_change().rolling(5).mean()

    out["atr14"] = true_range(high, low, close).rolling(14).mean()

    out = out.replace([np.inf, -np.inf], np.nan)
    out = out.ffill().fillna(0.0)
    return out

def assemble_features(df_fast, df_slow):
    f_fast = ta_block(df_fast).add_prefix("f_")
    s = ta_block(df_slow).add_prefix("s_")
    s = s.reindex(f_fast.index, method="ffill")
    feat = pd.concat([f_fast, s], axis=1)
    feat = feat.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    return feat

def load_model_and_cols(model_path, cols_path):
    model = None; cols = None
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)
    if os.path.exists(cols_path):
        with open(cols_path, "r") as f:
            cols = json.load(f)
    return model, cols

def tf_minutes(tf):
    if tf.endswith("m"): return int(tf[:-1])
    if tf.endswith("h"): return int(tf[:-1]) * 60
    if tf.endswith("d"): return int(tf[:-1]) * 1440
    return 60

# ---------- Strategy logic (mirrors signal_once) ----------
def decide_action(xrow: pd.Series, p_up: float, args) -> Tuple[str, int, List[str], Dict[str, Any]]:
    reasons = []
    p_dn = 1 - p_up
    bb = float(xrow["f_bb_pos"])
    vol = float(xrow["f_vol20"])
    slope_slow = float(xrow["s_slope50"])
    macd_fast = float(xrow["f_macd"] - xrow["f_macd_sig"])
    atr = float(xrow["f_atr14"])
    ma20 = float(xrow.get("f_ma20", np.nan))
    last_close = float(xrow["close"])  # we’ll pass close in

    # regime filters
    if (vol < args.min_vol) or (vol > args.max_vol):
        return ("WAIT", int(round(max(p_up,p_dn)*100)),
                [f"Vol out of band ({vol:.5f})"], {})
    if bb > args.max_bb_dist or bb < (1-args.max_bb_dist):
        return ("WAIT", int(round(max(p_up,p_dn)*100)),
                ["Price too far from mean (Bollinger)"], {})

    up_trend = slope_slow > args.trend_sensitivity
    dn_trend = slope_slow < -args.trend_sensitivity
    macd_up = macd_fast > 0
    macd_dn = macd_fast < 0

    # with-trend
    if p_up >= args.prob_buy and up_trend and macd_up:
        conf = int(round(p_up*100))
        reasons += [f"p_up={conf}%", "trend up", "MACD up"]
        direction = "BUY"
        entry_now = last_close
        target_pull = entry_now - args.pullback_frac * atr
        entry = max(target_pull, ma20) if (not math.isnan(ma20) and entry_now > ma20 and (entry_now-ma20) > 0.2*atr) else entry_now
        entry_type = "pullback" if entry != entry_now else "now"
        tp = entry + args.atr_mult_tp*atr
        sl = entry - args.atr_mult_sl*atr

    elif p_dn >= args.prob_sell and dn_trend and macd_dn:
        conf = int(round(p_dn*100))
        reasons += [f"p_down={conf}%", "trend down", "MACD down"]
        direction = "SELL"
        entry_now = last_close
        target_pull = entry_now + args.pullback_frac * atr
        entry = min(target_pull, ma20) if (not math.isnan(ma20) and entry_now < ma20 and (ma20-entry_now) > 0.2*atr) else entry_now
        entry_type = "pullback" if entry != entry_now else "now"
        tp = entry - args.atr_mult_tp*atr
        sl = entry + args.atr_mult_sl*atr

    # countertrend (optional)
    elif args.allow_countertrend:
        if (not up_trend) and (p_up >= args.countertrend_prob) and macd_up:
            conf = int(round(p_up*100))
            reasons += [f"CT long p_up={conf}%", "MACD up (CT)"]
            direction = "BUY"
            entry = last_close
            entry_type = "now"
            tp = entry + args.ct_atr_mult_tp*atr
            sl = entry - args.ct_atr_mult_sl*atr
        elif (not dn_trend) and (p_dn >= args.countertrend_prob) and macd_dn:
            conf = int(round(p_dn*100))
            reasons += [f"CT short p_down={conf}%", "MACD down (CT)"]
            direction = "SELL"
            entry = last_close
            entry_type = "now"
            tp = entry - args.ct_atr_mult_tp*atr
            sl = entry + args.ct_atr_mult_sl*atr
        else:
            return ("WAIT", int(round(max(p_up,p_dn)*100)), ["Filters not satisfied"], {})
    else:
        return ("WAIT", int(round(max(p_up,p_dn)*100)), ["Filters not satisfied"], {})

    rr = abs((tp - entry) / max(1e-12, (entry - sl)))
    plan = {"direction": direction, "entry": entry, "entry_type": entry_type,
            "tp": tp, "sl": sl, "rr": rr, "atr": atr}
    return (direction, conf, reasons, plan)

def simulate_trade(direction: str, entry: float, tp: float, sl: float,
                   df: pd.DataFrame, start_idx: int, max_bars_hold: int,
                   entry_type: str, pullback_wait: int) -> Dict[str, Any]:
    """
    Walk forward bar by bar after signal bar (index start_idx).
    Entry fill:
      - now: enter at next bar open
      - pullback: wait up to `pullback_wait` bars for touch of entry price
    Exit: TP if hit before SL (BUY uses highs for TP & lows for SL; SELL reversed).
    """
    # enter
    filled = False
    fill_price = None
    fill_bar = None

    # Bars after the signal bar
    for i in range(1, max_bars_hold+1):
        if start_idx + i >= len(df):
            break
        row = df.iloc[start_idx + i]
        o,h,l,c = row["open"], row["high"], row["low"], row["close"]
        if not filled:
            if entry_type == "now":
                fill_price = float(o)
                filled = True
                fill_bar = start_idx + i
            else:
                # pullback: check touch
                if direction == "BUY":
                    if l <= entry:
                        fill_price = float(entry)
                        filled = True
                        fill_bar = start_idx + i
                else:
                    if h >= entry:
                        fill_price = float(entry)
                        filled = True
                        fill_bar = start_idx + i
                if (not filled) and i >= pullback_wait:
                    # consider missed trade
                    return {"taken": False, "reason": "pullback_missed"}
            # continue loop to evaluate exit on same bar if filled via "now"
            if not filled:
                continue

        # exits (first touch wins)
        if direction == "BUY":
            # SL first check for conservative sequencing
            if l <= sl:
                return {"taken": True, "win": False, "bars": i, "exit_price": sl, "fill_price": fill_price}
            if h >= tp:
                return {"taken": True, "win": True, "bars": i, "exit_price": tp, "fill_price": fill_price}
        else:
            if h >= sl:
                return {"taken": True, "win": False, "bars": i, "exit_price": sl, "fill_price": fill_price}
            if l <= tp:
                return {"taken": True, "win": True, "bars": i, "exit_price": tp, "fill_price": fill_price}

    # time exit
    if filled:
        return {"taken": True, "win": False, "bars": max_bars_hold, "exit_price": df.iloc[min(start_idx+max_bars_hold, len(df)-1)]["close"], "fill_price": fill_price, "timeout": True}
    else:
        return {"taken": False, "reason": "no_fill"}

def main():
    ap = argparse.ArgumentParser("Backtest your signal rules")
    ap.add_argument("--symbol", default="BTC/USDT")
    ap.add_argument("--tf_fast", default="1h")
    ap.add_argument("--tf_slow", default="4h")
    ap.add_argument("--candles", type=int, default=8000)
    ap.add_argument("--model", default="models/model.pkl")
    ap.add_argument("--feature_cols", default="models/feature_columns.json")

    # same gates as live
    ap.add_argument("--prob_buy", type=float, default=0.70)
    ap.add_argument("--prob_sell", type=float, default=0.70)
    ap.add_argument("--max_bb_dist", type=float, default=0.80)
    ap.add_argument("--min_vol", type=float, default=0.0008)
    ap.add_argument("--max_vol", type=float, default=0.02)
    ap.add_argument("--trend_sensitivity", type=float, default=1e-5)

    ap.add_argument("--atr_mult_tp", type=float, default=1.5)
    ap.add_argument("--atr_mult_sl", type=float, default=1.0)
    ap.add_argument("--pullback_frac", type=float, default=0.25)

    ap.add_argument("--allow_countertrend", action="store_true")
    ap.add_argument("--countertrend_prob", type=float, default=0.84)
    ap.add_argument("--ct_atr_mult_tp", type=float, default=1.0)
    ap.add_argument("--ct_atr_mult_sl", type=float, default=0.8)

    # backtest-specific
    ap.add_argument("--max_bars_hold", type=int, default=48, help="max holding bars after entry")
    ap.add_argument("--pullback_wait", type=int, default=6, help="bars allowed to wait for pullback fill")
    ap.add_argument("--preview", type=int, default=12, help="print first N trades")
    args = ap.parse_args()

    console = Console() if Console else None

    # data
    ex = ccxt.binance({"enableRateLimit": True})
    df_fast = fetch_ohlcv(ex, args.symbol, args.tf_fast, args.candles)
    df_slow = fetch_ohlcv(ex, args.symbol, args.tf_slow, max(300, args.candles//4))
    feats = assemble_features(df_fast, df_slow)

    # add last_close-compatible column names used in decision
    feats["close"] = df_fast["close"]

    # model
    model, cols = load_model_and_cols(args.model, args.feature_cols)

    # compute probs series
    probs_up = []
    idx = feats.index
    for i in range(len(feats)):
        x = feats.iloc[[i]].copy()
        if model is not None and hasattr(model, "predict_proba"):
            Xm = x.drop(columns=[c for c in ["close"] if c in x.columns]).copy()
            if cols is not None:
                for c in cols:
                    if c not in Xm.columns:
                        Xm[c] = 0.0
                Xm = Xm[cols]
            p_up = float(model.predict_proba(Xm)[:,1][0])
        else:
            # lightweight fallback similar to signal_once
            rsi = float(x["f_rsi14"])
            macd = float(x["f_macd"] - x["f_macd_sig"])
            slope = float(x["s_slope50"])
            score = 0.0
            score += np.tanh(slope*200) * 0.5
            score += ((50 - rsi)/50.0) * 0.25 * -1
            score += np.tanh(macd*200) * 0.25
            p_up = float(np.clip(0.5 + 0.5*np.tanh(score), 0.05, 0.95))
        probs_up.append(p_up)
    feats["p_up"] = probs_up

    # iterate bars, generate signals, simulate trades
    trades = []
    step_min = tf_minutes(args.tf_fast)
    bars_per_week = int((7*24*60)/step_min)

    for i in range(60, len(feats)-args.max_bars_hold-2):  # skip warmup
        x = feats.iloc[i].copy()
        p_up = float(x["p_up"])
        direction, conf, reasons, plan = decide_action(x, p_up, args)
        if direction == "WAIT" or not plan:
            continue

        # simulate forward on raw OHLCV (fast tf)
        sim = simulate_trade(
            direction=plan["direction"],
            entry=plan["entry"],
            tp=plan["tp"],
            sl=plan["sl"],
            df=df_fast[["open","high","low","close"]],
            start_idx=i,
            max_bars_hold=args.max_bars_hold,
            entry_type=plan["entry_type"],
            pullback_wait=args.pullback_wait
        )
        if not sim.get("taken", False):
            continue

        fill = sim["fill_price"]
        exit_px = sim["exit_price"]
        bars_held = sim["bars"]
        ret = (exit_px - fill)/fill if direction=="BUY" else (fill - exit_px)/fill
        trades.append({
            "time": feats.index[i].isoformat(),
            "dir": direction,
            "conf": conf,
            "entry_type": plan["entry_type"],
            "entry": plan["entry"],
            "fill": fill,
            "tp": plan["tp"],
            "sl": plan["sl"],
            "rr": plan["rr"],
            "bars": bars_held,
            "ret": ret,
            "win": bool(sim["win"])
        })

    if len(trades)==0:
        print("No trades generated with current settings. Try lowering --prob_* or widening --max_bb_dist.")
        return

    dfT = pd.DataFrame(trades)
    wins = dfT["win"].mean()
    avg_rr = dfT["rr"].mean()
    avg_ret = dfT["ret"].mean()
    med_ret = dfT["ret"].median()
    avg_bars = dfT["bars"].mean()
    sigs_per_week = len(dfT) / max(1, len(feats)/bars_per_week)

    # equity curve & max DD (assume 1R per trade scaled by ret; simple compounding off)
    eq = (1 + dfT["ret"]).cumprod()
    peak = eq.cummax()
    dd = (eq/peak - 1.0)
    max_dd = dd.min()

    # --- Output ---
    if console:
        tbl = Table(title="Backtest Summary", expand=True)
        tbl.add_column("Trades"); tbl.add_column("Win%"); tbl.add_column("Avg R:R")
        tbl.add_column("Avg Return"); tbl.add_column("Median Ret"); tbl.add_column("Avg Bars")
        tbl.add_column("Signals/wk"); tbl.add_column("Max DD")
        tbl.add_row(
            str(len(dfT)),
            f"{wins*100:.1f}%",
            f"{avg_rr:.2f}",
            f"{avg_ret*100:.2f}%",
            f"{med_ret*100:.2f}%",
            f"{avg_bars:.1f}",
            f"{sigs_per_week:.2f}",
            f"{max_dd*100:.2f}%"
        )
        console.print(tbl)

        # preview a few trades
        prev = dfT.head(args.preview)
        t2 = Table(title=f"First {len(prev)} Trades (preview)", expand=True)
        for col in ["time","dir","conf","entry_type","fill","tp","sl","bars","ret","win"]:
            t2.add_column(col)
        for _, r in prev.iterrows():
            t2.add_row(
                r["time"], r["dir"], str(r["conf"]), r["entry_type"],
                f"{r['fill']:.2f}", f"{r['tp']:.2f}", f"{r['sl']:.2f}",
                str(int(r["bars"])),
                f"{r['ret']*100:.2f}%", "✅" if r["win"] else "❌"
            )
        console.print(t2)
    else:
        print(dfT.head(10).to_string(index=False))
        print("\nTRADES:", len(dfT),
              " | Win%:", f"{wins*100:.1f}%",
              " | AvgR:", f"{avg_rr:.2f}",
              " | AvgRet:", f"{avg_ret*100:.2f}%",
              " | Signals/wk:", f"{sigs_per_week:.2f}",
              " | MaxDD:", f"{max_dd*100:.2f}%")

if __name__ == "__main__":
    main()
