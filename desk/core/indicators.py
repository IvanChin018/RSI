"""Pure pandas/numpy technical indicators. No TA-Lib dependency.

Every function takes/returns pandas objects and is NaN-safe so downstream
agents can filter warm-up periods explicitly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- primary ---
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(1, n + 1, dtype=float)
    return s.rolling(n).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    # Wilder's smoothing
    avg_up = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_dn = down.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = avg_up / avg_dn.replace(0.0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)  # flat series => neutral


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    """Returns DataFrame with columns: plus_di, minus_di, adx."""
    up = df["high"].diff()
    dn = -df["low"].diff()
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr_s = true_range(df).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(
        alpha=1 / n, adjust=False, min_periods=n
    ).mean() / tr_s
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(
        alpha=1 / n, adjust=False, min_periods=n
    ).mean() / tr_s
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx_ = dx.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return pd.DataFrame({"plus_di": plus_di, "minus_di": minus_di, "adx": adx_})


def macd(close: pd.Series, fast: int = 12, slow: int = 26, sig: int = 9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    signal = line.ewm(span=sig, adjust=False).mean()
    return pd.DataFrame({"macd": line, "signal": signal, "hist": line - signal})


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper = mid + k * sd
    lower = mid - k * sd
    width = (upper - lower) / mid
    z = (close - mid) / sd.replace(0.0, np.nan)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_width": width, "bb_z": z}
    )


def donchian(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    high_n = df["high"].rolling(n, min_periods=n).max()
    low_n = df["low"].rolling(n, min_periods=n).min()
    mid = (high_n + low_n) / 2
    return pd.DataFrame({"dc_high": high_n, "dc_low": low_n, "dc_mid": mid})


def stoch(df: pd.DataFrame, k: int = 14, d: int = 3) -> pd.DataFrame:
    ll = df["low"].rolling(k, min_periods=k).min()
    hh = df["high"].rolling(k, min_periods=k).max()
    raw = 100 * (df["close"] - ll) / (hh - ll).replace(0, np.nan)
    sk = raw.rolling(d, min_periods=d).mean()
    sd = sk.rolling(d, min_periods=d).mean()
    return pd.DataFrame({"k": sk, "d": sd})


def obv(df: pd.DataFrame) -> pd.Series:
    direction = np.sign(df["close"].diff()).fillna(0.0)
    return (direction * df["volume"]).cumsum()


def mfi(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    mf = tp * df["volume"]
    pos = mf.where(tp > tp.shift(1), 0.0)
    neg = mf.where(tp < tp.shift(1), 0.0)
    ratio = pos.rolling(n, min_periods=n).sum() / neg.rolling(n, min_periods=n).sum().replace(0, np.nan)
    return 100 - 100 / (1 + ratio)


def roc(close: pd.Series, n: int = 10) -> pd.Series:
    return close.pct_change(n)


def realized_vol(close: pd.Series, window: int = 20, annualize: int = 252) -> pd.Series:
    ret = np.log(close / close.shift(1))
    return ret.rolling(window, min_periods=window).std(ddof=0) * np.sqrt(annualize)


def hist_vol_percentile(volume: pd.Series, n: int = 20) -> pd.Series:
    ma = volume.rolling(n, min_periods=n).mean()
    return volume / ma.replace(0, np.nan)


def slope_pct_per_bar(s: pd.Series, n: int = 20) -> float:
    """OLS slope of the last n points, normalized by level (%/bar)."""
    y = s.dropna().tail(n)
    if len(y) < max(5, n // 2) or y.iloc[-1] == 0:
        return 0.0
    x = np.arange(len(y), dtype=float)
    b = np.polyfit(x, y.values, 1)[0]
    return float(b / abs(y.iloc[-1]))


def chandelier_exit(df: pd.DataFrame, n: int = 22, mult: float = 3.0) -> pd.DataFrame:
    """Long stop = highest high(n) - ATR*mult ; Short stop = lowest low(n) + ATR*mult."""
    a = atr(df, 14)
    long_stop = df["high"].rolling(n, min_periods=n).max() - mult * a
    short_stop = df["low"].rolling(n, min_periods=n).min() + mult * a
    return pd.DataFrame({"ce_long": long_stop, "ce_short": short_stop})


# ------------------------------------------------------------- enrichment ---
def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the full indicator panel used by strategists. Expects OHLCV cols."""
    out = df.copy()
    c, h, l, v = out["close"], out["high"], out["low"], out["volume"]
    for n in (20, 50, 200):
        out[f"sma{n}"] = sma(c, n)
        out[f"ema{n}"] = ema(c, n)
    out["rsi14"] = rsi(c, 14)
    out["atr14"] = atr(out, 14)
    out["atr_pct"] = out["atr14"] / c
    adx_df = adx(out, 14)
    out["adx14"] = adx_df["adx"]
    out["plus_di"] = adx_df["plus_di"]
    out["minus_di"] = adx_df["minus_di"]
    macd_df = macd(c)
    out["macd_hist"] = macd_df["hist"]
    bb = bollinger(c)
    out = pd.concat([out, bb], axis=1)
    dc = donchian(out, 20)
    out = pd.concat([out, dc], axis=1)
    st = stoch(out)
    out["stoch_k"] = st["k"]
    out["obv"] = obv(out)
    out["obv_slope"] = out["obv"].diff(10)
    out["mfi14"] = mfi(out, 14)
    out["roc5"] = roc(c, 5)
    out["roc20"] = roc(c, 20)
    out["roc60"] = roc(c, 60)
    out["rvol20"] = realized_vol(c, 20)
    out["vol_ratio"] = hist_vol_percentile(v, 20)
    out["dist_sma200_pct"] = c / out["sma200"] - 1.0
    out["dollar_vol20"] = (c * v).rolling(20, min_periods=20).mean()
    return out
