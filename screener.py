import io
import json
import math
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ── Configuration (Hardcoded Market-Cap Rule) ────────────────────────────────
MIN_MCAP_CR = 500
MAX_MCAP_CR = 50000
MIN_PRICE = 20.0
BATCH_SIZE = 150
IST = timezone(timedelta(hours=5, minutes=30))
SYMBOLS_CACHE_FILE = "nse_symbols.json"
OUT_FILE = "data.json"


def sanitize_json(obj):
    """Recursively replace NaN/Inf floats with None so json.dump emits valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


def get_all_nse_symbols():
    """Download official NSE equity list with session cookies + local cache fallback."""
    urls = [
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/html,application/xhtml+xml,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.nseindia.com/",
    }
    session = requests.Session()
    session.headers.update(headers)
    try:
        session.get("https://www.nseindia.com", timeout=15)
    except Exception:
        pass

    for url in urls:
        try:
            resp = session.get(url, timeout=30)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            df.columns = [c.strip().upper() for c in df.columns]
            if "SERIES" in df.columns:
                df = df[df["SERIES"].str.strip() == "EQ"]
            symbols = [f"{s.strip()}.NS" for s in df["SYMBOL"].dropna().unique()]
            if len(symbols) > 500:
                print(f"Loaded {len(symbols)} NSE EQ symbols from NSE.")
                with open(SYMBOLS_CACHE_FILE, "w", encoding="utf-8") as f:
                    json.dump(symbols, f)
                return symbols
        except Exception as e:
            print(f"Source failed ({url}): {e}")

    if os.path.exists(SYMBOLS_CACHE_FILE):
        with open(SYMBOLS_CACHE_FILE, "r", encoding="utf-8") as f:
            symbols = json.load(f)
        if len(symbols) > 500:
            print(f"Loaded {len(symbols)} NSE EQ symbols from cached {SYMBOLS_CACHE_FILE}.")
            return symbols

    raise RuntimeError("Could not download NSE equity symbol list.")


def resample_ohlc(df, rule):
    """Resample daily OHLCV into Weekly ('W-FRI') or Monthly ('ME') bars."""
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    return df.resample(rule).agg(agg).dropna(how="all")


def fetch_nse_benchmark():
    """Fetch 5y daily/weekly/monthly OHLC close map, preferring Nifty 500 / broad NSE indexes."""
    candidates = [
        "^CRSLDX",
        "^CNX500",
        "^NSEMDCP100",
        "^CNXSC",
        "NIFTYSMLCAP100.NS",
        "^NSEI",
    ]
    for ticker in candidates:
        try:
            df = yf.download(ticker, period="5y", interval="1d", auto_adjust=True, progress=False)
            if df is None or df.empty or len(df) < 100:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close"])
            d_map = {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in df.iterrows()}
            w_df = resample_ohlc(df, "W-FRI")
            w_map = {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in w_df.iterrows()}
            m_df = resample_ohlc(df, "ME")
            m_map = {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in m_df.iterrows()}
            print(f"Loaded NSE benchmark ({ticker}): {len(d_map)} daily bars, {len(w_map)} weekly bars.")
            return {"symbol": ticker, "d": d_map, "w": w_map, "m": m_map}
        except Exception as e:
            print(f"Benchmark fetch failed ({ticker}): {e}")
    return {"symbol": "unavailable", "d": {}, "w": {}, "m": {}}


def append_today_bar_if_missing(sdf, ticker_obj):
    """If today's IST trading candle isn't in 5y history yet, fetch latest 5d/1d bar or fast_info."""
    try:
        now_ist = datetime.now(IST)
        if now_ist.weekday() >= 5:
            return sdf
        today_str = now_ist.strftime("%Y-%m-%d")
        last_bar_str = pd.Timestamp(sdf.index[-1]).strftime("%Y-%m-%d")
        if last_bar_str >= today_str:
            return sdf

        recent = ticker_obj.history(period="5d", interval="1d", auto_adjust=True)
        if recent is not None and not recent.empty:
            r_last_idx = pd.Timestamp(recent.index[-1])
            r_date_str = r_last_idx.strftime("%Y-%m-%d")
            if r_date_str > last_bar_str:
                row = recent.iloc[-1]
                if pd.notna(row["Open"]) and pd.notna(row["High"]) and pd.notna(row["Low"]) and pd.notna(row["Close"]):
                    new_idx = pd.Timestamp(r_date_str)
                    if sdf.index.tz is not None:
                        new_idx = new_idx.tz_localize(sdf.index.tz)
                    sdf.loc[new_idx] = {
                        "Open": float(row["Open"]),
                        "High": float(row["High"]),
                        "Low": float(row["Low"]),
                        "Close": float(row["Close"]),
                        "Volume": float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0,
                    }
                    return sdf.sort_index()

        fi = ticker_obj.fast_info
        last_p = fi.get("lastPrice") or fi.get("regularMarketPrice")
        open_p = fi.get("open") or last_p
        high_p = fi.get("dayHigh") or last_p
        low_p = fi.get("dayLow") or last_p
        vol = fi.get("lastVolume") or 0
        prev_close = float(sdf["Close"].iloc[-1])

        if last_p and open_p and high_p and low_p:
            if abs(float(last_p) - prev_close) > 1e-4 or abs(float(open_p) - prev_close) > 1e-4:
                new_idx = pd.Timestamp(today_str)
                if sdf.index.tz is not None:
                    new_idx = new_idx.tz_localize(sdf.index.tz)
                sdf.loc[new_idx] = {
                    "Open": float(open_p),
                    "High": float(max(high_p, open_p, last_p)),
                    "Low": float(min(low_p, open_p, last_p)),
                    "Close": float(last_p),
                    "Volume": float(vol),
                }
                sdf = sdf.sort_index()
    except Exception:
        pass
    return sdf


def calc_rsi(series, period=14):
    """Standard Wilder's RSI(14)."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def check_comp_mom_macd_cross(w_df, bench_w_map, lookback_weeks=5):
    """
    WEEKLY chart scan:
      1) On the latest weekly bar, MACD(12,26,9) line is above Signal line.
      2) Within the past 30 days (last 5 weekly bars), the normalized Comparative Momentum
         diff line (EMA20(ratio) - EMA5(EMA20(ratio))) crossed above the normalized MACD line.
    """
    if not bench_w_map or len(w_df) < 40:
        return False, None

    closes = w_df["Close"].astype(float)
    dates = [pd.Timestamp(idx).strftime("%Y-%m-%d") for idx in w_df.index]

    ratios = []
    last_b = None
    for c, d in zip(closes.values, dates):
        if d in bench_w_map and bench_w_map[d] > 0:
            last_b = bench_w_map[d]
        ratios.append(c / last_b if (last_b and last_b > 0) else np.nan)
    ratio_s = pd.Series(ratios, index=w_df.index).dropna()
    if len(ratio_s) < 30:
        return False, None

    ema20_r = ratio_s.ewm(span=20, adjust=False).mean()
    ema5_e20 = ema20_r.ewm(span=5, adjust=False).mean()
    diff_s = ema20_r - ema5_e20

    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd_s = ema12 - ema26
    sig_s = macd_s.ewm(span=9, adjust=False).mean()

    aligned = pd.DataFrame({"diff": diff_s, "macd": macd_s, "sig": sig_s}).dropna().tail(60)
    if len(aligned) < lookback_weeks + 2:
        return False, None

    latest_diff = float(aligned["diff"].iloc[-1])
    if float(aligned["macd"].iloc[-1]) <= float(aligned["sig"].iloc[-1]):
        return False, round(latest_diff, 6)

    d_min, d_max = aligned["diff"].min(), aligned["diff"].max()
    m_min, m_max = aligned["macd"].min(), aligned["macd"].max()
    if (d_max - d_min) == 0 or (m_max - m_min) == 0:
        return False, round(latest_diff, 6)

    d_norm = (aligned["diff"] - d_min) / (d_max - d_min)
    m_norm = (aligned["macd"] - m_min) / (m_max - m_min)

    crossed_up = any(
        (d_norm.iloc[k - 1] <= m_norm.iloc[k - 1]) and (d_norm.iloc[k] > m_norm.iloc[k])
        for k in range(-lookback_weeks, 0)
    )
    return bool(crossed_up), round(latest_diff, 6)


def format_candles(df, limit=500):
    """Convert OHLCV dataframe into Lightweight Charts JSON format, skipping NaN OHLC bars."""
    sub = df.tail(limit)
    out = []
    for idx, row in sub.iterrows():
        o, h, l, c = row["Open"], row["High"], row["Low"], row["Close"]
        if not (pd.notna(o) and pd.notna(h) and pd.notna(l) and pd.notna(c)):
            continue
        vol = int(row["Volume"]) if ("Volume" in row and pd.notna(row["Volume"])) else 0
        out.append({
            "time": idx.strftime("%Y-%m-%d"),
            "open": round(float(o), 2),
            "high": round(float(h), 2),
            "low": round(float(l), 2),
            "close": round(float(c), 2),
            "volume": vol,
        })
    return out


def calc_growth(curr, base):
    """Compute % growth safely; flag loss-to-profit turnarounds."""
    if pd.isna(curr) or pd.isna(base):
        return None
    if base <= 0:
        return "Turnaround" if curr > 0 else None
    return round(((curr - base) / abs(base)) * 100, 1)


def extract_quarterly_metrics(ticker_obj):
    """Extract EPS growth, Revenue growth, and Net Margin % for the past 3 quarters."""
    try:
        q_df = ticker_obj.quarterly_income_stmt
        if q_df is None or q_df.empty:
            return []

        cols = sorted(list(q_df.columns), reverse=True)
        q_df = q_df[cols]

        def get_row(candidates):
            for name in candidates:
                if name in q_df.index:
                    return pd.to_numeric(q_df.loc[name], errors="coerce")
            return None

        rev_s = get_row(["Total Revenue", "Operating Revenue"])
        ni_s = get_row(["Net Income", "Net Income Common Stockholders", "Net Income Continuous Operations"])
        eps_s = get_row(["Diluted EPS", "Basic EPS"])

        out = []
        n_cols = len(cols)
        for i in range(min(3, n_cols)):
            q_label = pd.Timestamp(cols[i]).strftime("%b '%y")

            net_margin = None
            if rev_s is not None and ni_s is not None:
                r_val, ni_val = rev_s.iloc[i], ni_s.iloc[i]
                if pd.notna(r_val) and pd.notna(ni_val) and r_val > 0:
                    net_margin = round((ni_val / r_val) * 100, 1)

            if i + 4 < n_cols:
                cmp_idx, basis = i + 4, "YoY"
            elif i + 1 < n_cols:
                cmp_idx, basis = i + 1, "QoQ"
            else:
                cmp_idx, basis = None, None

            rev_g = calc_growth(rev_s.iloc[i], rev_s.iloc[cmp_idx]) if (rev_s is not None and cmp_idx is not None) else None
            eps_g = calc_growth(eps_s.iloc[i], eps_s.iloc[cmp_idx]) if (eps_s is not None and cmp_idx is not None) else None

            out.append({
                "q": q_label,
                "basis": basis,
                "eps_g": eps_g,
                "rev_g": rev_g,
                "margin": net_margin,
            })
        return out
    except Exception:
        return []


def fetch_fundamentals_and_refresh(ticker_ns, daily_df):
    """Refresh today's candle if needed, enforce 500-50000 Cr MCap rule, and pull fundamentals."""
    try:
        t = yf.Ticker(ticker_ns)
        daily_df = append_today_bar_if_missing(daily_df, t)
        info = t.info or {}

        mcap_inr = info.get("marketCap")
        if not mcap_inr:
            return None, daily_df
        mcap_cr = float(mcap_inr) / 1e7

        if mcap_cr < MIN_MCAP_CR or mcap_cr > MAX_MCAP_CR:
            return None, daily_df

        roce = info.get("returnOnEquity")
        if roce is not None and math.isfinite(float(roce)):
            roce = round(float(roce) * 100, 2)
        else:
            roce = None

        pb = info.get("priceToBook")
        ps = info.get("priceToSalesTrailing12Months")
        pe = info.get("trailingPE")
        rev_growth = info.get("revenueGrowth")
        de = info.get("debtToEquity")
        quarters = extract_quarterly_metrics(t)
        sector = info.get("sector") or "Other"
        industry = info.get("industry") or sector

        return {
            "name": info.get("shortName") or ticker_ns.replace(".NS", ""),
            "sector": sector,
            "industry": industry,
            "mcap_cr": round(mcap_cr, 1),
            "pb": round(pb, 2) if isinstance(pb, (int, float)) and pb > 0 else None,
            "roce": roce,
            "ps": round(ps, 2) if isinstance(ps, (int, float)) and ps > 0 else None,
            "sales_growth": round(rev_growth * 100, 2) if isinstance(rev_growth, (int, float)) else None,
            "pe": round(pe, 2) if isinstance(pe, (int, float)) and pe > 0 else None,
            "de": round(de / 100, 2) if isinstance(de, (int, float)) else None,
            "quarters": quarters,
        }, daily_df
    except Exception:
        return None, daily_df


def score_and_rank(records):
    """Apply weighted percentile ranking formula."""
    if not records:
        return []
    df = pd.DataFrame(records)

    p_pb = ((1 - df["pb"].rank(pct=True)) * 100).fillna(50.0)
    p_roce = (df["roce"].rank(pct=True) * 100).fillna(50.0)
    p_ps = ((1 - df["ps"].rank(pct=True)) * 100).fillna(50.0)
    p_down = ((1 - df["down_pct"].rank(pct=True)) * 100).fillna(50.0)
    p_sales = (df["sales_growth"].rank(pct=True) * 100).fillna(50.0)
    p_pe = ((1 - df["pe"].rank(pct=True)) * 100).fillna(50.0)
    p_de = ((1 - df["de"].rank(pct=True)) * 100).fillna(50.0)

    df["score"] = (
        0.20 * p_pb
        + 0.20 * p_roce
        + 0.20 * p_ps
        + 0.15 * p_down
        + 0.10 * p_sales
        + 0.10 * p_pe
        + 0.05 * p_de
    ).round(1)

    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df.replace({np.nan: None}).to_dict(orient="records")


def main():
    symbols = get_all_nse_symbols()
    benchmark = fetch_nse_benchmark()

    raw_dfs = {}
    candidates = set()

    for i in range(0, len(symbols), BATCH_SIZE):
        batch = symbols[i : i + BATCH_SIZE]
        print(f"Scanning batch {i // BATCH_SIZE + 1} ({len(batch)} stocks)...")
        try:
            raw = yf.download(
                batch,
                period="5y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception as e:
            print(f"Batch error: {e}")
            continue

        for sym in batch:
            try:
                sdf = raw[sym].dropna(subset=["Close"]).copy() if len(batch) > 1 else raw.dropna(subset=["Close"]).copy()
                if len(sdf) < 200:
                    continue
                last_close = float(sdf["Close"].iloc[-1])
                if last_close < MIN_PRICE * 0.9:
                    continue

                high_52w = float(sdf["High"].tail(252).max())
                near_52w = last_close > (0.76 * high_52w)

                w_df = resample_ohlc(sdf, "W-FRI")
                w_rsi = calc_rsi(w_df["Close"], 14)
                near_weekly = len(w_rsi) >= 2 and w_rsi.iloc[-1] > 56

                m_df = resample_ohlc(sdf, "ME")
                m_rsi = calc_rsi(m_df["Close"], 14)
                near_monthly = len(m_rsi) >= 2 and m_rsi.iloc[-1] > 56

                near_cm_macd, _ = check_comp_mom_macd_cross(w_df, benchmark["w"], lookback_weeks=5)

                if near_monthly or near_weekly or near_52w or near_cm_macd:
                    clean_sym = sym.replace(".NS", "")
                    candidates.add(clean_sym)
                    raw_dfs[clean_sym] = (sym, sdf)
            except Exception:
                continue

    print(f"Refreshing today's session bars & fundamentals for {len(candidates)} candidate stocks...")
    passed = {"monthly_rsi": [], "weekly_rsi": [], "high_52w": [], "cm_macd": []}
    tech_cache = {}
    fund_map = {}

    for clean_sym in sorted(candidates):
        ticker_ns, sdf = raw_dfs[clean_sym]
        f, sdf = fetch_fundamentals_and_refresh(ticker_ns, sdf)
        if not f:
            time.sleep(0.1)
            continue

        last_close = float(sdf["Close"].iloc[-1])
        if last_close < MIN_PRICE:
            continue

        high_52w = float(sdf["High"].tail(252).max())
        down_pct = round(((high_52w - last_close) / high_52w) * 100, 2)
        in_mcap_band = (
            MIN_MCAP_CR <= f["mcap_cr"] <= MAX_MCAP_CR
            and (f["roce"] is not None and f["roce"] > 0)
        )

        hit_52w = in_mcap_band and (last_close > (0.80 * high_52w))

        w_df = resample_ohlc(sdf, "W-FRI")
        w_rsi = calc_rsi(w_df["Close"], 14)
        hit_weekly = in_mcap_band and (len(w_rsi) >= 2 and w_rsi.iloc[-1] > 60 and w_rsi.iloc[-2] <= 60)

        m_df = resample_ohlc(sdf, "ME")
        m_rsi = calc_rsi(m_df["Close"], 14)
        hit_monthly = in_mcap_band and (len(m_rsi) >= 2 and m_rsi.iloc[-1] > 60 and m_rsi.iloc[-2] <= 60)

        hit_cm_macd, cm_diff = check_comp_mom_macd_cross(w_df, benchmark["w"], lookback_weeks=5)

        if hit_monthly or hit_weekly or hit_52w or hit_cm_macd:
            if hit_monthly:
                passed["monthly_rsi"].append(clean_sym)
            if hit_weekly:
                passed["weekly_rsi"].append(clean_sym)
            if hit_52w:
                passed["high_52w"].append(clean_sym)
            if hit_cm_macd:
                passed["cm_macd"].append(clean_sym)

            fund_map[clean_sym] = f
            tech_cache[clean_sym] = {
                "symbol": clean_sym,
                "cmp": round(last_close, 2),
                "down_pct": down_pct,
                "rsi_w": round(float(w_rsi.iloc[-1]), 1) if len(w_rsi) and pd.notna(w_rsi.iloc[-1]) else None,
                "rsi_m": round(float(m_rsi.iloc[-1]), 1) if len(m_rsi) and pd.notna(m_rsi.iloc[-1]) else None,
                "cm_diff": cm_diff,
                "candles_d": format_candles(sdf, 500),
                "candles_w": format_candles(w_df, 260),
                "candles_m": format_candles(m_df, 120),
            }
        time.sleep(0.12)

    charts = {}
    screens_out = {}
    for key, sym_list in passed.items():
        rows = []
        for sym in sym_list:
            if sym in fund_map:
                t = tech_cache[sym]
                row = {
                    "symbol": sym,
                    "cmp": t["cmp"],
                    "down_pct": t["down_pct"],
                    "rsi_w": t["rsi_w"],
                    "rsi_m": t["rsi_m"],
                    "cm_diff": t.get("cm_diff"),
                    **fund_map[sym],
                }
                rows.append(row)
                if sym not in charts:
                    charts[sym] = {
                        "d": t["candles_d"],
                        "w": t["candles_w"],
                        "m": t["candles_m"],
                    }
        screens_out[key] = score_and_rank(rows)

    counts = {k: len(v) for k, v in screens_out.items()}
    print(f"NSE benchmark: {benchmark['symbol']} | Screen counts: {counts}")
    if sum(counts.values()) == 0:
        raise RuntimeError(f"All NSE screens empty ({counts}); preserving existing {OUT_FILE}.")

    payload = {
        "updated_at": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "benchmark": benchmark,
        "screens": screens_out,
        "charts": charts,
    }

    clean_payload = sanitize_json(payload)
    tmp_path = OUT_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(clean_payload, f, separators=(",", ":"), allow_nan=False)
    os.replace(tmp_path, OUT_FILE)
    print(f"Saved {OUT_FILE} successfully.")


if __name__ == "__main__":
    main()
