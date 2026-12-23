import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ── Configuration ─────────────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))
MF_LIST_URL = "https://api.mfapi.in/mf"
MF_DETAIL_URL = "https://api.mfapi.in/mf/{code}"
BENCHMARK_TICKER = "^NSEI"  # Nifty 50 as the common MF benchmark
RISK_FREE_RATE = 0.065      # 6.5% annual risk-free rate for Sharpe ratio
MAX_WORKERS = 10            # Polite concurrency for mfapi.in
MIN_HISTORY_DAYS = 250      # Need ~1Y+ of daily NAV history


def get_direct_growth_schemes():
    """Fetch all mutual fund schemes from mfapi.in and keep Direct Plan - Growth only."""
    resp = requests.get(MF_LIST_URL, timeout=30)
    resp.raise_for_status()
    all_schemes = resp.json()

    filtered = []
    for s in all_schemes:
        name = (s.get("schemeName") or "").strip()
        n_low = name.lower()
        if "direct" not in n_low or "growth" not in n_low:
            continue
        bad_words = [
            "idcw", "dividend", "bonus", "regular", "fmp", "fixed maturity",
            "liquid", "overnight", "money market", "ultra short", "low duration",
        ]
        if any(w in n_low for w in bad_words):
            continue
        filtered.append({"code": s["schemeCode"], "name": name})

    print(f"Found {len(filtered)} Direct-Growth schemes (from {len(all_schemes)} total).")
    return filtered


def fetch_benchmark_maps():
    """Fetch 5y daily/weekly/monthly close maps for Nifty 50 benchmark."""
    for ticker in [BENCHMARK_TICKER, "^CRSLDX"]:
        try:
            df = yf.download(ticker, period="5y", interval="1d", auto_adjust=True, progress=False)
            if df is None or df.empty or len(df) < 100:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna(subset=["Close"])
            d_map = {idx.strftime("%Y-%m-%d"): round(float(r["Close"]), 2) for idx, r in df.iterrows()}
            w_df = df["Close"].resample("W-FRI").last().dropna()
            w_map = {idx.strftime("%Y-%m-%d"): round(float(v), 2) for idx, v in w_df.items()}
            m_df = df["Close"].resample("ME").last().dropna()
            m_map = {idx.strftime("%Y-%m-%d"): round(float(v), 2) for idx, v in m_df.items()}
            print(f"Loaded benchmark ({ticker}): {len(d_map)} daily bars, {len(w_map)} weekly bars.")
            return {"symbol": ticker, "d": d_map, "w": w_map, "m": m_map}
        except Exception as e:
            print(f"Benchmark fetch failed ({ticker}): {e}")
    return {"symbol": "unavailable", "d": {}, "w": {}, "m": {}}


def calc_rsi(series, period=14):
    """Standard Wilder's RSI(14) on NAV series."""
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def check_comp_mom_macd_cross(w_nav, bench_w_map, lookback_weeks=5):
    """
    WEEKLY scan:
      1) On the latest weekly bar, MACD(12,26,9) line is above Signal line.
      2) Within the past 30 days (last 5 weekly bars), the normalized Comparative Momentum
         diff line (EMA20(ratio) - EMA5(EMA20(ratio))) crossed above the normalized MACD line.
    """
    if not bench_w_map or len(w_nav) < 40:
        return False, None

    dates = [pd.Timestamp(idx).strftime("%Y-%m-%d") for idx in w_nav.index]
    ratios = []
    last_b = None
    for nav_val, d in zip(w_nav.values, dates):
        if d in bench_w_map and bench_w_map[d] > 0:
            last_b = bench_w_map[d]
        ratios.append(nav_val / last_b if (last_b and last_b > 0) else np.nan)

    ratio_s = pd.Series(ratios, index=w_nav.index).dropna()
    if len(ratio_s) < 30:
        return False, None

    ema20_r = ratio_s.ewm(span=20, adjust=False).mean()
    ema5_e20 = ema20_r.ewm(span=5, adjust=False).mean()
    diff_s = ema20_r - ema5_e20

    ema12 = w_nav.ewm(span=12, adjust=False).mean()
    ema26 = w_nav.ewm(span=26, adjust=False).mean()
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


def calc_cagr(nav_s, years):
    """Calculate annualized CAGR over the given number of years."""
    if len(nav_s) < 20:
        return None
    end_date = nav_s.index[-1]
    target_date = end_date - pd.Timedelta(days=int(years * 365.25))
    sub = nav_s[nav_s.index <= target_date]
    if sub.empty:
        return None
    start_val = float(sub.iloc[-1])
    end_val = float(nav_s.iloc[-1])
    actual_years = (end_date - sub.index[-1]).days / 365.25
    if start_val <= 0 or actual_years < years * 0.85:
        return None
    return round(((end_val / start_val) ** (1 / actual_years) - 1) * 100, 2)


def calc_risk_metrics(nav_s):
    """Calculate Max Drawdown %, Annualized Volatility %, and Sharpe Ratio."""
    if len(nav_s) < 60:
        return None, None, None
    recent = nav_s.tail(756)
    cum_max = recent.cummax()
    drawdown = ((recent - cum_max) / cum_max) * 100
    max_dd = round(abs(float(drawdown.min())), 2)

    rets = recent.pct_change().dropna()
    if len(rets) < 40:
        return max_dd, None, None
    ann_vol = float(rets.std() * np.sqrt(252))
    ann_ret = float(rets.mean() * 252)
    sharpe = round((ann_ret - RISK_FREE_RATE) / ann_vol, 2) if ann_vol > 0 else None
    return max_dd, round(ann_vol * 100, 2), sharpe


def format_nav_series(nav_s, limit=500):
    """Format daily/weekly/monthly NAV series for Lightweight Charts LineSeries."""
    sub = nav_s.tail(limit)
    return [{"time": idx.strftime("%Y-%m-%d"), "value": round(float(v), 4)} for idx, v in sub.items()]


def process_scheme(item, bench_w_map):
    """Fetch one scheme's NAV history, filter for Equity/Hybrid, and run all 4 scans."""
    code = item["code"]
    try:
        resp = requests.get(MF_DETAIL_URL.format(code=code), timeout=15)
        if resp.status_code != 200:
            return None
        payload = resp.json()
        meta = payload.get("meta") or {}
        raw_data = payload.get("data") or []
        if len(raw_data) < MIN_HISTORY_DAYS:
            return None

        category = (meta.get("scheme_category") or "Other").strip()
        cat_low = category.lower()
        keep_cats = [
            "equity", "hybrid", "elss", "flexi", "multi", "small", "mid", "large",
            "value", "contra", "sectoral", "thematic", "focused", "index",
            "solution", "asset allocation",
        ]
        if not any(k in cat_low for k in keep_cats):
            return None

        df = pd.DataFrame(raw_data)
        df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
        df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
        df = df.dropna(subset=["date", "nav"]).sort_values("date").drop_duplicates("date")
        if len(df) < MIN_HISTORY_DAYS:
            return None

        nav_s = df.set_index("date")["nav"].astype(float)
        if (pd.Timestamp.now() - nav_s.index[-1]).days > 10:
            return None

        last_nav = float(nav_s.iloc[-1])
        high_52w = float(nav_s.tail(252).max())
        down_pct = round(((high_52w - last_nav) / high_52w) * 100, 2)

        w_nav = nav_s.resample("W-FRI").last().dropna()
        m_nav = nav_s.resample("ME").last().dropna()
        if len(w_nav) < 40 or len(m_nav) < 20:
            return None

        w_rsi = calc_rsi(w_nav, 14)
        m_rsi = calc_rsi(m_nav, 14)

        hit_52w = last_nav > (0.92 * high_52w)
        hit_weekly = len(w_rsi) >= 2 and w_rsi.iloc[-1] > 60 and w_rsi.iloc[-2] <= 60
        hit_monthly = len(m_rsi) >= 2 and m_rsi.iloc[-1] > 60 and m_rsi.iloc[-2] <= 60
        hit_cm_macd, cm_diff = check_comp_mom_macd_cross(w_nav, bench_w_map, lookback_weeks=5)

        if not (hit_monthly or hit_weekly or hit_52w or hit_cm_macd):
            return None

        ret_1y = calc_cagr(nav_s, 1)
        ret_3y = calc_cagr(nav_s, 3)
        ret_5y = calc_cagr(nav_s, 5)
        max_dd, vol_ann, sharpe = calc_risk_metrics(nav_s)

        short_cat = (
            category.replace("Equity Scheme - ", "")
            .replace("Hybrid Scheme - ", "")
            .replace("Other Scheme - ", "")
            .strip()
        )

        return {
            "code": str(code),
            "name": meta.get("scheme_name") or item["name"],
            "fund_house": meta.get("fund_house") or "Other",
            "category": short_cat or category,
            "nav": round(last_nav, 2),
            "down_pct": down_pct,
            "ret_1y": ret_1y,
            "ret_3y": ret_3y,
            "ret_5y": ret_5y,
            "max_dd": max_dd,
            "vol": vol_ann,
            "sharpe": sharpe,
            "rsi_w": round(float(w_rsi.iloc[-1]), 1) if pd.notna(w_rsi.iloc[-1]) else None,
            "rsi_m": round(float(m_rsi.iloc[-1]), 1) if pd.notna(m_rsi.iloc[-1]) else None,
            "cm_diff": cm_diff,
            "hits": {
                "monthly_rsi": bool(hit_monthly),
                "weekly_rsi": bool(hit_weekly),
                "high_52w": bool(hit_52w),
                "cm_macd": bool(hit_cm_macd),
            },
            "charts": {
                "d": format_nav_series(nav_s, 500),
                "w": format_nav_series(w_nav, 260),
                "m": format_nav_series(m_nav, 120),
            },
        }
    except Exception:
        return None


def score_and_rank(records):
    """Weighted percentile ranking formula tailored for Mutual Funds."""
    if not records:
        return []
    df = pd.DataFrame(records)

    p_3y = (df["ret_3y"].rank(pct=True) * 100).fillna(50.0)
    p_1y = (df["ret_1y"].rank(pct=True) * 100).fillna(50.0)
    p_5y = (df["ret_5y"].rank(pct=True) * 100).fillna(50.0)
    p_sharpe = (df["sharpe"].rank(pct=True) * 100).fillna(50.0)
    p_dd = ((1 - df["max_dd"].rank(pct=True)) * 100).fillna(50.0)
    p_down = ((1 - df["down_pct"].rank(pct=True)) * 100).fillna(50.0)

    df["score"] = (
        0.25 * p_3y
        + 0.20 * p_sharpe
        + 0.15 * p_1y
        + 0.15 * p_5y
        + 0.15 * p_dd
        + 0.10 * p_down
    ).round(1)

    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df.replace({np.nan: None}).to_dict(orient="records")


def main():
    schemes = get_direct_growth_schemes()
    benchmark = fetch_benchmark_maps()

    passed = {"monthly_rsi": [], "weekly_rsi": [], "high_52w": [], "cm_macd": []}
    charts = {}
    scanned = 0

    print(f"Scanning {len(schemes)} Direct-Growth schemes via mfapi.in ({MAX_WORKERS} workers)...")
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_scheme, s, benchmark["w"]) for s in schemes]
        for fut in as_completed(futures):
            scanned += 1
            if scanned % 250 == 0:
                print(f"  Processed {scanned}/{len(schemes)} schemes...")
            res = fut.result()
            if not res:
                continue

            code = res["code"]
            charts[code] = res.pop("charts")
            hits = res.pop("hits")
            for k, is_hit in hits.items():
                if is_hit:
                    passed[k].append(res)

    screens_out = {k: score_and_rank(rows) for k, rows in passed.items()}
    for k, rows in screens_out.items():
        print(f"Tab '{k}': {len(rows)} schemes matched.")

    payload = {
        "updated_at": datetime.now(IST).strftime("%d %b %Y, %I:%M %p IST"),
        "benchmark": benchmark,
        "screens": screens_out,
        "charts": charts,
    }

    with open("mf_data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"))
    print("Saved mf_data.json successfully.")


if __name__ == "__main__":
    main()
