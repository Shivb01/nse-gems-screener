def check_comp_mom_macd_cross(sdf, bench_d_map):
    """
    True when on the latest bar:
      1) MACD(12,26,9) line is above Signal line
      2) Comparative Momentum diff line (EMA20(ratio) - EMA5(EMA20(ratio)))
         crosses above the MACD line (using min-max normalization over the last 60 bars
         so the crossover matches the dual-scale chart).
    """
    if not bench_d_map or len(sdf) < 60:
        return False, None

    closes = sdf["Close"].astype(float)
    dates = [pd.Timestamp(idx).strftime("%Y-%m-%d") for idx in sdf.index]

    # Build aligned stock/benchmark ratio
    ratios = []
    last_b = None
    for c, d in zip(closes.values, dates):
        if d in bench_d_map and bench_d_map[d] > 0:
            last_b = bench_d_map[d]
        ratios.append(c / last_b if (last_b and last_b > 0) else np.nan)
    ratio_s = pd.Series(ratios, index=sdf.index).dropna()
    if len(ratio_s) < 35:
        return False, None

    ema20_r = ratio_s.ewm(span=20, adjust=False).mean()
    ema5_e20 = ema20_r.ewm(span=5, adjust=False).mean()
    diff_s = ema20_r - ema5_e20

    # MACD (12, 26, 9)
    ema12 = closes.ewm(span=12, adjust=False).mean()
    ema26 = closes.ewm(span=26, adjust=False).mean()
    macd_s = ema12 - ema26
    sig_s = macd_s.ewm(span=9, adjust=False).mean()

    # Align on common dates and take the recent 60-bar visual window
    aligned = pd.DataFrame({"diff": diff_s, "macd": macd_s, "sig": sig_s}).dropna().tail(60)
    if len(aligned) < 5:
        return False, None

    latest_diff = float(aligned["diff"].iloc[-1])
    if float(aligned["macd"].iloc[-1]) <= float(aligned["sig"].iloc[-1]):
        return False, round(latest_diff, 6)

    # Normalize diff & macd to [0, 1] over the visible 60-bar window (matches dual-axis chart)
    d_min, d_max = aligned["diff"].min(), aligned["diff"].max()
    m_min, m_max = aligned["macd"].min(), aligned["macd"].max()
    if (d_max - d_min) == 0 or (m_max - m_min) == 0:
        return False, round(latest_diff, 6)

    d_norm = (aligned["diff"] - d_min) / (d_max - d_min)
    m_norm = (aligned["macd"] - m_min) / (m_max - m_min)

    crossed_up = (d_norm.iloc[-2] <= m_norm.iloc[-2]) and (d_norm.iloc[-1] > m_norm.iloc[-1])
    return bool(crossed_up), round(latest_diff, 6)
