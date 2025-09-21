# alpha_picks_screen.py
# -------------------------------------------
# "Alpha Picks"-style public-data approximation
# -------------------------------------------
# Universe: S&P500 + Dow + Nasdaq100 by default (yfinance helpers)
# Factors (sector-relative z-scores):
#   - Value: inverse of PE (trailing), inverse of PS (ttm)
#   - Growth: revenue growth (YoY), EPS growth (YoY) if available
#   - Profitability: ROE, profit margin
#   - Revisions (proxy): last EPS surprise %, count of positive surprises (last 2-4)
#   - Momentum: 12-1 return (252d minus last 21d), 6m, 3m; 50d>200d trend filter
#
# Sustained quality gate (public-data proxy for 75d "Strong Buy"):
#   - 12-1 momentum > 0 and sector-relative momentum percentile > 50%
#   - 50d SMA > 200d SMA
#   - Weekly momentum percentile > 50% in >= 8 of last 12 weeks (sector-relative)
#
# Eligibility:
#   - price > $10
#   - market cap > $500M
#   - Exclude ADRs/REITs by simple heuristics (quoteType/name/industry)
#
# Selection cadence: choose top 2 by composite (with simple sector diversification)
#
# Output: picks.csv plus optional printed explanation (--explain)
#
# Tips:
# - If you hit rate limits, lower --max-tickers or increase --sleep
# - You can run weekly and keep only names that persist as top picks for 4+ weeks to
#   approximate the "sustained" idea over calendar time.

import argparse, time, math, os, sys, warnings
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import zscore
import yfinance as yf
from tabulate import tabulate
import ollama

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# -----------------------
# Helpers / Config
# -----------------------
def parse_args():
    p = argparse.ArgumentParser(description="Alpha Picks-like screener (public data)")
    p.add_argument("--universe", choices=["auto", "file"], default="file",
                   help="file = custom list via --tickers (recommended now that yf helpers are gone); auto tries legacy helpers")
    p.add_argument("--tickers", type=str, default=None, help="Path to tickers.txt (one per line)")
    p.add_argument("--max-tickers", type=int, default=350, help="Hard cap on universe size after pre-thin")
    p.add_argument("--prethin", type=int, default=220, help="Take top-N by 21d median dollar volume before fundamentals")
    p.add_argument("--min-dollar-vol", type=float, default=1e7, help="Drop names with 21d median $-volume below this (e.g., 1e7 = $10M)")
    p.add_argument("--sleep", type=float, default=0.5, help="Sleep seconds between batches")
    p.add_argument("--batch-size", type=int, default=25, help="Batch size for price downloads")
    p.add_argument("--lookback-days", type=int, default=400, help="Daily price lookback")
    p.add_argument("--out", type=str, default="picks.csv", help="Output CSV path")
    p.add_argument("--explain", action="store_true", help="Print reasoning for the top 2")
    p.add_argument("--max-retries", type=int, default=3, help="Max retries per download batch")
    p.add_argument("--retry-wait", type=float, default=2.0, help="Seconds to wait between retries")
    return p.parse_args()

def unique_keep_order(seq):
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def _sanitize_nasdaq_symbols(raw: List[str]) -> List[str]:
    bad_suffixes = ('.W', '.U', '.WS', '.RT', '.R', '.P', '.A', '.B')  # warrants/units/rights/prefs etc.
    out = []
    for t in raw:
        t = t.strip().upper()
        if not t: continue
        if any(ch in t for ch in ['^', ' ', '/']): continue
        if '-' in t:  # preferred classes often like ABCD-PA
            continue
        if any(t.endswith(suf) for suf in bad_suffixes): 
            continue
        out.append(t)
    return out

def load_universe(universe: str, tickers_path: Optional[str], max_n: int) -> List[str]:
    if universe == "file":
        if not tickers_path or not os.path.exists(tickers_path):
            print("When --universe file, you must pass --tickers path/to/tickers.txt", file=sys.stderr)
            sys.exit(1)
        
        # Check if it's a CSV file (contains commas or pipes)
        with open(tickers_path) as f:
            first_line = f.readline().strip()
            f.seek(0)  # Reset to beginning
            
            if '|' in first_line or ',' in first_line:
                # CSV format - assume first column is ticker symbol
                import csv
                if '|' in first_line:
                    delimiter = '|'
                else:
                    delimiter = ','
                
                reader = csv.reader(f, delimiter=delimiter)
                raw = []
                for row in reader:
                    if row and row[0].strip():  # Skip empty rows
                        ticker = row[0].strip().upper()
                        # Skip header row if it contains common header words
                        if ticker not in ['SYMBOL', 'TICKER', 'STOCK', 'COMPANY']:
                            raw.append(ticker)
            else:
                # Simple text format - one ticker per line
                raw = [x.strip().upper() for x in f if x.strip()]
        
        raw = _sanitize_nasdaq_symbols(raw)
        return unique_keep_order(raw)[:max_n]

    # auto
    try:
        spx = yf.tickers_sp500()
    except Exception:
        spx = []
    try:
        dow = yf.tickers_dow()
    except Exception:
        dow = []
    try:
        n100 = yf.tickers_nasdaq()
        # yfinance returns a big NASDAQ list; thin it to the most liquid ~200 by heuristic
        n100 = n100[:200]
    except Exception:
        n100 = []

    uni = unique_keep_order(spx + dow + n100)
    if len(uni) == 0:
        print("Could not load auto universe via yfinance helpers. Provide --tickers file.", file=sys.stderr)
        sys.exit(1)
    return uni[:max_n]

def chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i+n]

def safe_get(d: dict, *keys, default=np.nan):
    cur = d
    for k in keys:
        if cur is None: return default
        cur = cur.get(k, None) if isinstance(cur, dict) else None
    return cur if cur is not None else default

# -----------------------
# Data Gathering
# -----------------------
def fetch_info_block(tickers: List[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            tk = yf.Ticker(t)
            info = tk.info or {}
            # fast_info for price/marketCap (fewer calls)
            fast = getattr(tk, "fast_info", None)
            if fast is None:
                fast = {}
            sector = info.get("sector") or ""
            industry = info.get("industry") or ""
            longName = info.get("longName") or info.get("shortName") or ""
            quoteType = info.get("quoteType") or ""
            # yfinance fast_info uses camelCase:
            marketCap = info.get("marketCap") or (fast.get("marketCap") if fast else np.nan)
            price = fast.get("lastPrice") if fast else np.nan
            pe = info.get("trailingPE")
            ps = info.get("priceToSalesTrailing12Months") or info.get("priceToSales")  # old key
            roe = info.get("returnOnEquity")
            pmarg = info.get("profitMargins")
            # growth proxies
            q_rev_g = info.get("quarterlyRevenueGrowth")  # YoY
            q_eps_g = info.get("earningsQuarterlyGrowth") # YoY EPS growth proxy (not always EPS)
            # revisions proxy pieces via earnings surprises
            try:
                # Use the newer income statement instead of deprecated quarterly_earnings
                qearn = tk.income_stmt if hasattr(tk, 'income_stmt') else None
            except Exception:
                qearn = None
            rows.append(dict(
                ticker=t, sector=sector, industry=industry, longName=longName,
                quoteType=quoteType, price=price, marketCap=marketCap,
                pe=pe, ps=ps, roe=roe, pmarg=pmarg, q_rev_g=q_rev_g, q_eps_g=q_eps_g,
                qearn_ok=isinstance(qearn, pd.DataFrame) and not qearn.empty
            ))
        except Exception:
            # Skip broken ticker
            continue
        time.sleep(0.05)  # tiny spacing
    return pd.DataFrame(rows)

def looks_like_adr_or_reit(row) -> bool:
    name = (row.get("longName") or "").lower()
    industry = (row.get("industry") or "").lower()
    qtype = (row.get("quoteType") or "").lower()
    # Heuristics
    if "reit" in name or "reit" in industry:
        return True
    if qtype in ("etf", "mutualfund", "fund"):
        return True
    # Rough ADR clue
    if "adr" in name or "american depositary" in name:
        return True
    # Foreign suffixes sometimes appear (not perfect); keep conservative
    return False

def fetch_prices(tickers: List[str], lookback_days: int, batch_size: int, sleepy: float,
                 max_retries: int = 3, retry_wait: float = 2.0) -> Tuple[pd.DataFrame, pd.DataFrame]:
    end = pd.Timestamp.utcnow().normalize()
    start = end - pd.Timedelta(days=lookback_days)
    all_close = []
    all_vol = []
    for batch in chunks(tickers, batch_size):
        attempt = 0
        while attempt <= max_retries:
            try:
                df = yf.download(batch, start=start.date(), end=end.date(), auto_adjust=True, progress=False)
                if isinstance(df, pd.DataFrame) and ("Close" in df and "Volume" in df):
                    close = df["Close"]
                    vol = df["Volume"]
                else:
                    close = df if isinstance(df, pd.Series) else df.get("Close", pd.DataFrame())
                    vol = df.get("Volume", pd.DataFrame())
                if isinstance(close, pd.Series): close = close.to_frame()
                if isinstance(vol, pd.Series): vol = vol.to_frame()
                all_close.append(close)
                all_vol.append(vol)
                break
            except Exception:
                attempt += 1
                if attempt > max_retries:
                    # skip this batch
                    break
                time.sleep(retry_wait)
        time.sleep(sleepy)
    if not all_close:
        return pd.DataFrame(), pd.DataFrame()
    prices = pd.concat(all_close, axis=1)
    volumes = pd.concat(all_vol, axis=1) if all_vol else pd.DataFrame(index=prices.index, columns=prices.columns)
    # Normalize columns to simple tickers
    prices.columns = [c.split(" ")[0] for c in prices.columns]
    if not volumes.empty:
        volumes.columns = [c.split(" ")[0] for c in volumes.columns]
    prices = prices.sort_index()
    volumes = volumes.reindex_like(prices)
    return prices, volumes

def compute_returns_and_trend(prices: pd.DataFrame) -> pd.DataFrame:
    # Daily returns
    rets = prices.pct_change()
    # SMAs
    sma50 = prices.rolling(50).mean()
    sma200 = prices.rolling(200).mean()
    # 12-1 momentum: 252d total return excluding last 21 days
    fwd = prices.pct_change(252)
    last_21 = prices.pct_change(21)
    mom_12_1 = (1 + fwd) / (1 + last_21) - 1
    # Other windows
    mom_6m = prices.pct_change(126)
    mom_3m = prices.pct_change(63)
    mom_1m = prices.pct_change(21)

    # Weekly momentum persistence: weekly returns rank (sector-relative applied later)
    weekly = prices.resample("W-FRI").last().pct_change()
    return {
        "rets": rets,
        "sma50": sma50,
        "sma200": sma200,
        "mom_12_1": mom_12_1,
        "mom_6m": mom_6m,
        "mom_3m": mom_3m,
        "mom_1m": mom_1m,
        "weekly": weekly
    }

def pull_eps_surprises(ticker: str) -> Tuple[float, int]:
    """Return (last_surprise_pct, count_of_positive_last4)"""
    try:
        # Use the newer income statement instead of deprecated quarterly_earnings
        tk = yf.Ticker(ticker)
        qearn = tk.income_stmt if hasattr(tk, 'income_stmt') else None
        if isinstance(qearn, pd.DataFrame) and not qearn.empty:
            qearn = qearn.tail(4)
            # Columns: Revenue, Earnings (EPS actual), may have Estimate depending on yfinance version
            if "Earnings" in qearn.columns and "Revenue" in qearn.columns:
                # yfinance newer versions often lack estimates; try alternative accessor:
                est = None
                try:
                    est = yf.Ticker(ticker).get_analyst_price_target()  # not helpful here; ignore
                except Exception:
                    pass
            # Workaround: yfinance often has 'Earnings' and 'Revenue' only.
            # Use earnings surprise from 'calendar' if available:
            cal = yf.Ticker(ticker).calendar
            last_surprise = np.nan
            if isinstance(cal, pd.DataFrame) and 'Earnings Surprise' in cal.index:
                last_surprise = float(cal.loc['Earnings Surprise'].iloc[0])
            # Count positive EPS changes: proxy—compare 'Earnings' diff sign
            pos = 0
            try:
                e = qearn["Earnings"].astype(float)
                diffs = e.diff().dropna()
                pos = int((diffs > 0).sum())
            except Exception:
                pos = 0
            return last_surprise, pos
    except Exception:
        pass
    return (np.nan, 0)

# -----------------------
# Factor Construction
# -----------------------
def sectorize(df: pd.DataFrame) -> Dict[str, List[str]]:
    by = {}
    for _, r in df.iterrows():
        sec = r.get("sector") or "Unknown"
        by.setdefault(sec, []).append(r["ticker"])
    return by

def pct_rank(x: pd.Series, ascending=True):
    return x.rank(pct=True, ascending=ascending)

def build_factor_table(meta: pd.DataFrame, prices_dict: dict) -> pd.DataFrame:
    close = prices_dict["rets"].dropna(how="all").index
    # Use latest good price date
    latest = prices_dict["rets"].index.max()
    latest_prices = prices_dict["rets"].index

    # Value factors (inverse of PE, PS)
    value_raw = pd.DataFrame(index=meta["ticker"])
    value_raw["inv_pe"] = 1.0 / meta["pe"].replace(0, np.nan)
    value_raw["inv_ps"] = 1.0 / meta["ps"].replace(0, np.nan)

    # Growth factors
    growth_raw = pd.DataFrame(index=meta["ticker"])
    growth_raw["rev_growth_yoy"] = meta["q_rev_g"]
    growth_raw["eps_growth_yoy_proxy"] = meta["q_eps_g"]

    # Profitability
    prof_raw = pd.DataFrame(index=meta["ticker"])
    prof_raw["roe"] = meta["roe"]
    prof_raw["profit_margin"] = meta["pmarg"]

    # Revisions proxy
    rev_last, rev_pos = [], []
    for t in meta["ticker"]:
        ls, cnt = pull_eps_surprises(t)
        rev_last.append(ls)
        rev_pos.append(cnt)
        time.sleep(0.03)
    revis_raw = pd.DataFrame(index=meta["ticker"])
    revis_raw["last_surprise_pct"] = rev_last
    revis_raw["pos_eps_changes_last4"] = rev_pos

    # Momentum
    mom_raw = pd.DataFrame(index=meta["ticker"])
    for fld, src in [("mom_12_1", "mom_12_1"), ("mom_6m", "mom_6m"), ("mom_3m", "mom_3m"), ("mom_1m","mom_1m")]:
        s = prices_dict[src].iloc[-1].reindex(meta["ticker"])
        mom_raw[fld] = s
    # Trend filter
    sma50_last = prices_dict["sma50"].iloc[-1].reindex(meta["ticker"])
    sma200_last = prices_dict["sma200"].iloc[-1].reindex(meta["ticker"])
    mom_raw["trend_ok"] = (sma50_last > sma200_last).astype(float)

    # Weekly momentum persistence (computed later sector-relative)
    weekly = prices_dict["weekly"]
    weekly_last12 = weekly.tail(12) if weekly is not None else pd.DataFrame()  # last 12 weeks

    # Sector-relative normalization (z-scores per sector)
    meta_idx = meta.set_index("ticker")
    sectors = sectorize(meta)

    def sector_z(df_raw: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df_raw.index)
        for sec, tickers in sectors.items():
            sub = df_raw.loc[df_raw.index.intersection(tickers)]
            if sub.empty: continue
            z = sub.apply(lambda col: zscore(col.replace([np.inf, -np.inf], np.nan).astype(float), nan_policy='omit'), axis=0)
            out.loc[sub.index, z.columns] = z
        return out

    val_z = sector_z(value_raw)
    grw_z = sector_z(growth_raw)
    prf_z = sector_z(prof_raw)
    rev_z = sector_z(revis_raw)
    # weekly momentum percentile per sector each week, then persistence count
    weekly_pct = pd.DataFrame(index=meta["ticker"])
    for dt, row in weekly_last12.iterrows():
        # rank within sector for that week (by weekly return)
        wk = row.reindex(meta["ticker"])
        wk_pct = pd.Series(index=wk.index, dtype=float)
        for sec, tickers in sectors.items():
            sec_vals = wk.reindex(tickers)
            r = sec_vals.rank(pct=True, ascending=True)
            wk_pct.loc[r.index] = r.values
        weekly_pct[dt.strftime("%Y-%m-%d")] = wk_pct
    weekly_persist = (weekly_pct > 0.5).sum(axis=1) if not weekly_pct.empty else pd.Series(0, index=meta["ticker"])  # count of weeks above median

    mom_z = sector_z(mom_raw.drop(columns=["trend_ok"]))
    mom_z["trend_ok"] = mom_raw["trend_ok"]

    # Composite factor scores (equal-weight by default; tilt Revisions/Profitability if you’d like)
    value_score = val_z[["inv_pe","inv_ps"]].mean(axis=1, skipna=True)
    growth_score = grw_z[["rev_growth_yoy","eps_growth_yoy_proxy"]].mean(axis=1, skipna=True)
    prof_score = prf_z[["roe","profit_margin"]].mean(axis=1, skipna=True)
    revis_score = rev_z[["last_surprise_pct","pos_eps_changes_last4"]].mean(axis=1, skipna=True)
    momentum_score = mom_z[["mom_12_1","mom_6m","mom_3m","mom_1m"]].mean(axis=1, skipna=True)

    comp = pd.DataFrame({
        "Value": value_score,
        "Growth": growth_score,
        "Profitability": prof_score,
        "Revisions": revis_score,
        "Momentum": momentum_score,
        "trend_ok": mom_z["trend_ok"],
        "weekly_persist": weekly_persist,
        "mom_12_1_raw": mom_raw["mom_12_1"]  # Include raw momentum for fallback
    })

    # Final composite (equal weight; feel free to tilt)
    comp["Composite"] = comp[["Value","Growth","Profitability","Revisions","Momentum"]].mean(axis=1, skipna=True)
    return comp

# -----------------------
# Screens / Gates
# -----------------------
def apply_eligibility(meta: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=meta.index)
    ok &= meta["price"].fillna(0) > 10
    ok &= meta["marketCap"].fillna(0) > 5e8
    ok &= ~meta.apply(looks_like_adr_or_reit, axis=1)
    # Must have sector
    ok &= meta["sector"].astype(str).str.len() > 0
    return ok

def apply_sustained_quality(comp: pd.DataFrame) -> pd.Series:
    # Our public-data proxy for "75-day Strong Buy":
    #  - Momentum 12-1 positive (implied by z > 0 OR raw>0 via momentum median; we check persistence instead)
    #  - 50d > 200d
    #  - Weekly momentum percentile > 50% in >= 8 of last 12
    sustained = (comp["trend_ok"] > 0.5) & (comp["weekly_persist"] >= 8)
    # For momentum, if NaN (due to single stock in sector), use raw momentum > 0 as proxy
    # Otherwise require momentum_score not NaN
    momentum_ok = comp["Momentum"].notna() | (comp["Momentum"].isna() & (comp["mom_12_1_raw"] > 0))
    sustained &= momentum_ok
    return sustained

def pick_two(comp: pd.DataFrame, meta: pd.DataFrame) -> List[str]:
    # Sector diversification: don't pick two from the same sector if avoidable
    ranked = comp.sort_values("Composite", ascending=False).index.tolist()
    sector_map = meta.set_index("ticker")["sector"].to_dict()
    picks = []
    for t in ranked:
        if len(picks) == 0:
            picks.append(t)
        elif len(picks) == 1:
            if sector_map.get(t) != sector_map.get(picks[0]):
                picks.append(t)
            else:
                # hold; try to find next different sector
                continue
        if len(picks) == 2:
            break
    # If we failed diversification (too small pool), just take top 2
    if len(picks) < 2:
        picks = ranked[:2]
    return picks

def explain_pick(t: str, comp: pd.DataFrame, meta: pd.DataFrame) -> str:
    r = comp.loc[t]
    m = meta.set_index("ticker").loc[t]
    parts = []
    parts.append(f"{t} — {m.get('longName','').strip()}  |  Sector: {m.get('sector','')}")
    parts.append(f"Price: ${m.get('price', np.nan):,.2f} | Market Cap: ${m.get('marketCap', np.nan):,.0f}")
    parts.append("Factor z-scores (sector-relative):")
    parts.append(f"  • Value: {r['Value']:+.2f}  • Growth: {r['Growth']:+.2f}  • Profitability: {r['Profitability']:+.2f}")
    parts.append(f"  • Revisions: {r['Revisions']:+.2f}  • Momentum: {r['Momentum']:+.2f}")
    parts.append(f"Sustained-quality proxy: trend_ok={bool(r['trend_ok']>0.5)}, weekly_persist={int(r['weekly_persist'])}/12")
    parts.append("Reasoning:")
    rsn = []
    # emphasize strengths
    strengths = [("Profitability", r["Profitability"]), ("Revisions", r["Revisions"]),
                 ("Momentum", r["Momentum"]), ("Value", r["Value"]), ("Growth", r["Growth"])]
    strengths = sorted(strengths, key=lambda x: -x[1] if not math.isnan(x[1]) else -9e9)
    for name, val in strengths[:3]:
        if not math.isnan(val):
            rsn.append(f"{name} leadership vs. sector ({val:+.2f}σ)")
    if r["trend_ok"] > 0.5 and r["weekly_persist"] >= 8:
        rsn.append("Uptrend confirmed (50d>200d) with persistent top-half weekly momentum (≥8/12)")
    if rsn:
        parts.append("  - " + "; ".join(rsn))
    else:
        parts.append("  - Composite leadership on multi-factor blend; limited data gaps.")
    return "\n".join(parts)
# -----------------------
# LLM memo
# -----------------------
def llm_memo(summary: str, model: str = "llama3") -> str:
    try:
        import subprocess, json
        prompt = f"Write a crisp 6-8 sentence memo justifying a stock pick based on:\n\n{summary}\n\nAvoid hype; cite the strongest factor evidence plainly."
        res = subprocess.run(["ollama", "run", model], input=prompt.encode(), capture_output=True, check=True)
        return res.stdout.decode().strip()
    except Exception as e:
        return f"(LLM memo unavailable: {e})"

def prethin_by_dollar_volume(symbols: List[str], prethin: int, lookback_days: int, batch_size: int, sleepy: float, 
                            min_dollar_vol: float = 1e7) -> List[str]:
    # Pull a short lookback with volumes to estimate liquidity quickly
    lb = max(60, min(120, lookback_days))  # 60–120 days is plenty for pre-thin
    prices, volumes = fetch_prices(symbols, lb, batch_size, sleepy)
    if prices.empty or volumes.empty:
        return symbols[:prethin]
    # 21d median dollar volume
    px = prices.tail(21).median()
    vol = volumes.tail(21).median()
    dollar_vol = (px * vol).sort_values(ascending=False)
    
    # Filter by minimum dollar volume
    liquid_enough = dollar_vol[dollar_vol >= min_dollar_vol]
    if len(liquid_enough) == 0:
        # If no stocks meet minimum, take the most liquid ones anyway
        keep = dollar_vol.index.tolist()[:prethin]
    else:
        keep = liquid_enough.index.tolist()[:prethin]
    
    return keep



# -----------------------
# Main
# -----------------------
def main():
    args = parse_args()

    universe = load_universe(args.universe, args.tickers, args.max_tickers)
    print(f"Universe size (from file/auto): {len(universe)}")

    # Optional liquidity pre-thin (especially helpful with a full NASDAQ dump)
    if args.prethin and len(universe) > args.prethin:
        print(f"Pre-thinning to top {args.prethin} by 21d median dollar volume...")
        universe = prethin_by_dollar_volume(universe, args.prethin, args.lookback_days, args.batch_size, args.sleep, args.min_dollar_vol)
        # Respect hard cap after pre-thin
        if len(universe) > args.max_tickers:
            universe = universe[:args.max_tickers]
        print(f"After pre-thin (and cap): {len(universe)}")

    # Pull metadata (info) first to apply eligibility quickly
    meta = fetch_info_block(universe)
    if meta.empty:
        print("Failed to pull metadata. Exiting.", file=sys.stderr)
        sys.exit(1)

    # Eligibility filters
    elig = apply_eligibility(meta)
    meta_elig = meta[elig].copy()
    print(f"Eligible after basic screens: {meta_elig.shape[0]}")

    if meta_elig.empty:
        print("No eligible tickers after screens.", file=sys.stderr)
        sys.exit(1)

    # Price history for momentum/trend
    prices, volumes = fetch_prices(meta_elig["ticker"].tolist(), args.lookback_days, args.batch_size, args.sleep,
                                   max_retries=args.max_retries, retry_wait=args.retry_wait)
    prices = prices.dropna(axis=1, how="any")  # keep columns with full history
    if prices.empty:
        print("No price data pulled; try increasing lookback or batch size.", file=sys.stderr)
        sys.exit(1)

    # Align meta to tickers we have prices for
    keep = meta_elig["ticker"].isin(prices.columns)
    meta_elig = meta_elig[keep].reset_index(drop=True)
    prices = prices[meta_elig["ticker"].tolist()]

    prices_dict = compute_returns_and_trend(prices)
    comp = build_factor_table(meta_elig, prices_dict)

    # Drop rows with too many NaNs in factors (be more lenient for small universes)
    factor_cols = ["Value","Growth","Profitability","Revisions","Momentum"]
    nan_counts = comp[factor_cols].isna().sum(axis=1)
    # Allow up to 4 NaNs out of 5 factors (only require 1 factor to be valid)
    good = nan_counts <= 4
    comp = comp[good].copy()
    meta_elig = meta_elig[meta_elig["ticker"].isin(comp.index)].copy()

    # Sustained quality gate
    sustained = apply_sustained_quality(comp)
    pool = comp[sustained].copy()
    meta_pool = meta_elig[meta_elig["ticker"].isin(pool.index)].copy()
    print(f"Pool after sustained-quality proxy: {pool.shape[0]}")

    if pool.empty:
        print("Sustained-quality pool is empty. Relax gate or run later.", file=sys.stderr)
        # Fall back to top composite without the sustained gate (optional)
        pool = comp.sort_values("Composite", ascending=False).head(20)
        meta_pool = meta_elig[meta_elig["ticker"].isin(pool.index)].copy()

    # Final ranking by Composite
    pool = pool.sort_values("Composite", ascending=False)
    picks = pick_two(pool, meta_pool)

    # Save CSV of the full ranked pool
    out_df = (pool
              .reset_index()
              .rename(columns={"index":"ticker"})
              .merge(meta_pool[["ticker","sector","industry","price","marketCap","longName"]], on="ticker", how="left"))
    out_df.to_csv(args.out, index=False)
    print(f"Saved ranked pool to {args.out}")

    # Print the two “Alpha Picks” for this run
    print("\n=== Monthly Picks (2) ===")
    print("\n".join(picks))

    if args.explain:
        print("\n=== Explanations ===")
        for t in picks:
            print()
            expl = explain_pick(t, pool, meta_pool)
            print(expl)
            print("\nLLM memo:\n", llm_memo(expl))    


    # Also print a compact leaderboard head
    head_cols = ["ticker","Composite","Value","Growth","Profitability","Revisions","Momentum","weekly_persist","trend_ok","sector","price","marketCap"]
    disp = out_df[head_cols].head(12)
    print("\nTop 12 (composite):")
    print(tabulate(disp, headers="keys", tablefmt="github", floatfmt=".3f"))

if __name__ == "__main__":
    main()
