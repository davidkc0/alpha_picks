#!/usr/bin/env python3
"""
Alpha Picks screener using yahooquery for comprehensive financial data
"""

import sys
import os
import time
import warnings
import argparse
import ollama
import pickle
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
import pandas as pd
import numpy as np
from scipy.stats import zscore
from datetime import datetime, timedelta

# Suppress warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Import yahooquery
from yahooquery import Ticker, Screener

# -----------------------
# Utilities
# -----------------------
def chunks(lst: List, n: int):
    """Yield successive n-sized chunks from lst."""
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def unique_keep_order(lst: List) -> List:
    """Remove duplicates while preserving order."""
    seen = set()
    return [x for x in lst if not (x in seen or seen.add(x))]

def cache_data(data, filename, cache_dir=".cache"):
    """Cache data to disk"""
    Path(cache_dir).mkdir(exist_ok=True)
    with open(f"{cache_dir}/{filename}", 'wb') as f:
        pickle.dump(data, f)

def load_cache(filename, cache_dir=".cache", max_age_hours=24):
    """Load cached data if it exists and is fresh"""
    filepath = Path(f"{cache_dir}/{filename}")
    if filepath.exists():
        age = (time.time() - filepath.stat().st_mtime) / 3600
        if age < max_age_hours:
            with open(filepath, 'rb') as f:
                return pickle.load(f)
    return None

def safe_get(data: Dict, keys: List[str], default: Any = None) -> Any:
    """Safely get nested dictionary values."""
    cur = data
    for k in keys:
        if cur is None: return default
        cur = cur.get(k, None) if isinstance(cur, dict) else None
    return cur if cur is not None else default

def safe_divide(numerator, denominator, neutral=np.nan):
    """Safe division with consistent neutral value"""
    try:
        with np.errstate(divide='ignore', invalid='ignore'):
            result = numerator / denominator
            result = np.where(np.isinf(result), neutral, result)
            result = np.where(np.isnan(result), neutral, result)
            return result
    except:
        return neutral

# -----------------------
# Data Gathering
# -----------------------
def fetch_info_block_yahooquery(tickers: List[str]) -> pd.DataFrame:
    """Fetch company information using yahooquery"""
    rows = []
    
    print(f"Fetching data for {len(tickers)} tickers...")
    
    # Process in batches to avoid overwhelming the API
    for batch in chunks(tickers, 10):
        try:
            print(f"Processing batch: {batch}")
            
            # Create Ticker object for batch
            ticker_obj = Ticker(batch)
            
            # Get summary detail (price, market cap, etc.)
            summary_detail = ticker_obj.summary_detail
            if not summary_detail or not isinstance(summary_detail, dict):
                print(f"No valid summary detail for batch {batch}")
                continue
            
            # Get company profile
            profile = ticker_obj.asset_profile
            if not profile or not isinstance(profile, dict):
                print(f"No valid profile for batch {batch}")
                continue
            
            # Get financial data
            financial_data = ticker_obj.financial_data
            if not financial_data or not isinstance(financial_data, dict):
                print(f"No valid financial data for batch {batch}")
                continue
            
            # Get key statistics
            key_stats = ticker_obj.key_stats
            if not key_stats or not isinstance(key_stats, dict):
                print(f"No valid key stats for batch {batch}")
                continue
            
            # Process each ticker in the batch
            for t in batch:
                try:
                    # Get basic info
                    ticker_summary = summary_detail.get(t, {})
                    ticker_profile = profile.get(t, {})
                    ticker_financial = financial_data.get(t, {})
                    ticker_stats = key_stats.get(t, {})
                    
                    # Extract company info
                    sector = ticker_profile.get('sector', '')
                    industry = ticker_profile.get('industry', '')
                    longName = ticker_profile.get('longName') or ticker_profile.get('shortName') or t
                    quoteType = ticker_profile.get('quoteType', 'EQUITY')
                    
                    # Get price and market cap
                    price = ticker_summary.get('regularMarketPrice', np.nan)
                    if pd.isna(price):
                        # Try alternative price fields
                        price = ticker_summary.get('previousClose', np.nan)
                    marketCap = ticker_summary.get('marketCap', np.nan)
                    
                    # Get financial ratios
                    pe = ticker_summary.get('trailingPE', np.nan)
                    ps = ticker_summary.get('priceToSalesTrailing12Months', np.nan)
                    roe = ticker_financial.get('returnOnEquity', np.nan)
                    pmarg = ticker_financial.get('profitMargins', np.nan)
                    
                    # Get growth data
                    q_rev_g = ticker_financial.get('revenueGrowth', np.nan)
                    q_eps_g = ticker_financial.get('earningsGrowth', np.nan)
                    
                    # Get earnings data - try to get actual revision metrics
                    # For now, use growth metrics as proxies since true revision data requires calendar/estimates
                    last_surprise_pct = ticker_financial.get('earningsGrowth', np.nan)
                    
                    # Use positive earnings growth as a proxy for positive revisions
                    eps_growth = ticker_financial.get('earningsGrowth', np.nan)
                    pos_eps_changes_last4 = 1.0 if not pd.isna(eps_growth) and eps_growth > 0.05 else 0.0
                    qearn_ok = True  # Assume we have earnings data if we got this far
                    
                    rows.append(dict(
                        ticker=t, sector=sector, industry=industry, longName=longName,
                        quoteType=quoteType, price=price, marketCap=marketCap,
                        pe=pe, ps=ps, roe=roe, pmarg=pmarg, q_rev_g=q_rev_g, q_eps_g=q_eps_g,
                        last_surprise_pct=last_surprise_pct, pos_eps_changes_last4=pos_eps_changes_last4,
                        qearn_ok=qearn_ok
                    ))
                    
                except Exception as e:
                    print(f"Error processing {t}: {e}")
                    continue
            
            # Rate limiting
            time.sleep(1)
            
        except Exception as e:
            print(f"Error processing batch {batch}: {e}")
            continue
    
    return pd.DataFrame(rows)

def fetch_prices_yahooquery(tickers: List[str], lookback_days: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch price data using yahooquery"""
    all_prices = []
    all_volumes = []
    
    print(f"Fetching price data for {len(tickers)} tickers...")
    
    # Process in batches
    for batch in chunks(tickers, 20):
        try:
            print(f"Processing price batch: {batch}")
            
            ticker_obj = Ticker(batch)
            
            # Get historical data
            end_date = datetime.now()
            start_date = end_date - timedelta(days=lookback_days)
            
            hist = ticker_obj.history(start=start_date, end=end_date)
            if hist is not None and not hist.empty:
                # Process each ticker in the batch
                for t in batch:
                    try:
                        if hasattr(hist.index, 'levels') and 'symbol' in hist.index.names:
                            # Multi-index case
                            if t in hist.index.get_level_values('symbol'):
                                ticker_data = hist.xs(t, level='symbol')
                                
                                if not ticker_data.empty:
                                    # Extract close and volume
                                    close_data = ticker_data['close'].rename(t)
                                    vol_data = ticker_data['volume'].rename(t)
                                    
                                    all_prices.append(close_data.to_frame())
                                    all_volumes.append(vol_data.to_frame())
                        else:
                            # Single index case - assume all data is for one ticker
                            if len(batch) == 1:
                                close_data = hist['close'].rename(t)
                                vol_data = hist['volume'].rename(t)
                                
                                all_prices.append(close_data.to_frame())
                                all_volumes.append(vol_data.to_frame())
                        
                    except Exception as e:
                        print(f"Error processing price data for {t}: {e}")
                        continue
            
            # Rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"Error processing price batch {batch}: {e}")
            continue
    
    if not all_prices:
        return pd.DataFrame(), pd.DataFrame()
    
    prices = pd.concat(all_prices, axis=1)
    volumes = pd.concat(all_volumes, axis=1) if all_volumes else pd.DataFrame(index=prices.index, columns=prices.columns)
    
    # Sort by date (handle mixed datetime types and timezones)
    try:
        prices = prices.sort_index()
        volumes = volumes.reindex_like(prices)
    except (TypeError, ValueError):
        # Handle mixed datetime types and timezones
        prices.index = pd.to_datetime(prices.index, utc=True).tz_localize(None)
        volumes.index = pd.to_datetime(volumes.index, utc=True).tz_localize(None)
        prices = prices.sort_index()
        volumes = volumes.reindex_like(prices)
    
    return prices, volumes

# -----------------------
# Rest of the functions (same as original)
# -----------------------
def compute_returns_and_trend(prices: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute returns and trend indicators"""
    rets = prices.pct_change()
    
    # Moving averages
    sma50 = prices.rolling(50).mean()
    sma200 = prices.rolling(200).mean()
    
    # Momentum calculations
    mom_12_1 = prices.pct_change(252)  # 12-month momentum
    mom_6m = prices.pct_change(126)    # 6-month momentum
    mom_3m = prices.pct_change(63)     # 3-month momentum
    mom_1m = prices.pct_change(21)     # 1-month momentum
    
    # Weekly returns (ensure we have a DatetimeIndex)
    if isinstance(prices.index, pd.DatetimeIndex):
        weekly = prices.resample('W').last().pct_change()
    else:
        # If not DatetimeIndex, create weekly data by taking every 5th row
        weekly = prices.iloc[::5].pct_change()
    
    # Trend indicator
    trend_ok = (sma50 > sma200).astype(float)
    
    return {
        "rets": rets,
        "sma50": sma50,
        "sma200": sma200,
        "mom_12_1": mom_12_1,
        "mom_6m": mom_6m,
        "mom_3m": mom_3m,
        "mom_1m": mom_1m,
        "weekly": weekly,
        "trend_ok": trend_ok
    }

def build_factor_table(meta: pd.DataFrame, prices_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build factor table with sector-relative z-scores"""
    # Group by sector
    sectors = meta.groupby("sector")["ticker"].apply(list).to_dict()
    
    # Value factors (including forward metrics) - using safe_divide for consistent neutral handling
    value_raw = pd.DataFrame(index=meta["ticker"])
    value_raw["pe_inv"] = safe_divide(1.0, meta.set_index("ticker")["pe"], neutral=0.0)
    value_raw["ps_inv"] = safe_divide(1.0, meta.set_index("ticker")["ps"], neutral=0.0)
    
    # Forward-looking value metrics
    value_raw["forward_pe_inv"] = safe_divide(1.0, meta.set_index("ticker")["forward_pe"], neutral=0.0)
    value_raw["price_to_forward_earnings_inv"] = safe_divide(1.0, meta.set_index("ticker")["price_to_forward_earnings"], neutral=0.0)
    value_raw["price_to_book_inv"] = safe_divide(1.0, meta.set_index("ticker")["price_to_book"], neutral=0.0)
    value_raw["enterprise_to_ebitda_inv"] = safe_divide(1.0, meta.set_index("ticker")["enterprise_to_ebitda"], neutral=0.0)
    
    # PEG ratio (lower is better for value, so invert)
    value_raw["peg_ratio_inv"] = safe_divide(1.0, meta.set_index("ticker")["peg_ratio"], neutral=0.0)
    
    # Growth factors
    growth_raw = pd.DataFrame(index=meta["ticker"])
    growth_raw["rev_growth_yoy"] = meta.set_index("ticker")["q_rev_g"]
    growth_raw["eps_growth_yoy_proxy"] = meta.set_index("ticker")["q_eps_g"]
    
    # Profitability factors
    prof_raw = pd.DataFrame(index=meta["ticker"])
    prof_raw["roe"] = meta.set_index("ticker")["roe"]
    prof_raw["profit_margin"] = meta.set_index("ticker")["pmarg"]
    
    # Revisions factors (enhanced with earnings history and options sentiment)
    revis_raw = pd.DataFrame(index=meta["ticker"])
    revis_raw["last_surprise_pct"] = meta.set_index("ticker")["last_surprise_pct"]
    revis_raw["pos_eps_changes_last4"] = meta.set_index("ticker")["pos_eps_changes_last4"]
    
    # New signals from earnings history and options
    revis_raw["earnings_surprise_ratio"] = meta.set_index("ticker")["earnings_surprise_ratio"]
    revis_raw["options_sentiment"] = meta.set_index("ticker")["options_sentiment"]
    
    # Momentum factors
    mom_raw = pd.DataFrame(index=meta["ticker"])
    mom_raw["mom_12_1"] = prices_dict["mom_12_1"].iloc[-1] if not prices_dict["mom_12_1"].empty else pd.Series(index=meta["ticker"])
    mom_raw["mom_6m"] = prices_dict["mom_6m"].iloc[-1] if not prices_dict["mom_6m"].empty else pd.Series(index=meta["ticker"])
    mom_raw["mom_3m"] = prices_dict["mom_3m"].iloc[-1] if not prices_dict["mom_3m"].empty else pd.Series(index=meta["ticker"])
    mom_raw["mom_1m"] = prices_dict["mom_1m"].iloc[-1] if not prices_dict["mom_1m"].empty else pd.Series(index=meta["ticker"])
    
    def sector_z(df_raw: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df_raw.index)
        for sec, tickers in sectors.items():
            sub = df_raw.loc[df_raw.index.intersection(tickers)]
            if sub.empty: continue
            z = sub.apply(lambda col: zscore(col.replace([np.inf, -np.inf], np.nan).infer_objects(copy=False).astype(float), nan_policy='omit'), axis=0)
            out.loc[sub.index, z.columns] = z
        return out
    
    val_z = sector_z(value_raw)
    grw_z = sector_z(growth_raw)
    prf_z = sector_z(prof_raw)
    revis_z = sector_z(revis_raw)
    mom_z = sector_z(mom_raw)
    
    # Add trend and weekly persistence
    mom_z["trend_ok"] = prices_dict["trend_ok"].iloc[-1] if not prices_dict["trend_ok"].empty else pd.Series(0, index=meta["ticker"])
    
    # Weekly momentum persistence
    weekly_pct = pd.DataFrame(index=meta["ticker"])
    weekly = prices_dict.get("weekly")
    if weekly is not None and not weekly.empty:
        weekly_last12 = weekly.tail(12) if weekly is not None else pd.DataFrame()
        for dt, row in weekly_last12.iterrows():
            wk = row.reindex(meta["ticker"])
            wk_pct = pd.Series(index=wk.index, dtype=float)
            for sec, tickers in sectors.items():
                sec_vals = wk.reindex(tickers)
                r = sec_vals.rank(pct=True, ascending=True)
                wk_pct.loc[r.index] = r.values
            weekly_pct[dt.strftime("%Y-%m-%d")] = wk_pct
        weekly_persist = (weekly_pct > 0.5).sum(axis=1) if not weekly_pct.empty else pd.Series(0, index=meta["ticker"])
    else:
        weekly_persist = pd.Series(0, index=meta["ticker"])
    
    # Factor scores (include forward metrics in value score)
    value_cols = ["pe_inv", "ps_inv", "forward_pe_inv", "price_to_forward_earnings_inv", 
                  "price_to_book_inv", "enterprise_to_ebitda_inv", "peg_ratio_inv"]
    # Only use columns that exist in val_z
    available_value_cols = [col for col in value_cols if col in val_z.columns]
    value_score = val_z[available_value_cols].mean(axis=1, skipna=True)
    growth_score = grw_z[["rev_growth_yoy","eps_growth_yoy_proxy"]].mean(axis=1, skipna=True)
    prof_score = prf_z[["roe","profit_margin"]].mean(axis=1, skipna=True)
    # Enhanced revisions score including new signals
    revis_cols = ["last_surprise_pct", "pos_eps_changes_last4", "earnings_surprise_ratio", "options_sentiment"]
    # Only use columns that exist in revis_z
    available_revis_cols = [col for col in revis_cols if col in revis_z.columns]
    revis_score = revis_z[available_revis_cols].mean(axis=1, skipna=True)
    momentum_score = mom_z[["mom_12_1","mom_6m","mom_3m","mom_1m"]].mean(axis=1, skipna=True)
    
    comp = pd.DataFrame({
        "Value": value_score,
        "Growth": growth_score,
        "Profitability": prof_score,
        "Revisions": revis_score,
        "Momentum": momentum_score,
        "trend_ok": mom_z["trend_ok"],
        "weekly_persist": weekly_persist,
        "mom_12_1_raw": mom_raw["mom_12_1"]
    })
    
    # Final composite
    comp["Composite"] = comp[["Value","Growth","Profitability","Revisions","Momentum"]].mean(axis=1, skipna=True)
    return comp

def build_enhanced_factor_table(meta, prices_dict, tickers):
    """Integrate all the yahooquery-specific signals"""
    
    print("Building enhanced factor table with all yahooquery signals...")
    
    # Get your existing factors first
    comp = build_factor_table(meta, prices_dict)
    
    # Add forward-looking value metric
    forward_pe_series = meta.set_index("ticker")["forward_pe"]
    comp['forward_value'] = safe_divide(1.0, forward_pe_series, neutral=0.0)
    
    # Add revision momentum from earnings history
    earnings_surprise_series = meta.set_index("ticker")["earnings_surprise_ratio"]
    comp['revision_momentum'] = earnings_surprise_series.fillna(0.5)
    
    # Add analyst momentum
    print("Fetching analyst momentum...")
    analyst_scores = get_analyst_momentum(tickers)
    comp['analyst_momentum'] = pd.Series(analyst_scores, index=comp.index).fillna(0)
    
    # Add institutional flow
    print("Fetching institutional flow...")
    inst_flows = get_institutional_flow(tickers)
    comp['institutional_flow'] = pd.Series(inst_flows, index=comp.index).fillna(0)
    
    # Add options sentiment (already computed)
    options_sentiment_series = meta.set_index("ticker")["options_sentiment"]
    comp['options_signal'] = options_sentiment_series.fillna(0.5)
    
    # Enhanced composite with all signals (weighted approach)
    comp['EnhancedComposite'] = (
        comp['Value'].fillna(0) * 0.15 +
        comp['forward_value'].fillna(0) * 0.10 +
        comp['Growth'].fillna(0) * 0.15 +
        comp['Profitability'].fillna(0) * 0.20 +
        comp['revision_momentum'].fillna(0) * 0.10 +
        comp['analyst_momentum'].fillna(0) * 0.10 +
        comp['Momentum'].fillna(0) * 0.10 +
        comp['institutional_flow'].fillna(0) * 0.05 +
        comp['options_signal'].fillna(0) * 0.05
    )
    
    return comp

def apply_eligibility(meta: pd.DataFrame) -> pd.Series:
    """Apply basic eligibility criteria"""
    ok = pd.Series(True, index=meta.index)
    ok &= meta["price"].fillna(0) > 10
    ok &= meta["marketCap"].fillna(0) > 5e8
    ok &= meta["sector"].astype(str).str.len() > 0
    return ok

def apply_sustained_quality(comp: pd.DataFrame) -> pd.Series:
    """Apply sustained quality criteria"""
    sustained = (comp["trend_ok"] > 0.5) & (comp["weekly_persist"] >= 8)
    momentum_ok = comp["Momentum"].notna() | (comp["Momentum"].isna() & (comp["mom_12_1_raw"] > 0))
    sustained &= momentum_ok
    return sustained

def pick_two(comp: pd.DataFrame, meta: pd.DataFrame) -> List[str]:
    """Pick two stocks with sector diversification"""
    ranked = comp.sort_values("Composite", ascending=False).index.tolist()
    sector_map = meta.set_index("ticker")["sector"].to_dict()
    
    picks = []
    for ticker in ranked:
        if len(picks) >= 2:
            break
        if len(picks) == 0:
            picks.append(ticker)
        else:
            # Try to avoid same sector
            if sector_map.get(ticker) != sector_map.get(picks[0]):
                picks.append(ticker)
            elif len(ranked) <= 2:
                picks.append(ticker)
    
    return picks

def _attach_revisions_data(meta: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Fetch earnings calendar data for better revision metrics"""
    print("Fetching earnings calendar data for revision metrics...")
    
    revision_data = {}
    
    # Process in smaller batches for calendar data
    for batch in chunks(tickers, 20):
        try:
            ticker_obj = Ticker(batch)
            calendar = ticker_obj.calendar_earnings
            
            if calendar is not None and not calendar.empty:
                for ticker in batch:
                    try:
                        if ticker in calendar.index:
                            ticker_cal = calendar.loc[ticker]
                            if not ticker_cal.empty:
                                # Get earnings surprise if available
                                surprise = ticker_cal.get('epsActual', np.nan) - ticker_cal.get('epsEstimate', np.nan) if 'epsActual' in ticker_cal and 'epsEstimate' in ticker_cal else np.nan
                                revision_data[ticker] = {
                                    'last_surprise_pct': surprise / ticker_cal.get('epsEstimate', 1) if not pd.isna(surprise) and ticker_cal.get('epsEstimate', 0) != 0 else np.nan,
                                    'pos_eps_changes_last4': 1.0 if not pd.isna(surprise) and surprise > 0 else 0.0
                                }
                    except:
                        continue
            
            time.sleep(0.2)  # Rate limiting
            
        except Exception as e:
            print(f"    Error fetching calendar for batch: {e}")
            continue
    
    # Update meta with revision data
    meta = meta.copy()
    for ticker in tickers:
        if ticker in revision_data:
            idx = meta[meta['ticker'] == ticker].index
            if not idx.empty:
                meta.loc[idx, 'last_surprise_pct'] = revision_data[ticker]['last_surprise_pct']
                meta.loc[idx, 'pos_eps_changes_last4'] = revision_data[ticker]['pos_eps_changes_last4']
    
    return meta

def calculate_forward_metrics(tickers):
    """Extract forward-looking metrics using yahooquery"""
    forward_data = {}
    
    print(f"Fetching forward metrics for {len(tickers)} tickers...")
    
    # Process in batches for efficiency
    for batch in chunks(tickers, 20):
        try:
            # yahooquery can handle batches efficiently
            t = Ticker(batch)
            key_stats = t.key_stats
            summary = t.summary_detail
            
            for ticker in batch:
                try:
                    if (key_stats and ticker in key_stats and 
                        summary and ticker in summary):
                        
                        ticker_key_stats = key_stats[ticker] if isinstance(key_stats[ticker], dict) else {}
                        ticker_summary = summary[ticker] if isinstance(summary[ticker], dict) else {}
                        
                        forward_data[ticker] = {
                            'forward_pe': ticker_key_stats.get('forwardPE'),
                            'peg_ratio': ticker_key_stats.get('pegRatio'), 
                            'price_to_book': ticker_key_stats.get('priceToBook'),
                            'enterprise_to_ebitda': ticker_key_stats.get('enterpriseToEbitda'),
                            'price_to_forward_earnings': ticker_summary.get('forwardPE')
                        }
                    else:
                        forward_data[ticker] = {
                            'forward_pe': np.nan,
                            'peg_ratio': np.nan,
                            'price_to_book': np.nan,
                            'enterprise_to_ebitda': np.nan,
                            'price_to_forward_earnings': np.nan
                        }
                except Exception as e:
                    print(f"    Error processing forward metrics for {ticker}: {e}")
                    forward_data[ticker] = {
                        'forward_pe': np.nan,
                        'peg_ratio': np.nan,
                        'price_to_book': np.nan,
                        'enterprise_to_ebitda': np.nan,
                        'price_to_forward_earnings': np.nan
                    }
            
            # Rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"    Error processing forward metrics batch {batch}: {e}")
            continue
    
    return forward_data

def estimate_revisions_from_earnings(tickers):
    """Use yahooquery's earnings data to estimate revision momentum"""
    revision_scores = {}
    
    print(f"Analyzing earnings history for {len(tickers)} tickers...")
    
    # Process in batches for efficiency
    for batch in chunks(tickers, 20):
        try:
            t = Ticker(batch)
            earnings = t.earnings  # Different from earning_history
            
            for ticker in batch:
                try:
                    if earnings and ticker in earnings:
                        ticker_earnings = earnings[ticker]
                        if isinstance(ticker_earnings, pd.DataFrame) and not ticker_earnings.empty:
                            # Check if estimates are being beaten
                            surprises = []
                            for _, row in ticker_earnings.iterrows():
                                if 'actual' in row and 'estimate' in row:
                                    if pd.notna(row['actual']) and pd.notna(row['estimate']):
                                        surprise = safe_divide(row['actual'] - row['estimate'], abs(row['estimate']), neutral=0.0)
                                        if not pd.isna(surprise):
                                            surprises.append(surprise)
                            
                            if surprises:
                                # Positive surprise ratio
                                revision_scores[ticker] = sum(1 for s in surprises if s > 0) / len(surprises)
                            else:
                                revision_scores[ticker] = 0.5  # Neutral if no data
                        else:
                            revision_scores[ticker] = 0.5  # Neutral if no valid data
                    else:
                        revision_scores[ticker] = 0.5  # Neutral if no earnings data
                        
                except Exception as e:
                    print(f"    Error processing earnings for {ticker}: {e}")
                    revision_scores[ticker] = 0.5  # Neutral on error
                    continue
            
            # Rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"    Error processing earnings batch {batch}: {e}")
            # Set neutral scores for failed batch
            for ticker in batch:
                revision_scores[ticker] = 0.5
            continue
    
    return revision_scores

def get_options_sentiment(tickers):
    """yahooquery can get options data - use put/call ratio"""
    sentiment = {}
    
    print(f"Fetching options sentiment for {len(tickers)} tickers...")
    
    # Process in smaller batches for options data (more intensive)
    for batch in chunks(tickers, 10):
        try:
            t = Ticker(batch)
            options = t.option_chain
            
            for ticker in batch:
                try:
                    if options and ticker in options and options[ticker] is not None:
                        ticker_options = options[ticker]
                        
                        if isinstance(ticker_options, dict) and 'calls' in ticker_options and 'puts' in ticker_options:
                            calls = ticker_options['calls']
                            puts = ticker_options['puts']
                            
                            if isinstance(calls, pd.DataFrame) and isinstance(puts, pd.DataFrame):
                                # Near-the-money options volume
                                call_vol = calls['volume'].fillna(0).sum() if 'volume' in calls.columns else 0
                                put_vol = puts['volume'].fillna(0).sum() if 'volume' in puts.columns else 0
                                
                                if call_vol > 0:
                                    # Lower ratio = bullish
                                    pc_ratio = safe_divide(put_vol, call_vol, neutral=1.0)  # Neutral ratio = 1.0
                                    sentiment[ticker] = 1.0 if pc_ratio < 0.7 else 0.0
                                else:
                                    sentiment[ticker] = 0.5  # Neutral if no volume
                            else:
                                sentiment[ticker] = 0.5  # Neutral if data format unexpected
                        else:
                            sentiment[ticker] = 0.5  # Neutral if no options data
                    else:
                        sentiment[ticker] = 0.5  # Neutral if no options available
                        
                except Exception as e:
                    print(f"    Error processing options for {ticker}: {e}")
                    sentiment[ticker] = 0.5  # Neutral on error
                    continue
            
            # Rate limiting (options data is more intensive)
            time.sleep(1.0)
            
        except Exception as e:
            print(f"    Error processing options batch {batch}: {e}")
            # Set neutral scores for failed batch
            for ticker in batch:
                sentiment[ticker] = 0.5
            continue
    
    return sentiment

def get_analyst_momentum(tickers):
    """Track analyst recommendation changes"""
    analyst_scores = {}
    
    print(f"Fetching analyst recommendations for {len(tickers)} tickers...")
    
    # Process in batches for efficiency
    for batch in chunks(tickers, 20):
        try:
            t = Ticker(batch)
            recommendations = t.recommendation_trend
            
            for ticker in batch:
                try:
                    if recommendations and ticker in recommendations:
                        rec = recommendations[ticker]
                        if isinstance(rec, pd.DataFrame) and not rec.empty:
                            # Compare recent vs older recommendations
                            if len(rec) >= 2:
                                recent = rec.iloc[0]  # Most recent month
                                older = rec.iloc[-1]  # Oldest in dataset
                                
                                # Calculate upgrade momentum
                                recent_bullish = recent.get('strongBuy', 0) + recent.get('buy', 0)
                                older_bullish = older.get('strongBuy', 0) + older.get('buy', 0)
                                
                                recent_total = recent.sum()
                                older_total = older.sum()
                                
                                if recent_total > 0 and older_total > 0:
                                    recent_pct = safe_divide(recent_bullish, recent_total, neutral=0.0)
                                    older_pct = safe_divide(older_bullish, older_total, neutral=0.0)
                                    
                                    # Positive score if recommendations improving
                                    analyst_scores[ticker] = recent_pct - older_pct
                                else:
                                    analyst_scores[ticker] = 0.0  # Neutral if no valid data
                            else:
                                analyst_scores[ticker] = 0.0  # Neutral if insufficient data
                        else:
                            analyst_scores[ticker] = 0.0  # Neutral if no valid recommendations
                    else:
                        analyst_scores[ticker] = 0.0  # Neutral if no recommendation data
                        
                except Exception as e:
                    print(f"    Error processing analyst data for {ticker}: {e}")
                    analyst_scores[ticker] = 0.0  # Neutral on error
                    continue
            
            # Rate limiting
            time.sleep(0.5)
            
        except Exception as e:
            print(f"    Error processing analyst batch {batch}: {e}")
            # Set neutral scores for failed batch
            for ticker in batch:
                analyst_scores[ticker] = 0.0
            continue
    
    return analyst_scores

def get_institutional_flow(tickers):
    """Check if institutions are accumulating"""
    inst_flows = {}
    
    print(f"Fetching institutional holdings for {len(tickers)} tickers...")
    
    # Process in batches for efficiency
    for batch in chunks(tickers, 15):  # Smaller batches for institutional data
        try:
            t = Ticker(batch)
            holders = t.institution_ownership
            
            for ticker in batch:
                try:
                    if holders and ticker in holders:
                        holding_data = holders[ticker]
                        if isinstance(holding_data, pd.DataFrame) and len(holding_data) > 0:
                            # Check trend in institutional ownership
                            if len(holding_data) >= 10:
                                recent_pct = holding_data['pctHeld'].head(10).mean()
                                older_pct = holding_data['pctHeld'].tail(10).mean()
                            elif len(holding_data) >= 5:
                                # Use available data if less than 10 records
                                mid_point = len(holding_data) // 2
                                recent_pct = holding_data['pctHeld'].head(mid_point).mean()
                                older_pct = holding_data['pctHeld'].tail(mid_point).mean()
                            else:
                                recent_pct = np.nan
                                older_pct = np.nan
                            
                            if pd.notna(recent_pct) and pd.notna(older_pct):
                                # Positive if institutions increasing positions
                                inst_flows[ticker] = 1.0 if recent_pct > older_pct else -1.0
                            else:
                                inst_flows[ticker] = 0.0  # Neutral if no valid data
                        else:
                            inst_flows[ticker] = 0.0  # Neutral if no valid holdings data
                    else:
                        inst_flows[ticker] = 0.0  # Neutral if no holdings data
                        
                except Exception as e:
                    print(f"    Error processing institutional data for {ticker}: {e}")
                    inst_flows[ticker] = 0.0  # Neutral on error
                    continue
            
            # Rate limiting (institutional data is intensive)
            time.sleep(0.8)
            
        except Exception as e:
            print(f"    Error processing institutional batch {batch}: {e}")
            # Set neutral scores for failed batch
            for ticker in batch:
                inst_flows[ticker] = 0.0
            continue
    
    return inst_flows

def _attach_forward_metrics(meta: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Attach forward-looking metrics to metadata"""
    forward_data = calculate_forward_metrics(tickers)
    
    meta = meta.copy()
    
    # Add forward metrics columns
    meta['forward_pe'] = meta['ticker'].map(lambda x: forward_data.get(x, {}).get('forward_pe', np.nan)).astype(float)
    meta['peg_ratio'] = meta['ticker'].map(lambda x: forward_data.get(x, {}).get('peg_ratio', np.nan)).astype(float)
    meta['price_to_book'] = meta['ticker'].map(lambda x: forward_data.get(x, {}).get('price_to_book', np.nan)).astype(float)
    meta['enterprise_to_ebitda'] = meta['ticker'].map(lambda x: forward_data.get(x, {}).get('enterprise_to_ebitda', np.nan)).astype(float)
    meta['price_to_forward_earnings'] = meta['ticker'].map(lambda x: forward_data.get(x, {}).get('price_to_forward_earnings', np.nan)).astype(float)
    
    return meta

def _attach_earnings_sentiment(meta: pd.DataFrame, tickers: List[str]) -> pd.DataFrame:
    """Attach earnings history and options sentiment to metadata"""
    # Get earnings surprise analysis
    earnings_scores = estimate_revisions_from_earnings(tickers)
    
    # Get options sentiment
    options_scores = get_options_sentiment(tickers)
    
    meta = meta.copy()
    
    # Add earnings surprise ratio (0-1, higher = more positive surprises)
    meta['earnings_surprise_ratio'] = meta['ticker'].map(lambda x: earnings_scores.get(x, 0.5)).astype(float)
    
    # Add options sentiment (0 = bearish, 0.5 = neutral, 1 = bullish)
    meta['options_sentiment'] = meta['ticker'].map(lambda x: options_scores.get(x, 0.5)).astype(float)
    
    return meta

def _attach_growth_from_is(meta: pd.DataFrame, tickers: List[str], workers: int = 12) -> pd.DataFrame:
    """Fetch quarterly income statements to calculate accurate YoY growth rates"""
    
    def yoy(series):
        if series is None or len(series) < 8:
            return np.nan
        recent = series.iloc[:4].sum()
        prior  = series.iloc[4:8].sum()
        if prior == 0 or np.isnan(prior):
            return np.nan
        return safe_divide(recent - prior, abs(prior), neutral=np.nan)

    out_rev = {}
    out_eps = {}
    
    # Process each ticker individually to get income statement data
    for ticker in tickers:
        try:
            t = Ticker(ticker)
            is_q = t.income_statement(frequency='q', trailing=True)
            
            if is_q is not None and not is_q.empty:
                # Sort by date (most recent first)
                d = is_q.sort_values("asOfDate", ascending=False)
                rev = d.get("TotalRevenue")
                eps = d.get("DilutedEPS")
                
                out_rev[ticker] = yoy(rev) if rev is not None else np.nan
                out_eps[ticker] = yoy(eps) if eps is not None else np.nan
            else:
                out_rev[ticker] = np.nan
                out_eps[ticker] = np.nan
                
        except Exception as e:
            print(f"    Error processing {ticker}: {e}")
            out_rev[ticker] = np.nan
            out_eps[ticker] = np.nan
            continue
        
        # Rate limiting
        time.sleep(0.1)

    meta = meta.copy()
    meta["q_rev_g"] = meta["ticker"].map(out_rev).astype(float)
    meta["q_eps_g"] = meta["ticker"].map(out_eps).astype(float)
    return meta

def fetch_screener_tickers(screener_name: str, count: int = 250) -> List[str]:
    """Fetch tickers from yahooquery screeners with caching"""
    # Try cache first
    cache_key = f"screener_{screener_name}_{count}.pkl"
    cached = load_cache(cache_key, max_age_hours=6)  # Cache for 6 hours
    if cached is not None:
        print(f"Using cached data for screener '{screener_name}': {len(cached)} tickers")
        return cached
    
    try:
        s = Screener()
        result = s.get_screeners(screener_name, count=count)
        
        if screener_name in result and 'quotes' in result[screener_name]:
            all_tickers = [quote['symbol'] for quote in result[screener_name]['quotes']]
            
            # Filter out mutual funds, ETFs, and other non-stock instruments
            # Mutual funds typically have 5-letter tickers ending in X
            # ETFs often have 3-4 letter tickers
            filtered_tickers = []
            for ticker in all_tickers:
                ticker = ticker.upper()
                # Skip mutual funds (5+ letters ending in X)
                if len(ticker) >= 5 and ticker.endswith('X'):
                    continue
                # Skip common ETF patterns
                if ticker in ['SPY', 'QQQ', 'IWM', 'VTI', 'VOO', 'VEA', 'VWO', 'BND', 'AGG', 'TLT']:
                    continue
                # Skip tickers with special suffixes
                if any(suffix in ticker for suffix in ['.W', '.U', '.WS', '.RT', '.R', '.P', '.A', '.B']):
                    continue
                filtered_tickers.append(ticker)
            
            # Cache the results
            cache_data(filtered_tickers, cache_key)
            
            print(f"Fetched {len(all_tickers)} tickers from screener '{screener_name}', filtered to {len(filtered_tickers)} stocks")
            return filtered_tickers
        else:
            print(f"No data found for screener '{screener_name}'")
            return []
    except Exception as e:
        print(f"Error fetching screener data for '{screener_name}': {e}")
        return []

def fetch_all_screener_tickers(count: int = 250) -> List[str]:
    """Fetch tickers from all available Yahoo screeners and combine into deduplicated list"""
    all_screeners = [
        # Value screens
        'undervalued_large_caps',
        'undervalued_growth_stocks',
        
        # Momentum screens  
        'day_gainers',
        'most_actives',
        'small_cap_gainers',
        'aggressive_small_caps',
        
        # Technical screens
        'most_shorted_stocks',
        
        # Growth screens
        'growth_technology_stocks',
        
    ]
    
    print(f"Fetching tickers from {len(all_screeners)} screeners...")
    all_tickers = []
    
    for screener in all_screeners:
        print(f"  Fetching from '{screener}'...")
        tickers = fetch_screener_tickers(screener, count)
        all_tickers.extend(tickers)
        time.sleep(1)  # Rate limiting between screener calls
    
    # Remove duplicates while preserving order
    seen = set()
    unique_tickers = []
    for ticker in all_tickers:
        if ticker not in seen:
            seen.add(ticker)
            unique_tickers.append(ticker)
    
    print(f"Combined {len(all_tickers)} total tickers from all screeners")
    print(f"After removing duplicates: {len(unique_tickers)} unique tickers")
    
    return unique_tickers

def rapid_momentum_screen(symbols: List[str], top_n: int = 500) -> List[str]:
    """
    Quick momentum-based pre-filter using only price data
    """
    print(f"Rapid screening {len(symbols)} stocks by momentum...")
    momentum_scores = {}
    
    # Process in large batches (yahooquery handles this well)
    for batch in chunks(symbols, 100):  # Larger batches for price-only data
        try:
            t = Ticker(batch)
            # Get only 3 months of data for speed
            hist = t.history(period='3mo')
            
            if hist is not None and not hist.empty:
                for symbol in batch:
                    try:
                        if hasattr(hist.index, 'levels') and 'symbol' in hist.index.names:
                            if symbol in hist.index.get_level_values('symbol'):
                                prices = hist.xs(symbol, level='symbol')['close']
                                if len(prices) > 20:
                                    # Simple momentum: recent vs 3 months ago
                                    mom_3m = (prices.iloc[-1] / prices.iloc[0] - 1)
                                    momentum_scores[symbol] = mom_3m
                        else:
                            # Single ticker case
                            if len(batch) == 1 and not hist.empty:
                                prices = hist['close']
                                if len(prices) > 20:
                                    mom_3m = (prices.iloc[-1] / prices.iloc[0] - 1)
                                    momentum_scores[symbol] = mom_3m
                    except:
                        continue
            
            time.sleep(0.1)  # Minimal delay for price data
        except:
            continue
    
    # Return top momentum stocks
    sorted_stocks = sorted(momentum_scores.items(), key=lambda x: x[1], reverse=True)
    print(f"Found momentum data for {len(momentum_scores)} stocks, returning top {min(top_n, len(sorted_stocks))}")
    return [s[0] for s in sorted_stocks[:top_n]]


def prethin_by_dollar_volume_yq(symbols: List[str], prethin: int, lookback_days: int) -> List[str]:
    """Pre-thin universe by dollar volume using yahooquery"""
    lb = max(60, min(120, lookback_days))
    prices, volumes = fetch_prices_yahooquery(symbols, lb)
    if prices.empty or volumes.empty:
        return symbols[:prethin]
    px = prices.tail(21).median()
    vol = volumes.tail(21).median()
    keep = (px * vol).sort_values(ascending=False).index.tolist()[:prethin]
    return keep

def fetch_technical_insights(tickers: List[str]) -> Dict[str, Dict]:
    """Fetch technical insights for given tickers"""
    insights = {}
    
    print(f"Fetching technical insights for {len(tickers)} tickers...")
    
    # Process in batches to avoid overwhelming the API
    for batch in chunks(tickers, 5):
        try:
            ticker_obj = Ticker(batch)
            tech_insights = ticker_obj.technical_insights
            
            if tech_insights:
                for ticker in batch:
                    if ticker in tech_insights:
                        insights[ticker] = tech_insights[ticker]
            
            # Rate limiting
            time.sleep(1)
            
        except Exception as e:
            print(f"Error fetching technical insights for batch {batch}: {e}")
            continue
    
    return insights

def explain_pick(ticker: str, comp: pd.DataFrame, meta: pd.DataFrame, tech_insights: Dict = None) -> str:
    """Generate explanation for a pick with technical insights"""
    row = comp.loc[ticker]
    meta_row = meta[meta["ticker"] == ticker].iloc[0]
    
    sector = meta_row["sector"]
    industry = meta_row["industry"]
    longName = meta_row["longName"]
    price = meta_row["price"]
    marketCap = meta_row["marketCap"]
    
    # Format market cap
    if marketCap >= 1e12:
        mcap_str = f"${marketCap/1e12:.1f}T"
    elif marketCap >= 1e9:
        mcap_str = f"${marketCap/1e9:.1f}B"
    else:
        mcap_str = f"${marketCap/1e6:.1f}M"
    
    # Factor scores
    factors = []
    for factor in ["Value", "Growth", "Profitability", "Revisions", "Momentum"]:
        val = row[factor]
        if pd.isna(val):
            factors.append(f"{factor}: N/A")
        else:
            sign = "+" if val >= 0 else ""
            factors.append(f"{factor}: {sign}{val:.2f}")
    
    factors_str = "  • " + "  • ".join(factors)
    
    # Technical insights
    tech_str = ""
    if tech_insights and ticker in tech_insights:
        tech = tech_insights[ticker]
        
        # Technical events
        if 'instrumentInfo' in tech and 'technicalEvents' in tech['instrumentInfo']:
            events = tech['instrumentInfo']['technicalEvents']
            short_term = events.get('shortTermOutlook', {})
            long_term = events.get('longTermOutlook', {})
            
            tech_str += f"\nTechnical Analysis (Trading Central):"
            tech_str += f"\n  • Short-term: {short_term.get('direction', 'N/A')} ({short_term.get('scoreDescription', 'N/A')})"
            tech_str += f"\n  • Long-term: {long_term.get('direction', 'N/A')} ({long_term.get('scoreDescription', 'N/A')})"
        
        # Key technicals
        if 'instrumentInfo' in tech and 'keyTechnicals' in tech['instrumentInfo']:
            key_tech = tech['instrumentInfo']['keyTechnicals']
            support = key_tech.get('support')
            resistance = key_tech.get('resistance')
            if support and resistance:
                tech_str += f"\n  • Support: ${support:.2f} | Resistance: ${resistance:.2f}"
        
        # Valuation
        if 'instrumentInfo' in tech and 'valuation' in tech['instrumentInfo']:
            valuation = tech['instrumentInfo']['valuation']
            desc = valuation.get('description', 'N/A')
            discount = valuation.get('discount', 'N/A')
            tech_str += f"\n  • Valuation: {desc} ({discount})"
        
        # Recommendation
        if 'recommendation' in tech:
            rec = tech['recommendation']
            rating = rec.get('rating', 'N/A')
            target = rec.get('targetPrice', 'N/A')
            if target != 'N/A':
                tech_str += f"\n  • Analyst Rating: {rating} (Target: ${target:.2f})"
            else:
                tech_str += f"\n  • Analyst Rating: {rating}"
    
    # Reasoning
    trend_ok = row["trend_ok"]
    weekly_persist = row["weekly_persist"]
    
    reasoning = f"  - Uptrend confirmed (50d>200d) with persistent top-half weekly momentum (≥8/12)"
    
    return f"""{ticker} — {longName}  |  Sector: {sector}
Price: ${price:.2f} | Market Cap: {mcap_str}
Factor z-scores (sector-relative):
{factors_str}
Sustained-quality proxy: trend_ok={trend_ok:.0f}, weekly_persist={weekly_persist:.0f}/12{tech_str}
Reasoning:
{reasoning}"""

def llm_memo(summary: str, model: str = "llama3") -> str:
    """Generate LLM memo using Ollama"""
    try:
        prompt = f"Write a crisp 6-8 sentence memo justifying a stock pick based on:\n\n{summary}\n\nAvoid hype; cite the strongest factor evidence plainly."
        response = ollama.generate(model=model, prompt=prompt)
        return response['response'].strip()
    except Exception as e:
        return f"(LLM memo unavailable: {e})"

# -----------------------
# Main
# -----------------------
def main():
    # Configuration constants
    MIN_UNIVERSE_SIZE = 20
    
    parser = argparse.ArgumentParser(description="Alpha Picks screener using yahooquery")
    
    # Universe selection
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tickers", type=str, help="Path to tickers.txt (one per line)")
    group.add_argument("--screener", type=str, help="Yahoo screener name (e.g., 'undervalued_large_caps', 'undervalued_growth_stocks',  'most_actives', 'day_gainers', 'day_losers', 'most_shorted_stocks', 'small_cap_gainers', 'aggressive_small_caps' )")
    group.add_argument("--all-screeners", action="store_true", help="Combine tickers from all available Yahoo screeners")
    
    parser.add_argument("--max-tickers", type=int, default=350, help="Hard cap on universe size")
    parser.add_argument("--screener-count", type=int, default=250, help="Number of tickers to fetch from screener")
    parser.add_argument("--prethin", type=int, default=220, help="Take top-N by 21d median dollar volume before fundamentals")
    parser.add_argument("--rapid-screen", type=int, default=None, help="Use rapid momentum screening to pre-filter to top N stocks")
    parser.add_argument("--min-dollar-vol", type=float, default=1e7, help="Drop names with 21d median $-volume below this (e.g., 1e7 = $10M)")
    parser.add_argument("--lookback-days", type=int, default=400, help="Daily price lookback")
    parser.add_argument("--out", type=str, default="picks.csv", help="Output CSV path")
    parser.add_argument("--explain", action="store_true", help="Print reasoning for the top 2")
    parser.add_argument("--enhanced", action="store_true", help="Use enhanced composite with all yahooquery signals (analyst, institutional, options)")
    args = parser.parse_args()
    
    # Load universe
    if args.all_screeners:
        # Use all yahooquery screeners combined
        print("Using all Yahoo screeners combined")
        universe = fetch_all_screener_tickers(args.screener_count)
        if not universe:
            print("Failed to fetch tickers from screeners. Exiting.")
            sys.exit(1)
    elif args.screener:
        # Use yahooquery screener
        print(f"Using Yahoo screener: {args.screener}")
        universe = fetch_screener_tickers(args.screener, args.screener_count)
        if not universe:
            print("Failed to fetch tickers from screener. Exiting.")
            sys.exit(1)
    else:
        # Use tickers file
        with open(args.tickers) as f:
            lines = [x.strip() for x in f if x.strip()]
        
        # Check if it's a CSV file (contains pipes or commas)
        if '|' in lines[0] or ',' in lines[0]:
            # CSV format - extract first column (ticker symbol)
            universe = []
            for line in lines:
                if '|' in line:
                    parts = line.split('|')
                    ticker = parts[0].strip().upper()
                    # Check if it's an ETF or other instrument (7th column indicates ETF)
                    is_etf = len(parts) > 6 and parts[6].strip().upper() == 'Y'
                else:
                    ticker = line.split(',')[0].strip().upper()
                    is_etf = False
                
                # Skip header row, invalid tickers, and ETFs
                if (ticker not in ['SYMBOL', 'TICKER', 'STOCK', 'COMPANY'] and 
                    ticker and not is_etf and
                    not any(suffix in ticker for suffix in ['.W', '.U', '.WS', '.RT', '.R', '.P', '.A', '.B'])):
                    universe.append(ticker)
        else:
            # Simple text format - one ticker per line
            universe = [x.strip().upper() for x in lines]
    
    universe = universe[:args.max_tickers]
    print(f"Universe size: {len(universe)}")

    # Optional rapid momentum screening (fastest filter)
    if args.rapid_screen and len(universe) > args.rapid_screen:
        print(f"Rapid momentum screening to top {args.rapid_screen}...")
        universe = rapid_momentum_screen(universe, args.rapid_screen)
        print(f"After rapid screen: {len(universe)}")
    
    # Check minimum universe size
    if len(universe) < MIN_UNIVERSE_SIZE:
        print(f"Universe too small ({len(universe)} stocks). Need at least {MIN_UNIVERSE_SIZE}.")
        sys.exit(1)

    # Optional liquidity pre-thin (especially helpful with a full NASDAQ dump)
    if args.prethin and len(universe) > args.prethin:
        print(f"Pre-thinning to top {args.prethin} by 21d median dollar volume...")
        universe = prethin_by_dollar_volume_yq(universe, args.prethin, args.lookback_days)
        print(f"After pre-thin: {len(universe)}")
    
    # Fetch metadata
    print("Fetching company data...")
    meta = fetch_info_block_yahooquery(universe)
    if meta.empty:
        print("Failed to pull metadata. Exiting.")
        sys.exit(1)
    
    print(f"Metadata fetched: {len(meta)} stocks")
    
    # Enhance growth data with quarterly income statements
    print("Fetching quarterly income statements for accurate growth data...")
    meta = _attach_growth_from_is(meta, universe)
    
    print("Fetching earnings revision data...")
    meta = _attach_revisions_data(meta, universe)
    
    print("Fetching forward-looking metrics...")
    meta = _attach_forward_metrics(meta, universe)
    
    print("Analyzing earnings history and options sentiment...")
    meta = _attach_earnings_sentiment(meta, universe)
    
    # Debug: Show sample data
    if not meta.empty:
        print("\nSample data:")
        sample_cols = ['ticker', 'price', 'marketCap', 'sector', 'pe', 'ps', 'roe', 'pmarg', 'q_rev_g', 'q_eps_g', 'forward_pe', 'peg_ratio', 'earnings_surprise_ratio', 'options_sentiment']
        available_cols = [col for col in sample_cols if col in meta.columns]
        print(meta[available_cols].head())
    
    # Apply eligibility
    elig = apply_eligibility(meta)
    meta_elig = meta[elig].copy()
    print(f"Eligible after basic screens: {len(meta_elig)}")
    
    if len(meta_elig) == 0 and len(meta) > 0:
        print("Debug eligibility criteria:")
        print(f"Price > 10: {(meta['price'].fillna(0) > 10).sum()}")
        print(f"Market Cap > 5e8: {(meta['marketCap'].fillna(0) > 5e8).sum()}")
        print(f"Has sector: {(meta['sector'].astype(str).str.len() > 0).sum()}")
        print(f"Price stats: min={meta['price'].min():.2f}, max={meta['price'].max():.2f}")
        print(f"Market Cap stats: min={meta['marketCap'].min():.2e}, max={meta['marketCap'].max():.2e}")
    
    if meta_elig.empty:
        print("No eligible stocks. Exiting.")
        sys.exit(1)
    
    # Fetch prices
    print("Fetching price data...")
    prices, volumes = fetch_prices_yahooquery(meta_elig["ticker"].tolist(), args.lookback_days)
    prices = prices.dropna(axis=1, how="all")  # Only remove columns that are entirely NaN
    
    if prices.empty:
        print("No price data. Exiting.")
        sys.exit(1)
    
    print(f"Price data: {prices.shape}")
    
    # Enforce liquidity floor (e.g., $10M median daily $-vol)
    px21 = prices.tail(21).median()
    v21 = volumes.tail(21).median()
    dvol = (px21 * v21)
    liquid = dvol[dvol >= args.min_dollar_vol].index
    meta_elig = meta_elig[meta_elig["ticker"].isin(liquid)].copy()
    prices = prices[liquid]
    volumes = volumes[liquid]
    
    print(f"After liquidity filter (min ${args.min_dollar_vol/1e6:.0f}M daily volume): {len(meta_elig)} stocks")
    
    # Align metadata to prices
    keep = meta_elig["ticker"].isin(prices.columns)
    meta_elig = meta_elig[keep].reset_index(drop=True)
    prices = prices[meta_elig["ticker"].tolist()]
    
    # Compute factors
    print("Computing factors...")
    prices_dict = compute_returns_and_trend(prices)
    
    if args.enhanced:
        print("Using enhanced composite with all yahooquery signals...")
        comp = build_enhanced_factor_table(meta_elig, prices_dict, meta_elig["ticker"].tolist())
        composite_col = "EnhancedComposite"
    else:
        comp = build_factor_table(meta_elig, prices_dict)
        composite_col = "Composite"
    
    # Drop rows with too many NaNs
    factor_cols = ["Value","Growth","Profitability","Revisions","Momentum"]
    nan_counts = comp[factor_cols].isna().sum(axis=1)
    good = nan_counts <= 4
    comp = comp[good].copy()
    meta_elig = meta_elig[meta_elig["ticker"].isin(comp.index)].copy()
    
    # Apply sustained quality
    sustained = apply_sustained_quality(comp)
    pool = comp[sustained].copy()
    meta_pool = meta_elig[meta_elig["ticker"].isin(pool.index)].copy()
    
    print(f"Pool after sustained-quality proxy: {len(pool)}")
    
    if pool.empty:
        print("Sustained-quality pool is empty. Using top composite stocks...")
        pool = comp.sort_values(composite_col, ascending=False).head(20)
        meta_pool = meta_elig[meta_elig["ticker"].isin(pool.index)].copy()
    
    # Final ranking
    pool = pool.sort_values(composite_col, ascending=False)
    picks = pick_two(pool, meta_pool)
    
    # Fetch technical insights for top picks
    tech_insights = {}
    if picks:
        tech_insights = fetch_technical_insights(picks)
    
    # Save results
    out_df = (pool
              .reset_index()
              .rename(columns={"index":"ticker"})
              .merge(meta_pool[["ticker","sector","industry","price","marketCap","longName"]], on="ticker", how="left"))
    out_df.to_csv(args.out, index=False)
    
    print(f"Saved ranked pool to {args.out}")
    
    # Print picks
    print("\n=== Monthly Picks (2) ===")
    print("\n".join(picks))
    
    if args.explain:
        print("\n=== Explanations ===")
        for t in picks:
            print()
            expl = explain_pick(t, pool, meta_pool, tech_insights)
            print(expl)
            memo = llm_memo(expl)
            print(f"\nLLM memo:\n{memo}")
    
    # Print top 12
    if args.enhanced:
        head_cols = ["ticker", "EnhancedComposite", "Value", "forward_value", "Growth", "Profitability", 
                     "revision_momentum", "analyst_momentum", "institutional_flow", "options_signal", 
                     "Momentum", "sector", "price", "marketCap"]
        print("\nTop 12 (enhanced composite):")
    else:
        head_cols = ["ticker","Composite","Value","Growth","Profitability","Revisions","Momentum","weekly_persist","trend_ok","sector","price","marketCap"]
        print("\nTop 12 (composite):")
    
    # Only use columns that exist in the dataframe
    available_cols = [col for col in head_cols if col in out_df.columns]
    disp = out_df[available_cols].head(12)
    print(disp.to_string(index=False, float_format="%.3f"))

if __name__ == "__main__":
    main()
