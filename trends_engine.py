"""
trends_engine.py  —  Google Trends Momentum Signal

Academic basis:
  Preis, Moat & Stanley (2013) "Quantifying Trading Behavior in Financial Markets
  Using Google Trends" — demonstrated that search volume changes for financial
  terms predict market movements 1-7 days ahead.

  Da, Engelberg & Gao (2011) "In Search of Attention" — showed Google SVI
  (Search Volume Index) predicts next-week stock returns for retail-attention stocks.

What we measure:
  1. Search volume for the ticker symbol (GOOG, AAPL, etc.)
  2. Search volume for the company name + "stock" (e.g. "Google stock")
  3. Search volume for the company name + "earnings" (earnings attention)
  4. Search volume for "buy {ticker}" vs "sell {ticker}" (intent signal)

Signal interpretation:
  - Rising SVI (current week > 4-week avg) = attention spike → usually precedes
    a return move (direction determined by other signals)
  - Very high SVI spike (>2σ above baseline) = often contrarian — panic/FOMO peak
  - "buy" > "sell" queries = retail bullish intent
  - Earnings search spike near earnings date = catalyst attention

No API key required. Uses pytrends (unofficial Google Trends API wrapper).
Requires: pip install pytrends

Rate limits: ~5 requests/minute. We cache results for 12 hours.
"""

import os
import json
import time
import numpy as np
from datetime import datetime, timedelta

try:
    from pytrends.request import TrendReq
    PYTRENDS_AVAILABLE = True
except ImportError:
    PYTRENDS_AVAILABLE = False

import ssl
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

TRENDS_CACHE_DIR = ".trends_cache"
TRENDS_CACHE_TTL = 12    # hours — trends data updates slowly

LOOKBACK_MONTHS  = 3     # months of history for baseline
REQUEST_DELAY    = 1.2   # seconds between pytrends calls (rate limit)


# ═══════════════════════════════════════════════════════════════
#  CACHE
# ═══════════════════════════════════════════════════════════════

def _cache_path(ticker):
    os.makedirs(TRENDS_CACHE_DIR, exist_ok=True)
    return os.path.join(TRENDS_CACHE_DIR, f"{ticker.upper()}.json")

def _load_cache(ticker):
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
        saved = datetime.fromisoformat(data['timestamp'])
        age   = datetime.utcnow() - saved
        if age.total_seconds() < TRENDS_CACHE_TTL * 3600:
            h = int(age.total_seconds() // 3600)
            m = int((age.total_seconds() % 3600) // 60)
            return data['result'], f"{h}h{m}m"
    except Exception:
        pass
    return None, None

def _save_cache(ticker, result):
    try:
        with open(_cache_path(ticker), 'w') as f:
            json.dump({'timestamp': datetime.utcnow().isoformat(),
                       'result': result}, f, default=str)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
#  TREND FETCHING
# ═══════════════════════════════════════════════════════════════

def _fetch_trend(pytrends, keywords, timeframe='today 3-m', log_fn=print):
    """
    Fetches interest-over-time for a list of keywords.
    Returns DataFrame or None.
    """
    try:
        time.sleep(REQUEST_DELAY)
        pytrends.build_payload(keywords, cat=0, timeframe=timeframe,
                               geo='', gprop='')
        df = pytrends.interest_over_time()
        if df is None or df.empty:
            return None
        return df
    except Exception as e:
        log_fn(f"    ⚠️  Trends fetch error for '{keywords}': {str(e)[:80]}")
        return None


def compute_momentum(series):
    """
    Computes momentum signals from a Google Trends time series.
    Returns dict of momentum metrics.
    """
    if series is None or len(series) < 4:
        return None

    values = series.values.astype(float)

    # Current value (most recent week)
    current = float(values[-1])

    # Baselines
    mean_4w  = float(np.mean(values[-4:]))    # 4-week moving avg
    mean_12w = float(np.mean(values))          # full window avg
    std_12w  = float(np.std(values))           # volatility of search interest

    # Z-score: how unusual is current attention?
    z_score  = (current - mean_12w) / std_12w if std_12w > 0 else 0.0

    # Trend direction: is search interest rising or falling?
    if len(values) >= 8:
        recent_slope = np.polyfit(range(4), values[-4:], 1)[0]   # last 4 weeks
    else:
        recent_slope = 0.0

    # Week-over-week change
    wow_change = ((current - values[-2]) / values[-2]
                  if values[-2] > 0 else 0.0)

    return {
        'current'     : round(current, 1),
        'mean_4w'     : round(mean_4w, 1),
        'mean_12w'    : round(mean_12w, 1),
        'z_score'     : round(float(z_score), 3),
        'wow_change'  : round(float(wow_change), 3),
        'trend_slope' : round(float(recent_slope), 3),
    }


def momentum_to_score(momentum, contrarian_threshold=2.0):
    """
    Converts momentum metrics to a directional score in [-1, +1].

    Logic:
    - Moderate attention spike (z > 0.5): mildly positive (attention = interest)
    - Very large spike (z > contrarian_threshold): slightly negative (FOMO peak, contrarian)
    - Rising trend (slope > 0): positive contribution
    - Falling trend: negative contribution
    - WoW surge > 50%: positive but capped (could be panic or excitement)
    """
    if momentum is None:
        return 0.0

    z     = momentum['z_score']
    slope = momentum['trend_slope']
    wow   = momentum['wow_change']

    # Z-score contribution: peaks become contrarian
    if abs(z) < 0.5:
        z_contrib = 0.0
    elif z > contrarian_threshold:
        z_contrib = -0.3   # contrarian at extreme spike
    elif z > 0:
        z_contrib = min(z * 0.2, 0.4)
    else:
        z_contrib = max(z * 0.15, -0.3)

    # Trend slope contribution
    slope_norm = np.clip(slope / 5.0, -0.3, 0.3)

    # WoW contribution (dampened)
    wow_contrib = np.clip(wow * 0.2, -0.2, 0.2)

    total = float(np.clip(z_contrib + slope_norm + wow_contrib, -1.0, 1.0))
    return round(total, 4)


# ═══════════════════════════════════════════════════════════════
#  TOP-LEVEL ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def run_trends_analysis(ticker, company_name, force_refresh=False, log_fn=print):
    """
    Full Google Trends pipeline.
    Returns dict with keys: trends_score, momentum_data, queries, error.
    """
    if not PYTRENDS_AVAILABLE:
        return {'error': 'pytrends not installed. Run: pip install pytrends',
                'trends_score': None, 'cache_info': 'live'}

    if not force_refresh:
        cached, age = _load_cache(ticker)
        if cached is not None:
            log_fn(f"  💾  Trends cache hit (age: {age})")
            return {**cached, 'cache_info': f'cached ({age})'}

    log_fn(f"  📈  Fetching Google Trends for {ticker}...")

    try:
        pytrends = TrendReq(hl='en-US', tz=360, timeout=(5, 10),
                            retries=2, backoff_factor=0.5)
    except Exception as e:
        return {'error': f"pytrends init failed: {e}. Run: pip install pytrends",
                'trends_score': None, 'cache_info': 'live'}

    # Get first word of company name for queries (e.g. "Alphabet" → "Alphabet")
    name_word = company_name.split()[0] if company_name else ticker

    queries = {
        'ticker_symbol': ticker.upper(),
        'stock_query'  : f"{name_word} stock",
        'buy_intent'   : f"buy {ticker.upper()}",
        'earnings'     : f"{ticker.upper()} earnings",
    }

    momentum_data = {}
    scores        = {}

    for q_name, keyword in queries.items():
        log_fn(f"    → '{keyword}'")
        df = _fetch_trend(pytrends, [keyword], timeframe='today 3-m', log_fn=log_fn)
        if df is not None and keyword in df.columns:
            m = compute_momentum(df[keyword])
            if m:
                momentum_data[q_name] = {**m, 'keyword': keyword}
                scores[q_name] = momentum_to_score(m)
                log_fn(f"      z={m['z_score']:+.2f}, "
                       f"WoW={m['wow_change']*100:+.1f}%, "
                       f"score={scores[q_name]:+.3f}")

    if not scores:
        return {'error': 'No trend data returned (rate limited or no data).',
                'trends_score': None, 'cache_info': 'live'}

    # Buy intent vs general ticker search — separate signal
    buy_score = scores.get('buy_intent', 0.0)

    # Weighted composite — ticker symbol and stock query are most reliable
    weights = {
        'ticker_symbol': 0.35,
        'stock_query'  : 0.30,
        'buy_intent'   : 0.25,
        'earnings'     : 0.10,
    }
    total_w = sum(weights[k] for k in scores if k in weights)
    if total_w > 0:
        composite = sum(scores[k] * weights[k] for k in scores if k in weights) / total_w
    else:
        composite = 0.0

    composite = float(np.clip(composite, -1.0, 1.0))

    # Summarise for display
    ticker_m = momentum_data.get('ticker_symbol', {})
    log_fn(f"  ✅  Trends Score: {composite:+.4f}  "
           f"(ticker z-score: {ticker_m.get('z_score', 0):+.2f})")

    result = {
        'trends_score' : {
            'composite'   : round(composite, 4),
            'by_query'    : scores,
            'momentum'    : momentum_data,
            'buy_intent_score': buy_score,
        },
        'cache_info' : 'live',
        'error'      : None,
    }
    _save_cache(ticker, result)
    return result
