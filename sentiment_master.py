import sys
import argparse
import requests
import numpy as np
import os
import ssl
import nltk
import json
import hashlib
import yfinance as yf
from datetime import datetime, timedelta
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# --- BYPASS SSL & PREP NLTK ---
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

nltk.download('vader_lexicon', quiet=True)

# ── Macro engine (optional — graceful fallback if NewsAPI key missing) ──
try:
    from macro_engine import run_macro_analysis, print_macro_summary
    MACRO_AVAILABLE = True
except ImportError:
    MACRO_AVAILABLE = False

# ── Fundamentals engine (requires yfinance, always bundled) ──────────
try:
    from fundamentals_engine import run_fundamental_analysis, FUNDAMENTAL_HORIZON_WEIGHT
    FUNDAMENTALS_AVAILABLE = True
except ImportError:
    FUNDAMENTALS_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════
#  CACHE LAYER
#  Saves raw Alpha Vantage API responses to .json files so the
#  script can be run multiple times without burning API calls.
#  Cache is keyed by ticker + months, expires after CACHE_TTL_HOURS.
# ═══════════════════════════════════════════════════════════════

CACHE_DIR      = ".av_cache"
CACHE_TTL_HOURS = 6   # how long before a cached response is considered stale


def _cache_path(ticker, months):
    """Returns the filepath for a given ticker+months cache entry."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    key = hashlib.md5(f"{ticker.upper()}_{months}".encode()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{ticker.upper()}_{months}mo_{key}.json")


def load_cache(ticker, months):
    """
    Returns (raw_api_dict, age_str) if a valid, non-stale cache exists.
    Returns (None, None) if missing or expired.
    """
    path = _cache_path(ticker, months)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
        saved_at = datetime.fromisoformat(wrapper['saved_at'])
        age      = datetime.now() - saved_at
        if age > timedelta(hours=CACHE_TTL_HOURS):
            return None, None   # stale
        age_str = f"{int(age.total_seconds() // 3600)}h {int((age.total_seconds() % 3600) // 60)}m"
        return wrapper['data'], age_str
    except Exception:
        return None, None   # corrupt cache — ignore it


def save_cache(ticker, months, raw_data):
    """Saves the raw API response dict to a cache file."""
    path = _cache_path(ticker, months)
    try:
        wrapper = {
            'saved_at': datetime.now().isoformat(),
            'ticker'  : ticker.upper(),
            'months'  : months,
            'data'    : raw_data,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(wrapper, f, indent=2)
    except Exception as e:
        print(f"  ⚠️  Cache write failed (non-fatal): {e}")


def clear_cache(ticker=None, months=None):
    """
    Clears cache entries.
    If ticker is given, clears only that ticker's entries.
    If neither is given, clears everything in CACHE_DIR.
    """
    if not os.path.exists(CACHE_DIR):
        print("  No cache directory found — nothing to clear.")
        return
    removed = 0
    for fname in os.listdir(CACHE_DIR):
        if not fname.endswith(".json"):
            continue
        if ticker is None or fname.startswith(ticker.upper()):
            os.remove(os.path.join(CACHE_DIR, fname))
            removed += 1
    print(f"  🗑️  Cleared {removed} cache file(s) from {CACHE_DIR}/")


# ═══════════════════════════════════════════════════════════════
#  SHARED UTILITIES
# ═══════════════════════════════════════════════════════════════

def get_api_key(filename="AlphavantageAPI.txt"):
    """Reads the Alpha Vantage API key from a local text file."""
    try:
        with open(filename, "r") as f:
            key = f.read().strip()
            if not key:
                print(f"Error: {filename} is empty.")
                sys.exit(1)
            return key
    except FileNotFoundError:
        print(f"Error: {filename} not found. Please create it and paste your key.")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)


def print_legend():
    """Prints a pragmatic guide to the scoring system."""
    print("\n" + "=" * 25 + " SCORE LEGEND " + "=" * 25)
    print(f"{'Score Range':<15} | {'Sentiment':<12} | {'Market Context'}")
    print("-" * 65)
    print(f"{'+0.50 to +1.0':<15} | {'Extreme Buy':<12} | {'Major positive catalyst'}")
    print(f"{'+0.05 to +0.50':<15} | {'Bullish':<12} | {'Positive momentum'}")
    print(f"{'-0.05 to +0.05':<15} | {'Neutral':<12} | {'No news or mixed signals'}")
    print(f"{'-0.50 to -0.05':<15} | {'Bearish':<12} | {'Negative pressure'}")
    print(f"{'-1.0 to -0.50':<15} | {'Extreme Sell':<12} | {'Significant bad news'}")
    print("-" * 65)
    print("Relative Strength: > 0.2 means the stock is 'leading' the market.")
    print("Relative Strength: < -0.2 means the stock is 'lagging' the market.")
    print("=" * 65 + "\n")


# ═══════════════════════════════════════════════════════════════
#  MODE 1 — HISTORICAL SENTIMENT  (Alpha Vantage)
# ═══════════════════════════════════════════════════════════════

def get_historical_sentiment(ticker, months=6, force_refresh=False):
    """
    Fetches news sentiment from Alpha Vantage for the past N months.
    Results are cached locally for CACHE_TTL_HOURS to avoid burning API calls.

    force_refresh=True bypasses the cache and always hits the API.
    """
    end_date   = datetime.now()
    start_date = end_date - timedelta(days=30 * months)

    # ── Try cache first ───────────────────────────────────────────
    if not force_refresh:
        cached_data, age_str = load_cache(ticker, months)
        if cached_data is not None:
            print(f"  💾 Using cached API response  (age: {age_str}, TTL: {CACHE_TTL_HOURS}h)")
            print(f"     To force a fresh fetch:  --refresh")
            return _parse_av_response(cached_data, ticker, months, start_date, end_date)

    # ── Hit the API ───────────────────────────────────────────────
    api_key   = get_api_key()
    time_from = start_date.strftime("%Y%m%dT%H%M")
    url = (
        f"https://www.alphavantage.co/query?function=NEWS_SENTIMENT"
        f"&tickers={ticker}&time_from={time_from}&sort=LATEST&limit=100&apikey={api_key}"
    )

    try:
        print(f"  🌐 Fetching live data from Alpha Vantage API...")
        response = requests.get(url)
        raw      = response.json()

        # Detect API rate-limit / error responses before caching
        if "feed" not in raw:
            note = raw.get('Note', raw.get('Information', 'No data found'))
            # If it looks like a rate-limit message, warn loudly
            if 'call frequency' in note.lower() or 'limit' in note.lower():
                return None, (
                    f"API rate limit hit: {note}\n"
                    f"  💡 Tip: Run again after the limit resets — "
                    f"cached responses will be used automatically."
                )
            return None, f"API Note: {note}"

        # Good response — save to cache
        save_cache(ticker, months, raw)
        print(f"  ✅ API response saved to cache ({CACHE_DIR}/)")

        return _parse_av_response(raw, ticker, months, start_date, end_date)

    except Exception as e:
        return None, str(e)


def _parse_av_response(raw, ticker, months, start_date, end_date):
    """Parses a raw Alpha Vantage feed dict into the standard result format."""
    scores          = []
    headlines       = []
    cutoff_date_int = int(start_date.strftime("%Y%m%d"))

    for item in raw.get('feed', []):
        pub_date_int = int(item['time_published'][:8])

        # Skip articles older than the cutoff
        if pub_date_int < cutoff_date_int:
            continue

        for t_data in item.get('ticker_sentiment', []):
            if t_data['ticker'].upper() == ticker.upper():
                score = float(t_data['ticker_sentiment_score'])
                scores.append(score)
                headlines.append({
                    'title': item['title'],
                    'score': score,
                    'time' : item['time_published'],
                })

    if not scores:
        return None, f"All news returned was older than {months} months. No recent data."

    return {
        'avg'          : np.mean(scores),
        'count'        : len(scores),
        'headlines'    : headlines[:15],
        'all_headlines': headlines,
        'all_scores'   : scores,
        'start_date'   : start_date,
        'end_date'     : end_date,
    }, None


def run_historical(ticker, months, force_refresh=False):
    print(f"\n--- Analyzing {months} Months of History for {ticker} ---")

    data, error = get_historical_sentiment(ticker, months, force_refresh)
    if error:
        print(f"Error: {error}")
        return

    avg  = data['avg']
    mood = "BULLISH 🚀" if avg > 0.15 else "BEARISH 📉" if avg < -0.15 else "NEUTRAL 😐"

    print(f"Sample Size:       {data['count']} articles")
    print(f"Average Sentiment: {avg:.4f} ({mood})")
    print("-" * 75)
    print(f"{'Date':<12} | {'Score':<6} | Headline")
    print("-" * 75)
    for h in data['headlines']:
        clean_date = f"{h['time'][:4]}-{h['time'][4:6]}-{h['time'][6:8]}"
        icon = "🟢" if h['score'] > 0.1 else "🔴" if h['score'] < -0.1 else "⚪"
        print(f"{clean_date:<12} | {icon} {h['score']:>5.2f} | {h['title'][:80]}...")


# ═══════════════════════════════════════════════════════════════
#  MODE 2 — LIVE / AUGMENTED SENTIMENT  (yFinance + VADER)
# ═══════════════════════════════════════════════════════════════

def analyze_text_list(news_list):
    """Runs VADER sentiment on a list of yFinance news items."""
    analyzer = SentimentIntensityAnalyzer()
    scores    = []
    processed = []

    for n in news_list[:10]:
        content = n.get('content', {})
        title   = content.get('title', n.get('title'))

        if title:
            score = analyzer.polarity_scores(title)['compound']
            scores.append(score)
            processed.append({'title': title, 'score': score})

    avg = np.mean(scores) if scores else 0
    return avg, processed


def get_augmented_sentiment(ticker):
    """Fetches live news via yFinance and scores with VADER, relative to SPY."""
    try:
        t_obj  = yf.Ticker(ticker)
        t_avg, t_headlines = analyze_text_list(t_obj.news)

        m_obj  = yf.Ticker("SPY")
        m_avg, _           = analyze_text_list(m_obj.news)

        return {
            'ticker_avg': t_avg,
            'market_avg': m_avg,
            'relative'  : t_avg - m_avg,
            'headlines' : t_headlines,
        }, None

    except Exception as e:
        return None, str(e)


def run_live(ticker):
    data, error = get_augmented_sentiment(ticker)
    if error:
        print(f"Error: {error}")
        return

    print(f"\n{'#' * 65}")
    print(f"### LIVE SENTIMENT ANALYSIS FOR: {ticker}")
    print(f"{'#' * 65}")
    print(f"Ticker Sentiment:  {data['ticker_avg']:>8.4f}")
    print(f"Market Sentiment:  {data['market_avg']:>8.4f} (SPY)")
    print(f"Relative Strength: {data['relative']:>8.4f}")

    if data['relative'] > 0.15:
        note = "🚀 Ticker is showing independent strength."
    elif data['relative'] < -0.15:
        note = "📉 Ticker is weaker than the broader market."
    else:
        note = "⚖️  Ticker is moving in lockstep with the market."

    print(f"Strategy Note: {note}")
    print("-" * 65)
    for h in data['headlines']:
        icon = "🟢" if h['score'] > 0.05 else "🔴" if h['score'] < -0.05 else "⚪"
        print(f"{icon} {h['score']:>6.2f} | {h['title'][:75]}...")

    print_legend()


# ═══════════════════════════════════════════════════════════════
#  PREDICTION ENGINE
#
#  Methodology:
#    1. Pull real OHLC price data (yFinance) for the same window as sentiment.
#    2. Group Alpha Vantage scores by trading day → daily avg sentiment.
#    3. Pair each day's sentiment with the NEXT trading day's % return.
#    4. Fit a linear regression: return = slope * sentiment + intercept
#       (or use a conservative heuristic if fewer than 3 data pairs).
#    5. Project across THREE horizons: 30 days / 90 days / 1 year
#       - Each uses the same regression slope but applies a mean-reversion
#         dampener (100% / 60% / 25%) to model how news momentum fades.
#       - Volatility band scales with sqrt(days) — random-walk model.
#    6. Output: MIN / AVG / MAX for each horizon with % change vs today.
#    7. Write the full report + quick-glance table to a timestamped .txt.
# ═══════════════════════════════════════════════════════════════

def get_price_data(ticker, start_date, end_date):
    """Fetches OHLC + daily closes from yFinance for the sentiment window."""
    try:
        t_obj     = yf.Ticker(ticker)
        fetch_end = end_date + timedelta(days=5)   # buffer for 'next-day' return
        hist      = t_obj.history(
            start=start_date.strftime("%Y-%m-%d"),
            end=fetch_end.strftime("%Y-%m-%d")
        )
        if hist.empty:
            return None, "yFinance returned no price data for this ticker/window."

        hist.index = hist.index.tz_localize(None)  # strip timezone
        return hist, None
    except Exception as e:
        return None, str(e)


def build_sentiment_price_pairs(all_headlines, price_hist):
    """
    Groups sentiment scores by calendar date, then pairs each date's
    avg sentiment with the NEXT available trading day's return.
    """
    # date_str (YYYYMMDD) → [scores]
    daily_sentiment = {}
    for h in all_headlines:
        date_key = h['time'][:8]   # '20240115T1423' → '20240115'
        daily_sentiment.setdefault(date_key, []).append(h['score'])

    # Normalise yFinance index to plain date objects
    # tz_localize(None) was already called in get_price_data but we
    # defensively handle tz-aware timestamps here too.
    price_by_date = {}
    for ts, row in price_hist.iterrows():
        try:
            if hasattr(ts, 'tz_localize') and ts.tzinfo is not None:
                ts = ts.tz_localize(None)
            d = ts.date()
        except Exception:
            try:
                d = ts.to_pydatetime().date()
            except Exception:
                continue
        price_by_date[d] = float(row['Close'])

    sorted_dates = sorted(price_by_date.keys())
    if not sorted_dates:
        return []

    # Debug info available via _last_pair_debug (set on module for GUI to read)
    debug = {
        'sentiment_dates' : sorted(daily_sentiment.keys()),
        'price_date_range': (sorted_dates[0], sorted_dates[-1]),
        'price_date_count': len(sorted_dates),
        'pairs_attempted' : 0,
        'pairs_found'     : 0,
        'miss_reasons'    : [],
    }

    pairs = []
    for raw_date, scores in daily_sentiment.items():
        try:
            d = datetime.strptime(raw_date, "%Y%m%d").date()
        except ValueError:
            debug['miss_reasons'].append(f"bad date format: {raw_date}")
            continue

        debug['pairs_attempted'] += 1
        avg_sent = np.mean(scores)

        # Find today's close — exact or scan back up to 4 calendar days
        today_close = price_by_date.get(d)
        if today_close is None:
            for offset in range(1, 5):
                candidate = d - timedelta(days=offset)
                if candidate in price_by_date:
                    today_close = price_by_date[candidate]
                    break

        # Next available trading day strictly after the article date
        next_day = next((c for c in sorted_dates if c > d), None)

        if today_close is None:
            debug['miss_reasons'].append(f"{raw_date}: no price found (article too old/future?)")
            continue
        if next_day is None:
            debug['miss_reasons'].append(f"{raw_date}: no next trading day (article is most recent?)")
            continue

        next_close   = price_by_date[next_day]
        daily_return = (next_close - today_close) / today_close
        pairs.append((avg_sent, daily_return))
        debug['pairs_found'] += 1

    # Store debug on module so GUI/CLI can surface it
    import sys
    sys.modules[__name__]._pair_debug = debug

    return pairs


def project_horizon(current_price, daily_expected_return, daily_vol, horizon_days, dampener):
    """
    Projects MIN / AVG / MAX for a single horizon.

    dampener: mean-reversion factor (0-1). Scales the sentiment signal down
    for longer horizons where news momentum fades.
      30d  → 1.0  (full signal)
      90d  → 0.6  (signal decays)
      252d → 0.25 (mostly vol-driven at 1-year)

    Vol band uses sqrt-of-time scaling (random-walk).
    """
    dampened_return = daily_expected_return * dampener
    proj_avg = current_price * ((1 + dampened_return) ** horizon_days)
    vol_band = daily_vol * np.sqrt(horizon_days) * current_price
    proj_min = max(proj_avg - vol_band, 0.0)
    proj_max = proj_avg + vol_band
    return proj_min, proj_avg, proj_max, vol_band


def outlook_label(projected_avg, current_price, threshold=0.05):
    if projected_avg > current_price * (1 + threshold):
        return "BULLISH 🚀"
    elif projected_avg < current_price * (1 - threshold):
        return "BEARISH 📉"
    else:
        return "NEUTRAL / SIDEWAYS ⚖️"


def compute_prediction(ticker, hist_data, months, fund_result=None):
    """
    Runs the full prediction model across three horizons: 30d / 90d / 1yr.
    Optionally blends in fundamental adjustments from fundamentals_engine.
    Returns (prediction_dict, None) or (None, error_string).
    """
    start_date = hist_data['start_date']
    end_date   = hist_data['end_date']

    # ── 1. Price data ────────────────────────────────────────────
    price_hist, err = get_price_data(ticker, start_date, end_date)
    if err:
        return None, err

    current_price    = price_hist['Close'].iloc[-1]
    price_min_period = price_hist['Low'].min()
    price_max_period = price_hist['High'].max()
    price_avg_period = price_hist['Close'].mean()

    # ── 2. Sentiment-return pairs ────────────────────────────────
    pairs = build_sentiment_price_pairs(hist_data['all_headlines'], price_hist)

    # ── 3. Regression / heuristic ────────────────────────────────
    signal_quality = "good"
    signal_warning = None

    if len(pairs) >= 3:
        sents   = np.array([p[0] for p in pairs])
        returns = np.array([p[1] for p in pairs])

        if sents.std() > 0 and returns.std() > 0:
            correlation = np.corrcoef(sents, returns)[0, 1]
        else:
            correlation = 0.0

        slope, intercept = np.polyfit(sents, returns, 1)
        method = "linear regression (sentiment → next-day return)"

        if abs(correlation) < 0.1:
            signal_quality = "weak"
            signal_warning = (
                f"Low correlation ({correlation:+.3f}) — sentiment has weak "
                f"predictive power for this ticker/window."
            )
    else:
        correlation    = 0.0
        slope          = 0.005
        intercept      = 0.0
        method         = "conservative heuristic (insufficient paired data)"
        signal_quality = "heuristic"

        # Pull debug info if available
        import sys as _sys
        _dbg = getattr(_sys.modules[__name__], '_pair_debug', {})
        _sdates = _dbg.get('sentiment_dates', [])
        _prange = _dbg.get('price_date_range', ('?','?'))
        _misses = _dbg.get('miss_reasons', [])[:3]

        signal_warning = (
            f"Only {len(pairs)} sentiment↔price pair(s) found "
            f"(need ≥3 for regression). "
            f"Sentiment dates: {_sdates[:3]}… "
            f"Price range: {_prange[0]}→{_prange[1]}. "
            f"Misses: {_misses}. "
            f"Try increasing the Months window."
        )

    # ── 4. Shared inputs ─────────────────────────────────────────
    current_sentiment     = hist_data['avg']
    daily_expected_return = slope * current_sentiment + intercept

    if len(price_hist) > 5:
        daily_vol = np.std(price_hist['Close'].pct_change().dropna().values)
    else:
        daily_vol = 0.015

    # ── 5. Three horizons with mean-reversion dampening ──────────
    #   30d  → full signal  (news momentum intact)
    #   90d  → 60% signal   (momentum partially fades)
    #   252d → 25% signal   (macro/vol dominates at 1 year)
    horizons = [
        {'label': '30d',  'days': 30,  'dampener': 1.00, 'threshold': 0.05},
        {'label': '90d',  'days': 90,  'dampener': 0.60, 'threshold': 0.08},
        {'label': '1yr',  'days': 252, 'dampener': 0.25, 'threshold': 0.12},
    ]

    # Pull fundamental adjustments if available
    fund_adjustments = {}
    if fund_result and not fund_result.get('error'):
        fund_adjustments = fund_result.get('adjustments', {})

    forecasts = {}
    for h in horizons:
        # Base expected return from sentiment regression
        base_return = daily_expected_return

        # Add fundamental adjustment (tiny daily drift toward fair value)
        fund_adj = fund_adjustments.get(h['label'], 0.0)
        blended_return = base_return + fund_adj

        mn, avg, mx, vb = project_horizon(
            current_price, blended_return, daily_vol,
            h['days'], h['dampener']
        )
        forecasts[h['label']] = {
            'days'          : h['days'],
            'dampener'      : h['dampener'],
            'proj_min'      : mn,
            'proj_avg'      : avg,
            'proj_max'      : mx,
            'vol_band'      : vb,
            'outlook'       : outlook_label(avg, current_price, h['threshold']),
            'fund_adj'      : round(fund_adj, 6),
        }

    return {
        'current_price'       : current_price,
        'price_min_period'    : price_min_period,
        'price_max_period'    : price_max_period,
        'price_avg_period'    : price_avg_period,
        'forecasts'           : forecasts,
        'correlation'         : correlation,
        'slope'               : slope,
        'intercept'           : intercept,
        'daily_vol'           : daily_vol,
        'current_sentiment'   : current_sentiment,
        'daily_exp_return'    : daily_expected_return,
        'method'              : method,
        'pairs_used'          : len(pairs),
        'signal_quality'      : signal_quality,
        'signal_warning'      : signal_warning,
        'months'              : months,
        'start_date'          : start_date,
        'end_date'            : end_date,
    }, None


def print_prediction_summary(ticker, pred):
    """Pretty-prints all three horizon predictions to the terminal."""
    cp = pred['current_price']
    print(f"\n{'★' * 72}")
    print(f"  PRICE PREDICTIONS — {ticker}   (Current: ${cp:.2f})")
    print(f"{'★' * 72}")
    print(f"  Period Low  ({pred['months']}mo)  :  ${pred['price_min_period']:.2f}")
    print(f"  Period High ({pred['months']}mo)  :  ${pred['price_max_period']:.2f}")
    print(f"  Period Avg  ({pred['months']}mo)  :  ${pred['price_avg_period']:.2f}")
    print(f"  {'─' * 66}")
    print(f"  {'':20}  {'30 Days':>14}  {'90 Days':>14}  {'1 Year':>14}")
    print(f"  {'─' * 66}")

    for row_label, key in [("MIN  (bear, -1σ)", 'proj_min'),
                            ("AVG  (base case)", 'proj_avg'),
                            ("MAX  (bull, +1σ)", 'proj_max')]:
        vals = [pred['forecasts'][h][key] for h in ('30d', '90d', '1yr')]
        pcts = [(v - cp) / cp * 100 for v in vals]
        cols = [f"${v:.2f} ({p:+.1f}%)" for v, p in zip(vals, pcts)]
        print(f"  {row_label:<20}  {cols[0]:>14}  {cols[1]:>14}  {cols[2]:>14}")

    print(f"  {'─' * 66}")
    outlooks = [pred['forecasts'][h]['outlook'] for h in ('30d', '90d', '1yr')]
    print(f"  {'Outlook':<20}  {'30d: ' + outlooks[0]}")
    print(f"  {'':20}  {'90d: ' + outlooks[1]}")
    print(f"  {'':20}  {'1yr: ' + outlooks[2]}")
    print(f"  {'─' * 66}")
    print(f"  Sentiment Score     :  {pred['current_sentiment']:.4f}")
    print(f"  Sentiment↔Return ρ  :  {pred['correlation']:.4f}  (Pearson)")
    print(f"  Daily Exp. Return   :  {pred['daily_exp_return']*100:+.3f}%")
    print(f"  Daily Volatility    :  {pred['daily_vol']*100:.2f}%")
    print(f"  Data Pairs Used     :  {pred['pairs_used']}")
    print(f"  Signal Dampening    :  30d=100%  90d=60%  1yr=25%  (mean-reversion)")

    if pred.get('signal_warning'):
        print(f"\n  ⚠️  SIGNAL QUALITY [{pred['signal_quality'].upper()}]")
        import sys as _sys
        _dbg = getattr(_sys.modules.get('__main__', _sys.modules[__name__]),
                       '_pair_debug', None) or \
               getattr(_sys.modules.get('sentiment_master', _sys.modules[__name__]),
                       '_pair_debug', {})
        if _dbg:
            print(f"  Sentiment date keys : {_dbg.get('sentiment_dates', [])[:5]}")
            print(f"  Price data range    : {_dbg.get('price_date_range',('?','?'))}")
            print(f"  Price trading days  : {_dbg.get('price_date_count', 0)}")
            print(f"  Pairs attempted     : {_dbg.get('pairs_attempted', 0)}")
            for m in _dbg.get('miss_reasons', [])[:5]:
                print(f"  Miss: {m}")

    print(f"{'★' * 72}")


def write_prediction_report(ticker, pred, hist_data, live_data=None,
                            macro_result=None, fund_result=None):
    """
    Writes the complete report (sentiment + price history + all 3 predictions)
    to a timestamped .txt file.  Returns the filename.
    """
    now      = datetime.now()
    filename = f"{ticker}_prediction_{now.strftime('%Y%m%d_%H%M%S')}.txt"
    SEP      = "=" * 72
    DASH     = "-" * 72
    cp       = pred['current_price']

    L = []

    L.append(SEP)
    L.append(f"  STOCK SENTIMENT & PRICE PREDICTION REPORT")
    L.append(f"  Ticker     : {ticker}")
    L.append(f"  Generated  : {now.strftime('%Y-%m-%d  %H:%M:%S')}")
    L.append(f"  Window     : {pred['start_date'].strftime('%Y-%m-%d')} "
              f"to {pred['end_date'].strftime('%Y-%m-%d')}  ({pred['months']} months)")
    L.append(SEP)
    L.append("")

    # ── 1. Historical Sentiment ───────────────────────────────────
    L.append("[ 1 ]  HISTORICAL SENTIMENT  (Source: Alpha Vantage)")
    L.append(DASH)
    L.append(f"  Articles Analysed  : {hist_data['count']}")
    L.append(f"  Average Sentiment  : {hist_data['avg']:.4f}")
    mood = "BULLISH" if hist_data['avg'] > 0.15 else "BEARISH" if hist_data['avg'] < -0.15 else "NEUTRAL"
    L.append(f"  Overall Mood       : {mood}")
    L.append("")
    L.append(f"  {'Date':<12}  {'Score':>7}  Headline")
    L.append(f"  {'-' * 67}")
    for h in hist_data['headlines']:
        cd = f"{h['time'][:4]}-{h['time'][4:6]}-{h['time'][6:8]}"
        L.append(f"  {cd:<12}  {h['score']:>+7.3f}  {h['title'][:62]}...")
    L.append("")

    # ── 2. Live Sentiment ─────────────────────────────────────────
    if live_data:
        L.append("[ 2 ]  LIVE SENTIMENT  (Source: yFinance + VADER NLP)")
        L.append(DASH)
        L.append(f"  Ticker Sentiment   : {live_data['ticker_avg']:.4f}")
        L.append(f"  Market Sentiment   : {live_data['market_avg']:.4f}  (SPY baseline)")
        L.append(f"  Relative Strength  : {live_data['relative']:.4f}")
        if live_data['relative'] > 0.15:
            rs = "Ticker is showing independent strength vs market."
        elif live_data['relative'] < -0.15:
            rs = "Ticker is lagging the broader market."
        else:
            rs = "Ticker is moving in lockstep with the market."
        L.append(f"  Note               : {rs}")
        L.append("")
        L.append(f"  {'Score':>7}  Headline")
        L.append(f"  {'-' * 67}")
        for h in live_data['headlines']:
            L.append(f"  {h['score']:>+7.2f}  {h['title'][:62]}...")
        L.append("")

    # ── 3. Historical Price Data ──────────────────────────────────
    L.append("[ 3 ]  HISTORICAL PRICE DATA  (Source: yFinance)")
    L.append(DASH)
    L.append(f"  Current Price      : ${cp:.2f}")
    L.append(f"  Period Low         : ${pred['price_min_period']:.2f}  ({pred['months']} months)")
    L.append(f"  Period High        : ${pred['price_max_period']:.2f}  ({pred['months']} months)")
    L.append(f"  Period Average     : ${pred['price_avg_period']:.2f}  ({pred['months']} months)")
    L.append(f"  Daily Volatility   : {pred['daily_vol']*100:.2f}%")
    L.append("")

    # ── 4. Prediction Methodology ─────────────────────────────────
    L.append("[ 4 ]  PREDICTION METHODOLOGY")
    L.append(DASH)
    L.append(f"  Model              : {pred['method']}")
    L.append(f"  Data Pairs         : {pred['pairs_used']}  (news day -> next trading day return)")
    L.append(f"  Pearson Corr. (rho): {pred['correlation']:.4f}  (sentiment vs next-day return)")
    L.append(f"  Regression Slope   : {pred['slope']:.6f}  (% return per unit sentiment)")
    L.append(f"  Regression Intcpt  : {pred['intercept']:.6f}")
    L.append(f"  Sentiment Input    : {pred['current_sentiment']:.4f}  (avg over window)")
    L.append(f"  Daily Exp. Return  : {pred['daily_exp_return']*100:+.4f}%  (undampened)")
    L.append(f"  Signal Dampening   : 30d=100%  /  90d=60%  /  1yr=25%")
    L.append(f"  Note: Dampening models mean-reversion — news momentum fades over time.")
    L.append(f"  Vol Band Method    : +/- 1-sigma random-walk  (sigma * sqrt(days) * price)")
    L.append("")

    # ── 4b. Fundamentals ──────────────────────────────────────────
    if fund_result and not fund_result.get('error') and fund_result.get('fund_score'):
        fd = fund_result['fund_data']
        fs = fund_result['fund_score']
        fa = fund_result['adjustments']
        L.append("[ 4b ]  FUNDAMENTAL ANALYSIS  (P/E · EPS · Revenue · Margins · Analysts)")
        L.append(DASH)
        L.append(f"  Fundamental Score  : {fs['total_score']:+.3f}  ({fs['valuation_label']})")
        L.append(f"  Data Coverage      : {fs['data_quality']*100:.0f}%")
        L.append("")

        # Valuation
        pe  = fd.get('pe_ratio')
        fpe = fd.get('forward_pe')
        peg = fd.get('peg_ratio')
        ptb = fd.get('price_to_book')
        if pe:  L.append(f"  Trailing P/E       : {pe:.1f}x")
        if fpe: L.append(f"  Forward P/E        : {fpe:.1f}x")
        if peg: L.append(f"  PEG Ratio          : {peg:.2f}")
        if ptb: L.append(f"  Price/Book         : {ptb:.2f}x")

        # EPS
        eps_ttm = fd.get('eps_ttm')
        eps_fwd = fd.get('eps_forward')
        if eps_ttm: L.append(f"  EPS (TTM)          : ${eps_ttm:.2f}")
        if eps_fwd: L.append(f"  EPS (Forward)      : ${eps_fwd:.2f}")

        # Revenue
        rev   = fd.get('revenue_ttm')
        rgrow = fd.get('revenue_growth_yoy')
        if rev:   L.append(f"  Revenue (TTM)      : ${rev/1e9:.2f}B")
        if rgrow: L.append(f"  Revenue Growth YoY : {rgrow*100:+.1f}%")

        # Margins
        gm  = fd.get('gross_margin')
        opm = fd.get('operating_margin')
        npm = fd.get('net_margin')
        if gm:  L.append(f"  Gross Margin       : {gm*100:.1f}%")
        if opm: L.append(f"  Operating Margin   : {opm*100:.1f}%")
        if npm: L.append(f"  Net Margin         : {npm*100:.1f}%")

        # Analyst consensus
        tgt  = fd.get('analyst_target_mean')
        tgtl = fd.get('analyst_target_low')
        tgth = fd.get('analyst_target_high')
        rat  = fd.get('analyst_rating', '').replace('_',' ').title()
        n    = fd.get('analyst_count', 0)
        if tgt:
            upside = (tgt - cp) / cp * 100
            L.append(f"  Analyst Target     : ${tgt:.0f} ({upside:+.1f}% upside)  "
                     f"[Low ${tgtl:.0f}  /  High ${tgth:.0f}]" if tgtl and tgth else
                     f"  Analyst Target     : ${tgt:.0f} ({upside:+.1f}% upside)")
        if rat: L.append(f"  Consensus Rating   : {rat}  ({n} analysts)")

        # EPS beat/miss history
        eps_hist = fd.get('quarterly_eps', [])
        if eps_hist:
            L.append("")
            L.append(f"  EPS BEAT/MISS HISTORY  (last {len(eps_hist)} quarters)")
            L.append(f"  {'─' * 55}")
            L.append(f"  {'Period':<10}  {'Actual':>8}  {'Estimate':>8}  "
                     f"{'Surprise':>10}  {'Result'}")
            for q in eps_hist:
                icon = "✅ BEAT" if q['surprise'] > 0 else "❌ MISS"
                L.append(f"  {q['period']:<10}  "
                         f"${q['actual']:>7.2f}  "
                         f"${q['estimate']:>7.2f}  "
                         f"{q['surprise_pct']:>+9.1f}%  {icon}")

        # Fundamental adjustments to predictions
        L.append("")
        L.append(f"  FUNDAMENTAL ADJUSTMENTS TO BASE PREDICTIONS")
        L.append(f"  (daily drift added to sentiment signal per horizon)")
        for h_key, h_lbl in [('30d','30-Day'), ('90d','90-Day'), ('1yr','1-Year')]:
            adj = fa.get(h_key, 0.0)
            annual_equiv = adj * 252 * 100
            L.append(f"  {h_lbl:<10}  {adj*100:+.4f}% / day  "
                     f"≈ {annual_equiv:+.1f}% annualised equivalent")
        L.append("")

    # ── 5. Price Predictions — all three horizons ─────────────────
    L.append("[ 5 ]  PRICE PREDICTIONS")
    L.append(SEP)
    L.append(f"  Current Price  :  ${cp:.2f}")
    L.append("")

    for h_key, h_label, h_days in [('30d', '30-DAY   (~1 month)',  30),
                                    ('90d', '90-DAY   (~3 months)', 90),
                                    ('1yr', '1-YEAR   (~12 months)', 252)]:
        fc = pred['forecasts'][h_key]
        pct_min = (fc['proj_min'] - cp) / cp * 100
        pct_avg = (fc['proj_avg'] - cp) / cp * 100
        pct_max = (fc['proj_max'] - cp) / cp * 100

        L.append(f"  ── {h_label}  (signal dampener: {fc['dampener']*100:.0f}%)")
        L.append(f"  {'─' * 60}")
        L.append(f"  PROJECTED MIN  :  ${fc['proj_min']:>9.2f}   ({pct_min:>+7.2f}%)   Bear case  -1sigma")
        L.append(f"  PROJECTED AVG  :  ${fc['proj_avg']:>9.2f}   ({pct_avg:>+7.2f}%)   Base case")
        L.append(f"  PROJECTED MAX  :  ${fc['proj_max']:>9.2f}   ({pct_max:>+7.2f}%)   Bull case  +1sigma")
        L.append(f"  Vol Band (+-1s) :  +/- ${fc['vol_band']:.2f}")
        L.append(f"  OUTLOOK        :  {fc['outlook']}")
        L.append("")

    L.append(SEP)
    L.append("")

    # ── Macro World News Section ──────────────────────────────────
    if macro_result and not macro_result.get('error'):
        ms   = macro_result['macro_scored']
        comp = macro_result['composite']
        L.append("[ 5b ]  MACRO WORLD NEWS ANALYSIS  (30-Day Global Events)")
        L.append(DASH)
        L.append(f"  Sector            : {macro_result.get('sector','Unknown')}  |  "
                 f"Industry: {macro_result.get('industry','Unknown')}")
        L.append(f"  Articles Analysed : {ms['article_count']}  (last 7d: {ms['recent_count']})")
        L.append(f"  Weighted MSS      : {ms['weighted_avg']:+.4f}  (recency half-life = 7 days)")
        L.append(f"  Recent 7d MSS     : {ms['recent_7d_avg']:+.4f}")
        L.append(f"  Sources           : Reuters, AP, BBC, FT, WSJ, Bloomberg, Guardian + more")
        L.append("")
        L.append(f"  {'Age':>5}  {'Wt':>5}  {'Score':>6}  Source / Headline")
        L.append(f"  {'─' * 67}")
        for a in macro_result['articles'][:15]:
            src = a['source'][:14]
            ttl = a['title'][:52]
            L.append(f"  {a['age_days']:>4.0f}d  {a['recency_weight']:>5.2f}  "
                     f"{a['vader_score']:>+6.3f}  [{src}] {ttl}...")
        L.append("")

        # Three-way comparison table
        L.append("[ 6 ]  THREE-WAY PREDICTION COMPARISON")
        L.append(SEP)
        L.append(f"  Blend: {comp['linear_weight']*100:.0f}% Linear  /  "
                 f"{comp['macro_weight']*100:.0f}% Macro  "
                 f"(confidence-weighted)")
        L.append(f"  Current Price  :  ${cp:.2f}")
        L.append("")
        L.append(f"  {'':18}  {'LINEAR':>16}  {'MACRO':>16}  {'COMPOSITE':>16}")
        L.append(f"  {'─' * 70}")

        for h_key, h_lbl in [('30d','30-Day'), ('90d','90-Day'), ('1yr','1-Year')]:
            lf = pred['forecasts'][h_key]
            mf = macro_result['macro_proj']['forecasts'][h_key]
            cf = comp['forecasts'][h_key]
            def fmt(v):
                p = (v - cp) / cp * 100
                return f"${v:,.0f}({p:+.1f}%)"
            L.append(f"  {h_lbl+' MAX':<18}  {fmt(lf['proj_max']):>16}  "
                     f"{fmt(mf['proj_max']):>16}  {fmt(cf['proj_max']):>16}")
            L.append(f"  {h_lbl+' AVG':<18}  {fmt(lf['proj_avg']):>16}  "
                     f"{fmt(mf['proj_avg']):>16}  {fmt(cf['proj_avg']):>16}")
            L.append(f"  {h_lbl+' MIN':<18}  {fmt(lf['proj_min']):>16}  "
                     f"{fmt(mf['proj_min']):>16}  {fmt(cf['proj_min']):>16}")
            L.append(f"  {h_lbl+' Outlook':<18}  "
                     f"{lf['outlook'].split()[0]:>16}  "
                     f"{mf['outlook'].split()[0]:>16}  "
                     f"{cf['outlook'].split()[0]:>16}")
            L.append("")
        L.append(SEP)
        L.append("")

    else:
        # ── Quick-glance summary table (linear only) ──────────────
        L.append("[ 6 ]  QUICK-GLANCE SUMMARY TABLE  (Linear Model)")
        L.append(DASH)
        L.append(f"  {'':20}  {'30 Days':>16}  {'90 Days':>16}  {'1 Year':>16}")
        L.append(f"  {'-' * 70}")
        for row_label, key in [("MIN  (bear, -1s)", 'proj_min'),
                                ("AVG  (base case)", 'proj_avg'),
                                ("MAX  (bull, +1s)", 'proj_max')]:
            vals = [pred['forecasts'][h][key] for h in ('30d', '90d', '1yr')]
            pcts = [(v - cp) / cp * 100 for v in vals]
            cols = [f"${v:.2f} ({p:+.1f}%)" for v, p in zip(vals, pcts)]
            L.append(f"  {row_label:<20}  {cols[0]:>16}  {cols[1]:>16}  {cols[2]:>16}")
        L.append(f"  {'-' * 70}")
        outlooks = [pred['forecasts'][h]['outlook'].split()[0] for h in ('30d', '90d', '1yr')]
        L.append(f"  {'Outlook':<20}  {outlooks[0]:>16}  {outlooks[1]:>16}  {outlooks[2]:>16}")
        L.append("")

    # ── Disclaimer ────────────────────────────────────────────────
    L.append("DISCLAIMER")
    L.append(DASH)
    L.append("  This report is generated from public news sentiment data and")
    L.append("  statistical modelling. It is NOT financial advice. Predictions")
    L.append("  are probabilistic estimates with significant uncertainty.")
    L.append("  Longer-horizon forecasts carry substantially more uncertainty.")
    L.append("  Past sentiment-return correlations do not guarantee future results.")
    L.append("  Always do your own due diligence before making investment decisions.")
    L.append("")
    L.append(SEP)
    L.append(f"  Report saved: {filename}")
    L.append(SEP)

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(L))

    return filename


# ═══════════════════════════════════════════════════════════════
#  MODE 3 — FULL COMBINED REPORT  (Historical + Live + Prediction)
# ═══════════════════════════════════════════════════════════════

def run_combined(ticker, months, force_refresh=False):
    """Runs all three analyses and writes a full prediction report."""
    print(f"\n{'=' * 65}")
    print(f"  FULL SENTIMENT + PREDICTION REPORT FOR: {ticker}")
    print(f"{'=' * 65}")

    # ── Historical ───────────────────────────────────────────────
    print(f"\n[1/3] HISTORICAL SENTIMENT  ({months} months)  — Alpha Vantage")
    print("-" * 65)
    hist_data, hist_err = get_historical_sentiment(ticker, months, force_refresh)

    if hist_err:
        print(f"  ⚠️  {hist_err}")
        hist_data = None
    else:
        avg  = hist_data['avg']
        mood = "BULLISH 🚀" if avg > 0.15 else "BEARISH 📉" if avg < -0.15 else "NEUTRAL 😐"
        print(f"  Sample Size:       {hist_data['count']} articles")
        print(f"  Average Sentiment: {avg:.4f} ({mood})")
        print(f"\n  {'Date':<12} | {'Score':<6} | Headline")
        print(f"  {'-' * 70}")
        for h in hist_data['headlines']:
            cd   = f"{h['time'][:4]}-{h['time'][4:6]}-{h['time'][6:8]}"
            icon = "🟢" if h['score'] > 0.1 else "🔴" if h['score'] < -0.1 else "⚪"
            print(f"  {cd:<12} | {icon} {h['score']:>5.2f} | {h['title'][:70]}...")

    # ── Live ─────────────────────────────────────────────────────
    print(f"\n[2/3] LIVE SENTIMENT  — yFinance + VADER NLP")
    print("-" * 65)
    live_data, live_err = get_augmented_sentiment(ticker)

    if live_err:
        print(f"  ⚠️  {live_err}")
        live_data = None
    else:
        print(f"  Ticker Sentiment:  {live_data['ticker_avg']:>8.4f}")
        print(f"  Market Sentiment:  {live_data['market_avg']:>8.4f} (SPY baseline)")
        print(f"  Relative Strength: {live_data['relative']:>8.4f}")
        if live_data['relative'] > 0.15:
            note = "🚀 Ticker is showing independent strength."
        elif live_data['relative'] < -0.15:
            note = "📉 Ticker is weaker than the broader market."
        else:
            note = "⚖️  Ticker is moving in lockstep with the market."
        print(f"  Strategy Note: {note}")
        print()
        for h in live_data['headlines']:
            icon = "🟢" if h['score'] > 0.05 else "🔴" if h['score'] < -0.05 else "⚪"
            print(f"  {icon} {h['score']:>6.2f} | {h['title'][:70]}...")

    # ── Fundamentals ─────────────────────────────────────────────
    fund_result = None
    if FUNDAMENTALS_AVAILABLE:
        print(f"\n[3/5] FUNDAMENTALS  — P/E · EPS · Revenue · Margins · Analysts")
        print("-" * 65)
        # We need at least a rough current price — fetch it quickly
        try:
            _tmp = yf.Ticker(ticker).info
            _cp  = _tmp.get('currentPrice') or _tmp.get('regularMarketPrice') or 0
        except Exception:
            _cp = 0
        fund_result = run_fundamental_analysis(ticker, _cp,
                                               log_fn=lambda m: print(f"  {m}"))
        if fund_result.get('error'):
            print(f"  ⚠️  {fund_result['error']}")
        else:
            fs = fund_result['fund_score']
            fd = fund_result['fund_data']
            print(f"  Fundamental Score : {fs['total_score']:+.3f}  "
                  f"({fs['valuation_label']})")
            print(f"  Data Coverage     : {fs['data_quality']*100:.0f}%")
            for sig in fs['signals']:
                print(f"  ▸ {sig}")
    else:
        print(f"\n[3/5] FUNDAMENTALS  — Skipped (fundamentals_engine.py not found)")

    # ── Prediction ───────────────────────────────────────────────
    print(f"\n[4/5] PRICE PREDICTIONS  — 30d / 90d / 1yr  (Sentiment + Fundamental Model)")
    print("-" * 65)

    pred = None
    if not hist_data:
        print("  ⚠️  Cannot generate prediction without historical sentiment data.")
    else:
        pred, pred_err = compute_prediction(ticker, hist_data, months,
                                            fund_result=fund_result)
        if pred_err:
            print(f"  ⚠️  {pred_err}")
        else:
            print_prediction_summary(ticker, pred)

    # ── Macro analysis ────────────────────────────────────────────
    macro_result = None
    if pred and MACRO_AVAILABLE:
        print(f"\n[5/5] MACRO WORLD NEWS  — 30-Day Global Events (Sector-Weighted)")
        print("-" * 65)
        macro_result = run_macro_analysis(
            ticker, pred, pred['daily_vol'],
            force_refresh=force_refresh,
            log_fn=lambda m: print(f"  {m}")
        )
        print_macro_summary(ticker, macro_result, pred)
    elif pred:
        print(f"\n[5/5] MACRO WORLD NEWS  — Skipped (macro_engine.py not found)")

    if pred:
        report_file = write_prediction_report(ticker, pred, hist_data, live_data,
                                              macro_result, fund_result)
        print(f"\n  📄 Full report saved → {report_file}")

    print_legend()


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Master Stock Sentiment + Prediction CLI",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("ticker", nargs="?", help="Ticker symbol (e.g. NVDA)")
    parser.add_argument(
        "--mode",
        choices=["historical", "live", "combined"],
        default="combined",
        help=(
            "historical  — Alpha Vantage news sentiment over N months\n"
            "live        — yFinance + VADER NLP, relative to SPY\n"
            "combined    — All three analyses + write prediction .txt (default)"
        )
    )
    parser.add_argument(
        "--months",
        type=int,
        default=6,
        help="Months back for historical/prediction mode. (Default: 6)"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force a fresh API call, ignoring any cached response."
    )
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        dest="clear_cache",
        help="Clear all cached API responses (or just for the given ticker) and exit."
    )
    parser.add_argument(
        "--cache-ttl",
        type=int,
        default=None,
        dest="cache_ttl",
        help="Override cache TTL in hours. (Default: 6h)"
    )

    args   = parser.parse_args()

    # ── Cache TTL override ────────────────────────────────────────
    global CACHE_TTL_HOURS
    if args.cache_ttl is not None:
        CACHE_TTL_HOURS = args.cache_ttl
        print(f"  ⏱️  Cache TTL set to {CACHE_TTL_HOURS} hour(s).")

    # ── Clear cache and exit ──────────────────────────────────────
    if args.clear_cache:
        clear_cache(ticker=args.ticker)
        return

    if not args.ticker:
        parser.print_help()
        return

    ticker = args.ticker.upper()

    if args.mode == "historical":
        run_historical(ticker, args.months, args.refresh)
    elif args.mode == "live":
        run_live(ticker)
    else:
        run_combined(ticker, args.months, args.refresh)


if __name__ == "__main__":
    main()
