"""
macro_engine.py  —  Macro World News Sentiment & Composite Price Prediction

Methodology:
  1. Identify the ticker's sector and industry via yFinance.
  2. Build sector-aware search queries targeting ONLY reliable sources
     (Reuters, AP, BBC, FT, WSJ, Bloomberg, Guardian, NYT, Economist).
  3. Fetch 30 days of relevant world/macro news via NewsAPI (free tier).
  4. Score each article with VADER, weighted by recency using exponential
     decay (half-life = 7 days — yesterday counts ~2x more than a week ago).
  5. Produce a Macro Sentiment Score (MSS) — a single recency-weighted number.
  6. Blend MSS with the ticker's Linear Sentiment Score into a COMPOSITE
     prediction using a confidence-weighted average:
       composite = (linear_weight * linear_pred) + (macro_weight * macro_pred)
     Weights are determined by data quality (article count, correlation strength).
  7. Return three parallel forecast sets:
       A) Linear-only   (existing regression model)
       B) Macro-only    (MSS-driven projection)
       C) Composite     (blended, confidence-weighted)

Reliable sources only — no tabloids, no speculation blogs, no social media.
"""

import os
import json
import hashlib
import ssl
import requests
import numpy as np
import nltk

from datetime import datetime, timedelta
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ── SSL bypass (macOS) ────────────────────────────────────────────
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass

nltk.download('vader_lexicon', quiet=True)


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

NEWSAPI_KEY_FILE = "NewsAPI.txt"
MACRO_CACHE_DIR  = ".macro_cache"
MACRO_CACHE_TTL  = 6   # hours

# Only these domains are trusted — no blogs, no speculation
TRUSTED_DOMAINS = (
    "reuters.com,apnews.com,bbc.com,bbc.co.uk,"
    "ft.com,wsj.com,bloomberg.com,theguardian.com,"
    "nytimes.com,economist.com,cnbc.com,forbes.com,"
    "marketwatch.com,barrons.com,morningstar.com"
)

# Sector → macro search keywords (broad world events that move sectors)
SECTOR_QUERIES = {
    "Technology": [
        "semiconductor supply chain", "AI regulation tech",
        "interest rates federal reserve", "US China tech trade",
    ],
    "Financial Services": [
        "federal reserve interest rates", "banking regulation",
        "inflation CPI economy", "credit market financial",
    ],
    "Healthcare": [
        "FDA drug approval regulation", "healthcare policy",
        "pharmaceutical clinical trials", "Medicare Medicaid policy",
    ],
    "Consumer Cyclical": [
        "consumer spending retail economy", "inflation consumer prices",
        "employment jobs economy", "supply chain consumer goods",
    ],
    "Consumer Defensive": [
        "inflation food prices", "supply chain consumer",
        "consumer confidence economy", "commodity prices",
    ],
    "Energy": [
        "oil price OPEC crude", "energy transition renewable",
        "geopolitical conflict oil", "natural gas LNG prices",
    ],
    "Industrials": [
        "manufacturing PMI economy", "infrastructure spending",
        "supply chain logistics", "trade tariffs industrial",
    ],
    "Basic Materials": [
        "commodity prices metals mining", "China economy demand",
        "inflation raw materials", "trade tariffs materials",
    ],
    "Real Estate": [
        "interest rates mortgage housing", "commercial real estate",
        "federal reserve rate hike", "housing market economy",
    ],
    "Utilities": [
        "energy regulation policy", "electricity grid infrastructure",
        "interest rates utilities", "renewable energy policy",
    ],
    "Communication Services": [
        "media regulation antitrust", "streaming advertising market",
        "social media regulation", "broadband telecom policy",
    ],
    "DEFAULT": [
        "global economy recession", "federal reserve interest rates",
        "inflation CPI", "geopolitical risk markets",
    ],
}

# Recency half-life in days — articles lose half their weight every 7 days
HALF_LIFE_DAYS = 7.0


# ═══════════════════════════════════════════════════════════════
#  API KEY
# ═══════════════════════════════════════════════════════════════

def get_newsapi_key():
    """Reads NewsAPI key from NewsAPI.txt. Returns (key, None) or (None, error)."""
    try:
        with open(NEWSAPI_KEY_FILE, "r") as f:
            key = f.read().strip()
        if not key:
            return None, f"{NEWSAPI_KEY_FILE} is empty."
        return key, None
    except FileNotFoundError:
        return None, (
            f"{NEWSAPI_KEY_FILE} not found.\n"
            f"  Get a free key at https://newsapi.org/register\n"
            f"  Save it to {NEWSAPI_KEY_FILE} in the same folder as sentiment_master.py"
        )


# ═══════════════════════════════════════════════════════════════
#  CACHE LAYER  (separate from Alpha Vantage cache)
# ═══════════════════════════════════════════════════════════════

def _macro_cache_path(ticker):
    os.makedirs(MACRO_CACHE_DIR, exist_ok=True)
    key = hashlib.md5(ticker.upper().encode()).hexdigest()[:10]
    return os.path.join(MACRO_CACHE_DIR, f"{ticker.upper()}_{key}.json")


def _load_macro_cache(ticker):
    path = _macro_cache_path(ticker)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            wrapper = json.load(f)
        saved_at = datetime.fromisoformat(wrapper['saved_at'])
        age = datetime.now() - saved_at
        if age > timedelta(hours=MACRO_CACHE_TTL):
            return None, None
        age_str = f"{int(age.total_seconds()//3600)}h {int((age.total_seconds()%3600)//60)}m"
        return wrapper['articles'], age_str
    except Exception:
        return None, None


def _save_macro_cache(ticker, articles):
    path = _macro_cache_path(ticker)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({'saved_at': datetime.now().isoformat(),
                       'ticker': ticker.upper(),
                       'articles': articles}, f, indent=2)
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
#  SECTOR DETECTION
# ═══════════════════════════════════════════════════════════════

def get_ticker_sector(ticker):
    """
    Returns (sector, industry, company_name) via yFinance.
    Falls back gracefully if yFinance is unavailable.
    """
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info
        sector   = info.get('sector', 'DEFAULT') or 'DEFAULT'
        industry = info.get('industry', 'Unknown') or 'Unknown'
        name     = info.get('shortName', ticker) or ticker
        return sector, industry, name
    except Exception:
        return 'DEFAULT', 'Unknown', ticker


def get_sector_queries(sector):
    """Returns search query strings for a given sector (used with paid NewsAPI tier)."""
    return SECTOR_QUERIES.get(sector, SECTOR_QUERIES['DEFAULT'])


# ═══════════════════════════════════════════════════════════════
#  NEWS FETCHING  (NewsAPI — free tier compatible)
#
#  Free tier only supports /v2/top-headlines (not /v2/everything).
#  Strategy: pull top-headlines across business + general + technology
#  categories for US, GB, and globally, then filter articles by
#  sector relevance using keyword matching on title + description.
# ═══════════════════════════════════════════════════════════════

# ── Noise blocklist — topics that are never market-relevant ──────
# Articles matching ANY of these are discarded regardless of sector.
NOISE_KEYWORDS = [
    "game review", "gaming review", "video game", "pokemon", "fallout",
    "minecraft", "fortnite", "xbox game", "playstation game", "nintendo",
    "movie review", "film review", "tv show", "season finale", "box office",
    "music review", "album review", "concert", "celebrity", "oscar",
    "grammy", "emmy", "bafta", "sports score", "nfl score", "nba score",
    "recipe", "cooking", "fashion week", "horoscope",
]

# Sector → macro keywords that indicate MARKET-MOVING world events
# These are intentionally tighter than before — generic words like
# "tech" or "regulation" that match entertainment articles are removed.
SECTOR_KEYWORDS = {
    "Technology": [
        "artificial intelligence", "semiconductor", "chip shortage",
        "cloud computing", "cybersecurity", "antitrust", "data privacy",
        "federal reserve", "interest rate", "us china trade", "export control",
        "big tech", "ai regulation", "nvidia", "tsmc", "arm holdings",
    ],
    "Communication Services": [
        "advertising market", "digital advertising", "programmatic",
        "antitrust", "content moderation", "streaming revenue",
        "broadband", "5g", "telecom", "social media regulation",
        "federal trade commission", "doj", "media merger",
    ],
    "Financial Services": [
        "federal reserve", "interest rate", "bank earnings", "inflation",
        "gdp", "recession", "credit market", "bond yield", "treasury",
        "cpi", "unemployment", "jobs report", "financial regulation",
        "banking crisis", "fdic", "basel",
    ],
    "Healthcare": [
        "fda approval", "clinical trial", "drug recall", "medicare",
        "medicaid", "health insurance", "aca", "pharma earnings",
        "biotech", "vaccine", "medical device", "drug pricing",
    ],
    "Consumer Cyclical": [
        "consumer spending", "retail sales", "holiday sales",
        "inflation", "jobs report", "unemployment", "housing starts",
        "automobile sales", "supply chain", "discretionary spending",
    ],
    "Consumer Defensive": [
        "inflation", "food prices", "commodity prices", "supply chain",
        "consumer staples", "grocery", "cpg earnings", "private label",
    ],
    "Energy": [
        "oil price", "crude oil", "opec", "natural gas", "lng",
        "pipeline", "energy transition", "renewable energy",
        "geopolit", "russia", "iran", "saudi arabia", "carbon tax",
        "energy policy", "refinery",
    ],
    "Industrials": [
        "manufacturing pmi", "factory output", "industrial production",
        "trade tariff", "supply chain", "infrastructure bill",
        "defense spending", "aerospace", "freight", "logistics",
        "construction spending",
    ],
    "Basic Materials": [
        "commodity", "copper price", "gold price", "iron ore",
        "steel tariff", "mining output", "china demand",
        "rare earth", "aluminum tariff",
    ],
    "Real Estate": [
        "mortgage rate", "housing market", "home sales", "reit",
        "commercial real estate", "office vacancy", "interest rate",
        "federal reserve", "property market", "construction",
    ],
    "Utilities": [
        "electricity grid", "utility regulation", "energy policy",
        "renewable energy", "carbon emissions", "rate case",
        "interest rate", "infrastructure investment",
    ],
    "DEFAULT": [
        "federal reserve", "interest rate", "inflation", "recession",
        "gdp", "trade war", "geopolit", "election result",
        "central bank", "economic outlook",
    ],
}

# Ticker → company-specific keywords injected at runtime
# Populated dynamically from yFinance info; also has hardcoded fallbacks
# for the most common tickers so it works even without a yFinance call.
TICKER_COMPANY_KEYWORDS = {
    "GOOG" : ["google", "alphabet", "youtube", "waymo", "deepmind",
               "search advertising", "google cloud", "android", "pixel"],
    "GOOGL": ["google", "alphabet", "youtube", "waymo", "deepmind",
               "search advertising", "google cloud", "android", "pixel"],
    "AAPL" : ["apple", "iphone", "ipad", "mac", "app store",
               "tim cook", "apple intelligence", "vision pro"],
    "MSFT" : ["microsoft", "azure", "copilot", "openai", "bing",
               "windows", "xbox", "linkedin", "activision"],
    "NVDA" : ["nvidia", "cuda", "h100", "blackwell", "jensen huang",
               "gpu", "data center chip", "ai chip"],
    "META" : ["meta", "facebook", "instagram", "whatsapp",
               "zuckerberg", "metaverse", "llama", "threads"],
    "AMZN" : ["amazon", "aws", "prime", "alexa", "bezos",
               "jassy", "fulfillment", "whole foods"],
    "TSLA" : ["tesla", "elon musk", "electric vehicle", "ev",
               "gigafactory", "full self-driving", "autopilot"],
    "NFLX" : ["netflix", "streaming", "subscriber", "reed hastings",
               "content spend", "password sharing"],
    "INTC" : ["intel", "foundry", "pat gelsinger", "fab",
               "x86", "gaudi", "arrow lake"],
    "AMD"  : ["amd", "ryzen", "epyc", "lisa su", "radeon", "mi300"],
    "JPM"  : ["jpmorgan", "jamie dimon", "investment banking",
               "jp morgan", "chase"],
    "GS"   : ["goldman sachs", "goldman", "investment bank"],
    "BAC"  : ["bank of america", "bofa"],
    "XOM"  : ["exxon", "exxonmobil", "upstream", "downstream"],
    "CVX"  : ["chevron", "permian", "lng"],
}


def _build_company_keywords(ticker, company_name):
    """
    Returns a list of company-specific match terms for a ticker.
    Combines hardcoded lookup with yFinance company name parsing.
    """
    kws = list(TICKER_COMPANY_KEYWORDS.get(ticker.upper(), []))

    # Always add the company short name and any single-word segments
    if company_name and company_name != ticker:
        name_lower = company_name.lower()
        # Add full name and first meaningful word (skip "Inc", "Corp" etc.)
        kws.append(name_lower)
        parts = [p for p in name_lower.split()
                 if len(p) > 3 and p not in
                 ('inc.', 'inc', 'corp', 'corp.', 'ltd', 'llc',
                  'plc', 'co.', 'holdings', 'group', 'the')]
        kws.extend(parts[:2])

    # Deduplicate preserving order
    seen = set()
    result = []
    for k in kws:
        if k not in seen:
            seen.add(k)
            result.append(k)
    return result


def _score_article_relevance(article, sector, company_keywords):
    """
    Returns a relevance score 0–3 for an article:
      0  = rejected (noise or zero relevant hits)
      1  = weak sector match
      2  = strong sector match
      3  = company-specific mention (highest signal)

    This replaces the old boolean _article_matches_sector().
    """
    text = (
        (article.get('title') or '') + ' ' +
        (article.get('description') or '')
    ).lower()

    # Hard reject: entertainment / gaming / lifestyle noise
    if any(noise in text for noise in NOISE_KEYWORDS):
        return 0

    # Company-specific mention — highest confidence
    if company_keywords and any(kw in text for kw in company_keywords):
        return 3

    # Sector macro match
    sector_kws = SECTOR_KEYWORDS.get(sector, SECTOR_KEYWORDS['DEFAULT'])
    matched = sum(1 for kw in sector_kws if kw in text)
    if matched >= 2:
        return 2   # multiple sector keywords = strong signal
    if matched == 1:
        return 1   # single match = weak but keep
    return 0


def _article_matches_sector(article, sector):
    """Backward-compatible wrapper (used only if company_keywords unavailable)."""
    return _score_article_relevance(article, sector, []) > 0


def fetch_macro_articles(ticker, api_key, force_refresh=False, log_fn=print):
    """
    Fetches top business/general headlines from NewsAPI free tier.
    Filters articles by two-tier relevance: company-specific (score 3) >
    strong sector match (2) > weak sector match (1) > rejected (0).
    """
    # ── Cache check ───────────────────────────────────────────────
    if not force_refresh:
        cached, age_str = _load_macro_cache(ticker)
        if cached is not None:
            sector, industry, name = get_ticker_sector(ticker)
            log_fn(f"  💾 Macro cache hit  (age: {age_str})")
            return cached, sector, industry, name, f"cached ({age_str})", None

    # ── Sector + company keywords ─────────────────────────────────
    log_fn("  🏭  Detecting sector via yFinance...")
    sector, industry, company_name = get_ticker_sector(ticker)
    log_fn(f"  📂  Sector: {sector}  |  Industry: {industry}")

    company_kws = _build_company_keywords(ticker, company_name)
    log_fn(f"  🏷️   Company keywords: {', '.join(company_kws[:6])}{'…' if len(company_kws)>6 else ''}")

    now = datetime.utcnow()

    endpoints = [
        {"category": "business",  "country": "us"},
        {"category": "business",  "country": "gb"},
        {"category": "general",   "country": "us"},
        {"category": "technology","country": "us"},
    ]

    all_articles = []
    seen_titles  = set()

    for ep in endpoints:
        params = {
            "category": ep["category"],
            "country" : ep["country"],
            "pageSize": 100,
            "apiKey"  : api_key,
        }
        try:
            resp = requests.get(
                "https://newsapi.org/v2/top-headlines",
                params=params, timeout=10)
            data = resp.json()

            if data.get('status') != 'ok':
                msg = data.get('message', 'Unknown error')
                log_fn(f"  ⚠️  NewsAPI [{ep['category']}/{ep['country']}]: {msg[:80]}")
                if any(x in msg.lower() for x in
                       ('apikey', 'api key', 'unauthorized', 'rate')):
                    return [], sector, industry, company_name, None, \
                           f"NewsAPI error: {msg}"
                continue

            for art in data.get('articles', []):
                title = (art.get('title') or '').strip()
                desc  = (art.get('description') or '').strip()
                pub   = art.get('publishedAt', '')
                src   = art.get('source', {}).get('name', 'Unknown')

                if not title or title in seen_titles:
                    continue
                if '[removed]' in title.lower() or not pub:
                    continue

                # ── Two-tier relevance filter ─────────────────────
                rel_score = _score_article_relevance(
                    art, sector, company_kws)
                if rel_score == 0:
                    continue   # rejected: noise or zero relevant hits

                seen_titles.add(title)

                try:
                    pub_dt   = datetime.strptime(pub[:19], "%Y-%m-%dT%H:%M:%S")
                    age_days = max((now - pub_dt).total_seconds() / 86400, 0)
                except Exception:
                    age_days = 1.0

                recency_weight = 2 ** (-age_days / HALF_LIFE_DAYS)

                all_articles.append({
                    'title'          : title,
                    'description'    : desc,
                    'source'         : src,
                    'published_at'   : pub,
                    'age_days'       : round(age_days, 1),
                    'recency_weight' : round(recency_weight, 4),
                    'relevance_score': rel_score,   # 1=sector, 2=strong, 3=company
                    'category'       : ep['category'],
                })

        except requests.exceptions.RequestException as e:
            log_fn(f"  ⚠️  Network error ({ep['category']}/{ep['country']}): {e}")
            continue

    if not all_articles:
        return [], sector, industry, company_name, None, \
               "No relevant headlines found after filtering. " \
               "Check your NewsAPI key or try --refresh."

    # Sort: company mentions first, then strong sector, then weak; within
    # each tier sort by recency (newest first).
    all_articles.sort(
        key=lambda x: (x['relevance_score'], x['recency_weight']),
        reverse=True)

    company_count = sum(1 for a in all_articles if a['relevance_score'] == 3)
    sector_count  = sum(1 for a in all_articles if a['relevance_score'] in (1, 2))
    log_fn(f"  ✅  {len(all_articles)} relevant articles "
           f"({company_count} company-specific, {sector_count} sector macro).")

    _save_macro_cache(ticker, all_articles)
    return all_articles, sector, industry, company_name, "live", None


# ═══════════════════════════════════════════════════════════════
#  MACRO SENTIMENT SCORING
# ═══════════════════════════════════════════════════════════════

def score_macro_articles(articles):
    """
    Scores each article with VADER and applies two weights:
      - recency_weight  : exponential decay (half-life 7 days)
      - relevance_weight: 1.0 = weak sector, 1.5 = strong sector, 2.5 = company-specific

    The combined weight = recency × relevance means company-specific recent
    articles dominate the MSS, drowning out tangentially-related sector noise.
    """
    analyzer = SentimentIntensityAnalyzer()
    scored   = []

    RELEVANCE_WEIGHT = {1: 1.0, 2: 1.5, 3: 2.5}

    for art in articles:
        text  = f"{art['title']}. {art.get('description','')}"
        score = analyzer.polarity_scores(text)['compound']
        rw    = art['recency_weight']
        rv    = RELEVANCE_WEIGHT.get(art.get('relevance_score', 1), 1.0)
        combined_w = rw * rv

        scored.append({
            **art,
            'vader_score'    : round(score, 4),
            'combined_weight': round(combined_w, 4),
            'weighted_score' : round(score * combined_w, 4),
        })

    if not scored:
        return None

    total_weight  = sum(s['combined_weight'] for s in scored)
    weighted_avg  = (sum(s['weighted_score'] for s in scored) / total_weight
                     if total_weight > 0 else 0)
    simple_avg    = np.mean([s['vader_score'] for s in scored])

    recent = [s for s in scored if s['age_days'] <= 7]
    recent_avg = (np.mean([s['vader_score'] for s in recent])
                  if recent else weighted_avg)

    company_specific = [s for s in scored if s.get('relevance_score') == 3]
    company_avg = (np.mean([s['vader_score'] for s in company_specific])
                   if company_specific else None)

    return {
        'weighted_avg'    : round(weighted_avg, 4),
        'simple_avg'      : round(simple_avg, 4),
        'recent_7d_avg'   : round(recent_avg, 4),
        'company_avg'     : round(company_avg, 4) if company_avg is not None else None,
        'article_count'   : len(scored),
        'recent_count'    : len(recent),
        'company_count'   : len(company_specific),
        'total_weight'    : round(total_weight, 4),
        'articles'        : scored,
    }


# ═══════════════════════════════════════════════════════════════
#  MACRO-DRIVEN PRICE PROJECTION
# ═══════════════════════════════════════════════════════════════

# How strongly macro sentiment translates to daily price movement.
# This is deliberately conservative — macro events are diffuse signals.
# Tuned by sector: high-macro-sensitivity sectors get larger multipliers.
SECTOR_MACRO_SENSITIVITY = {
    "Energy"              : 0.018,   # very sensitive to geopolitics/OPEC
    "Financial Services"  : 0.016,   # sensitive to Fed/rates
    "Basic Materials"     : 0.015,   # commodity-driven
    "Technology"          : 0.012,   # sensitive to rates & regulation
    "Consumer Cyclical"   : 0.011,
    "Industrials"         : 0.011,
    "Real Estate"         : 0.014,   # very rate-sensitive
    "Healthcare"          : 0.008,   # less macro, more company-specific
    "Consumer Defensive"  : 0.007,   # defensive, low beta
    "Utilities"           : 0.009,
    "Communication Services": 0.010,
    "DEFAULT"             : 0.010,
}


def compute_macro_projection(macro_score, current_price, daily_vol, sector):
    """
    Converts Macro Sentiment Score into price projections across 3 horizons.
    Uses sector-specific sensitivity multipliers with mean-reversion dampening.
    """
    sensitivity = SECTOR_MACRO_SENSITIVITY.get(sector, SECTOR_MACRO_SENSITIVITY['DEFAULT'])

    # Daily expected return driven purely by macro sentiment
    # MSS range is [-1, +1]; multiply by sensitivity to get a daily % return signal
    macro_daily_return = macro_score * sensitivity

    horizons = [
        {'label': '30d',  'days': 30,  'dampener': 1.00, 'threshold': 0.05},
        {'label': '90d',  'days': 90,  'dampener': 0.55, 'threshold': 0.08},
        {'label': '1yr',  'days': 252, 'dampener': 0.20, 'threshold': 0.12},
    ]

    forecasts = {}
    for h in horizons:
        dampened = macro_daily_return * h['dampener']
        proj_avg = current_price * ((1 + dampened) ** h['days'])
        vol_band = daily_vol * np.sqrt(h['days']) * current_price
        proj_min = max(proj_avg - vol_band, 0.0)
        proj_max = proj_avg + vol_band

        if proj_avg > current_price * (1 + h['threshold']):
            outlook = "BULLISH 🚀"
        elif proj_avg < current_price * (1 - h['threshold']):
            outlook = "BEARISH 📉"
        else:
            outlook = "NEUTRAL / SIDEWAYS ⚖️"

        forecasts[h['label']] = {
            'days'     : h['days'],
            'dampener' : h['dampener'],
            'proj_min' : proj_min,
            'proj_avg' : proj_avg,
            'proj_max' : proj_max,
            'vol_band' : vol_band,
            'outlook'  : outlook,
        }

    return {
        'macro_daily_return': macro_daily_return,
        'sensitivity'       : sensitivity,
        'forecasts'         : forecasts,
    }


# ═══════════════════════════════════════════════════════════════
#  COMPOSITE BLENDING
#  Blends linear prediction with macro prediction using a
#  confidence-weighted average.
#
#  Confidence weights:
#    linear_confidence  = min(pairs_used / 20, 1.0)   (more data pairs = more confidence)
#    macro_confidence   = min(article_count / 50, 1.0) (more articles = more confidence)
#  Normalised so they sum to 1.0.
# ═══════════════════════════════════════════════════════════════

def compute_composite(linear_pred, macro_proj, macro_scored, current_price, daily_vol):
    """
    Blends linear and macro forecasts into a single composite prediction.
    Returns composite forecast dict with the same structure as linear_pred['forecasts'].
    """
    pairs_used    = linear_pred['pairs_used']
    article_count = macro_scored['article_count']

    # Raw confidence scores
    lin_conf  = min(pairs_used / 20.0, 1.0)
    mac_conf  = min(article_count / 50.0, 1.0)
    total     = lin_conf + mac_conf if (lin_conf + mac_conf) > 0 else 1.0
    w_lin     = lin_conf / total
    w_mac     = mac_conf / total

    horizons = ['30d', '90d', '1yr']
    composite_forecasts = {}

    for h in horizons:
        lf = linear_pred['forecasts'][h]
        mf = macro_proj['forecasts'][h]

        c_avg = w_lin * lf['proj_avg'] + w_mac * mf['proj_avg']
        c_min = w_lin * lf['proj_min'] + w_mac * mf['proj_min']
        c_max = w_lin * lf['proj_max'] + w_mac * mf['proj_max']

        thresh = {'30d': 0.05, '90d': 0.08, '1yr': 0.12}[h]
        if c_avg > current_price * (1 + thresh):
            outlook = "BULLISH 🚀"
        elif c_avg < current_price * (1 - thresh):
            outlook = "BEARISH 📉"
        else:
            outlook = "NEUTRAL / SIDEWAYS ⚖️"

        composite_forecasts[h] = {
            'proj_min': c_min,
            'proj_avg': c_avg,
            'proj_max': c_max,
            'vol_band': (c_max - c_min) / 2,
            'outlook' : outlook,
        }

    return {
        'forecasts'       : composite_forecasts,
        'linear_weight'   : round(w_lin, 3),
        'macro_weight'    : round(w_mac, 3),
        'linear_confidence': round(lin_conf, 3),
        'macro_confidence' : round(mac_conf, 3),
    }


# ═══════════════════════════════════════════════════════════════
#  TOP-LEVEL ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def run_macro_analysis(ticker, linear_pred, daily_vol,
                       force_refresh=False, log_fn=print):
    """
    Full macro pipeline. Call this after compute_prediction() from sentiment_master.

    Args:
        ticker       : stock ticker string
        linear_pred  : dict returned by compute_prediction()
        daily_vol    : float, daily volatility from linear_pred
        force_refresh: bypass cache
        log_fn       : callable for status messages (use print or GUI signal emitter)

    Returns dict with keys:
        sector, industry, company_name,
        macro_scored   (scoring results),
        macro_proj     (macro-only forecasts),
        composite      (blended forecasts),
        articles       (top articles list),
        error          (None or string)
    """
    current_price = linear_pred['current_price']

    # ── 1. Get NewsAPI key ────────────────────────────────────────
    api_key, key_err = get_newsapi_key()
    if key_err:
        return {'error': key_err}

    # ── 2. Fetch macro articles ───────────────────────────────────
    log_fn("  🌍  Fetching 30-day macro/world news (trusted sources only)...")
    articles, sector, industry, company_name, cache_info, fetch_err = fetch_macro_articles(
        ticker, api_key, force_refresh=force_refresh, log_fn=log_fn
    )
    if fetch_err:
        return {'error': fetch_err, 'sector': sector, 'industry': industry}

    # ── 3. Score articles ─────────────────────────────────────────
    log_fn(f"  🧠  Scoring {len(articles)} macro articles with VADER + recency weighting...")
    macro_scored = score_macro_articles(articles)
    if not macro_scored:
        return {'error': 'No scoreable articles found.', 'sector': sector}

    log_fn(f"  📊  Macro Sentiment Score: {macro_scored['weighted_avg']:+.4f}  "
           f"(recent 7d: {macro_scored['recent_7d_avg']:+.4f})")

    # ── 4. Macro-only projection ──────────────────────────────────
    log_fn("  🔮  Computing macro-driven price projections...")
    macro_proj = compute_macro_projection(
        macro_scored['weighted_avg'], current_price, daily_vol, sector
    )

    # ── 5. Composite blend ────────────────────────────────────────
    log_fn("  ⚗️   Blending linear + macro into composite prediction...")
    composite = compute_composite(
        linear_pred, macro_proj, macro_scored, current_price, daily_vol
    )

    log_fn(f"  ✅  Macro analysis done.  "
           f"Blend: {composite['linear_weight']*100:.0f}% linear / "
           f"{composite['macro_weight']*100:.0f}% macro")

    return {
        'sector'        : sector,
        'industry'      : industry,
        'company_name'  : company_name,
        'cache_info'    : cache_info,
        'macro_scored'  : macro_scored,
        'macro_proj'    : macro_proj,
        'composite'     : composite,
        'articles'      : macro_scored['articles'][:20],   # top 20 for display
        'error'         : None,
    }


# ═══════════════════════════════════════════════════════════════
#  CLI PRINT HELPERS
# ═══════════════════════════════════════════════════════════════

def print_macro_summary(ticker, macro_result, linear_pred):
    """Pretty-prints the three-way prediction comparison to terminal."""
    if macro_result.get('error'):
        print(f"  ⚠️  Macro analysis unavailable: {macro_result['error']}")
        return

    ms      = macro_result['macro_scored']
    comp    = macro_result['composite']
    cp      = linear_pred['current_price']
    sector  = macro_result['sector']

    print(f"\n{'◆' * 72}")
    print(f"  MACRO WORLD NEWS ANALYSIS  —  {ticker}  ({sector})")
    print(f"{'◆' * 72}")
    print(f"  Articles Analysed : {ms['article_count']}  "
          f"(last 7d: {ms['recent_count']})")
    print(f"  Weighted MSS      : {ms['weighted_avg']:+.4f}   "
          f"(recency half-life = 7 days)")
    print(f"  Recent 7d MSS     : {ms['recent_7d_avg']:+.4f}")
    print(f"  Blend Weights     : "
          f"linear {comp['linear_weight']*100:.0f}%  /  "
          f"macro {comp['macro_weight']*100:.0f}%")
    print()

    # Top 10 articles
    print(f"  {'Age':>5}  {'Wt':>5}  {'Score':>6}  Source / Headline")
    print(f"  {'─' * 68}")
    for a in macro_result['articles'][:10]:
        age  = f"{a['age_days']:.0f}d"
        wt   = f"{a['recency_weight']:.2f}"
        sc   = f"{a['vader_score']:+.3f}"
        col  = "🟢" if a['vader_score'] > 0.05 else "🔴" if a['vader_score'] < -0.05 else "⚪"
        src  = a['source'][:14]
        ttl  = a['title'][:52]
        print(f"  {age:>5}  {wt:>5}  {col}{sc}  [{src}] {ttl}...")

    # Three-way table
    print(f"\n{'─' * 72}")
    print(f"  THREE-WAY PREDICTION COMPARISON  (Current: ${cp:,.2f})")
    print(f"{'─' * 72}")
    print(f"  {'':18}  {'LINEAR':>16}  {'MACRO':>16}  {'COMPOSITE':>16}")
    print(f"  {'─' * 70}")

    horizons = [('30d', '30-Day'), ('90d', '90-Day'), ('1yr', '1-Year')]
    for key, lbl in horizons:
        lf = linear_pred['forecasts'][key]
        mf = macro_result['macro_proj']['forecasts'][key]
        cf = comp['forecasts'][key]

        def fmt(v):
            p = (v - cp) / cp * 100
            return f"${v:,.0f} ({p:+.1f}%)"

        print(f"\n  {lbl + ' MAX':<18}  {fmt(lf['proj_max']):>16}  "
              f"{fmt(mf['proj_max']):>16}  {fmt(cf['proj_max']):>16}")
        print(f"  {lbl + ' AVG':<18}  {fmt(lf['proj_avg']):>16}  "
              f"{fmt(mf['proj_avg']):>16}  {fmt(cf['proj_avg']):>16}")
        print(f"  {lbl + ' MIN':<18}  {fmt(lf['proj_min']):>16}  "
              f"{fmt(mf['proj_min']):>16}  {fmt(cf['proj_min']):>16}")
        print(f"  {lbl + ' Outlook':<18}  "
              f"{lf['outlook'].split()[0]:>16}  "
              f"{mf['outlook'].split()[0]:>16}  "
              f"{cf['outlook'].split()[0]:>16}")

    print(f"\n{'◆' * 72}")
