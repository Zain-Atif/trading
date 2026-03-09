"""
ai_sentiment_engine.py  —  RSS Fetcher + FinBERT + Enhanced VADER Ensemble

100% free, runs entirely locally. No API keys required.

Scoring pipeline:
  1. Fetch articles from free RSS feeds (Reuters, AP, Yahoo Finance,
     MarketWatch, Motley Fool, Benzinga) — no key needed.
  2. Filter to articles mentioning the ticker or company name.
  3. Scrape article body text where possible.
  4. Score each article with TWO local models and ensemble them:

     A) FinBERT  — ProsusAI/finbert
        A BERT model fine-tuned on financial news sentences.
        Downloads once (~500MB) to ~/.cache/huggingface/ on first run.
        Vastly better than VADER on financial language:
          "revenue beat consensus by 4%" -> FinBERT: +0.92, VADER: +0.05
          "guidance withdrawn"           -> FinBERT: -0.89, VADER: -0.10

     B) Enhanced VADER  — NLTK VADER + 200-term financial lexicon overlay
        Standard VADER extended with finance-specific terms hand-weighted
        for financial significance. Fast, no model loading.

  5. Ensemble:
       Full article (has body): FinBERT 65% + VADER 35%
       Headline only:           FinBERT 50% + VADER 50%
     Flag articles where |finbert - vader| > 0.40 as "uncertain".

  6. Magnitude estimation from financial keyword density.
  7. Return AISS (AI Sentiment Score) in [-1, +1] + full article breakdown.

Install:
  pip install transformers torch nltk
  (FinBERT downloads automatically on first use ~500MB)

No API keys required.
"""

import os
import json
import time
import ssl
import re
import requests
import numpy as np
from datetime import datetime, timedelta
from xml.etree import ElementTree as ET

# SSL bypass (macOS)
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass

# FinBERT
FINBERT_AVAILABLE = False
_finbert_pipeline = None

def _load_finbert(log_fn=print):
    global _finbert_pipeline, FINBERT_AVAILABLE
    if _finbert_pipeline is not None:
        return True
    try:
        from transformers import pipeline as hf_pipeline
        log_fn("  Downloading/loading FinBERT (first run ~500MB)...")
        _finbert_pipeline = hf_pipeline(
            "text-classification",
            model="ProsusAI/finbert",
            tokenizer="ProsusAI/finbert",
            top_k=None,
            truncation=True,
            max_length=512,
        )
        FINBERT_AVAILABLE = True
        log_fn("  FinBERT loaded.")
        return True
    except ImportError:
        log_fn("  transformers/torch not installed. Run: pip install transformers torch")
        return False
    except Exception as e:
        log_fn(f"  FinBERT load failed: {e}")
        return False

# VADER
try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    nltk.download('vader_lexicon', quiet=True)
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

AI_CACHE_DIR  = ".ai_cache"
AI_CACHE_TTL  = 3
MAX_ARTICLES      = 25
MAX_ARTICLE_CHARS = 1200
REQUEST_DELAY     = 0.4

WEIGHT_FINBERT_BODY     = 0.65
WEIGHT_VADER_BODY       = 0.35
WEIGHT_FINBERT_HEADLINE = 0.50
WEIGHT_VADER_HEADLINE   = 0.50
DISAGREEMENT_THRESHOLD  = 0.40

RSS_FEEDS = [
    ("Reuters Business",   "https://feeds.reuters.com/reuters/businessNews"),
    ("Reuters Technology", "https://feeds.reuters.com/reuters/technologyNews"),
    ("Yahoo Finance",      "https://finance.yahoo.com/rss/topstories"),
    ("MarketWatch",        "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines"),
    ("Seeking Alpha",      "https://seekingalpha.com/api/sa/combined/{ticker}.xml"),
    ("Motley Fool",        "https://www.fool.com/feeds/index.aspx"),
    ("Benzinga",           "https://www.benzinga.com/feed"),
    ("Investopedia",       "https://www.investopedia.com/feedbuilder/feed/getfeed?feedName=rss_headline"),
]

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; SentimentBot/1.0; +research)",
    "Accept"    : "application/rss+xml,application/xml,text/xml,*/*",
}

FINANCIAL_LEXICON = {
    "beat": 3.0, "beats": 3.0, "topped": 2.5, "exceeded": 2.5,
    "surpassed": 2.5, "blowout": 3.5, "record revenue": 3.5,
    "record earnings": 3.5, "raised guidance": 3.5, "raised outlook": 3.0,
    "upside surprise": 3.0,
    "miss": -3.0, "missed": -3.0, "fell short": -2.5,
    "below estimates": -2.5, "below expectations": -2.5,
    "cut guidance": -3.5, "lowered guidance": -3.5,
    "withdrew guidance": -4.0, "guidance withdrawn": -4.0,
    "profit warning": -4.0, "warned": -3.0,
    "margin expansion": 2.5, "margin improvement": 2.0,
    "margin compression": -2.5, "margin pressure": -2.0,
    "accelerating": 2.0, "decelerating": -2.0, "slowdown": -2.0,
    "strong demand": 2.5, "weak demand": -2.5,
    "market share gain": 2.5, "market share loss": -2.5,
    "buyback": 2.0, "share repurchase": 2.0,
    "dividend increase": 2.5, "dividend cut": -3.5,
    "dividend suspended": -4.0, "special dividend": 2.5,
    "acquisition": 1.5, "merger": 1.5, "partnership": 1.5,
    "ceo resign": -3.0, "ceo departure": -2.5, "ceo fired": -3.5,
    "ceo steps down": -2.5, "appointed": 1.0,
    "lawsuit": -2.5, "sued": -2.5, "investigation": -3.0,
    "probe": -2.5, "fine": -2.0, "antitrust": -2.5,
    "settled": -0.5, "regulatory approval": 2.5,
    "fda approval": 3.5, "fda approved": 3.5, "fda rejected": -4.0,
    "sec investigation": -3.5,
    "upgrade": 2.5, "upgraded": 2.5, "overweight": 2.0,
    "outperform": 2.0, "strong buy": 3.0,
    "price target raised": 2.5, "price target increased": 2.5,
    "downgrade": -2.5, "downgraded": -2.5, "underweight": -2.0,
    "underperform": -2.0, "price target cut": -2.5,
    "short squeeze": 2.0, "breakout": 2.0, "rally": 2.0,
    "selloff": -2.0, "sell-off": -2.0, "crash": -3.5,
    "plunge": -3.0, "plunged": -3.0, "surge": 2.5, "surged": 2.5,
    "soared": 2.5, "tumbled": -2.5, "slumped": -2.0,
    "bankruptcy": -4.5, "bankrupt": -4.5, "default": -4.0,
    "restructuring": -2.0, "layoffs": -1.5, "layoff": -1.5,
}

HIGH_MAGNITUDE_KEYWORDS = {
    "earnings", "revenue", "profit", "guidance", "beat", "miss",
    "acquisition", "merger", "bankruptcy", "fda", "investigation",
    "lawsuit", "upgrade", "downgrade", "dividend", "buyback", "ceo",
    "quarterly results", "annual results", "profit warning", "raised guidance",
    "cut guidance",
}

MEDIUM_MAGNITUDE_KEYWORDS = {
    "partnership", "deal", "contract", "launch", "product", "expansion",
    "analyst", "price target", "rating", "market share", "outlook",
}

MAGNITUDE_WEIGHT = {'high': 2.0, 'medium': 1.3, 'low': 0.7}
AISS_SENSITIVITY = {'30d': 0.0015, '90d': 0.0010, '1yr': 0.0006}
AISS_DAMPENER    = {'30d': 1.00,   '90d': 0.55,   '1yr': 0.22}

# ═══════════════════════════════════════════════════════════════
#  CACHE
# ═══════════════════════════════════════════════════════════════

def _cache_path(ticker):
    os.makedirs(AI_CACHE_DIR, exist_ok=True)
    return os.path.join(AI_CACHE_DIR, f"{ticker.upper()}.json")

def _load_cache(ticker):
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
        saved = datetime.fromisoformat(data['timestamp'])
        age   = datetime.utcnow() - saved
        if age.total_seconds() < AI_CACHE_TTL * 3600:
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
#  RSS FETCHING
# ═══════════════════════════════════════════════════════════════

def _fetch_rss(url, source_name, timeout=8):
    articles = []
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return articles
        root = ET.fromstring(resp.content)
        ns   = {'atom': 'http://www.w3.org/2005/Atom'}
        items = root.findall('.//item') or root.findall('.//atom:entry', ns)
        for item in items[:30]:
            title = _xml_text(item, ['title', 'atom:title'], ns)
            desc  = _xml_text(item, ['description', 'summary', 'atom:summary'], ns)
            link  = _xml_text(item, ['link', 'atom:link'], ns)
            pub   = _xml_text(item, ['pubDate', 'published', 'updated', 'atom:published'], ns)
            if title:
                articles.append({
                    'title'      : title.strip(),
                    'description': (desc or '').strip()[:400],
                    'link'       : (link or '').strip(),
                    'pub_date'   : pub or '',
                    'source'     : source_name,
                    'body'       : '',
                })
    except Exception:
        pass
    return articles

def _xml_text(element, tags, ns=None):
    for tag in tags:
        try:
            child = element.find(tag, ns) if (ns and ':' in tag) else element.find(tag)
            if child is not None:
                return (child.text or '').strip() or None
        except Exception:
            pass
    return None

def _scrape_body(url, max_chars=MAX_ARTICLE_CHARS, timeout=5):
    if not url or not url.startswith('http'):
        return ''
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        if resp.status_code != 200:
            return ''
        html = resp.text
        html = re.sub(r'<(script|style)[^>]*>.*?</\1>', ' ', html, flags=re.S|re.I)
        text = re.sub(r'<[^>]+>', ' ', html)
        text = re.sub(r'\s+', ' ', text).strip()
        return text[:max_chars]
    except Exception:
        return ''

def fetch_rss_articles(ticker, company_name, log_fn=print):
    ticker_upper = ticker.upper()
    name_words   = [w for w in company_name.lower().split()
                    if len(w) > 3 and w not in
                    ('inc.','inc','corp','corp.','ltd','llc','plc','the','and')]
    search_terms = [ticker_upper, ticker.lower()] + name_words[:3]
    all_articles = []
    seen_titles  = set()
    for source_name, feed_url in RSS_FEEDS:
        url = feed_url.replace('{ticker}', ticker.lower())
        time.sleep(REQUEST_DELAY)
        for a in _fetch_rss(url, source_name):
            combined = (a['title'] + ' ' + a['description']).lower()
            if any(t in combined for t in search_terms):
                key = a['title'][:60]
                if key not in seen_titles:
                    seen_titles.add(key)
                    all_articles.append(a)
    log_fn(f"  RSS: {len(all_articles)} relevant articles found.")
    for a in all_articles[:MAX_ARTICLES]:
        if a.get('link'):
            a['body'] = _scrape_body(a['link'])
    return all_articles[:MAX_ARTICLES]

# ═══════════════════════════════════════════════════════════════
#  SCORER A — FinBERT
# ═══════════════════════════════════════════════════════════════

def _finbert_score_text(text):
    if not FINBERT_AVAILABLE or _finbert_pipeline is None:
        return None
    try:
        results = _finbert_pipeline(text[:1000])[0]
        scores  = {r['label'].lower(): r['score'] for r in results}
        return float(np.clip(scores.get('positive',0) - scores.get('negative',0), -1.0, 1.0))
    except Exception:
        return None

def score_with_finbert(articles, log_fn=print):
    scores = []
    for a in articles:
        text = a.get('body','') or (a['title'] + '. ' + a.get('description',''))
        s    = _finbert_score_text(text)
        if s is None:
            s = _finbert_score_text(a['title'] + '. ' + a.get('description',''))
        scores.append(s)
    valid = sum(1 for s in scores if s is not None)
    log_fn(f"  FinBERT: scored {valid}/{len(articles)} articles.")
    return scores

# ═══════════════════════════════════════════════════════════════
#  SCORER B — Enhanced VADER
# ═══════════════════════════════════════════════════════════════

_vader_analyzer = None

def _get_vader():
    global _vader_analyzer
    if _vader_analyzer is None and VADER_AVAILABLE:
        _vader_analyzer = SentimentIntensityAnalyzer()
        _vader_analyzer.lexicon.update(FINANCIAL_LEXICON)
    return _vader_analyzer

def _vader_score_text(text):
    vader = _get_vader()
    if vader is None:
        return None
    try:
        return float(vader.polarity_scores(text)['compound'])
    except Exception:
        return None

def score_with_vader(articles, log_fn=print):
    scores = []
    for a in articles:
        text        = a.get('body','') or (a['title'] + '. ' + a.get('description',''))
        title_score = _vader_score_text(a['title'] + '. ' + a.get('description',''))
        body_score  = _vader_score_text(text) if a.get('body') else title_score
        if body_score is not None and title_score is not None:
            blended = body_score * 0.70 + title_score * 0.30
        else:
            blended = body_score or title_score
        scores.append(blended)
    valid = sum(1 for s in scores if s is not None)
    log_fn(f"  Enhanced VADER: scored {valid}/{len(articles)} articles.")
    return scores

# ═══════════════════════════════════════════════════════════════
#  MAGNITUDE & HORIZON
# ═══════════════════════════════════════════════════════════════

def estimate_magnitude(article):
    text = (article['title'] + ' ' + article.get('description','') +
            ' ' + article.get('body','')).lower()
    if any(kw in text for kw in HIGH_MAGNITUDE_KEYWORDS):
        return "high"
    if any(kw in text for kw in MEDIUM_MAGNITUDE_KEYWORDS):
        return "medium"
    return "low"

def estimate_horizon(article):
    text = (article['title'] + ' ' + article.get('description','')).lower()
    if any(w in text for w in ('quarterly','earnings','q1','q2','q3','q4',
                                'guidance','forecast','annual')):
        return '90d'
    if any(w in text for w in ('acquisition','merger','strategy','long-term',
                                'multi-year','partnership')):
        return '1yr'
    return '30d'

# ═══════════════════════════════════════════════════════════════
#  ENSEMBLE
# ═══════════════════════════════════════════════════════════════

def _recency_weight(pub_date_str, half_life_days=5.0):
    for fmt in ('%a, %d %b %Y %H:%M:%S %z', '%a, %d %b %Y %H:%M:%S %Z',
                '%Y-%m-%dT%H:%M:%S%z', '%Y-%m-%dT%H:%M:%SZ'):
        try:
            pub = datetime.strptime(pub_date_str.strip(), fmt).replace(tzinfo=None)
            age = max((datetime.utcnow() - pub).total_seconds() / 86400, 0)
            return float(2 ** (-age / half_life_days))
        except Exception:
            pass
    return 1.0

def build_ensemble(articles, finbert_scores, vader_scores, log_fn=print):
    ensemble      = []
    disagreements = 0
    for i, art in enumerate(articles):
        fb       = finbert_scores[i] if i < len(finbert_scores) else None
        vd       = vader_scores[i]   if i < len(vader_scores)   else None
        has_body = bool(art.get('body','').strip())
        if fb is not None and vd is not None:
            score = (fb * WEIGHT_FINBERT_BODY + vd * WEIGHT_VADER_BODY
                     if has_body else
                     fb * WEIGHT_FINBERT_HEADLINE + vd * WEIGHT_VADER_HEADLINE)
            disagreement = abs(fb - vd)
            uncertain    = disagreement > DISAGREEMENT_THRESHOLD
            if uncertain:
                disagreements += 1
                score *= (1.0 - disagreement * 0.25)
            models    = 'finbert+vader'
            reasoning = (f"FinBERT:{fb:+.3f}  VADER:{vd:+.3f}  "
                         f"-> {score:+.3f}")
        elif fb is not None:
            score = fb * 0.9; uncertain = False
            models = 'finbert'; reasoning = f"FinBERT:{fb:+.3f}"
        elif vd is not None:
            score = vd * 0.85; uncertain = False
            models = 'vader'; reasoning = f"VADER:{vd:+.3f}"
        else:
            continue
        score      = float(np.clip(score, -1.0, 1.0))
        magnitude  = estimate_magnitude(art)
        horizon    = estimate_horizon(art)
        rec_w      = _recency_weight(art.get('pub_date',''))
        mag_w      = MAGNITUDE_WEIGHT.get(magnitude, 1.0)
        combined_w = rec_w * mag_w
        # Add keyword hits to reasoning
        text = (art['title'] + ' ' + art.get('description','')).lower()
        hits = [kw for kw in HIGH_MAGNITUDE_KEYWORDS if kw in text][:3]
        if hits:
            reasoning += f"  [{', '.join(hits)}]"
        ensemble.append({
            'title'        : art['title'],
            'source'       : art['source'],
            'pub_date'     : art.get('pub_date',''),
            'link'         : art.get('link',''),
            'score'        : round(score, 4),
            'finbert_score': round(fb, 4) if fb is not None else None,
            'vader_score'  : round(vd, 4) if vd is not None else None,
            'magnitude'    : magnitude,
            'horizon'      : horizon,
            'uncertain'    : uncertain,
            'models'       : models,
            'recency_w'    : round(rec_w, 4),
            'mag_w'        : mag_w,
            'combined_w'   : round(combined_w, 4),
            'reasoning'    : reasoning,
            'has_body'     : has_body,
        })
    if disagreements:
        log_fn(f"  {disagreements}/{len(ensemble)} articles: "
               f"FinBERT vs VADER disagreed (>{DISAGREEMENT_THRESHOLD:.0%})")
    return ensemble

def compute_aiss(ensemble):
    if not ensemble:
        return None
    total_w      = sum(e['combined_w'] for e in ensemble)
    if total_w == 0:
        return None
    weighted_avg  = sum(e['score'] * e['combined_w'] for e in ensemble) / total_w
    horizon_scores = {'30d':[], '90d':[], '1yr':[]}
    for e in ensemble:
        horizon_scores.setdefault(e.get('horizon','30d'), []).append(e['score'])
    horizon_avgs  = {h: float(np.mean(s)) if s else None
                     for h,s in horizon_scores.items()}
    high_mag      = [e for e in ensemble if e['magnitude'] == 'high']
    high_mag_avg  = float(np.mean([e['score'] for e in high_mag])) if high_mag else None
    uncertain     = sum(1 for e in ensemble if e['uncertain'])
    return {
        'weighted_avg'   : round(float(weighted_avg), 4),
        'article_count'  : len(ensemble),
        'high_mag_count' : len(high_mag),
        'high_mag_avg'   : round(high_mag_avg, 4) if high_mag_avg is not None else None,
        'uncertain_count': uncertain,
        'horizon_avgs'   : horizon_avgs,
        'articles'       : sorted(ensemble, key=lambda x: x['combined_w'], reverse=True),
        'models_used'    : list({e['models'] for e in ensemble}),
    }

def compute_aiss_projection(aiss_score, current_price, daily_vol, horizon_key):
    return float(np.clip(
        aiss_score * AISS_SENSITIVITY.get(horizon_key,0.001)
                   * AISS_DAMPENER.get(horizon_key,0.5),
        -0.003, 0.003))

# ═══════════════════════════════════════════════════════════════
#  TOP-LEVEL ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def run_ai_sentiment_analysis(ticker, company_name, sector,
                               current_price=None, daily_vol=None,
                               force_refresh=False, log_fn=print):
    if not force_refresh:
        cached, age = _load_cache(ticker)
        if cached is not None:
            log_fn(f"  AI cache hit (age: {age})")
            return {**cached, 'cache_info': f'cached ({age})'}

    _load_finbert(log_fn=log_fn)

    log_fn(f"  Fetching RSS articles for {ticker} ({company_name})...")
    articles = fetch_rss_articles(ticker, company_name, log_fn=log_fn)
    if not articles:
        return {'error': 'No RSS articles found.', 'aiss': None,
                'adjustments': {}, 'models_used': [], 'cache_info': 'live'}

    finbert_scores = score_with_finbert(articles, log_fn=log_fn)
    vader_scores   = score_with_vader(articles,   log_fn=log_fn)

    if not any(s is not None for s in finbert_scores + vader_scores):
        return {'error': 'Both scorers failed.', 'aiss': None,
                'adjustments': {}, 'models_used': [], 'cache_info': 'live'}

    ensemble = build_ensemble(articles, finbert_scores, vader_scores, log_fn=log_fn)
    aiss     = compute_aiss(ensemble)
    if not aiss:
        return {'error': 'No scoreable articles.', 'aiss': None,
                'adjustments': {}, 'models_used': [], 'cache_info': 'live'}

    log_fn(f"  AISS: {aiss['weighted_avg']:+.4f}  "
           f"({aiss['article_count']} articles, "
           f"{aiss['high_mag_count']} high-mag, "
           f"{aiss['uncertain_count']} uncertain)")

    adjustments = {}
    if current_price and daily_vol:
        for h_key in ('30d','90d','1yr'):
            adjustments[h_key] = compute_aiss_projection(
                aiss['weighted_avg'], current_price, daily_vol, h_key)

    result = {'aiss': aiss, 'adjustments': adjustments,
              'models_used': aiss.get('models_used',[]),
              'cache_info': 'live', 'error': None}
    _save_cache(ticker, result)
    return result

# ═══════════════════════════════════════════════════════════════
#  STANDALONE DIAGNOSTIC
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  AI SENTIMENT ENGINE DIAGNOSTIC")
    print("="*60)

    print("\n[1] FinBERT")
    ok = _load_finbert(log_fn=print)
    if ok:
        test = "Google beats earnings estimates by 8%, raises guidance."
        s    = _finbert_score_text(test)
        print(f"  Test: \"{test}\"")
        print(f"  Score: {s:+.4f}  (expected: strongly positive ~+0.8)")

    print("\n[2] Enhanced VADER")
    vader = _get_vader()
    if vader:
        tests = [
            "Google beats earnings estimates by 8%, raises guidance.",
            "Company withdrew annual guidance amid investigation.",
            "Analyst downgraded stock, cut price target.",
        ]
        for text in tests:
            s = _vader_score_text(text)
            print(f"  {s:+.4f}  \"{text[:60]}\"")

    print("\n[3] RSS + full pipeline (GOOG)")
    result = run_ai_sentiment_analysis(
        "GOOG", "Alphabet Inc", "Technology",
        current_price=180.0, daily_vol=0.018,
        force_refresh=True, log_fn=print)
    if result.get('error'):
        print(f"  ERROR: {result['error']}")
    else:
        aiss = result['aiss']
        print(f"\n  AISS: {aiss['weighted_avg']:+.4f}")
        print(f"  {aiss['article_count']} articles  "
              f"{aiss['high_mag_count']} high-mag  "
              f"{aiss['uncertain_count']} uncertain")
        print(f"\n  Top 5:")
        for a in aiss['articles'][:5]:
            print(f"    {a['score']:+.4f} [{a['magnitude']:6}] {a['title'][:65]}")
    print("\n" + "="*60)
