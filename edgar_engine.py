"""
edgar_engine.py  —  SEC EDGAR Filing Fetcher + AI Analysis

No API key required. Uses SEC's free EDGAR full-text search API.

Filing types monitored:
  8-K   — Material events (earnings, M&A, CEO changes, lawsuits, guidance)
          These are THE highest-signal documents in equity analysis.
          A surprise beat in an 8-K moves stocks 5-15% same day.

  10-Q  — Quarterly report (revenue, EPS, guidance, risk factors)
          Slower-moving but deeply informative for 90d/1yr horizons.

  4     — Insider transactions (Form 4 = exec buys/sells)
          Insider buying = strong bullish signal (they know the business best)
          Insider selling = weak signal (could be diversification)

  13F   — Institutional holdings (hedge funds, mutual funds)
          Big position changes from known funds = medium signal

Pipeline:
  1. Hit EDGAR's company search to get CIK (company identifier).
  2. Fetch recent filings list for the target filing types.
  3. For 8-K/10-Q: download the primary document, strip HTML → plain text.
  4. Send to Claude API for structured analysis:
       - What type of event is this?
       - Is it positive/negative/neutral for shareholders?
       - Magnitude and affected time horizon
  5. Return EDGAR Sentiment Score (ESS) + structured filing summaries.

No extra API key needed — EDGAR is a US government service, always free.
"""

import os
import re
import json
import time
import requests
import numpy as np
from datetime import datetime, timedelta

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

import ssl
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception:
    pass


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

EDGAR_CACHE_DIR  = ".edgar_cache"
EDGAR_CACHE_TTL  = 6     # hours
EDGAR_BASE       = "https://efts.sec.gov/LATEST/search-index"
EDGAR_COMPANY    = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_FILING_URL = "https://www.sec.gov/Archives/edgar/{path}"
EDGAR_SUBMISSIONS= "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt={start}&enddt={end}&forms={forms}"
EDGAR_TICKER_URL = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&company={ticker}&type=&dateb=&owner=include&count=10&search_text=&action=getcompany"
CIK_LOOKUP_URL   = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={ticker}&type=8-K&dateb=&owner=include&count=5&search_text=&output=atom"
SUBMISSIONS_URL  = "https://data.sec.gov/submissions/CIK{cik}.json"

TARGET_FORMS     = ['8-K', '10-Q']
INSIDER_FORMS    = ['4']
LOOKBACK_DAYS    = 60
MAX_FILINGS      = 8    # per form type
MAX_FILING_CHARS = 3000 # chars to send to AI per filing

CLAUDE_MODEL = "claude-haiku-4-5"

HEADERS = {
    "User-Agent": "SentimentResearch research@example.com",   # EDGAR requires this
    "Accept-Encoding": "gzip, deflate",
}

# ── 8-K Item types that are most market-moving ────────────────────────────────
HIGH_SIGNAL_8K_ITEMS = {
    '1.01': 'Material Agreement',
    '1.02': 'Termination of Agreement',
    '1.03': 'Bankruptcy',
    '2.02': 'Results of Operations (Earnings)',
    '2.05': 'Departure of Directors or Officers',
    '2.06': 'Material Impairments',
    '3.01': 'NYSE/NASDAQ Delisting Notice',
    '4.01': 'Change in Auditor',
    '4.02': 'Non-Reliance on Prior Financial Statements',
    '5.02': 'Departure/Appointment of Key Officers',
    '7.01': 'Regulation FD Disclosure (Guidance)',
    '8.01': 'Other Events (catch-all)',
    '9.01': 'Financial Statements and Exhibits',
}


# ═══════════════════════════════════════════════════════════════
#  CACHE
# ═══════════════════════════════════════════════════════════════

def _cache_path(ticker):
    os.makedirs(EDGAR_CACHE_DIR, exist_ok=True)
    return os.path.join(EDGAR_CACHE_DIR, f"{ticker.upper()}.json")

def _load_cache(ticker):
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
        saved = datetime.fromisoformat(data['timestamp'])
        age   = datetime.utcnow() - saved
        if age.total_seconds() < EDGAR_CACHE_TTL * 3600:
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
#  CIK LOOKUP
# ═══════════════════════════════════════════════════════════════

def get_cik(ticker, log_fn=print):
    """
    Resolves ticker → CIK (EDGAR company identifier).
    Uses SEC's company_tickers.json which maps all tickers.
    """
    try:
        resp = requests.get(
            "https://www.sec.gov/files/company_tickers.json",
            headers=HEADERS, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            ticker_upper = ticker.upper()
            for entry in data.values():
                if entry.get('ticker', '').upper() == ticker_upper:
                    cik = str(entry['cik_str']).zfill(10)
                    log_fn(f"  🏛️   EDGAR CIK for {ticker}: {cik}")
                    return cik, None
            return None, f"Ticker {ticker} not found in SEC registry"
    except Exception as e:
        return None, f"CIK lookup failed: {e}"


# ═══════════════════════════════════════════════════════════════
#  FILING FETCHER
# ═══════════════════════════════════════════════════════════════

def fetch_recent_filings(cik, form_types, lookback_days=LOOKBACK_DAYS,
                         max_per_form=MAX_FILINGS, log_fn=print):
    """
    Fetches recent filings for a CIK from EDGAR submissions endpoint.
    Returns list of filing metadata dicts.
    """
    try:
        url  = SUBMISSIONS_URL.format(cik=cik)
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return [], f"EDGAR submissions fetch failed: {resp.status_code}"
        data  = resp.json()
        filings_raw = data.get('filings', {}).get('recent', {})
    except Exception as e:
        return [], str(e)

    forms       = filings_raw.get('form', [])
    dates       = filings_raw.get('filingDate', [])
    accessions  = filings_raw.get('accessionNumber', [])
    primary_docs= filings_raw.get('primaryDocument', [])
    descriptions= filings_raw.get('primaryDocDescription', [])

    cutoff = datetime.utcnow() - timedelta(days=lookback_days)
    results = []
    counts  = {f: 0 for f in form_types}

    for i, form in enumerate(forms):
        if form not in form_types:
            continue
        if counts[form] >= max_per_form:
            continue
        try:
            filed = datetime.strptime(dates[i], '%Y-%m-%d')
        except Exception:
            continue
        if filed < cutoff:
            continue

        acc_clean = accessions[i].replace('-', '')
        acc_dashed= accessions[i]
        doc       = primary_docs[i] if i < len(primary_docs) else ''
        desc      = descriptions[i] if i < len(descriptions) else ''

        results.append({
            'form'       : form,
            'filed_date' : dates[i],
            'accession'  : acc_dashed,
            'doc_url'    : (f"https://www.sec.gov/Archives/edgar/data/"
                            f"{int(cik)}/{acc_clean}/{doc}"),
            'index_url'  : (f"https://www.sec.gov/cgi-bin/browse-edgar?"
                            f"action=getcompany&CIK={cik}&type={form}"
                            f"&dateb=&owner=include&count=5"),
            'description': desc,
        })
        counts[form] += 1

    log_fn(f"  📑  Found {len(results)} recent filings "
           f"({', '.join(f'{v} {k}' for k,v in counts.items() if v > 0)})")
    return results, None


def fetch_filing_text(doc_url, max_chars=MAX_FILING_CHARS, log_fn=print):
    """
    Downloads a filing document and returns clean plain text.
    Handles both HTML and plain-text EDGAR documents.
    """
    try:
        resp = requests.get(doc_url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return ''
        content = resp.text

        # Strip SGML/HTML tags
        content = re.sub(r'<[^>]+>', ' ', content)
        # Remove EDGAR-specific markup
        content = re.sub(r'&[a-zA-Z]+;', ' ', content)
        # Normalise whitespace
        content = re.sub(r'\s+', ' ', content).strip()

        # Find the most informative section
        # For 8-Ks, look for Item sections first
        item_match = re.search(
            r'(Item\s+[0-9]+\.[0-9]+.*?)(?=Item\s+[0-9]+\.[0-9]+|SIGNATURES?|$)',
            content, re.S | re.I)
        if item_match:
            return item_match.group(1)[:max_chars]

        return content[:max_chars]
    except Exception:
        return ''


# ═══════════════════════════════════════════════════════════════
#  AI ANALYSIS OF FILINGS
# ═══════════════════════════════════════════════════════════════

EDGAR_PROMPT = """You are an expert equity analyst specialising in SEC filings.

Analyse this {form_type} filing for {ticker} ({company_name}).
Filing date: {filed_date}

Your task: Determine what this filing means for shareholders.

Output ONLY a JSON object with these fields:
  "event_type"   : brief description (e.g. "Q3 Earnings Beat", "CEO Departure", "Material Contract")
  "score"        : shareholder impact score from -1.0 (very negative) to +1.0 (very positive)
                   Use the FULL range. 0.0 = genuinely neutral or administrative.
  "magnitude"    : "high" | "medium" | "low"  — how much should this move the stock?
  "horizon"      : "30d" | "90d" | "1yr" | "all"
  "reasoning"    : 2-3 sentences explaining the financial implications for shareholders
  "key_numbers"  : list of up to 3 key figures mentioned (e.g. ["Revenue: $88.3B (+6%)", "EPS: $2.15 vs $2.01 est"])
  "red_flags"    : list of concerning phrases, or empty list []

Filing text:
{filing_text}"""


# ═══════════════════════════════════════════════════════════════
#  LOCAL FILING SCORER  — FinBERT + Enhanced VADER (no API key)
# ═══════════════════════════════════════════════════════════════

# 8-K Item numbers that are high/medium signal
HIGH_SIGNAL_ITEMS = {
    '2.02': ('Results of Operations (Earnings)', 'high',  '90d'),
    '4.02': ('Non-Reliance on Financial Statements', 'high', '90d'),
    '3.01': ('Delisting Notice',              'high',  '30d'),
    '1.03': ('Bankruptcy / Receivership',     'high',  '30d'),
    '2.06': ('Material Impairments',          'high',  '90d'),
    '4.01': ('Change in Auditor',             'high',  '90d'),
    '5.02': ('Key Officer Change',            'medium','90d'),
    '1.01': ('Material Agreement',            'medium','1yr'),
    '1.02': ('Termination of Agreement',      'medium','90d'),
    '7.01': ('Regulation FD / Guidance',      'high',  '30d'),
    '8.01': ('Other Material Event',          'medium','30d'),
}

# Financial keywords that signal document polarity
BULLISH_FILING_TERMS = {
    'beat', 'exceeded', 'record', 'raised guidance', 'raised outlook',
    'dividend increase', 'share repurchase', 'buyback', 'appointed',
    'approved', 'agreement', 'partnership', 'expansion', 'growth',
    'increased', 'improvement', 'profit', 'gain', 'positive',
}
BEARISH_FILING_TERMS = {
    'miss', 'missed', 'below', 'cut guidance', 'lowered guidance',
    'withdrew', 'investigation', 'lawsuit', 'fine', 'penalty',
    'bankruptcy', 'default', 'resign', 'terminated', 'impairment',
    'loss', 'decline', 'decreased', 'negative', 'warning', 'risk',
    'delisted', 'restatement', 'non-reliance', 'material weakness',
}


def _score_filing_text_local(text, form_type):
    """
    Scores filing text using FinBERT (if available) + keyword heuristics.
    Returns (score, magnitude, horizon, event_type, key_terms).
    """
    text_lower = text.lower()

    # Detect 8-K item type for magnitude/horizon
    event_type = f"{form_type} Filing"
    magnitude  = 'medium'
    horizon    = '90d'

    if form_type == '8-K':
        for item_num, (label, mag, hor) in HIGH_SIGNAL_ITEMS.items():
            if f'item {item_num}' in text_lower or f'item{item_num}' in text_lower:
                event_type = label
                magnitude  = mag
                horizon    = hor
                break
    elif form_type == '10-Q':
        event_type = 'Quarterly Report (10-Q)'
        magnitude  = 'high'
        horizon    = '90d'

    # Count bullish/bearish keywords
    bull_hits = [t for t in BULLISH_FILING_TERMS if t in text_lower]
    bear_hits = [t for t in BEARISH_FILING_TERMS if t in text_lower]
    key_terms = bull_hits[:3] + [f"-{t}" for t in bear_hits[:3]]

    # Keyword score: sigmoid-like normalisation
    kw_score = (len(bull_hits) - len(bear_hits)) / max(len(bull_hits) + len(bear_hits), 1)
    kw_score = float(np.clip(kw_score, -1.0, 1.0))

    # Try FinBERT on first 512 tokens
    finbert_score = None
    try:
        from ai_sentiment_engine import _finbert_score_text, FINBERT_AVAILABLE
        if FINBERT_AVAILABLE:
            finbert_score = _finbert_score_text(text[:1000])
    except Exception:
        pass

    # Try enhanced VADER
    vader_score = None
    try:
        from ai_sentiment_engine import _vader_score_text
        vader_score = _vader_score_text(text[:2000])
    except Exception:
        pass

    # Ensemble
    if finbert_score is not None and vader_score is not None:
        score = finbert_score * 0.50 + vader_score * 0.30 + kw_score * 0.20
        method = 'finbert+vader+kw'
    elif finbert_score is not None:
        score = finbert_score * 0.65 + kw_score * 0.35
        method = 'finbert+kw'
    elif vader_score is not None:
        score = vader_score * 0.60 + kw_score * 0.40
        method = 'vader+kw'
    else:
        score = kw_score
        method = 'keywords'

    score = float(np.clip(score, -1.0, 1.0))
    reasoning = (f"{method}: bull={len(bull_hits)} bear={len(bear_hits)}"
                 + (f" finbert={finbert_score:+.2f}" if finbert_score else "")
                 + (f" vader={vader_score:+.2f}"   if vader_score else ""))

    return score, magnitude, horizon, event_type, key_terms, reasoning


def analyse_filing_local(filing, ticker, company_name, log_fn=print):
    """
    Analyses a single SEC filing using local FinBERT+VADER+keywords.
    Returns score dict or None. No API key required.
    """
    filing_text = fetch_filing_text(filing['doc_url'], log_fn=log_fn)
    if not filing_text:
        log_fn(f"    ⚠️  Could not fetch filing text for {filing['accession']}")
        return None

    score, magnitude, horizon, event_type, key_terms, reasoning = \
        _score_filing_text_local(filing_text, filing['form'])

    return {
        'event_type' : event_type,
        'score'      : score,
        'magnitude'  : magnitude,
        'horizon'    : horizon,
        'reasoning'  : reasoning,
        'key_numbers': key_terms,
        'red_flags'  : [],
        'form'       : filing['form'],
        'filed'      : filing['filed_date'],
        'doc_url'    : filing['doc_url'],
    }


# ═══════════════════════════════════════════════════════════════
#  INSIDER TRANSACTIONS (Form 4)
# ═══════════════════════════════════════════════════════════════

def parse_insider_transactions(filings_raw_data, cik, lookback_days=60):
    """
    Parses Form 4 filings to extract insider buy/sell signals.
    Returns (net_signal, transactions_list).
      net_signal: +1.0 = heavy buying, -1.0 = heavy selling, 0 = mixed/nothing
    """
    forms      = filings_raw_data.get('form', [])
    dates      = filings_raw_data.get('filingDate', [])
    accessions = filings_raw_data.get('accessionNumber', [])
    issuers    = filings_raw_data.get('reportingName', [])

    cutoff = datetime.utcnow() - timedelta(days=lookback_days)
    transactions = []

    for i, form in enumerate(forms):
        if form != '4':
            continue
        try:
            filed = datetime.strptime(dates[i], '%Y-%m-%d')
        except Exception:
            continue
        if filed < cutoff:
            continue

        name = issuers[i] if i < len(issuers) else 'Unknown'
        transactions.append({
            'filed'    : dates[i],
            'reporter' : name,
            'accession': accessions[i],
        })

    if not transactions:
        return 0.0, []

    # Simple heuristic: more recent filings weight more
    # Without parsing XML we can't know buy/sell — flag as "activity detected"
    return None, transactions   # None = unknown direction, needs XML parsing


# ═══════════════════════════════════════════════════════════════
#  EDGAR SENTIMENT SCORE
# ═══════════════════════════════════════════════════════════════

FORM_WEIGHT = {'8-K': 2.0, '10-Q': 1.5, '10-K': 1.3, '4': 1.0}
RECENCY_HALF_LIFE = 14.0   # filings are slower-moving than news

def compute_edgar_score(analyses):
    """
    Aggregates filing analyses into the EDGAR Sentiment Score (ESS).
    """
    if not analyses:
        return None

    now = datetime.utcnow()
    total_w  = 0.0
    total_ws = 0.0

    for a in analyses:
        try:
            filed    = datetime.strptime(a['filed'], '%Y-%m-%d')
            age_days = max((now - filed).total_seconds() / 86400, 0)
            rec_w    = 2 ** (-age_days / RECENCY_HALF_LIFE)
        except Exception:
            rec_w = 0.5

        form_w = FORM_WEIGHT.get(a.get('form', ''), 1.0)
        mag_w  = {'high': 2.0, 'medium': 1.3, 'low': 0.7}.get(
            a.get('magnitude', 'medium'), 1.0)
        combined_w = rec_w * form_w * mag_w

        a['recency_w']   = round(rec_w, 4)
        a['combined_w']  = round(combined_w, 4)

        total_w  += combined_w
        total_ws += a['score'] * combined_w

    if total_w == 0:
        return None

    weighted_avg = float(np.clip(total_ws / total_w, -1.0, 1.0))
    high_signal  = [a for a in analyses if a.get('magnitude') == 'high']

    return {
        'weighted_avg'  : round(weighted_avg, 4),
        'filing_count'  : len(analyses),
        'high_signal'   : len(high_signal),
        'analyses'      : sorted(analyses, key=lambda x: x['combined_w'], reverse=True),
    }


# ═══════════════════════════════════════════════════════════════
#  TOP-LEVEL ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def run_edgar_analysis(ticker, company_name, force_refresh=False, log_fn=print):
    """
    Full EDGAR pipeline.
    Returns dict with keys: edgar_score, analyses, cik, error.
    """
    if not force_refresh:
        cached, age = _load_cache(ticker)
        if cached is not None:
            log_fn(f"  💾  EDGAR cache hit (age: {age})")
            return {**cached, 'cache_info': f'cached ({age})'}

    log_fn(f"  🏛️   Looking up {ticker} in SEC EDGAR...")
    cik, err = get_cik(ticker, log_fn=log_fn)
    if err:
        return {'error': err, 'edgar_score': None, 'analyses': [],
                'cik': None, 'cache_info': 'live'}

    filings, err = fetch_recent_filings(cik, TARGET_FORMS, log_fn=log_fn)
    if err:
        return {'error': err, 'edgar_score': None, 'analyses': [],
                'cik': cik, 'cache_info': 'live'}

    if not filings:
        return {'error': f'No recent {TARGET_FORMS} filings found in last {LOOKBACK_DAYS} days.',
                'edgar_score': None, 'analyses': [],
                'cik': cik, 'cache_info': 'live'}

    analyses = []
    for filing in filings:
        log_fn(f"  📄  Analysing {filing['form']} filed {filing['filed_date']}...")
        time.sleep(0.3)   # polite to SEC servers
        result = analyse_filing_local(filing, ticker, company_name, log_fn=log_fn)
        if result:
            analyses.append(result)
            score_col = '+' if result['score'] > 0 else ''
            log_fn(f"    ↳ {result['event_type']}  score:{score_col}{result['score']:.2f}  "
                   f"mag:{result['magnitude']}  [{result['horizon']}]")

    if not analyses:
        return {'error': 'Could not score any filings — check internet connection to SEC EDGAR.',
                'edgar_score': None, 'analyses': [],
                'cik': cik, 'cache_info': 'live'}

    edgar_score = compute_edgar_score(analyses)
    log_fn(f"  ✅  EDGAR Score: {edgar_score['weighted_avg']:+.4f}  "
           f"({edgar_score['filing_count']} filings, "
           f"{edgar_score['high_signal']} high-signal)")

    result = {
        'edgar_score': edgar_score,
        'analyses'   : analyses,
        'cik'        : cik,
        'cache_info' : 'live',
        'error'      : None,
    }
    _save_cache(ticker, result)
    return result
