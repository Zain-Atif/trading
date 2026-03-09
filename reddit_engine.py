"""
reddit_engine.py  —  Reddit Sentiment via PRAW

Subreddits monitored per tier:
  Tier 1 — Directional (take at face value, calibrated)
    r/investing      — institutional-leaning retail, longer-term
    r/stocks         — fundamentals-oriented discussion
    r/SecurityAnalysis — deep DD, academic-style posts

  Tier 2 — Contrarian (WSB is a fade signal when extreme)
    r/wallstreetbets — retail FOMO/panic, contrarian at extremes
    r/options        — positioning signals, unusual activity

  Tier 3 — Supplementary
    r/StockMarket    — general market sentiment
    r/dividends      — income investors, more conservative signal

Methodology:
  1. Search each subreddit for posts mentioning the ticker (PRAW search).
  2. Score post title + body with VADER (fast, no API cost).
  3. Weight by: upvotes, recency, comment count, subreddit tier.
  4. WSB signal is INVERTED when extreme (|score| > 0.5) — fade the crowd.
  5. Return Reddit Sentiment Score (RSS) in [-1, +1] + breakdown by subreddit.

Setup:
  1. Go to https://www.reddit.com/prefs/apps
  2. Click "create another app" → choose "script"
  3. Name: SentimentBot  |  redirect: http://localhost:8080
  4. Copy client_id (under the app name) and client_secret
  5. Save to RedditAPI.txt as two lines:
       client_id=xxxxxxxxxxxx
       client_secret=xxxxxxxxxxxxxxxxxxxxxxxx
       user_agent=SentimentBot/1.0

Requires:  pip install praw
"""

import os
import json
import re
import numpy as np
from datetime import datetime, timedelta

try:
    import praw
    PRAW_AVAILABLE = True
except ImportError:
    PRAW_AVAILABLE = False

try:
    import nltk
    from nltk.sentiment.vader import SentimentIntensityAnalyzer
    import ssl
    try:
        ssl._create_default_https_context = ssl._create_unverified_context
    except Exception:
        pass
    nltk.download('vader_lexicon', quiet=True)
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False


# ═══════════════════════════════════════════════════════════════
#  CONSTANTS
# ═══════════════════════════════════════════════════════════════

REDDIT_KEY_FILE = "RedditAPI.txt"
REDDIT_CACHE_DIR = ".reddit_cache"
REDDIT_CACHE_TTL = 2    # hours — Reddit moves fast

HALF_LIFE_DAYS   = 3.0  # shorter than macro (Reddit is very short-lived)
MAX_POSTS        = 25   # per subreddit
LOOKBACK_DAYS    = 7    # only look at posts from the last 7 days

# Subreddit config: (name, tier, contrarian, base_weight)
SUBREDDITS = [
    ('investing',        1, False, 1.5),
    ('stocks',           1, False, 1.3),
    ('SecurityAnalysis', 1, False, 1.8),   # highest quality
    ('wallstreetbets',   2, True,  0.8),   # contrarian when extreme
    ('options',          2, False, 1.0),
    ('StockMarket',      3, False, 0.9),
    ('dividends',        3, False, 0.7),
]

# WSB contrarian threshold — if |wsb_score| > this, flip the signal
WSB_CONTRARIAN_THRESHOLD = 0.40


# ═══════════════════════════════════════════════════════════════
#  CACHE
# ═══════════════════════════════════════════════════════════════

def _cache_path(ticker):
    os.makedirs(REDDIT_CACHE_DIR, exist_ok=True)
    return os.path.join(REDDIT_CACHE_DIR, f"{ticker.upper()}.json")

def _load_cache(ticker):
    path = _cache_path(ticker)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path) as f:
            data = json.load(f)
        saved = datetime.fromisoformat(data['timestamp'])
        age   = datetime.utcnow() - saved
        if age.total_seconds() < REDDIT_CACHE_TTL * 3600:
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
#  API KEY LOADER
# ═══════════════════════════════════════════════════════════════

def load_reddit_credentials():
    """
    Reads RedditAPI.txt and returns (client_id, client_secret, user_agent).
    File format (one per line):
      client_id=xxxx
      client_secret=xxxx
      user_agent=SentimentBot/1.0
    """
    if not os.path.exists(REDDIT_KEY_FILE):
        return None, None, None, \
               f"{REDDIT_KEY_FILE} not found. See module docstring for setup."
    try:
        creds = {}
        for line in open(REDDIT_KEY_FILE).read().splitlines():
            line = line.strip()
            if '=' in line:
                k, v = line.split('=', 1)
                creds[k.strip()] = v.strip()
        cid    = creds.get('client_id', '')
        csec   = creds.get('client_secret', '')
        ua     = creds.get('user_agent', 'SentimentBot/1.0 by research')
        if not cid or not csec:
            return None, None, None, \
                   "RedditAPI.txt missing client_id or client_secret"
        return cid, csec, ua, None
    except Exception as e:
        return None, None, None, str(e)


# ═══════════════════════════════════════════════════════════════
#  POST FETCHING
# ═══════════════════════════════════════════════════════════════

def fetch_subreddit_posts(reddit, subreddit_name, ticker, company_name,
                          max_posts=MAX_POSTS, log_fn=print):
    """
    Searches a subreddit for posts about the ticker.
    Returns list of post dicts.
    """
    ticker_upper = ticker.upper()
    name_words   = [w for w in company_name.lower().split()
                    if len(w) > 3 and w not in
                    ('inc.','inc','corp','corp.','ltd','the','and','llc')]
    # Multiple search queries for better coverage
    queries = [ticker_upper]
    if name_words:
        queries.append(name_words[0])   # first meaningful name word

    cutoff = datetime.utcnow() - timedelta(days=LOOKBACK_DAYS)
    posts  = []
    seen   = set()

    try:
        sub = reddit.subreddit(subreddit_name)
        for query in queries:
            for post in sub.search(query, sort='relevance', time_filter='week',
                                   limit=max_posts):
                if post.id in seen:
                    continue
                # Date filter
                created = datetime.utcfromtimestamp(post.created_utc)
                if created < cutoff:
                    continue
                # Relevance filter — must mention ticker or company
                combined = (post.title + ' ' + (post.selftext or '')).lower()
                if ticker_upper.lower() not in combined and \
                   not any(w in combined for w in name_words[:2]):
                    continue
                seen.add(post.id)
                posts.append({
                    'id'          : post.id,
                    'title'       : post.title,
                    'body'        : (post.selftext or '')[:800],
                    'score'       : post.score,          # upvotes
                    'upvote_ratio': post.upvote_ratio,
                    'num_comments': post.num_comments,
                    'created_utc' : created.isoformat(),
                    'url'         : f"https://reddit.com{post.permalink}",
                    'subreddit'   : subreddit_name,
                    'flair'       : post.link_flair_text or '',
                })
    except Exception as e:
        log_fn(f"    ⚠️  r/{subreddit_name}: {str(e)[:60]}")

    return posts


# ═══════════════════════════════════════════════════════════════
#  SCORING
# ═══════════════════════════════════════════════════════════════

def score_posts(posts):
    """
    Scores each post with VADER. Returns posts with 'vader_score' added.
    Also extracts bull/bear keyword signals for calibration.
    """
    if not VADER_AVAILABLE:
        for p in posts:
            p['vader_score'] = 0.0
        return posts

    analyzer = SentimentIntensityAnalyzer()

    # Reddit-specific lexicon adjustments
    BULL_TERMS = {'moon', 'bullish', 'buy', 'calls', 'long', 'hold',
                  'diamond', 'hodl', 'squeeze', 'rocket', 'gains', 'tendies',
                  'undervalued', 'breakout', 'catalyst', 'beat', 'upgrade'}
    BEAR_TERMS = {'puts', 'short', 'bearish', 'sell', 'crash', 'dump',
                  'overvalued', 'bubble', 'fraud', 'miss', 'downgrade',
                  'bankruptcy', 'lawsuit', 'investigation', 'warning'}

    for p in posts:
        text  = f"{p['title']}. {p['body']}"
        vader = analyzer.polarity_scores(text)['compound']

        # Keyword boost — Reddit slang isn't in VADER lexicon
        words  = set(text.lower().split())
        bull_k = len(words & BULL_TERMS)
        bear_k = len(words & BEAR_TERMS)
        kw_adj = (bull_k - bear_k) * 0.04   # small adjustment per keyword

        p['vader_score'] = float(np.clip(vader + kw_adj, -1.0, 1.0))
        p['bull_keywords'] = bull_k
        p['bear_keywords'] = bear_k

    return posts


def compute_subreddit_score(posts, base_weight, contrarian, half_life=HALF_LIFE_DAYS):
    """
    Computes a weighted sentiment score for a single subreddit.
    Weights: recency × upvotes_normalised × engagement_bonus
    """
    if not posts:
        return None, []

    now = datetime.utcnow()
    scored = []
    for p in posts:
        # Recency weight
        try:
            created  = datetime.fromisoformat(p['created_utc'])
            age_days = max((now - created).total_seconds() / 86400, 0)
            rec_w    = 2 ** (-age_days / half_life)
        except Exception:
            rec_w = 0.5

        # Upvote weight — log scale (a post with 1000 upvotes isn't 1000x more
        # meaningful than one with 10 — but it is more meaningful)
        upvote_w = np.log1p(max(p['score'], 0) / 100 + 1)

        # Engagement bonus: posts with lots of comments are actively discussed
        comment_w = np.log1p(p['num_comments'] / 20 + 1)

        combined_w = rec_w * upvote_w * comment_w * base_weight
        scored.append({**p, 'combined_w': round(combined_w, 4),
                       'rec_w': round(rec_w, 4)})

    total_w = sum(s['combined_w'] for s in scored)
    if total_w == 0:
        return None, scored

    raw_score = sum(s['vader_score'] * s['combined_w'] for s in scored) / total_w
    raw_score = float(np.clip(raw_score, -1.0, 1.0))

    # Apply contrarian flip for WSB when extreme
    if contrarian and abs(raw_score) > WSB_CONTRARIAN_THRESHOLD:
        final_score = -raw_score * 0.6   # flip and dampen
        flipped     = True
    else:
        final_score = raw_score
        flipped     = False

    return {
        'score'      : round(final_score, 4),
        'raw_score'  : round(raw_score, 4),
        'post_count' : len(scored),
        'flipped'    : flipped,
        'base_weight': base_weight,
    }, scored


# ═══════════════════════════════════════════════════════════════
#  COMPOSITE REDDIT SCORE
# ═══════════════════════════════════════════════════════════════

def compute_reddit_score(subreddit_results):
    """
    Aggregates per-subreddit scores into a single Reddit Sentiment Score.
    Tier 1 subreddits get higher weight than Tier 2/3.
    """
    tier_weight = {1: 1.5, 2: 0.8, 3: 0.6}
    total_w     = 0.0
    total_ws    = 0.0
    breakdown   = {}

    for sub_name, tier, contrarian, base_w in SUBREDDITS:
        result = subreddit_results.get(sub_name)
        if not result or result['post_count'] == 0:
            continue
        w  = base_w * tier_weight[tier] * result['post_count']
        total_w  += w
        total_ws += result['score'] * w
        breakdown[sub_name] = {
            'score'     : result['score'],
            'raw_score' : result['raw_score'],
            'posts'     : result['post_count'],
            'flipped'   : result['flipped'],
            'tier'      : tier,
        }

    if total_w == 0:
        return None

    composite = float(np.clip(total_ws / total_w, -1.0, 1.0))
    total_posts = sum(v['posts'] for v in breakdown.values())
    wsb = breakdown.get('wallstreetbets', {})

    return {
        'composite_score': round(composite, 4),
        'total_posts'    : total_posts,
        'breakdown'      : breakdown,
        'wsb_flipped'    : wsb.get('flipped', False),
        'wsb_raw_score'  : wsb.get('raw_score'),
    }


# ═══════════════════════════════════════════════════════════════
#  TOP-LEVEL ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def run_reddit_analysis(ticker, company_name, force_refresh=False, log_fn=print):
    """
    Full Reddit sentiment pipeline.
    Returns dict with keys: reddit_score, all_posts, breakdown, error.
    """
    if not PRAW_AVAILABLE:
        return {'error': 'praw not installed. Run: pip install praw',
                'reddit_score': None}

    if not force_refresh:
        cached, age = _load_cache(ticker)
        if cached is not None:
            log_fn(f"  💾  Reddit cache hit (age: {age})")
            return {**cached, 'cache_info': f'cached ({age})'}

    cid, csec, ua, err = load_reddit_credentials()
    if err:
        return {'error': err, 'reddit_score': None, 'cache_info': 'live'}

    log_fn(f"  🔴  Connecting to Reddit API...")
    try:
        reddit = praw.Reddit(client_id=cid, client_secret=csec,
                             user_agent=ua, check_for_async=False)
        reddit.read_only = True
    except Exception as e:
        return {'error': f"Reddit auth failed: {e}", 'reddit_score': None}

    subreddit_results = {}
    all_posts_flat    = []

    for sub_name, tier, contrarian, base_w in SUBREDDITS:
        log_fn(f"  📋  Searching r/{sub_name}...")
        posts = fetch_subreddit_posts(reddit, sub_name, ticker,
                                      company_name, log_fn=log_fn)
        if not posts:
            log_fn(f"    → 0 posts found")
            continue
        posts = score_posts(posts)
        sub_result, scored_posts = compute_subreddit_score(
            posts, base_w, contrarian)
        if sub_result:
            subreddit_results[sub_name] = sub_result
            all_posts_flat.extend(scored_posts)
            flip_note = " ↩️ CONTRARIAN FLIP" if sub_result['flipped'] else ""
            log_fn(f"    → {sub_result['post_count']} posts, "
                   f"score: {sub_result['score']:+.3f}{flip_note}")

    reddit_score = compute_reddit_score(subreddit_results)

    if reddit_score:
        log_fn(f"  ✅  Reddit composite: {reddit_score['composite_score']:+.4f}  "
               f"({reddit_score['total_posts']} posts across "
               f"{len(reddit_score['breakdown'])} subreddits)")
        if reddit_score.get('wsb_flipped'):
            log_fn(f"  ↩️   WSB was CONTRARIAN FLIPPED (extreme sentiment detected)")

    # Sort posts by combined_w for display
    all_posts_flat.sort(key=lambda x: x.get('combined_w', 0), reverse=True)

    result = {
        'reddit_score': reddit_score,
        'all_posts'   : all_posts_flat[:30],   # top 30 for display
        'breakdown'   : subreddit_results,
        'cache_info'  : 'live',
        'error'       : None,
    }
    _save_cache(ticker, result)
    return result
