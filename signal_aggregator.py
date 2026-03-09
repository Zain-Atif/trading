"""
signal_aggregator.py  —  Master Signal Blender

Combines all available signal engines into a single composite prediction.

Signal stack (7 layers):
  ┌─────────────────────────────────────────────────────────────────┐
  │  Layer          │ Engine             │ Horizon │ Weight range   │
  ├─────────────────────────────────────────────────────────────────┤
  │  1. Linear      │ sentiment_master   │ 30d     │ 5–15%          │
  │  2. Macro News  │ macro_engine       │ 30d     │ 5–15%          │
  │  3. AI Ensemble │ ai_sentiment_engine│ 30d     │ 20–35% ★       │
  │  4. Reddit      │ reddit_engine      │ 30d     │ 10–20%         │
  │  5. EDGAR       │ edgar_engine       │ 90d–1yr │ 15–30% ★★      │
  │  6. Fundamentals│ fundamentals_engine│ 1yr     │ 10–20%         │
  │  7. Trends      │ trends_engine      │ 30d     │ 5–10%          │
  └─────────────────────────────────────────────────────────────────┘

  ★  AI Ensemble gets higher weight because it reads full article text
     with contextual understanding, not just keyword matching.
  ★★ EDGAR gets highest weight at 1yr because SEC filings are the most
     reliable signal for fundamental stock direction.

Horizon-specific blending:
  The composite is computed SEPARATELY for each horizon, because different
  signals are predictive at different timeframes:

  30-day:  AI Ensemble (35%) + Reddit (20%) + Trends (15%) + Macro (15%) + Linear (15%)
  90-day:  EDGAR (30%) + AI Ensemble (25%) + Fundamentals (20%) + Macro (15%) + Reddit (10%)
  1-year:  Fundamentals (40%) + EDGAR (35%) + AI Ensemble (15%) + Macro (10%)
"""

import numpy as np
from datetime import datetime


# ═══════════════════════════════════════════════════════════════
#  HORIZON WEIGHTS
#  Each row must sum to 1.0. Missing engines are redistributed.
# ═══════════════════════════════════════════════════════════════

HORIZON_WEIGHTS = {
    '30d': {
        'ai_ensemble' : 0.35,
        'reddit'      : 0.20,
        'trends'      : 0.15,
        'macro'       : 0.15,
        'linear'      : 0.15,
        'edgar'       : 0.00,
        'fundamentals': 0.00,
    },
    '90d': {
        'edgar'       : 0.30,
        'ai_ensemble' : 0.25,
        'fundamentals': 0.20,
        'macro'       : 0.15,
        'reddit'      : 0.10,
        'linear'      : 0.00,
        'trends'      : 0.00,
    },
    '1yr': {
        'fundamentals': 0.40,
        'edgar'       : 0.35,
        'ai_ensemble' : 0.15,
        'macro'       : 0.10,
        'reddit'      : 0.00,
        'linear'      : 0.00,
        'trends'      : 0.00,
    },
}

# Max daily return adjustment per signal per horizon (caps runaway scores)
MAX_DAILY_ADJ = 0.0025   # 0.25% per day max per signal

# Sensitivity: how much a ±1.0 signal score moves the daily return
SIGNAL_SENSITIVITY = {
    'ai_ensemble' : 0.0018,
    'reddit'      : 0.0010,
    'trends'      : 0.0007,
    'macro'       : 0.0012,
    'linear'      : 0.0015,
    'edgar'       : 0.0020,
    'fundamentals': 0.0015,
}


def _collect_scores(linear_pred, macro_result, ai_result,
                    reddit_result, edgar_result, fund_result, trends_result):
    """
    Extracts a normalised score [-1, +1] from each engine's result dict.
    Returns dict: engine_name → score (None if unavailable).
    """
    scores = {}

    # Linear sentiment (convert daily_exp_return to [-1,+1] approx)
    if linear_pred and linear_pred.get('pairs_used', 0) >= 3:
        der = linear_pred.get('daily_exp_return', 0.0)
        scores['linear'] = float(np.clip(der / 0.005, -1.0, 1.0))
    else:
        scores['linear'] = None

    # Macro
    if macro_result and not macro_result.get('error'):
        ms = macro_result.get('macro_scored', {})
        scores['macro'] = ms.get('weighted_avg')
    else:
        scores['macro'] = None

    # AI Ensemble
    if ai_result and not ai_result.get('error') and ai_result.get('aiss'):
        scores['ai_ensemble'] = ai_result['aiss'].get('weighted_avg')
    else:
        scores['ai_ensemble'] = None

    # Reddit
    if reddit_result and not reddit_result.get('error'):
        rs = reddit_result.get('reddit_score', {})
        scores['reddit'] = rs.get('composite_score') if rs else None
    else:
        scores['reddit'] = None

    # EDGAR
    if edgar_result and not edgar_result.get('error'):
        es = edgar_result.get('edgar_score', {})
        scores['edgar'] = es.get('weighted_avg') if es else None
    else:
        scores['edgar'] = None

    # Fundamentals
    if fund_result and not fund_result.get('error') and fund_result.get('fund_score'):
        scores['fundamentals'] = fund_result['fund_score'].get('total_score')
    else:
        scores['fundamentals'] = None

    # Trends
    if trends_result and not trends_result.get('error'):
        ts = trends_result.get('trends_score', {})
        scores['trends'] = ts.get('composite') if ts else None
    else:
        scores['trends'] = None

    return scores


def compute_mega_composite(linear_pred, macro_result, ai_result,
                           reddit_result, edgar_result,
                           fund_result, trends_result,
                           current_price, daily_vol, log_fn=print):
    """
    Computes the mega-composite prediction across all three horizons.

    Returns dict:
      scores_available  — which engines contributed
      scores            — raw engine scores
      horizon_composites — {horizon: {score, adjustments, proj_min/avg/max, outlook}}
      coverage          — fraction of possible signals present
    """
    scores = _collect_scores(linear_pred, macro_result, ai_result,
                             reddit_result, edgar_result, fund_result, trends_result)

    available = {k: v for k, v in scores.items() if v is not None}
    coverage  = len(available) / len(scores)

    log_fn(f"  🧩  Signal coverage: {len(available)}/{len(scores)} engines "
           f"({coverage*100:.0f}%): {', '.join(available.keys())}")

    if not available:
        return None

    horizon_composites = {}

    for h_key in ('30d', '90d', '1yr'):
        h_days    = {'30d': 30, '90d': 90, '1yr': 252}[h_key]
        h_weights = HORIZON_WEIGHTS[h_key]
        dampener  = {'30d': 1.00, '90d': 0.55, '1yr': 0.25}[h_key]
        threshold = {'30d': 0.05, '90d': 0.08, '1yr': 0.12}[h_key]

        # Redistribute weight from unavailable engines proportionally
        active_weights = {k: h_weights[k] for k in available if h_weights.get(k, 0) > 0}
        total_active_w = sum(active_weights.values())

        if total_active_w == 0:
            # All relevant engines for this horizon are missing — fall back
            active_weights = {k: 1.0 for k in available}
            total_active_w = len(available)

        # Normalise weights
        norm_weights = {k: v / total_active_w for k, v in active_weights.items()}

        # Composite score for this horizon
        composite_score = sum(
            available[k] * norm_weights.get(k, 0.0)
            for k in available if k in norm_weights
        )
        composite_score = float(np.clip(composite_score, -1.0, 1.0))

        # Convert composite score → daily return adjustment
        # Each engine contributes its own sensitivity, weighted
        total_daily_adj = sum(
            available[k] * SIGNAL_SENSITIVITY.get(k, 0.001) * norm_weights.get(k, 0.0)
            for k in available if k in norm_weights
        )
        total_daily_adj = float(np.clip(total_daily_adj, -MAX_DAILY_ADJ * 3, MAX_DAILY_ADJ * 3))

        # Price projections
        dampened_return = total_daily_adj * dampener
        proj_avg = current_price * ((1 + dampened_return) ** h_days)
        vol_band = daily_vol * np.sqrt(h_days) * current_price
        proj_min = max(proj_avg - vol_band, 0.0)
        proj_max = proj_avg + vol_band

        # Outlook label
        if proj_avg > current_price * (1 + threshold):
            outlook = "BULLISH 🚀"
        elif proj_avg < current_price * (1 - threshold):
            outlook = "BEARISH 📉"
        else:
            outlook = "NEUTRAL / SIDEWAYS ⚖️"

        horizon_composites[h_key] = {
            'composite_score'  : round(composite_score, 4),
            'daily_adj'        : round(total_daily_adj, 6),
            'norm_weights'     : norm_weights,
            'proj_min'         : proj_min,
            'proj_avg'         : proj_avg,
            'proj_max'         : proj_max,
            'vol_band'         : vol_band,
            'outlook'          : outlook,
            'days'             : h_days,
            'dampener'         : dampener,
        }

        pct = lambda v: (v - current_price) / current_price * 100
        log_fn(f"  📊  {h_key} mega-composite: "
               f"score={composite_score:+.3f}  "
               f"→ AVG ${proj_avg:,.0f} ({pct(proj_avg):+.1f}%)  "
               f"[{outlook.split()[0]}]")

    return {
        'scores_available'  : list(available.keys()),
        'scores'            : scores,
        'horizon_composites': horizon_composites,
        'coverage'          : round(coverage, 2),
        'timestamp'         : datetime.utcnow().isoformat(),
    }


def format_signal_table(mega_composite, current_price):
    """Returns a formatted text table of all signals for CLI/report output."""
    if not mega_composite:
        return "  No mega-composite available.\n"

    lines = []
    SEP   = "  " + "─" * 70
    scores = mega_composite['scores']

    lines.append(SEP)
    lines.append(f"  {'SIGNAL':<20}  {'SCORE':>8}  {'STATUS'}")
    lines.append(SEP)

    labels = {
        'ai_ensemble' : 'AI Ensemble (RSS)',
        'reddit'      : 'Reddit Sentiment',
        'trends'      : 'Google Trends',
        'macro'       : 'Macro News',
        'linear'      : 'Linear (AV)',
        'edgar'       : 'SEC EDGAR Filings',
        'fundamentals': 'Fundamentals',
    }

    for key, label in labels.items():
        s = scores.get(key)
        if s is not None:
            bar  = '█' * int(abs(s) * 10)
            side = '+' if s > 0 else '-'
            lines.append(f"  {label:<20}  {s:>+8.4f}  {side}{bar}")
        else:
            lines.append(f"  {label:<20}  {'N/A':>8}  (not available)")

    lines.append(SEP)
    lines.append(f"  {'Coverage':<20}  {mega_composite['coverage']*100:.0f}% of signals available")
    lines.append("")

    hc = mega_composite['horizon_composites']
    lines.append(f"  {'':22}  {'30-DAY':>16}  {'90-DAY':>16}  {'1-YEAR':>16}")
    lines.append(SEP)
    for row, key in [("MAX (bull +1σ)", 'proj_max'),
                     ("AVG (base case)", 'proj_avg'),
                     ("MIN (bear -1σ)", 'proj_min')]:
        vals = [hc[h][key] for h in ('30d','90d','1yr')]
        pcts = [(v - current_price)/current_price*100 for v in vals]
        cols = [f"${v:,.0f}({p:+.1f}%)" for v,p in zip(vals,pcts)]
        lines.append(f"  {row:<22}  {cols[0]:>16}  {cols[1]:>16}  {cols[2]:>16}")
    lines.append(SEP)
    outlooks = [hc[h]['outlook'].split()[0] for h in ('30d','90d','1yr')]
    lines.append(f"  {'Outlook':<22}  {outlooks[0]:>16}  {outlooks[1]:>16}  {outlooks[2]:>16}")

    return '\n'.join(lines)
