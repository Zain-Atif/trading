# 📈 Stock Sentiment & Prediction Tool

A desktop application that blends **7 independent signal engines** into a single mega-composite stock forecast. Runs entirely on your machine — no subscriptions, no paid APIs required for core functionality.

---

## 🗂 Files

| File | Purpose |
|---|---|
| `sentiment_gui.py` | Main GUI — run this to launch the app |
| `sentiment_master.py` | Core engine: historical sentiment + linear regression |
| `macro_engine.py` | World/macro news sentiment via NewsAPI |
| `fundamentals_engine.py` | P/E, EPS, revenue, margins, analyst targets via yFinance |
| `ai_sentiment_engine.py` | RSS article fetcher + FinBERT + enhanced VADER scorer |
| `edgar_engine.py` | SEC EDGAR 8-K/10-Q filing fetcher + local NLP scorer |
| `trends_engine.py` | Google Trends search momentum signal |
| `signal_aggregator.py` | Blends all 7 signals into mega-composite forecast |

---

## 🧠 Signal Stack

| Layer | Engine | Best horizon | Free? |
|---|---|---|---|
| 1. Linear regression | `sentiment_master` | 30d | ✅ Always |
| 2. Macro news | `macro_engine` | 30d | ✅ NewsAPI free tier |
| 3. AI ensemble | `ai_sentiment_engine` | 30d | ✅ FinBERT runs locally |
| 4. SEC EDGAR | `edgar_engine` | 90d–1yr | ✅ US govt free |
| 5. Fundamentals | `fundamentals_engine` | 1yr | ✅ yFinance free |
| 6. Google Trends | `trends_engine` | 30d | ✅ No key needed |
| 7. Mega-composite | `signal_aggregator` | All | ✅ Derived |

---

## ⚙️ Requirements

### Python version

**Python 3.10 or higher** is required (3.11 or 3.12 recommended).

Check your version:
```bash
python3 --version
```

---

## 🚀 Installation

### macOS

```bash
# 1. Install Homebrew if you don't have it
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. Install Python 3.12
brew install python@3.12

# 3. Create a virtual environment (recommended)
python3.12 -m venv venv-trading
source venv-trading/bin/activate

# 4. Install all dependencies
pip install --upgrade pip
pip install \
    PyQt6 \
    matplotlib \
    numpy \
    requests \
    nltk \
    yfinance \
    transformers \
    torch \
    pytrends

# 5. Download NLTK data (one-time)
python3 -c "import nltk; nltk.download('vader_lexicon')"

# 6. Run the app
python3 sentiment_gui.py
```

> **macOS SSL note:** If you see SSL certificate errors, run:
> ```bash
> /Applications/Python\ 3.12/Install\ Certificates.command
> ```
> Or if using Homebrew Python, the app handles SSL automatically.

---

### Windows

```powershell
# 1. Install Python 3.12 from https://python.org
#    Check "Add Python to PATH" during install

# 2. Open PowerShell and create a virtual environment
python -m venv venv-trading
venv-trading\Scripts\activate

# 3. Install all dependencies
pip install --upgrade pip
pip install PyQt6 matplotlib numpy requests nltk yfinance transformers torch pytrends

# 4. Download NLTK data (one-time)
python -c "import nltk; nltk.download('vader_lexicon')"

# 5. Run the app
python sentiment_gui.py
```

> **Windows / PyTorch note:** `torch` can be large (~2GB with CUDA). If you have no Nvidia GPU,
> use the smaller CPU-only build instead:
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

---

### Ubuntu / Debian Linux

```bash
# 1. Install system dependencies
sudo apt update
sudo apt install -y python3.12 python3.12-venv python3-pip \
                   libgl1 libglib2.0-0 \
                   libxcb-xinerama0 libxcb-cursor0

# 2. Create a virtual environment
python3.12 -m venv venv-trading
source venv-trading/bin/activate

# 3. Install all dependencies
pip install --upgrade pip
pip install PyQt6 matplotlib numpy requests nltk yfinance transformers torch pytrends

# 4. Download NLTK data (one-time)
python3 -c "import nltk; nltk.download('vader_lexicon')"

# 5. Run the app
python3 sentiment_gui.py
```

> **Ubuntu display note:** If you get a `qt.qpa.plugin: could not load xcb` error:
> ```bash
> sudo apt install -y libxcb-cursor0 libxcb-xinerama0
> export QT_QPA_PLATFORM=xcb    # add to ~/.bashrc to make permanent
> ```

---

## 📦 pip install — quick reference

```bash
# All platforms — install everything at once
pip install PyQt6 matplotlib numpy requests nltk yfinance transformers torch pytrends

# CPU-only PyTorch (smaller, Windows/Linux without Nvidia GPU)
pip install PyQt6 matplotlib numpy requests nltk yfinance transformers pytrends
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 🔑 API Keys

All keys are plain `.txt` files placed in the **same folder as the scripts**.

### Required

| File | What it unlocks | Where to get it |
|---|---|---|
| `AlphavantageAPI.txt` | Historical news sentiment | [alphavantage.co](https://www.alphavantage.co/support/#api-key) — free |

Paste your key as a single line, nothing else:
```
ABCDEF1234567890
```

---

### Optional — each adds another signal layer

| File | What it unlocks | Where to get it |
|---|---|---|
| `NewsAPI.txt` | Macro world/sector news | [newsapi.org/register](https://newsapi.org/register) — free tier |

**NewsAPI.txt** format:
```
your_newsapi_key_here
```

---

### No key needed (fully automatic)

| Engine | Why no key |
|---|---|
| Fundamentals (P/E, EPS, margins) | Uses yFinance — Yahoo Finance public data |
| SEC EDGAR (8-K, 10-Q filings) | US government public API |
| Google Trends | Accessed via `pytrends` (unofficial but free) |
| RSS + FinBERT news scoring | Public RSS feeds + local model |

---

### Removed (no longer used)

| Service | Reason removed |
|---|---|
| Anthropic / Claude API | Replaced by free local FinBERT model |
| Gemini API | Replaced by free local FinBERT model |
| Reddit PRAW | API keys no longer freely available |

---

## 🧠 FinBERT — First Run Download

On first analysis the app downloads the **FinBERT model (~500 MB)** from HuggingFace.
This happens **once only** and is cached at `~/.cache/huggingface/`.

You'll see this in the progress log:
```
Downloading/loading FinBERT (first run ~500MB)...
FinBERT loaded.
```

Subsequent runs load from disk in a few seconds.

FinBERT is a BERT model fine-tuned on 10,000+ financial news sentences and is far more
accurate than keyword matching on financial text:

| Text | VADER score | FinBERT score |
|---|---|---|
| "Revenue beat consensus by 4%" | +0.05 | +0.92 |
| "Guidance withdrawn" | -0.10 | -0.89 |
| "Margin expansion continues" | +0.20 | +0.85 |

If `transformers` / `torch` are not installed the app falls back to enhanced VADER-only
scoring — all other features still work.

---

## 📁 Cache Folders

Created automatically in the script directory. Safe to delete to force a full refresh.

| Folder | Contents | TTL |
|---|---|---|
| `.cache/` | Historical sentiment (AlphaVantage) | 24h |
| `.macro_cache/` | Macro news scores | 6h |
| `.ai_cache/` | RSS + FinBERT article scores | 3h |
| `.edgar_cache/` | SEC filing scores | 6h |
| `.trends_cache/` | Google Trends data | 12h |
| `.fund_cache/` | Fundamentals (P/E, EPS etc.) | 24h |

---

## 🖥 Usage

### GUI (recommended)

```bash
python3 sentiment_gui.py          # macOS / Linux
python  sentiment_gui.py          # Windows
```

1. Enter a ticker symbol (e.g. `AAPL`, `TSLA`, `NVDA`, `GOOG`)
2. Set history window in months (default 6, max 60)
3. Click **▶ Analyse**
4. Watch the log — all engines run in sequence, slowest first
5. Chart defaults to **Mega-Composite** — toggle **Linear** to compare

### CLI (no GUI)

```bash
python3 sentiment_master.py AAPL
python3 sentiment_master.py TSLA --months 12
python3 sentiment_master.py NVDA --months 3 --refresh
```

---

## 📊 Chart Toggles

| Button | Shows |
|---|---|
| ● Mega-Composite *(default on)* | All engines blended — most informed forecast |
| ● Linear *(default off)* | Raw regression only — see how much engines adjust it |
| Both on | Overlay: thick lines = mega, thin lines = linear |

Each forecast line shows the target price and % change at its endpoint.
Double-click the chart or press **⛶ Fullscreen** for a larger view.

---

## 📐 Architecture

```
sentiment_gui.py  (PyQt6 desktop GUI)
    │
    ├── sentiment_master.py      AlphaVantage news + yFinance prices + linear regression
    ├── macro_engine.py          NewsAPI headlines + VADER → macro sentiment
    ├── ai_sentiment_engine.py   RSS feeds + FinBERT + enhanced VADER → AISS
    ├── edgar_engine.py          SEC EDGAR 8-K / 10-Q + FinBERT/VADER → ESS
    ├── fundamentals_engine.py   yFinance P/E, EPS, margins, analyst targets
    ├── trends_engine.py         pytrends Google search momentum
    │
    └── signal_aggregator.py    blends all signals → mega-composite
            │
            ├── 30d:  AI(35%) + Trends(15%) + Macro(15%) + Linear(15%) + EDGAR(10%) + Fund(10%)
            ├── 90d:  EDGAR(30%) + AI(25%) + Fund(20%) + Macro(15%) + Linear(10%)
            └── 1yr:  Fund(40%) + EDGAR(35%) + AI(15%) + Macro(10%)
```

---

## 🔧 Troubleshooting

**App won't launch**
- Confirm Python 3.10+: `python3 --version`
- Confirm PyQt6: `pip install PyQt6`
- Ubuntu only: `sudo apt install libxcb-cursor0`

**Fundamentals panel empty**
- Requires internet access to yFinance / Yahoo Finance
- Some non-US or small-cap tickers have limited data — test with `AAPL` or `MSFT`

**Google Trends empty**
- Install pytrends: `pip install pytrends`
- Google rate-limits requests — wait a few minutes and retry with Force Refresh off
- The 12h cache means this usually only matters on the very first run

**SEC EDGAR empty**
- Requires internet to SEC servers (`data.sec.gov`)
- Some smaller companies may not have recent 8-K/10-Q filings
- Check the analysis log for the specific error message

**FinBERT won't load**
- Install both: `pip install transformers torch`
- First run needs ~500 MB download and a working internet connection
- The app continues with VADER-only scoring if FinBERT fails — nothing else breaks

**"AlphaVantage key not found"**
- Create `AlphavantageAPI.txt` in the same folder as `sentiment_gui.py`
- Single line, key only — no spaces, no quotes
- Free key: [alphavantage.co](https://www.alphavantage.co/support/#api-key)

**macOS SSL errors**
```bash
/Applications/Python\ 3.12/Install\ Certificates.command
```

**Windows `torch` install is huge**
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## 📄 Licence

Personal and research use. Data sourced from public free-tier APIs — usage subject to
each provider's terms of service (AlphaVantage, Yahoo Finance/yFinance, NewsAPI, SEC EDGAR,
Google Trends, HuggingFace).
