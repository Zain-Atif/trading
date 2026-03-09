"""
sentiment_gui.py  —  PyQt6 front-end for sentiment_master.py
Run with:  python3 sentiment_gui.py
Requires:  pip install PyQt6 matplotlib
           sentiment_master.py + macro_engine.py in the same directory.
"""

import sys
import numpy as np
from datetime import datetime, timedelta

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QTextEdit, QFrame, QSplitter,
    QStatusBar, QGroupBox, QProgressBar, QCheckBox, QDialog, QScrollArea,
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
import matplotlib.dates as mdates
import matplotlib.ticker

from sentiment_master import (
    get_historical_sentiment,
    get_augmented_sentiment,
    get_price_data,
    compute_prediction,
    write_prediction_report,
    CACHE_TTL_HOURS,
)

# ═══════════════════════════════════════════════════════════════
#  COLOUR PALETTE
# ═══════════════════════════════════════════════════════════════
BG       = "#0d1117"
BG2      = "#161b22"
BG3      = "#21262d"
BORDER   = "#30363d"
TEXT     = "#e6edf3"
TEXT_DIM = "#8b949e"
GREEN    = "#3fb950"
RED      = "#f85149"
YELLOW   = "#d29922"
BLUE     = "#58a6ff"
PURPLE   = "#bc8cff"
ORANGE   = "#ffa657"
WHITE    = "#ffffff"

STYLE_MAIN = f"""
    QMainWindow, QWidget, QDialog {{
        background-color: {BG};
        color: {TEXT};
        font-family: 'SF Mono', 'Consolas', 'Menlo', monospace;
        font-size: 14px;
    }}
    QGroupBox {{
        border: 1px solid {BORDER};
        border-radius: 6px;
        margin-top: 10px;
        padding-top: 6px;
        color: {BLUE};
        font-weight: bold;
        font-size: 13px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 10px;
        padding: 0 4px;
    }}
    QLineEdit {{
        background-color: {BG3};
        border: 1px solid {BORDER};
        border-radius: 4px;
        padding: 6px 10px;
        color: {TEXT};
        font-size: 15px;
    }}
    QLineEdit:focus {{ border: 1px solid {BLUE}; }}
    QPushButton {{
        background-color: {BG3};
        border: 1px solid {BORDER};
        border-radius: 4px;
        padding: 7px 16px;
        color: {TEXT};
        font-weight: bold;
        font-size: 14px;
    }}
    QPushButton:hover {{
        background-color: {BLUE};
        color: {BG};
        border-color: {BLUE};
    }}
    QPushButton:pressed {{ background-color: #1f6feb; }}
    QPushButton:disabled {{ color: {TEXT_DIM}; background-color: {BG2}; }}
    QTextEdit {{
        background-color: {BG2};
        border: 1px solid {BORDER};
        border-radius: 4px;
        color: {TEXT};
        font-size: 13px;
    }}
    QScrollBar:vertical {{
        background: {BG2}; width: 8px; border-radius: 4px;
    }}
    QScrollBar::handle:vertical {{
        background: {BORDER}; border-radius: 4px; min-height: 20px;
    }}
    QScrollBar:horizontal {{
        background: {BG2}; height: 8px; border-radius: 4px;
    }}
    QScrollBar::handle:horizontal {{
        background: {BORDER}; border-radius: 4px; min-width: 20px;
    }}
    QLabel {{ color: {TEXT}; }}
    QStatusBar {{
        background-color: {BG2};
        color: {TEXT_DIM};
        border-top: 1px solid {BORDER};
        font-size: 13px;
    }}
    QProgressBar {{
        background-color: {BG3};
        border: 1px solid {BORDER};
        border-radius: 3px;
        height: 4px;
    }}
    QProgressBar::chunk {{
        background-color: {BLUE};
        border-radius: 3px;
    }}
    QCheckBox {{ color: {TEXT_DIM}; spacing: 6px; font-size: 13px; }}
    QCheckBox::indicator {{
        width: 14px; height: 14px;
        border: 1px solid {BORDER};
        border-radius: 3px;
        background: {BG3};
    }}
    QCheckBox::indicator:checked {{
        background: {BLUE}; border-color: {BLUE};
    }}
    QSplitter::handle {{ background-color: {BORDER}; }}
"""


# ═══════════════════════════════════════════════════════════════
#  WORKER THREAD
# ═══════════════════════════════════════════════════════════════

class AnalysisWorker(QThread):
    progress = pyqtSignal(str)
    finished = pyqtSignal(dict)
    error    = pyqtSignal(str)

    def __init__(self, ticker, months, force_refresh=False):
        super().__init__()
        self.ticker        = ticker
        self.months        = months
        self.force_refresh = force_refresh

    def run(self):
        result = {}
        try:
            self.progress.emit("📡  Fetching historical sentiment (Alpha Vantage)...")
            hist_data, hist_err = get_historical_sentiment(
                self.ticker, self.months, self.force_refresh)
            result['hist_data'] = hist_data
            result['hist_err']  = hist_err

            self.progress.emit("📊  Fetching live sentiment (yFinance + VADER)...")
            live_data, live_err = get_augmented_sentiment(self.ticker)
            result['live_data'] = live_data
            result['live_err']  = live_err

            self.progress.emit("💹  Fetching price history...")
            price_hist = None
            if hist_data:
                price_hist, price_err = get_price_data(
                    self.ticker, hist_data['start_date'], hist_data['end_date'])
                result['price_hist'] = price_hist
                result['price_err']  = price_err

            # ── 4. Fundamentals ───────────────────────────────────
            self.progress.emit("📐  Fetching fundamentals (P/E · EPS · Revenue · Analysts)...")
            fund_result = None
            try:
                from fundamentals_engine import run_fundamental_analysis
                cp_approx = price_hist['Close'].iloc[-1] if price_hist is not None and not price_hist.empty else 0
                fund_result = run_fundamental_analysis(
                    self.ticker, cp_approx,
                    log_fn=lambda m: self.progress.emit(m))
            except ImportError:
                self.progress.emit("⚠️  fundamentals_engine.py not found.")
            except Exception as fe:
                self.progress.emit(f"⚠️  Fundamentals: {str(fe)[:60]}")
            result['fund_result'] = fund_result

            self.progress.emit("🔮  Computing predictions (30d / 90d / 1yr)...")
            pred, pred_err = None, None
            if hist_data:
                pred, pred_err = compute_prediction(
                    self.ticker, hist_data, self.months,
                    fund_result=result.get('fund_result'))
            result['pred']     = pred
            result['pred_err'] = pred_err

            macro_result = None
            if pred:
                try:
                    from macro_engine import run_macro_analysis
                    self.progress.emit("🌍  Fetching macro/world news...")
                    macro_result = run_macro_analysis(
                        self.ticker, pred, pred['daily_vol'],
                        force_refresh=self.force_refresh,
                        log_fn=lambda m: self.progress.emit(m))
                except ImportError:
                    self.progress.emit("⚠️  macro_engine.py not found.")
                except Exception as me:
                    self.progress.emit(f"⚠️  Macro: {str(me)[:60]}")
            result['macro_result'] = macro_result

            # ── New signal engines ────────────────────────────────
            cp = pred['current_price'] if pred else 0
            dv = pred['daily_vol']     if pred else 0.015

            # AI Ensemble (RSS + Claude + Gemini)
            ai_result = None
            try:
                from ai_sentiment_engine import run_ai_sentiment_analysis
                sector = (fund_result['fund_data']['sector']
                          if fund_result and fund_result.get('fund_data') else 'Technology')
                cname  = (fund_result['fund_data']['company_name']
                          if fund_result and fund_result.get('fund_data') else self.ticker)
                self.progress.emit("🤖  AI Ensemble: fetching RSS + scoring with Claude & Gemini...")
                ai_result = run_ai_sentiment_analysis(
                    self.ticker, cname, sector,
                    current_price=cp, daily_vol=dv,
                    force_refresh=self.force_refresh,
                    log_fn=lambda m: self.progress.emit(m))
            except ImportError:
                self.progress.emit("⚠️  ai_sentiment_engine.py not found.")
            except Exception as e:
                self.progress.emit(f"⚠️  AI Ensemble: {str(e)[:60]}")
            result['ai_result'] = ai_result

            # EDGAR
            edgar_result = None
            try:
                from edgar_engine import run_edgar_analysis
                cname3 = (fund_result['fund_data']['company_name']
                          if fund_result and fund_result.get('fund_data') else self.ticker)
                self.progress.emit("🏛️  SEC EDGAR: fetching 8-K and 10-Q filings...")
                edgar_result = run_edgar_analysis(
                    self.ticker, cname3,
                    force_refresh=self.force_refresh,
                    log_fn=lambda m: self.progress.emit(m))
            except ImportError:
                self.progress.emit("⚠️  edgar_engine.py not found.")
            except Exception as e:
                self.progress.emit(f"⚠️  EDGAR: {str(e)[:60]}")
            result['edgar_result'] = edgar_result

            # Google Trends
            trends_result = None
            try:
                from trends_engine import run_trends_analysis
                cname4 = (fund_result['fund_data']['company_name']
                          if fund_result and fund_result.get('fund_data') else self.ticker)
                self.progress.emit("📈  Google Trends: fetching search momentum...")
                trends_result = run_trends_analysis(
                    self.ticker, cname4,
                    force_refresh=self.force_refresh,
                    log_fn=lambda m: self.progress.emit(m))
            except ImportError:
                self.progress.emit("⚠️  trends_engine.py not found (pip install pytrends).")
            except Exception as e:
                self.progress.emit(f"⚠️  Trends: {str(e)[:60]}")
            result['trends_result'] = trends_result

            # Mega-composite
            if pred:
                try:
                    from signal_aggregator import compute_mega_composite
                    self.progress.emit("🧩  Computing mega-composite (all signals)...")
                    mega = compute_mega_composite(
                        pred, macro_result, ai_result,
                        None, edgar_result,
                        fund_result, trends_result,
                        cp, dv,
                        log_fn=lambda m: self.progress.emit(m))
                    result['mega_composite'] = mega
                except Exception as e:
                    self.progress.emit(f"⚠️  Mega-composite: {str(e)[:60]}")
                    result['mega_composite'] = None

            self.progress.emit("✅  Analysis complete.")
            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


# ═══════════════════════════════════════════════════════════════
#  STAT CARD
# ═══════════════════════════════════════════════════════════════

class StatCard(QFrame):
    def __init__(self, title, value="—", color=TEXT, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {BG3};
                border: 1px solid {BORDER};
                border-radius: 6px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(1)
        self.title_lbl = QLabel(title)
        self.title_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:15px;border:none;background:transparent;")
        self.value_lbl = QLabel(value)
        self.value_lbl.setStyleSheet(
            f"color:{color};font-size:15px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:8px;border:none;background:transparent;")
        lay.addWidget(self.title_lbl)
        lay.addWidget(self.value_lbl)
        lay.addWidget(self.sub_lbl)

    def update(self, value, color=None):
        self.value_lbl.setText(value)
        if color:
            self.value_lbl.setStyleSheet(
                f"color:{color};font-size:15px;font-weight:bold;"
                f"border:none;background:transparent;")

    def set_metric_subtitle(self, text, color=TEXT_DIM):
        self.sub_lbl.setText(text)
        self.sub_lbl.setStyleSheet(
            f"color:{color};font-size:8px;border:none;background:transparent;")


# ═══════════════════════════════════════════════════════════════
#  PREDICTION CARD
# ═══════════════════════════════════════════════════════════════

class PredCard(QFrame):
    def __init__(self, title, border_color=BORDER, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {BG2};
                border: 1px solid {border_color};
                border-radius: 7px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(3)

        hdr = QLabel(title)
        hdr.setStyleSheet(
            f"color:{BLUE};font-size:15px;font-weight:bold;"
            f"border:none;background:transparent;")
        lay.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background:{BORDER};max-height:1px;border:none;")
        lay.addWidget(sep)

        self.high_lbl = self._row("HIGH  (+1σ)", GREEN)
        self.avg_lbl  = self._row("AVG  (base)", WHITE)
        self.low_lbl  = self._row("LOW   (-1σ)", RED)
        self.out_lbl  = self._row("Outlook",     YELLOW)
        for w in (self.high_lbl, self.avg_lbl, self.low_lbl, self.out_lbl):
            lay.addWidget(w)

    def _row(self, label, color):
        w = QLabel(f"{label}:  —")
        w.setStyleSheet(
            f"color:{color};font-size:14px;border:none;background:transparent;")
        return w

    def set_values(self, proj_min, proj_avg, proj_max, outlook, cp):
        def fmt(v):
            pct = (v - cp) / cp * 100
            return f"${v:,.2f}  ({pct:+.1f}%)"
        self.high_lbl.setText(f"HIGH  (+1σ):  {fmt(proj_max)}")
        self.avg_lbl.setText (f"AVG  (base):  {fmt(proj_avg)}")
        self.low_lbl.setText (f"LOW   (-1σ):  {fmt(proj_min)}")
        self.out_lbl.setText (f"Outlook:      {outlook}")

    def clear(self):
        for lbl, txt in [(self.high_lbl, "HIGH  (+1σ)"),
                         (self.avg_lbl,  "AVG  (base)"),
                         (self.low_lbl,  "LOW   (-1σ)"),
                         (self.out_lbl,  "Outlook")]:
            lbl.setText(f"{txt}:  —")


# ═══════════════════════════════════════════════════════════════
#  NEWS DIALOG  — floating window for headlines
# ═══════════════════════════════════════════════════════════════

class NewsDialog(QDialog):
    def __init__(self, title, html, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumSize(560, 500)
        self.setStyleSheet(STYLE_MAIN)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        txt = QTextEdit()
        txt.setReadOnly(True)
        txt.setHtml(html)
        lay.addWidget(txt)

        close_btn = QPushButton("Close")
        close_btn.setMaximumWidth(90)
        close_btn.clicked.connect(self.close)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(close_btn)
        lay.addLayout(row)


# ═══════════════════════════════════════════════════════════════
#  SENTIMENT PANEL
#  Compact card: score badge + key metrics always visible.
#  "▶ View Headlines" button opens a floating NewsDialog.
# ═══════════════════════════════════════════════════════════════

class SentimentPanel(QFrame):
    def __init__(self, label, accent_color=BLUE, parent=None):
        super().__init__(parent)
        self.label      = label
        self.accent     = accent_color
        self._html      = ""
        self._dialog    = None

        self.setStyleSheet(f"""
            QFrame {{
                background-color: {BG2};
                border: 1px solid {BORDER};
                border-radius: 7px;
            }}
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(5)

        # Header
        hdr = QLabel(label)
        hdr.setStyleSheet(
            f"color:{accent_color};font-size:14px;font-weight:bold;"
            f"border:none;background:transparent;")
        outer.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background:{BORDER};max-height:1px;border:none;")
        outer.addWidget(sep)

        # Score + mood row
        self.score_lbl = QLabel("—")
        self.score_lbl.setStyleSheet(
            f"color:{TEXT};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.mood_lbl = QLabel("—")
        self.mood_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:14px;"
            f"border:none;background:transparent;")
        self.mood_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        score_row = QHBoxLayout()
        score_row.addWidget(self.score_lbl)
        score_row.addStretch()
        score_row.addWidget(self.mood_lbl)
        outer.addLayout(score_row)

        # Metrics row
        self.metrics_row = QHBoxLayout()
        self.metrics_row.setSpacing(14)
        outer.addLayout(self.metrics_row)
        self._metrics = {}

        # Bottom: count + view button
        bot = QHBoxLayout()
        self.count_lbl = QLabel("")
        self.count_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:15px;border:none;background:transparent;")
        self.view_btn = QPushButton("▶  View Headlines")
        self.view_btn.setFixedHeight(24)
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self._open_news)
        self.view_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG3};
                border: 1px solid {BORDER};
                border-radius: 3px;
                padding: 2px 8px;
                color: {accent_color};
                font-size: 10px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background: {accent_color};
                color: {BG};
            }}
            QPushButton:disabled {{ color: {BORDER}; }}
        """)
        bot.addWidget(self.count_lbl)
        bot.addStretch()
        bot.addWidget(self.view_btn)
        outer.addLayout(bot)

    def set_metric(self, key, value, color=TEXT):
        if key not in self._metrics:
            col = QVBoxLayout()
            col.setSpacing(1)
            k = QLabel(key)
            k.setStyleSheet(
                f"color:{TEXT_DIM};font-size:15px;border:none;background:transparent;")
            v = QLabel(value)
            v.setStyleSheet(
                f"color:{color};font-size:14px;font-weight:bold;"
                f"border:none;background:transparent;")
            col.addWidget(k)
            col.addWidget(v)
            self.metrics_row.addLayout(col)
            self._metrics[key] = v
        else:
            self._metrics[key].setText(value)
            self._metrics[key].setStyleSheet(
                f"color:{color};font-size:14px;font-weight:bold;"
                f"border:none;background:transparent;")

    def set_score(self, score, mood):
        col = GREEN if score > 0.05 else RED if score < -0.05 else YELLOW
        self.score_lbl.setText(f"{score:+.4f}")
        self.score_lbl.setStyleSheet(
            f"color:{col};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.mood_lbl.setText(mood)

    def set_news(self, html, count_text=""):
        self._html = html
        self.count_lbl.setText(count_text)
        self.view_btn.setEnabled(bool(html))

    def clear(self):
        self.score_lbl.setText("—")
        self.score_lbl.setStyleSheet(
            f"color:{TEXT};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.mood_lbl.setText("—")
        self.count_lbl.setText("")
        self.view_btn.setEnabled(False)
        self._html = ""
        for v in self._metrics.values():
            v.setText("—")

    def _open_news(self):
        if self._dialog and self._dialog.isVisible():
            self._dialog.raise_()
            return
        self._dialog = NewsDialog(self.label, self._html, parent=self)
        self._dialog.show()


# ═══════════════════════════════════════════════════════════════
#  FULLSCREEN CHART WINDOW
# ═══════════════════════════════════════════════════════════════

class FullscreenChart(QDialog):
    def __init__(self, plot_args, parent=None,
                 comp_pred=None, show_composite=True, show_linear=False):
        super().__init__(parent)
        self.setWindowTitle("📈  Price Chart — Fullscreen")
        self.setMinimumSize(1100, 680)
        self.setStyleSheet(STYLE_MAIN)
        self.showMaximized()

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)

        fig    = Figure(facecolor=BG2)
        canvas = FigureCanvas(fig)
        price_hist, pred, ticker, months = plot_args
        PriceChart._render(fig, price_hist, pred, ticker, months,
                           comp_pred, show_composite, show_linear)

        toolbar = NavigationToolbar(canvas, self)
        toolbar.setStyleSheet(f"""
            QToolBar, QWidget {{ background: {BG3}; border: none; color: {TEXT}; }}
            QToolButton {{
                background: {BG3}; border: 1px solid {BORDER};
                border-radius: 3px; padding: 3px; margin: 1px; color: {TEXT};
            }}
            QToolButton:hover {{ background: {BLUE}; color: {BG}; }}
        """)

        close_btn = QPushButton("✕  Close")
        close_btn.setMaximumWidth(100)
        close_btn.clicked.connect(self.close)

        top = QHBoxLayout()
        top.addWidget(toolbar)
        top.addStretch()
        top.addWidget(close_btn)
        lay.addLayout(top)
        lay.addWidget(canvas, stretch=1)


# ═══════════════════════════════════════════════════════════════
#  PRICE CHART CANVAS  (inline)
# ═══════════════════════════════════════════════════════════════

class PriceChart(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(facecolor=BG2)
        super().__init__(self.fig)
        self.setParent(parent)
        self._plot_args = None
        self._draw_empty()

    def _draw_empty(self):
        self.fig.clear()
        ax = self.fig.add_subplot(111, facecolor=BG2)
        ax.text(0.5, 0.5, "Run analysis to see chart",
                ha='center', va='center', color=TEXT_DIM,
                fontsize=13, transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        self.draw()

    def plot(self, price_hist, pred, ticker, months,
             comp_pred=None, show_composite=True, show_linear=False):
        self._plot_args = (price_hist, pred, ticker, months, comp_pred,
                           show_composite, show_linear)
        self._render(self.fig, price_hist, pred, ticker, months,
                     comp_pred, show_composite, show_linear)
        self.draw()

    def replot(self, show_composite, show_linear):
        """Re-render with updated toggle state, without re-fetching data."""
        if self._plot_args:
            ph, pr, tk, mo, cp, _, _ = self._plot_args
            self.plot(ph, pr, tk, mo, cp, show_composite, show_linear)

    @staticmethod
    def _render(fig, price_hist, pred, ticker, months,
                comp_pred=None, show_composite=True, show_linear=False):
        fig.clear()
        ax = fig.add_subplot(111, facecolor=BG2)
        fig.patch.set_facecolor(BG2)

        dates  = price_hist.index
        closes = price_hist['Close'].values
        highs  = price_hist['High'].values
        lows   = price_hist['Low'].values
        cp_val = pred['current_price']
        last_date = dates[-1]

        # ── Historical price ─────────────────────────────────────
        ax.fill_between(dates, lows, highs,
                        color=BLUE, alpha=0.10,
                        label=f"{months}mo High/Low band")
        ax.plot(dates, closes, color=BLUE, linewidth=1.6,
                label="Close", zorder=3)

        avg_price = np.mean(closes)
        ax.axhline(avg_price, color=YELLOW, linewidth=0.9,
                   linestyle='--', alpha=0.7,
                   label=f"Period avg  ${avg_price:.2f}")

        ax.axvline(last_date, color=TEXT_DIM, linewidth=0.7,
                   linestyle=':', alpha=0.5, label='Today')

        horizons = [
            ('30d',  30,  GREEN,  'solid',  '30d'),
            ('90d',  90,  ORANGE, 'dashed', '90d'),
            ('1yr',  252, PURPLE, 'dotted', '1yr'),
        ]

        # ── Composite forecast (default, bold) ───────────────────
        if show_composite and comp_pred:
            for key, days, color, ls, lbl in horizons:
                fc = comp_pred.get('forecasts', {}).get(key)
                if not fc:
                    continue
                end_dt = last_date + timedelta(days=int(days * 1.42))
                xp     = [last_date, end_dt]
                ax.plot(xp, [cp_val, fc['proj_avg']],
                        color=color, linewidth=2.8, linestyle=ls,
                        label=f"{lbl} composite", zorder=5)
                ax.fill_between(xp,
                                [cp_val, fc['proj_min']],
                                [cp_val, fc['proj_max']],
                                color=color, alpha=0.12)
                # Endpoint label
                pct = (fc['proj_avg'] - cp_val) / cp_val * 100
                ax.annotate(f"  {fc['proj_avg']:,.0f} ({pct:+.1f}%)",
                            xy=(end_dt, fc['proj_avg']),
                            color=color, fontsize=8, va='center')

        # ── Linear forecast (optional, thinner) ──────────────────
        if show_linear:
            for key, days, color, ls, lbl in horizons:
                fc = pred['forecasts'][key]
                end_dt = last_date + timedelta(days=int(days * 1.42))
                xp     = [last_date, end_dt]
                # Draw linear slightly offset if composite also shown
                lw     = 1.2 if show_composite else 2.4
                alpha  = 0.6 if show_composite else 1.0
                ax.plot(xp, [cp_val, fc['proj_avg']],
                        color=color, linewidth=lw, linestyle=ls,
                        alpha=alpha,
                        label=f"{lbl} linear", zorder=4)
                if not show_composite:
                    ax.fill_between(xp,
                                    [cp_val, fc['proj_min']],
                                    [cp_val, fc['proj_max']],
                                    color=color, alpha=0.07)
                    pct = (fc['proj_avg'] - cp_val) / cp_val * 100
                    ax.annotate(f"  {fc['proj_avg']:,.0f} ({pct:+.1f}%)",
                                xy=(end_dt, fc['proj_avg']),
                                color=color, fontsize=8, va='center',
                                alpha=alpha)

        # If neither selected, fall back to linear so chart isn't empty
        if not show_composite and not show_linear:
            for key, days, color, ls, lbl in horizons:
                fc = pred['forecasts'][key]
                end_dt = last_date + timedelta(days=int(days * 1.42))
                xp = [last_date, end_dt]
                ax.plot(xp, [cp_val, fc['proj_avg']],
                        color=color, linewidth=2.4, linestyle=ls,
                        label=f"{lbl} linear", zorder=4)
                ax.fill_between(xp,
                                [cp_val, fc['proj_min']],
                                [cp_val, fc['proj_max']],
                                color=color, alpha=0.07)

        # ── Styling ───────────────────────────────────────────────
        mode_lbl = ("Mega-Composite" if show_composite and not show_linear
                    else "Linear" if show_linear and not show_composite
                    else "Mega-Composite + Linear" if show_composite and show_linear
                    else "Linear")
        ax.set_title(
            f"{ticker}  —  {months}-Month History  |  {mode_lbl} Forecast",
            color=TEXT, fontsize=11, pad=10)
        ax.set_xlabel("Date", color=TEXT_DIM, fontsize=9)
        ax.set_ylabel("Price (USD)", color=TEXT_DIM, fontsize=9)
        ax.tick_params(colors=TEXT_DIM, labelsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.xaxis.set_major_locator(
            mdates.MonthLocator(interval=max(1, months // 6)))
        fig.autofmt_xdate(rotation=30)
        for sp in ax.spines.values():
            sp.set_color(BORDER)
        ax.yaxis.set_major_formatter(
            matplotlib.ticker.FormatStrFormatter('$%.0f'))
        ax.legend(loc='upper left', fontsize=8,
                  facecolor=BG3, edgecolor=BORDER,
                  labelcolor=TEXT, framealpha=0.9)
        fig.tight_layout()


# ═══════════════════════════════════════════════════════════════
#  CHART PANEL  (wraps canvas + toolbar + toggle buttons)
# ═══════════════════════════════════════════════════════════════

class ChartPanel(QGroupBox):
    def __init__(self, parent=None):
        super().__init__(
            "PRICE CHART  —  scroll=zoom · drag=pan · double-click=fullscreen",
            parent)
        self._plot_args  = None   # (price_hist, pred, ticker, months, comp_pred)
        self._show_comp  = True
        self._show_lin   = False

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(4)

        # ── Toggle row ────────────────────────────────────────────
        tog_row = QHBoxLayout()
        tog_row.setSpacing(6)

        tog_lbl = QLabel("Forecast:")
        tog_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:13px;")
        tog_row.addWidget(tog_lbl)

        def _make_tog(label, color, checked):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setChecked(checked)
            btn.setFixedHeight(26)
            btn.setStyleSheet(f"""
                QPushButton {{
                    background:{BG3}; border:1px solid {BORDER};
                    border-radius:4px; padding:2px 12px;
                    color:{TEXT_DIM}; font-size:13px; font-weight:bold;
                }}
                QPushButton:checked {{
                    background:{color}22; border:1px solid {color};
                    color:{color};
                }}
                QPushButton:hover {{ border-color:{color}; color:{color}; }}
            """)
            return btn

        self.btn_composite = _make_tog("● Mega-Composite", ORANGE, True)
        self.btn_linear    = _make_tog("● Linear",         BLUE,   False)

        self.btn_composite.clicked.connect(self._on_toggle)
        self.btn_linear.clicked.connect(self._on_toggle)

        tog_row.addWidget(self.btn_composite)
        tog_row.addWidget(self.btn_linear)
        tog_row.addStretch()

        self.chart   = PriceChart()
        self.toolbar = NavigationToolbar(self.chart, self)
        self.toolbar.setStyleSheet(f"""
            QToolBar, QWidget {{ background: {BG3}; border: none; }}
            QToolButton {{
                background: {BG3}; border: 1px solid {BORDER};
                border-radius: 3px; padding: 3px; margin: 1px; color: {TEXT};
            }}
            QToolButton:hover {{ background: {BLUE}; color: {BG}; }}
        """)

        fs_btn = QPushButton("⛶  Fullscreen")
        fs_btn.setFixedHeight(28)
        fs_btn.clicked.connect(self._open_fullscreen)
        fs_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG3}; border: 1px solid {BORDER};
                border-radius: 4px; padding: 3px 10px;
                color: {ORANGE}; font-size:13px; font-weight: bold;
            }}
            QPushButton:hover {{ background: {ORANGE}; color: {BG}; }}
        """)

        tbar_row = QHBoxLayout()
        tbar_row.setSpacing(4)
        tbar_row.addLayout(tog_row)
        tbar_row.addWidget(self.toolbar)
        tbar_row.addStretch()
        tbar_row.addWidget(fs_btn)

        outer.addLayout(tbar_row)
        outer.addWidget(self.chart, stretch=1)

        self.chart.mouseDoubleClickEvent = lambda e: self._open_fullscreen()

    def _on_toggle(self):
        self._show_comp = self.btn_composite.isChecked()
        self._show_lin  = self.btn_linear.isChecked()
        if self._plot_args:
            self.chart.replot(self._show_comp, self._show_lin)

    def plot(self, price_hist, pred, ticker, months, comp_pred=None):
        self._plot_args = (price_hist, pred, ticker, months, comp_pred)
        self.chart.plot(price_hist, pred, ticker, months,
                        comp_pred, self._show_comp, self._show_lin)

    def clear(self):
        self._plot_args = None
        self.chart._draw_empty()

    def _open_fullscreen(self):
        if self._plot_args:
            ph, pr, tk, mo, cp = self._plot_args
            args = (ph, pr, tk, mo)
            dlg  = FullscreenChart(args, parent=self,
                                   comp_pred=cp,
                                   show_composite=self._show_comp,
                                   show_linear=self._show_lin)
            dlg.exec()


# ═══════════════════════════════════════════════════════════════
#  FUNDAMENTALS PANEL
#  Compact card: valuation · EPS · revenue · margins · analysts
#  "▶ View Details" opens a floating dialog with EPS history table
# ═══════════════════════════════════════════════════════════════

class FundamentalsPanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._html   = ""
        self._dialog = None
        self.setStyleSheet(f"""
            QFrame {{
                background-color: {BG2};
                border: 1px solid {PURPLE};
                border-radius: 7px;
            }}
        """)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 8, 10, 8)
        outer.setSpacing(5)

        hdr = QLabel("FUNDAMENTALS  (P/E · EPS · Revenue · Margins · Analysts)")
        hdr.setStyleSheet(
            f"color:{PURPLE};font-size:14px;font-weight:bold;"
            f"border:none;background:transparent;")
        outer.addWidget(hdr)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background:{BORDER};max-height:1px;border:none;")
        outer.addWidget(sep)

        # Score + label row
        self.score_lbl = QLabel("—")
        self.score_lbl.setStyleSheet(
            f"color:{TEXT};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.val_lbl = QLabel("—")
        self.val_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:14px;"
            f"border:none;background:transparent;")
        self.val_lbl.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        score_row = QHBoxLayout()
        score_row.addWidget(self.score_lbl)
        score_row.addStretch()
        score_row.addWidget(self.val_lbl)
        outer.addLayout(score_row)

        # Metrics grid: two rows of 4
        self.metrics_row1 = QHBoxLayout()
        self.metrics_row1.setSpacing(12)
        self.metrics_row2 = QHBoxLayout()
        self.metrics_row2.setSpacing(12)
        outer.addLayout(self.metrics_row1)
        outer.addLayout(self.metrics_row2)
        self._metrics = {}

        # Bottom row
        bot = QHBoxLayout()
        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet(
            f"color:{TEXT_DIM};font-size:15px;border:none;background:transparent;")
        self.view_btn = QPushButton("▶  View Details")
        self.view_btn.setFixedHeight(24)
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self._open_dialog)
        self.view_btn.setStyleSheet(f"""
            QPushButton {{
                background: {BG3}; border: 1px solid {BORDER};
                border-radius: 3px; padding: 2px 8px;
                color: {PURPLE}; font-size: 10px; font-weight: bold;
            }}
            QPushButton:hover {{ background: {PURPLE}; color: {BG}; }}
            QPushButton:disabled {{ color: {BORDER}; }}
        """)
        bot.addWidget(self.sub_lbl)
        bot.addStretch()
        bot.addWidget(self.view_btn)
        outer.addLayout(bot)

    def _add_metric(self, key, value, color, row=1):
        layout = self.metrics_row1 if row == 1 else self.metrics_row2
        if key not in self._metrics:
            col = QVBoxLayout()
            col.setSpacing(1)
            k = QLabel(key)
            k.setStyleSheet(
                f"color:{TEXT_DIM};font-size:15px;border:none;background:transparent;")
            v = QLabel(str(value))
            v.setStyleSheet(
                f"color:{color};font-size:14px;font-weight:bold;"
                f"border:none;background:transparent;")
            col.addWidget(k)
            col.addWidget(v)
            layout.addLayout(col)
            self._metrics[key] = v
        else:
            self._metrics[key].setText(str(value))
            self._metrics[key].setStyleSheet(
                f"color:{color};font-size:14px;font-weight:bold;"
                f"border:none;background:transparent;")

    def populate(self, fund_result, current_price=0):
        if not fund_result or fund_result.get('error'):
            self.sub_lbl.setText(
                fund_result.get('error','No data')[:70] if fund_result else "No data")
            return

        fd = fund_result['fund_data']
        fs = fund_result['fund_score']
        fa = fund_result['adjustments']

        # Score badge
        s = fs['total_score']
        col = GREEN if s > 0.15 else RED if s < -0.15 else YELLOW
        self.score_lbl.setText(f"{s:+.3f}")
        self.score_lbl.setStyleSheet(
            f"color:{col};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.val_lbl.setText(fs['valuation_label'])

        # Row 1 metrics: P/E, Fwd P/E, EPS fwd, Rev growth
        pe  = fd.get('pe_ratio')
        fpe = fd.get('forward_pe')
        epf = fd.get('eps_forward')
        rg  = fd.get('revenue_growth_yoy')
        if pe:  self._add_metric("P/E", f"{pe:.1f}x",
                                  GREEN if pe < 20 else RED if pe > 35 else YELLOW, row=1)
        if fpe: self._add_metric("Fwd P/E", f"{fpe:.1f}x",
                                  GREEN if fpe < 18 else RED if fpe > 30 else YELLOW, row=1)
        if epf: self._add_metric("EPS Fwd", f"${epf:.2f}",
                                  GREEN if epf > 0 else RED, row=1)
        if rg is not None:
            self._add_metric("Rev Gth", f"{rg*100:+.1f}%",
                             GREEN if rg > 0.08 else RED if rg < 0 else YELLOW, row=1)

        # Row 2 metrics: Op margin, Net margin, Analyst target, Rating
        opm = fd.get('operating_margin')
        npm = fd.get('net_margin')
        tgt = fd.get('analyst_target_mean')
        rat = (fd.get('analyst_rating') or '').replace('_',' ').title()
        cp  = current_price

        if opm: self._add_metric("Op Margin", f"{opm*100:.1f}%",
                                  GREEN if opm > 0.15 else RED if opm < 0.05 else YELLOW, row=2)
        if npm: self._add_metric("Net Margin", f"{npm*100:.1f}%",
                                  GREEN if npm > 0.10 else RED if npm < 0 else YELLOW, row=2)
        if tgt and cp:
            upside = (tgt - cp) / cp * 100
            self._add_metric("Target", f"${tgt:.0f} ({upside:+.0f}%)",
                             GREEN if upside > 5 else RED if upside < -5 else YELLOW, row=2)
        if rat: self._add_metric("Rating", rat,
                                  GREEN if 'Buy' in rat else RED if 'Sell' in rat else YELLOW,
                                  row=2)

        # Fund adj badges in sub_lbl
        adj_parts = []
        for h, lbl in [('30d','30d'), ('90d','90d'), ('1yr','1yr')]:
            adj = fa.get(h, 0.0)
            adj_parts.append(f"{lbl}:{adj*100:+.3f}%/d")
        self.sub_lbl.setText("Fund adj: " + "  ".join(adj_parts))

        # Build detail HTML
        self._html = self._build_html(fd, fs, fa)
        self.view_btn.setEnabled(True)

    def _build_html(self, fd, fs, fa):
        lines = []

        def row(label, value, color=TEXT):
            return (f"<tr><td style='color:{TEXT_DIM};padding:2px 8px 2px 0;"
                    f"font-size:14px;'>{label}</td>"
                    f"<td style='color:{color};font-size:14px;"
                    f"font-weight:bold;'>{value}</td></tr>")

        lines.append(
            f"<div style='margin-bottom:10px;'>"
            f"<b style='color:{PURPLE};font-size:15px;'>"
            f"{fd.get('company_name','?')}  ({fd.get('ticker','')})</b><br>"
            f"<span style='color:{TEXT_DIM};font-size:14px;'>"
            f"{fd.get('sector','?')} — {fd.get('industry','?')}</span><br>"
            f"<b style='color:{GREEN if fs['total_score']>0.15 else RED if fs['total_score']<-0.15 else YELLOW}'>"
            f"Fundamental Score: {fs['total_score']:+.3f}</b>"
            f" &nbsp;|&nbsp; {fs['valuation_label']}"
            f" &nbsp;|&nbsp; {fs['data_quality']*100:.0f}% data coverage"
            f"</div><hr style='border-color:{BORDER};'>"
        )

        lines.append("<table style='width:100%;border-collapse:collapse;'>")
        pe=fd.get('pe_ratio'); fpe=fd.get('forward_pe')
        peg=fd.get('peg_ratio'); ptb=fd.get('price_to_book')
        eps_t=fd.get('eps_ttm'); eps_f=fd.get('eps_forward')
        rev=fd.get('revenue_ttm'); rg=fd.get('revenue_growth_yoy')
        gm=fd.get('gross_margin'); opm=fd.get('operating_margin'); npm=fd.get('net_margin')
        de=fd.get('debt_to_equity'); cr=fd.get('current_ratio')

        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>VALUATION</td></tr>")
        if pe:  lines.append(row("Trailing P/E",  f"{pe:.1f}x",  GREEN if pe<20 else RED if pe>35 else YELLOW))
        if fpe: lines.append(row("Forward P/E",   f"{fpe:.1f}x", GREEN if fpe<18 else RED if fpe>30 else YELLOW))
        if peg: lines.append(row("PEG Ratio",     f"{peg:.2f}",  GREEN if peg<1 else RED if peg>2 else YELLOW))
        if ptb: lines.append(row("Price/Book",    f"{ptb:.2f}x"))

        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>EARNINGS</td></tr>")
        if eps_t: lines.append(row("EPS (TTM)",    f"${eps_t:.2f}", GREEN if eps_t>0 else RED))
        if eps_f: lines.append(row("EPS (Forward)",f"${eps_f:.2f}", GREEN if eps_f>0 else RED))

        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>REVENUE</td></tr>")
        if rev: lines.append(row("Revenue (TTM)", f"${rev/1e9:.2f}B"))
        if rg is not None: lines.append(row("Revenue Growth YoY", f"{rg*100:+.1f}%",
                                            GREEN if rg>0.08 else RED if rg<0 else YELLOW))

        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>PROFITABILITY</td></tr>")
        if gm:  lines.append(row("Gross Margin",    f"{gm*100:.1f}%",  GREEN if gm>0.40 else YELLOW))
        if opm: lines.append(row("Operating Margin",f"{opm*100:.1f}%", GREEN if opm>0.15 else RED if opm<0 else YELLOW))
        if npm: lines.append(row("Net Margin",       f"{npm*100:.1f}%", GREEN if npm>0.10 else RED if npm<0 else YELLOW))

        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>BALANCE SHEET</td></tr>")
        if de: lines.append(row("Debt/Equity", f"{de:.2f}", GREEN if de<0.5 else RED if de>2 else YELLOW))
        if cr: lines.append(row("Current Ratio",f"{cr:.2f}", GREEN if cr>2 else RED if cr<1 else YELLOW))

        # Analyst targets
        tgt=fd.get('analyst_target_mean'); tgtl=fd.get('analyst_target_low')
        tgth=fd.get('analyst_target_high'); rat=fd.get('analyst_rating','').replace('_',' ').title()
        n=fd.get('analyst_count',0)
        cp_info = current_price
        lines.append(f"<tr><td colspan='2' style='color:{BLUE};font-size:15px;"
                     f"font-weight:bold;padding-top:8px;'>ANALYST CONSENSUS  ({n} analysts)</td></tr>")
        if rat:  lines.append(row("Rating", rat, GREEN if 'Buy' in rat else RED if 'Sell' in rat else YELLOW))
        if tgt and cp_info:
            up = (tgt-cp_info)/cp_info*100
            lines.append(row("Mean Target", f"${tgt:.0f}  ({up:+.1f}% upside)",
                             GREEN if up>5 else RED if up<-5 else YELLOW))
        if tgtl: lines.append(row("Low Target",  f"${tgtl:.0f}"))
        if tgth: lines.append(row("High Target", f"${tgth:.0f}"))
        lines.append("</table>")

        # EPS history table
        eps_hist = fd.get('quarterly_eps', [])
        if eps_hist:
            lines.append(f"<br><b style='color:{BLUE};font-size:15px;'>EPS BEAT/MISS HISTORY</b>")
            lines.append(f"<table style='width:100%;border-collapse:collapse;margin-top:4px;'>")
            lines.append(f"<tr style='color:{TEXT_DIM};font-size:15px;'>"
                         f"<th align='left'>Period</th><th>Actual</th>"
                         f"<th>Estimate</th><th>Surprise</th><th>Result</th></tr>")
            for q in eps_hist:
                bc = GREEN if q['surprise']>0 else RED
                icon = "✅" if q['surprise']>0 else "❌"
                lines.append(
                    f"<tr style='font-size:14px;'>"
                    f"<td style='color:{TEXT_DIM};'>{q['period']}</td>"
                    f"<td style='color:{bc};text-align:center;'>${q['actual']:.2f}</td>"
                    f"<td style='color:{TEXT};text-align:center;'>${q['estimate']:.2f}</td>"
                    f"<td style='color:{bc};text-align:center;'>{q['surprise_pct']:+.1f}%</td>"
                    f"<td style='text-align:center;'>{icon}</td></tr>")
            lines.append("</table>")

        # Fundamental signals
        lines.append(f"<br><b style='color:{BLUE};font-size:15px;'>SIGNAL BREAKDOWN</b>")
        for sig in fs.get('signals', []):
            lines.append(f"<div style='color:{TEXT};font-size:14px;margin:3px 0;'>▸ {sig}</div>")

        # Adjustments
        lines.append(f"<br><b style='color:{BLUE};font-size:15px;'>PREDICTION ADJUSTMENTS</b>")
        lines.append(f"<div style='color:{TEXT_DIM};font-size:15px;'>"
                     f"Daily drift added to sentiment signal per horizon:</div>")
        for h, lbl in [('30d','30-Day (15% weight)'),
                       ('90d','90-Day (30% weight)'),
                       ('1yr','1-Year (45% weight)')]:
            adj = fa.get(h, 0.0)
            ann = adj*252*100
            col = GREEN if adj>0 else RED if adj<0 else TEXT_DIM
            lines.append(
                f"<div style='color:{col};font-size:14px;'>"
                f"▸ {lbl}: {adj*100:+.4f}%/day "
                f"≈ {ann:+.1f}% annualised</div>")

        return "".join(lines)

    def clear(self):
        self.score_lbl.setText("—")
        self.score_lbl.setStyleSheet(
            f"color:{TEXT};font-size:22px;font-weight:bold;"
            f"border:none;background:transparent;")
        self.val_lbl.setText("—")
        self.sub_lbl.setText("")
        self.view_btn.setEnabled(False)
        self._html = ""
        for v in self._metrics.values():
            v.setText("—")

    def _open_dialog(self):
        if self._dialog and self._dialog.isVisible():
            self._dialog.raise_()
            return
        self._dialog = NewsDialog(
            "Fundamental Analysis Details", self._html, parent=self)
        self._dialog.setMinimumSize(600, 620)
        self._dialog.show()


# ═══════════════════════════════════════════════════════════════
#  SIGNAL PANEL  — generic compact card for AI/Reddit/EDGAR/Trends
# ═══════════════════════════════════════════════════════════════

class SignalPanel(QFrame):
    def __init__(self, title, accent_color, parent=None):
        super().__init__(parent)
        self._html   = ""
        self._dialog = None
        self._accent = accent_color
        self.setStyleSheet(f"QFrame{{background-color:{BG2};"
                           f"border:1px solid {accent_color};border-radius:7px;}}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10,7,10,7)
        outer.setSpacing(4)
        hdr = QLabel(title)
        hdr.setStyleSheet(f"color:{accent_color};font-size:14px;font-weight:bold;"
                          f"border:none;background:transparent;")
        outer.addWidget(hdr)
        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background:{BORDER};max-height:1px;border:none;")
        outer.addWidget(sep)
        sr = QHBoxLayout()
        self.score_lbl = QLabel("—")
        self.score_lbl.setStyleSheet(f"color:{TEXT};font-size:22px;font-weight:bold;"
                                     f"border:none;background:transparent;")
        self.mood_lbl = QLabel("")
        self.mood_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:14px;"
                                    f"border:none;background:transparent;")
        self.mood_lbl.setAlignment(Qt.AlignmentFlag.AlignRight|Qt.AlignmentFlag.AlignVCenter)
        sr.addWidget(self.score_lbl); sr.addStretch(); sr.addWidget(self.mood_lbl)
        outer.addLayout(sr)
        self._metrics_layout = QHBoxLayout(); self._metrics_layout.setSpacing(12)
        self._metric_labels  = {}
        outer.addLayout(self._metrics_layout)
        bot = QHBoxLayout()
        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                   f"border:none;background:transparent;")
        self.view_btn = QPushButton("▶  View Details")
        self.view_btn.setFixedHeight(22)
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self._open_dialog)
        self.view_btn.setStyleSheet(
            f"QPushButton{{background:{BG3};border:1px solid {BORDER};"
            f"border-radius:3px;padding:1px 7px;color:{accent_color};"
            f"font-size:14px;font-weight:bold;}}"
            f"QPushButton:hover{{background:{accent_color};color:{BG};}}"
            f"QPushButton:disabled{{color:{BORDER};}}")
        bot.addWidget(self.sub_lbl); bot.addStretch(); bot.addWidget(self.view_btn)
        outer.addLayout(bot)

    def set_score(self, score, mood=""):
        col = GREEN if score > 0.1 else RED if score < -0.1 else YELLOW
        self.score_lbl.setText(f"{score:+.4f}")
        self.score_lbl.setStyleSheet(f"color:{col};font-size:22px;font-weight:bold;"
                                     f"border:none;background:transparent;")
        self.mood_lbl.setText(mood)

    def set_metric(self, key, value, color=TEXT):
        if key not in self._metric_labels:
            col = QVBoxLayout(); col.setSpacing(1)
            k = QLabel(key)
            k.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                            f"border:none;background:transparent;")
            v = QLabel(str(value))
            v.setStyleSheet(f"color:{color};font-size:14px;font-weight:bold;"
                            f"border:none;background:transparent;")
            col.addWidget(k); col.addWidget(v)
            self._metrics_layout.addLayout(col)
            self._metric_labels[key] = v
        else:
            self._metric_labels[key].setText(str(value))
            self._metric_labels[key].setStyleSheet(
                f"color:{color};font-size:14px;font-weight:bold;"
                f"border:none;background:transparent;")

    def set_html(self, html, sub_text=""):
        self._html = html
        self.sub_lbl.setText(sub_text)
        self.view_btn.setEnabled(bool(html))

    def clear(self):
        self.score_lbl.setText("—")
        self.score_lbl.setStyleSheet(f"color:{TEXT};font-size:22px;font-weight:bold;"
                                     f"border:none;background:transparent;")
        self.mood_lbl.setText(""); self.sub_lbl.setText("")
        self.view_btn.setEnabled(False); self._html = ""
        for v in self._metric_labels.values():
            v.setText("—")

    def _open_dialog(self):
        if self._dialog and self._dialog.isVisible():
            self._dialog.raise_(); return
        title = self.findChild(QLabel).text()
        self._dialog = NewsDialog(title, self._html, parent=self)
        self._dialog.setMinimumSize(620, 560)
        self._dialog.show()


# ═══════════════════════════════════════════════════════════════
#  MEGA-COMPOSITE PANEL
# ═══════════════════════════════════════════════════════════════

CYAN = "#00bcd4"

class MegaCompositePanel(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._html   = ""
        self._dialog = None
        self.setStyleSheet(f"QFrame{{background-color:{BG2};"
                           f"border:2px solid {CYAN};border-radius:7px;}}")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10,7,10,7); outer.setSpacing(4)

        hdr_row = QHBoxLayout()
        hdr = QLabel("🧩  MEGA-COMPOSITE  (All Signals Blended)")
        hdr.setStyleSheet(f"color:{CYAN};font-size:15px;font-weight:bold;"
                          f"border:none;background:transparent;")
        self.cov_lbl = QLabel("")
        self.cov_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                   f"border:none;background:transparent;")
        hdr_row.addWidget(hdr); hdr_row.addStretch(); hdr_row.addWidget(self.cov_lbl)
        outer.addLayout(hdr_row)

        sep = QFrame(); sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background:{BORDER};max-height:1px;border:none;")
        outer.addWidget(sep)

        # Three horizon mini-cards
        hr = QHBoxLayout(); hr.setSpacing(8)
        self._h_cards = {}
        for h_key, h_label in [('30d','30-DAY'),('90d','90-DAY'),('1yr','1-YEAR')]:
            card = self._make_horizon_card(h_key, h_label)
            self._h_cards[h_key] = card
            hr.addLayout(card['layout'])
        outer.addLayout(hr)

        self.signal_bar_lbl = QLabel("")
        self.signal_bar_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                          f"border:none;background:transparent;")
        self.signal_bar_lbl.setWordWrap(True)
        outer.addWidget(self.signal_bar_lbl)

        bot = QHBoxLayout()
        self.sub_lbl = QLabel("")
        self.sub_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                   f"border:none;background:transparent;")
        self.view_btn = QPushButton("▶  Signal Breakdown")
        self.view_btn.setFixedHeight(22); self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self._open_dialog)
        self.view_btn.setStyleSheet(
            f"QPushButton{{background:{BG3};border:1px solid {CYAN};"
            f"border-radius:3px;padding:1px 7px;color:{CYAN};"
            f"font-size:14px;font-weight:bold;}}"
            f"QPushButton:hover{{background:{CYAN};color:{BG};}}"
            f"QPushButton:disabled{{color:{BORDER};}}")
        bot.addWidget(self.sub_lbl); bot.addStretch(); bot.addWidget(self.view_btn)
        outer.addLayout(bot)

    def _make_horizon_card(self, h_key, h_label):
        col = QVBoxLayout(); col.setSpacing(2)
        title = QLabel(h_label)
        title.setStyleSheet(f"color:{CYAN};font-size:15px;font-weight:bold;"
                            f"border:none;background:transparent;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        avg_lbl = QLabel("—")
        avg_lbl.setStyleSheet(f"color:{TEXT};font-size:15px;font-weight:bold;"
                              f"border:none;background:transparent;")
        avg_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        range_lbl = QLabel("—")
        range_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                f"border:none;background:transparent;")
        range_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outlook_lbl = QLabel("")
        outlook_lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;"
                                  f"border:none;background:transparent;")
        outlook_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for w in (title, avg_lbl, range_lbl, outlook_lbl):
            col.addWidget(w)
        return {'layout': col, 'avg': avg_lbl, 'range': range_lbl, 'outlook': outlook_lbl}

    def populate(self, mega, current_price):
        if not mega:
            self.sub_lbl.setText("Insufficient signals for mega-composite.")
            return
        hc     = mega.get('horizon_composites', {})
        scores = mega.get('scores', {})
        avail  = mega.get('scores_available', [])
        cov    = mega.get('coverage', 0)
        self.cov_lbl.setText(f"{len(avail)}/7 signals  ({cov*100:.0f}%)")
        for h_key, card in self._h_cards.items():
            fc = hc.get(h_key)
            if not fc: continue
            pct_avg = (fc['proj_avg'] - current_price) / current_price * 100
            pct_min = (fc['proj_min'] - current_price) / current_price * 100
            pct_max = (fc['proj_max'] - current_price) / current_price * 100
            col = GREEN if pct_avg > 2 else RED if pct_avg < -2 else YELLOW
            card['avg'].setText(f"${fc['proj_avg']:,.0f}")
            card['avg'].setStyleSheet(f"color:{col};font-size:15px;font-weight:bold;"
                                      f"border:none;background:transparent;")
            card['range'].setText(f"{pct_min:+.1f}% / {pct_max:+.1f}%")
            card['outlook'].setText(fc['outlook'].split()[0])
        LABELS = {'ai_ensemble':'AI','reddit':'Reddit','trends':'Trends',
                  'macro':'Macro','linear':'AV','edgar':'EDGAR','fundamentals':'Fund.'}
        bar_parts = [f"{LABELS[k]}:{v:+.2f}" for k,v in scores.items()
                     if v is not None and k in LABELS]
        self.signal_bar_lbl.setText("  ".join(bar_parts))
        self._html = self._build_html(mega, current_price)
        self.view_btn.setEnabled(True)
        self.sub_lbl.setText(f"Active: {', '.join(avail)}")

    def _build_html(self, mega, current_price):
        lines = []
        scores = mega.get('scores', {})
        hc     = mega.get('horizon_composites', {})
        avail  = mega.get('scores_available', [])
        cov    = mega.get('coverage', 0)
        lines.append(
            f"<b style='color:{CYAN};font-size:15px;'>Mega-Composite Breakdown</b>"
            f"<br><span style='color:{TEXT_DIM};font-size:14px;'>"
            f"{len(avail)}/7 engines active ({cov*100:.0f}% coverage): "
            f"{', '.join(avail)}</span>"
            f"<hr style='border-color:{BORDER};'>")
        LABELS = [
            ('ai_ensemble','AI Ensemble (RSS+Claude+Gemini)','30d ★'),
            ('edgar',      'SEC EDGAR Filings',              '90d–1yr ★★'),
            ('reddit',     'Reddit Sentiment',               '30d'),
            ('macro',      'Macro World News',               '30d–90d'),
            ('fundamentals','Fundamentals',                  '1yr'),
            ('trends',     'Google Trends',                  '30d'),
            ('linear',     'Linear Regression (AV)',         '30d'),
        ]
        lines.append("<table style='width:100%;border-collapse:collapse;'>")
        lines.append(f"<tr style='color:{TEXT_DIM};font-size:15px;'>"
                     f"<th align='left'>Engine</th><th>Score</th>"
                     f"<th>Horizon</th><th>Signal bar</th></tr>")
        for key, label, horizon in LABELS:
            s = scores.get(key)
            if s is None:
                lines.append(
                    f"<tr><td style='color:{TEXT_DIM};font-size:14px;'>{label}</td>"
                    f"<td colspan='3' style='color:{BORDER};font-size:14px;'>N/A — not available</td></tr>")
            else:
                col  = GREEN if s > 0.1 else RED if s < -0.1 else YELLOW
                bar  = '█' * max(1, int(abs(s) * 12))
                sign = '+' if s >= 0 else ''
                lines.append(
                    f"<tr>"
                    f"<td style='color:{TEXT};font-size:14px;padding:3px 6px 3px 0;'>{label}</td>"
                    f"<td style='color:{col};font-weight:bold;font-size:14px;"
                    f"text-align:center;'>{sign}{s:.3f}</td>"
                    f"<td style='color:{TEXT_DIM};font-size:15px;text-align:center;'>{horizon}</td>"
                    f"<td style='color:{col};font-size:14px;'>{sign}{bar}</td></tr>")
        lines.append("</table><hr style='border-color:{BORDER};margin:8px 0;'>")
        lines.append(f"<b style='color:{CYAN};font-size:15px;'>Horizon Predictions</b>")
        for h_key, h_label in [('30d','30-Day'),('90d','90-Day'),('1yr','1-Year')]:
            fc  = hc.get(h_key, {})
            nw  = fc.get('norm_weights', {})
            avg = fc.get('proj_avg', current_price)
            pct = (avg - current_price) / current_price * 100
            col = GREEN if pct > 2 else RED if pct < -2 else YELLOW
            weight_str = "  ".join(
                f"{k}:{v*100:.0f}%"
                for k,v in sorted(nw.items(), key=lambda x:-x[1]) if v > 0.01)
            lines.append(
                f"<div style='margin:5px 0;'>"
                f"<b style='color:{col};'>{h_label}</b> → "
                f"${avg:,.0f} ({pct:+.1f}%)  "
                f"<span style='color:{TEXT_DIM};font-size:15px;'>"
                f"score:{fc.get('composite_score',0):+.3f}</span><br>"
                f"<span style='color:{TEXT_DIM};font-size:15px;'>"
                f"Weights: {weight_str}</span></div>")
        return "".join(lines)

    def clear(self):
        for card in self._h_cards.values():
            card['avg'].setText("—")
            card['avg'].setStyleSheet(f"color:{TEXT};font-size:15px;font-weight:bold;"
                                      f"border:none;background:transparent;")
            card['range'].setText("—"); card['outlook'].setText("")
        self.signal_bar_lbl.setText(""); self.sub_lbl.setText("")
        self.cov_lbl.setText(""); self.view_btn.setEnabled(False); self._html = ""

    def _open_dialog(self):
        if self._dialog and self._dialog.isVisible():
            self._dialog.raise_(); return
        self._dialog = NewsDialog("Mega-Composite Breakdown", self._html, parent=self)
        self._dialog.setMinimumSize(640, 580); self._dialog.show()


# ═══════════════════════════════════════════════════════════════
#  MAIN WINDOW
# ═══════════════════════════════════════════════════════════════

class SentimentApp(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("📈  Stock Sentiment & Prediction Dashboard")
        self.setMinimumSize(1300, 820)
        self.setStyleSheet(STYLE_MAIN)
        self.worker       = None
        self._last_result = None
        self._ticker      = ""
        self._months      = 6
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 6)
        root.setSpacing(8)

        root.addLayout(self._build_input_bar())
        root.addLayout(self._build_stats_row())
        root.addLayout(self._build_pred_rows())

        # ── Main split: sentiment column LEFT | chart RIGHT ───────
        main_split = QSplitter(Qt.Orientation.Horizontal)
        main_split.setHandleWidth(5)

        left = QWidget()
        left_lay = QVBoxLayout(left)
        left_lay.setContentsMargins(0, 0, 0, 0)
        left_lay.setSpacing(6)

        self.hist_panel  = SentimentPanel(
            "HISTORICAL SENTIMENT  (Alpha Vantage)", BLUE)
        self.live_panel  = SentimentPanel(
            "LIVE SENTIMENT  (yFinance + VADER)", GREEN)
        self.macro_panel = SentimentPanel(
            "MACRO WORLD NEWS  (30-Day, Recency-Weighted)", ORANGE)
        self.fund_panel  = FundamentalsPanel()
        self.ai_panel    = SignalPanel("🤖  AI ENSEMBLE  (RSS + FinBERT + VADER)", "#9c27b0")
        
        self.edgar_panel = SignalPanel("🏛️  SEC EDGAR FILINGS  (8-K · 10-Q)", "#607d8b")
        self.trends_panel= SignalPanel("📈  GOOGLE TRENDS  (Search Momentum)", "#4caf50")
        self.mega_panel  = MegaCompositePanel()

        # Wrap all panels in a scroll area so they don't get squeezed
        scroll_widget = QWidget()
        scroll_lay    = QVBoxLayout(scroll_widget)
        scroll_lay.setContentsMargins(0, 0, 4, 0)
        scroll_lay.setSpacing(5)
        for panel in (self.hist_panel, self.live_panel, self.macro_panel,
                      self.fund_panel, self.ai_panel,
                      self.edgar_panel, self.trends_panel, self.mega_panel):
            scroll_lay.addWidget(panel)
        scroll_lay.addStretch()

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(scroll_widget)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setStyleSheet(
            f"QScrollArea{{background:{BG};border:none;}}"
            f"QScrollBar:vertical{{background:{BG2};width:6px;border-radius:3px;}}"
            f"QScrollBar::handle:vertical{{background:{BORDER};border-radius:3px;}}")
        left_lay.addWidget(scroll_area)

        self.chart_panel = ChartPanel()

        main_split.addWidget(left)
        main_split.addWidget(self.chart_panel)
        main_split.setSizes([290, 910])
        main_split.setStretchFactor(0, 0)
        main_split.setStretchFactor(1, 1)

        root.addWidget(main_split, stretch=1)
        root.addWidget(self._build_legend())

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setMaximumWidth(120)
        self.progress_bar.setMaximumHeight(5)
        self.progress_bar.hide()
        self.status_bar.addPermanentWidget(self.progress_bar)
        self.status_bar.showMessage("Enter a ticker and click Analyse.")

    def _build_input_bar(self):
        row = QHBoxLayout()
        row.setSpacing(10)

        for lbl_text, attr, ph, w, default in [
            ("Ticker", "ticker_input", "AAPL", 90,  ""),
            ("Months", "months_input", "6",    55,  "6"),
        ]:
            lbl = QLabel(lbl_text)
            lbl.setStyleSheet(f"color:{TEXT_DIM};font-size:15px;")
            inp = QLineEdit()
            inp.setPlaceholderText(ph)
            inp.setMaximumWidth(w)
            inp.setFixedHeight(34)
            inp.returnPressed.connect(self._run_analysis)
            if default:
                inp.setText(default)
            setattr(self, attr, inp)
            row.addWidget(lbl)
            row.addWidget(inp)
            row.addSpacing(4)

        self.refresh_chk = QCheckBox("Force refresh")
        row.addWidget(self.refresh_chk)
        row.addSpacing(8)

        self.analyse_btn = QPushButton("⚡  Analyse")
        self.analyse_btn.setFixedHeight(34)
        self.analyse_btn.clicked.connect(self._run_analysis)

        self.save_btn = QPushButton("💾  Save Report")
        self.save_btn.setFixedHeight(34)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_report)

        title = QLabel("📈  Sentiment &amp; Prediction Dashboard")
        title.setStyleSheet(f"color:{BLUE};font-size:15px;font-weight:bold;")
        title.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        row.addWidget(self.analyse_btn)
        row.addWidget(self.save_btn)
        row.addStretch()
        row.addWidget(title)
        return row

    def _build_stats_row(self):
        row = QHBoxLayout()
        row.setSpacing(6)
        for attr, label, color in [
            ("card_price", "Current Price",  WHITE),
            ("card_high",  "Period High",    GREEN),
            ("card_avg",   "Period Avg",     YELLOW),
            ("card_low",   "Period Low",     RED),
            ("card_sent",  "Avg Sentiment",  BLUE),
            ("card_corr",  "Sent. ρ",        PURPLE),
            ("card_vol",   "Daily Vol",      ORANGE),
            ("card_mood",  "Mega Outlook",    WHITE),
        ]:
            c = StatCard(label, color=color)
            setattr(self, attr, c)
            row.addWidget(c)
        return row

    def _build_pred_rows(self):
        outer = QVBoxLayout()
        outer.setSpacing(5)

        for row_attr_prefix, label_text, label_color, border_color in [
            ("pred", "LINEAR",         TEXT_DIM, BORDER),
            ("comp", "MEGA-COMPOSITE", ORANGE,   ORANGE),
        ]:
            row = QHBoxLayout()
            row.setSpacing(6)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(
                f"color:{label_color};font-size:15px;font-weight:bold;"
                f"min-width:80px;")
            lbl.setAlignment(
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(lbl)
            for suffix, period in [("_30", "30-Day"),
                                   ("_90", "90-Day"),
                                   ("_1yr","1-Year")]:
                card = PredCard(period, border_color=border_color)
                setattr(self, row_attr_prefix + suffix, card)
                row.addWidget(card)
            outer.addLayout(row)

        return outer

    def _build_legend(self):
        gb = QGroupBox("SCORE LEGEND")
        lay = QHBoxLayout(gb)
        lay.setContentsMargins(8, 4, 8, 4)
        for rng, sent, col in [
            ("+0.50→+1.0",  "Extreme Buy",  GREEN),
            ("+0.05→+0.50", "Bullish",      GREEN),
            ("-0.05→+0.05", "Neutral",      YELLOW),
            ("-0.50→-0.05", "Bearish",      RED),
            ("-1.0→-0.50",  "Extreme Sell", RED),
        ]:
            cell = QLabel(
                f"<b style='color:{col}'>{rng}</b>"
                f"&nbsp;&nbsp;<span style='color:{TEXT}'>{sent}</span>")
            cell.setTextFormat(Qt.TextFormat.RichText)
            cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell.setStyleSheet(
                f"border-right:1px solid {BORDER};padding:2px 12px;")
            lay.addWidget(cell, stretch=1)
        note = QLabel(
            f"<span style='color:{TEXT_DIM}'>ρ &gt;0.2 → "
            f"<b style='color:{GREEN}'>leads</b> market &nbsp;|&nbsp; "
            f"&lt;-0.2 → <b style='color:{RED}'>lags</b></span>")
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(note, stretch=1)
        return gb

    # ── Analysis ─────────────────────────────────────────────────

    def _run_analysis(self):
        ticker = self.ticker_input.text().strip().upper()
        if not ticker:
            self.status_bar.showMessage("⚠️  Enter a ticker symbol.")
            return
        try:
            months = int(self.months_input.text().strip() or "6")
            if not 1 <= months <= 60:
                raise ValueError
        except ValueError:
            self.status_bar.showMessage("⚠️  Months must be 1–60.")
            return

        self._clear_results()
        self._ticker = ticker
        self._months = months
        self.analyse_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.progress_bar.show()

        self.worker = AnalysisWorker(
            ticker, months, force_refresh=self.refresh_chk.isChecked())
        self.worker.progress.connect(self.status_bar.showMessage)
        self.worker.finished.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.start()

    def _on_finished(self, result):
        self.progress_bar.hide()
        self.analyse_btn.setEnabled(True)
        self._last_result = result

        hist_data    = result.get('hist_data')
        live_data    = result.get('live_data')
        macro_result = result.get('macro_result')
        pred         = result.get('pred')
        price_hist   = result.get('price_hist')

        # Stats cards
        if pred:
            cp = pred['current_price']
            self.card_price.update(f"${cp:,.2f}", WHITE)
            self.card_high.update (f"${pred['price_max_period']:,.2f}", GREEN)
            self.card_avg.update  (f"${pred['price_avg_period']:,.2f}", YELLOW)
            self.card_low.update  (f"${pred['price_min_period']:,.2f}", RED)
            self.card_sent.update (f"{pred['current_sentiment']:+.4f}", BLUE)
            self.card_corr.update (f"{pred['correlation']:+.4f}", PURPLE)
            self.card_vol.update  (f"{pred['daily_vol']*100:.2f}%", ORANGE)
            out = pred['forecasts']['30d']['outlook'].split()[0]
            self.card_mood.update(
                out,
                GREEN if "BULL" in out else RED if "BEAR" in out else YELLOW)

            # Signal quality warning shown in status bar
            sq = pred.get('signal_quality', 'good')
            sw = pred.get('signal_warning')
            pairs = pred.get('pairs_used', 0)
            if sw:
                self.card_corr.update(
                    f"{pred['correlation']:+.4f}",
                    RED if sq == 'heuristic' else YELLOW)
                # Pull diagnostics from the module-level debug dict
                import sentiment_master as _sm
                _dbg = getattr(_sm, '_pair_debug', {})
                sdates = _dbg.get('sentiment_dates', [])
                prange = _dbg.get('price_date_range', ('?', '?'))
                misses = _dbg.get('miss_reasons', [])
                detail = (
                    f"⚠️  {pairs} pairs found. "
                    f"Sentiment dates: {sdates[:2]}…{sdates[-1:]}  |  "
                    f"Price range: {prange[0]}→{prange[1]}  |  "
                    f"First miss: {misses[0] if misses else 'none'}"
                )
                from PyQt6.QtCore import QTimer
                QTimer.singleShot(800, lambda d=detail: self.status_bar.showMessage(d))
            self.card_sent.set_metric_subtitle(
                f"{pairs} pairs" if pairs else "0 pairs ⚠️")

        # Linear prediction cards
        if pred:
            cp = pred['current_price']
            for key, card in [('30d', self.pred_30),
                               ('90d', self.pred_90),
                               ('1yr', self.pred_1yr)]:
                fc = pred['forecasts'][key]
                card.set_values(fc['proj_min'], fc['proj_avg'],
                                fc['proj_max'], fc['outlook'], cp)

        # ── Mega-Composite prediction cards ──────────────────────
        # Build a forecasts-shaped dict from horizon_composites so
        # the same PredCard / chart code can consume it.
        mega        = result.get('mega_composite')
        mega_pred   = None   # will be passed to chart as comp_pred

        def _mega_to_forecasts(mega_result, cp):
            """Convert mega horizon_composites → forecasts dict."""
            hc = mega_result.get('horizon_composites', {})
            out = {}
            for h_key in ('30d', '90d', '1yr'):
                hc_entry = hc.get(h_key)
                if hc_entry:
                    out[h_key] = {
                        'proj_min': hc_entry['proj_min'],
                        'proj_avg': hc_entry['proj_avg'],
                        'proj_max': hc_entry['proj_max'],
                        'outlook' : hc_entry.get('outlook', '— NEUTRAL —'),
                    }
                elif pred:
                    # Fall back to linear for this horizon
                    out[h_key] = pred['forecasts'][h_key]
            return out if out else None

        if mega and not mega.get('error') and pred:
            cp        = pred['current_price']
            forecasts = _mega_to_forecasts(mega, cp)
            if forecasts:
                mega_pred = {'forecasts': forecasts, 'current_price': cp}
                for key, card in [('30d', self.comp_30),
                                   ('90d', self.comp_90),
                                   ('1yr', self.comp_1yr)]:
                    fc = forecasts[key]
                    card.set_values(fc['proj_min'], fc['proj_avg'],
                                    fc['proj_max'], fc['outlook'], cp)
                # Update 30d Outlook card from mega
                out = forecasts['30d']['outlook'].split()[0]
                self.card_mood.update(
                    out,
                    GREEN if "BULL" in out else RED if "BEAR" in out else YELLOW)

        elif macro_result and not macro_result.get('error') and pred:
            # Fall back to macro composite if mega isn't available
            cp   = pred['current_price']
            comp = macro_result['composite']
            forecasts = comp.get('forecasts', {})
            if forecasts:
                mega_pred = {'forecasts': forecasts, 'current_price': cp}
                for key, card in [('30d', self.comp_30),
                                   ('90d', self.comp_90),
                                   ('1yr', self.comp_1yr)]:
                    fc = forecasts[key]
                    card.set_values(fc['proj_min'], fc['proj_avg'],
                                    fc['proj_max'], fc['outlook'], cp)

        # Historical panel
        if hist_data:
            avg  = hist_data['avg']
            mood = ("BULLISH 🚀" if avg > 0.15
                    else "BEARISH 📉" if avg < -0.15 else "NEUTRAL 😐")
            self.hist_panel.set_score(avg, mood)
            self.hist_panel.set_metric("Articles", str(hist_data['count']), BLUE)
            self.hist_panel.set_metric(
                "Window",
                f"{hist_data['start_date'].strftime('%b %y')}–"
                f"{hist_data['end_date'].strftime('%b %y')}",
                TEXT_DIM)
            self.hist_panel.set_news(
                self._hist_html(hist_data),
                f"{hist_data['count']} articles · click to view")
        elif result.get('hist_err'):
            self.hist_panel.count_lbl.setText(str(result['hist_err'])[:80])

        # Live panel
        if live_data:
            rel  = live_data['relative']
            note = ("🚀 Leading market" if rel > 0.15
                    else "📉 Lagging market" if rel < -0.15
                    else "⚖️ Lockstep")
            self.live_panel.set_score(live_data['ticker_avg'], note)
            self.live_panel.set_metric(
                "vs SPY", f"{rel:+.4f}",
                GREEN if rel > 0 else RED)
            self.live_panel.set_metric(
                "SPY", f"{live_data['market_avg']:+.4f}", TEXT_DIM)
            n = len(live_data['headlines'])
            self.live_panel.set_news(
                self._live_html(live_data),
                f"{n} headlines · click to view")

        # Macro panel
        if macro_result and not macro_result.get('error'):
            ms   = macro_result['macro_scored']
            comp = macro_result['composite']
            wt   = ms['weighted_avg']
            r7   = ms['recent_7d_avg']
            mood = ("BULLISH 🚀" if wt > 0.05
                    else "BEARISH 📉" if wt < -0.05 else "NEUTRAL 😐")
            self.macro_panel.set_score(wt, mood)
            self.macro_panel.set_metric(
                "Sector", macro_result.get('sector', '?'), ORANGE)
            self.macro_panel.set_metric(
                "7d avg", f"{r7:+.4f}",
                GREEN if r7 > 0 else RED)
            self.macro_panel.set_metric(
                "Blend",
                f"{comp['linear_weight']*100:.0f}%L/"
                f"{comp['macro_weight']*100:.0f}%M",
                TEXT_DIM)
            # Show company-specific vs sector split
            co_count = ms.get('company_count', 0)
            total    = ms['article_count']
            count_txt = (f"{total} articles  ({co_count} company-specific)"
                         if co_count else f"{total} articles · click to view")
            self.macro_panel.set_news(
                self._macro_html(macro_result), count_txt)
            # Company avg sentiment if available
            if ms.get('company_avg') is not None:
                self.macro_panel.set_metric(
                    "Co. avg", f"{ms['company_avg']:+.4f}",
                    GREEN if ms['company_avg'] > 0 else RED)
        elif macro_result and macro_result.get('error'):
            self.macro_panel.count_lbl.setText(
                macro_result['error'][:70])
        else:
            self.macro_panel.count_lbl.setText(
                "Add NewsAPI.txt to enable macro analysis")

        # Fundamentals panel
        fund_result = result.get('fund_result')
        cp_for_fund = pred['current_price'] if pred else 0
        self.fund_panel.populate(fund_result, cp_for_fund)

        # ── AI Ensemble panel ──────────────────────────────────────
        ai_result = result.get('ai_result')
        if ai_result and not ai_result.get('error') and ai_result.get('aiss'):
            aiss = ai_result['aiss']
            avg  = aiss['weighted_avg']
            mood = ("BULLISH 🚀" if avg > 0.1 else "BEARISH 📉" if avg < -0.1 else "NEUTRAL 😐")
            self.ai_panel.set_score(avg, mood)
            self.ai_panel.set_metric("Articles", str(aiss['article_count']),  BLUE)
            self.ai_panel.set_metric("High-mag",  str(aiss['high_mag_count']),
                                     RED if aiss['high_mag_count'] > 0 else TEXT_DIM)
            self.ai_panel.set_metric("Uncertain", str(aiss['uncertain_count']), YELLOW)
            models = "+".join(ai_result.get('models_used', []))
            self.ai_panel.set_html(self._ai_html(ai_result), f"{models} · {aiss['article_count']} articles")
        elif ai_result and ai_result.get('error'):
            self.ai_panel.sub_lbl.setText(ai_result['error'][:70])
        else:
            self.ai_panel.sub_lbl.setText("pip install transformers torch  (FinBERT runs locally, free)")

        # ── EDGAR panel ────────────────────────────────────────────
        edgar_result = result.get('edgar_result')
        if edgar_result and not edgar_result.get('error') and edgar_result.get('edgar_score'):
            es   = edgar_result['edgar_score']
            avg  = es['weighted_avg']
            mood = ("BULLISH 🚀" if avg > 0.1 else "BEARISH 📉" if avg < -0.1 else "NEUTRAL 😐")
            self.edgar_panel.set_score(avg, mood)
            self.edgar_panel.set_metric("Filings", str(es['filing_count']), BLUE)
            self.edgar_panel.set_metric("High-sig", str(es['high_signal']),
                                        RED if es['high_signal'] > 0 else TEXT_DIM)
            self.edgar_panel.set_html(self._edgar_html(edgar_result),
                                      f"{es['filing_count']} filings · click to view")
        elif edgar_result and edgar_result.get('error'):
            self.edgar_panel.sub_lbl.setText(edgar_result['error'][:70])
        else:
            self.edgar_panel.sub_lbl.setText("EDGAR requires ANTHROPIC_API_KEY")

        # ── Trends panel ───────────────────────────────────────────
        trends_result = result.get('trends_result')
        if trends_result and not trends_result.get('error') and trends_result.get('trends_score'):
            ts   = trends_result['trends_score']
            avg  = ts['composite']
            mood = ("🔍 Attention spike" if avg > 0.2 else
                    "📉 Fading interest" if avg < -0.2 else "🔎 Normal")
            self.trends_panel.set_score(avg, mood)
            ticker_m = ts.get('momentum', {}).get('ticker_symbol', {})
            if ticker_m:
                self.trends_panel.set_metric(
                    "Z-score", f"{ticker_m.get('z_score',0):+.2f}",
                    RED if abs(ticker_m.get('z_score',0)) > 2 else TEXT_DIM)
                self.trends_panel.set_metric(
                    "WoW", f"{ticker_m.get('wow_change',0)*100:+.1f}%",
                    GREEN if ticker_m.get('wow_change',0) > 0 else RED)
            self.trends_panel.set_html(self._trends_html(trends_result),
                                       "click to view search momentum")
        elif trends_result and trends_result.get('error'):
            self.trends_panel.sub_lbl.setText(trends_result['error'][:70])
        else:
            self.trends_panel.sub_lbl.setText("pip install pytrends to enable")

        # ── Mega-composite panel ───────────────────────────────────
        mega = result.get('mega_composite')
        cp   = pred['current_price'] if pred else 0
        self.mega_panel.populate(mega, cp)

        # Chart
        if price_hist is not None and pred:
            self.chart_panel.plot(
                price_hist, pred, self._ticker, self._months,
                comp_pred=mega_pred)

        if pred and hist_data:
            self.save_btn.setEnabled(True)

        self.status_bar.showMessage(
            f"✅  {self._ticker} done  —  "
            f"{datetime.now().strftime('%H:%M:%S')}  "
            f"| Double-click chart or press ⛶ Fullscreen")

    def _on_error(self, msg):
        self.progress_bar.hide()
        self.analyse_btn.setEnabled(True)
        self.status_bar.showMessage(f"❌  {msg}")

    # ── HTML for news dialogs ─────────────────────────────────────

    def _hist_html(self, hist_data):
        avg  = hist_data['avg']
        mood = ("BULLISH 🚀" if avg > 0.15
                else "BEARISH 📉" if avg < -0.15 else "NEUTRAL 😐")
        lines = [
            f"<div style='color:{TEXT_DIM};font-size:14px;margin-bottom:10px;'>"
            f"Articles: <b style='color:{TEXT}'>{hist_data['count']}</b>"
            f" &nbsp;|&nbsp; Avg Score: <b style='color:{BLUE}'>{avg:+.4f}</b>"
            f" &nbsp;|&nbsp; <b>{mood}</b></div>"
        ]
        for h in hist_data['all_headlines']:
            cd    = f"{h['time'][:4]}-{h['time'][4:6]}-{h['time'][6:8]}"
            score = h['score']
            col   = GREEN if score > 0.1 else RED if score < -0.1 else YELLOW
            title = h['title'][:95].replace('<','&lt;').replace('>','&gt;')
            lines.append(
                f"<div style='margin-bottom:7px;'>"
                f"<span style='color:{TEXT_DIM};font-size:14px;'>{cd}</span>&nbsp;"
                f"<span style='color:{col};font-weight:bold;'>● {score:+.3f}</span><br>"
                f"<span style='color:{TEXT};font-size:14px;'>{title}</span>"
                f"</div>")
        return "".join(lines)

    def _live_html(self, live_data):
        rel  = live_data['relative']
        note = ("🚀 Independent strength" if rel > 0.15
                else "📉 Lagging market" if rel < -0.15
                else "⚖️ Lockstep with market")
        lines = [
            f"<div style='margin-bottom:10px;'>"
            f"<span style='color:{TEXT_DIM};font-size:14px;'>Ticker: </span>"
            f"<b style='color:{BLUE}'>{live_data['ticker_avg']:+.4f}</b><br>"
            f"<span style='color:{TEXT_DIM};font-size:14px;'>Market (SPY): </span>"
            f"<b style='color:{TEXT}'>{live_data['market_avg']:+.4f}</b><br>"
            f"<span style='color:{TEXT_DIM};font-size:14px;'>Relative: </span>"
            f"<b style='color:{ORANGE}'>{rel:+.4f}</b>"
            f" &nbsp;<span style='color:{TEXT}'>{note}</span>"
            f"</div><hr style='border-color:{BORDER};margin:6px 0;'>"
        ]
        for h in live_data['headlines']:
            score = h['score']
            col   = GREEN if score > 0.05 else RED if score < -0.05 else YELLOW
            title = h['title'][:95].replace('<','&lt;').replace('>','&gt;')
            lines.append(
                f"<div style='margin-bottom:7px;'>"
                f"<span style='color:{col};font-weight:bold;'>● {score:+.3f}</span><br>"
                f"<span style='color:{TEXT};font-size:14px;'>{title}</span>"
                f"</div>")
        return "".join(lines)

    def _macro_html(self, macro_result):
        ms   = macro_result['macro_scored']
        comp = macro_result['composite']
        co_count = ms.get('company_count', 0)

        lines = [
            f"<div style='margin-bottom:10px;'>"
            f"<b style='color:{ORANGE}'>{macro_result.get('sector','?')}</b>"
            f" &nbsp;—&nbsp; {macro_result.get('industry','?')}<br>"
            f"<span style='color:{TEXT_DIM};font-size:14px;'>"
            f"Weighted MSS: <b style='color:{TEXT}'>{ms['weighted_avg']:+.4f}</b>"
            f" &nbsp;|&nbsp; 7d avg: <b>{ms['recent_7d_avg']:+.4f}</b>"
            f" &nbsp;|&nbsp; {ms['article_count']} articles"
            f" ({co_count} company-specific)"
            f" &nbsp;|&nbsp; Blend: {comp['linear_weight']*100:.0f}%L"
            f"/{comp['macro_weight']*100:.0f}%M</span>"
            f"</div><hr style='border-color:{BORDER};margin:6px 0;'>"
        ]

        TIER_LABEL = {
            3: (f"<b style='color:{GREEN}'>★ COMPANY</b>", GREEN),
            2: (f"<b style='color:{BLUE}'>◆ SECTOR</b>",   BLUE),
            1: (f"<span style='color:{TEXT_DIM}'>· macro</span>", TEXT_DIM),
        }

        for a in macro_result['articles']:
            sc      = a['vader_score']
            col     = GREEN if sc > 0.05 else RED if sc < -0.05 else YELLOW
            age     = f"{a['age_days']:.0f}d"
            src     = a['source'][:20]
            rv      = a.get('relevance_score', 1)
            tier_html, _ = TIER_LABEL.get(rv, TIER_LABEL[1])
            title   = a['title'][:95].replace('<','&lt;').replace('>','&gt;')
            lines.append(
                f"<div style='margin-bottom:7px;"
                f"border-left:2px solid "
                f"{'#3fb950' if rv==3 else '#58a6ff' if rv==2 else '#30363d'};"
                f"padding-left:6px;'>"
                f"{tier_html} &nbsp;"
                f"<span style='color:{TEXT_DIM};font-size:15px;'>"
                f"{age} ago · wt:{a['recency_weight']:.2f} · [{src}]</span><br>"
                f"<span style='color:{col};font-weight:bold;'>● {sc:+.3f}</span> "
                f"<span style='color:{TEXT};font-size:14px;'>{title}</span>"
                f"</div>")
        return "".join(lines)

    def _ai_html(self, ai_result):
        aiss  = ai_result.get('aiss', {})
        arts  = aiss.get('articles', [])
        models= "+".join(ai_result.get('models_used', []))
        lines = [
            f"<div style='color:{TEXT_DIM};font-size:14px;margin-bottom:10px;'>"
            f"Models: <b style='color:#9c27b0;'>{models}</b>"
            f" &nbsp;|&nbsp; Weighted avg: "
            f"<b style='color:{GREEN if aiss['weighted_avg']>0 else RED}'>"
            f"{aiss['weighted_avg']:+.4f}</b>"
            f" &nbsp;|&nbsp; {aiss['article_count']} articles"
            f" ({aiss['high_mag_count']} high-magnitude)"
            f" ({aiss['uncertain_count']} uncertain)</div>"
        ]
        for a in arts:
            sc  = a['score']
            col = GREEN if sc > 0.1 else RED if sc < -0.1 else YELLOW
            unc = " ⚡ UNCERTAIN" if a.get('uncertain') else ""
            mag = a.get('magnitude','').upper()
            mdl = a.get('models','')
            title = a['title'][:90].replace('<','&lt;').replace('>','&gt;')
            cs = a.get('claude_score'); gs = a.get('gemini_score')
            scores_txt = ""
            if cs is not None and gs is not None:
                scores_txt = (f"Claude:{cs:+.2f} Gemini:{gs:+.2f}")
            lines.append(
                f"<div style='margin-bottom:8px;border-left:2px solid {col};"
                f"padding-left:6px;'>"
                f"<span style='color:{col};font-weight:bold;'>● {sc:+.3f}</span>"
                f" <span style='color:{TEXT_DIM};font-size:15px;'>"
                f"[{mag}] [{a.get('horizon','')}] {mdl} {unc}</span><br>"
                f"<span style='color:{TEXT};font-size:14px;'>{title}</span><br>"
                f"<span style='color:{TEXT_DIM};font-size:15px;'>{scores_txt}</span><br>"
                f"<span style='color:{TEXT_DIM};font-size:15px;font-style:italic;'>"
                f"{a.get('reasoning','')[:120]}</span>"
                f"</div>")
        return "".join(lines)

    def _reddit_html(self, reddit_result):
        rs    = reddit_result.get('reddit_score', {})
        posts = reddit_result.get('all_posts', [])
        bkdn  = rs.get('breakdown', {})
        lines = [
            f"<div style='color:{TEXT_DIM};font-size:14px;margin-bottom:8px;'>"
            f"Composite: <b style='color:{GREEN if rs['composite_score']>0 else RED}'>"
            f"{rs['composite_score']:+.4f}</b>"
            f" &nbsp;|&nbsp; {rs['total_posts']} posts"
            f"{'  ↩️ WSB CONTRARIAN FLIP' if rs.get('wsb_flipped') else ''}"
            f"</div>"
        ]
        # Subreddit breakdown
        lines.append(f"<b style='color:#ff5722;font-size:14px;'>SUBREDDIT BREAKDOWN</b>")
        lines.append("<table style='width:100%;border-collapse:collapse;margin-bottom:8px;'>")
        for sub, d in bkdn.items():
            col  = GREEN if d['score'] > 0 else RED if d['score'] < 0 else YELLOW
            flip = " ↩️" if d.get('flipped') else ""
            tier_col = "#ffd700" if d['tier'] == 1 else TEXT_DIM
            lines.append(
                f"<tr><td style='color:{tier_col};font-size:14px;padding:2px 6px 2px 0;'>"
                f"r/{sub}</td>"
                f"<td style='color:{col};font-weight:bold;font-size:14px;'>"
                f"{d['score']:+.3f}{flip}</td>"
                f"<td style='color:{TEXT_DIM};font-size:15px;'>"
                f"{d['posts']} posts · T{d['tier']}</td></tr>")
        lines.append("</table>")
        lines.append(f"<b style='color:#ff5722;font-size:14px;'>TOP POSTS</b>")
        for p in posts[:20]:
            sc  = p.get('vader_score', 0)
            col = GREEN if sc > 0.05 else RED if sc < -0.05 else YELLOW
            title = p['title'][:85].replace('<','&lt;').replace('>','&gt;')
            lines.append(
                f"<div style='margin-bottom:6px;border-left:2px solid {col};"
                f"padding-left:6px;'>"
                f"<span style='color:{col};font-weight:bold;'>● {sc:+.3f}</span>"
                f" <span style='color:{TEXT_DIM};font-size:15px;'>"
                f"r/{p.get('subreddit','')} · ↑{p.get('score',0)} "
                f"· 💬{p.get('num_comments',0)}</span><br>"
                f"<span style='color:{TEXT};font-size:14px;'>{title}</span>"
                f"</div>")
        return "".join(lines)

    def _edgar_html(self, edgar_result):
        es   = edgar_result.get('edgar_score', {})
        analyses = edgar_result.get('analyses', [])
        cik  = edgar_result.get('cik', '?')
        lines = [
            f"<div style='color:{TEXT_DIM};font-size:14px;margin-bottom:8px;'>"
            f"CIK: <b style='color:#607d8b;'>{cik}</b>"
            f" &nbsp;|&nbsp; Weighted avg: "
            f"<b style='color:{GREEN if es['weighted_avg']>0 else RED}'>"
            f"{es['weighted_avg']:+.4f}</b>"
            f" &nbsp;|&nbsp; {es['filing_count']} filings"
            f" ({es['high_signal']} high-signal)</div>"
        ]
        for a in analyses:
            sc  = a.get('score', 0)
            col = GREEN if sc > 0.1 else RED if sc < -0.1 else YELLOW
            mag = a.get('magnitude','').upper()
            lines.append(
                f"<div style='margin-bottom:10px;border-left:3px solid {col};"
                f"padding-left:8px;'>"
                f"<span style='color:{col};font-weight:bold;font-size:15px;'>"
                f"● {sc:+.3f}</span>"
                f" <span style='color:{TEXT_DIM};font-size:15px;'>"
                f"[{a.get('form','')}] {a.get('filed','')} · [{mag}] · [{a.get('horizon','')}]"
                f"</span><br>"
                f"<b style='color:{TEXT};font-size:14px;'>{a.get('event_type','?')}</b><br>"
                f"<span style='color:{TEXT_DIM};font-size:14px;font-style:italic;'>"
                f"{a.get('reasoning','')[:180]}</span>")
            nums = a.get('key_numbers', [])
            if nums:
                lines.append(
                    f"<br><span style='color:{GREEN};font-size:15px;'>"
                    f"📊 {' · '.join(nums[:3])}</span>")
            flags = a.get('red_flags', [])
            if flags:
                lines.append(
                    f"<br><span style='color:{RED};font-size:15px;'>"
                    f"🚩 {' · '.join(flags[:2])}</span>")
            lines.append("</div>")
        return "".join(lines)

    def _trends_html(self, trends_result):
        ts   = trends_result.get('trends_score', {})
        mom  = ts.get('momentum', {})
        bq   = ts.get('by_query', {})
        lines = [
            f"<div style='color:{TEXT_DIM};font-size:14px;margin-bottom:8px;'>"
            f"Composite: <b style='color:{GREEN if ts['composite']>0 else RED}'>"
            f"{ts['composite']:+.4f}</b>"
            f" &nbsp;|&nbsp; Buy intent: "
            f"<b style='color:{GREEN if ts.get('buy_intent_score',0)>0 else RED}'>"
            f"{ts.get('buy_intent_score',0):+.4f}</b>"
            f"</div>"
        ]
        lines.append(f"<b style='color:#4caf50;font-size:14px;'>QUERY BREAKDOWN</b>")
        lines.append("<table style='width:100%;border-collapse:collapse;margin-bottom:8px;'>")
        for q_name, m in mom.items():
            s   = bq.get(q_name, 0)
            col = GREEN if s > 0.1 else RED if s < -0.1 else YELLOW
            lines.append(
                f"<tr>"
                f"<td style='color:{TEXT};font-size:14px;padding:2px 6px 2px 0;'>"
                f"\"{m.get('keyword',q_name)}\"</td>"
                f"<td style='color:{col};font-weight:bold;font-size:14px;'>"
                f"{s:+.3f}</td>"
                f"<td style='color:{TEXT_DIM};font-size:15px;'>"
                f"z:{m.get('z_score',0):+.2f}  "
                f"WoW:{m.get('wow_change',0)*100:+.1f}%  "
                f"cur:{m.get('current',0):.0f}/100</td></tr>")
        lines.append("</table>")
        ticker_m = mom.get('ticker_symbol', {})
        if ticker_m.get('z_score', 0) > 2.0:
            lines.append(
                f"<div style='color:{YELLOW};font-size:14px;'>"
                f"⚡ High z-score ({ticker_m['z_score']:+.2f}) — unusually elevated "
                f"search interest. May be contrarian near a peak.</div>")
        return "".join(lines)

    # ── Save / Clear ──────────────────────────────────────────────

    def _save_report(self):
        r = self._last_result
        if not r:
            return
        pred = r.get('pred')
        hist = r.get('hist_data')
        if pred and hist:
            fname = write_prediction_report(
                self._ticker, pred, hist,
                r.get('live_data'), r.get('macro_result'),
                r.get('fund_result'))
            self.status_bar.showMessage(f"📄  Saved → {fname}")

    def _clear_results(self):
        for c in (self.card_price, self.card_high, self.card_avg, self.card_low,
                  self.card_sent, self.card_corr, self.card_vol, self.card_mood):
            c.update("—")
        for p in (self.pred_30, self.pred_90, self.pred_1yr,
                  self.comp_30, self.comp_90, self.comp_1yr):
            p.clear()
        for p in (self.hist_panel, self.live_panel, self.macro_panel):
            p.clear()
        self.fund_panel.clear()
        for p in (self.ai_panel, self.edgar_panel,
                  self.trends_panel):
            p.clear()
        self.mega_panel.clear()
        self.chart_panel.clear()
        self._last_result = None


# ═══════════════════════════════════════════════════════════════
#  ENTRY POINT
# ═══════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Sentiment Dashboard")
    app.setStyle("Fusion")
    w = SentimentApp()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
