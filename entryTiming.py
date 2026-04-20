# =============================================================================
# LAYER 3: TREND DETECTION & ENTRY TIMING SYSTEM
# =============================================================================
# Modules:
#   1.  TrendDetector          — EMA crossover + ADX per timeframe
#   2.  MultiTimeframeAligner  — TAS computation across D/4H/1H
#   3.  EntryTimer             — Regression channel + RSI + VWAP
#   4.  StopLossCalculator     — ATR-based SL/TP with position sizing
#   5.  StatisticalScorer      — Setup score + EV + probability metrics
#   6.  TradeStatsDashboard    — ASCII pictorial trade statistics panel
#   7.  Layer3Pipeline         — End-to-end orchestrator
#   8.  MT5Integration         — Live data feed + Layer 1/2 connection
# =============================================================================

import warnings
warnings.filterwarnings("ignore")

import os
import sys
import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Tuple, Optional, List
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s"
)
logger = logging.getLogger(__name__)

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


# =============================================================================
# MODULE 1: TREND DETECTOR (per timeframe)
# =============================================================================

class TrendDetector:
    """
    Computes trend direction, strength, and quality for a single timeframe.

    Outputs per bar:
        ema_fast      : Fast EMA value
        ema_slow      : Slow EMA value
        trend_dir     : +1 (bullish) or -1 (bearish)
        trend_strength: ADX value [0, 100]
        plus_di       : +DI line
        minus_di      : -DI line
        rsi           : RSI(14)
        atr           : ATR(14)
        trend_quality : composite quality score [0,1]
    """

    EMA_PERIODS = {
        "daily": {"fast": 8,  "slow": 21},
        "4h":    {"fast": 13, "slow": 34},
        "1h":    {"fast": 21, "slow": 55},
        "15m":   {"fast": 13, "slow": 34},
    }
    ADX_PERIOD = 14
    RSI_PERIOD = 14
    ATR_PERIOD = 14

    # ADX thresholds
    ADX_STRONG = 25
    ADX_WEAK   = 20

    def __init__(self, timeframe: str = "daily"):
        assert timeframe in self.EMA_PERIODS, f"Unknown timeframe: {timeframe}"
        self.tf  = timeframe
        self.nf  = self.EMA_PERIODS[timeframe]["fast"]
        self.ns  = self.EMA_PERIODS[timeframe]["slow"]

    # ------------------------------------------------------------------
    # EMA
    # ------------------------------------------------------------------
    def _ema(self, series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    # ------------------------------------------------------------------
    # ATR (Wilder smoothing)
    # ------------------------------------------------------------------
    def _atr(self, df: pd.DataFrame, period: int) -> pd.Series:
        high, low, close = df["high"], df["low"], df["close"]
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low  - close.shift(1)).abs(),
        ], axis=1).max(axis=1)
        # Wilder smoothing
        atr = tr.copy().astype(float)
        for i in range(period, len(tr)):
            atr.iloc[i] = (atr.iloc[i-1] * (period - 1) + tr.iloc[i]) / period
        return atr

    # ------------------------------------------------------------------
    # ADX + DI lines (Wilder smoothing)
    # ------------------------------------------------------------------
    def _adx(self, df: pd.DataFrame, period: int) -> pd.DataFrame:
        high  = df["high"].values
        low   = df["low"].values
        close = df["close"].values
        n     = len(close)

        plus_dm  = np.zeros(n)
        minus_dm = np.zeros(n)
        tr_arr   = np.zeros(n)

        for i in range(1, n):
            up_move   = high[i]   - high[i-1]
            down_move = low[i-1]  - low[i]
            plus_dm[i]  = up_move   if (up_move > down_move   and up_move > 0)   else 0
            minus_dm[i] = down_move if (down_move > up_move   and down_move > 0) else 0
            tr_arr[i]   = max(high[i] - low[i],
                              abs(high[i] - close[i-1]),
                              abs(low[i]  - close[i-1]))

        # Wilder smoothing
        def wilder_smooth(arr, p):
            out = np.zeros(len(arr))
            out[p] = np.sum(arr[1:p+1])
            for i in range(p+1, len(arr)):
                out[i] = out[i-1] - out[i-1]/p + arr[i]
            return out

        str_tr  = wilder_smooth(tr_arr,   period)
        str_pdm = wilder_smooth(plus_dm,  period)
        str_mdm = wilder_smooth(minus_dm, period)

        with np.errstate(divide="ignore", invalid="ignore"):
            pdi = 100 * np.where(str_tr > 0, str_pdm / str_tr, 0)
            mdi = 100 * np.where(str_tr > 0, str_mdm / str_tr, 0)
            dx  = 100 * np.where(
                (pdi + mdi) > 0,
                np.abs(pdi - mdi) / (pdi + mdi),
                0
            )

        adx = np.zeros(n)
        start = period * 2
        if start < n:
            adx[start] = np.mean(dx[period:start])
            for i in range(start+1, n):
                adx[i] = (adx[i-1] * (period-1) + dx[i]) / period

        return pd.DataFrame({
            "adx":      adx,
            "plus_di":  pdi,
            "minus_di": mdi,
        }, index=df.index)

    # ------------------------------------------------------------------
    # RSI (Wilder smoothing)
    # ------------------------------------------------------------------
    def _rsi(self, close: pd.Series, period: int) -> pd.Series:
        delta = close.diff()
        gain  = delta.clip(lower=0)
        loss  = (-delta).clip(lower=0)

        avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()

        with np.errstate(divide="ignore", invalid="ignore"):
            rs  = np.where(avg_loss > 0, avg_gain / avg_loss, 0)
        rsi = 100 - (100 / (1 + rs))
        return pd.Series(rsi, index=close.index)

    # ------------------------------------------------------------------
    # Master compute
    # ------------------------------------------------------------------
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Input:  OHLC DataFrame
        Output: DataFrame with all trend indicators
        """
        logger.info(f"[TrendDetector] Computing trend for {self.tf}...")
        close  = df["close"]

        ema_f  = self._ema(close, self.nf)
        ema_s  = self._ema(close, self.ns)
        atr_df = self._atr(df, self.ATR_PERIOD)
        adx_df = self._adx(df, self.ADX_PERIOD)
        rsi    = self._rsi(close, self.RSI_PERIOD)

        trend_dir = np.sign(ema_f - ema_s).replace(0, np.nan).ffill()

        # Trend quality: combination of ADX strength + DI separation
        di_separation = (adx_df["plus_di"] - adx_df["minus_di"]).abs() / 100.0
        adx_norm      = (adx_df["adx"] / 50.0).clip(0, 1)
        trend_quality = (0.6 * adx_norm + 0.4 * di_separation).clip(0, 1)

        result = pd.DataFrame({
            "close":         close,
            "ema_fast":      ema_f,
            "ema_slow":      ema_s,
            "trend_dir":     trend_dir,
            "adx":           adx_df["adx"],
            "plus_di":       adx_df["plus_di"],
            "minus_di":      adx_df["minus_di"],
            "rsi":           rsi,
            "atr":           atr_df,
            "trend_quality": trend_quality,
        }, index=df.index)

        logger.info(
            f"[TrendDetector] {self.tf} — "
            f"Current trend: {'BULLISH' if trend_dir.iloc[-1]==1 else 'BEARISH'} | "
            f"ADX={adx_df['adx'].iloc[-1]:.1f} | "
            f"RSI={rsi.iloc[-1]:.1f}"
        )
        return result


# =============================================================================
# MODULE 2: MULTI-TIMEFRAME ALIGNER
# =============================================================================

class MultiTimeframeAligner:
    """
    Combines trend signals from Daily, 4H, 1H into:
        - Trend Alignment Score (TAS)
        - Alignment direction
        - Per-timeframe agreement matrix
        - Weighted conviction

    Weights: Daily=0.50, 4H=0.30, 1H=0.20
    """

    WEIGHTS = {"daily": 0.50, "4h": 0.30, "1h": 0.20}

    # Minimum TAS to consider trade
    TAS_MIN_THRESHOLD  = 0.50
    TAS_HIGH_THRESHOLD = 0.80

    def align(
        self,
        trend_data: Dict[str, pd.DataFrame],
        bias_direction: str,
        primary_tf: str = "daily"
    ) -> pd.DataFrame:
        """
        Compute TAS and alignment for all bars at primary_tf resolution.

        Parameters
        ----------
        trend_data     : dict of tf -> TrendDetector output DataFrame
        bias_direction : Layer 2 bias direction ("long" or "short")
        primary_tf     : reference timeframe for output index

        Returns
        -------
        DataFrame with TAS, alignment per timeframe, and conviction
        """
        logger.info(f"[MTFAligner] Aligning trends across timeframes...")

        bias_sign  = 1 if bias_direction == "long" else -1
        primary_df = trend_data[primary_tf]
        result     = pd.DataFrame(index=primary_df.index)

        total_weight = 0.0
        weighted_sum = pd.Series(0.0, index=primary_df.index)

        for tf, w in self.WEIGHTS.items():
            if tf not in trend_data:
                continue

            tf_trend = trend_data[tf]["trend_dir"]

            # Resample to primary_tf resolution (forward fill)
            tf_resampled = tf_trend.reindex(
                primary_df.index, method="ffill"
            )

            # Does this timeframe agree with bias direction?
            agrees = (tf_resampled == bias_sign).astype(float)
            result[f"trend_{tf}"]  = tf_resampled
            result[f"agrees_{tf}"] = agrees
            result[f"adx_{tf}"]    = (
                trend_data[tf]["adx"]
                .reindex(primary_df.index, method="ffill")
            )
            result[f"rsi_{tf}"]    = (
                trend_data[tf]["rsi"]
                .reindex(primary_df.index, method="ffill")
            )

            weighted_sum += agrees * w
            total_weight += w

        # Trend Alignment Score
        result["TAS"] = weighted_sum / total_weight if total_weight > 0 else 0.0

        # Overall alignment direction (majority vote weighted)
        result["aligned_direction"] = np.where(
            result["TAS"] >= 0.5, bias_direction, "opposing"
        )

        # How many timeframes fully agree?
        agree_cols            = [c for c in result.columns if c.startswith("agrees_")]
        result["n_aligned"]   = result[agree_cols].sum(axis=1)
        result["n_total_tfs"] = len(agree_cols)

        # Combined quality (TAS x average ADX of agreeing TFs)
        adx_cols              = [c for c in result.columns if c.startswith("adx_")]
        result["avg_adx"]     = result[adx_cols].mean(axis=1)
        result["alignment_quality"] = (
            result["TAS"] * (result["avg_adx"] / 50.0).clip(0, 1)
        )

        last = result.iloc[-1]
        logger.info(
            f"[MTFAligner] TAS={last['TAS']:.3f} | "
            f"Aligned={int(last['n_aligned'])}/{int(last['n_total_tfs'])} TFs | "
            f"Avg ADX={last['avg_adx']:.1f}"
        )
        return result


# =============================================================================
# MODULE 3: ENTRY TIMER
# =============================================================================

class EntryTimer:
    """
    Determines precise entry timing using:
        1. Linear Regression Channel (price vs channel bounds)
        2. RSI overbought/oversold condition
        3. VWAP deviation (price expensive/cheap relative to volume)
        4. EMA touch/rejection at key level

    For SHORT entry (bias = short):
        - Price at or above upper regression channel
        - RSI > 65 (overbought in ranging market)
        - Price above VWAP by >1.5sigma
        - Price at or rejecting fast EMA from below (for counter-trend)

    Each condition produces a binary signal (0 or 1).
    Final entry score = weighted sum of conditions.
    """

    # Weights for entry conditions
    CONDITION_WEIGHTS = {
        "regression_channel": 0.35,
        "rsi_extreme":        0.30,
        "vwap_deviation":     0.20,
        "ema_rejection":      0.15,
    }

    # RSI thresholds (adjusted for mean-reverting regime)
    RSI_OVERBOUGHT = 65
    RSI_OVERSOLD   = 35

    # Regression channel parameters
    REG_WINDOW  = 20
    REG_STDEV_K = 2.0

    # VWAP parameters
    VWAP_WINDOW   = 20
    VWAP_Z_THRESH = 1.5

    def __init__(self, timeframe: str = "1h"):
        self.tf = timeframe

    # ------------------------------------------------------------------
    # 3.1 Linear Regression Channel
    # ------------------------------------------------------------------
    def _regression_channel(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute rolling linear regression channel.
        Returns: reg_mid, reg_upper, reg_lower, reg_position
            reg_position: where price is in channel [-1 to +1]
                +1 = at upper band, -1 = at lower band, 0 = at midline
        """
        close = df["close"].values
        n     = len(close)
        w     = self.REG_WINDOW

        mid   = np.full(n, np.nan)
        upper = np.full(n, np.nan)
        lower = np.full(n, np.nan)
        pos   = np.full(n, np.nan)

        x    = np.arange(w, dtype=float)
        x   -= x.mean()
        ss_x = np.sum(x**2)

        for i in range(w-1, n):
            y      = close[i-w+1:i+1]
            y_mean = y.mean()
            beta   = np.sum(x * (y - y_mean)) / ss_x
            alpha  = y_mean - beta * x.mean()
            y_hat  = alpha + beta * x
            resid  = y - y_hat
            sigma  = np.sqrt(np.sum(resid**2) / (w - 2)) if w > 2 else 1e-8

            current_fit = alpha + beta * (w - 1)
            mid[i]      = current_fit
            upper[i]    = current_fit + self.REG_STDEV_K * sigma
            lower[i]    = current_fit - self.REG_STDEV_K * sigma

            channel_half = self.REG_STDEV_K * sigma
            if channel_half > 0:
                pos[i] = (close[i] - current_fit) / channel_half
            else:
                pos[i] = 0.0

        return pd.DataFrame({
            "reg_mid":      mid,
            "reg_upper":    upper,
            "reg_lower":    lower,
            "reg_position": np.clip(pos, -1.5, 1.5),
        }, index=df.index)

    # ------------------------------------------------------------------
    # 3.2 VWAP Deviation
    # ------------------------------------------------------------------
    def _vwap_deviation(self, df: pd.DataFrame) -> pd.Series:
        """
        Rolling VWAP z-score.
        positive z -> price above VWAP (expensive)
        negative z -> price below VWAP (cheap)
        """
        if "volume" not in df.columns or df["volume"].sum() == 0:
            typical      = (df["high"] + df["low"] + df["close"]) / 3
            rolling_mean = typical.rolling(self.VWAP_WINDOW).mean()
            rolling_std  = typical.rolling(self.VWAP_WINDOW).std()
            return ((typical - rolling_mean) / rolling_std.replace(0, np.nan)).clip(-4, 4)

        typical  = (df["high"] + df["low"] + df["close"]) / 3
        vwap     = (
            (typical * df["volume"]).rolling(self.VWAP_WINDOW).sum() /
            df["volume"].rolling(self.VWAP_WINDOW).sum()
        )
        vwap_std = typical.rolling(self.VWAP_WINDOW).std()
        return ((typical - vwap) / vwap_std.replace(0, np.nan)).clip(-4, 4)

    # ------------------------------------------------------------------
    # 3.3 EMA Rejection Signal
    # ------------------------------------------------------------------
    def _ema_rejection(
        self,
        df: pd.DataFrame,
        trend_df: pd.DataFrame,
        bias_direction: str
    ) -> pd.Series:
        """
        Detects price touching fast EMA and rejecting.

        For SHORT: price touches ema_fast from above, closes below it
        For LONG:  price touches ema_slow from below, closes above it
        """
        close    = df["close"]
        ema_fast = trend_df["ema_fast"].reindex(df.index, method="ffill")
        ema_slow = trend_df["ema_slow"].reindex(df.index, method="ffill")

        if bias_direction == "short":
            prev_above = (close.shift(1) > ema_fast.shift(1))
            now_touch  = (close <= ema_fast * 1.001)
            rejection  = (prev_above & now_touch).astype(float)
        else:
            prev_below = (close.shift(1) < ema_slow.shift(1))
            now_touch  = (close >= ema_slow * 0.999)
            rejection  = (prev_below & now_touch).astype(float)

        return rejection

    # ------------------------------------------------------------------
    # Master entry scoring
    # ------------------------------------------------------------------
    def compute_entry_signals(
        self,
        df: pd.DataFrame,
        trend_df: pd.DataFrame,
        rsi_series: pd.Series,
        bias_direction: str
    ) -> pd.DataFrame:
        """
        Compute all entry conditions and produce composite entry score.

        Returns DataFrame with individual conditions, final score,
        and the original close prices preserved for downstream use.
        """
        logger.info(f"[EntryTimer] Computing entry signals ({self.tf}, {bias_direction})...")

        reg_df  = self._regression_channel(df)
        vwap_z  = self._vwap_deviation(df)
        ema_rej = self._ema_rejection(df, trend_df, bias_direction)

        result = pd.DataFrame(index=df.index)

        # ── FIX: Preserve close price so dashboard can read current_px ──
        result["close"] = df["close"].values

        # ── Condition 1: Regression Channel ──────────────────────────
        if bias_direction == "short":
            cond_reg  = (reg_df["reg_position"] > 0.70).astype(float)
            reg_score = ((reg_df["reg_position"] - 0.70) / 0.80).clip(0, 1)
        else:
            cond_reg  = (reg_df["reg_position"] < -0.70).astype(float)
            reg_score = ((-reg_df["reg_position"] - 0.70) / 0.80).clip(0, 1)

        result["cond_regression"]  = cond_reg
        result["score_regression"] = reg_score
        result["reg_position"]     = reg_df["reg_position"]
        result["reg_upper"]        = reg_df["reg_upper"]
        result["reg_lower"]        = reg_df["reg_lower"]
        result["reg_mid"]          = reg_df["reg_mid"]

        # ── Condition 2: RSI Extreme ──────────────────────────────────
        rsi_aligned = rsi_series.reindex(df.index, method="ffill")
        if bias_direction == "short":
            cond_rsi  = (rsi_aligned > self.RSI_OVERBOUGHT).astype(float)
            rsi_score = (
                (rsi_aligned - self.RSI_OVERBOUGHT) /
                (100 - self.RSI_OVERBOUGHT)
            ).clip(0, 1)
        else:
            cond_rsi  = (rsi_aligned < self.RSI_OVERSOLD).astype(float)
            rsi_score = (
                (self.RSI_OVERSOLD - rsi_aligned) /
                self.RSI_OVERSOLD
            ).clip(0, 1)

        result["cond_rsi"]   = cond_rsi
        result["score_rsi"]  = rsi_score
        result["rsi_value"]  = rsi_aligned

        # ── Condition 3: VWAP Deviation ───────────────────────────────
        if bias_direction == "short":
            cond_vwap  = (vwap_z > self.VWAP_Z_THRESH).astype(float)
            vwap_score = (
                (vwap_z - self.VWAP_Z_THRESH) /
                (4 - self.VWAP_Z_THRESH)
            ).clip(0, 1)
        else:
            cond_vwap  = (vwap_z < -self.VWAP_Z_THRESH).astype(float)
            vwap_score = (
                (-vwap_z - self.VWAP_Z_THRESH) /
                (4 - self.VWAP_Z_THRESH)
            ).clip(0, 1)

        result["cond_vwap"]   = cond_vwap
        result["score_vwap"]  = vwap_score
        result["vwap_zscore"] = vwap_z

        # ── Condition 4: EMA Rejection ────────────────────────────────
        result["cond_ema_rejection"]  = ema_rej
        result["score_ema_rejection"] = ema_rej   # binary only

        # ── Composite Entry Score ─────────────────────────────────────
        w = self.CONDITION_WEIGHTS
        result["entry_score"] = (
            w["regression_channel"] * result["score_regression"]  +
            w["rsi_extreme"]        * result["score_rsi"]         +
            w["vwap_deviation"]     * result["score_vwap"]        +
            w["ema_rejection"]      * result["score_ema_rejection"]
        )

        # Count how many binary conditions fire
        result["n_conditions_met"] = (
            result["cond_regression"]    +
            result["cond_rsi"]           +
            result["cond_vwap"]          +
            result["cond_ema_rejection"]
        ).astype(int)

        # Entry trigger: at least 2 of 4 conditions AND score > 0.25
        result["entry_signal"] = (
            (result["n_conditions_met"] >= 2) &
            (result["entry_score"] > 0.25)
        ).astype(int)

        last = result.iloc[-1]
        logger.info(
            f"[EntryTimer] Score={last['entry_score']:.3f} | "
            f"Conditions met: {int(last['n_conditions_met'])}/4 | "
            f"Signal: {'✅ YES' if last['entry_signal'] else '❌ NO'}"
        )
        return result


# =============================================================================
# MODULE 4: STOP LOSS CALCULATOR
# =============================================================================

class StopLossCalculator:
    """
    Computes Stop Loss, Take Profit, and Position Size.

    Method:   ATR-based stop with regime multiplier
    Capital:  $5,000
    Risk:     0.5% per trade = $25 max loss
    R:R:      1:1.12
    """

    CAPITAL   = 5000.0
    RISK_PCT  = 0.005       # 0.5%
    RR_RATIO  = 1.12
    PIP_VALUE = 10.0        # USD per pip per standard lot (GBPUSD)
    PIP_SIZE  = 0.0001      # 1 pip = 0.0001 for GBPUSD

    ATR_MULTIPLIERS = {
        "trending":       2.0,
        "mean_reverting": 1.5,
        "turbulent":      2.5,
        "conflicted":     2.0,
    }

    def compute(
        self,
        entry_price:  float,
        atr:          float,
        direction:    str,
        regime:       str,
        spread_pips:  float = 1.5,
    ) -> Dict:
        """
        Compute all trade levels and position sizing.

        Returns dict with:
            entry_price, stop_loss, take_profit,
            stop_pips, tp_pips, dollar_risk, dollar_reward,
            lot_size, risk_reward_actual, expected_value
        """
        k_atr       = self.ATR_MULTIPLIERS.get(regime, 2.0)
        dollar_risk = self.CAPITAL * self.RISK_PCT   # = $25

        # Stop distance in price
        stop_distance_price  = k_atr * atr
        spread_price         = spread_pips * self.PIP_SIZE
        stop_distance_price += spread_price

        # Convert to pips
        stop_pips = stop_distance_price / self.PIP_SIZE
        tp_pips   = stop_pips * self.RR_RATIO

        if direction == "short":
            stop_loss   = entry_price + stop_distance_price
            take_profit = entry_price - (tp_pips * self.PIP_SIZE)
        else:
            stop_loss   = entry_price - stop_distance_price
            take_profit = entry_price + (tp_pips * self.PIP_SIZE)

        # Position sizing: lot = dollar_risk / (stop_pips x pip_value_per_lot)
        lot_size = dollar_risk / (stop_pips * self.PIP_VALUE)
        lot_size = np.round(lot_size, 2)
        lot_size = max(lot_size, 0.01)

        dollar_reward = stop_pips * self.PIP_VALUE * lot_size * self.RR_RATIO
        actual_rr     = dollar_reward / dollar_risk if dollar_risk > 0 else 0
        be_win_rate   = 1 / (1 + self.RR_RATIO)

        return {
            "entry_price":   round(entry_price, 5),
            "stop_loss":     round(stop_loss, 5),
            "take_profit":   round(take_profit, 5),
            "stop_pips":     round(stop_pips, 1),
            "tp_pips":       round(tp_pips, 1),
            "atr_used":      round(atr, 5),
            "k_atr":         k_atr,
            "spread_pips":   spread_pips,
            "dollar_risk":   round(dollar_risk, 2),
            "dollar_reward": round(dollar_reward, 2),
            "lot_size":      lot_size,
            "risk_reward":   round(actual_rr, 3),
            "be_win_rate":   round(be_win_rate, 4),
            "direction":     direction,
            "regime":        regime,
        }


# =============================================================================
# MODULE 5: STATISTICAL SCORER
# =============================================================================

class StatisticalScorer:
    """
    Computes comprehensive statistical and probabilistic metrics for the setup.

    Outputs:
        setup_score       : composite quality [0,1]
        p_win_estimate    : estimated win probability based on setup quality
        expected_value    : EV of the trade in dollars
        sharpe_single     : single-trade Sharpe estimate
        kelly_fraction    : Kelly criterion optimal position fraction
        confluence_count  : number of independent signals confirming direction
    """

    BASE_WIN_RATES = {
        "trending":       {1: 0.52, 2: 0.58, 3: 0.63, 4: 0.68},
        "mean_reverting": {1: 0.50, 2: 0.55, 3: 0.60, 4: 0.65},
        "turbulent":      {1: 0.45, 2: 0.48, 3: 0.52, 4: 0.55},
        "conflicted":     {1: 0.40, 2: 0.43, 3: 0.46, 4: 0.48},
    }

    def compute(
        self,
        layer2_conviction: float,
        tas:               float,
        entry_score:       float,
        n_conditions:      int,
        trade_levels:      Dict,
        regime:            str,
    ) -> Dict:
        """Compute all statistical metrics for the current setup."""

        # ── Setup Score ────────────────────────────────────────────────
        setup_score = (
            0.35 * layer2_conviction +
            0.35 * tas               +
            0.30 * entry_score
        )
        setup_score = float(np.clip(setup_score, 0, 1))

        # ── Win Probability Estimate ───────────────────────────────────
        base_rates   = self.BASE_WIN_RATES.get(regime, self.BASE_WIN_RATES["conflicted"])
        n_cond_clamp = min(max(n_conditions, 1), 4)
        base_p_win   = base_rates[n_cond_clamp]

        adjustment = (setup_score - 0.50) * 0.20
        p_win      = float(np.clip(base_p_win + adjustment, 0.30, 0.85))

        rr          = trade_levels["risk_reward"]
        dollar_risk = trade_levels["dollar_risk"]
        dollar_rew  = trade_levels["dollar_reward"]

        # ── Expected Value ─────────────────────────────────────────────
        ev = p_win * dollar_rew - (1 - p_win) * dollar_risk

        # ── Break-even Win Rate ────────────────────────────────────────
        be_rate = 1 / (1 + rr)

        # ── Edge Ratio ────────────────────────────────────────────────
        edge = p_win - be_rate

        # ── Kelly Criterion ────────────────────────────────────────────
        kelly_full = (p_win * rr - (1 - p_win)) / rr if rr > 0 else 0
        kelly_half = float(np.clip(kelly_full / 2, 0, 0.25))

        # ── Single-Trade Sharpe Estimate ──────────────────────────────
        e_r   = p_win * rr - (1 - p_win)
        std_r = np.sqrt(p_win * (1 - p_win)) * (rr + 1)
        sharpe_single = e_r / std_r if std_r > 0 else 0.0

        # ── Confluence Count ──────────────────────────────────────────
        confluence = int(
            (layer2_conviction > 0.30) +
            (tas > 0.50)               +
            (entry_score > 0.25)       +
            (n_conditions >= 2)
        )

        return {
            "setup_score":       round(setup_score, 4),
            "p_win":             round(p_win, 4),
            "p_loss":            round(1 - p_win, 4),
            "expected_value":    round(ev, 4),
            "edge_vs_breakeven": round(edge, 4),
            "breakeven_rate":    round(be_rate, 4),
            "kelly_full":        round(kelly_full, 4),
            "kelly_half":        round(kelly_half, 4),
            "sharpe_single":     round(sharpe_single, 4),
            "confluence_count":  confluence,
            "dollar_risk":       dollar_risk,
            "dollar_reward":     dollar_rew,
            "rr_ratio":          rr,
        }


# =============================================================================
# MODULE 6: TRADE STATISTICS DASHBOARD (Pictorial)
# =============================================================================

class TradeStatsDashboard:
    """
    Renders a complete ASCII pictorial statistics panel.

    Sections:
        A. Trade Setup Card       — entry/SL/TP/size
        B. Price Level Diagram    — ASCII price ladder
        C. Multi-Timeframe Grid   — alignment matrix per TF
        D. Entry Condition Matrix — which conditions fired
        E. Probability & Stats    — win rate, EV, edge, Kelly, Sharpe
        F. Risk Breakdown         — dollar risk/reward breakdown
    """

    G  = "\033[92m"
    R  = "\033[91m"
    Y  = "\033[93m"
    B  = "\033[94m"
    C  = "\033[96m"
    M  = "\033[95m"
    BO = "\033[1m"
    DM = "\033[2m"
    RS = "\033[0m"
    W  = "\033[97m"

    def _bar(self, value: float, width: int = 25,
             color: str = None) -> str:
        """Render a filled progress bar."""
        value  = max(0.0, min(1.0, value))
        filled = int(value * width)
        empty  = width - filled
        bar    = "█" * filled + "░" * empty
        c      = color or (self.G if value > 0.6 else
                           self.Y if value > 0.35 else self.R)
        return f"{c}[{bar}]{self.RS} {value:.1%}"

    def _probability_gauge(self, p: float, width: int = 30) -> str:
        """Render probability gauge with needle."""
        pos    = int(p * width)
        gauge  = list("─" * width)
        if 0 <= pos < width:
            gauge[pos] = "▲"
        be_pos = int(0.472 * width)
        if 0 <= be_pos < width and gauge[be_pos] == "─":
            gauge[be_pos] = "│"
        color = self.G if p > 0.55 else (self.Y if p > 0.47 else self.R)
        label = f"{p:.1%}"
        return f"0% {color}{''.join(gauge)}{self.RS} 100%  {self.BO}{label}{self.RS}"

    def _price_ladder(
        self,
        entry:     float,
        sl:        float,
        tp:        float,
        current:   float,
        direction: str,
        n_levels:  int = 12
    ) -> List[str]:
        """Render ASCII price ladder with entry/SL/TP marked."""
        all_prices       = [entry, sl, tp, current]
        p_min, p_max     = min(all_prices), max(all_prices)
        p_range          = p_max - p_min
        if p_range < 1e-8:
            p_range = 0.001

        lines  = []
        step   = p_range / n_levels
        prices = [p_max - i * step for i in range(n_levels + 1)]

        for p in prices:
            dist = min(abs(p - entry), abs(p - sl),
                       abs(p - tp),   abs(p - current))

            if dist < step * 0.4:
                if abs(p - tp) < step * 0.4:
                    marker = f"{self.G}◆ TP  {p:.5f}{self.RS}"
                elif abs(p - entry) < step * 0.4:
                    marker = f"{self.B}● ENT {p:.5f}{self.RS}"
                elif abs(p - sl) < step * 0.4:
                    marker = f"{self.R}✖ SL  {p:.5f}{self.RS}"
                elif abs(p - current) < step * 0.4:
                    marker = f"{self.W}→ NOW {p:.5f}{self.RS}"
                else:
                    marker = f"  ·   {p:.5f}"
            else:
                marker = f"  ·   {self.DM}{p:.5f}{self.RS}"

            lines.append(f"    │ {marker}")

        return lines

    def _tf_alignment_grid(
        self,
        alignment_df:   pd.DataFrame,
        bias_direction: str
    ) -> List[str]:
        """Render multi-timeframe alignment matrix."""
        lines  = []
        last   = alignment_df.iloc[-1]
        tfs    = ["daily", "4h", "1h"]
        labels = {"daily": "Daily (D1)", "4h": "4H     ", "1h": "1H     "}

        for tf in tfs:
            if f"trend_{tf}" not in last.index:
                continue
            t_dir  = last.get(f"trend_{tf}", 0)
            agrees = last.get(f"agrees_{tf}", 0)
            adx    = last.get(f"adx_{tf}", 0)
            rsi    = last.get(f"rsi_{tf}", 50)

            dir_sym   = (f"{self.G}▲ BULL{self.RS}" if t_dir == 1
                         else f"{self.R}▼ BEAR{self.RS}")
            align_sym = (f"{self.G}✅ ALIGNED  {self.RS}" if agrees
                         else f"{self.R}❌ OPPOSING {self.RS}")
            adx_col   = (self.G if adx > 25 else
                         self.Y if adx > 15 else self.R)

            lines.append(
                f"    │ {labels[tf]}  {dir_sym}  {align_sym}  "
                f"ADX={adx_col}{adx:.1f}{self.RS}  RSI={rsi:.1f}"
            )
        return lines

    def _entry_conditions_matrix(self, entry_df: pd.DataFrame) -> List[str]:
        """Render entry condition fire status."""
        last  = entry_df.iloc[-1]
        lines = []

        conditions = [
            ("Regression Channel",
             bool(last.get("cond_regression", 0)),
             last.get("score_regression", 0),
             f"Position={last.get('reg_position', 0):.3f}"),
            ("RSI Extreme    ",
             bool(last.get("cond_rsi", 0)),
             last.get("score_rsi", 0),
             f"RSI={last.get('rsi_value', 50):.1f}"),
            ("VWAP Deviation ",
             bool(last.get("cond_vwap", 0)),
             last.get("score_vwap", 0),
             f"z={last.get('vwap_zscore', 0):.2f}sigma"),
            ("EMA Rejection  ",
             bool(last.get("cond_ema_rejection", 0)),
             last.get("score_ema_rejection", 0),
             "Price rejecting EMA"),
        ]

        for name, fired, score, detail in conditions:
            status = (f"{self.G}● FIRED  {self.RS}" if fired
                      else f"{self.Y}○ WAITING{self.RS}")
            bar    = self._bar(score, width=12)
            lines.append(
                f"    │ {name}  {status}  {bar}  "
                f"{self.DM}{detail}{self.RS}"
            )

        return lines

    # ------------------------------------------------------------------
    # MASTER RENDER
    # ------------------------------------------------------------------
    def render(
        self,
        trade_levels:  Dict,
        stats:         Dict,
        alignment_df:  pd.DataFrame,
        entry_df:      pd.DataFrame,
        layer2_output: Dict,
        regime:        str,
        timestamp:     pd.Timestamp,
        pair:          str = "GBPUSD",
    ) -> None:

        last_entry  = entry_df.dropna(subset=["entry_score"]).iloc[-1]
        last_align  = alignment_df.iloc[-1]
        direction   = trade_levels["direction"]
        entry_price = trade_levels["entry_price"]
        sl          = trade_levels["stop_loss"]
        tp          = trade_levels["take_profit"]

        # ── FIX: Safe current price lookup ───────────────────────────
        if "close" in entry_df.columns:
            current_px = float(entry_df["close"].iloc[-1])
        else:
            logger.warning(
                "[Dashboard] 'close' column missing from entry_df "
                "— falling back to entry_price as current_px"
            )
            current_px = entry_price
        # ─────────────────────────────────────────────────────────────

        sep = "═" * 72

        dir_col   = self.G if direction == "long" else self.R
        dir_arrow = "▲ LONG" if direction == "long" else "▼ SHORT"
        reg_col   = (self.G if regime == "trending"       else
                     self.C if regime == "mean_reverting" else
                     self.R if regime == "turbulent"      else self.Y)

        # ── HEADER ────────────────────────────────────────────────────
        print(f"\n{self.BO}{sep}{self.RS}")
        print(f"{self.BO}  LAYER 3 — TREND DETECTION & ENTRY TIMING{self.RS}")
        print(
            f"  Pair: {self.BO}{pair}{self.RS}  │  "
            f"Direction: {dir_col}{self.BO}{dir_arrow}{self.RS}  │  "
            f"Regime: {reg_col}{self.BO}{regime.upper()}{self.RS}  │  "
            f"Time: {timestamp}"
        )
        print(f"{self.BO}{sep}{self.RS}")

        # ── PANEL A: TRADE SETUP CARD ─────────────────────────────────
        print(f"\n  {self.BO}╔══ A. TRADE SETUP CARD ══════════════════════════════════════╗{self.RS}")
        print(f"  ║")
        print(f"  ║  Entry Price :  {self.B}{self.BO}{entry_price:.5f}{self.RS}")
        print(
            f"  ║  Stop Loss   :  {self.R}{self.BO}{sl:.5f}{self.RS}"
            f"  ({dir_col}"
            f"{'above' if direction == 'short' else 'below'} entry{self.RS},"
            f" {trade_levels['stop_pips']:.1f} pips)"
        )
        print(
            f"  ║  Take Profit :  {self.G}{self.BO}{tp:.5f}{self.RS}"
            f"  ({dir_col}"
            f"{'below' if direction == 'short' else 'above'} entry{self.RS},"
            f" {trade_levels['tp_pips']:.1f} pips)"
        )
        print(
            f"  ║  ATR Used    :  {trade_levels['atr_used']:.5f}"
            f"  × {trade_levels['k_atr']}  (regime multiplier)"
        )
        print(f"  ║  Spread Est. :  {trade_levels['spread_pips']} pips  (added to stop)")
        print(f"  ║")
        print(
            f"  ║  Lot Size    :  {self.BO}{trade_levels['lot_size']:.2f} lots{self.RS}"
            f"  ({trade_levels['lot_size'] * 100:.0f}k units)"
        )
        print(
            f"  ║  Dollar Risk :  {self.R}${trade_levels['dollar_risk']:.2f}{self.RS}"
            f"  (0.5% of ${5000:,})"
        )
        print(f"  ║  Dollar Rew. :  {self.G}${trade_levels['dollar_reward']:.2f}{self.RS}")
        print(f"  ║  R:R Ratio   :  1 : {trade_levels['risk_reward']:.3f}")
        print(f"  ╚{'═' * 62}╝")

        # ── PANEL B: PRICE LEVEL DIAGRAM ──────────────────────────────
        print(f"\n  {self.BO}╔══ B. PRICE LEVEL DIAGRAM ═══════════════════════════════════╗{self.RS}")
        print(f"  ║")
        ladder = self._price_ladder(entry_price, sl, tp, current_px, direction)
        for line in ladder:
            print(f"  {line}")
        print(f"  ║")
        print(
            f"  ║  {self.G}◆ TP{self.RS}=Take Profit  "
            f"{self.B}● ENT{self.RS}=Entry  "
            f"{self.R}✖ SL{self.RS}=Stop Loss  "
            f"{self.W}→ NOW{self.RS}=Current Price"
        )
        print(f"  ╚{'═' * 62}╝")

        # ── PANEL C: MULTI-TIMEFRAME ALIGNMENT ────────────────────────
        tas     = float(last_align.get("TAS", 0))
        tas_col = self.G if tas >= 0.80 else (self.Y if tas >= 0.50 else self.R)
        print(f"\n  {self.BO}╔══ C. MULTI-TIMEFRAME ALIGNMENT ════════════════════════════╗{self.RS}")
        print(f"  ║")
        print(
            f"  ║  Trend Alignment Score (TAS):  "
            f"{self.BO}{tas_col}{tas:.3f}{self.RS}  "
            f"{self._bar(tas, 20, tas_col)}"
        )
        print(
            f"  ║  Aligned TFs: "
            f"{int(last_align.get('n_aligned', 0))} / "
            f"{int(last_align.get('n_total_tfs', 3))}"
        )
        print(f"  ║")
        for line in self._tf_alignment_grid(alignment_df, direction):
            print(f"  {line}")
        print(f"  ╚{'═' * 62}╝")

        # ── PANEL D: ENTRY CONDITIONS MATRIX ─────────────────────────
        n_met   = int(last_entry.get("n_conditions_met", 0))
        e_score = float(last_entry.get("entry_score", 0))
        signal  = bool(last_entry.get("entry_signal", 0))
        print(f"\n  {self.BO}╔══ D. ENTRY CONDITIONS MATRIX ══════════════════════════════╗{self.RS}")
        print(f"  ║")
        print(
            f"  ║  Entry Score:  {self._bar(e_score, 20)}  "
            f"({n_met}/4 conditions fired)"
        )
        print(f"  ║  Entry Signal: {'✅ FIRE' if signal else '⏳ WAIT'}")
        print(f"  ║")
        for line in self._entry_conditions_matrix(entry_df):
            print(f"  {line}")
        print(f"  ╚{'═' * 62}╝")

        # ── PANEL E: PROBABILITY & STATISTICS ────────────────────────
        p_win  = stats["p_win"]
        ev     = stats["expected_value"]
        edge   = stats["edge_vs_breakeven"]
        pw_col = (self.G if p_win > 0.55 else
                  self.Y if p_win > 0.47 else self.R)
        ev_col = self.G if ev > 0 else self.R

        print(f"\n  {self.BO}╔══ E. PROBABILITY & STATISTICAL METRICS ════════════════════╗{self.RS}")
        print(f"  ║")
        print(f"  ║  ── Win Probability ──────────────────────────────────────")
        print(f"  ║")
        print(f"  ║  Estimated P(Win):    {self._probability_gauge(p_win, 28)}")
        print(
            f"  ║  Break-even P(Win):   "
            f"{self._probability_gauge(stats['breakeven_rate'], 28)}"
            f"  {self.DM}(│ marker){self.RS}"
        )
        print(f"  ║")
        print(
            f"  ║  P(Win)  = {pw_col}{self.BO}{p_win:.1%}{self.RS}    "
            f"P(Loss) = {self.R}{stats['p_loss']:.1%}{self.RS}"
        )
        print(
            f"  ║  Edge    = "
            f"{self.G if edge > 0 else self.R}{edge:+.1%}{self.RS}  "
            f"above break-even ({stats['breakeven_rate']:.1%})"
        )
        print(f"  ║")
        print(f"  ║  ── Expected Value ────────────────────────────────────────")
        print(f"  ║")
        print(f"  ║  EV per trade = P_win × Rew  -  P_loss × Risk")
        print(
            f"  ║             = {p_win:.3f} × ${stats['dollar_reward']:.2f}"
            f" - {stats['p_loss']:.3f} × ${stats['dollar_risk']:.2f}"
        )
        print(
            f"  ║             = {ev_col}{self.BO}${ev:+.4f}{self.RS}"
            f"  {'✅ POSITIVE EV' if ev > 0 else '❌ NEGATIVE EV'}"
        )
        print(f"  ║")
        print(f"  ║  ── Kelly Criterion ───────────────────────────────────────")
        print(f"  ║")
        print(
            f"  ║  Kelly Full  = {stats['kelly_full']:.4f}  "
            f"({stats['kelly_full'] * 100:.2f}% of capital)"
        )
        print(
            f"  ║  Kelly Half  = {self.G}{stats['kelly_half']:.4f}{self.RS}  "
            f"({stats['kelly_half'] * 100:.2f}% of capital)  ← recommended"
        )
        print(f"  ║")
        print(f"  ║  ── Sharpe & Confluence ────────────────────────────────────")
        print(f"  ║")
        sha_col = (self.G if stats["sharpe_single"] > 0.3 else
                   self.Y if stats["sharpe_single"] > 0   else self.R)
        print(f"  ║  Single-Trade Sharpe  = {sha_col}{stats['sharpe_single']:+.4f}{self.RS}")
        print(f"  ║  Confluence Count     = {stats['confluence_count']}/4 signals agree")
        print(f"  ║  Setup Score          = {self._bar(stats['setup_score'], 20)}")
        print(f"  ╚{'═' * 62}╝")

        # ── PANEL F: RISK BREAKDOWN ───────────────────────────────────
        print(f"\n  {self.BO}╔══ F. RISK BREAKDOWN ════════════════════════════════════════╗{self.RS}")
        print(f"  ║")
        print(f"  ║  Account Capital    :  ${5000:>10,.2f}")
        print(
            f"  ║  Risk Per Trade     :  "
            f"{self.R}${trade_levels['dollar_risk']:>10.2f}{self.RS}"
            f"  (0.50% of capital)"
        )
        print(
            f"  ║  Potential Reward   :  "
            f"{self.G}${trade_levels['dollar_reward']:>10.2f}{self.RS}"
            f"  (R:R = 1:{trade_levels['risk_reward']:.3f})"
        )
        print(f"  ║  Lot Size           :  {trade_levels['lot_size']:>10.2f} lots")
        print(f"  ║  Stop Distance      :  {trade_levels['stop_pips']:>10.1f} pips")
        print(f"  ║  TP Distance        :  {trade_levels['tp_pips']:>10.1f} pips")
        print(f"  ║")

        scenarios = [
            ("Best case (TP hit)",    trade_levels["dollar_reward"], True),
            ("Worst case (SL hit)", -trade_levels["dollar_risk"],    False),
            ("Breakeven",            0,                              None),
        ]
        print(f"  ║  P&L Scenarios:")
        for label, amount, is_good in scenarios:
            col  = (self.G if is_good is True  else
                    self.R if is_good is False else self.Y)
            sign = "+" if amount >= 0 else ""
            print(f"  ║    {label:<25}  {col}{sign}${abs(amount):.2f}{self.RS}")

        print(f"  ╚{'═' * 62}╝")

        # ── FINAL VERDICT ──────────────────────────────────────────────
        print(f"\n  {self.BO}{sep}{self.RS}")
        overall_ok = (
            signal and
            (tas >= 0.50) and
            (ev > 0) and
            (stats["confluence_count"] >= 2)
        )
        if overall_ok:
            print(f"  {self.G}{self.BO}  ✅✅ FULL ENTRY SIGNAL — ALL LAYERS CONFIRMED ✅✅{self.RS}")
        elif signal or tas >= 0.50:
            print(f"  {self.Y}{self.BO}  ⚠️  PARTIAL SIGNAL — PROCEED WITH CAUTION{self.RS}")
        else:
            print(f"  {self.R}{self.BO}  ❌  NO ENTRY — CONDITIONS NOT FULLY MET{self.RS}")

        print(f"  {self.BO}{sep}{self.RS}")
        print(
            f"  Pair: {self.BO}{pair}{self.RS}  "
            f"Entry: {self.B}{entry_price:.5f}{self.RS}  "
            f"SL: {self.R}{sl:.5f}{self.RS}  "
            f"TP: {self.G}{tp:.5f}{self.RS}  "
            f"Lots: {self.BO}{trade_levels['lot_size']:.2f}{self.RS}  "
            f"EV: {ev_col}${ev:+.4f}{self.RS}"
        )
        print(f"  {self.BO}{sep}{self.RS}\n")


# =============================================================================
# MODULE 7: LAYER 3 PIPELINE
# =============================================================================

class Layer3Pipeline:
    """Layer 3 end-to-end orchestrator."""

    def __init__(self):
        self.trend_detectors = {
            tf: TrendDetector(tf)
            for tf in ["daily", "4h", "1h"]
        }
        self.aligner     = MultiTimeframeAligner()
        self.entry_timer = EntryTimer(timeframe="1h")
        self.sl_calc     = StopLossCalculator()
        self.scorer      = StatisticalScorer()
        self.dashboard   = TradeStatsDashboard()

    def run(
        self,
        ohlc_data:       Dict[str, pd.DataFrame],
        bias_direction:  str,
        bias_conviction: float,
        regime:          str,
        pair:            str = "GBPUSD",
    ) -> Dict:
        """
        Run complete Layer 3 pipeline.

        Parameters
        ----------
        ohlc_data       : {"daily": df, "4h": df, "1h": df}
        bias_direction  : "long" or "short" (from Layer 2)
        bias_conviction : float [0,1] (from Layer 2)
        regime          : str (from Layer 1)
        pair            : currency pair name

        Returns dict with all computed outputs.
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"LAYER 3: TREND DETECTION — {pair} {bias_direction.upper()}")
        logger.info(f"{'=' * 60}")

        # ── Step 1: Compute trends per timeframe ─────────────────────
        trend_data = {}
        for tf, detector in self.trend_detectors.items():
            if tf in ohlc_data:
                trend_data[tf] = detector.compute(ohlc_data[tf])

        # ── Step 2: MTF Alignment ─────────────────────────────────────
        alignment_df = self.aligner.align(trend_data, bias_direction)

        # ── Step 3: Entry Timing (on 1H for precision) ────────────────
        entry_tf     = "1h" if "1h" in ohlc_data else "4h"
        entry_df_raw = ohlc_data[entry_tf].copy()
        entry_df     = self.entry_timer.compute_entry_signals(
            df             = entry_df_raw,
            trend_df       = trend_data.get(entry_tf, trend_data.get("daily")),
            rsi_series     = trend_data.get(
                                 entry_tf,
                                 trend_data.get("daily")
                             )["rsi"],
            bias_direction = bias_direction,
        )

        # ── Step 4: Stop Loss / TP / Position Size ────────────────────
        daily_trend  = trend_data["daily"]
        current_px   = float(ohlc_data["daily"]["close"].iloc[-1])
        atr_daily    = float(daily_trend["atr"].iloc[-1])

        trade_levels = self.sl_calc.compute(
            entry_price = current_px,
            atr         = atr_daily,
            direction   = bias_direction,
            regime      = regime,
            spread_pips = 1.5,
        )

        # ── Step 5: Statistical Scoring ───────────────────────────────
        last_align  = alignment_df.iloc[-1]
        last_entry  = entry_df.dropna(subset=["entry_score"]).iloc[-1]
        tas         = float(last_align.get("TAS", 0))
        entry_score = float(last_entry.get("entry_score", 0))
        n_cond      = int(last_entry.get("n_conditions_met", 0))

        stats = self.scorer.compute(
            layer2_conviction = bias_conviction,
            tas               = tas,
            entry_score       = entry_score,
            n_conditions      = n_cond,
            trade_levels      = trade_levels,
            regime            = regime,
        )

        # ── Step 6: Dashboard Render ──────────────────────────────────
        timestamp = ohlc_data["daily"].index[-1]
        self.dashboard.render(
            trade_levels  = trade_levels,
            stats         = stats,
            alignment_df  = alignment_df,
            entry_df      = entry_df,
            layer2_output = {},
            regime        = regime,
            timestamp     = timestamp,
            pair          = pair,
        )

        return {
            "trend_data":   trend_data,
            "alignment":    alignment_df,
            "entry":        entry_df,
            "trade_levels": trade_levels,
            "stats":        stats,
        }


# =============================================================================
# MODULE 8: MT5 INTEGRATION
# =============================================================================

def run_layer3_with_mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 not available.")
        return

    print("\n" + "=" * 72)
    print("  LAYER 3 — TREND DETECTION & ENTRY TIMING — MT5 LIVE")
    print("=" * 72)

    if not mt5.initialize():
        logger.error(f"MT5 init failed: {mt5.last_error()}")
        return
    print("✓ MT5 Connected")

    # ── Fetch OHLC data ────────────────────────────────────────────────
    tf_map = {
        "daily": (mt5.TIMEFRAME_D1, 1555),
        "4h":    (mt5.TIMEFRAME_H4, 4653),
        "1h":    (mt5.TIMEFRAME_H1, 6188),
    }
    pair = "GBPUSD"
    ohlc = {}

    for tf_name, (tf_mt5, n) in tf_map.items():
        rates = mt5.copy_rates_from_pos(pair, tf_mt5, 0, n)
        if rates is not None and len(rates) > 0:
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df.set_index("time", inplace=True)
            ohlc[tf_name] = df[["open", "high", "low", "close", "tick_volume"]].rename(
                columns={"tick_volume": "volume"}
            )
            print(f"  ✓ {tf_name.upper()}: {len(df)} bars")

    # Fetch triplet for Layer 2
    triplet_data = {}
    for sym in ["GBPUSD", "GBPJPY", "USDJPY"]:
        rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_D1, 0, 1555)
        if rates is not None:
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df.set_index("time", inplace=True)
            triplet_data[sym] = df[["open", "high", "low", "close"]]

    mt5.shutdown()
    print("✓ MT5 Disconnected\n")

    # ── Layer 1 Regime ─────────────────────────────────────────────────
    regime = "mean_reverting"
    try:
        from regimeDetector import RegimeDetectionPipeline
        daily_ohlc  = ohlc["daily"]
        weekly_ohlc = daily_ohlc.resample("W").agg(
            {"open": "first", "high": "max",
             "low": "min",   "close": "last", "volume": "sum"}
        ).dropna()
        rp = RegimeDetectionPipeline()
        rp.fit({"daily": daily_ohlc, "weekly": weekly_ohlc, "4h": ohlc["4h"]})
        ro = rp.predict_mtf(
            {"daily": daily_ohlc, "weekly": weekly_ohlc, "4h": ohlc["4h"]},
            primary_tf="daily"
        )
        regime = ro["regime_label"].iloc[-1]
        print(f"[Layer 1] Regime: {regime.upper()}")
    except Exception as e:
        print(f"[Layer 1] Fallback regime: {regime.upper()} ({e})")

    # ── Layer 2 Bias ───────────────────────────────────────────────────
    bias_direction  = "short"
    bias_conviction = 0.38
    try:
        from biasDetection import BiasDetectionPipeline
        if len(triplet_data) == 3:
            triplet_df = pd.DataFrame({
                "close_GBPUSD": triplet_data["GBPUSD"]["close"],
                "close_GBPJPY": triplet_data["GBPJPY"]["close"],
                "close_USDJPY": triplet_data["USDJPY"]["close"],
            }).dropna()
            regime_df = pd.DataFrame(
                {"regime_label": regime}, index=triplet_df.index
            )
            l2         = BiasDetectionPipeline(timeframe="daily", tune_kalman=False)
            l2_results = l2.run(triplet_df, regime_df)
            final      = l2_results["final"].dropna(subset=["trade_pair"]).iloc[-1]
            bias_direction  = str(final.get("trade_direction", "short"))
            bias_conviction = float(final.get("overall_conviction", 0.38))
            print(
                f"[Layer 2] Bias: {bias_direction.upper()} "
                f"conviction={bias_conviction:.1%}"
            )
    except Exception as e:
        print(
            f"[Layer 2] Using cached: {bias_direction.upper()} "
            f"conv={bias_conviction:.1%} ({e})"
        )

    # ── Layer 3 ────────────────────────────────────────────────────────
    pipeline = Layer3Pipeline()
    results  = pipeline.run(
        ohlc_data       = ohlc,
        bias_direction  = bias_direction,
        bias_conviction = bias_conviction,
        regime          = regime,
        pair            = pair,
    )
    return results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        import MetaTrader5
        results = run_layer3_with_mt5()
    except ImportError:
        logger.error("MT5 not available.")