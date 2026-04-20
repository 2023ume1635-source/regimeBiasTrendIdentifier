# =============================================================================
# LAYER 2: BIAS DETECTION SYSTEM — FULLY FIXED VERSION
# =============================================================================
# Fixes applied:
#   1. Layer 1 import — robust path resolution + sys.path injection
#   2. Neutral threshold — lowered from 0.20 to 0.08
#   3. Bias score gain — 2.5x multiplier before sigmoid
#   4. S_JPY scale — momentum on strength CHANGES not absolute levels
#   5. TCS — fixed tautology, now measures cross-pair agreement correctly
#   6. Output — clear, actionable, color-coded terminal display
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

# ── Robust Layer 1 import ──────────────────────────────────────────────────────
# Add script directory to path so regimeDetector.py is always found
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)


# =============================================================================
# MODULE 1: TRIANGULAR RESIDUAL ANALYZER
# =============================================================================

class TriangularResidualAnalyzer:
    """
    z_t = ln(GBPJPY_t) - ln(GBPUSD_t) - ln(USDJPY_t)

    Models z_t as OU process. Provides:
        - Normalized residual (z-score, expanding window)
        - OU parameters (theta, mu, sigma, half-life)
        - Residual signal: +1 (GBPJPY undervalued), -1 (overvalued), 0 (neutral)
    """

    SIGNAL_THRESHOLD = 1.5     # sigma deviations to trigger residual signal

    def __init__(self, estimation_window: int = 120):
        self.estimation_window = estimation_window

    def compute_residual(self, df: pd.DataFrame) -> pd.Series:
        """z_t = ln(GBPJPY) - ln(GBPUSD) - ln(USDJPY)"""
        return (
            np.log(df["close_GBPJPY"]) -
            np.log(df["close_GBPUSD"]) -
            np.log(df["close_USDJPY"])
        )

    @staticmethod
    def fit_ou_params(z: np.ndarray, dt: float = 1.0) -> Dict[str, float]:
        """OLS on Δz_t = a + b*z_{t-1} + ε_t  →  θ = -b/dt"""
        z = z[~np.isnan(z)]
        if len(z) < 10:
            return {"theta": np.nan, "mu": 0.0, "sigma": np.nan,
                    "half_life": np.nan, "r_squared": np.nan}
        dz    = np.diff(z)
        z_lag = z[:-1]
        X     = np.column_stack([np.ones(len(z_lag)), z_lag])
        try:
            coeffs, _, _, _ = np.linalg.lstsq(X, dz, rcond=None)
        except np.linalg.LinAlgError:
            return {"theta": np.nan, "mu": 0.0, "sigma": np.nan,
                    "half_life": np.nan, "r_squared": np.nan}

        a, b     = coeffs[0], coeffs[1]
        theta    = max(-b / dt, 1e-6)
        mu       = -a / b if abs(b) > 1e-10 else 0.0
        eps      = dz - (a + b * z_lag)
        sigma    = np.std(eps) / np.sqrt(dt)
        half_life= np.log(2) / theta
        ss_res   = np.sum(eps ** 2)
        ss_tot   = np.sum((dz - dz.mean()) ** 2)
        r2       = 1.0 - ss_res / ss_tot if ss_tot > 1e-10 else 0.0

        return {"theta": theta, "mu": mu, "sigma": sigma,
                "half_life": half_life, "r_squared": r2}

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("[TriResidual] Computing triangular residual...")
        z_raw = self.compute_residual(df)
        w     = self.estimation_window

        # Rolling OU params
        ou_records = []
        for t in range(len(z_raw)):
            if t < w:
                ou_records.append({"theta": np.nan, "mu": 0.0,
                                   "sigma": np.nan, "half_life": np.nan,
                                   "r_squared": np.nan})
            else:
                ou_records.append(self.fit_ou_params(z_raw.values[t-w:t]))
        ou_df = pd.DataFrame(ou_records, index=z_raw.index)

        # Expanding z-score (causal)
        z_mean = z_raw.expanding(min_periods=w).mean()
        z_std  = z_raw.expanding(min_periods=w).std()
        z_norm = ((z_raw - z_mean) / z_std.replace(0, np.nan)).clip(-5, 5)

        signal = pd.Series(0.0, index=z_raw.index)
        signal[z_norm >  self.SIGNAL_THRESHOLD] = -1.0
        signal[z_norm < -self.SIGNAL_THRESHOLD] =  1.0

        result = pd.DataFrame({
            "z_raw":            z_raw,
            "z_normalized":     z_norm,
            "ou_theta":         ou_df["theta"],
            "ou_mu":            ou_df["mu"],
            "ou_sigma":         ou_df["sigma"],
            "ou_half_life":     ou_df["half_life"],
            "residual_signal":  signal,
            "residual_magnitude": z_norm.abs(),
        })

        active = (signal != 0).sum()
        logger.info(f"[TriResidual] Done. "
                    f"Mean |z|={z_norm.abs().mean():.3f}, "
                    f"Active signals: {active}/{len(signal)}")
        return result


# =============================================================================
# MODULE 2: KALMAN FILTER — DYNAMIC CURRENCY STRENGTH
# =============================================================================

class KalmanCurrencyStrength:
    """
    Estimates S_GBP(t) and S_JPY(t) with USD = 0 as numeraire.

    FIX vs previous version:
        Momentum is computed on CHANGES in strength (Δs_t = s_t - s_{t-1})
        NOT on absolute levels. This removes the JPY level offset problem
        (S_JPY ≈ -5 due to log-price scale) and makes momentum comparable
        across currencies.

    Observation matrix H (3 pairs × 2 states [GBP, JPY]):
        GBPUSD = S_GBP          → [+1,  0]
        GBPJPY = S_GBP - S_JPY  → [+1, -1]
        USDJPY = -S_JPY         → [ 0, -1]
    """

    H = np.array([
        [+1.0,  0.0],
        [+1.0, -1.0],
        [ 0.0, -1.0],
    ])

    def __init__(self, process_noise: float = 1e-4, obs_noise: float = 1e-3):
        self.q = process_noise
        self.r = obs_noise

    def filter(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Run Kalman filter. Returns absolute strengths AND bar-to-bar changes.
        Changes are used for momentum computation (fixes scale bug).
        """
        logger.info("[KalmanStrength] Running Kalman filter...")

        Y = np.column_stack([
            np.log(df["close_GBPUSD"].values),
            np.log(df["close_GBPJPY"].values),
            np.log(df["close_USDJPY"].values),
        ])
        T  = len(Y)
        H  = self.H
        Q  = self.q * np.eye(2)
        R  = self.r * np.eye(3)

        S_abs    = np.zeros((T, 2))   # absolute strength [S_GBP, S_JPY]
        S_change = np.zeros((T, 2))   # bar-to-bar change ΔS_GBP, ΔS_JPY
        P_var    = np.zeros((T, 2))
        innovations = np.zeros((T, 3))

        s_hat = np.zeros(2)
        P     = 10.0 * np.eye(2)
        s_prev = np.zeros(2)

        for t in range(T):
            y_t = Y[t]
            if np.any(np.isnan(y_t)):
                S_abs[t]    = s_hat
                S_change[t] = np.zeros(2)
                P_var[t]    = np.diag(P)
                continue

            # PREDICT
            s_pred = s_hat
            P_pred = P + Q

            # INNOVATION
            nu = y_t - H @ s_pred
            S  = H @ P_pred @ H.T + R

            # UPDATE
            K     = P_pred @ H.T @ np.linalg.inv(S)
            s_hat = s_pred + K @ nu
            P     = (np.eye(2) - K @ H) @ P_pred
            P     = (P + P.T) / 2.0  # symmetrize

            # Store absolute and change
            S_abs[t]    = s_hat
            S_change[t] = s_hat - s_prev   # ← KEY FIX: momentum on changes
            P_var[t]    = np.diag(P)
            innovations[t] = nu
            s_prev      = s_hat.copy()

        result = pd.DataFrame({
            # Absolute strength (informational only)
            "S_GBP_abs":   S_abs[:, 0],
            "S_JPY_abs":   S_abs[:, 1],
            # Bar-to-bar changes (used for momentum — no scale bias)
            "S_GBP":       S_change[:, 0],  # ← renamed: momentum uses these
            "S_JPY":       S_change[:, 1],
            "P_GBP_var":   P_var[:, 0],
            "P_JPY_var":   P_var[:, 1],
            "innov_GBPUSD": innovations[:, 0],
            "innov_GBPJPY": innovations[:, 1],
            "innov_USDJPY": innovations[:, 2],
        }, index=df.index)

        logger.info(
            f"[KalmanStrength] Done. "
            f"S_GBP_abs range: [{S_abs[:,0].min():.4f}, {S_abs[:,0].max():.4f}] "
            f"(absolute, JPY scale-offset is expected and harmless)\n"
            f"                 "
            f"ΔS_GBP range: [{S_change[:,0].min():.5f}, {S_change[:,0].max():.5f}] "
            f"(changes — used for momentum)"
        )
        return result

    def tune_noise_params(self, df: pd.DataFrame) -> Tuple[float, float]:
        """Grid search for optimal (q, r) by maximizing filter log-likelihood."""
        logger.info("[KalmanStrength] Tuning noise parameters via grid search...")
        Y = np.column_stack([
            np.log(df["close_GBPUSD"].values),
            np.log(df["close_GBPJPY"].values),
            np.log(df["close_USDJPY"].values),
        ])
        Y = Y[~np.any(np.isnan(Y), axis=1)]

        q_grid = [1e-5, 1e-4, 5e-4, 1e-3, 5e-3]
        r_grid = [1e-4, 1e-3, 5e-3, 1e-2, 5e-2]
        best_q, best_r, best_ll = self.q, self.r, -np.inf

        for q in q_grid:
            for r in r_grid:
                ll = self._log_likelihood(Y, q, r)
                if ll > best_ll:
                    best_ll, best_q, best_r = ll, q, r

        logger.info(f"[KalmanStrength] Best: q={best_q:.2e}, r={best_r:.2e}, LL={best_ll:.4f}")
        self.q, self.r = best_q, best_r
        return best_q, best_r

    def _log_likelihood(self, Y: np.ndarray, q: float, r: float) -> float:
        H, Q, R = self.H, q * np.eye(2), r * np.eye(3)
        s_hat, P = np.zeros(2), 10.0 * np.eye(2)
        ll = 0.0
        for y_t in Y:
            P_pred = P + Q
            nu     = y_t - H @ s_hat
            S      = H @ P_pred @ H.T + R
            sign, logdet = np.linalg.slogdet(S)
            if sign <= 0:
                return -np.inf
            ll    -= 0.5 * (3 * np.log(2*np.pi) + logdet + nu @ np.linalg.solve(S, nu))
            K      = P_pred @ H.T @ np.linalg.inv(S)
            s_hat  = s_hat + K @ nu
            P      = (np.eye(2) - K @ H) @ P_pred
            P      = (P + P.T) / 2.0
        return ll / len(Y)


# =============================================================================
# MODULE 3: CURRENCY MOMENTUM
# =============================================================================

class CurrencyMomentum:
    """
    Multi-horizon momentum on Kalman strength CHANGES (not absolute levels).

    Because S_GBP and S_JPY are now bar-to-bar changes (ΔS), cumulative
    momentum over n bars = sum of last n changes = S_abs[t] - S_abs[t-n].
    This is equivalent to the absolute-level lookback but without the
    JPY offset problem.

    Windows:
        Daily: short=5, medium=20, long=60
        4H:    short=6, medium=24, long=72
        1H:    short=4, medium=24, long=48

    Weights: α=[0.50, 0.35, 0.15]  (short dominates)
    """

    WEIGHTS = {"short": 0.50, "medium": 0.35, "long": 0.15}
    MOMENTUM_WINDOWS = {
        "daily": {"short": 5,  "medium": 20, "long": 60},
        "4h":    {"short": 6,  "medium": 24, "long": 72},
        "1h":    {"short": 4,  "medium": 24, "long": 48},
    }
    # Gain multiplier applied before converting score to probability
    # sigmoid(raw_score * SCORE_GAIN) produces meaningful probabilities
    SCORE_GAIN = 2.5   # FIX: amplify before sigmoid

    def __init__(self, timeframe: str = "daily"):
        assert timeframe in self.MOMENTUM_WINDOWS
        self.tf      = timeframe
        self.windows = self.MOMENTUM_WINDOWS[timeframe]

    def compute(self, strength_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute multi-horizon momentum scores.
        Uses cumulative sum of ΔS to get lookback momentum.
        """
        logger.info(f"[CurrencyMomentum] Computing momentum ({self.tf})...")
        result = pd.DataFrame(index=strength_df.index)

        for ccy in ["GBP", "JPY"]:
            ds   = strength_df[f"S_{ccy}"]          # bar-to-bar changes
            s_abs = strength_df[f"S_{ccy}_abs"]     # absolute for display

            norm_scores = {}
            for horizon, n in self.windows.items():
                # Cumulative momentum = sum of last n changes = equivalent to
                # s_abs[t] - s_abs[t-n] but without level offset problem
                raw_m = ds.rolling(n).sum()
                result[f"M_raw_{ccy}_{horizon}"] = raw_m

                # Expanding z-score normalization (causal)
                mu    = raw_m.expanding(min_periods=30).mean()
                sigma = raw_m.expanding(min_periods=30).std()
                norm  = ((raw_m - mu) / sigma.replace(0, np.nan)).clip(-3, 3)
                norm_scores[horizon] = norm
                result[f"M_norm_{ccy}_{horizon}"] = norm

            # Combined score (weighted average of normalized horizons)
            raw_combined = (
                self.WEIGHTS["short"]  * norm_scores["short"].fillna(0) +
                self.WEIGHTS["medium"] * norm_scores["medium"].fillna(0) +
                self.WEIGHTS["long"]   * norm_scores["long"].fillna(0)
            )

            # Apply gain multiplier BEFORE storing
            # This makes sigmoid(score) produce values clearly above/below 0.5
            result[f"momentum_score_{ccy}"]        = raw_combined * self.SCORE_GAIN
            result[f"momentum_score_{ccy}_raw"]    = raw_combined
            result[f"S_{ccy}_abs"]                 = s_abs

        # Relative strength: positive = GBP stronger than JPY
        result["relative_strength_GBP_vs_JPY"] = (
            result["momentum_score_GBP"] - result["momentum_score_JPY"]
        )

        logger.info("[CurrencyMomentum] Done.")
        return result


# =============================================================================
# MODULE 4: BIAS DETECTOR
# =============================================================================

class BiasDetector:
    """
    Converts currency momentum scores into directional bias probabilities.

    FIXES vs previous version:
      1. NEUTRAL_THRESHOLD lowered: 0.20 → 0.08
         (p_long > 0.58 to get LONG signal — achievable with real scores)
      2. Score gain applied in CurrencyMomentum — sigmoid now produces
         clear signals (>0.70) for meaningful momentum
      3. TCS tautology fixed:
         OLD: compared derived_score vs (score_A + score_B) — always identical
         NEW: compares SIGN agreement between GBPUSD and USDJPY signals,
              then checks if GBPJPY direction is consistent with both

    Anti-double-counting:
      Basis pairs: GBPUSD, USDJPY (independent signals)
      Derived pair: GBPJPY = f(GBPUSD, USDJPY) — never independent signal
    """

    NEUTRAL_THRESHOLD = 0.08   # FIX: was 0.20 (too strict)

    def compute_pair_bias(
        self,
        momentum_df: pd.DataFrame,
        residual_df: pd.DataFrame,
    ) -> pd.DataFrame:
        logger.info("[BiasDetector] Computing directional bias...")
        result = pd.DataFrame(index=momentum_df.index)

        # ── BASIS PAIR 1: GBPUSD ─────────────────────────────────────
        # Long GBPUSD → GBP strong (positive GBP momentum)
        score_gbpusd = momentum_df["momentum_score_GBP"]
        result = self._add_pair_bias(result, score_gbpusd, "GBPUSD")

        # ── BASIS PAIR 2: USDJPY ─────────────────────────────────────
        # Long USDJPY → USD strong vs JPY → JPY weakening
        # Since USD=0 (numeraire): long USDJPY = negative JPY momentum
        score_usdjpy = -momentum_df["momentum_score_JPY"]
        result = self._add_pair_bias(result, score_usdjpy, "USDJPY")

        # ── DERIVED PAIR: GBPJPY ─────────────────────────────────────
        # GBPJPY = GBPUSD × USDJPY → Long = GBP strong AND JPY weak
        # Score = GBP momentum - JPY momentum
        score_gbpjpy = (
            momentum_df["momentum_score_GBP"] -
            momentum_df["momentum_score_JPY"]
        )
        result = self._add_pair_bias(result, score_gbpjpy, "GBPJPY")
        result["GBPJPY_is_derived"] = True

        # ── GBPJPY BLENDED with triangular residual ───────────────────
        z_signal = residual_df["residual_signal"].reindex(momentum_df.index, fill_value=0)
        z_mag    = residual_df["residual_magnitude"].reindex(
            momentum_df.index, fill_value=0).clip(0, 3) / 3.0
        residual_adj  = z_signal * z_mag * 0.30
        score_blended = score_gbpjpy + residual_adj
        result = self._add_pair_bias(result, score_blended, "GBPJPY_blended")

        # ── CURRENCY RANKINGS ─────────────────────────────────────────
        result["dominant_currency"] = self._rank_currencies(
            momentum_df, "max")
        result["weakest_currency"]  = self._rank_currencies(
            momentum_df, "min")

        # ── FIXED TCS: Cross-pair sign agreement ─────────────────────
        # TCS measures whether GBPUSD and USDJPY signals point in
        # directions consistent with GBPJPY.
        # If GBPUSD=LONG and USDJPY=LONG → GBPJPY should be LONG → consistent
        # If GBPUSD=LONG and USDJPY=SHORT → GBPJPY ambiguous → inconsistent
        result["triangular_consistency"] = self._fixed_tcs(result)

        logger.info("[BiasDetector] Done.")
        return result

    def _add_pair_bias(
        self, df: pd.DataFrame, score: pd.Series, pair: str
    ) -> pd.DataFrame:
        """Convert score to directional signal via sigmoid."""
        p_long  = 1.0 / (1.0 + np.exp(-score))
        p_short = 1.0 - p_long
        margin  = (p_long - 0.5).abs()

        direction = pd.Series("neutral", index=score.index)
        direction[p_long  > 0.5 + self.NEUTRAL_THRESHOLD] = "long"
        direction[p_short > 0.5 + self.NEUTRAL_THRESHOLD] = "short"

        # Bias strength: how far are we from 50/50?
        strength = (margin / 0.5).clip(0, 1)

        df[f"{pair}_bias_score"]      = score
        df[f"{pair}_bias_prob_long"]  = p_long
        df[f"{pair}_bias_prob_short"] = p_short
        df[f"{pair}_bias_direction"]  = direction
        df[f"{pair}_bias_strength"]   = strength
        return df

    def _rank_currencies(self, momentum_df: pd.DataFrame, method: str) -> pd.Series:
        """Rank GBP, JPY, USD (=0) by momentum score."""
        scores = pd.DataFrame({
            "GBP": momentum_df["momentum_score_GBP"],
            "JPY": momentum_df["momentum_score_JPY"],
            "USD": 0.0,
        })
        return scores.idxmax(axis=1) if method == "max" else scores.idxmin(axis=1)

    def _fixed_tcs(self, bias_df: pd.DataFrame) -> pd.Series:
        """
        FIXED Triangular Consistency Score.

        Logic:
          +1 = GBPUSD and USDJPY both agree on GBPJPY direction
          0  = one or both signals are neutral (uncertain)
          -1 = GBPUSD and USDJPY imply opposite GBPJPY directions

        Computation:
          sign_gbpusd = +1 (long), -1 (short), 0 (neutral)
          sign_usdjpy = +1 (long), -1 (short), 0 (neutral)
          implied_gbpjpy_sign = sign_gbpusd * sign_usdjpy
            (+1*+1 = +1 = long GBPJPY, -1*+1 = -1 = short GBPJPY, etc.)
          actual_gbpjpy_sign = sign of GBPJPY bias score
          TCS = agreement between implied and actual
        """
        def to_sign(direction_series):
            return direction_series.map(
                {"long": 1.0, "short": -1.0, "neutral": 0.0}
            ).fillna(0.0)

        sg = to_sign(bias_df["GBPUSD_bias_direction"])
        su = to_sign(bias_df["USDJPY_bias_direction"])
        sj = to_sign(bias_df["GBPJPY_bias_direction"])

        # What GBPJPY direction do GBPUSD + USDJPY imply together?
        implied = sg * su   # +1 if both same direction, -1 if opposite, 0 if either neutral

        # Agreement between implied and actual GBPJPY direction
        agreement = (implied * sj)

        # Rescale to [0, 1]
        tcs = (agreement + 1.0) / 2.0
        # Where both signals are neutral, TCS = 0.5 (uncertain, not consistent)
        neutral_mask = (implied == 0)
        tcs[neutral_mask] = 0.5
        return tcs


# =============================================================================
# MODULE 5: REGIME-CONDITIONED BIAS
# =============================================================================

class RegimeConditionedBias:
    """
    Scales and inverts bias signals based on the current regime from Layer 1.

    Multipliers:
        Trending      → 1.00  (momentum fully reliable)
        Mean-Reverting→ 0.60  (fade the bias — prices revert)
        Turbulent     → 0.20  (suppress — unreliable)
        Conflicted    → 0.00  (block all signals)
    """

    REGIME_MULTIPLIERS = {
        "trending":       1.00,
        "mean_reverting": 0.60,
        "turbulent":      0.20,
        "conflicted":     0.00,
    }
    FADE_REGIMES = {"mean_reverting"}

    def apply(
        self,
        bias_df: pd.DataFrame,
        regime_df: pd.DataFrame,
    ) -> pd.DataFrame:
        logger.info("[RegimeBias] Applying regime conditioning...")

        # Robust alignment: forward-fill regime to match bias index
        common_idx   = bias_df.index
        regime_series = (
            regime_df["regime_label"]
            .reindex(common_idx, method="ffill")
            .fillna("conflicted")
        )

        multipliers  = regime_series.map(self.REGIME_MULTIPLIERS).fillna(0.0)
        bias_out     = bias_df.copy()
        bias_out["regime_multiplier"] = multipliers
        bias_out["regime_label"]      = regime_series

        pairs = ["GBPUSD", "USDJPY", "GBPJPY_blended"]
        for pair in pairs:
            score_col = f"{pair}_bias_score"
            dir_col   = f"{pair}_bias_direction"
            if score_col not in bias_out.columns:
                continue

            raw_score = bias_out[score_col].copy()
            raw_dir   = bias_out[dir_col].copy()

            # In mean-reverting regime → fade (invert) direction
            fade_mask    = regime_series.isin(self.FADE_REGIMES)
            inverted_dir = raw_dir.map(
                {"long": "short", "short": "long", "neutral": "neutral"}
            )
            final_dir = raw_dir.copy()
            final_dir[fade_mask] = inverted_dir[fade_mask]

            # Scale score by regime multiplier; invert in fade regimes
            adj_score = raw_score * multipliers
            adj_score[fade_mask] *= -1.0

            bias_out[f"adjusted_score_{pair}"] = adj_score
            bias_out[f"final_direction_{pair}"] = final_dir

            # Block neutral where multiplier = 0
            block_mask = multipliers < 0.05
            bias_out.loc[block_mask, f"final_direction_{pair}"] = "neutral"

        bias_out["trade_allowed"] = (multipliers >= 0.20)

        active = bias_out["trade_allowed"].sum()
        logger.info(f"[RegimeBias] Done. Trade allowed: {active}/{len(bias_out)} bars")
        return bias_out


# =============================================================================
# MODULE 6: TRIANGULAR CONSISTENCY ENFORCER
# =============================================================================

class TriangularConsistencyEnforcer:
    """
    Final gate enforcing anti-double-counting and selecting best trade.

    TCS thresholds:
        > 0.65 → High conviction — proceed
        0.35-0.65 → Medium conviction — allow with reduced size
        < 0.35 → Low conviction — suppress GBPJPY signal
    """

    TCS_HIGH = 0.65
    TCS_LOW  = 0.35

    def enforce(self, bias_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("[TriConsistency] Enforcing triangular consistency...")
        result = pd.DataFrame(index=bias_df.index)

        gbpusd_dir = bias_df.get("final_direction_GBPUSD",
                                  pd.Series("neutral", index=bias_df.index))
        usdjpy_dir = bias_df.get("final_direction_USDJPY",
                                  pd.Series("neutral", index=bias_df.index))
        gbpjpy_dir = bias_df.get("final_direction_GBPJPY_blended",
                                  pd.Series("neutral", index=bias_df.index))
        tcs = bias_df.get("triangular_consistency",
                           pd.Series(0.5, index=bias_df.index))
        mult = bias_df.get("regime_multiplier",
                            pd.Series(1.0, index=bias_df.index))

        # BASIS signals (always kept as-is)
        result["signal_GBPUSD"] = gbpusd_dir
        result["signal_USDJPY"] = usdjpy_dir

        # DERIVED GBPJPY — suppress if TCS too low
        gbpjpy_final = gbpjpy_dir.copy()
        gbpjpy_final[tcs < self.TCS_LOW] = "neutral"
        result["signal_GBPJPY"]     = gbpjpy_final
        result["GBPJPY_suppressed"] = (tcs < self.TCS_LOW)

        # Conviction scores
        result["conviction_GBPUSD"] = (
            bias_df.get("GBPUSD_bias_strength",
                         pd.Series(0.0, index=bias_df.index)) * mult
        ).clip(0, 1)
        result["conviction_USDJPY"] = (
            bias_df.get("USDJPY_bias_strength",
                         pd.Series(0.0, index=bias_df.index)) * mult
        ).clip(0, 1)
        result["conviction_GBPJPY"] = (
            bias_df.get("GBPJPY_blended_bias_strength",
                         pd.Series(0.0, index=bias_df.index)) * mult * tcs
        ).clip(0, 1)
        result["tcs"] = tcs

        # Best trade selection
        rows = []
        for idx in result.index:
            row = result.loc[idx]
            ta  = bias_df.loc[idx, "trade_allowed"] \
                  if "trade_allowed" in bias_df.columns else True
            rows.append(
                self._select_best_trade(
                    row["signal_GBPUSD"], row["conviction_GBPUSD"],
                    row["signal_USDJPY"], row["conviction_USDJPY"],
                    row["signal_GBPJPY"], row["conviction_GBPJPY"],
                    bool(ta)
                )
            )
        pairs_out, dirs_out, convs_out = zip(*rows)
        result["trade_pair"]        = pairs_out
        result["trade_direction"]   = dirs_out
        result["overall_conviction"]= convs_out

        trade_dist = pd.Series(pairs_out).value_counts().to_dict()
        logger.info(f"[TriConsistency] Trade distribution: {trade_dist}")
        return result

    def _select_best_trade(
        self,
        sg: str, cg: float,
        su: str, cu: float,
        sj: str, cj: float,
        allowed: bool
    ) -> Tuple[str, str, float]:
        if not allowed:
            return ("none", "neutral", 0.0)
        candidates = []
        if sg != "neutral": candidates.append(("GBPUSD", sg, float(cg)))
        if su != "neutral": candidates.append(("USDJPY", su, float(cu)))
        if sj != "neutral": candidates.append(("GBPJPY", sj, float(cj)))
        if not candidates:
            return ("none", "neutral", 0.0)
        return max(candidates, key=lambda x: x[2])


# =============================================================================
# MODULE 7: OUTPUT FORMATTER
# =============================================================================

class OutputFormatter:
    """
    Produces clear, structured terminal output for the current bar.
    Color-coded and self-explanatory.
    """

    # ANSI colors
    GREEN  = "\033[92m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    BLUE   = "\033[94m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
    DIM    = "\033[2m"

    def direction_colored(self, direction: str) -> str:
        if direction == "long":
            return f"{self.GREEN}▲ LONG{self.RESET}"
        elif direction == "short":
            return f"{self.RED}▼ SHORT{self.RESET}"
        else:
            return f"{self.YELLOW}─ NEUTRAL{self.RESET}"

    def conviction_bar(self, value: float, width: int = 20) -> str:
        filled = int(value * width)
        bar    = "█" * filled + "░" * (width - filled)
        color  = self.GREEN if value > 0.6 else (
                 self.YELLOW if value > 0.3 else self.RED)
        return f"{color}[{bar}]{self.RESET} {value:.1%}"

    def print_full_report(
        self,
        all_results: Dict,
        regime_df: pd.DataFrame,
        timestamp: pd.Timestamp
    ) -> None:
        final    = all_results["final"]
        strength = all_results["strength"]
        momentum = all_results["momentum"]
        residual = all_results["residual"]
        bias     = all_results["bias"]
        rg_bias  = all_results["regime_bias"]

        # Get last valid row
        last_f  = final.dropna(subset=["trade_pair"]).iloc[-1]
        last_s  = strength.dropna().iloc[-1]
        last_m  = momentum.dropna().iloc[-1]
        last_r  = residual.dropna().iloc[-1]
        last_b  = bias.dropna().iloc[-1]
        last_rg = rg_bias.dropna().iloc[-1]

        regime  = str(last_rg.get("regime_label", "unknown")).upper()
        mult    = float(last_rg.get("regime_multiplier", 0))

        sep  = "═" * 70
        sep2 = "─" * 70

        print(f"\n{self.BOLD}{sep}{self.RESET}")
        print(f"{self.BOLD}  LAYER 2 OUTPUT — BIAS DETECTION REPORT{self.RESET}")
        print(f"  Timestamp: {timestamp}")
        print(f"{self.BOLD}{sep}{self.RESET}")

        # ── REGIME STATUS ──────────────────────────────────────────────
        regime_color = (self.GREEN if "TREND" in regime else
                        self.CYAN  if "MEAN"  in regime else
                        self.RED   if "TURB"  in regime else self.YELLOW)
        print(f"\n{self.BOLD}  REGIME (from Layer 1){self.RESET}")
        print(f"  {sep2}")
        print(f"  Status:      {regime_color}{self.BOLD}{regime}{self.RESET}")
        print(f"  Multiplier:  {mult:.2f}x  "
              f"{'(full signal)' if mult==1.0 else '(faded)' if mult==0.6 else '(suppressed)'}")
        print(f"  Trade Gate:  {'✅ OPEN' if last_rg.get('trade_allowed') else '🚫 CLOSED'}")

        # ── CURRENCY STRENGTH ──────────────────────────────────────────
        print(f"\n{self.BOLD}  CURRENCY STRENGTH (Kalman Filter){self.RESET}")
        print(f"  {sep2}")
        s_gbp     = float(last_s["S_GBP_abs"])
        s_jpy     = float(last_s["S_JPY_abs"])
        gbp_vs_jpy= "GBP" if s_gbp > s_jpy else "JPY"
        gbp_vs_usd= "GBP" if s_gbp > 0 else "USD"
        jpy_vs_usd= "USD" if s_jpy < 0 else "JPY"

        print(f"  S_GBP:  {s_gbp:+.6f}  →  {gbp_vs_usd} STRONGER vs USD")
        print(f"  S_USD:   0.000000  (numeraire — fixed)")
        print(f"  S_JPY:  {s_jpy:+.6f}  →  {jpy_vs_usd} STRONGER vs USD")
        print(f"  GBP vs JPY: {self.BOLD}{gbp_vs_jpy} STRONGER{self.RESET}")
        print(f"  Dominant: {self.GREEN}{last_b['dominant_currency']}{self.RESET}  "
              f"Weakest: {self.RED}{last_b['weakest_currency']}{self.RESET}")

        # ── MOMENTUM SCORES ────────────────────────────────────────────
        print(f"\n{self.BOLD}  MULTI-HORIZON MOMENTUM SCORES{self.RESET}")
        print(f"  {sep2}")

        for ccy in ["GBP", "JPY"]:
            score = float(last_m[f"momentum_score_{ccy}"])
            raw   = float(last_m.get(f"momentum_score_{ccy}_raw", score))
            s_bar = float(last_m.get(f"M_norm_{ccy}_short", 0))
            m_bar = float(last_m.get(f"M_norm_{ccy}_medium", 0))
            l_bar = float(last_m.get(f"M_norm_{ccy}_long", 0))
            color = self.GREEN if score > 0.2 else (
                    self.RED   if score < -0.2 else self.YELLOW)
            print(f"  {ccy}:  {color}{score:+.4f}{self.RESET}  "
                  f"(Short={s_bar:+.3f} | Med={m_bar:+.3f} | Long={l_bar:+.3f})")
        print(f"  USD:   0.0000  (numeraire)")

        # ── TRIANGULAR RESIDUAL ────────────────────────────────────────
        print(f"\n{self.BOLD}  TRIANGULAR RESIDUAL (No-Arbitrage Check){self.RESET}")
        print(f"  {sep2}")
        z_raw  = float(last_r["z_raw"])
        z_norm = float(last_r["z_normalized"])
        theta  = float(last_r["ou_theta"])
        hl     = float(last_r["ou_half_life"])
        rsig   = int(last_r["residual_signal"])
        z_color= self.RED if abs(z_norm) > 1.5 else (
                 self.YELLOW if abs(z_norm) > 1.0 else self.GREEN)

        print(f"  z_raw:        {z_raw:.6f}")
        print(f"  z_normalized: {z_color}{z_norm:+.3f}σ{self.RESET}  "
              f"({'OVERVALUED — lean Short GBPJPY' if rsig == -1 else 'UNDERVALUED — lean Long GBPJPY' if rsig == 1 else 'WITHIN BOUNDS'})")
        print(f"  OU theta:     {theta:.4f}  |  Half-life: {hl:.1f} bars")

        # ── PAIR BIAS SIGNALS ──────────────────────────────────────────
        print(f"\n{self.BOLD}  DIRECTIONAL BIAS PER PAIR{self.RESET}")
        print(f"  {sep2}")
        print(f"  {'Pair':<14} {'Direction':<20} {'P(Long)':<12} "
              f"{'Conviction':<12} {'Note'}")
        print(f"  {'─'*13} {'─'*19} {'─'*11} {'─'*11} {'─'*15}")

        pairs_display = [
            ("GBPUSD", "final_direction_GBPUSD", "GBPUSD", "BASIS"),
            ("USDJPY", "final_direction_USDJPY", "USDJPY", "BASIS"),
            ("GBPJPY", "final_direction_GBPJPY_blended", "GBPJPY_blended",
             "DERIVED" + (" [SUPPRESSED]" if last_f.get("GBPJPY_suppressed") else "")),
        ]

        for pair, dir_col, conv_key, note in pairs_display:
            direction = str(last_rg.get(dir_col, "neutral"))
            p_long    = float(last_b.get(f"{conv_key}_bias_prob_long", 0.5))
            conv_col  = f"conviction_{pair}" if pair != "GBPJPY" else "conviction_GBPJPY"
            conv      = float(last_f.get(conv_col, 0.0))
            dir_str   = self.direction_colored(direction)
            print(f"  {pair:<14} {dir_str:<28} {p_long:<12.3f} {conv:<12.3f} {note}")

        # ── TCS ────────────────────────────────────────────────────────
        tcs = float(last_f["tcs"])
        tcs_color = self.GREEN if tcs > 0.65 else (
                    self.YELLOW if tcs > 0.35 else self.RED)
        tcs_text  = "HIGH — signals triangularly consistent" if tcs > 0.65 else (
                    "MEDIUM — partial agreement" if tcs > 0.35 else
                    "LOW — conflicting signals")
        print(f"\n{self.BOLD}  TRIANGULAR CONSISTENCY SCORE{self.RESET}")
        print(f"  {sep2}")
        print(f"  TCS: {tcs_color}{tcs:.3f}{self.RESET}  → {tcs_text}")

        # ── FINAL RECOMMENDATION ───────────────────────────────────────
        pair_out  = str(last_f["trade_pair"]).upper()
        dir_out   = str(last_f["trade_direction"])
        conv_out  = float(last_f["overall_conviction"])
        is_active = (pair_out != "NONE") and (dir_out != "neutral")

        print(f"\n{self.BOLD}{sep}{self.RESET}")
        if is_active:
            print(f"{self.BOLD}{self.GREEN}  ✅ TRADE SIGNAL ACTIVE{self.RESET}")
        else:
            print(f"{self.BOLD}{self.RED}  ❌ NO TRADE — CONDITIONS NOT MET{self.RESET}")
        print(f"{self.BOLD}{sep}{self.RESET}")
        print(f"  Pair:       {self.BOLD}{pair_out}{self.RESET}")
        print(f"  Direction:  {self.direction_colored(dir_out)}")
        print(f"  Conviction: {self.conviction_bar(conv_out)}")
        print(f"  TCS:        {tcs:.3f}")

        # Explain why if no trade
        if not is_active:
            reasons = []
            if mult == 0.0:
                reasons.append("Regime is CONFLICTED (Layer 1 blocked signal)")
            elif mult < 0.5:
                reasons.append(f"Regime is {regime} — signal suppressed ({mult:.0%}x)")
            if pair_out == "NONE":
                reasons.append("All pair signals are NEUTRAL (no directional momentum)")
            if tcs < self.TCS_LOW:
                reasons.append("TCS too low — triangular signals conflict")
            for r in reasons:
                print(f"  ⚠ Reason: {r}")

        print(f"{self.BOLD}{sep}{self.RESET}\n")


# =============================================================================
# MODULE 8: BIAS DETECTION PIPELINE
# =============================================================================

class BiasDetectionPipeline:
    """Layer 2 end-to-end orchestrator."""

    def __init__(self, timeframe: str = "daily", tune_kalman: bool = True):
        self.timeframe = timeframe
        self.tri_residual = TriangularResidualAnalyzer(estimation_window=120)
        self.kalman       = KalmanCurrencyStrength(
            process_noise=1e-4, obs_noise=1e-3)
        self.momentum     = CurrencyMomentum(timeframe=timeframe)
        self.bias_det     = BiasDetector()
        self.regime_bias  = RegimeConditionedBias()
        self.tri_enforcer = TriangularConsistencyEnforcer()
        self.formatter    = OutputFormatter()
        self.tune_kalman  = tune_kalman

    def run(
        self,
        triplet_df: pd.DataFrame,
        regime_output: pd.DataFrame,
    ) -> Dict[str, pd.DataFrame]:

        # Step 1: Triangular Residual
        residual_df = self.tri_residual.analyze(triplet_df)

        # Step 2: Kalman Strength
        if self.tune_kalman:
            self.kalman.tune_noise_params(triplet_df)
        strength_df = self.kalman.filter(triplet_df)

        # Step 3: Momentum
        momentum_df = self.momentum.compute(strength_df)

        # Step 4: Bias
        bias_df = self.bias_det.compute_pair_bias(momentum_df, residual_df)

        # Step 5: Regime Conditioning
        regime_bias_df = self.regime_bias.apply(bias_df, regime_output)

        # Step 6: Triangular Consistency
        final_df = self.tri_enforcer.enforce(regime_bias_df)

        results = {
            "residual":    residual_df,
            "strength":    strength_df,
            "momentum":    momentum_df,
            "bias":        bias_df,
            "regime_bias": regime_bias_df,
            "final":       final_df,
        }

        # Print formatted report
        ts = final_df.dropna(subset=["trade_pair"]).index[-1]
        self.formatter.print_full_report(results, regime_output, ts)

        return results


# =============================================================================
# MODULE 9: MT5 INTEGRATION
# =============================================================================

def run_layer2_with_mt5():
    try:
        import MetaTrader5 as mt5
    except ImportError:
        logger.error("MetaTrader5 not available.")
        return

    print("\n" + "="*70)
    print("  FOREX BIAS DETECTION — MT5 LIVE DATA")
    print("="*70)

    if not mt5.initialize():
        logger.error(f"MT5 init failed: {mt5.last_error()}")
        return
    print(f"✓ MT5 Connected")

    # ── Fetch Data ─────────────────────────────────────────────────────
    tf_map   = {"daily": mt5.TIMEFRAME_D1,
                "4h":    mt5.TIMEFRAME_H4,
                "1h":    mt5.TIMEFRAME_H1}
    n_bars   = {"daily": 1555, "4h": 4653, "1h": 6188}
    symbols  = ["GBPUSD", "GBPJPY", "USDJPY"]
    all_data = {}

    for tf_name, tf_mt5 in tf_map.items():
        dfs = {}
        for sym in symbols:
            rates = mt5.copy_rates_from_pos(sym, tf_mt5, 0, n_bars[tf_name])
            if rates is None or len(rates) == 0:
                continue
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df.set_index("time", inplace=True)
            dfs[sym] = df[["open","high","low","close"]]

        if len(dfs) == 3:
            triplet = pd.DataFrame({
                "close_GBPUSD": dfs["GBPUSD"]["close"],
                "close_GBPJPY": dfs["GBPJPY"]["close"],
                "close_USDJPY": dfs["USDJPY"]["close"],
            }).dropna()
            all_data[tf_name] = {"triplet": triplet, "raw": dfs}
            print(f"  ✓ {tf_name.upper()}: {len(triplet)} bars")

    mt5.shutdown()
    print(f"✓ MT5 Disconnected")

    # ── Layer 1 ────────────────────────────────────────────────────────
    print("\n[Layer 1] Running Regime Detection...")
    regime_output = None

    try:
        from regimeDetector import RegimeDetectionPipeline   # robust import

        daily_ohlc  = all_data["daily"]["raw"]["GBPUSD"].rename(
            columns={"open":"open","high":"high","low":"low","close":"close"})
        weekly_ohlc = daily_ohlc.resample("W").agg(
            {"open":"first","high":"max","low":"min","close":"last"}).dropna()
        h4_ohlc     = all_data["4h"]["raw"]["GBPUSD"]

        regime_pipeline = RegimeDetectionPipeline()
        regime_pipeline.fit({
            "daily":  daily_ohlc,
            "weekly": weekly_ohlc,
            "4h":     h4_ohlc,
        })
        regime_output = regime_pipeline.predict_mtf(
            data={"daily": daily_ohlc,
                  "weekly": weekly_ohlc,
                  "4h": h4_ohlc},
            primary_tf="daily"
        )
        current = regime_output["regime_label"].iloc[-1]
        print(f"  ✓ Layer 1 complete — Current regime: {current.upper()}")

    except Exception as e:
        logger.warning(f"Layer 1 failed ({e}). Building regime from daily data...")
        # Fallback: build a basic regime DataFrame properly aligned to triplet index
        triplet_idx  = all_data["daily"]["triplet"].index
        regime_output = pd.DataFrame(
            {"regime_label": "mean_reverting"},
            index=triplet_idx
        )
        print(f"  ⚠ Using fallback regime: MEAN_REVERTING")

    # ── Layer 2 ────────────────────────────────────────────────────────
    layer2 = BiasDetectionPipeline(
        timeframe  = "daily",
        tune_kalman= True
    )
    results = layer2.run(
        triplet_df    = all_data["daily"]["triplet"],
        regime_output = regime_output,
    )
    return results


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    try:
        import MetaTrader5
        results = run_layer2_with_mt5()
    except ImportError:
        logger.error("MT5 not available. Exiting.")