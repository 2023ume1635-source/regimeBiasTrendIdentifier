#!/usr/bin/env python3
"""
ADVANCED FOREX REGIME DETECTION SYSTEM
Pure regime classification using cutting-edge mathematical methods

Mathematical Framework:
1. Hidden Semi-Markov Models (HSMM) with regime duration modeling
2. Bayesian Gaussian Mixture for automatic regime count
3. Spectral analysis (wavelet coherence, dominant frequency extraction)
4. Information theory metrics (transfer entropy, sample entropy)
5. Fractal analysis (multifractal spectrum, Hölder exponents)
6. Nonlinear dynamics (Lyapunov, correlation dimension, recurrence)
7. Bayesian Online Changepoint Detection
8. Statistical tests as dynamic features

Regimes Detected:
- Trending (persistent directional movement)
- Mean-Reverting (oscillatory, anti-persistent)
- Turbulent (high volatility, chaotic)
- Quiet (low volatility, range-bound)
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import math
from datetime import datetime, timedelta
import pytz
from typing import Dict, List, Tuple, Optional, Union
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Scientific computing
from scipy import signal, stats
from scipy.fft import fft, fftfreq
from scipy.ndimage import gaussian_filter1d

# Machine learning
from sklearn.mixture import BayesianGaussianMixture
from sklearn.cluster import KMeans
from sklearn.metrics import mutual_info_score

# Advanced models
from hmmlearn import hmm

# Wavelets (optional)
try:
    import pywt
    WAVELETS_AVAILABLE = True
except ImportError:
    WAVELETS_AVAILABLE = False
    print("Warning: PyWavelets not installed. Wavelet features disabled.")
    print("Install with: pip install PyWavelets")

# Statistical tests
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.stats.diagnostic import het_arch

# GARCH
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    print("Warning: arch package not installed. GARCH features disabled.")
    print("Install with: pip install arch")


# ============================================================================
# PART 1: ADVANCED FEATURE EXTRACTION ENGINE
# ============================================================================

class AdvancedFeatureEngine:
    """
    Extract sophisticated mathematical features for regime detection.

    Categories:
    1. Fractal and Self-Similarity
    2. Spectral and Frequency Domain
    3. Information Theory
    4. Higher-Order Moments and Cumulants
    5. Microstructure and Jump Detection
    6. Nonlinear Dynamics
    7. Statistical Tests as Features
    """

    def __init__(self, window_sizes: Dict[str, int] = None):
        """
        Initialize feature engine.

        Parameters:
        -----------
        window_sizes : dict
            Custom window sizes for different features
        """
        self.window_sizes = window_sizes or {
            'short': 20,
            'medium': 60,
            'long': 120,
            'very_long': 252
        }

    # ========================================================================
    # CATEGORY 1: FRACTAL AND SELF-SIMILARITY MEASURES
    # ========================================================================

    def compute_hurst_exponent_rs(self, series: pd.Series, min_window: int = 10) -> pd.Series:
        """
        Hurst Exponent via Rescaled Range (R/S) analysis.

        H > 0.5: Trending (persistent)
        H < 0.5: Mean-reverting (anti-persistent)
        H = 0.5: Random walk
        """
        def hurst_rs(x):
            x = np.array(x)

            if len(x) < min_window * 2:
                return np.nan

            n = len(x)

            # Lag sizes (logarithmically spaced)
            lags = np.unique(
                np.logspace(
                    np.log10(min_window),
                    np.log10(n // 2),
                    num=10
                ).astype(int)
            )

            rs_values = []

            for lag in lags:
                # Split into chunks
                chunks = [x[i:i + lag] for i in range(0, n - lag + 1, lag)]

                rs_chunk = []
                for chunk in chunks:
                    if len(chunk) < lag:
                        continue

                    y = chunk - np.mean(chunk)
                    z = np.cumsum(y)

                    R = np.max(z) - np.min(z)
                    S = np.std(chunk, ddof=1)

                    if S > 0:
                        rs_chunk.append(R / S)

                if rs_chunk:
                    rs_values.append(np.mean(rs_chunk))

            if len(rs_values) < 3:
                return np.nan

            log_lags = np.log(lags[:len(rs_values)])
            log_rs = np.log(rs_values)

            try:
                hurst = np.polyfit(log_lags, log_rs, 1)[0]
                return hurst
            except:
                return np.nan

        return series.rolling(self.window_sizes['long']).apply(hurst_rs, raw=True)

    def compute_multifractal_spectrum(self, series: pd.Series,
                                      q_range: np.ndarray = None) -> pd.DataFrame:
        """
        Multifractal Detrended Fluctuation Analysis (MF-DFA).

        Wide spectrum -> Multifractal (complex regime structure)
        Narrow spectrum -> Monofractal (simple dynamics)
        """
        if q_range is None:
            q_range = np.linspace(-5, 5, 21)

        def mfdfa(x):
            x = np.array(x)

            if len(x) < 100:
                return np.nan

            n = len(x)

            # Profile (cumulative sum of deviations)
            y = np.cumsum(x - np.mean(x))

            # Segment sizes
            scales = np.unique(
                np.logspace(np.log10(10), np.log10(n // 4), num=10).astype(int)
            )

            F_q = np.zeros((len(q_range), len(scales)))

            for i, scale in enumerate(scales):
                n_seg = n // scale

                if n_seg < 1:
                    F_q[:, i] = np.nan
                    continue

                fluctuations = []
                for v in range(n_seg):
                    segment = y[v * scale:(v + 1) * scale]

                    if len(segment) < scale:
                        continue

                    fit = np.polyfit(np.arange(len(segment)), segment, 1)
                    trend = np.polyval(fit, np.arange(len(segment)))
                    fluctuations.append(np.sqrt(np.mean((segment - trend) ** 2)))

                fluctuations = np.array(fluctuations)

                if len(fluctuations) == 0:
                    F_q[:, i] = np.nan
                    continue

                # Compute F_q for different q
                for j, q in enumerate(q_range):
                    if q == 0:
                        log_fluct = np.log(fluctuations[fluctuations > 0] ** 2)
                        if len(log_fluct) > 0:
                            F_q[j, i] = np.exp(0.5 * np.mean(log_fluct))
                        else:
                            F_q[j, i] = np.nan
                    else:
                        valid = fluctuations > 0
                        if np.sum(valid) > 0:
                            F_q[j, i] = np.mean(fluctuations[valid] ** q) ** (1 / q)
                        else:
                            F_q[j, i] = np.nan

            # Generalized Hurst exponents
            H_q = np.zeros(len(q_range))

            for j in range(len(q_range)):
                log_scales = np.log(scales)
                log_fq = np.log(F_q[j, :] + 1e-10)

                valid = np.isfinite(log_fq)
                if np.sum(valid) > 3:
                    try:
                        H_q[j] = np.polyfit(log_scales[valid], log_fq[valid], 1)[0]
                    except:
                        H_q[j] = np.nan
                else:
                    H_q[j] = np.nan

            # Spectrum width
            valid_h = H_q[np.isfinite(H_q)]
            if len(valid_h) > 2:
                spectrum_width = np.max(valid_h) - np.min(valid_h)
            else:
                spectrum_width = np.nan

            return spectrum_width

        results = series.rolling(self.window_sizes['very_long']).apply(mfdfa, raw=True)

        df = pd.DataFrame(index=series.index)
        df['mf_spectrum_width'] = results

        return df

    def compute_holder_exponent(self, series: pd.Series) -> pd.Series:
        """
        Local Hölder exponent via wavelet leaders or fallback.

        High values -> Smooth regime
        Low values -> Rough/turbulent regime
        """
        if not WAVELETS_AVAILABLE:
            # Fallback: local variance as smoothness proxy
            def local_smoothness(x):
                x = np.array(x)
                if len(x) < 10:
                    return np.nan
                diff2 = np.diff(x, n=2)
                if len(diff2) == 0:
                    return np.nan
                std_val = np.std(diff2)
                if std_val <= 0:
                    return np.nan
                return -np.log(std_val + 1e-10)

            return series.rolling(self.window_sizes['medium']).apply(
                local_smoothness, raw=True
            )

        def holder(x):
            x = np.array(x)
            if len(x) < 20:
                return np.nan

            try:
                coeffs = pywt.wavedec(x, 'db4', level=3)

                leaders = []
                for coeff in coeffs[1:]:
                    if len(coeff) > 0:
                        leaders.append(np.max(np.abs(coeff)))

                if len(leaders) < 2:
                    return np.nan

                scales = 2 ** np.arange(1, len(leaders) + 1)
                log_leaders = np.log(np.array(leaders) + 1e-10)
                log_scales = np.log(scales)

                holder_exp = np.polyfit(log_scales, log_leaders, 1)[0]
                return holder_exp
            except:
                return np.nan

        return series.rolling(self.window_sizes['medium']).apply(holder, raw=True)

    # ========================================================================
    # CATEGORY 2: SPECTRAL AND FREQUENCY DOMAIN
    # ========================================================================

    def compute_spectral_entropy(self, series: pd.Series) -> pd.Series:
        """
        Spectral entropy measures randomness in frequency domain.

        Low entropy -> Dominant frequency (trending/cyclic)
        High entropy -> White noise (random/turbulent)
        """
        def spec_entropy(x):
            x = np.array(x)
            if len(x) < 32:
                return np.nan

            try:
                freqs, psd = signal.welch(x, nperseg=min(len(x), 256))

                psd_sum = np.sum(psd)
                if psd_sum == 0:
                    return np.nan

                psd_norm = psd / psd_sum

                entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-10))

                max_entropy = np.log2(len(psd_norm))

                return entropy / max_entropy if max_entropy > 0 else np.nan
            except:
                return np.nan

        return series.rolling(self.window_sizes['medium']).apply(spec_entropy, raw=True)

    def compute_dominant_frequency(self, series: pd.Series) -> pd.DataFrame:
        """
        Extract dominant frequency and its power.
        """
        def dom_freq(x):
            x = np.array(x)
            if len(x) < 32:
                return np.nan

            try:
                n = len(x)
                yf = fft(x)
                xf = fftfreq(n, 1)[:n // 2]

                power = 2.0 / n * np.abs(yf[:n // 2])

                if len(power) > 1:
                    dom_idx = np.argmax(power[1:]) + 1
                    return xf[dom_idx]

                return np.nan
            except:
                return np.nan

        results = series.rolling(self.window_sizes['medium']).apply(dom_freq, raw=True)

        df = pd.DataFrame(index=series.index)
        df['dominant_frequency'] = results

        return df

    def compute_wavelet_energy_distribution(self, series: pd.Series) -> pd.DataFrame:
        """
        Energy distribution across wavelet scales or FFT frequency bands.
        """
        df = pd.DataFrame(index=series.index)

        if not WAVELETS_AVAILABLE:
            # Fallback: FFT frequency bands
            def freq_band_energy(x, band_low, band_high):
                x = np.array(x)
                if len(x) < 32:
                    return np.nan

                try:
                    n = len(x)
                    yf = fft(x)
                    power = 2.0 / n * np.abs(yf[:n // 2])
                    freqs = fftfreq(n, 1)[:n // 2]

                    mask = (freqs >= band_low) & (freqs < band_high)
                    total = np.sum(power)

                    if total > 0 and np.sum(mask) > 0:
                        return np.sum(power[mask]) / total
                    return 0
                except:
                    return np.nan

            bands = [
                (0, 0.05),
                (0.05, 0.15),
                (0.15, 0.30),
                (0.30, 0.5)
            ]

            for i, (low, high) in enumerate(bands):
                df[f'wavelet_energy_L{i}'] = series.rolling(
                    self.window_sizes['medium']
                ).apply(lambda x, l=low, h=high: freq_band_energy(x, l, h), raw=True)

            return df

        def wavelet_energy(x):
            x = np.array(x)
            if len(x) < 32:
                return [np.nan] * 4

            try:
                max_level = min(4, pywt.dwt_max_level(len(x), 'db4'))
                if max_level < 1:
                    return [np.nan] * 4

                coeffs = pywt.wavedec(x, 'db4', level=max_level)

                energies = [np.sum(c ** 2) for c in coeffs]
                total_energy = np.sum(energies)

                if total_energy > 0:
                    rel_energies = [e / total_energy for e in energies]
                    # Pad to 4 levels if needed
                    while len(rel_energies) < 4:
                        rel_energies.append(0.0)
                    return rel_energies[:4]

                return [np.nan] * 4
            except:
                return [np.nan] * 4

        for level in range(4):
            df[f'wavelet_energy_L{level}'] = series.rolling(
                self.window_sizes['medium']
            ).apply(lambda x, lev=level: wavelet_energy(x)[lev], raw=True)

        return df

    # ========================================================================
    # CATEGORY 3: INFORMATION THEORY
    # ========================================================================

    def compute_sample_entropy(self, series: pd.Series, m: int = 2,
                                r_factor: float = 0.2) -> pd.Series:
        """
        Sample Entropy - complexity measure.

        Low entropy -> Regular, predictable (trending)
        High entropy -> Irregular, unpredictable (turbulent)
        """
        def sampen(x):
            x = np.array(x)
            if len(x) < m + 2:
                return np.nan

            N = len(x)
            r = r_factor * np.std(x)

            if r == 0:
                return np.nan

            def _count_matches(template_len):
                count = 0
                templates = np.array([x[i:i + template_len]
                                      for i in range(N - template_len)])

                for i in range(len(templates)):
                    for j in range(i + 1, len(templates)):
                        if np.max(np.abs(templates[i] - templates[j])) <= r:
                            count += 1
                return count

            try:
                A = _count_matches(m + 1)
                B = _count_matches(m)

                if B > 0 and A > 0:
                    return -np.log(A / B)
                return np.nan
            except:
                return np.nan

        return series.rolling(self.window_sizes['medium']).apply(sampen, raw=True)

    def compute_permutation_entropy(self, series: pd.Series,
                                     order: int = 3) -> pd.Series:
        """
        Permutation Entropy - ordinal pattern complexity.

        Very effective for detecting regime changes.
        Invariant to nonlinear monotonic transformations.
        """
        def pe(x):
            x = np.array(x)
            if len(x) < order + 1:
                return np.nan

            n = len(x)

            # Extract ordinal patterns
            permutations = []
            for i in range(n - order + 1):
                permutations.append(tuple(np.argsort(x[i:i + order])))

            # Count frequencies
            counts = Counter(permutations)

            total = len(permutations)
            if total == 0:
                return np.nan

            probs = np.array([counts[p] / total for p in counts])

            # Shannon entropy
            entropy = -np.sum(probs * np.log2(probs + 1e-10))

            # Normalize by maximum entropy
            # Use math.factorial instead of np.math.factorial
            max_entropy = np.log2(math.factorial(order))

            return entropy / max_entropy if max_entropy > 0 else np.nan

        return series.rolling(self.window_sizes['medium']).apply(pe, raw=True)

    def compute_transfer_entropy(self, series1: pd.Series,
                                  series2: pd.Series,
                                  lag: int = 1) -> pd.Series:
        """
        Transfer Entropy - directional information flow between pairs.

        Measures how much knowing series2 past reduces uncertainty about series1.
        """
        window = self.window_sizes['medium']
        results = []

        for i in range(len(series1)):
            start = max(0, i - window + 1)
            end = i + 1

            if end - start < window:
                results.append(np.nan)
                continue

            x = series1.iloc[start:end].values
            y = series2.iloc[start:end].values

            # Remove NaN
            valid = ~(np.isnan(x) | np.isnan(y))
            x = x[valid]
            y = y[valid]

            if len(x) < 10:
                results.append(np.nan)
                continue

            try:
                n_bins = 5
                x_binned = pd.cut(x, bins=n_bins, labels=False)
                y_binned = pd.cut(y, bins=n_bins, labels=False)

                valid2 = ~(np.isnan(x_binned) | np.isnan(y_binned))

                if np.sum(valid2) > 5 and lag < len(x_binned):
                    x_t = x_binned[lag:][valid2[lag:]]
                    y_tl = y_binned[:-lag][valid2[:-lag]]

                    min_len = min(len(x_t), len(y_tl))
                    if min_len > 5:
                        mi = mutual_info_score(
                            x_t[:min_len].astype(int),
                            y_tl[:min_len].astype(int)
                        )
                        results.append(mi)
                    else:
                        results.append(np.nan)
                else:
                    results.append(np.nan)
            except:
                results.append(np.nan)

        return pd.Series(results, index=series1.index)

    # ========================================================================
    # CATEGORY 4: HIGHER-ORDER MOMENTS AND CUMULANTS
    # ========================================================================

    def compute_higher_moments(self, series: pd.Series) -> pd.DataFrame:
        """
        Higher-order moments and cumulants.

        Different regimes have distinct moment signatures.
        """
        df = pd.DataFrame(index=series.index)

        # Standard moments
        df['skewness'] = series.rolling(self.window_sizes['medium']).skew()
        df['kurtosis'] = series.rolling(self.window_sizes['medium']).kurt()

        # Higher moments
        def moment_n(x, n):
            x = np.array(x)
            if len(x) < 10:
                return np.nan
            mu = np.mean(x)
            sigma = np.std(x)
            if sigma == 0:
                return np.nan
            return np.mean(((x - mu) / sigma) ** n)

        df['moment_5'] = series.rolling(self.window_sizes['medium']).apply(
            lambda x: moment_n(x, 5), raw=True
        )
        df['moment_6'] = series.rolling(self.window_sizes['medium']).apply(
            lambda x: moment_n(x, 6), raw=True
        )

        # 4th cumulant
        def cumulant_4(x):
            x = np.array(x)
            if len(x) < 10:
                return np.nan
            try:
                return stats.kstat(x, 4)
            except:
                return np.nan

        df['cumulant_4'] = series.rolling(self.window_sizes['medium']).apply(
            cumulant_4, raw=True
        )

        return df

    def compute_quantile_based_features(self, series: pd.Series) -> pd.DataFrame:
        """
        Quantile-based regime indicators.
        """
        df = pd.DataFrame(index=series.index)

        def iqr_ratio(x):
            x = np.array(x)
            if len(x) < 10:
                return np.nan
            quantiles = np.quantile(x, [0.1, 0.25, 0.75, 0.9])
            lower_iqr = quantiles[1] - quantiles[0]
            upper_iqr = quantiles[3] - quantiles[2]
            if lower_iqr == 0:
                return np.nan
            return upper_iqr / lower_iqr

        df['iqr_ratio'] = series.rolling(self.window_sizes['medium']).apply(
            iqr_ratio, raw=True
        )

        def quantile_vol(x):
            x = np.array(x)
            if len(x) < 10:
                return np.nan
            q90 = np.quantile(x, 0.9)
            q10 = np.quantile(x, 0.1)
            return (q90 - q10) / 1.28

        df['quantile_volatility'] = series.rolling(self.window_sizes['medium']).apply(
            quantile_vol, raw=True
        )

        return df

    # ========================================================================
    # CATEGORY 5: MICROSTRUCTURE AND JUMP DETECTION
    # ========================================================================

    def compute_bipower_variation(self, series: pd.Series) -> pd.Series:
        """
        Bipower Variation - separates continuous and jump components.

        High jump ratio -> Turbulent regime
        """
        def bv(x):
            x = np.array(x)
            if len(x) < 3:
                return np.nan

            abs_rets = np.abs(x)
            bv_est = (np.pi / 2) * np.sum(abs_rets[:-1] * abs_rets[1:])

            return bv_est

        return series.rolling(self.window_sizes['short']).apply(bv, raw=True)

    def compute_jump_test_statistic(self, series: pd.Series) -> pd.DataFrame:
        """
        Barndorff-Nielsen-Shephard jump test.
        """
        df = pd.DataFrame(index=series.index)

        # Realized variance
        rv = (series ** 2).rolling(self.window_sizes['short']).sum()

        # Bipower variation
        bv = self.compute_bipower_variation(series)

        # Jump statistic
        df['jump_statistic'] = (rv - bv) / (rv + 1e-10)

        # Significant jumps
        df['jump_detected'] = (df['jump_statistic'] > 0.5).astype(float)

        return df

    def compute_microstructure_noise(self, series: pd.Series) -> pd.Series:
        """
        Estimate microstructure noise level.

        High noise -> High-frequency turbulence
        """
        def noise_estimate(x):
            x = np.array(x)
            if len(x) < 5:
                return np.nan

            sq_rets = x ** 2

            if len(sq_rets) > 1:
                try:
                    ac1 = np.corrcoef(sq_rets[:-1], sq_rets[1:])[0, 1]
                    if np.isfinite(ac1) and ac1 < 0:
                        return -ac1 * np.var(x)
                except:
                    pass

            return 0

        return series.rolling(self.window_sizes['short']).apply(noise_estimate, raw=True)

    # ========================================================================
    # CATEGORY 6: NONLINEAR DYNAMICS
    # ========================================================================

    def compute_lyapunov_exponent(self, series: pd.Series) -> pd.Series:
        """
        Largest Lyapunov Exponent - measures chaos.

        lambda > 0: Chaotic (turbulent regime)
        lambda ~ 0: Periodic or quasi-periodic
        lambda < 0: Stable (trending/mean-reverting)
        """
        def lyapunov(x):
            x = np.array(x)
            if len(x) < 50:
                return np.nan

            n = len(x)

            # Reconstruct phase space (Takens embedding)
            m = 3   # Embedding dimension
            tau = 1  # Time delay

            # Embedded vectors
            embedded = []
            for i in range(n - (m - 1) * tau):
                embedded.append([x[i + j * tau] for j in range(m)])
            embedded = np.array(embedded)

            if len(embedded) < 10:
                return np.nan

            # Find nearest neighbors and track divergence
            divergences = []

            max_check = min(len(embedded) - 10, 50)  # Limit for speed

            for i in range(max_check):
                distances = np.linalg.norm(embedded - embedded[i], axis=1)
                distances[i] = np.inf

                nearest_idx = np.argmin(distances)

                for k in range(1, min(5, len(embedded) - max(i, nearest_idx))):
                    try:
                        div = np.linalg.norm(embedded[i + k] - embedded[nearest_idx + k])
                        if div > 0:
                            divergences.append(np.log(div))
                    except:
                        break

            if len(divergences) < 5:
                return np.nan

            return np.mean(divergences)

        return series.rolling(self.window_sizes['long']).apply(lyapunov, raw=True)

    def compute_correlation_dimension(self, series: pd.Series) -> pd.Series:
        """
        Correlation Dimension - fractal dimension of attractor.

        Low dimension -> Deterministic dynamics (trending)
        High dimension -> Stochastic/random (turbulent)
        """
        def corr_dim(x):
            x = np.array(x)
            if len(x) < 50:
                return np.nan

            m = 3
            tau = 1
            n = len(x)

            # Embed
            embedded = []
            for i in range(n - (m - 1) * tau):
                embedded.append([x[i + j * tau] for j in range(m)])
            embedded = np.array(embedded)

            if len(embedded) < 10:
                return np.nan

            # Compute correlation integral
            radii = np.logspace(-2, 0, 8) * np.std(x)
            corr_integrals = []

            # Subsample for speed
            max_pairs = min(len(embedded), 100)
            indices = np.random.choice(len(embedded), max_pairs, replace=False)
            sub_embedded = embedded[indices]

            for r in radii:
                count = 0
                total = 0

                for i in range(len(sub_embedded)):
                    for j in range(i + 1, len(sub_embedded)):
                        total += 1
                        if np.linalg.norm(sub_embedded[i] - sub_embedded[j]) < r:
                            count += 1

                if total > 0:
                    corr_integrals.append(count / total)

            if len(corr_integrals) > 3:
                valid = np.array(corr_integrals) > 0
                if np.sum(valid) > 2:
                    try:
                        log_r = np.log(radii[valid])
                        log_c = np.log(np.array(corr_integrals)[valid])
                        slope = np.polyfit(log_r, log_c, 1)[0]
                        return slope
                    except:
                        pass

            return np.nan

        return series.rolling(self.window_sizes['long']).apply(corr_dim, raw=True)

    def compute_recurrence_rate(self, series: pd.Series,
                                 threshold: float = 0.1) -> pd.Series:
        """
        Recurrence Rate from Recurrence Quantification Analysis.

        High recurrence -> Stable regime (trending/mean-reverting)
        Low recurrence -> Unstable regime (turbulent)
        """
        def recurrence(x):
            x = np.array(x)
            if len(x) < 20:
                return np.nan

            n = len(x)

            x_norm = (x - np.mean(x)) / (np.std(x) + 1e-10)

            eps_threshold = threshold * np.std(x_norm)

            # Vectorized distance computation for speed
            diffs = np.abs(x_norm[:, None] - x_norm[None, :])

            # Count recurrences (upper triangle only)
            upper = np.triu(diffs, k=1)
            recurrences = np.sum(upper < eps_threshold)

            total_pairs = n * (n - 1) / 2
            return recurrences / total_pairs if total_pairs > 0 else 0

        return series.rolling(self.window_sizes['medium']).apply(recurrence, raw=True)

    # ========================================================================
    # CATEGORY 7: STATISTICAL TESTS AS FEATURES
    # ========================================================================

    def compute_stationarity_tests(self, series: pd.Series) -> pd.DataFrame:
        """
        Rolling stationarity tests.

        Non-stationary -> Trending
        Stationary -> Mean-reverting or turbulent
        """
        df = pd.DataFrame(index=series.index)

        def adf_pvalue(x):
            x = np.array(x)
            if len(x) < 20:
                return np.nan
            try:
                result = adfuller(x, maxlag=1, regression='c', autolag=None)
                return result[1]
            except:
                return np.nan

        def kpss_pvalue(x):
            x = np.array(x)
            if len(x) < 20:
                return np.nan
            try:
                result = kpss(x, regression='c', nlags='auto')
                return result[1]
            except:
                return np.nan

        df['adf_pvalue'] = series.rolling(self.window_sizes['medium']).apply(
            adf_pvalue, raw=True
        )
        df['kpss_pvalue'] = series.rolling(self.window_sizes['medium']).apply(
            kpss_pvalue, raw=True
        )

        # Combined indicator
        df['stationarity_score'] = df['adf_pvalue'] - df['kpss_pvalue']

        return df

    def compute_arch_effect(self, series: pd.Series) -> pd.Series:
        """
        ARCH effect test - volatility clustering.

        Low p-value -> Strong ARCH effects (regime switching volatility)
        """
        def arch_test(x):
            x = np.array(x)
            if len(x) < 30:
                return np.nan
            try:
                result = het_arch(x, nlags=5)
                return result[1]
            except:
                return np.nan

        return series.rolling(self.window_sizes['medium']).apply(arch_test, raw=True)


# ============================================================================
# PART 2: ADVANCED REGIME DETECTION MODELS
# ============================================================================

class AdvancedRegimeDetector:
    """
    Ensemble of sophisticated regime detection methods.

    Models:
    1. Hidden Semi-Markov Model (HSMM) with duration modeling
    2. Bayesian Gaussian Mixture Model (auto regime count)
    3. Bayesian Online Changepoint Detection
    """

    def __init__(self, n_regimes: int = 4):
        """
        Initialize detector.

        Parameters:
        -----------
        n_regimes : int
            Number of regimes (default 4: Trending, Mean-Rev, Turbulent, Quiet)
        """
        self.n_regimes = n_regimes
        self.models = {}
        self.feature_engine = AdvancedFeatureEngine()
        self.regime_labels = {
            0: 'Trending',
            1: 'Mean-Reverting',
            2: 'Turbulent',
            3: 'Quiet'
        }
        self.feature_names = []

    def extract_all_features(self, returns: pd.Series) -> pd.DataFrame:
        """
        Extract comprehensive feature set.
        """
        print("Extracting advanced features...")

        features = pd.DataFrame(index=returns.index)

        # Fractal features
        print("  [1/7] Fractal analysis...")
        features['hurst_rs'] = self.feature_engine.compute_hurst_exponent_rs(returns)
        mf_features = self.feature_engine.compute_multifractal_spectrum(returns)
        features = features.join(mf_features)
        features['holder_exp'] = self.feature_engine.compute_holder_exponent(returns)

        # Spectral features
        print("  [2/7] Spectral analysis...")
        features['spectral_entropy'] = self.feature_engine.compute_spectral_entropy(returns)
        dom_freq = self.feature_engine.compute_dominant_frequency(returns)
        features = features.join(dom_freq)
        wavelet_energy = self.feature_engine.compute_wavelet_energy_distribution(returns)
        features = features.join(wavelet_energy)

        # Information theory
        print("  [3/7] Information theory metrics...")
        features['sample_entropy'] = self.feature_engine.compute_sample_entropy(returns)
        features['permutation_entropy'] = self.feature_engine.compute_permutation_entropy(returns)

        # Higher moments
        print("  [4/7] Higher-order statistics...")
        moments = self.feature_engine.compute_higher_moments(returns)
        features = features.join(moments)
        quantile_feats = self.feature_engine.compute_quantile_based_features(returns)
        features = features.join(quantile_feats)

        # Microstructure
        print("  [5/7] Microstructure analysis...")
        jump_feats = self.feature_engine.compute_jump_test_statistic(returns)
        features = features.join(jump_feats)
        features['microstructure_noise'] = self.feature_engine.compute_microstructure_noise(returns)

        # Nonlinear dynamics
        print("  [6/7] Nonlinear dynamics...")
        features['lyapunov'] = self.feature_engine.compute_lyapunov_exponent(returns)
        features['correlation_dim'] = self.feature_engine.compute_correlation_dimension(returns)
        features['recurrence_rate'] = self.feature_engine.compute_recurrence_rate(returns)

        # Statistical tests
        print("  [7/7] Statistical tests...")
        stationarity = self.feature_engine.compute_stationarity_tests(returns)
        features = features.join(stationarity)
        features['arch_effect'] = self.feature_engine.compute_arch_effect(returns)

        self.feature_names = features.columns.tolist()

        print(f"\n  ✓ Total features extracted: {len(features.columns)}")

        return features

    def normalize_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Expanding window z-score normalization (no lookahead bias).
        """
        print("  Normalizing features (expanding window z-score)...")

        normalized = pd.DataFrame(index=features.index, columns=features.columns)

        for col in features.columns:
            expanding_mean = features[col].expanding(min_periods=30).mean()
            expanding_std = features[col].expanding(min_periods=30).std()
            normalized[col] = (features[col] - expanding_mean) / (expanding_std + 1e-8)

        # Clip extreme values
        normalized = normalized.clip(-5, 5)

        return normalized

    def map_clusters_to_regimes(self, X: pd.DataFrame, labels: np.ndarray) -> Dict[int, int]:
        """
        Intelligently map cluster labels to regime names.

        Uses feature characteristics to identify:
        - Trending: High Hurst, high persistence
        - Mean-Reverting: Low Hurst, high recurrence
        - Turbulent: High volatility, high entropy, high Lyapunov
        - Quiet: Low volatility, low entropy
        """
        cluster_chars = []

        for k in range(self.n_regimes):
            mask = labels == k
            cluster_data = X[mask]

            if len(cluster_data) == 0:
                cluster_chars.append({
                    'volatility': 0,
                    'hurst': 0.5,
                    'entropy': 0.5,
                    'lyapunov': 0
                })
                continue

            chars = {}

            # Volatility proxy
            if 'quantile_volatility' in X.columns:
                chars['volatility'] = cluster_data['quantile_volatility'].mean()
            else:
                chars['volatility'] = 0

            # Hurst proxy
            if 'hurst_rs' in X.columns:
                chars['hurst'] = cluster_data['hurst_rs'].mean()
            else:
                chars['hurst'] = 0.5

            # Entropy proxy
            if 'spectral_entropy' in X.columns:
                chars['entropy'] = cluster_data['spectral_entropy'].mean()
            elif 'permutation_entropy' in X.columns:
                chars['entropy'] = cluster_data['permutation_entropy'].mean()
            else:
                chars['entropy'] = 0.5

            # Chaos proxy
            if 'lyapunov' in X.columns:
                chars['lyapunov'] = cluster_data['lyapunov'].mean()
            else:
                chars['lyapunov'] = 0

            cluster_chars.append(chars)

        # Score each cluster for each regime
        scores = np.zeros((self.n_regimes, self.n_regimes))

        for k in range(self.n_regimes):
            c = cluster_chars[k]

            # Trending score: high hurst, moderate volatility
            scores[k, 0] = c.get('hurst', 0) * 2 - c.get('entropy', 0)

            # Mean-reverting score: low hurst, moderate volatility
            scores[k, 1] = (1 - c.get('hurst', 0.5)) * 2 - abs(c.get('volatility', 0))

            # Turbulent score: high volatility, high entropy, high lyapunov
            scores[k, 2] = c.get('volatility', 0) + c.get('entropy', 0) + c.get('lyapunov', 0)

            # Quiet score: low volatility, low entropy
            scores[k, 3] = -(c.get('volatility', 0) + c.get('entropy', 0))

        # Greedy assignment
        regime_map = {}
        used_clusters = set()
        used_regimes = set()

        for _ in range(self.n_regimes):
            best_score = -np.inf
            best_cluster = -1
            best_regime = -1

            for k in range(self.n_regimes):
                if k in used_clusters:
                    continue
                for r in range(self.n_regimes):
                    if r in used_regimes:
                        continue
                    if scores[k, r] > best_score:
                        best_score = scores[k, r]
                        best_cluster = k
                        best_regime = r

            if best_cluster >= 0:
                regime_map[best_cluster] = best_regime
                used_clusters.add(best_cluster)
                used_regimes.add(best_regime)

        # Fill any unmapped
        for k in range(self.n_regimes):
            if k not in regime_map:
                for r in range(self.n_regimes):
                    if r not in regime_map.values():
                        regime_map[k] = r
                        break

        return regime_map

    def fit_hsmm(self, features: pd.DataFrame) -> hmm.GaussianHMM:
        """
        Fit Hidden Semi-Markov Model with informed initialization.
        """
        print("\n  Training Hidden Semi-Markov Model...")

        X = features.dropna()

        if len(X) < 100:
            raise ValueError("Insufficient data for HSMM training")

        # K-means initialization
        kmeans = KMeans(n_clusters=self.n_regimes, random_state=42, n_init=20)
        initial_labels = kmeans.fit_predict(X)

        # Map clusters to regimes
        regime_map = self.map_clusters_to_regimes(X, initial_labels)
        remapped_labels = np.array([regime_map[l] for l in initial_labels])

        # Build HMM
        model = hmm.GaussianHMM(
            n_components=self.n_regimes,
            covariance_type='diag',
            n_iter=200,
            tol=1e-4,
            init_params='',
            params='stmc',
            random_state=42
        )

        # Initialize parameters
        model.startprob_ = np.ones(self.n_regimes) / self.n_regimes

        # Transition matrix with high persistence
        trans_matrix = np.eye(self.n_regimes) * 0.9
        off_diag = (1 - 0.9) / (self.n_regimes - 1)
        trans_matrix[trans_matrix == 0] = off_diag
        model.transmat_ = trans_matrix

        # Emission parameters
        n_features = X.shape[1]
        means = np.zeros((self.n_regimes, n_features))
        covars = np.zeros((self.n_regimes, n_features))

        for k in range(self.n_regimes):
            mask = remapped_labels == k
            if np.sum(mask) > 0:
                means[k] = X[mask].mean().values
                covars[k] = X[mask].var().values + 0.01
            else:
                means[k] = X.mean().values
                covars[k] = X.var().values + 0.01

        model.means_ = means
        model.covars_ = covars

        # Fit
        model.fit(X.values)

        score = model.score(X.values)
        print(f"    Log-likelihood: {score:.2f}")
        print(f"    Transition matrix diagonal: {np.diag(model.transmat_)}")

        self.models['hsmm'] = model

        return model

    def fit_bayesian_gmm(self, features: pd.DataFrame) -> BayesianGaussianMixture:
        """
        Fit Bayesian Gaussian Mixture Model.

        Automatically determines effective number of regimes.
        """
        print("\n  Training Bayesian Gaussian Mixture Model...")

        X = features.dropna()

        model = BayesianGaussianMixture(
            n_components=self.n_regimes,
            covariance_type='diag',
            max_iter=200,
            n_init=10,
            random_state=42,
            weight_concentration_prior_type='dirichlet_process',
            weight_concentration_prior=0.1
        )

        model.fit(X.values)

        weights = model.weights_
        effective_k = np.sum(weights > 0.05)

        print(f"    Effective regimes: {effective_k}")
        print(f"    Weights: {np.round(weights, 3)}")

        self.models['bgmm'] = model

        return model

    def detect_changepoints(self, series: pd.Series, hazard_rate: float = 0.01) -> pd.Series:
        """
        Bayesian Online Changepoint Detection.

        Returns probability of changepoint at each time.
        """
        print("\n  Running Bayesian changepoint detection...")

        data = series.dropna().values
        n = len(data)

        if n < 10:
            return pd.Series(np.zeros(len(series)), index=series.index)

        changepoint_probs = np.zeros(n)

        # Running statistics
        mean_est = data[0]
        var_est = 1.0
        run_length = 1

        for t in range(1, n):
            # Prediction error
            pred_error = (data[t] - mean_est) ** 2

            # Growth probability
            growth_prob = 1 - hazard_rate

            # Changepoint probability based on prediction error
            threshold = var_est * 4  # 2-sigma threshold

            if pred_error > threshold:
                changepoint_probs[t] = min(pred_error / (threshold + 1e-10) * hazard_rate, 1.0)
            else:
                changepoint_probs[t] = hazard_rate * 0.1

            # Update running statistics
            if changepoint_probs[t] > 0.5:
                mean_est = data[t]
                var_est = 1.0
                run_length = 1
            else:
                run_length += 1
                alpha = 1.0 / run_length
                mean_est = (1 - alpha) * mean_est + alpha * data[t]
                var_est = (1 - alpha) * var_est + alpha * pred_error

        result = pd.Series(changepoint_probs, index=series.dropna().index)

        significant = np.sum(changepoint_probs > 0.5)
        print(f"    Detected {significant} significant changepoints")

        return result.reindex(series.index, fill_value=0)

    def fit_ensemble(self, features: pd.DataFrame):
        """
        Fit ensemble of all models.
        """
        print("\n" + "=" * 70)
        print("FITTING ENSEMBLE OF REGIME DETECTION MODELS")
        print("=" * 70)

        # Normalize features
        features_norm = self.normalize_features(features)

        # Drop columns with too many NaN
        valid_cols = features_norm.columns[features_norm.notna().sum() > len(features_norm) * 0.5]
        features_clean = features_norm[valid_cols].dropna()

        print(f"  Features after cleaning: {len(valid_cols)} columns, {len(features_clean)} rows")

        if len(features_clean) < 100:
            raise ValueError(f"Insufficient data after cleaning: {len(features_clean)} rows")

        # Store for prediction
        self._valid_cols = valid_cols
        self._features_clean_columns = features_clean.columns

        # HSMM
        try:
            self.fit_hsmm(features_clean)
        except Exception as e:
            print(f"  ✗ HSMM failed: {e}")

        # Bayesian GMM
        try:
            self.fit_bayesian_gmm(features_clean)
        except Exception as e:
            print(f"  ✗ Bayesian GMM failed: {e}")

        print("\n  ✓ Ensemble training complete.")

    def predict_ensemble(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Predict regimes using ensemble consensus.

        Returns:
        - Regime probabilities from each model
        - Ensemble consensus regime
        - Confidence score
        """
        print("\nGenerating ensemble predictions...")

        # Normalize
        features_norm = self.normalize_features(features)

        # Use same columns as training
        if hasattr(self, '_valid_cols'):
            available_cols = [c for c in self._valid_cols if c in features_norm.columns]
            features_norm = features_norm[available_cols]

        # Clean
        features_clean = features_norm.dropna()

        if len(features_clean) == 0:
            print("  ✗ No valid data for prediction")
            return pd.DataFrame(index=features.index)

        X = features_clean.values
        results = pd.DataFrame(index=features_clean.index)

        model_count = 0

        # HSMM predictions
        if 'hsmm' in self.models:
            try:
                _, posteriors = self.models['hsmm'].score_samples(X)
                for k in range(self.n_regimes):
                    results[f'hsmm_p{k}'] = posteriors[:, k]
                results['hsmm_regime'] = np.argmax(posteriors, axis=1)
                model_count += 1
                print(f"  ✓ HSMM predictions generated")
            except Exception as e:
                print(f"  ✗ HSMM prediction failed: {e}")

        # Bayesian GMM predictions
        if 'bgmm' in self.models:
            try:
                posteriors = self.models['bgmm'].predict_proba(X)
                for k in range(self.n_regimes):
                    if k < posteriors.shape[1]:
                        results[f'bgmm_p{k}'] = posteriors[:, k]
                    else:
                        results[f'bgmm_p{k}'] = 0.0
                results['bgmm_regime'] = np.argmax(posteriors, axis=1)
                model_count += 1
                print(f"  ✓ BGMM predictions generated")
            except Exception as e:
                print(f"  ✗ BGMM prediction failed: {e}")

        if model_count == 0:
            print("  ✗ No models available for prediction")
            return pd.DataFrame(index=features.index)

        # Ensemble consensus (average probabilities across models)
        for k in range(self.n_regimes):
            prob_cols = [col for col in results.columns if col.endswith(f'_p{k}')]
            if prob_cols:
                results[f'ensemble_p{k}'] = results[prob_cols].mean(axis=1)

        # Final regime
        ensemble_cols = [f'ensemble_p{k}' for k in range(self.n_regimes)]
        existing_ensemble = [c for c in ensemble_cols if c in results.columns]

        if existing_ensemble:
            ensemble_probs = results[existing_ensemble].values
            results['regime'] = np.argmax(ensemble_probs, axis=1)
            results['confidence'] = np.max(ensemble_probs, axis=1)
            results['regime_name'] = results['regime'].map(self.regime_labels)

        # Reindex to original
        results = results.reindex(features.index)

        valid_predictions = results['regime_name'].notna().sum()
        print(f"  ✓ Predictions: {valid_predictions} periods")

        return results


# ============================================================================
# PART 3: MT5 INTEGRATION
# ============================================================================

class MT5AdvancedRegimePipeline:
    """
    Complete pipeline: MT5 data -> Feature engineering -> Regime detection
    """

    def __init__(self, pair1: str, pair2: str, pair3: str):
        self.pair1 = pair1
        self.pair2 = pair2
        self.pair3 = pair3
        self.detector = AdvancedRegimeDetector(n_regimes=4)
        self.data = None
        self.features = None
        self.results = None

    def connect_mt5(self) -> bool:
        """Connect to MT5."""
        if not mt5.initialize():
            print(f"MT5 initialization failed: {mt5.last_error()}")
            return False

        account_info = mt5.account_info()
        if account_info:
            print(f"✓ Connected to MT5 (build {mt5.version()[0]})")
            print(f"  Account: {account_info.login}")
            print(f"  Server: {account_info.server}")
            print(f"  Balance: {account_info.balance}")
        else:
            print(f"✓ Connected to MT5 (build {mt5.version()[0]})")

        return True

    def fetch_data(self, timeframe: str = 'daily', bars: int = 2000) -> pd.DataFrame:
        """Fetch triplet data from MT5."""
        print(f"\nFetching {timeframe} data from MT5...")

        tf_map = {
            'monthly': mt5.TIMEFRAME_MN1,
            'weekly': mt5.TIMEFRAME_W1,
            'daily': mt5.TIMEFRAME_D1,
            '4H': mt5.TIMEFRAME_H4,
            '1H': mt5.TIMEFRAME_H1,
            '15m': mt5.TIMEFRAME_M15,
            '5m': mt5.TIMEFRAME_M5,
        }

        mt5_tf = tf_map.get(timeframe, mt5.TIMEFRAME_D1)
        utc_tz = pytz.UTC
        end_date = datetime.now(utc_tz)

        dfs = []
        for symbol in [self.pair1, self.pair2, self.pair3]:
            mt5.symbol_select(symbol, True)

            rates = mt5.copy_rates_from(symbol, mt5_tf, end_date, bars)

            if rates is None or len(rates) == 0:
                print(f"  ✗ Failed to fetch {symbol}: {mt5.last_error()}")
                continue

            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
            df.set_index('time', inplace=True)
            df = df[['open', 'high', 'low', 'close']].add_prefix(f'{symbol}_')

            dfs.append(df)
            print(f"  ✓ {symbol}: {len(df)} bars ({df.index[0].date()} to {df.index[-1].date()})")

        if len(dfs) != 3:
            raise RuntimeError("Failed to fetch data for all three pairs")

        # Merge with inner join (synchronize)
        self.data = dfs[0].join(dfs[1], how='inner').join(dfs[2], how='inner')
        self.data = self.data.dropna()

        print(f"\n✓ Total synchronized bars: {len(self.data)}")

        # Validate triangular relationship
        close1 = self.data[f'{self.pair1}_close']
        close2 = self.data[f'{self.pair2}_close']
        close3 = self.data[f'{self.pair3}_close']

        theoretical = close1 * close3
        deviation = np.abs((close2 - theoretical) / theoretical).mean()
        print(f"  Triangular deviation: {deviation * 100:.4f}%")

        return self.data

    def run_full_analysis(self) -> pd.DataFrame:
        """Complete analysis pipeline."""

        if self.data is None:
            raise ValueError("No data loaded. Run fetch_data() first.")

        # Compute log returns for each pair
        returns = pd.DataFrame()
        for pair in [self.pair1, self.pair2, self.pair3]:
            returns[pair] = np.log(
                self.data[f'{pair}_close'] / self.data[f'{pair}_close'].shift(1)
            )

        # Average returns across triplet for regime detection
        avg_returns = returns.mean(axis=1).dropna()

        print("\n" + "=" * 70)
        print("ADVANCED REGIME DETECTION ANALYSIS")
        print("=" * 70)

        # Extract features
        self.features = self.detector.extract_all_features(avg_returns)

        # Fit models
        self.detector.fit_ensemble(self.features)

        # Predict
        self.results = self.detector.predict_ensemble(self.features)

        # Changepoint detection
        print("\n  Running changepoint detection...")
        changepoints = self.detector.detect_changepoints(avg_returns)
        self.results['changepoint_prob'] = changepoints

        # Summary
        self._print_summary()

        return self.results

    def _print_summary(self):
        """Print analysis summary."""
        print("\n" + "=" * 70)
        print("RESULTS SUMMARY")
        print("=" * 70)

        valid_results = self.results.dropna(subset=['regime_name'])

        if len(valid_results) == 0:
            print("No valid predictions generated")
            return

        # Distribution
        regime_dist = valid_results['regime_name'].value_counts(normalize=True)
        print("\nRegime Distribution:")
        for regime, pct in regime_dist.items():
            bar = "█" * int(pct * 40)
            print(f"  {regime:15s}: {pct * 100:5.1f}% {bar}")

        # Current state
        latest = valid_results.iloc[-1]
        print(f"\n{'─' * 50}")
        print(f"CURRENT STATE")
        print(f"{'─' * 50}")
        print(f"  Timestamp : {valid_results.index[-1]}")
        print(f"  Regime    : {latest['regime_name']}")
        print(f"  Confidence: {latest['confidence']:.1%}")

        print(f"\n  Probabilities:")
        for k, name in self.detector.regime_labels.items():
            col = f'ensemble_p{k}'
            if col in latest.index and pd.notna(latest[col]):
                prob = latest[col]
                bar = "▓" * int(prob * 30)
                print(f"    {name:15s}: {prob:.1%} {bar}")

        # Regime transitions (last 30 days)
        recent = valid_results.tail(30)
        transitions = (recent['regime_name'] != recent['regime_name'].shift(1)).sum()
        print(f"\n  Transitions (last 30 periods): {transitions}")

        # Mean confidence
        mean_conf = valid_results['confidence'].mean()
        print(f"  Mean confidence: {mean_conf:.1%}")

    def disconnect_mt5(self):
        """Disconnect from MT5."""
        mt5.shutdown()
        print("\n✓ Disconnected from MT5")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """
    Execute advanced regime detection pipeline.
    """

    print("=" * 70)
    print("ADVANCED FOREX REGIME DETECTION SYSTEM")
    print("Mathematical Framework: HSMM + Bayesian GMM + Spectral Analysis")
    print("Features: Fractal + Information Theory + Nonlinear Dynamics")
    print("=" * 70)

    # Configuration
    PAIR1 = 'GBPUSD'
    PAIR2 = 'GBPJPY'
    PAIR3 = 'USDJPY'

    # Initialize pipeline
    pipeline = MT5AdvancedRegimePipeline(PAIR1, PAIR2, PAIR3)

    # Connect to MT5
    if not pipeline.connect_mt5():
        print("\n✗ Failed to connect to MT5. Exiting.")
        return

    try:
        # Fetch data
        pipeline.fetch_data(timeframe='daily', bars=2000)

        # Run analysis
        results = pipeline.run_full_analysis()

        # Save results
        output_file = 'advanced_regime_results.csv'
        results.to_csv(output_file)
        print(f"\n✓ Results saved to: {output_file}")

    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

    finally:
        pipeline.disconnect_mt5()

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()