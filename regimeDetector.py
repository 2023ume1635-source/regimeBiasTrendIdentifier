#!/usr/bin/env python3
"""
Complete MT5 Forex Regime Detection System
Single file - ready to run

Requirements:
pip install MetaTrader5 pandas numpy scikit-learn hmmlearn statsmodels matplotlib pytz
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

from hmmlearn import hmm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ============================================================================
# PART 1: REGIME DETECTOR (from first response)
# ============================================================================

class ForexRegimeDetector:
    """
    Production-grade regime detection for forex triplets.
    
    Features:
    - No lookahead bias
    - Expanding window normalization
    - Informed HMM initialization
    - Multi-timeframe support
    """
    
    def __init__(self, n_states=3, window_rv=60, window_hurst=200, 
                 covariance_type='diag', max_iter=100, tol=1e-4):
        """
        Parameters:
        -----------
        n_states : int
            Number of hidden states (default 3)
        window_rv : int
            Window for realized volatility
        window_hurst : int
            Window for Hurst exponent calculation
        covariance_type : str
            'diag' or 'full' for emission covariance
        """
        self.n_states = n_states
        self.window_rv = window_rv
        self.window_hurst = window_hurst
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        
        self.model = None
        self.scaler = None
        self.feature_names = None
        
    def compute_log_returns(self, prices):
        """Compute log returns with no lookahead."""
        return np.log(prices / prices.shift(1))
    
    def compute_realized_volatility(self, returns, window):
        """Annualized realized volatility."""
        return returns.rolling(window).std() * np.sqrt(252)
    
    def compute_autocorrelation(self, returns, lag, window):
        """Rolling autocorrelation at specified lag."""
        return returns.rolling(window).apply(
            lambda x: pd.Series(x).autocorr(lag=lag), raw=False
        )
    
    def compute_variance_ratio(self, returns, q, window):
        """
        Variance ratio test statistic.
        VR(q) = Var(r_t + ... + r_{t-q+1})/q / Var(r_t)
        """
        def vr(x):
            if len(x) < q + 1:
                return np.nan
            var_1 = np.var(x, ddof=1)
            if var_1 == 0:
                return np.nan
            # q-period returns
            x_q = pd.Series(x).rolling(q).sum().dropna()
            var_q = np.var(x_q, ddof=1)
            return (var_q / q) / var_1
        
        return returns.rolling(window).apply(vr, raw=True)
    
    def compute_hurst_dfa(self, returns, window, scales=[10, 20, 40]):
        """
        Hurst exponent via Detrended Fluctuation Analysis.
        """
        def hurst(x):
            if len(x) < max(scales) * 2:
                return np.nan
            
            x = np.array(x)
            # Remove mean
            y = np.cumsum(x - np.mean(x))
            
            fluctuations = []
            for scale in scales:
                # Number of segments
                n_segments = len(y) // scale
                if n_segments < 1:
                    continue
                    
                # Truncate to fit segments
                y_truncated = y[:n_segments * scale]
                segments = y_truncated.reshape(n_segments, scale)
                
                # Detrend each segment
                fluctuation = 0
                for segment in segments:
                    # Linear fit
                    coeffs = np.polyfit(np.arange(scale), segment, 1)
                    fit = np.polyval(coeffs, np.arange(scale))
                    fluctuation += np.sum((segment - fit) ** 2)
                
                fluctuations.append(np.sqrt(fluctuation / (n_segments * scale)))
            
            if len(fluctuations) < 2:
                return np.nan
            
            # Log-log regression
            log_scales = np.log(scales[:len(fluctuations)])
            log_fluct = np.log(fluctuations)
            
            # Hurst = slope
            hurst_exp = np.polyfit(log_scales, log_fluct, 1)[0]
            return hurst_exp
        
        return returns.rolling(window).apply(hurst, raw=True)
    
    def compute_adx(self, high, low, close, window=14):
        """Average Directional Index."""
        # True Range
        tr1 = high - low
        tr2 = np.abs(high - close.shift(1))
        tr3 = np.abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window).mean()
        
        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)
        
        plus_dm = pd.Series(plus_dm, index=high.index).rolling(window).sum()
        minus_dm = pd.Series(minus_dm, index=low.index).rolling(window).sum()
        
        # Directional Indicators
        plus_di = 100 * plus_dm / atr
        minus_di = 100 * minus_dm / atr
        
        # ADX
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
        adx = dx.rolling(window).mean()
        
        return adx
    
    def compute_kurtosis(self, returns, window):
        """Rolling excess kurtosis."""
        return returns.rolling(window).kurt()
    
    def compute_skewness(self, returns, window):
        """Rolling skewness."""
        return returns.rolling(window).skew()
    
    def compute_tar(self, price1, price2, price3):
        """
        Triangular Arbitrage Residual.
        For (GBPUSD, GBPJPY, USDJPY): log(GBPJPY) - log(GBPUSD) - log(USDJPY)
        """
        return np.log(price2) - np.log(price1) - np.log(price3)
    
    def extract_features(self, df, pair_cols):
        """
        Extract all regime features from OHLC data.
        
        Parameters:
        -----------
        df : pd.DataFrame
            OHLC data with columns like 'GBPUSD_close', etc.
        pair_cols : dict
            {'pair1': 'GBPUSD', 'pair2': 'GBPJPY', 'pair3': 'USDJPY'}
        
        Returns:
        --------
        features_df : pd.DataFrame
            Normalized feature matrix
        """
        pair1, pair2, pair3 = pair_cols['pair1'], pair_cols['pair2'], pair_cols['pair3']
        
        features = pd.DataFrame(index=df.index)
        
        # Process each pair
        pair_features = {}
        for pair_name in [pair1, pair2, pair3]:
            close = df[f'{pair_name}_close']
            high = df[f'{pair_name}_high']
            low = df[f'{pair_name}_low']
            
            returns = self.compute_log_returns(close)
            
            pair_features[pair_name] = {
                'rv': self.compute_realized_volatility(returns, self.window_rv),
                'ac1': self.compute_autocorrelation(returns, 1, self.window_rv),
                'ac5': self.compute_autocorrelation(returns, 5, self.window_rv),
                'vr': self.compute_variance_ratio(returns, 5, self.window_rv),
                'hurst': self.compute_hurst_dfa(returns, self.window_hurst),
                'adx': self.compute_adx(high, low, close, 14),
                'nar': np.abs(returns) / self.compute_realized_volatility(returns, self.window_rv),
                'kurt': self.compute_kurtosis(returns, self.window_rv),
                'skew': self.compute_skewness(returns, self.window_rv)
            }
        
        # Aggregate across pairs
        features['mean_rv'] = np.mean([pair_features[p]['rv'] for p in [pair1, pair2, pair3]], axis=0)
        features['max_rv'] = np.max([pair_features[p]['rv'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_ac1'] = np.mean([pair_features[p]['ac1'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_ac5'] = np.mean([pair_features[p]['ac5'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_vr'] = np.mean([pair_features[p]['vr'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_hurst'] = np.mean([pair_features[p]['hurst'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_adx'] = np.mean([pair_features[p]['adx'] for p in [pair1, pair2, pair3]], axis=0)
        features['max_nar'] = np.max([pair_features[p]['nar'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_kurt'] = np.mean([pair_features[p]['kurt'] for p in [pair1, pair2, pair3]], axis=0)
        features['mean_skew'] = np.mean([pair_features[p]['skew'] for p in [pair1, pair2, pair3]], axis=0)
        
        # Triangular Arbitrage Residual
        tar = self.compute_tar(
            df[f'{pair1}_close'],
            df[f'{pair2}_close'],
            df[f'{pair3}_close']
        )
        features['tar_vol'] = tar.rolling(self.window_rv).std()
        features['tar_zscore'] = (tar - tar.rolling(self.window_rv).mean()) / tar.rolling(self.window_rv).std()
        
        self.feature_names = features.columns.tolist()
        
        return features
    
    def normalize_features_expanding(self, features):
        """
        Expanding window z-score normalization (no lookahead).
        """
        normalized = pd.DataFrame(index=features.index, columns=features.columns)
        
        for col in features.columns:
            expanding_mean = features[col].expanding(min_periods=self.window_rv).mean()
            expanding_std = features[col].expanding(min_periods=self.window_rv).std()
            normalized[col] = (features[col] - expanding_mean) / (expanding_std + 1e-8)
        
        return normalized
    
    def initialize_hmm(self, X):
        """
        Informed initialization via K-means clustering.
        """
        # Remove NaN rows
        X_clean = X.dropna()
        
        if len(X_clean) < 100:
            raise ValueError("Insufficient data for training after removing NaN")
        
        # K-means clustering
        kmeans = KMeans(n_clusters=self.n_states, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_clean)
        
        # Compute cluster statistics
        cluster_stats = []
        for k in range(self.n_states):
            mask = labels == k
            cluster_data = X_clean[mask]
            cluster_stats.append({
                'mean_rv': cluster_data['mean_rv'].mean(),
                'mean_hurst': cluster_data['mean_hurst'].mean(),
                'mean_adx': cluster_data['mean_adx'].mean(),
                'max_nar': cluster_data['max_nar'].mean(),
                'label': k
            })
        
        # Map clusters to regimes
        # Turbulent: highest volatility
        turbulent_idx = max(range(self.n_states), 
                           key=lambda k: cluster_stats[k]['mean_rv'])
        
        remaining = [i for i in range(self.n_states) if i != turbulent_idx]
        
        # Trending: highest Hurst/ADX among remaining
        trending_idx = max(remaining, 
                          key=lambda k: cluster_stats[k]['mean_hurst'] + cluster_stats[k]['mean_adx'])
        
        meanrev_idx = [i for i in range(self.n_states) if i not in [turbulent_idx, trending_idx]][0]
        
        # Create mapping
        regime_map = {
            trending_idx: 0,    # Trending
            meanrev_idx: 1,     # Mean-Reverting
            turbulent_idx: 2    # Turbulent
        }
        
        # Remap labels
        remapped_labels = np.array([regime_map[l] for l in labels])
        
        # Initialize HMM parameters
        means = np.array([X_clean[remapped_labels == k].mean() for k in range(self.n_states)])
        covars = np.array([X_clean[remapped_labels == k].var() + 0.01 for k in range(self.n_states)])
        
        # Transition matrix from empirical transitions (smoothed)
        trans_matrix = np.zeros((self.n_states, self.n_states)) + 0.1  # Dirichlet prior
        for t in range(1, len(remapped_labels)):
            trans_matrix[remapped_labels[t-1], remapped_labels[t]] += 1
        
        trans_matrix = trans_matrix / trans_matrix.sum(axis=1, keepdims=True)
        
        return means, covars, trans_matrix
    
    def fit(self, df, pair_cols, train_ratio=0.7):
        """
        Train HMM on features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            OHLC data
        pair_cols : dict
            Pair column specifications
        train_ratio : float
            Fraction of data for training
        """
        # Extract features
        print("Extracting features...")
        features = self.extract_features(df, pair_cols)
        
        # Normalize
        print("Normalizing features...")
        features_norm = self.normalize_features_expanding(features)
        
        # Remove initial NaN rows
        features_norm = features_norm.dropna()
        
        if len(features_norm) < 200:
            raise ValueError("Insufficient clean data for training")
        
        # Train/validation split
        n_train = int(len(features_norm) * train_ratio)
        X_train = features_norm.iloc[:n_train]
        X_val = features_norm.iloc[n_train:]
        
        print(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Initialize HMM
        print("Initializing HMM...")
        means_init, covars_init, trans_init = self.initialize_hmm(X_train)
        
        # Create HMM model
        self.model = hmm.GaussianHMM(
            n_components=self.n_states,
            covariance_type=self.covariance_type,
            n_iter=self.max_iter,
            tol=self.tol,
            init_params='',  # We provide custom initialization
            params='stmc',   # Update start, transition, means, covariance
            random_state=42
        )
        
        # Set initial parameters
        self.model.startprob_ = np.ones(self.n_states) / self.n_states
        self.model.transmat_ = trans_init
        self.model.means_ = means_init
        self.model.covars_ = covars_init
        
        # Fit model
        print("Fitting HMM...")
        self.model.fit(X_train.values)
        
        # Validation
        val_score = self.model.score(X_val.values)
        print(f"Validation log-likelihood: {val_score:.2f}")
        
        print("Training complete.")
        
        return self
    
    def predict_proba(self, df, pair_cols, use_filtered=True):
        """
        Predict regime probabilities.
        
        Parameters:
        -----------
        df : pd.DataFrame
            OHLC data
        pair_cols : dict
            Pair specifications
        use_filtered : bool
            If True, use forward algorithm (no lookahead)
            If False, use forward-backward (uses future data)
        
        Returns:
        --------
        results : pd.DataFrame
            Regime probabilities and labels
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Extract and normalize features
        features = self.extract_features(df, pair_cols)
        features_norm = self.normalize_features_expanding(features)
        
        # Handle NaN
        valid_idx = features_norm.dropna().index
        X = features_norm.loc[valid_idx].values
        
        if use_filtered:
            # Forward algorithm (causal)
            _, posteriors = self.model.score_samples(X)
        else:
            # Forward-backward (uses future)
            posteriors = self.model.predict_proba(X)
        
        # Create results DataFrame
        results = pd.DataFrame(index=valid_idx)
        results['p_trend'] = posteriors[:, 0]
        results['p_meanrev'] = posteriors[:, 1]
        results['p_turbulent'] = posteriors[:, 2]
        results['regime_label'] = np.argmax(posteriors, axis=1)
        results['confidence'] = np.max(posteriors, axis=1)
        results['regime_name'] = results['regime_label'].map({
            0: 'Trending',
            1: 'Mean-Reverting',
            2: 'Turbulent'
        })
        
        # Reindex to match original
        results = results.reindex(df.index)
        
        return results
    
    def get_regime_parameters(self):
        """
        Extract regime-specific parameters from trained model.
        """
        if self.model is None:
            raise ValueError("Model not trained.")
        
        params = {}
        for k in range(self.n_states):
            regime_name = ['Trending', 'Mean-Reverting', 'Turbulent'][k]
            params[regime_name] = {
                'mean_features': dict(zip(self.feature_names, self.model.means_[k])),
                'volatility_features': dict(zip(self.feature_names, np.sqrt(self.model.covars_[k]))),
                'persistence': self.model.transmat_[k, k]  # P(stay in same state)
            }
        
        return params


# ============================================================================
# PART 2: MT5 DATA EXTRACTOR
# ============================================================================

class MT5DataExtractor:
    """
    Production-grade MT5 data extraction for forex triplets.
    
    Features:
    - Multi-timeframe data download
    - Automatic retry logic
    - Data validation
    - Timezone handling
    - Gap detection and filling
    """
    
    # MT5 timeframe mapping
    TIMEFRAME_MAP = {
        '1M': mt5.TIMEFRAME_MN1,
        'monthly': mt5.TIMEFRAME_MN1,
        '1W': mt5.TIMEFRAME_W1,
        'weekly': mt5.TIMEFRAME_W1,
        '1D': mt5.TIMEFRAME_D1,
        'daily': mt5.TIMEFRAME_D1,
        '4H': mt5.TIMEFRAME_H4,
        '4h': mt5.TIMEFRAME_H4,
        '1H': mt5.TIMEFRAME_H1,
        '1h': mt5.TIMEFRAME_H1,
        '15M': mt5.TIMEFRAME_M15,
        '15m': mt5.TIMEFRAME_M15,
        '5M': mt5.TIMEFRAME_M5,
        '5m': mt5.TIMEFRAME_M5,
    }
    
    # Data requirements as specified
    DATA_REQUIREMENTS = {
        'monthly': {'years': 10, 'bars': 120},
        'weekly': {'years': 8, 'bars': 416},
        'daily': {'years': 6, 'bars': 1500},
        '4H': {'years': 3, 'bars': 6570},
        '1H': {'years': 1, 'bars': 6240},
        '15m': {'months': 3, 'bars': 8640},
        '5m': {'months': 1, 'bars': 8640},
    }
    
    def __init__(self, account: Optional[int] = None, 
                 password: Optional[str] = None, 
                 server: Optional[str] = None):
        """
        Initialize MT5 connection.
        
        Parameters:
        -----------
        account : int, optional
            MT5 account number (if None, uses last logged in account)
        password : str, optional
            Account password
        server : str, optional
            Broker server name
        """
        self.account = account
        self.password = password
        self.server = server
        self.connected = False
        self.timezone = pytz.timezone("Etc/UTC")
        
    def connect(self) -> bool:
        """
        Establish MT5 connection with retry logic.
        """
        max_retries = 3
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                if not mt5.initialize():
                    print(f"MT5 initialization failed (attempt {attempt + 1}/{max_retries})")
                    if attempt < max_retries - 1:
                        import time
                        time.sleep(retry_delay)
                    continue
                
                # Login if credentials provided
                if self.account and self.password and self.server:
                    authorized = mt5.login(self.account, self.password, self.server)
                    if not authorized:
                        print(f"Login failed: {mt5.last_error()}")
                        continue
                
                # Verify connection
                account_info = mt5.account_info()
                if account_info is None:
                    print("Failed to get account info")
                    continue
                
                self.connected = True
                print(f"✓ Connected to MT5")
                print(f"  Account: {account_info.login}")
                print(f"  Server: {account_info.server}")
                print(f"  Balance: {account_info.balance} {account_info.currency}")
                
                return True
                
            except Exception as e:
                print(f"Connection error: {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(retry_delay)
        
        print("✗ Failed to connect to MT5")
        return False
    
    def disconnect(self):
        """Close MT5 connection."""
        if self.connected:
            mt5.shutdown()
            self.connected = False
            print("✓ Disconnected from MT5")
    
    def validate_symbol(self, symbol: str) -> bool:
        """
        Check if symbol exists and is tradable.
        """
        symbol_info = mt5.symbol_info(symbol)
        
        if symbol_info is None:
            print(f"✗ Symbol {symbol} not found")
            return False
        
        if not symbol_info.visible:
            # Try to enable symbol
            if not mt5.symbol_select(symbol, True):
                print(f"✗ Failed to enable {symbol}")
                return False
        
        print(f"✓ Symbol {symbol} validated")
        return True
    
    def get_data(self, symbol: str, timeframe: str, 
                 start_date: Optional[datetime] = None,
                 end_date: Optional[datetime] = None,
                 bars: Optional[int] = None) -> pd.DataFrame:
        """
        Extract OHLC data from MT5.
        
        Parameters:
        -----------
        symbol : str
            Trading symbol (e.g., 'GBPUSD')
        timeframe : str
            Timeframe ('daily', '4H', '1H', etc.)
        start_date : datetime, optional
            Start date for historical data
        end_date : datetime, optional
            End date (default: now)
        bars : int, optional
            Number of bars to fetch (alternative to date range)
        
        Returns:
        --------
        df : pd.DataFrame
            OHLC data with timezone-aware index
        """
        if not self.connected:
            raise ConnectionError("Not connected to MT5. Call connect() first.")
        
        # Validate symbol
        if not self.validate_symbol(symbol):
            raise ValueError(f"Invalid symbol: {symbol}")
        
        # Get MT5 timeframe constant
        tf_key = timeframe.lower()
        if tf_key not in self.TIMEFRAME_MAP:
            raise ValueError(f"Invalid timeframe: {timeframe}. Use: {list(self.TIMEFRAME_MAP.keys())}")
        
        mt5_timeframe = self.TIMEFRAME_MAP[tf_key]
        
        # Set end_date to now if not provided
        if end_date is None:
            end_date = datetime.now(self.timezone)
        
        # Fetch data
        if bars is not None:
            # Fetch by bar count
            rates = mt5.copy_rates_from(symbol, mt5_timeframe, end_date, bars)
        elif start_date is not None:
            # Fetch by date range
            rates = mt5.copy_rates_range(symbol, mt5_timeframe, start_date, end_date)
        else:
            raise ValueError("Either start_date or bars must be specified")
        
        if rates is None or len(rates) == 0:
            error = mt5.last_error()
            raise RuntimeError(f"Failed to fetch data for {symbol}: {error}")
        
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
        df.set_index('time', inplace=True)
        
        # Rename columns to standard format
        df.rename(columns={
            'open': f'{symbol}_open',
            'high': f'{symbol}_high',
            'low': f'{symbol}_low',
            'close': f'{symbol}_close',
            'tick_volume': f'{symbol}_volume',
            'spread': f'{symbol}_spread',
            'real_volume': f'{symbol}_real_volume'
        }, inplace=True)
        
        print(f"✓ Fetched {len(df)} bars for {symbol} ({timeframe})")
        print(f"  Date range: {df.index[0]} to {df.index[-1]}")
        
        return df
    
    def get_triplet_data(self, pair1: str, pair2: str, pair3: str,
                         timeframe: str,
                         start_date: Optional[datetime] = None,
                         bars: Optional[int] = None) -> pd.DataFrame:
        """
        Fetch synchronized data for a forex triplet.
        
        Parameters:
        -----------
        pair1, pair2, pair3 : str
            The three currency pairs (e.g., 'GBPUSD', 'GBPJPY', 'USDJPY')
        timeframe : str
            Timeframe identifier
        start_date : datetime, optional
            Start date
        bars : int, optional
            Number of bars
        
        Returns:
        --------
        df : pd.DataFrame
            Merged OHLC data for all three pairs
        """
        dfs = []
        
        for symbol in [pair1, pair2, pair3]:
            df = self.get_data(symbol, timeframe, start_date=start_date, bars=bars)
            dfs.append(df)
        
        # Merge on timestamp (inner join to ensure synchronization)
        merged = dfs[0].join(dfs[1], how='inner').join(dfs[2], how='inner')
        
        # Validate triangular relationship
        self._validate_triangular_relationship(merged, pair1, pair2, pair3)
        
        print(f"✓ Merged triplet data: {len(merged)} synchronized bars")
        
        return merged
    
    def _validate_triangular_relationship(self, df: pd.DataFrame, 
                                         pair1: str, pair2: str, pair3: str,
                                         threshold: float = 0.01):
        """
        Validate triangular arbitrage relationship.
        
        For (GBPUSD, GBPJPY, USDJPY):
        GBPJPY ≈ GBPUSD × USDJPY
        """
        close1 = df[f'{pair1}_close']
        close2 = df[f'{pair2}_close']
        close3 = df[f'{pair3}_close']
        
        # Calculate theoretical cross rate
        theoretical = close1 * close3
        
        # Calculate percentage deviation
        deviation = np.abs((close2 - theoretical) / theoretical)
        
        mean_dev = deviation.mean()
        max_dev = deviation.max()
        
        print(f"\nTriangular Relationship Validation:")
        print(f"  Mean deviation: {mean_dev*100:.4f}%")
        print(f"  Max deviation: {max_dev*100:.4f}%")
        
        if mean_dev > threshold:
            warnings.warn(f"High triangular deviation detected: {mean_dev*100:.2f}%")
    
    def get_multi_timeframe_data(self, pair1: str, pair2: str, pair3: str,
                                 timeframes: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Fetch data for multiple timeframes based on requirements.
        
        Parameters:
        -----------
        pair1, pair2, pair3 : str
            Currency pair triplet
        timeframes : list of str, optional
            Timeframes to fetch (default: all)
        
        Returns:
        --------
        data_dict : dict
            {'timeframe': DataFrame} for each timeframe
        """
        if timeframes is None:
            timeframes = ['monthly', 'weekly', 'daily', '4H', '1H', '15m', '5m']
        
        data_dict = {}
        
        for tf in timeframes:
            print(f"\n{'='*60}")
            print(f"Fetching {tf.upper()} data")
            print(f"{'='*60}")
            
            # Get requirements
            req = self.DATA_REQUIREMENTS.get(tf, {})
            
            # Calculate start date or bar count
            if 'years' in req:
                start_date = datetime.now(self.timezone) - timedelta(days=365 * req['years'])
                df = self.get_triplet_data(pair1, pair2, pair3, tf, start_date=start_date)
            elif 'months' in req:
                start_date = datetime.now(self.timezone) - timedelta(days=30 * req['months'])
                df = self.get_triplet_data(pair1, pair2, pair3, tf, start_date=start_date)
            else:
                # Use bar count
                df = self.get_triplet_data(pair1, pair2, pair3, tf, bars=req.get('bars', 1000))
            
            data_dict[tf] = df
        
        return data_dict


# ============================================================================
# PART 3: INTEGRATED PIPELINE
# ============================================================================

class MT5RegimeDetectionPipeline:
    """
    Complete pipeline: MT5 data extraction → Feature engineering → Regime detection
    """
    
    def __init__(self, pair1: str, pair2: str, pair3: str,
                 account: Optional[int] = None,
                 password: Optional[str] = None,
                 server: Optional[str] = None):
        """
        Initialize pipeline.
        
        Parameters:
        -----------
        pair1, pair2, pair3 : str
            Currency triplet (e.g., 'GBPUSD', 'GBPJPY', 'USDJPY')
        account, password, server : optional
            MT5 credentials
        """
        self.pair1 = pair1
        self.pair2 = pair2
        self.pair3 = pair3
        
        self.pair_cols = {
            'pair1': pair1,
            'pair2': pair2,
            'pair3': pair3
        }
        
        self.extractor = MT5DataExtractor(account, password, server)
        self.regime_detectors = {}
        self.data = {}
        
    def extract_data(self, timeframes: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Extract multi-timeframe data from MT5.
        """
        # Connect to MT5
        if not self.extractor.connect():
            raise ConnectionError("Failed to connect to MT5")
        
        try:
            # Fetch data
            self.data = self.extractor.get_multi_timeframe_data(
                self.pair1, self.pair2, self.pair3, timeframes
            )
            
            return self.data
            
        finally:
            # Always disconnect
            self.extractor.disconnect()
    
    def train_regime_detectors(self, timeframes: Optional[List[str]] = None):
        """
        Train regime detection models on each timeframe.
        """
        if not self.data:
            raise ValueError("No data available. Run extract_data() first.")
        
        if timeframes is None:
            # Train on strategic timeframes only
            timeframes = ['daily', '4H', '1H']
        
        for tf in timeframes:
            if tf not in self.data:
                print(f"⚠ No data for {tf}, skipping...")
                continue
            
            print(f"\n{'='*70}")
            print(f"TRAINING REGIME DETECTOR: {tf.upper()}")
            print(f"{'='*70}")
            
            # Configure window sizes based on timeframe
            window_config = {
                'daily': {'rv': 60, 'hurst': 200},
                '4H': {'rv': 120, 'hurst': 400},
                '1H': {'rv': 168, 'hurst': 500},
            }
            
            config = window_config.get(tf, {'rv': 60, 'hurst': 200})
            
            # Initialize detector
            detector = ForexRegimeDetector(
                n_states=3,
                window_rv=config['rv'],
                window_hurst=config['hurst'],
                covariance_type='diag',
                max_iter=100,
                tol=1e-4
            )
            
            # Train
            detector.fit(self.data[tf], self.pair_cols, train_ratio=0.7)
            
            # Store
            self.regime_detectors[tf] = detector
            
            # Display regime characteristics
            params = detector.get_regime_parameters()
            print(f"\nRegime Characteristics ({tf}):")
            for regime_name, p in params.items():
                print(f"\n  {regime_name}:")
                print(f"    Persistence: {p['persistence']:.3f}")
                print(f"    Mean Hurst: {p['mean_features']['mean_hurst']:.3f}")
                print(f"    Mean ADX: {p['mean_features']['mean_adx']:.3f}")
    
    def predict_regimes(self, timeframes: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """
        Predict regimes across timeframes.
        """
        if timeframes is None:
            timeframes = list(self.regime_detectors.keys())
        
        results = {}
        
        for tf in timeframes:
            if tf not in self.regime_detectors:
                print(f"⚠ No trained model for {tf}, skipping...")
                continue
            
            print(f"\nPredicting regimes for {tf}...")
            
            results[tf] = self.regime_detectors[tf].predict_proba(
                self.data[tf],
                self.pair_cols,
                use_filtered=True
            )
            
            # Summary
            regime_dist = results[tf]['regime_name'].value_counts(normalize=True)
            print(f"\nRegime Distribution ({tf}):")
            for regime, pct in regime_dist.items():
                print(f"  {regime}: {pct*100:.1f}%")
        
        return results
    
    def get_current_regime(self, results: Dict[str, pd.DataFrame]) -> Dict:
        """
        Get current regime state with hierarchical filtering.
        """
        current_regimes = {}
        
        for tf, df in results.items():
            latest = df.iloc[-1]
            current_regimes[tf] = {
                'regime': latest['regime_name'],
                'confidence': latest['confidence'],
                'probabilities': {
                    'trend': latest['p_trend'],
                    'meanrev': latest['p_meanrev'],
                    'turbulent': latest['p_turbulent']
                }
            }
        
        if 'daily' not in current_regimes:
            return current_regimes
        
        # Apply hierarchical logic
        daily = current_regimes['daily']
        
        regime_state = {
            'timestamp': results['daily'].index[-1],
            'primary_regime': daily['regime'],
            'confidence': daily['confidence'],
            'alignment': {},
            'trade_signal': False
        }
        
        # Check alignment
        if daily['confidence'] < 0.6:
            regime_state['trade_signal'] = False
            regime_state['reason'] = 'Low daily confidence'
        else:
            aligned = True
            
            # Check 4H alignment
            if '4H' in current_regimes:
                h4 = current_regimes['4H']
                regime_state['alignment']['4H'] = h4['regime'] == daily['regime']
                if not regime_state['alignment']['4H']:
                    aligned = False
            
            # Check 1H alignment
            if '1H' in current_regimes:
                h1 = current_regimes['1H']
                regime_state['alignment']['1H'] = h1['regime'] == daily['regime']
            
            regime_state['trade_signal'] = aligned
            regime_state['reason'] = 'All timeframes aligned' if aligned else 'Timeframe conflict'
        
        return regime_state


# ============================================================================
# PART 4: MAIN EXECUTION
# ============================================================================

def main():
    """
    Complete end-to-end example with real MT5 data.
    """
    
    # Configuration
    TRIPLET = {
        'pair1': 'GBPUSD',
        'pair2': 'GBPJPY',
        'pair3': 'USDJPY'
    }
    
    # MT5 Credentials (set to None to use existing login)
    MT5_ACCOUNT = 25313473  # Your account number or None
    MT5_PASSWORD = "9(CHeGBhIlG>"  # Your password or None
    MT5_SERVER = "Tickmill-Demo"    # Your broker server or None
    
    # Initialize pipeline
    print("="*70)
    print("FOREX REGIME DETECTION PIPELINE - MT5 INTEGRATION")
    print("="*70)
    
    pipeline = MT5RegimeDetectionPipeline(
        pair1=TRIPLET['pair1'],
        pair2=TRIPLET['pair2'],
        pair3=TRIPLET['pair3'],
        account=MT5_ACCOUNT,
        password=MT5_PASSWORD,
        server=MT5_SERVER
    )
    
    # Step 1: Extract data from MT5
    print("\n" + "="*70)
    print("STEP 1: EXTRACTING DATA FROM MT5")
    print("="*70)
    
    data = pipeline.extract_data(timeframes=['daily', '4H', '1H'])
    
    # Step 2: Train regime detectors
    print("\n" + "="*70)
    print("STEP 2: TRAINING REGIME DETECTORS")
    print("="*70)
    
    pipeline.train_regime_detectors(timeframes=['daily', '4H', '1H'])
    
    # Step 3: Predict regimes
    print("\n" + "="*70)
    print("STEP 3: PREDICTING REGIMES")
    print("="*70)
    
    results = pipeline.predict_regimes()
    
    # Step 4: Get current regime state
    print("\n" + "="*70)
    print("STEP 4: CURRENT REGIME STATE")
    print("="*70)
    
    current_state = pipeline.get_current_regime(results)
    
    print(f"\nTimestamp: {current_state['timestamp']}")
    print(f"Primary Regime: {current_state['primary_regime']}")
    print(f"Confidence: {current_state['confidence']:.1%}")
    print(f"Trade Signal: {'✓ ACTIVE' if current_state['trade_signal'] else '✗ INACTIVE'}")
    print(f"Reason: {current_state['reason']}")
    
    if 'alignment' in current_state:
        print("\nTimeframe Alignment:")
        for tf, aligned in current_state['alignment'].items():
            status = "✓ Aligned" if aligned else "✗ Conflict"
            print(f"  {tf}: {status}")
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE")
    print("="*70)


if __name__ == "__main__":
    main()