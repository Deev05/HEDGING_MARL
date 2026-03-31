# lstm_features.py
"""
Feature engineering module for LSTM prediction
Creates sophisticated features from raw market data
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import talib  # Technical Analysis Library

class FeatureEngineer:
    """
    Creates advanced features for LSTM prediction including:
    - Technical indicators (RSI, MACD, Bollinger Bands)
    - Volatility features (realized, implied)
    - Options-specific features (Greeks, open interest)
    - Market microstructure features
    """
    
    def __init__(self):
        self.feature_names = []
        
    def _clean_numeric_columns(self, df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
        """
        Convert string columns with commas and symbols to numeric
        """
        df = df.copy()
        for col in columns:
            if col in df.columns:
                # Check if column is string type
                if df[col].dtype == 'object' or df[col].dtype == 'string':
                    print(f"   Cleaning column: {col}")
                    # Remove commas, currency symbols, etc.
                    df[col] = df[col].astype(str).str.replace(',', '')
                    df[col] = df[col].str.replace('₹', '')
                    df[col] = df[col].str.replace('$', '')
                    df[col] = df[col].str.replace('%', '')
                    df[col] = df[col].str.replace('--', '0')
                    df[col] = df[col].str.replace('-', '0')
                    # Convert to float
                    df[col] = pd.to_numeric(df[col], errors='coerce')
        return df
    
    def create_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create comprehensive feature set from raw price data
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with all engineered features
        """
        df = df.copy()
        
        # Map your actual column names to standard names
        column_mapping = {
            'OpenPrice': 'open',
            'HighPrice': 'high',
            'LowPrice': 'low',
            'ClosePrice': 'close',
            'TotalTradedQuantity': 'volume',
            'TotalTradedVolume': 'volume'  # Alternative name
        }
        
        # Rename columns to standard names
        df = df.rename(columns=column_mapping)
        
        # Ensure required columns exist
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            # Try uppercase versions
            for col in missing_cols[:]:
                if col.upper() in df.columns:
                    df[col] = df[col.upper()]
                    missing_cols.remove(col)
        
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # ===== CRITICAL: Convert string columns to numeric =====
        print("Converting string columns to numeric...")
        df = self._clean_numeric_columns(df, required_cols)
        
        # Drop rows with NaN after conversion
        initial_rows = len(df)
        df = df.dropna(subset=required_cols)
        if len(df) < initial_rows:
            print(f"   Dropped {initial_rows - len(df)} rows with invalid numeric data")
        
        # Price-based features
        df = self._add_price_features(df)
        
        # Technical indicators
        df = self._add_technical_indicators(df)
        
        # Volatility features
        df = self._add_volatility_features(df)
        
        # Volume features
        df = self._add_volume_features(df)
        
        # Options-specific (if available)
        if 'open_interest' in df.columns:
            df = self._add_options_features(df)
        
        # Market microstructure
        df = self._add_microstructure_features(df)
        
        # Store feature names (excluding NaN columns)
        self.feature_names = [col for col in df.columns 
                             if df[col].notna().any()]
        
        # FINAL CLEANUP: Ensure all data is numeric
        # Drop any non-numeric columns (like dates)
        numeric_df = df.select_dtypes(include=[np.number])
        dropped_cols = set(df.columns) - set(numeric_df.columns)
        if dropped_cols:
            print(f"   Dropping non-numeric columns: {dropped_cols}")
            df = numeric_df
        
        # Fill remaining NaN with 0
        df = df.fillna(0)
        
        # Store feature names (excluding base price columns)
        self.feature_names = [col for col in df.columns]
        
        print(f"✅ Created {len(self.feature_names)} features")
        print(f"   Final data shape: {df.shape}")
        print(f"   Final data types: {df.dtypes.value_counts().to_dict()}")
        
        
        return df
    
    def _add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add price-derived features"""
        # Ensure close is numeric
        close = pd.to_numeric(df['close'], errors='coerce')
        high = pd.to_numeric(df['high'], errors='coerce')
        low = pd.to_numeric(df['low'], errors='coerce')
        open_price = pd.to_numeric(df['open'], errors='coerce')
        
        # Returns at different horizons
        for period in [1, 5, 10, 20]:
            df[f'return_{period}d'] = close.pct_change(period)
            df[f'return_abs_{period}d'] = df[f'return_{period}d'].abs()
        
        # Price position within range
        df['high_low_ratio'] = (high - low) / (close + 1e-8)
        df['close_position'] = (close - low) / (high - low + 1e-8)
        
        # Price gaps
        df['gap'] = (open_price - close.shift(1)) / (close.shift(1) + 1e-8)
        
        # Candlest patterns
        df['upper_shadow'] = high - df[['open', 'close']].max(axis=1)
        df['lower_shadow'] = df[['open', 'close']].min(axis=1) - low
        df['body'] = abs(close - open_price)
        df['body_ratio'] = df['body'] / (high - low + 1e-8)
        
        return df
    
    def _add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical analysis indicators using TA-Lib"""
        # FIX: Use fillna() without method parameter
        close = df['close'].fillna(0).ffill().values.astype(np.float64)
        high = df['high'].fillna(0).ffill().values.astype(np.float64)
        low = df['low'].fillna(0).ffill().values.astype(np.float64)
        volume = df['volume'].fillna(0).values.astype(np.float64)
        
        # Handle any remaining NaN
        close = np.nan_to_num(close, nan=0.0)
        high = np.nan_to_num(high, nan=0.0)
        low = np.nan_to_num(low, nan=0.0)
        
        # Trend indicators
        df['sma_20'] = talib.SMA(close, timeperiod=20)
        df['sma_50'] = talib.SMA(close, timeperiod=50)
        df['ema_12'] = talib.EMA(close, timeperiod=12)
        df['ema_26'] = talib.EMA(close, timeperiod=26)
        
        # MACD
        macd, signal, hist = talib.MACD(close, fastperiod=12, slowperiod=26, signalperiod=9)
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist
        
        # RSI
        df['rsi'] = talib.RSI(close, timeperiod=14)
        
        # Bollinger Bands
        upper, middle, lower = talib.BBANDS(close, timeperiod=20, nbdevup=2, nbdevdn=2)
        df['bb_upper'] = upper
        df['bb_middle'] = middle
        df['bb_lower'] = lower
        df['bb_position'] = (close - lower) / (upper - lower + 1e-8)
        df['bb_width'] = (upper - lower) / (middle + 1e-8)
        
        # ATR (Average True Range)
        df['atr'] = talib.ATR(high, low, close, timeperiod=14)
        df['atr_ratio'] = df['atr'] / (close + 1e-8)
        
        # Stochastic Oscillator
        slowk, slowd = talib.STOCH(high, low, close, fastk_period=14, slowk_period=3, slowd_period=3)
        df['stoch_k'] = slowk
        df['stoch_d'] = slowd
        
        # OBV (On-Balance Volume)
        df['obv'] = talib.OBV(close, volume)
        
        # ADX (Average Directional Index)
        df['adx'] = talib.ADX(high, low, close, timeperiod=14)
        
        # Williams %R
        df['williams_r'] = talib.WILLR(high, low, close, timeperiod=14)
        
        # CCI (Commodity Channel Index)
        df['cci'] = talib.CCI(high, low, close, timeperiod=14)
        
        return df
    
    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility-related features"""
        close = df['close']  # Keep as pandas Series, not numpy array
        high = df['high']
        low = df['low']
        open_price = df['open']
        
        # Rolling volatility
        for window in [5, 10, 20, 50]:
            df[f'volatility_{window}d'] = df['return_1d'].rolling(window).std() * np.sqrt(252)
        
        # Parkinson volatility (high-low range based)
        # Use pandas Series operations, then convert to numpy only for sqrt
        parkinson_series = (1/(4*np.log(2)) * (np.log(high/low)**2)).rolling(20).mean()
        df['parkinson_vol'] = np.sqrt(parkinson_series.values)
        
        # Garman-Klass volatility
        gk_series = (0.5 * (np.log(high/low)**2) - 
                    (2*np.log(2)-1) * (np.log(close/open_price)**2)).rolling(20).mean()
        df['garman_klass_vol'] = np.sqrt(gk_series.values)
        
        # Volatility of volatility
        df['vol_of_vol'] = df['volatility_20d'].pct_change().rolling(10).std()
        
        # Volatility regime (low/medium/high)
        vol_ma = df['volatility_20d'].rolling(50).mean()
        vol_std = df['volatility_20d'].rolling(50).std()
        df['vol_regime'] = (df['volatility_20d'] - vol_ma) / (vol_std + 1e-8)
        
        return df
    
    def _add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features"""
        volume = df['volume'].values
        
        # Volume moving averages
        for window in [5, 10, 20]:
            df[f'volume_ma_{window}d'] = df['volume'].rolling(window).mean()
            df[f'volume_ratio_{window}d'] = df['volume'] / (df[f'volume_ma_{window}d'] + 1e-8)
        
        # Volume price trend
        df['vpt'] = (df['volume'] * df['return_1d']).cumsum()
        
        # Money flow index
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        money_flow = typical_price * df['volume']
        positive_flow = money_flow.where(df['close'] > df['close'].shift(1), 0)
        negative_flow = money_flow.where(df['close'] < df['close'].shift(1), 0)
        
        pos_sum = positive_flow.rolling(14).sum()
        neg_sum = negative_flow.rolling(14).sum()
        df['mfi'] = 100 - (100 / (1 + pos_sum / (neg_sum + 1e-8)))
        
        # Volume weighted average price (VWAP)
        df['vwap'] = (df['volume'] * typical_price).cumsum() / (df['volume'].cumsum() + 1e-8)
        df['vwap_distance'] = (df['close'] - df['vwap']) / (df['vwap'] + 1e-8)
        
        return df
    
    def _add_options_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add options-specific features if available"""
        if 'open_interest' not in df.columns:
            return df
        
        # Clean open interest if it's string
        if 'open_interest' in df.columns:
            df = self._clean_numeric_columns(df, ['open_interest'])
        
        # Open interest changes
        df['oi_change'] = df['open_interest'].diff()
        df['oi_change_pct'] = df['open_interest'].pct_change()
        
        # Put/Call ratio (if we have both)
        if 'put_volume' in df.columns and 'call_volume' in df.columns:
            df = self._clean_numeric_columns(df, ['put_volume', 'call_volume'])
            df['put_call_ratio'] = df['put_volume'] / (df['call_volume'] + 1e-8)
            
        if 'put_open_interest' in df.columns and 'call_open_interest' in df.columns:
            df = self._clean_numeric_columns(df, ['put_open_interest', 'call_open_interest'])
            df['put_call_oi_ratio'] = df['put_open_interest'] / (df['call_open_interest'] + 1e-8)
        
        # Implied volatility features
        if 'iv' in df.columns:
            df = self._clean_numeric_columns(df, ['iv'])
            df['iv_change'] = df['iv'].diff()
            df['iv_rank'] = (df['iv'] - df['iv'].rolling(50).min()) / \
                           (df['iv'].rolling(50).max() - df['iv'].rolling(50).min() + 1e-8)
        
        return df
    
    def _add_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add market microstructure features"""
        # Bid-ask spread if available
        if 'ask' in df.columns and 'bid' in df.columns:
            df = self._clean_numeric_columns(df, ['ask', 'bid'])
            df['spread'] = (df['ask'] - df['bid']) / ((df['ask'] + df['bid'])/2 + 1e-8)
            df['spread_pct'] = df['spread'] * 100
        
        # Order flow imbalance (simulated)
        if 'tick_volume' in df.columns:
            df = self._clean_numeric_columns(df, ['tick_volume'])
            df['buy_volume'] = df['tick_volume'] * (df['close'] > df['open']).astype(int)
            df['sell_volume'] = df['tick_volume'] * (df['close'] < df['open']).astype(int)
            df['ofi'] = (df['buy_volume'] - df['sell_volume']) / (df['volume'] + 1e-8)
        
        # Price impact
        df['price_impact'] = df['return_1d'] / (df['volume'] + 1e-8)
        
        # Trade intensity
        if 'tick_count' in df.columns:
            df = self._clean_numeric_columns(df, ['tick_count'])
            df['trade_intensity'] = df['volume'] / (df['tick_count'] + 1e-8)
        
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of all feature names"""
        return self.feature_names


def create_lstm_sequences(
    data: np.ndarray,
    sequence_length: int,
    forecast_horizons: List[int],
    target_col_idx: int = 3
) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """
    Create sequences for multi-horizon prediction
    
    Args:
        data: Feature array of shape (n_samples, n_features)
        sequence_length: Number of past steps to use
        forecast_horizons: List of horizons to predict
        target_col_idx: Index of target column (usually close price)
        
    Returns:
        X: Input sequences
        y_dict: Dictionary mapping horizon -> target values
    """
    # FIX: Ensure data is numeric
    if data.dtype == 'object':
        print(f"⚠️ Data contains object type, attempting to convert...")
        try:
            data = data.astype(np.float32)
        except ValueError as e:
            print(f"❌ Cannot convert to float: {e}")
            # Try to identify non-numeric columns
            for i in range(min(data.shape[1], 10)):  # Check first 10 columns
                try:
                    float(data[0, i])
                except:
                    print(f"   Column {i} has non-numeric value: {data[0, i]}")
            raise
    
    if len(data) < sequence_length + max(forecast_horizons):
        print(f"Warning: Not enough data. Need at least {sequence_length + max(forecast_horizons)} rows, have {len(data)}")
        return np.array([]), {h: np.array([]) for h in forecast_horizons}
    
    X = []
    y_dict = {h: [] for h in forecast_horizons}
    
    for i in range(len(data) - sequence_length - max(forecast_horizons) + 1):
        # Input sequence
        X.append(data[i:i+sequence_length])
        
        # Targets for each horizon
        for h in forecast_horizons:
            idx = i + sequence_length + h - 1
            if idx < len(data):
                y_dict[h].append(data[idx, target_col_idx])
    
    if not X:
        return np.array([]), {h: np.array([]) for h in forecast_horizons}
    
    X = np.array(X)
    y_dict = {h: np.array(y_dict[h]).reshape(-1, 1) for h in forecast_horizons if len(y_dict[h]) > 0}
    
    # Final type conversion
    X = X.astype(np.float32)
    for h in y_dict:
        y_dict[h] = y_dict[h].astype(np.float32)
    
    return X, y_dict