# data_pipeline.py
"""
Phase 1: Complete Data Pipeline for Indian Markets
Supports NIFTY50 stocks + F&O data with multiple timeframes
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import asyncio
from typing import Dict, List, Optional, Tuple
import logging
import os
from pathlib import Path
from datetime import datetime
from dateutil.parser import parse as parse_date
from nsemine import nse, live, historical, fno

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class IndianMarketDataPipeline:
    """
    Unified data pipeline for Indian markets supporting:
    - NIFTY50 stocks (all 50 constituents)
    - Futures & Options data
    - Multiple timeframes (1min, 5min, 15min, 1day)
    - Historical + real-time streaming
    - Multiple data sources (nselib, nsemine, Zerodha)
    """
    
    def __init__(self, data_dir: str = "./market_data", use_zerodha: bool = False):
        """
        Initialize the data pipeline
        
        Args:
            data_dir: Directory to cache data
            use_zerodha: Whether to use Zerodha Kite API (requires paid subscription)
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_zerodha = use_zerodha
        
        # Initialize data sources
        self._init_data_sources()
        
        # Get NIFTY50 constituent list
        self.nifty50_symbols = self._get_nifty50_constituents()
        logger.info(f"Loaded {len(self.nifty50_symbols)} NIFTY50 stocks")
        
        # Cache for real-time data
        self.realtime_cache = {}
        self.cache_expiry = {}
        
    def _init_data_sources(self):
        """Initialize available data sources"""
        try:
            import nselib
            self.nselib = nselib
            logger.info("nselib initialized successfully")
        except ImportError:
            logger.warning("nselib not installed. Install with: pip install nselib")
            self.nselib = None
            
        try:
            from nsemine import nse, live, historical, fno
            self.nsemine_live = live
            self.nsemine_historical = historical
            self.nsemine_fno = fno
            logger.info("nsemine initialized successfully")
        except ImportError:
            logger.warning("nsemine not installed. Install with: pip install nsemine")
            self.nsemine_live = None
            
        if self.use_zerodha:
            try:
                from kiteconnect import KiteConnect, KiteTicker
                self.KiteConnect = KiteConnect
                self.KiteTicker = KiteTicker
                logger.info("Zerodha Kite libraries imported")
            except ImportError:
                logger.warning("kiteconnect not installed. Install with: pip install kiteconnect")
                self.use_zerodha = False
    
    def _get_nifty50_constituents(self) -> List[str]:
        """
        Get current NIFTY50 constituent list
        
        Returns:
            List of NIFTY50 stock symbols
        """
        # Primary: nselib
        if self.nselib:
            try:
                from nselib import indices
                constituents = indices.constituent_stock_list(
                    index_category='BroadMarketIndices', 
                    index_name='Nifty 50'
                )
                return [self._format_symbol(sym) for sym in constituents]
            except Exception as e:
                logger.warning(f"Failed to get NIFTY50 from nselib: {e}")
        
        # Fallback: Hardcoded list of major NIFTY50 stocks
        fallback_symbols = [
            'RELIANCE', 'TCS', 'HDFCBANK', 'INFY', 'ICICIBANK',
            'HINDUNILVR', 'ITC', 'SBIN', 'BHARTIARTL', 'KOTAKBANK',
            'BAJFINANCE', 'LT', 'WIPRO', 'AXISBANK', 'TITAN',
            'ASIANPAINT', 'MARUTI', 'SUNPHARMA', 'HCLTECH', 'ULTRACEMCO',
            'ONGC', 'NTPC', 'POWERGRID', 'M&M', 'TATAMOTORS',
            'TATASTEEL', 'JSWSTEEL', 'TECHM', 'INDUSINDBK', 'BAJAJFINSV',
            'NESTLEIND', 'HDFC', 'ADANIPORTS', 'GRASIM', 'DIVISLAB',
            'DRREDDY', 'BRITANNIA', 'HINDALCO', 'EICHERMOT', 'COALINDIA',
            'BPCL', 'SHREECEM', 'SBILIFE', 'ICICIPRULI', 'HEROMOTOCO',
            'UPL', 'TATACONSUM', 'HDFCLIFE', 'BAJAJ-AUTO', 'CIPLA'
        ]
        return fallback_symbols
    
    def _format_symbol(self, symbol: str) -> str:
        """Format symbol for consistency across data sources"""
        # Remove any suffixes and standardize
        symbol = symbol.upper().replace(' ', '')
        symbol = symbol.replace('.NS', '').replace('-EQ', '')
        return symbol
    
    def get_historical_data(
        self, 
        symbol: str, 
        from_date: str, 
        to_date: str = None,
        interval: str = '1d'
    ) -> pd.DataFrame:
        """
        Get historical price data for a symbol
        
        Args:
            symbol: Stock symbol (e.g., 'RELIANCE')
            from_date: Start date (DD-MM-YYYY)
            to_date: End date (default: today)
            interval: '1m', '5m', '15m', '1d'
            
        Returns:
            DataFrame with columns: date, open, high, low, close, volume
        """
        if to_date is None:
            to_date = datetime.now().strftime('%d-%m-%Y')
        
        logger.info(f"Fetching {symbol} data from {from_date} to {to_date} [{interval}]")
        
        # Try nselib first (best for historical equity data) [citation:2]
        # if self.nselib and interval == '1d':
        #     try:
        #         from nselib import capital_market
        #         data = capital_market.price_volume_data(
        #             symbol=symbol,
        #             from_date=from_date,
        #             to_date=to_date
        #         )
        #         if data is not None and not data.empty:
        #             return self._process_nselib_data(data)
        #     except Exception as e:
        #         logger.warning(f"nselib failed for {symbol}: {e}")
        
        # Try nsemine (supports higher frequency) [citation:7]
        if self.nsemine_historical:
            try:
                
                data = historical.get_stock_historical_data(
                    stock_symbol=symbol,
                    start_datetime=datetime.strptime(from_date, '%d-%m-%Y'),
                    # end_datetime=datetime.strptime(to_date, '%d-%m-%Y'),
                    interval=1 if interval == '1m' else 5 if interval == '5m' else 15 if interval == '15m' else 'D' if interval == '1d' else 0
                )
                if data is not None and not data.empty:
                    data = data.astype(str)  # Ensure all data is string for consistency
                    return data
            except Exception as e:
                logger.warning(f"nsemine failed for {symbol}: {e}")
        
        # Fallback: Generate synthetic data for development
        logger.warning(f"Using synthetic data for {symbol}")
        return self._generate_synthetic_data(symbol, from_date, to_date, interval)
    
    def _process_nselib_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Process nselib data to standard format"""
        # nselib returns various column formats, normalize
        if 'Close' not in data.columns and 'CLOSE' in data.columns:
            data = data.rename(columns={
                'CLOSE': 'close',
                'OPEN': 'open',
                'HIGH': 'high',
                'LOW': 'low',
                'VOLUME': 'volume'
            })
        return data
    
    def _generate_synthetic_data(
        self, 
        symbol: str, 
        from_date: str, 
        to_date: str,
        interval: str
    ) -> pd.DataFrame:
        """Generate synthetic data for development/testing"""
        # Parse dates
        start = datetime.strptime(from_date, '%d-%m-%Y')
        end = datetime.strptime(to_date, '%d-%m-%Y')
        
        # Determine frequency
        freq_map = {
            '1m': 'min',
            '5m': '5min',
            '15m': '15min',
            '1d': 'D'
        }
        freq = freq_map.get(interval, 'D')
        
        # Generate date range
        date_range = pd.date_range(start=start, end=end, freq=freq)
        
        # Base price for symbol (simulate different volatilities per stock)
        base_prices = {
            'RELIANCE': 2500, 'TCS': 3500, 'HDFCBANK': 1600, 'INFY': 1500,
            'ICICIBANK': 1100, 'HINDUNILVR': 2500, 'ITC': 400
        }
        base_price = base_prices.get(symbol, 1000)
        
        # Generate random walk
        returns = np.random.randn(len(date_range)) * 0.02
        price = base_price * np.exp(np.cumsum(returns))
        
        df = pd.DataFrame({
            'Date': date_range.astype(str),
            'OpenPrice': (price * (1 + 0.005 * np.random.randn(len(price)))).astype(str),
            'HighPrice': (price * (1 + 0.01 * np.random.rand(len(price)))).astype(str),
            'LowPrice': (price * (1 - 0.01 * np.random.rand(len(price)))).astype(str),
            'ClosePrice': (price).astype(str),
            'TotalTradedQuantity': np.random.randint(100000, 10000000, len(price)).astype(str)
        })
        
        return df
    
    def get_options_chain(
        self,
        symbol: str,
        expiry_date: str = None,
        get_all: bool = False
    ) -> pd.DataFrame:
        """
        Get options chain data for a symbol
        
        Args:
            symbol: Stock symbol or 'NIFTY'/'BANKNIFTY'
            expiry_date: Specific expiry (DD-MM-YYYY), None for nearest
            get_all: Get all available expiries
            
        Returns:
            DataFrame with options data
        """
        logger.info(f"Fetching options chain for {symbol}")
        
        # Try nsemine [citation:7]
        if self.nsemine_fno:
            try:
                chain = self.nsemine_fno.get_stock_option_details(
                    symbol=symbol,
                    # expiry=expiry_date
                )
                if chain is not None:
                    return chain
            except Exception as e:
                logger.warning(f"nsemine options failed: {e}")
        
        # Try nselib [citation:2]
        if self.nselib:
            try:
                from nselib import derivatives
                # nselib has live option chain
                chain = derivatives.nse_live_option_chain(symbol=symbol)
                if chain is not None:
                    return chain
            except Exception as e:
                logger.warning(f"nselib options failed: {e}")
        
        # Generate synthetic options data for development
        return self._generate_synthetic_options(symbol)
    
    def _generate_synthetic_options(self, symbol: str) -> pd.DataFrame:
        """Generate synthetic options chain for development"""
        current_price = 1000  # Should come from price data
        strikes = np.arange(current_price * 0.8, current_price * 1.2, 50)
        
        data = []
        for strike in strikes:
            for opt_type in ['CE', 'PE']:
                # Simple option pricing (for dev only)
                intrinsic = max(0, current_price - strike) if opt_type == 'PE' else max(0, strike - current_price)
                time_value = 50 * np.random.random()
                
                data.append({
                    'symbol': symbol,
                    'strike': strike,
                    'type': opt_type,
                    'expiry': (datetime.now() + timedelta(days=30)).strftime('%d-%m-%Y'),
                    'bid': intrinsic + time_value * 0.9,
                    'ask': intrinsic + time_value * 1.1,
                    'last_price': intrinsic + time_value,
                    'volume': np.random.randint(100, 10000),
                    'open_interest': np.random.randint(1000, 50000)
                })
        
        return pd.DataFrame(data)
    
    def get_live_data_stream(self, symbols: List[str]) -> Dict:
        """
        Get real-time streaming data
        For development: returns mock data
        For production: connects to WebSocket
        """
        if self.use_zerodha and self.KiteTicker:
            # This would set up actual WebSocket connection
            # See [citation:6] for WebSocket example
            logger.info("Zerodha WebSocket would be initialized here")
            return self._mock_live_data(symbols)
        else:
            return self._mock_live_data(symbols)
    
    def _mock_live_data(self, symbols: List[str]) -> Dict:
        """Generate mock live data for development"""
        live_data = {}
        for symbol in symbols:
            # Check cache (30-second expiry)
            cache_key = f"live_{symbol}"
            if cache_key in self.realtime_cache:
                timestamp, price = self.realtime_cache[cache_key]
                if (datetime.now() - timestamp).seconds < 30:
                    live_data[symbol] = price
                    continue
            
            # Generate new price
            base_price = 1000  # Should come from last known price
            change = np.random.randn() * 0.002  # 0.2% random move
            price = base_price * (1 + change)
            
            self.realtime_cache[cache_key] = (datetime.now(), price)
            live_data[symbol] = price
        
        return live_data
    
    def download_all_nifty50_data(
        self,
        from_date: str,
        to_date: str = None,
        include_options: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Download data for all NIFTY50 stocks
        
        Args:
            from_date: Start date
            to_date: End date
            include_options: Whether to download options data
            
        Returns:
            Dictionary mapping symbol -> DataFrame
        """
        all_data = {}
        
        for i, symbol in enumerate(self.nifty50_symbols):
            logger.info(f"Downloading [{i+1}/{len(self.nifty50_symbols)}] {symbol}")
            
            # Get historical prices
            df = self.get_historical_data(symbol, from_date, to_date)
            all_data[symbol] = df
            
            # Get options if requested
            if include_options:
                opt_df = self.get_options_chain(symbol)
                all_data[f"{symbol}_OPTIONS"] = opt_df
        
        return all_data
    
    def prepare_lstm_dataset(
        self,
        df: pd.DataFrame,
        sequence_length: int = 30,
        forecast_horizon: int = 5,
        features: List[str] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for LSTM training
        
        Args:
            df: DataFrame with price data
            sequence_length: Number of past steps to use
            forecast_horizon: Steps ahead to predict
            features: List of feature columns to use
            
        Returns:
            X: Input sequences, y: Target values
        """
        if features is None:
            features = ['open', 'high', 'low', 'close', 'volume']
        
        needed_cols = []

        col_mapping = {
            'open': ['open', 'Open', 'OpenPrice', 'OPEN'],
            'high': ['high', 'High', 'HighPrice', 'HIGH'],
            'low': ['low', 'Low', 'LowPrice', 'LOW'],
            'close': ['close', 'Close', 'ClosePrice', 'CLOSE'],
            'volume': ['volume', 'Volume', 'TotalTradedQuantity', 'VOLUME']
        }
        
        # Find actual column names in the dataframe
        actual_cols = {}
        for key, possible_names in col_mapping.items():
            for name in possible_names:
                if name in df.columns:
                    actual_cols[key] = name
                    needed_cols.append(name)
                    break

        # Calculate additional features
        df = df.copy()

        # [int(item) for item in string_list]
        df[actual_cols.get('close')] = df[actual_cols.get('close')].str.replace(',', '')
        df[actual_cols.get('open')] = df[actual_cols.get('open')].str.replace(',', '')
        df[actual_cols.get('high')] = df[actual_cols.get('high')].str.replace(',', '')
        df[actual_cols.get('low')] = df[actual_cols.get('low')].str.replace(',', '')
        df[actual_cols.get('volume')] = df[actual_cols.get('volume')].str.replace(',', '')
        df['returns'] = pd.to_numeric(df[actual_cols.get('close')]).pct_change()
        df['volatility'] = pd.to_numeric(df['returns']).rolling(20).std()
        df['volume_ma'] = pd.to_numeric(df[actual_cols.get('volume')]).rolling(5).mean()
        df['high_low_ratio'] = (pd.to_numeric(df[actual_cols.get('high')]) - pd.to_numeric(df[actual_cols.get('low')])) / pd.to_numeric(df[actual_cols.get('close')])
        
        # Select features
        feature_cols = features + ['returns', 'volatility', 'volume_ma', 'high_low_ratio']
        feature_cols = [f for f in feature_cols if f in df.columns]
        
        data = df[feature_cols].values
        
        X, y = [], []
        for i in range(len(data) - sequence_length - forecast_horizon):
            X.append(data[i:i+sequence_length])
            y.append(data[i+sequence_length:i+sequence_length+forecast_horizon, 3])  # Close price
            
        return np.array(X), np.array(y)


class MultiHorizonLSTMData:
    """
    Specialized data preparation for multi-horizon LSTM predictions
    as discussed in our architecture
    """
    
    def __init__(self, pipeline: IndianMarketDataPipeline):
        self.pipeline = pipeline
        
    def prepare_all_horizons(
        self,
        symbol: str,
        from_date: str,
        to_date: str
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Prepare data for multiple prediction horizons
        
        Returns:
            Dictionary with horizons as keys: '15s', '1min', '5min', '1day'
        """
        horizons = {
            '15s': {'interval': '1m', 'forecast': 1},  # 1 minute approximated
            '1min': {'interval': '1m', 'forecast': 1},
            '5min': {'interval': '5m', 'forecast': 1},
            '1day': {'interval': '1d', 'forecast': 1}
        }
        
        result = {}
        for name, config in horizons.items():
            df = self.pipeline.get_historical_data(
                symbol=symbol,
                from_date=from_date,
                to_date=to_date,
                interval=config['interval']
            )
            
            X, y = self.pipeline.prepare_lstm_dataset(
                df=df,
                sequence_length=30,
                forecast_horizon=config['forecast']
            )
            
            result[name] = (X, y)
            logger.info(f"Prepared {name} data: X shape {X.shape}, y shape {y.shape}")
        
        return result


# Example usage and testing
if __name__ == "__main__":
    print("="*70)
    print("Indian Market Data Pipeline - Test Run")
    print("="*70)
    
    # Initialize pipeline
    pipeline = IndianMarketDataPipeline(use_zerodha=False)
    
    # Test 1: Get NIFTY50 constituents
    print(f"\n📊 NIFTY50 Constituents (first 5):")
    for sym in pipeline.nifty50_symbols[:5]:
        print(f"  • {sym}")
    
    # Test 2: Get historical data for a stock
    print(f"\n📈 Testing historical data for RELIANCE...")
    df = pipeline.get_historical_data(
        symbol='RELIANCE',
        from_date='01-01-2024',
        to_date='31-12-2024',
        interval='1d'
    )
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
    
    # Test 3: Get options chain
    print(f"\n🔧 Testing options chain for NIFTY...")
    opt_df = pipeline.get_options_chain(symbol='NIFTY')
    if opt_df is not None:
        print(f"   Options available: {len(opt_df['expiry_dates'])}")
    
    # Test 4: Prepare LSTM dataset
    print(f"\n🧠 Preparing LSTM dataset...")
    X, y = pipeline.prepare_lstm_dataset(df, sequence_length=30, forecast_horizon=5)
    print(f"   X shape: {X.shape} (samples, sequence_length, features)")
    print(f"   y shape: {y.shape} (samples, forecast_horizon)")
    
    # Test 5: Multi-horizon data
    print(f"\n⏰ Testing multi-horizon preparation...")
    mh = MultiHorizonLSTMData(pipeline)
    horizons_data = mh.prepare_all_horizons('RELIANCE', '01-01-2024', '31-12-2024')
    
    print("\n✅ Pipeline test complete!")