# data/real_market_data.py
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
from typing import Dict, List, Tuple, Optional
import warnings
import time
warnings.filterwarnings('ignore')

class RealMarketDataFeed:
    """
    Fetches and processes real market data for the AI with robust error handling
    """
    
    def __init__(self, ticker='RELIANCE.NS', use_live_data=False):
        self.ticker = ticker
        self.use_live_data = use_live_data
        self.stock = None
        self.cached_price = None
        self.last_update = None
        self.max_retries = 3
        
        # Generate symbol alternatives for fallback
        self.symbol_alternatives = self._get_symbol_alternatives(ticker)
        
        # Initialize with first working symbol
        self._initialize_ticker()
        
        # Cache for historical data
        self.historical_cache = {}
        self.options_cache = {}
        
    def _get_symbol_alternatives(self, ticker):
        """Generate alternative symbols to try"""
        alternatives = [ticker]
        
        # Handle Indian stocks with .NS suffix
        if ticker.endswith('.NS'):
            base = ticker.replace('.NS', '')
            alternatives.extend([
                base,                    # Without suffix
                f'{base}.BO',             # Bombay Stock Exchange
            ])
        # Handle Nifty index
        elif ticker == '^NSEI':
            alternatives.extend(['^NSEI', '^CNX100'])
        # Handle US stocks
        else:
            alternatives.append(ticker)
        
        return alternatives
    
    def _initialize_ticker(self):
        """Try to initialize ticker with working symbol"""
        for symbol in self.symbol_alternatives:
            try:
                test_ticker = yf.Ticker(symbol)
                # Test if we can get data
                test_data = test_ticker.history(period='1d')
                if not test_data.empty:
                    self.ticker = symbol
                    self.stock = test_ticker
                    print(f"✅ Connected to {symbol}")
                    return
                else:
                    print(f"⚠️ No data for {symbol}, trying next...")
            except Exception as e:
                print(f"⚠️ Failed to connect to {symbol}: {e}")
                continue
        
        # If all fail, use original ticker but with fallbacks in methods
        print(f"⚠️ Using {self.ticker} with fallback mechanisms")
        self.stock = yf.Ticker(self.ticker)
    
    def get_current_price(self) -> float:
        """Get current stock price with robust error handling"""
        
        # Try multiple approaches
        strategies = [
            self._get_price_live,
            self._get_price_daily,
            self._get_price_cache,
            self._get_price_default
        ]
        
        for strategy in strategies:
            price = strategy()
            if price is not None:
                self.cached_price = price
                self.last_update = datetime.now()
                return price
        
        return self._get_price_default()
    
    def _get_price_live(self) -> Optional[float]:
        """Get live intraday price"""
        if not self.use_live_data:
            return None
        
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(2 ** attempt)
                
                data = self.stock.history(period='1d', interval='1m')
                if not data.empty and 'Close' in data.columns:
                    return float(data['Close'].iloc[-1])
            except Exception as e:
                print(f"⚠️ Live price attempt {attempt+1} failed: {e}")
        
        return None
    
    def _get_price_daily(self) -> Optional[float]:
        """Get daily closing price"""
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(2 ** attempt)
                
                data = self.stock.history(period='1d')
                if not data.empty and 'Close' in data.columns:
                    return float(data['Close'].iloc[-1])
            except Exception as e:
                print(f"⚠️ Daily price attempt {attempt+1} failed: {e}")
        
        return None
    
    def _get_price_cache(self) -> Optional[float]:
        """Get cached price if recent"""
        if self.cached_price is not None:
            if self.last_update and (datetime.now() - self.last_update).seconds < 3600:
                return self.cached_price
        return None
    
    def _get_price_default(self) -> float:
        """Return default price based on ticker"""
        defaults = {
            'SPY': 500.0,
            'AAPL': 175.0,
            'MSFT': 400.0,
            'GOOGL': 140.0,
            'RELIANCE.NS': 2500.0,
            'TCS.NS': 3500.0,
            'INFY.NS': 1500.0,
            'HDFCBANK.NS': 1600.0,
            '^NSEI': 22000.0,
        }
        
        for key, value in defaults.items():
            if key in self.ticker or self.ticker in key:
                return value
        
        return 100.0
    
    def get_historical_prices(self, days=252) -> pd.Series:
        """Get historical prices for training"""
        if days in self.historical_cache:
            return self.historical_cache[days]
        
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    time.sleep(2 ** attempt)
                
                data = self.stock.history(period=f'{days}d')
                if not data.empty:
                    prices = data['Close']
                    self.historical_cache[days] = prices
                    return prices
            except Exception as e:
                print(f"⚠️ Historical data attempt {attempt+1} failed: {e}")
        
        # Create synthetic data if all fails
        print("⚠️ Creating synthetic historical data")
        return self._create_synthetic_prices(days)
    
    
    def _create_synthetic_prices(self, days=252) -> pd.Series:
        """Create synthetic price data for testing"""
        dates = pd.date_range(end=datetime.now(), periods=days, freq='B')
        base_price = self._get_price_default()
        
        # Generate realistic random walk
        np.random.seed(42)
        returns = np.random.randn(days) * 0.02
        prices = base_price * np.exp(np.cumsum(returns))
        
        return pd.Series(prices, index=dates, name='Close')
    
    def get_option_chain(self, expiry_date=None) -> Optional[pd.DataFrame]:
        """Get real options data"""
        try:
            if expiry_date:
                opt = self.stock.option_chain(expiry_date)
            else:
                # Get nearest expiry
                expirations = self.stock.options
                if not expirations:
                    return None
                opt = self.stock.option_chain(expirations[0])
            
            # Combine calls and puts
            calls = opt.calls
            calls['type'] = 'call'
            puts = opt.puts
            puts['type'] = 'put'
            
            options = pd.concat([calls, puts])
            return options
        except Exception as e:
            print(f"⚠️ Error fetching options: {e}")
            return None
    
    def calculate_implied_volatility(self, option_price, S, K, T, r=0.05, option_type='call'):
        """Calculate implied volatility from real option price"""
        from scipy.stats import norm
        from scipy.optimize import brentq
        
        def bs_price(sigma):
            d1 = (np.log(S/K) + (r + sigma**2/2)*T) / (sigma*np.sqrt(T))
            d2 = d1 - sigma*np.sqrt(T)
            
            if option_type == 'call':
                price = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
            else:
                price = K * np.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)
            return price
        
        try:
            iv = brentq(lambda s: bs_price(s) - option_price, 0.01, 5.0)
            return iv
        except:
            return 0.2  # Default if calculation fails
    
    def get_market_microstructure(self) -> Dict:
        """Get order book depth (Level 2 data)"""
        try:
            ticker_info = self.stock.info
            return {
                'bid': float(ticker_info.get('bid', 0)),
                'ask': float(ticker_info.get('ask', 0)),
                'volume': int(ticker_info.get('volume', 0)),
                'market_cap': float(ticker_info.get('marketCap', 0)),
                'avg_volume': int(ticker_info.get('averageVolume', 0)),
                'bid_size': int(ticker_info.get('bidSize', 0)),
                'ask_size': int(ticker_info.get('askSize', 0))
            }
        except Exception as e:
            print(f"⚠️ Error getting microstructure: {e}")
            # Return simulated data
            price = self.get_current_price()
            return {
                'bid': price * 0.999,
                'ask': price * 1.001,
                'volume': 1000000,
                'market_cap': price * 100000000,
                'avg_volume': 5000000,
                'bid_size': 1000,
                'ask_size': 1000
            }
    
    def get_news_sentiment(self) -> float:
        """Get recent news sentiment (-1 to 1)"""
        try:
            news = self.stock.news
            if not news:
                return 0
            
            # Very basic sentiment (in reality, use proper NLP)
            sentiment_score = 0
            for article in news[:5]:
                title = article.get('title', '')
                if any(word in title.lower() for word in ['up', 'rise', 'gain', 'positive', 'surge']):
                    sentiment_score += 0.2
                elif any(word in title.lower() for word in ['down', 'fall', 'drop', 'negative', 'decline']):
                    sentiment_score -= 0.2
            
            return float(np.clip(sentiment_score, -1, 1))
        except Exception as e:
            print(f"⚠️ Error getting sentiment: {e}")
            return 0.0


class HistoricalDataProcessor:
    """
    Processes historical data for training with robust error handling
    """

    def __init__(self, ticker='RELIANCE.NS', start_date='2020-01-01', end_date=None):
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')
        self.data_feed = RealMarketDataFeed(ticker, use_live_data=False)
        self.max_retries = 3
        
    def download_training_data(self) -> pd.DataFrame:
        """Download and prepare training data"""
        print(f"📥 Downloading {self.ticker} data from {self.start_date} to {self.end_date}...")
        
        # Try multiple approaches
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    print(f"Retry attempt {attempt+1}/{self.max_retries}...")
                    time.sleep(2 ** attempt)
                
                # Get stock data
                stock_data = self.data_feed.stock.history(
                    start=self.start_date, 
                    end=self.end_date
                )
                
                if stock_data.empty:
                    print(f"⚠️ No data received, trying alternative...")
                    continue
                
                # Calculate features
                df = pd.DataFrame(index=stock_data.index)
                df['price'] = stock_data['Close'].astype(float)
                df['volume'] = stock_data['Volume'].astype(float)
                df['returns'] = df['price'].pct_change()
                
                # Volatility features
                df['volatility_20d'] = df['returns'].rolling(20).std() * np.sqrt(252)
                df['volatility_60d'] = df['returns'].rolling(60).std() * np.sqrt(252)
                
                # Momentum features
                df['momentum_5d'] = df['price'].pct_change(5)
                df['momentum_20d'] = df['price'].pct_change(20)
                
                # Volume features
                df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
                
                # Technical indicators
                df['rsi'] = self._calculate_rsi(df['price'])
                df['macd'] = self._calculate_macd(df['price'])
                
                # Drop NaN values
                df = df.dropna()
                
                print(f"✅ Downloaded {len(df)} days of data")
                return df
                
            except Exception as e:
                print(f"❌ Attempt {attempt+1} failed: {e}")
        
        # If all fails, create synthetic data
        print("⚠️ Creating synthetic training data")
        return self._create_synthetic_training_data()
    
    def _create_synthetic_training_data(self) -> pd.DataFrame:
        """Create synthetic training data for testing"""
        print("🔄 Generating synthetic training data...")
        
        # Generate date range
        dates = pd.date_range(start=self.start_date, end=self.end_date, freq='B')
        
        # Generate realistic price movement
        np.random.seed(42)
        base_price = 100.0
        returns = np.random.randn(len(dates)) * 0.02
        prices = base_price * np.exp(np.cumsum(returns))
        
        # Create DataFrame
        df = pd.DataFrame(index=dates)
        df['price'] = prices
        df['volume'] = np.random.randint(1000000, 10000000, len(dates))
        df['returns'] = df['price'].pct_change()
        
        # Calculate features
        df['volatility_20d'] = df['returns'].rolling(20).std() * np.sqrt(252)
        df['volatility_60d'] = df['returns'].rolling(60).std() * np.sqrt(252)
        df['momentum_5d'] = df['price'].pct_change(5)
        df['momentum_20d'] = df['price'].pct_change(20)
        df['volume_ratio'] = df['volume'] / df['volume'].rolling(20).mean()
        df['rsi'] = 50 + 10 * np.random.randn(len(dates))
        df['macd'] = np.cumsum(np.random.randn(len(dates)) * 0.1)
        
        # Drop initial NaN rows
        df = df.dropna()
        
        print(f"✅ Created {len(df)} days of synthetic data")
        return df
    
    def _calculate_rsi(self, prices, period=14):
        """Calculate RSI technical indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices):
        """Calculate MACD technical indicator"""
        exp1 = prices.ewm(span=12, adjust=False).mean()
        exp2 = prices.ewm(span=26, adjust=False).mean()
        macd = exp1 - exp2
        return macd
    
    def create_training_episodes(self, df, episode_length=20):
        """Create episodes from historical data"""
        if df.empty:
            print("⚠️ Empty dataframe, cannot create episodes")
            return []
        
        episodes = []
        step = max(episode_length // 2, 1)
        
        for i in range(0, len(df) - episode_length + 1, step):
            episode_data = df.iloc[i:i+episode_length]
            episodes.append(episode_data)
        
        print(f"✅ Created {len(episodes)} training episodes (each {episode_length} days)")
        return episodes