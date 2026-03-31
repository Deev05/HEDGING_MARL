# environment/real_market_env.py
import numpy as np
import gym
from gym import spaces
from data.real_market_data import RealMarketDataFeed, HistoricalDataProcessor
import pandas as pd
from datetime import datetime
import yfinance as yf  # Add this import for VIX data

class RealMarketHedgingEnv(gym.Env):
    """
    Trading environment that uses REAL market data
    """
    
    def __init__(self, ticker='RELIANCE.NS', mode='train', episode_data=None):
        super(RealMarketHedgingEnv, self).__init__()
        
        # Data feed
        self.data_feed = RealMarketDataFeed(ticker)
        
        # Episode data for training
        self.episode_data = episode_data
        self.current_idx = 0
        
        # Mode: 'train' (use historical) or 'live' (use live data)
        self.mode = mode
        
        # State space (same as before but now with real values)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,))
        self.action_space = spaces.Box(low=-2.0, high=2.0, shape=(1,))
        
        # Option parameters (can be changed per episode)
        self.K = None  # Strike price (set in reset)
        self.T = None  # Time to maturity (set in reset)
        self.r = 0.05  # Risk-free rate
        
        # State variables
        self.price = 0
        self.delta = 0
        self.gamma = 0
        self.vega = 0
        self.theta = 0
        self.volatility = 0
        self.inventory = 0
        self.cash = 0
        
        # Real market features
        self.volume = 0
        self.vix = 0  # Volatility index
        self.sentiment = 0
        self.bid_ask_spread = 0
        
        # Tracking
        self.price_history = []
        self.trade_history = []
        
        # FIX: Initialize portfolio tracking variables
        self.initial_portfolio = 0
        self.portfolio_value = 0
        
    def reset(self):
        """Reset using real market data"""
        self.current_idx = 0
        
        if self.mode == 'train' and self.episode_data is not None:
            # Use historical episode data
            start_data = self.episode_data.iloc[0]
            self.price = start_data['price']
            self.volume = start_data['volume']
            self.volatility = start_data['volatility_20d']
            
            # Set option parameters based on current price
            self.K = self.price  # ATM option
            self.T = 30/365  # 30 days to expiry
            
        else:
            # Live trading mode
            self.price = self.data_feed.get_current_price()
            self.K = self.price  # ATM option
            self.T = 30/365
            
            # Get real market conditions
            microstructure = self.data_feed.get_market_microstructure()
            self.bid_ask_spread = (microstructure['ask'] - microstructure['bid']) / self.price if microstructure['bid'] > 0 else 0.01
            self.volume = microstructure.get('avg_volume', 0)
            
            # Get sentiment
            self.sentiment = self.data_feed.get_news_sentiment()
            
            # Get VIX (fear index)
            try:
                vix_data = yf.Ticker('^VIX').history(period='1d')
                self.vix = vix_data['Close'].iloc[-1] / 100  # Normalize
            except:
                self.vix = 0.2
        
        # Calculate Greeks using real implied volatility
        self._calculate_real_greeks()
        
        self.price_history = [self.price]
        self.trade_history = []
        self.inventory = 0
        self.cash = 0
        
        # FIX: Calculate and store initial portfolio value
        option_value = self._calculate_option_value()
        self.portfolio_value = -option_value + self.inventory * self.price + self.cash
        self.initial_portfolio = self.portfolio_value
        
        return self._get_state()
    
    def _calculate_real_greeks(self):
        """Calculate Greeks using real market data"""
        from scipy.stats import norm
        import math
        
        if self.T <= 1e-6:
            self.delta = 1.0 if self.price > self.K else 0.0
            self.gamma = 0.0
            self.vega = 0.0
            self.theta = 0.0
            return
        
        S = max(self.price, 1e-6)
        K = self.K
        T = max(self.T, 1e-6)
        r = self.r
        
        # Use VIX for volatility if available, otherwise use historical
        sigma = self.vix if hasattr(self, 'vix') and self.vix > 0 else max(self.volatility, 0.1)
        
        try:
            d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            # Clip extreme values
            d1 = np.clip(d1, -10, 10)
            d2 = np.clip(d2, -10, 10)
            
            self.delta = norm.cdf(d1)
            self.gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
            self.vega = S * norm.pdf(d1) * math.sqrt(T) / 100
            self.theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                         - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
            
            # Clip values to prevent extremes
            self.delta = np.clip(self.delta, -1, 1)
            self.gamma = np.clip(self.gamma, -10, 10)
            self.vega = np.clip(self.vega, -10, 10)
            self.theta = np.clip(self.theta, -10, 10)
            
        except Exception as e:
            # Fallback values if calculation fails
            self.delta = 0.5
            self.gamma = 0.1
            self.vega = 0.2
            self.theta = -0.01
    
    def step(self, hedger_action, adversary_action=0):
        """Step using real or historical data"""
        
        # Handle input types
        if isinstance(hedger_action, (list, tuple, np.ndarray)):
            hedger_action = hedger_action[0] if len(hedger_action) > 0 else 0
        
        if self.mode == 'train' and self.episode_data is not None:
            # Use historical price progression
            self.current_idx += 1
            if self.current_idx < len(self.episode_data):
                row = self.episode_data.iloc[self.current_idx]
                new_price = row['price']
                self.volume = row['volume']
                self.volatility = row['volatility_20d']
            else:
                new_price = self.price  # No more data
        else:
            # Live trading - get new price
            new_price = self.data_feed.get_current_price()
            
            # Update market conditions
            microstructure = self.data_feed.get_market_microstructure()
            if microstructure['bid'] > 0:
                self.bid_ask_spread = (microstructure['ask'] - microstructure['bid']) / self.price
            self.sentiment = self.data_feed.get_news_sentiment()
        
        # Calculate price change
        price_change = new_price - self.price
        
        # Add adversary impact (only in adversarial mode)
        if adversary_action != 0:
            # Adversary impact is smaller in real markets
            adv_impact = adversary_action * 0.01 * self.price
            new_price += adv_impact
        
        self.price = new_price
        self.price_history.append(self.price)
        
        # Update time
        self.T = max(0, self.T - 1/365)  # One day passed
        
        # Execute hedge
        trade_size = hedger_action - self.inventory
        
        # Ensure trade_size is a scalar
        if isinstance(trade_size, (list, tuple, np.ndarray)):
            trade_size = trade_size[0] if len(trade_size) > 0 else 0
        
        self.trade_history.append(trade_size)
        
        # Update inventory and cash (with real bid-ask spread)
        execution_price = self.price * (1 + self.bid_ask_spread/2 * np.sign(trade_size))
        self.cash -= trade_size * execution_price
        self.inventory = hedger_action
        
        # Update Greeks
        self._calculate_real_greeks()
        
        # Calculate reward (realistic P&L)
        option_value = self._calculate_option_value()
        self.portfolio_value = -option_value + self.inventory * self.price + self.cash
        
        # FIX: Ensure initial_portfolio is set
        if not hasattr(self, 'initial_portfolio') or self.initial_portfolio == 0:
            self.initial_portfolio = self.portfolio_value
        
        pnl = self.portfolio_value - self.initial_portfolio
        
        # Real-world costs
        transaction_cost = abs(trade_size) * 0.001 * self.price  # 10 bps
        spread_cost = abs(trade_size) * self.bid_ask_spread * self.price / 2
        
        # Risk metrics
        var_penalty = 0.1 * abs(self.gamma) * self.volatility * self.price  # Gamma risk
        
        # Reward (maximize P&L, minimize costs and risk)
        reward = pnl - transaction_cost - spread_cost - var_penalty
        
        # Safety check for NaN/Inf
        if np.isnan(reward) or np.isinf(reward):
            reward = -10.0
        reward = np.clip(reward, -100, 100)
        
        # Check if done
        done = self.T <= 0 or (self.mode == 'train' and self.current_idx >= len(self.episode_data) - 1)
        
        info = {
            'pnl': pnl,
            'hedge_error': float(abs(self.inventory - self.delta)),
            'transaction_cost': float(transaction_cost),
            'spread_cost': float(spread_cost),
            'option_value': float(option_value),
            'portfolio_value': float(self.portfolio_value),
            'volatility': float(self.volatility),
            'vix': float(self.vix),
            'sentiment': float(self.sentiment),
            'step': self.current_idx
        }
        
        return self._get_state(), reward, done, info
    
    def _calculate_option_value(self):
        """Calculate option value using real parameters"""
        from scipy.stats import norm
        import math
        
        if self.T <= 0:
            return max(0, self.price - self.K)
        
        S = max(self.price, 1e-6)
        K = self.K
        T = max(self.T, 1e-6)
        r = self.r
        sigma = self.vix if self.vix > 0 else max(self.volatility, 0.1)
        
        try:
            d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            d1 = np.clip(d1, -10, 10)
            d2 = np.clip(d2, -10, 10)
            
            call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            return max(call_price, 0)
        except:
            return max(0, self.price - self.K)
    
    def _get_state(self):
        """Build state from real market data"""
        
        # Recent returns
        recent_returns = []
        if len(self.price_history) >= 5:
            prices = np.array(self.price_history[-5:])
            returns = (prices[1:] - prices[:-1]) / (prices[:-1] + 1e-8)
            recent_returns = np.pad(returns, (5 - len(returns), 0))[:5]
        else:
            recent_returns = np.zeros(5)
        
        state = np.array([
            self.price / 100,                    # [0] Normalized price
            float(self.delta),                    # [1] Delta
            float(self.gamma * 100),              # [2] Gamma
            float(self.vega),                      # [3] Vega
            float(self.theta * 1000),              # [4] Theta
            float(self.T),                         # [5] Time to maturity
            float(self.volatility),                # [6] Historical vol
            float(self.vix),                       # [7] VIX (fear index)
            float(self.sentiment),                  # [8] News sentiment
            float(self.bid_ask_spread),            # [9] Spread
            float(self.volume / 1e6),              # [10] Volume (millions)
            float(self.r),                          # [11] Interest rate
            float(self.K / 100),                   # [12] Strike price
            float(self.inventory / 10),            # [13] Inventory
            float(self.cash / 10000),              # [14] Cash
            *recent_returns,                       # [15-19] Recent returns (5)
        ], dtype=np.float32)
        
        # Replace any NaN/Inf with 0
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        
        return state