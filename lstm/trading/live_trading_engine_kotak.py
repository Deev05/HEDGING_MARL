# trading/live_trading_engine_kotak.py
"""
Complete MARL Hedging Engine for Kotak Neo - Fixed Version
"""

import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import threading
from typing import Dict, List, Optional, Tuple
import queue
import json
import os
import sys
import math
from scipy.stats import norm

import torch
sys.path.append('../')
sys.path.insert(0, '../lstm')

from kotak_neo_connector import KotakNeoConnector, KotakNeoPaperTrading
from marl_agents import HedgerAgent
from lstm_model import MultiHorizonLSTM
from lstm_features import FeatureEngineer


class KotakTradingEngine:
    """
    Complete Real Market MARL Hedging Engine for Kotak Neo
    """
    
    def __init__(
        self,
        marl_model: HedgerAgent,
        lstm_model: MultiHorizonLSTM,
        feature_engineer: FeatureEngineer,
        connector: KotakNeoConnector,
        symbols: List[str] = ['RELIANCE', 'TCS', 'HDFC', 'INFY', 'NIFTY', 'BANKNIFTY'],
        decision_interval: int = 15,
        paper_trading: bool = True,
        dashboard_update_callback=None
    ):
        self.marl = marl_model
        self.lstm = lstm_model
        self.feature_engineer = feature_engineer
        self.connector = connector
        self.symbols = symbols
        self.decision_interval = decision_interval
        self.paper_trading = paper_trading
        self.dashboard_update_callback = dashboard_update_callback
        
        self.trader = None  # Will be set up based on paper_trading flag
        # Setup trader
        if paper_trading:
            self.trader = KotakNeoPaperTrading(connector if connector and hasattr(connector, 'is_connected') and connector.is_connected else None)
        else:
            self.trader = connector

        self.exchange_segments = {
            'RELIANCE': 'nse_cm', 'TCS': 'nse_cm', 'HDFC': 'nse_cm', 'INFY': 'nse_cm',
            'NIFTY': 'nse_fo', 'BANKNIFTY': 'nse_fo'
        }
        # ===== INITIALIZE ALL MISSING ATTRIBUTES =====
        
        # Price history (CRITICAL - was missing)
        self.price_history = []  # List to store price history for volatility calculation
        self.last_prices = {}  # Latest price for each symbol    
    
        # Stealth tracking
        self.stealth_scores = []  # Track stealth scores over time
        self.trade_history = []   # All trades executed
        self.hedger_trade_history = []  # Trades from hedger (for pattern detection)
        self.detection_history = []  # When adversary detected pattern
        
        self.risk_history = []  # Track risk over time for comparison
        self.adversary_suspicion_score = 0.0
        self.adversary_detected_trades = []

        # Risk metrics
        self.risk_metrics = {
            'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0,
            'hedge_error': 0, 'hedge_ratio': 0, 'var_95': 0
        }
        
        # Market impact tracking
        self.trade_impact_history = []
        self.avg_market_impact = 0.001
        
        # Adversary detection
        self.adversary_suspicion_score = 0.0
        self.adversary_detected_trades = []
        
        # Spread tracking
        self.current_spread = 0.001
        self.spread_history = []
        
        # Order imbalance
        self.order_imbalance = 0.0
        self.order_book_depth = {}
        
        

        # ===== PORTFOLIO STATE =====
        # Initial portfolio with risk (stocks we're long, options we're short)
        self.portfolio_stocks = {
            'RELIANCE': 1000,   # Long 1000 shares
            'TCS': 500,         # Long 500 shares
            'HDFC': 800         # Long 800 shares
        }
        
        self.portfolio_options = [
            {'symbol': 'RELIANCE', 'type': 'CE', 'strike': self.trader.get_ltp('RELIANCE', 'nse_cm'), 
             'quantity': -50, 'expiry': self._get_next_expiry()},
            {'symbol': 'NIFTY', 'type': 'CE', 'strike': self.trader.get_ltp('NIFTY', 'nse_fo'), 
             'quantity': -20, 'expiry': self._get_next_expiry()}
        ]
        self.hedge_positions = {
            'stocks': {symbol: 0 for symbol in self.portfolio_stocks.keys()},
            'options': {}
        }
        self.cash = 1000000
        self.initial_capital = 0
        self.available_options = []  # Will fetch from market
        self.option_lot_sizes = {
            'RELIANCE': 50, 'TCS': 25, 'HDFC': 50, 'NIFTY': 50, 'BANKNIFTY': 15
        }
        # Hedge positions (what we trade to hedge)
               
        # ===== MARKET DATA CACHE =====
        self.market_data = {symbol: [] for symbol in symbols}
        self.lstm_predictions = {}
                
        # Control flags
        self.is_running = False
        self.thread = None
        self.current_step = 0
        
        # Initialize option parameters
        self.option_params = {'strike': None, 'expiry_days': 30}
        self.option_initialized = False
        print("✅ KotakTradingEngine initialized with all required attributes")
    
    
    def _get_next_expiry(self) -> str:
        """Get next Thursday expiry"""
        today = datetime.now()
        days_ahead = (3 - today.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7
        expiry = today + timedelta(days=days_ahead)
        return expiry.strftime('%d%b%Y').upper()
    
    def _fetch_option_chain(self, symbol: str) -> List[Dict]:
        """PROBLEM 4 FIX: Fetch real options from market"""
        try:
            expiry = self._get_next_expiry()
            exchange = 'nse_fo' if symbol in ['NIFTY', 'BANKNIFTY'] else 'cde_fo'
            
            # Search for options
            options = self.trader.search_scrip(
                exchange_segment=exchange,
                symbol=symbol,
                # expiry=expiry
            )
            print(options)
            if options:
                formatted = []
                for opt in options:
                    formatted.append({
                        'symbol': opt.get('trading_symbol', symbol),
                        'type': opt.get('option_type'),
                        'strike': float(opt.get('strike_price', 0)),
                        'lot_size': int(opt.get('lot_size', 50)),
                        'bid': float(opt.get('bid_price', 0)),
                        'ask': float(opt.get('ask_price', 0))
                    })
                return formatted
        except Exception as e:
            print(f"⚠️ Failed to fetch options for {symbol}: {e}")
        
        return []
    
    def _calculate_position_value(self) -> float:
        """Calculate current value of all positions"""
        value = 0
        
        # Stock positions
        for symbol, qty in self.portfolio_stocks.items():
            price = self.last_prices.get(symbol, 0)
            if price:
                value += qty * price
        
        # Short options (liability)
        for opt in self.portfolio_options:
            price = self.last_prices.get(opt['symbol'], 0)
            if price:
                opt_value = self._calculate_option_price(
                    S=price, K=opt['strike'], T=30/365, 
                    r=0.065, sigma=0.20, option_type=opt['type']
                )
                value += opt['quantity'] * opt_value
        
        # Hedge positions
        for symbol, qty in self.hedge_positions['stocks'].items():
            price = self.last_prices.get(symbol, 0)
            if price:
                value += qty * price
        
        return value
    
    def _calculate_option_price(self, S, K, T, r, sigma, option_type):
        """Black-Scholes option price"""
        if T <= 0:
            return max(0, S - K) if option_type == 'CE' else max(0, K - S)
        
        d1 = (math.log(S/K) + (r + sigma**2/2)*T) / (sigma*math.sqrt(T))
        d2 = d1 - sigma*math.sqrt(T)
        
        if option_type == 'CE':
            return S * norm.cdf(d1) - K * math.exp(-r*T) * norm.cdf(d2)
        else:
            return K * math.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    def _calculate_option_greeks(self, S, K, T, r, sigma, option_type):
        """Calculate option Greeks"""
        if T <= 0:
            return {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0}
        
        d1 = (math.log(S/K) + (r + sigma**2/2)*T) / (sigma*math.sqrt(T))
        d2 = d1 - sigma*math.sqrt(T)
        
        if option_type == 'CE':
            delta = norm.cdf(d1)
            gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
            vega = S * norm.pdf(d1) * math.sqrt(T) / 100
            theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                    - r * K * math.exp(-r*T) * norm.cdf(d2)) / 365
        else:
            delta = norm.cdf(d1) - 1
            gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
            vega = S * norm.pdf(d1) * math.sqrt(T) / 100
            theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                    + r * K * math.exp(-r*T) * norm.cdf(-d2)) / 365
        
        return {'delta': delta, 'gamma': gamma, 'vega': vega, 'theta': theta}
    
    def _calculate_portfolio_risk(self) -> Dict:
        """Calculate REAL portfolio risk"""
        total_delta = 0
        total_gamma = 0
        total_vega = 0
        total_theta = 0
        
        # 1. Long stock positions
        for symbol, qty in self.portfolio_stocks.items():
            total_delta += qty
        
        # 2. Short options
        for opt in self.portfolio_options:
            S = self.last_prices.get(opt['symbol'], 0)
            if S > 0:
                greeks = self._calculate_option_greeks(
                    S=S, K=opt['strike'], T=30/365, r=0.065, 
                    sigma=0.20, option_type=opt['type']
                )
                total_delta += opt['quantity'] * greeks['delta']
                total_gamma += opt['quantity'] * greeks['gamma']
                total_vega += opt['quantity'] * greeks['vega']
                total_theta += opt['quantity'] * greeks['theta']
        
        # 3. Hedge positions
        for symbol, qty in self.hedge_positions['stocks'].items():
            total_delta += qty
        
        target_delta = 0
        hedge_error = abs(total_delta - target_delta)
        
        portfolio_value = self.cash + self._calculate_position_value()
        initial_delta = sum(self.portfolio_stocks.values())
        hedge_ratio = 1 - (abs(total_delta) / (initial_delta + 1e-8))
        
        return {
            'delta': total_delta,
            'gamma': total_gamma,
            'vega': total_vega,
            'theta': total_theta,
            'target_delta': target_delta,
            'hedge_error': hedge_error,
            'hedge_ratio': hedge_ratio,
            'var_95': portfolio_value * 0.02 * abs(total_delta / 1000),
            'portfolio_value': portfolio_value
        }
    
    
    def _detect_adversary(self, symbol: str, shares: int, price_before: float, price_after: float):
        """PROBLEM 3: Detect if adversary front-ran us"""
        price_change = (price_after - price_before) / price_before
        
        # For buy order: if price dropped after, someone sold against us
        if shares > 0 and price_change < 0:
            self.adversary_suspicion_score = min(1.0, self.adversary_suspicion_score + 0.15)
            self.adversary_detected_trades.append({'time': datetime.now(), 'symbol': symbol})
        # For sell order: if price rose after, someone bought against us
        elif shares < 0 and price_change > 0:
            self.adversary_suspicion_score = min(1.0, self.adversary_suspicion_score + 0.15)
        else:
            self.adversary_suspicion_score *= 0.95  # Decay
        
        return self.adversary_suspicion_score
    
    def _calculate_historical_volatility(self, window=20) -> float:
        """Calculate volatility from price history"""
        if len(self.price_history) < window:
            return 0.20
        
        recent_prices = [p for p in self.price_history[-window:] if p > 0]
        if len(recent_prices) < 2:
            return 0.20
        
        returns = np.diff(recent_prices) / recent_prices[:-1]
        returns = returns[np.isfinite(returns)]
        
        if len(returns) < 2:
            return 0.20
        
        return float(np.std(returns) * np.sqrt(252))
    
    def _calculate_momentum(self) -> float:
        """Calculate price momentum"""
        if len(self.price_history) < 5:
            return 0.0
        
        p1 = self.price_history[-1]
        p5 = self.price_history[-5]
        
        if p5 == 0:
            return 0.0
        
        return (p1 - p5) / p5
    
    def _calculate_stealth_score(self) -> float:
        """Calculate how detectable our trading pattern is"""
        if len(self.hedger_trade_history) < 10:
            return 1.0
        
        recent_trades = self.hedger_trade_history[-20:]
        
        # Size consistency
        sizes = [abs(t) for t in recent_trades if t != 0]
        if sizes:
            size_std = np.std(sizes) if len(sizes) > 1 else 1
            size_mean = np.mean(sizes)
            size_score = max(0, 1 - (size_std / (size_mean + 1)))
        else:
            size_score = 1.0
        
        # Direction changes
        directions = [1 if t > 0 else -1 for t in recent_trades if t != 0]
        if len(directions) > 1:
            changes = sum(1 for i in range(1, len(directions)) if directions[i] != directions[i-1])
            direction_score = changes / (len(directions) - 1)
        else:
            direction_score = 1.0
        
        stealth = 0.5 * size_score + 0.5 * direction_score
        self.stealth_scores.append(stealth)
        
        if len(self.stealth_scores) > 100:
            self.stealth_scores.pop(0)
        
        return np.clip(stealth, 0, 1)
    
    def _detect_market_maker_spread(self) -> float:
        """Detect real market maker spread"""
        try:
            # Use typical spread for Indian markets
            vol = self._calculate_historical_volatility()
            base_spread = 0.001 + vol * 0.01
            
            # Adjust for position size
            position_size = abs(sum(self.hedge_positions['stocks'].values()))
            spread_adjustment = min(0.005, position_size / 100000)
            
            self.current_spread = base_spread + spread_adjustment
            self.spread_history.append(self.current_spread)
            
            if len(self.spread_history) > 100:
                self.spread_history.pop(0)
            
            return self.current_spread
            
        except Exception as e:
            print(f"⚠️ Spread detection failed: {e}")
            return 0.001
    
    def _detect_order_imbalance(self) -> float:
        """Detect order book imbalance"""
        if len(self.price_history) < 2:
            return 0
        
        # Use price momentum as proxy
        momentum = self._calculate_momentum()
        self.order_imbalance = np.clip(momentum * 10, -1, 1)
        
        return self.order_imbalance
    
    def _build_marl_state(self) -> np.ndarray:
        """Build state for MARL model"""
        risk = self._calculate_portfolio_risk()
        spread = self._detect_market_maker_spread()
        imbalance = self._detect_order_imbalance()
        stealth = self._calculate_stealth_score()
        
        # Get current price (use first stock)
        first_symbol = list(self.portfolio_stocks.keys())[0]
        price = self.last_prices.get(first_symbol, 100)
        
        # Recent returns
        recent_returns = []
        for i in range(1, 6):
            if len(self.price_history) >= i:
                ret = (self.price_history[-1] - self.price_history[-i]) / (self.price_history[-i] + 1e-8)
                recent_returns.append(ret)
            else:
                recent_returns.append(0)
        
        # Build 15-dim state
        state = np.array([
            price / 100.0,                              # [0] Normalized price
            risk['delta'] / 1000,                       # [1] Portfolio delta
            risk['gamma'] * 100,                        # [2] Gamma
            risk['vega'] / 100,                         # [3] Vega
            risk['theta'] * 1000,                       # [4] Theta
            30 / 365,                                   # [5] Time to expiry
            self._calculate_historical_volatility(),    # [6] Volatility
            sum(self.hedge_positions['stocks'].values()) / 10,  # [7] Hedge position
            0,                                          # [8] MM position
            self.adversary_suspicion_score,             # [9] Adversary activity
            len(self.trade_history) / 100,              # [10] Trade count
            imbalance,                                  # [11] Order imbalance
            self._calculate_momentum(),                 # [12] Momentum
            spread,                                     # [13] Spread
            self.cash / 100000                          # [14] Cash
        ], dtype=np.float32)
        
        return state
    
    def start(self):
        """Start the trading engine"""
        if self.is_running:
            print("⚠️ Trading engine already running")
            return
        
        self.is_running = True
        self.start_time = datetime.now()
        
        # Initial price fetch to populate price_history
        self._fetch_prices()
        
        # Start decision loop
        self.thread = threading.Thread(target=self._decision_loop , daemon=True)
        self.thread.start()
        
        mode = "PAPER TRADING" if self.paper_trading else "LIVE TRADING"
        print(f"\n🚀 Kotak Neo Trading Engine Started")
        print(f"📊 Trading symbols: {', '.join(self.symbols)}")
        print(f"⏱️ Decision interval: {self.decision_interval}s")
        print(f"💰 Initial capital: ₹{self.cash:,.0f}")
        print(f"📝 Mode: {mode}\n")
    
    def _get_marl_action(self, state: np.ndarray) -> Tuple[float, float]:
        """Get action from MARL model"""
        action, log_prob, value = self.marl.act(state, deterministic=True)
        
        if isinstance(action, (list, tuple, np.ndarray)):
            action = action[0] if len(action) > 0 else 0
        
        return float(action), float(value)
    def _decision_loop(self):
        """Main decision loop"""
        while self.is_running:
            try:
                # Fetch prices
                self._fetch_prices()
                
                # Build state and get MARL action
                state = self._build_marl_state()
                lstm_features = np.zeros(6, dtype=np.float32)
                full_state = np.concatenate([state, lstm_features])
                action, value = self._get_marl_action(full_state)
                
                risk = self._calculate_portfolio_risk()
                
                # PROBLEM 2: Scale action to portfolio-appropriate size
                # If hedge_error = 500 shares, action=2 → trade 500 shares
                hedge_error = risk['hedge_error']
                max_trade = min(hedge_error, 500)  # Cap at 500 shares for safety
                
                # MARL action [-2,2] maps to [-max_trade, +max_trade]
                trade_size = int(action * max_trade / 2)
                
                print(f"\n{'='*50}")
                print(f"⏰ {datetime.now().strftime('%H:%M:%S')}")
                print(f"   Action: {action:.3f} → Trade: {trade_size} shares")
                print(f"   Hedge Error: {hedge_error:.0f} | Stealth: {self._calculate_stealth_score():.2f}")
                print(f"   Adversary Suspicion: {self.adversary_suspicion_score:.1%}")
                print(f"   Market Impact (avg): {self.avg_market_impact*100:.3f}%")
                
                # Execute hedge
                if trade_size != 0:
                    symbol = list(self.portfolio_stocks.keys())[0]
                    
                    # PROBLEM 4: Check if we need options (gamma > 0.1)
                    if abs(risk['gamma']) > 0.1:
                        print(f"   ⚠️ High Gamma ({risk['gamma']:.4f}) - Considering options")
                        options = self._fetch_option_chain(symbol)
                        if options:
                            # Use option for gamma hedge
                            atm_option = min(options, key=lambda x: abs(x['strike'] - self.last_prices[symbol]))
                            self._execute_trade(symbol, trade_size, 'option', atm_option)
                        else:
                            self._execute_trade(symbol, trade_size, 'stock')
                    else:
                        self._execute_trade(symbol, trade_size, 'stock')
                else:
                    print(f"   📍 No action - within tolerance")
                
                # time.sleep(self.decision_interval)
                
            except Exception as e:
                print(f"❌ Error: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)
    
    def _fetch_prices(self):
        """Fetch latest prices for all symbols"""
        for symbol in self.symbols:
            exchange = self.exchange_segments.get(symbol, 'nse_cm')
            
            try:
                price = self.trader.get_ltp(symbol, exchange)
                self.last_prices[symbol] = price
                if price:
                    if isinstance(price, (list, tuple, np.ndarray)):
                        price = price[0] if len(price) > 0 else 0
                    price = float(price)
                    
                    self.last_prices[symbol] = price
                    
                    # Store for feature engineering
                    self.market_data[symbol].append({
                        'price': price,
                        'timestamp': datetime.now(),
                        'volume': 1000000
                    })
                    
                    if len(self.market_data[symbol]) > 100:
                        self.market_data[symbol].pop(0)
                    
                    # Store in price_history for the first symbol (for volatility)
                    if symbol == list(self.portfolio_stocks.keys())[0]:
                        self.price_history.append(price)
                        if len(self.price_history) > 100:
                            self.price_history.pop(0)
                    
            except Exception as e:
                print(f"⚠️ Failed to fetch {symbol}: {e}")
        if(self.initial_capital==0):
            self.initial_capital = self.cash + self._calculate_position_value()
    
    def _update_predictions(self):
        """Update LSTM predictions"""
        for symbol in self.symbols:
            if len(self.market_data[symbol]) >= 30:
                try:
                    df = pd.DataFrame(self.market_data[symbol])
                    df_features = self.feature_engineer.create_all_features(df)
                    
                    if len(df_features) >= 30:
                        feature_cols = self.feature_engineer.get_feature_names()
                        features = df_features[feature_cols].values[-30:]
                        
                        x = torch.FloatTensor(features).unsqueeze(0)
                        
                        with torch.no_grad():
                            output = self.lstm(x)
                            
                            predictions = {}
                            for h in [1, 5, 390]:
                                if h in output['predictions']:
                                    mean = output['predictions'][h].item()
                                    std = torch.sqrt(output['uncertainties'][h]).item()
                                    predictions[h] = (mean, std)
                            
                            self.lstm_predictions[symbol] = predictions
                            
                except Exception as e:
                    print(f"⚠️ LSTM failed for {symbol}: {e}")
    
    def _make_decision(self):
        """Make trading decision"""
        if not self.last_prices:
            return
        
        print(f"\n{'='*50}")
        print(f"⏰ Decision Time: {datetime.now().strftime('%H:%M:%S')}")
        print(f"{'='*50}")
        
        for symbol in self.symbols:
            if symbol not in self.last_prices:
                continue
            
            current_price = self.last_prices[symbol]
            if isinstance(current_price, (list, tuple, np.ndarray)):
                current_price = current_price[0] if len(current_price) > 0 else 100
            current_price = float(current_price)
            
            # Build state
            state = self._build_marl_state()
            
            lstm_features = np.zeros(6, dtype=np.float32)
            full_state = np.concatenate([state, lstm_features])
            # Get MARL action
            # state_tensor = torch.FloatTensor(full_state).unsqueeze(0)
            action, log_prob, value = self.marl.act(full_state, deterministic=True)
            
            if isinstance(action, (list, tuple, np.ndarray)):
                action = action[0] if len(action) > 0 else 0
            action = float(action)
            
            # Scale action to shares
            risk = self._calculate_portfolio_risk()
            max_hedge_needed = abs(risk['hedge_error'])
            scale = min(50, max_hedge_needed / 20)
            shares_to_trade = int(action * scale)
            
            if shares_to_trade != 0:
                print(f"   {symbol}: ACTION={action:.3f} -> {shares_to_trade} shares")
                self._execute_trade(symbol, shares_to_trade, current_price)
            else:
                print(f"   {symbol}: No action (₹{current_price:.2f})")
    
    def _execute_trade(self, symbol: str, shares: int, instrument_type: str = 'stock', option: Dict = None):
        """
        PROBLEM 1 & 4: Execute trade with market impact measurement
        PROBLEM 4: Support options trading
        """
        if shares == 0:
            return
        
        # Get price BEFORE trade
        exchange = self.exchange_segments.get(symbol, 'nse_cm')
        price_before = self.last_prices.get(symbol, 0)
        if price_before == 0:
            return
        
        transaction_type = 'B' if shares > 0 else 'S'
        abs_shares = abs(shares)
        
        # For options, apply lot size
        if instrument_type == 'option' and option:
            lot_size = option.get('lot_size', 50)
            abs_shares = ((abs_shares + lot_size - 1) // lot_size) * lot_size
            shares = abs_shares if shares > 0 else -abs_shares
        
        # Check cash
        cost = abs_shares * price_before
        if transaction_type == 'B' and cost > self.cash:
            print(f"   ⚠️ Insufficient cash: need ₹{cost:,.0f}, have ₹{self.cash:,.0f}")
            return
        
        # Place order
        order = self.trader.place_order(
            symbol=symbol,
            quantity=abs_shares,
            transaction_type=transaction_type,
            order_type='MKT',
            exchange_segment=exchange,
            product='MIS'
        )
        
        if order and order.get('status') != 'rejected':
            # Wait to capture market reaction (PROBLEM 1)
            time.sleep(1)  # 1 second to let market react
            
            # Get price AFTER trade
            price_after = self.trader.get_ltp(symbol, exchange)
            if isinstance(price_after, (list, tuple, np.ndarray)):
                price_after = price_after[0] if len(price_after) > 0 else price_before
            price_after = float(price_after) if price_after else price_before
            
            # PROBLEM 1: Calculate actual market impact
            impact = (price_after - price_before) / price_before
            impact_per_share = impact / abs_shares if abs_shares > 0 else 0
            
            self.trade_impact_history.append({
                'timestamp': datetime.now(),
                'shares': shares,
                'impact_pct': impact * 100,
                'price_before': price_before,
                'price_after': price_after
            })
            
            # Update rolling average impact
            recent_impacts = [t['impact_pct'] for t in self.trade_impact_history[-20:]]
            self.avg_market_impact = np.mean(recent_impacts) / 100 if recent_impacts else 0.0005
            
            # PROBLEM 3: Detect adversary
            adversary_suspicion = self._detect_adversary(symbol, shares, price_before, price_after)
            
            # Update positions
            if instrument_type == 'stock':
                old_pos = self.hedge_positions['stocks'].get(symbol, 0)
                self.hedge_positions['stocks'][symbol] = old_pos + shares
            else:
                opt_id = f"{symbol}_{option['type']}_{option['strike']}"
                old_pos = self.hedge_positions['options'].get(opt_id, 0)
                self.hedge_positions['options'][opt_id] = old_pos + shares
            
            # Update cash
            execution_price = (price_before + price_after) / 2
            if transaction_type == 'B':
                self.cash -= abs_shares * execution_price
            else:
                self.cash += abs_shares * execution_price
            
            # Track trade
            trade = {
                'timestamp': datetime.now().isoformat(),
                'symbol': symbol,
                'shares': shares,
                'instrument_type': instrument_type,
                'price_before': price_before,
                'price_after': price_after,
                'impact_bps': impact * 10000,
                'adversary_suspicion': adversary_suspicion,
                'transaction_type': 'BUY' if transaction_type == 'B' else 'SELL'
            }
            self.trade_history.append(trade)
            self.hedger_trade_history.append(shares)
            
            # Calculate stealth
            stealth = self._calculate_stealth_score()
            
            # Calculate new risk
            risk = self._calculate_portfolio_risk()
            self.risk_history.append(risk)
            
            print(f"\n✅ EXECUTED: {'BUY' if transaction_type=='B' else 'SELL'} {abs_shares} {symbol} ({instrument_type})")
            print(f"   Price: ₹{price_before:.2f} → ₹{price_after:.2f} (impact: {impact*100:.3f}%)")
            print(f"   Market Impact (avg): {self.avg_market_impact*100:.3f}%")
            print(f"   Adversary Suspicion: {adversary_suspicion:.1%}")
            print(f"   Stealth Score: {stealth:.2f}")
            print(f"   Portfolio Delta: {risk['delta']:.0f} → Target 0")
            print(f"   Hedge Error: {risk['hedge_error']:.0f}")
    
    def _update_dashboard_state(self):
        """Update dashboard with current state"""
        risk = self._calculate_portfolio_risk()
        stealth = self._calculate_stealth_score()
        
        state = {
            'positions': {k: int(v) for k, v in self.hedge_positions['stocks'].items()},
            'risk': {
                'delta': risk['delta'],
                'gamma': risk['gamma'],
                'hedge_error': risk['hedge_error'],
                'hedge_ratio': risk['hedge_ratio']
            },
            'stealth': stealth,
            'cash': self.cash,
            'pnl': risk['value'] - self.initial_capital,
            'trades': self.trade_history[-20:],
            'last_update': datetime.now().isoformat()
        }
        
        self.dashboard_update_callback(state)
    
    def stop(self):
        """Stop the trading engine"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5)
        
        # Final summary
        print("\n" + "="*70)
        print("📊 HEDGING PERFORMANCE SUMMARY")
        print("="*70)
        
        risk = self._calculate_portfolio_risk()
        
        print(f"\n📈 Risk Reduction:")
        initial_delta = sum(self.portfolio_stocks.values())
        print(f"   Initial Delta: {initial_delta:.0f}")
        print(f"   Final Delta: {risk['delta']:.0f}")
        if initial_delta > 0:
            reduction = (1 - abs(risk['delta'])/initial_delta) * 100
            print(f"   Delta Reduction: {reduction:.1f}%")
        
        print(f"\n🕵️ Stealth:")
        avg_stealth = np.mean(self.stealth_scores) if self.stealth_scores else 0
        print(f"   Average Stealth Score: {avg_stealth:.2f}")
        
        print(f"\n💰 Financial:")
        final_value = risk['portfolio_value']
        pnl = final_value - self.initial_capital
        print(f"   Initial Capital: ₹{self.initial_capital:,.0f}")
        print(f"   Final Value: ₹{final_value:,.0f}")
        print(f"   P&L: ₹{pnl:,.0f}")
        
        print(f"\n📊 Trade Statistics:")
        print(f"   Total Trades: {len(self.trade_history)}")
        
        # Save trade history
        self._save_trade_history()
        
        print("\n🛑 Trading engine stopped")
    
    def _save_trade_history(self):
        """Save trade history"""
        filename = f"./trading_logs/kotak_trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs('./trading_logs', exist_ok=True)
        
        trades_serializable = []
        for trade in self.trade_history:
            trade_copy = trade.copy()
            trades_serializable.append(trade_copy)
        
        with open(filename, 'w') as f:
            json.dump(trades_serializable, f, indent=2)
        
        print(f"\n💾 Trade history saved to {filename}")