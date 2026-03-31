# trading/live_trading_engine_kotak.py
"""
Live trading engine adapted for Kotak Neo
"""

from asyncio.log import logger
import time
import numpy as np
import pandas as pd
from datetime import datetime
import threading
from typing import Dict, List, Optional
import queue
import json
import os
import sys
import torch
sys.path.append('../')
sys.path.insert(0, '../lstm')
from kotak_neo_connector import KotakNeoConnector, KotakNeoPaperTrading
from marl_agents import HedgerAgent
from lstm_model import MultiHorizonLSTM
from lstm_features import FeatureEngineer

class KotakTradingEngine:
    """
    Trading engine for Kotak Neo
    """
    
    def __init__(
        self,
        marl_model: HedgerAgent,
        lstm_model: MultiHorizonLSTM,
        feature_engineer: FeatureEngineer,
        connector: KotakNeoConnector,
        symbols: List[str] = ['RELIANCE', 'TCS', 'HDFC', 'INFY','NIFTY', 'BANKNIFTY'],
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
        
        # ===== FIX 1: Initialize paper_connector properly =====
        # Use paper trading wrapper if requested
        if paper_trading:
            self.trader = KotakNeoPaperTrading(connector if connector and hasattr(connector, 'is_connected') and connector.is_connected else None)
            self.paper_connector = self.trader  # Add this for P&L calculation
        else:
            self.trader = connector
            self.paper_connector = KotakNeoPaperTrading(connector)  # Still need for fallback
        
        # Trading state
        self.positions = {symbol: 0 for symbol in symbols}
        self.cash = 1000000
        self.initial_capital = 1000000  # ===== FIX 2: Add initial_capital =====
        self.trade_history = []
        self.pnl_history = []
        
        # Market data cache
        self.market_data = {symbol: [] for symbol in symbols}
        self.last_prices = {}
        self.lstm_predictions = {}
        
        # Exchange segments for different instruments
        self.exchange_segments = {
            "RELIANCE": "nse_cm",
            "TCS": "nse_cm",
            "HDFC": "nse_cm",
            "INFY": "nse_cm",
            "NIFTY": "nse_fo",  # Index options
            "BANKNIFTY": "nse_fo"
        }
        
        # Control flags
        self.is_running = False
        self.thread = None
        self.data_queue = queue.Queue()
        
        # ===== ADD THESE MISSING ATTRIBUTES =====
        self.current_step = 0  # Track current trading step
        self.price_history = []  # Store price history for volatility calculation
        self.hedger_trade_history = []  # Store trade history for order imbalance
        self.option_params = {
            'strike': None,  # Will be set based on current price
            'expiry_days': 30,  # Default 30 days to expiry
            'initial_price': None
        }
        
        # Initialize option parameters when first price is received
        self.option_initialized = False

        # Performance tracking
        self.start_time = None
        self.total_trades = 0
        self.winning_trades = 0
        
    def start(self):
        """Start the trading engine"""
        if self.is_running:
            print("⚠️ Trading engine already running")
            return
        
        self.is_running = True
        self.start_time = datetime.now()
        
        # Start data polling
        self.thread = threading.Thread(target=self._decision_loop, daemon=True)
        self.thread.start()
        
        mode = "PAPER TRADING" if self.paper_trading else "LIVE TRADING"
        print(f"\n🚀 Kotak Neo Trading Engine Started")
        print(f"📊 Trading symbols: {', '.join(self.symbols)}")
        print(f"⏱️ Decision interval: {self.decision_interval}s")
        print(f"💰 Initial capital: ₹{self.cash:,.0f}")
        print(f"📝 Mode: {mode}\n")
        
    def stop(self):
        """Stop the trading engine"""
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=5)
        
        self._print_performance_summary()
        
        # Logout from Kotak
        if not self.paper_trading and self.connector:
            self.connector.logout()
        
        print("\n🛑 Trading engine stopped")
    
    def _decision_loop(self):
        """Main decision loop"""
        while self.is_running:
            try:
                # Fetch latest prices
                self._fetch_prices()
                
                # Update LSTM predictions
                self._update_predictions()
                
                # Make trading decision
                self._make_decision()
                
                # Wait for next interval
                time.sleep(self.decision_interval)
                
            except Exception as e:
                print(f"❌ Error in decision loop: {e}")
                import traceback
                traceback.print_exc()
                time.sleep(1)
    
    def _fetch_prices(self):
        """Fetch latest prices for all symbols"""
        for symbol in self.symbols:
            exchange = self.exchange_segments.get(symbol, 'nse_cm')
            
            try:
                # ===== FIX 3: Use the trader object consistently =====
                price = self.trader.get_ltp(symbol, exchange)
                
                if price:
                    # Ensure price is scalar
                    if isinstance(price, (list, tuple, np.ndarray)):
                        price = price[0] if len(price) > 0 else 0
                    price = float(price)
                    
                    self.last_prices[symbol] = price
                    
                    # Store for feature engineering
                    self.market_data[symbol].append({
                        'price': price,
                        'timestamp': datetime.now(),
                        'volume': 1000000  # Default volume
                    })
                    
                    # Keep only last 100 points
                    if len(self.market_data[symbol]) > 100:
                        self.market_data[symbol].pop(0)
                        
            except Exception as e:
                print(f"⚠️ Failed to fetch {symbol}: {e}")
    
    def _update_predictions(self):
        """Update LSTM predictions"""
        for symbol in self.symbols:
            if len(self.market_data[symbol]) >= 30:
                try:
                    # Prepare data
                    df = pd.DataFrame(self.market_data[symbol])
                    df_features = self.feature_engineer.create_all_features(df)
                    
                    if len(df_features) >= 30:
                        feature_cols = self.feature_engineer.get_feature_names()
                        features = df_features[feature_cols].values[-30:]
                        
                        # Get predictions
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
            predictions = self.lstm_predictions.get(symbol, {})
            
            # ===== FIX 4: Clean price before adding to history =====
            if isinstance(current_price, (list, tuple, np.ndarray)):
                current_price = current_price[0] if len(current_price) > 0 else 100
            current_price = float(current_price)
            
            self.price_history.append(current_price)
            if len(self.price_history) > 100:
                self.price_history.pop(0)
            
            # Initialize option parameters on first price
            if not self.option_initialized:
                self._initialize_option_params(current_price)
            
            # Get current position - ensure it's scalar
            current_position = self.positions.get(symbol, 0)
            if isinstance(current_position, (list, tuple, np.ndarray)):
                current_position = current_position[0] if len(current_position) > 0 else 0
            current_position = float(current_position)
            
            # Build state (15-dim)
            state = self._build_state(
                symbol=symbol,
                price=current_price,
                current_position=current_position,
                cash=self.cash,
                step=self.current_step
            )
            lstm_features = np.zeros(6, dtype=np.float32)
            full_state = np.concatenate([state, lstm_features])
            # ===== FIX 5: Handle LSTM features correctly =====
            # if hasattr(self.marl, 'using_lstm') and self.marl.using_lstm:
            #     # You need actual LSTM features here
            #     # For now, use zeros
                
            # else:
            #     full_state = state  # 15-dim for without_lstm
            
            # Get action
            action, log_prob, value = self.marl.act(
                state=full_state,
                lstm_predictions=None,
                deterministic=True
            )
            
            # Ensure action is scalar
            if isinstance(action, (list, tuple, np.ndarray)):
                action = action[0] if len(action) > 0 else 0
            action = float(action)
            
            # Scale action to shares
            if 'NIFTY' in symbol or 'BANKNIFTY' in symbol:
                lot_size = 50
                shares_to_trade = int(action * 2) * lot_size
            else:
                shares_to_trade = int(action * 10)
            
            if shares_to_trade != 0:
                print(f"   {symbol}: ACTION={action:.3f} -> {shares_to_trade} shares (value={value:.3f})")
                self._execute_trade(symbol, shares_to_trade, current_price, predictions)
            else:
                change_pct = ((predictions.get(5, (current_price,0))[0] - current_price) / current_price * 100) if predictions else 0
                print(f"   {symbol}: No action (₹{current_price:.2f}, pred: {change_pct:+.2f}%)")
            
            # Increment step counter
            self.current_step += 1

    def _initialize_option_params(self, price):
        """Initialize option parameters based on current price"""
        self.option_params = {
            'strike': price,  # ATM option
            'expiry_days': 30,  # 30 days to expiry
            'initial_price': price
        }
        self.option_initialized = True
        logger.info(f"✅ Option params initialized: Strike=₹{price:.2f}, Expiry=30 days")

    def _calculate_delta(self, price, volatility, option_params):
        """Black-Scholes delta"""
        from scipy.stats import norm
        import math
        
        try:
            price = float(price)
            volatility = float(volatility)
        except:
            return 0.0
        
        if option_params['expiry_days'] <= 0:
            return -1.0 if price > option_params['strike'] else 0.0
        
        S = price
        K = float(option_params['strike'])
        T = max(option_params['expiry_days'] / 365, 1e-6)
        r = 0.05
        sigma = max(volatility, 0.01)
        
        if S <= 0 or K <= 0:
            return 0.0
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        
        # For a short call position, delta is negative
        return -norm.cdf(d1)

    def _calculate_gamma(self, price, volatility, option_params):
        """Black-Scholes gamma"""
        from scipy.stats import norm
        import math
        
        try:
            price = float(price)
            volatility = float(volatility)
        except:
            return 0.0
        
        if option_params['expiry_days'] <= 0:
            return 0.0
        
        S = price
        K = float(option_params['strike'])
        T = max(option_params['expiry_days'] / 365, 1e-6)
        sigma = max(volatility, 0.01)
        
        if S <= 0 or K <= 0:
            return 0.0
        
        d1 = (math.log(S / K) + (0.05 + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        
        return norm.pdf(d1) / (S * sigma * math.sqrt(T))

    def _calculate_vega(self, price, volatility, option_params):
        """Black-Scholes vega"""
        from scipy.stats import norm
        import math
        
        try:
            price = float(price)
            volatility = float(volatility)
        except:
            return 0.2
        
        if option_params['expiry_days'] <= 0:
            return 0.0
        
        S = price
        K = float(option_params['strike'])
        T = max(option_params['expiry_days'] / 365, 1e-6)
        sigma = max(volatility, 0.01)
        
        d1 = (math.log(S / K) + (0.05 + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        
        vega = S * norm.pdf(d1) * math.sqrt(T) / 100
        return float(vega)

    def _calculate_theta(self, price, volatility, option_params):
        """Black-Scholes theta for a short call"""
        from scipy.stats import norm
        import math
        
        try:
            price = float(price)
            volatility = float(volatility)
        except:
            return -0.01
        
        if option_params['expiry_days'] <= 0:
            return 0.0
        
        S = price
        K = float(option_params['strike'])
        T = max(option_params['expiry_days'] / 365, 1e-6)
        r = 0.05
        sigma = max(volatility, 0.01)
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
        return float(theta)

    def _clean_price_history(self):
        """Ensure all prices in history are scalar values"""
        cleaned = []
        for p in self.price_history:
            if isinstance(p, (list, tuple, np.ndarray)):
                # Extract first element if it's a list
                p = p[0] if len(p) > 0 else 0
            try:
                cleaned.append(float(p))
            except:
                continue
        self.price_history = cleaned

    def _calculate_historical_volatility(self, window=20):
        """Calculate historical volatility from price history"""
        try:
            self._clean_price_history()
            if len(self.price_history) < window:
                return 0.2
            
            recent = self.price_history[-window:]
            
            # Ensure all prices are numbers
            prices = []
            for p in recent:
                if isinstance(p, (list, tuple, np.ndarray)):
                    p = p[0] if len(p) > 0 else 0
                prices.append(float(p))
            
            # ===== FIX 6: Handle case with insufficient price variation =====
            if len(prices) < 2:
                return 0.2
            
            returns = np.diff(prices) / (np.array(prices[:-1]) + 1e-8)
            
            # Remove any infinite or NaN values
            returns = returns[np.isfinite(returns)]
            
            if len(returns) < 2:
                return 0.2
            
            vol = np.std(returns) * np.sqrt(252)
            return float(np.clip(vol, 0.05, 0.8))
        except Exception as e:
            print(f"Error calculating volatility: {e}")
            return 0.2

    def _calculate_order_imbalance(self):
        """Calculate order imbalance from recent trades"""
        try:
            if len(self.hedger_trade_history) < 10:
                return 0.0
            
            recent_trades = self.hedger_trade_history[-10:]
            
            # Ensure all trades are numbers
            buy_volume = 0
            sell_volume = 0
            
            for trade in recent_trades:
                if isinstance(trade, (list, tuple, np.ndarray)):
                    trade_value = trade[0] if len(trade) > 0 else 0
                else:
                    trade_value = trade
                
                trade_value = float(trade_value)
                if trade_value > 0:
                    buy_volume += trade_value
                else:
                    sell_volume += abs(trade_value)
            
            total = buy_volume + sell_volume
            if total > 0:
                return (buy_volume - sell_volume) / total
            return 0.0
        except Exception as e:
            print(f"Error calculating order imbalance: {e}")
            return 0.0

    def _calculate_momentum(self):
        """Calculate price momentum"""
        try:
            if len(self.price_history) < 5:
                return 0.0
            
            # Ensure prices are numbers
            p1 = self.price_history[-1]
            p5 = self.price_history[-5]
            
            if isinstance(p1, (list, tuple, np.ndarray)):
                p1 = p1[0] if len(p1) > 0 else 0
            if isinstance(p5, (list, tuple, np.ndarray)):
                p5 = p5[0] if len(p5) > 0 else 0
            
            p1 = float(p1)
            p5 = float(p5)
            
            if p5 == 0:
                return 0.0
            
            return (p1 - p5) / p5
        except Exception as e:
            print(f"Error calculating momentum: {e}")
            return 0.0

    def _calculate_spread(self):
        """Calculate bid-ask spread"""
        try:
            # Get the first position value safely
            position_value = 0
            if self.positions and len(self.positions) > 0:
                # Get the first symbol's position
                first_symbol = list(self.positions.keys())[0]
                position_value = self.positions.get(first_symbol, 0)
                # Ensure it's a number, not a list
                if isinstance(position_value, (list, tuple, np.ndarray)):
                    position_value = position_value[0] if len(position_value) > 0 else 0
                position_value = float(position_value)
            
            spread = 0.001 + 0.0005 * abs(position_value)
            return float(spread)
        except Exception as e:
            print(f"Error calculating spread: {e}")
            return 0.001  # Default spread

    def _build_state(
        self,
        symbol: str,
        price: float,
        current_position: float,
        cash: float,
        step: int
    ) -> np.ndarray:
        """
        Build state EXACTLY as in training environment (15-dim)
        Matches _get_state() from three_agent_market.py
        """
        # Calculate volatility from recent prices
        volatility = self._calculate_historical_volatility()

        # Calculate ALL Greeks properly
        delta = self._calculate_delta(price, volatility, self.option_params)
        gamma = self._calculate_gamma(price, volatility, self.option_params)
        vega = self._calculate_vega(price, volatility, self.option_params)
        theta = self._calculate_theta(price, volatility, self.option_params)
        
        time_to_expiry = max(0, self.option_params['expiry_days'] - step) / 365
        
        # Get trade history
        trade_history = self.hedger_trade_history
        trade_count = len(trade_history)
        
        # Calculate order imbalance
        order_imbalance = self._calculate_order_imbalance()
        
        # Calculate price momentum
        momentum = self._calculate_momentum()
        
        # Calculate spread
        spread = self._calculate_spread()
        
        # Build state EXACTLY as in training (15-dim)
        state = np.array([
            price / 100.0,                    # [0] Normalized price
            delta,                             # [1] Delta
            gamma * 100,                        # [2] Gamma (scaled)
            vega / 100,                         # [3] Vega (scaled)
            theta * 1000,                       # [4] Theta (scaled)
            time_to_expiry,                     # [5] Time to expiry
            volatility,                          # [6] Volatility
            current_position / 10.0,             # [7] Hedger position (scaled)
            0.0,                                 # [8] MM position (not used in live)
            0.0,                                 # [9] Adv position (not used in live)
            trade_count / 100.0,                 # [10] Trade count (scaled)
            order_imbalance,                     # [11] Order imbalance
            momentum,                            # [12] Price momentum
            spread,                              # [13] Bid-ask spread
            cash / 100000.0                      # [14] Hedger cash (scaled)
        ], dtype=np.float32)
        
        return state

    def _execute_trade(
        self,
        symbol: str,
        shares: int,
        price: float,
        predictions: Dict
    ):
        """Execute a trade"""
        # Ensure shares is a scalar integer
        if isinstance(shares, (list, tuple, np.ndarray)):
            shares = shares[0] if len(shares) > 0 else 0
        shares = int(shares)
        
        if shares == 0:
            return
        
        transaction_type = 'B' if shares > 0 else 'S'
        abs_shares = abs(shares)
        
        # Check capital
        cost = abs_shares * price
        if transaction_type == 'B' and cost > self.cash:
            print(f"   ⚠️ Insufficient cash: need ₹{cost:,.0f}, have ₹{self.cash:,.0f}")
            return
        
        # Get exchange segment
        exchange = self.exchange_segments.get(symbol, 'nse_cm')
        
        # Place order
        order = self.trader.place_order(
            symbol=symbol,
            quantity=abs_shares,
            transaction_type=transaction_type,
            order_type='MKT',
            exchange_segment=exchange,
            product='MIS'  # Intraday for now
        )
        
        if order and order.get('status') != 'rejected':
            # Initialize position if not exists
            if symbol not in self.positions:
                self.positions[symbol] = 0
            
            old_position = self.positions[symbol]
            
            # Ensure old_position is scalar
            if isinstance(old_position, (list, tuple, np.ndarray)):
                old_position = old_position[0] if len(old_position) > 0 else 0
                self.positions[symbol] = old_position
            
            # Update position
            self.positions[symbol] = self.positions[symbol] + shares
            
            # Update cash
            if transaction_type == 'B':
                self.cash -= cost
            else:
                self.cash += cost
            
            # Update trade history for state calculations
            self.hedger_trade_history.append(shares)
            
            # Record trade
            trade = {
                'timestamp': datetime.now(),
                'symbol': symbol,
                'shares': shares,
                'price': float(price),
                'cost': float(cost),
                'transaction_type': 'BUY' if transaction_type == 'B' else 'SELL',
                'old_position': int(old_position),
                'new_position': int(self.positions[symbol]),
                'cash_after': float(self.cash)
            }
            
            # Handle predictions safely
            if predictions:
                try:
                    trade['predictions'] = {}
                    for k, v in predictions.items():
                        if isinstance(v, (list, tuple)):
                            trade['predictions'][str(k)] = float(v[0]) if len(v) > 0 else 0.0
                        else:
                            trade['predictions'][str(k)] = float(v)
                except Exception as e:
                    print(f"⚠️ Could not save predictions: {e}")
                    trade['predictions'] = {}
            
            self.trade_history.append(trade)
            self.total_trades += 1
            
            # Calculate P&L
            pnl = self._calculate_pnl()
            self.pnl_history.append(pnl)
            
            print(f"\n✅ EXECUTED: {'BUY' if transaction_type=='B' else 'SELL'} {abs_shares} {symbol} @ ₹{price:.2f}")
            print(f"   Position: {old_position} → {self.positions[symbol]}")
            print(f"   Cash: ₹{self.cash:,.0f}")
            print(f"   P&L: ₹{pnl:,.0f}")
            
            # Update dashboard safely
            if self.dashboard_update_callback:
                try:
                    # Calculate total position value safely
                    total_position_value = 0
                    for sym, pos in self.positions.items():
                        if isinstance(pos, (list, tuple, np.ndarray)):
                            pos = pos[0] if len(pos) > 0 else 0
                        total_position_value += float(pos) * price
                    
                    state = {
                        'positions': {},
                        'cash': float(self.cash),
                        'pnl': float(pnl),
                        'trades': self.trade_history[-10:],  # Last 10 trades
                        'mode': 'PAPER' if self.paper_trading else 'LIVE',
                        'environment': 'uat',
                        'connection_status': 'connected'
                    }
                    
                    # Clean positions for dashboard
                    for k, v in self.positions.items():
                        if isinstance(v, (list, tuple, np.ndarray)):
                            state['positions'][k] = int(v[0]) if len(v) > 0 else 0
                        else:
                            state['positions'][k] = int(v)
                    
                    self.dashboard_update_callback(state)
                except Exception as e:
                    print(f"⚠️ Dashboard update failed: {e}")
    
    def _calculate_pnl(self) -> float:
        """Calculate current P&L"""
        try:
            # Start with cash
            total_value = float(self.cash)
            
            # Add value of all positions using last known prices
            for symbol, position in self.positions.items():
                if isinstance(position, (list, tuple, np.ndarray)):
                    position = position[0] if len(position) > 0 else 0
                position = float(position)
                
                if position == 0:
                    continue
                
                # ===== FIX 7: Use last_prices instead of connector =====
                if symbol in self.last_prices:
                    current_price = self.last_prices[symbol]
                else:
                    # Use a reasonable default
                    defaults = {'RELIANCE': 2500, 'TCS': 3500, 'HDFC': 1650, 
                               'INFY': 1450, 'NIFTY': 22500, 'BANKNIFTY': 48000}
                    current_price = defaults.get(symbol, 1000)
                
                total_value += position * float(current_price)
            
            # P&L relative to initial capital
            return total_value - self.initial_capital
        except Exception as e:
            print(f"⚠️ P&L calculation failed: {e}")
            return 0.0
    
    def _print_performance_summary(self):
        """Print trading performance"""
        if not self.trade_history:
            return
        
        final_pnl = self._calculate_pnl()
        
        # Calculate win rate
        wins = 0
        for i, trade in enumerate(self.trade_history):
            if trade['shares'] > 0:  # Long position
                if i < len(self.trade_history) - 1:
                    # Check if price increased after buy
                    next_price = self.trade_history[i+1].get('price', trade['price'])
                    if next_price > trade['price']:
                        wins += 1
            else:  # Short position
                if i < len(self.trade_history) - 1:
                    next_price = self.trade_history[i+1].get('price', trade['price'])
                    if next_price < trade['price']:
                        wins += 1
        
        win_rate = wins / len(self.trade_history) if self.trade_history else 0
        
        print("\n" + "="*70)
        print("📊 TRADING PERFORMANCE SUMMARY")
        print("="*70)
        print(f"\nTrading Period: {self.start_time.strftime('%Y-%m-%d %H:%M') if self.start_time else 'N/A'} to "
              f"{datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"\n📈 Statistics:")
        print(f"   • Total Trades: {self.total_trades}")
        print(f"   • Win Rate: {win_rate:.1%}")
        print(f"   • Final P&L: ₹{final_pnl:,.0f}")
        print(f"   • Final Cash: ₹{self.cash:,.0f}")
        
        # Save trade history
        self._save_trade_history()
    
    def _save_trade_history(self):
        """Save trade history"""
        filename = f"./trading_logs/kotak_trades_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs('./trading_logs', exist_ok=True)
        
        # Convert to serializable
        trades_serializable = []
        for trade in self.trade_history:
            trade_copy = trade.copy()
            if 'timestamp' in trade_copy and hasattr(trade_copy['timestamp'], 'isoformat'):
                trade_copy['timestamp'] = trade_copy['timestamp'].isoformat()
            trades_serializable.append(trade_copy)
        
        with open(filename, 'w') as f:
            json.dump(trades_serializable, f, indent=2)
        
        print(f"\n💾 Trade history saved to {filename}")



        
This is my current version of live_trading_engine.py
Can you analyse this properly and update this trading engine according to my this requirenment