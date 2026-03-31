# environment/three_agent_market.py
"""
Three-agent market simulation:
- Hedger: Tries to hedge option position
- Market Maker: Provides liquidity, captures spread
- Adversary: Attempts to manipulate prices
"""

import numpy as np
from typing import Dict, Tuple, Optional
from scipy.stats import norm
import math

class ThreeAgentMarketEnv:
    """
    Market environment with three interacting agents:
    1. Hedger - Manages option risk
    2. Market Maker - Provides liquidity
    3. Adversary - Tries to exploit patterns
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        
        # Market parameters
        self.initial_price = self.config.get('initial_price', 100.0)
        self.volatility = self.config.get('volatility', 0.2)
        self.risk_free_rate = self.config.get('risk_free_rate', 0.05)
        self.time_to_maturity = self.config.get('time_to_maturity', 30/365)
        
        # Option parameters
        self.strike_price = self.initial_price  # ATM option
        self.option_position = 1.0  # Short 1 call option
        
        # Agent positions
        self.hedger_inventory = 0.0
        self.mm_inventory = 0.0
        self.adv_inventory = 0.0
        
        # Agent cash
        self.hedger_cash = 0.0
        self.mm_cash = 100000.0  # Starting capital
        self.adv_cash = 50000.0
        
        # Market state
        self.current_price = self.initial_price
        self.current_step = 0
        self.max_steps = self.config.get('max_steps', 252)
        
        # Tracking
        self.price_history = [self.initial_price]
        self.hedger_trade_history = []
        self.mm_trade_history = []
        self.adv_trade_history = []
        
        # Greeks
        self.delta = 0.0
        self.gamma = 0.0
        self.vega = 0.0
        self.theta = 0.0
        
        self._calculate_greeks()
        
    def _calculate_greeks(self):
        """Calculate option Greeks"""
        S = self.current_price
        K = self.strike_price
        T = max(self.time_to_maturity, 1e-6)
        r = self.risk_free_rate
        sigma = self.volatility
        
        try:
            d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            self.delta = norm.cdf(d1)
            self.gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
            self.vega = S * norm.pdf(d1) * math.sqrt(T)
            self.theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                         - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
        except:
            self.delta = 0.5
            self.gamma = 0.1
            self.vega = 0.2
            self.theta = -0.01
    
    def reset(self) -> np.ndarray:
        """Reset environment"""
        self.current_step = 0
        self.current_price = self.initial_price * (1 + 0.01 * np.random.randn())
        self.time_to_maturity = self.config.get('time_to_maturity', 30/365)
        
        self.hedger_inventory = 0.0
        self.mm_inventory = 0.0
        self.adv_inventory = 0.0
        
        self.hedger_cash = 0.0
        self.mm_cash = 100000.0
        self.adv_cash = 50000.0
        
        self.price_history = [self.current_price]
        self.hedger_trade_history = []
        self.mm_trade_history = []
        self.adv_trade_history = []
        
        self._calculate_greeks()
        
        return self._get_state()
    
    def _get_state(self) -> np.ndarray:
        """Return market state vector"""
        return np.array([
            float(self.current_price / 100.0),              # 0: Normalized price
            float(self.delta),                               # 1: Delta
            float(self.gamma * 100),                          # 2: Gamma
            float(self.vega / 100),                           # 3: Vega
            float(self.theta * 1000),                         # 4: Theta
            float(self.time_to_maturity),                     # 5: Time to expiry
            float(self.volatility),                           # 6: Volatility
            float(self.hedger_inventory / 10),                # 7: Hedger position
            float(self.mm_inventory / 10),                    # 8: MM position
            float(self.adv_inventory / 10),                    # 9: Adv position
            float(len(self.hedger_trade_history) / 100),      # 10: Trade count
            float(self._calculate_order_imbalance()),         # 11: Order imbalance
            float(self._calculate_momentum()),                # 12: Price momentum
            float(self._calculate_spread()),                  # 13: Bid-ask spread
            float(self.hedger_cash / 100000),                 # 14: Hedger cash
        ], dtype=np.float32)
    
    def _calculate_order_imbalance(self) -> float:
        """Calculate order imbalance from recent trades"""
        recent = self.hedger_trade_history[-10:] if len(self.hedger_trade_history) >= 10 else []
        if not recent:
            return 0.0
        buy_volume = sum(max(0, t) for t in recent)
        sell_volume = sum(max(0, -t) for t in recent)
        total = buy_volume + sell_volume
        return (buy_volume - sell_volume) / (total + 1e-8)
    
    def _calculate_momentum(self) -> float:
        """Calculate price momentum"""
        if len(self.price_history) < 5:
            return 0.0
        return (self.price_history[-1] - self.price_history[-5]) / self.price_history[-5]
    
    def _calculate_spread(self) -> float:
        """Calculate effective spread"""
        return 0.001 + 0.0005 * abs(self.hedger_inventory)  # Simple spread model
    
    def step(
        self,
        hedger_action: float,
        mm_action: float,
        adv_action: float
    ) -> Tuple[np.ndarray, float, float, float, bool, dict]:
        """
        Execute one step with all three agents
        
        Args:
            hedger_action: Hedge position change
            mm_action: Market maker spread adjustment
            adv_action: Adversary trade size
            
        Returns:
            next_state, hedger_reward, mm_reward, adv_reward, done, info
        """
        self.current_step += 1
        
        # FIX: Ensure actions are scalars
        hedger_action = float(hedger_action) if hasattr(hedger_action, 'item') else hedger_action
        mm_action = float(mm_action) if hasattr(mm_action, 'item') else mm_action
        adv_action = float(adv_action) if hasattr(adv_action, 'item') else adv_action

        # Track trades
        self.hedger_trade_history.append(hedger_action)
        self.mm_trade_history.append(mm_action)
        self.adv_trade_history.append(adv_action)
        
        # Update positions
        self.hedger_inventory += hedger_action
        self.mm_inventory += mm_action
        self.adv_inventory += adv_action
        
        # Calculate price impact from all agents
        total_flow = hedger_action + mm_action + adv_action
        price_impact = 0.001 * total_flow + 0.0005 * abs(total_flow) * np.sign(total_flow)
        
        # Add random market movement
        market_return = np.random.randn() * self.volatility / np.sqrt(252)
        
        # Update price
        self.current_price *= np.exp(market_return + price_impact)
        self.price_history.append(self.current_price)
        
        # Update time
        self.time_to_maturity = max(0, self.time_to_maturity - 1/252)
        
        # Recalculate Greeks
        self._calculate_greeks()
        
        # Calculate cash flows
        execution_price = self.current_price * (1 + 0.0005 * np.sign(hedger_action))
        self.hedger_cash -= hedger_action * execution_price
        
        execution_price_mm = self.current_price * (1 + mm_action * 0.0001)
        self.mm_cash -= mm_action * execution_price_mm
        
        execution_price_adv = self.current_price * (1 + 0.001 * np.sign(adv_action))
        self.adv_cash -= adv_action * execution_price_adv
        
        # Calculate option value
        option_value = self._calculate_option_value()
        
        # Calculate agent rewards
        hedger_reward = self._calculate_hedger_reward(option_value)
        mm_reward = self._calculate_mm_reward()
        adv_reward = self._calculate_adv_reward()
        
        # Check if done
        done = (self.current_step >= self.max_steps or 
                self.time_to_maturity <= 0 or
                abs(self.hedger_inventory) > 100)  # Position limit
        
        info = {
            'current_price': self.current_price,
            'hedger_inventory': self.hedger_inventory,
            'mm_inventory': self.mm_inventory,
            'adv_inventory': self.adv_inventory,
            'option_value': option_value,
            'price_impact': price_impact,
            'step': self.current_step
        }
        
        return self._get_state(), hedger_reward, mm_reward, adv_reward, done, info
    
    def _calculate_option_value(self) -> float:
        """Calculate current option value"""
        if self.time_to_maturity <= 0:
            return max(0, self.current_price - self.strike_price)
        
        # FIX: Ensure values are scalars, not arrays
        S = float(self.current_price) if hasattr(self.current_price, 'item') else self.current_price
        K = float(self.strike_price) if hasattr(self.strike_price, 'item') else self.strike_price
        T = float(self.time_to_maturity)
        r = float(self.risk_free_rate)
        sigma = float(self.volatility)
        
        # Safety checks
        if S <= 0 or K <= 0 or sigma <= 0:
            return max(0, S - K)
        
        try:
            d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
            d2 = d1 - sigma * math.sqrt(T)
            
            # Clip to prevent extreme values
            d1 = max(-10, min(10, d1))
            d2 = max(-10, min(10, d2))
            
            from scipy.stats import norm
            call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
            return max(float(call_price), 0)
            
        except (ValueError, ZeroDivisionError, OverflowError) as e:
            print(f"⚠️ Option price calculation failed: {e}, using intrinsic value")
            return max(0, S - K)
    
    def _calculate_hedger_reward(self, option_value: float) -> float:
        """Calculate hedger's reward - agent learns optimal trade-off"""
        
        # P&L from hedger's perspective
        option_pnl = option_value - self._calculate_initial_option_value()
        hedge_pnl = self.hedger_cash + self.hedger_inventory * self.current_price
        total_pnl = option_pnl + hedge_pnl
        
        # Risk metrics
        hedging_error = abs(self.hedger_inventory - self.delta * self.option_position)
        transaction_cost = 0.001 * abs(self.hedger_trade_history[-1]) if self.hedger_trade_history else 0
        
        # ===== NORMALIZE, DON'T WEIGHT =====
        # Track running statistics for normalization
        if not hasattr(self, 'pnl_history'):
            self.pnl_history = []
            self.error_history = []
        
        self.pnl_history.append(total_pnl)
        self.error_history.append(hedging_error)
        
        # Keep only recent history for normalization
        if len(self.pnl_history) > 100:
            self.pnl_history.pop(0)
            self.error_history.pop(0)
        
        # Normalize to similar scales
        pnl_mean = np.mean(self.pnl_history) if self.pnl_history else 0
        pnl_std = np.std(self.pnl_history) + 1e-8 if len(self.pnl_history) > 1 else 1.0
        error_mean = np.mean(self.error_history) if self.error_history else 0
        error_std = np.std(self.error_history) + 1e-8 if len(self.error_history) > 1 else 1.0
        
        normalized_pnl = (total_pnl - pnl_mean) / pnl_std
        normalized_error = (hedging_error - error_mean) / error_std
        normalized_cost = transaction_cost / (pnl_std + 1e-8)
        
        # The agent learns the trade-off naturally
        # Both components are on similar scales
        reward = normalized_pnl - normalized_error - normalized_cost
        
        return float(reward)
    
    def _calculate_initial_option_value(self) -> float:
        """Calculate initial option value for P&L reference"""
        if not hasattr(self, '_initial_option_value'):
            self._initial_option_value = self._calculate_option_value()
        return self._initial_option_value
    
    def _calculate_mm_reward(self) -> float:
        """Calculate market maker reward (spread capture - inventory risk)"""
        if len(self.mm_trade_history) < 2:
            return 0.0
        
        spread_revenue = 0.001 * abs(self.mm_trade_history[-1])  # Simplified
        inventory_risk = -0.01 * self.mm_inventory**2
        pnl = self.mm_cash + self.mm_inventory * self.current_price - 100000  # Initial capital
        
        reward = spread_revenue + inventory_risk + 0.01 * pnl
        return float(reward)
    
    def _calculate_adv_reward(self) -> float:
        """Calculate adversary reward (profit from price manipulation)"""
        if len(self.adv_trade_history) < 2:
            return 0.0
        
        pnl = self.adv_cash + self.adv_inventory * self.current_price - 50000  # Initial capital
        
        # Bonus for detecting hedger patterns
        if len(self.hedger_trade_history) > 10:
            recent = self.hedger_trade_history[-10:]
            predictability = np.std(recent) / (np.mean(np.abs(recent)) + 1e-8)
            pattern_bonus = 0.1 * (1 - predictability)  # Higher when less predictable
        else:
            pattern_bonus = 0.0
        
        reward = pnl + pattern_bonus
        return float(reward)
    
    def render(self):
        """Print current state"""
        print(f"\n=== Step {self.current_step} ===")
        print(f"Price: {self.current_price:.2f} | Delta: {self.delta:.3f}")
        print(f"Hedger: {self.hedger_inventory:.2f} | MM: {self.mm_inventory:.2f} | Adv: {self.adv_inventory:.2f}")
        print(f"Hedger Cash: {self.hedger_cash:.2f} | MM Cash: {self.mm_cash:.2f} | Adv Cash: {self.adv_cash:.2f}")