# baselines/baseline_models.py
"""
Implementation of all baseline hedging strategies
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.stats import norm
import math

class DeltaNeutralHedger:
    """
    Classic delta-neutral hedging
    Rebalances to target -delta position daily
    """
    
    def __init__(self, rebalance_frequency: str = 'daily'):
        self.name = "Delta Neutral"
        self.rebalance_frequency = rebalance_frequency
        self.position = 0
        
    def reset(self):
        """Reset hedger state"""
        self.position = 0
        
    def act(
        self,
        delta: float,
        gamma: float,
        current_position: float,
        price: float,
        volatility: float,
        time_to_expiry: float
    ) -> float:
        """
        Decide how many shares to trade
        
        Returns:
            trade_size: Number of shares to trade
        """
        # Target is negative delta (since we're short options)
        target_position = -delta * 100  # Scale to shares
        
        # Simple proportional adjustment
        trade_size = target_position - current_position
        
        # Add small threshold to avoid excessive trading
        if abs(trade_size) < 0.5:  # Minimum trade size
            return 0
            
        return trade_size


class BlackScholesHedger:
    """
    Black-Scholes continuous hedging
    With rebalancing bands to reduce transaction costs
    """
    
    def __init__(self, rebalance_threshold: float = 0.02):
        self.name = "Black-Scholes"
        self.rebalance_threshold = rebalance_threshold
        self.position = 0
        self.last_rebalance_price = None
        
    def reset(self):
        """Reset hedger state"""
        self.position = 0
        self.last_rebalance_price = None
        
    def act(
        self,
        delta: float,
        gamma: float,
        current_position: float,
        price: float,
        volatility: float,
        time_to_expiry: float
    ) -> float:
        """
        Black-Scholes with rebalancing bands
        """
        # Theoretical target
        target_position = -delta * 100
        
        # Only rebalance if delta moved significantly
        if self.last_rebalance_price is not None:
            # Calculate how much delta should have changed
            theoretical_change = abs(delta - (self.last_rebalance_price / price)) * 100
            
            if theoretical_change < self.rebalance_threshold:
                return 0
        
        # Rebalance
        trade_size = target_position - current_position
        self.last_rebalance_price = price
        
        return trade_size


class StaticHedger:
    """
    Static hedge - set once at beginning and hold
    """
    
    def __init__(self):
        self.name = "Static Hedge"
        self.initial_hedge = 0
        self.hedge_set = False
        
    def reset(self):
        """Reset hedger state"""
        self.initial_hedge = 0
        self.hedge_set = False
        
    def act(
        self,
        delta: float,
        gamma: float,
        current_position: float,
        price: float,
        volatility: float,
        time_to_expiry: float
    ) -> float:
        """
        Set hedge once at first step
        """
        if not self.hedge_set:
            self.initial_hedge = -delta * 100
            self.hedge_set = True
            return self.initial_hedge - current_position
        
        return 0


class DeepHedgingAgent:
    """
    Single-agent Deep Hedging (Bühler et al. 2018)
    Simplified implementation for comparison
    """
    
    def __init__(self, state_dim: int = 10):
        self.name = "Deep Hedging (Single-RL)"
        self.position = 0
        
        # Simple Q-table approximation (in practice, would be neural network)
        self.q_table = {}
        self.learning_rate = 0.1
        self.discount = 0.95
        self.epsilon = 0.1
        
    def reset(self):
        """Reset hedger state"""
        self.position = 0
        
    # In baseline_models.py, add this to the DeepHedgingAgent class

    def _get_state_key(self, delta, gamma, price, volatility, time_to_expiry):
        """
        Discretize continuous state for Q-learning
        """

        delta = float(delta)
        gamma = float(gamma)
        price = float(price)
        volatility = float(volatility)
        time_to_expiry = float(time_to_expiry)
        # ===== FIX: Handle NaN values =====
        if np.isnan(delta) or np.isinf(delta):
            delta = 0.0
        if np.isnan(gamma) or np.isinf(gamma):
            gamma = 0.0
        if np.isnan(float(price)) or np.isinf(float(price)) or float(price) <= 0:
            price = 100.0  # Default price
        if np.isnan(float(volatility)) or np.isinf(float(volatility)) or float(volatility) <= 0:
            volatility = 0.2
        if np.isnan(time_to_expiry) or np.isinf(time_to_expiry):
            time_to_expiry = 0.5
        
        # Clip values to reasonable ranges
        delta = np.clip(delta, -1, 1)
        gamma = np.clip(gamma, -0.5, 0.5)
        price = np.clip(price, 50, 200)
        volatility = np.clip(volatility, 0.1, 0.5)
        time_to_expiry = np.clip(time_to_expiry, 0, 2)
        
        # Discretize
        delta_bin = int(delta * 10)  # -10 to 10
        gamma_bin = int(gamma * 20)  # -10 to 10
        price_bin = int((price - 50) / 15)  # 0 to 10
        vol_bin = int((volatility - 0.1) / 0.04)  # 0 to 10
        time_bin = int(time_to_expiry * 10)  # 0 to 20
        
        # Ensure bins are within range
        delta_bin = np.clip(delta_bin, -10, 10)
        gamma_bin = np.clip(gamma_bin, -10, 10)
        price_bin = np.clip(price_bin, 0, 10)
        vol_bin = np.clip(vol_bin, 0, 10)
        time_bin = np.clip(time_bin, 0, 20)
        
        return (delta_bin, gamma_bin, price_bin, vol_bin, time_bin)
    
    def act(
        self,
        delta: float,
        gamma: float,
        current_position: float,
        price: float,
        volatility: float,
        time_to_expiry: float
    ) -> float:
        """
        Q-learning based hedging
        """

        if np.isnan(delta) or np.isinf(delta):
            delta = 0.0
        if np.isnan(gamma) or np.isinf(gamma):
            gamma = 0.0
        if np.isnan(price) or np.isinf(price) or price <= 0:
            price = 100.0
        if np.isnan(volatility) or np.isinf(volatility):
            volatility = 0.2
        if np.isnan(time_to_expiry) or np.isinf(time_to_expiry):
            time_to_expiry = 0.5

        state_key = self._get_state_key(delta, gamma, price, volatility, time_to_expiry)
        
        # Possible actions: -2, -1, 0, 1, 2 shares
        actions = [-2, -1, 0, 1, 2]
        
        # Epsilon-greedy
        if np.random.random() < self.epsilon:
            # Explore
            action_idx = np.random.randint(len(actions))
        else:
            # Exploit - choose best action from Q-table
            if state_key in self.q_table:
                action_idx = np.argmax(self.q_table[state_key])
            else:
                action_idx = 2  # Default to no trade
        
        return actions[action_idx]
    
    def update(
        self,
        delta: float,
        gamma: float,
        price: float,
        volatility: float,
        time_to_expiry: float,
        action: float,
        reward: float,
        next_delta: float,
        next_gamma: float,
        next_price: float,
        next_volatility: float,
        next_time: float
    ):
        """Q-learning update"""
        state_key = self._get_state_key(delta, gamma, price, volatility, time_to_expiry)
        next_state_key = self._get_state_key(next_delta, next_gamma, next_price, next_volatility, next_time)
        
        # Map continuous action to discrete index
        action_map = {-2:0, -1:1, 0:2, 1:3, 2:4}
        action_idx = action_map.get(action, 2)
        
        # Initialize if needed
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(5)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(5)
        
        # Q-learning update
        best_next = np.max(self.q_table[next_state_key])
        td_target = reward + self.discount * best_next
        td_error = td_target - self.q_table[state_key][action_idx]
        
        self.q_table[state_key][action_idx] += self.learning_rate * td_error