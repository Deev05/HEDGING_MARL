# models/adversary_agent.py

import torch
import torch.nn as nn
import numpy as np

class StrategicAdversary(nn.Module):
    """
    Adversary that learns to detect and exploit hedging patterns
    """
    
    def __init__(self, state_dim=21, hidden_dim=128):  # Changed to 21 (20 state + 1 action)
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )
        self.aggression = 1.0
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize weights for stable training"""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(self, state):
        # Input validation
        if torch.isnan(state).any() or torch.isinf(state).any():
            state = torch.where(torch.isnan(state), torch.zeros_like(state), state)
            state = torch.where(torch.isinf(state), torch.zeros_like(state), state)
        
        action = self.network(state) * self.aggression
        action = torch.clamp(action, -1.0, 1.0)
        return action
    
    def detect_pattern(self, state):
        """Estimate probability hedger is active"""
        # This method seems unused - you might want to remove it or implement it
        return torch.sigmoid(self.network(state))
    
    def exploit_strategy(self, state, hedger_trade):
        """
        Given hedger's trade, what's the best response?
        This is game theory in action
        """
        # If hedger bought, adversary sells (front-run)
        if hedger_trade > 0.5:
            return -1.0
        elif hedger_trade < -0.5:
            return 1.0
        else:
            return 0.0

class AdaptiveRuleAdversary:
    """
    Simpler adversary that adapts its strategy based on hedger's behavior
    Useful for ablation studies
    """
    
    def __init__(self):
        self.aggression = 1.0
        self.memory = []
        self.pattern_window = 10
    
    def act(self, state, hedger_trade_history):
        """Rule-based adversary that tries to detect patterns"""
        if len(hedger_trade_history) < self.pattern_window:
            return 0
        
        # Look for patterns in recent trades
        recent_trades = hedger_trade_history[-self.pattern_window:]
        
        # Calculate average trade size
        avg_trade = np.mean(np.abs(recent_trades))
        
        # Detect if trades are becoming more predictable
        trade_changes = np.diff(recent_trades)
        if len(trade_changes) > 1:
            predictability = 1.0 / (np.std(trade_changes) + 1e-8)
        else:
            predictability = 0.0
        
        # Adversary action based on detected patterns
        if predictability > 2.0 and avg_trade > 0.1:
            # Counter the predicted trade direction
            predicted_direction = np.sign(np.mean(recent_trades))
            action = -predicted_direction * self.aggression * 0.5
        else:
            action = 0
        
        return np.clip(action, -1.0, 1.0)