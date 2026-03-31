# models/option_pricing_nn.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class NeuralOptionPricer(nn.Module):
    """
    Neural network that learns to price options from market data
    Instead of assuming Black-Scholes, it learns the actual pricing kernel
    """
    def __init__(self, input_dim=5, hidden_dim=128):
        super().__init__()
        
        # Market features: [S, K, T, r, volatility_estimate, moneyness, volume, open_interest]
        self.input_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Pricing network
        self.pricing_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)  # Output: option price
        )
        
        # Greek networks (learn sensitivities end-to-end)
        self.delta_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.gamma_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.vega_network = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
    def forward(self, x):
        """
        Returns: (price, delta, gamma, vega)
        All learned end-to-end from data
        """
        features = self.input_encoder(x)
        
        price = self.pricing_network(features)
        delta = torch.tanh(self.delta_network(features))  # Bound delta to [-1, 1]
        gamma = F.softplus(self.gamma_network(features))  # Gamma positive
        vega = F.softplus(self.vega_network(features))    # Vega positive
        
        return price, delta, gamma, vega
    
    def hedge_ratio(self, x):
        """The delta hedge ratio (learned, not assumed)"""
        _, delta, _, _ = self.forward(x)
        return delta

class NeuralVolatilitySurface(nn.Module):
    """
    Learns the volatility surface from market data
    Instead of assuming constant volatility
    """
    def __init__(self, n_strikes=10, n_expiries=5):
        super().__init__()
        
        self.strike_embedding = nn.Embedding(n_strikes, 32)
        self.expiry_embedding = nn.Embedding(n_expiries, 32)
        
        self.surface_network = nn.Sequential(
            nn.Linear(32 + 32 + 1, 128),  # +1 for moneyness
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Softplus()  # Volatility positive
        )
        
    def forward(self, strike_idx, expiry_idx, moneyness):
        strike_feat = self.strike_embedding(strike_idx)
        expiry_feat = self.expiry_embedding(expiry_idx)
        
        combined = torch.cat([strike_feat, expiry_feat, moneyness.unsqueeze(-1)], dim=-1)
        volatility = self.surface_network(combined)
        
        return volatility