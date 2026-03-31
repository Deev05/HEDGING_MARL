# models/hedger_agent.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import deque
import random

class StateEncoder(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=256):  # Changed to 20
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    
    def forward(self, x):
        return self.network(x)

class ActionHead(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Tanh()  # Output in [-1, 1]
        )
    
    def forward(self, x):
        return self.network(x)

class ValueHead(nn.Module):
    def __init__(self, hidden_dim=256):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, x):
        return self.network(x)

class AdversaryPredictor(nn.Module):
    def __init__(self, input_dim=21, hidden_dim=128):  # Changed to 21 (20 state + 1 action)
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state, action):
        # Concatenate state and action
        x = torch.cat([state, action], dim=-1)
        return self.network(x)

class StealthEstimator(nn.Module):
    def __init__(self, state_dim=20, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim + 1, hidden_dim),  # state + action
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, state, action):
        # Concatenate raw state and action
        x = torch.cat([state, action], dim=-1)
        return self.network(x)

class NeuralHedger(nn.Module):
    def __init__(self, state_dim=20, hidden_dim=256):
        super().__init__()
        self.state_dim = state_dim
        self.state_encoder = StateEncoder(state_dim, hidden_dim)
        self.action_head = ActionHead(hidden_dim)
        self.value_head = ValueHead(hidden_dim)
        
        # Adversary predictor network
        self.adversary_predictor = AdversaryPredictor(input_dim=state_dim + 1, hidden_dim=hidden_dim)
        
        # Stealth estimator - takes raw state + action
        self.stealth_estimator = StealthEstimator(state_dim=state_dim, hidden_dim=64)
        
        # Initialize weights for stable training
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        """Initialize weights for stable training"""
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
        
    def forward(self, state):
        # Add input validation
        if torch.isnan(state).any() or torch.isinf(state).any():
            # Replace NaN/Inf with zeros
            state = torch.where(torch.isnan(state), torch.zeros_like(state), state)
            state = torch.where(torch.isinf(state), torch.zeros_like(state), state)
        
        features = self.state_encoder(state)
        action = self.action_head(features)
        value = self.value_head(features)
        
        # Clip outputs to safe range
        action = torch.clamp(action, -2.0, 2.0)
        value = torch.clamp(value, -100, 100)
        
        return action, value
    
    def get_action_with_prediction(self, state):
        """Get action and predict adversary's response"""
        # Add input validation
        if torch.isnan(state).any() or torch.isinf(state).any():
            state = torch.where(torch.isnan(state), torch.zeros_like(state), state)
            state = torch.where(torch.isinf(state), torch.zeros_like(state), state)
        
        features = self.state_encoder(state)
        action = self.action_head(features)
        action = torch.clamp(action, -2.0, 2.0)
        
        # Predict adversary's action
        predicted_adv = self.adversary_predictor(state, action)
        predicted_adv = torch.clamp(predicted_adv, -1.0, 1.0)
        
        # Estimate stealth using raw state and action
        stealth = self.stealth_estimator(state, action)
        stealth = torch.clamp(stealth, 0.0, 1.0)
        
        return action, predicted_adv, stealth
    
    def update_adversary_predictor(self, states, actions, adv_actions):
        """Update the adversary predictor network"""
        predictions = self.adversary_predictor(states, actions)
        predictions = torch.clamp(predictions, -1.0, 1.0)
        loss = F.mse_loss(predictions, adv_actions)
        return loss

class ReplayBuffer:
    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, adv_action=0):
        self.buffer.append((state, action, reward, next_state, done, adv_action))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, adv_action = zip(*batch)
        
        return (np.array(state), 
                np.array(action), 
                np.array(reward), 
                np.array(next_state), 
                np.array(done),
                np.array(adv_action))
    
    def __len__(self):
        return len(self.buffer)