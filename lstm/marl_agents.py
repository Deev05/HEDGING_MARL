# marl_agents.py
"""
Specialized agents for the 3-player hedging game
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from marl_core import PPONetwork, CentralizedCritic

class HedgerAgent:
    """
    YOU - The hedger trying to manage portfolio risk
    Uses LSTM predictions to inform decisions
    State dimension: 20 (market state) + optional LSTM features
    """
    
    def __init__(
        self,
        state_dim: int = 20,  # Base market state
        lstm_feature_dim: int = 6,  # 3 horizons * (mean, std)
        action_dim: int = 1,  # [-2, 2] shares to trade
        hidden_dim: int = 256,
        learning_rate: float = 3e-4,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        self.action_dim = action_dim
        self.base_state_dim = state_dim
        self.lstm_feature_dim = lstm_feature_dim
        
        # Create TWO networks - one with LSTM, one without
        # Network for when LSTM features are available
        self.policy_with_lstm = PPONetwork(
            input_dim=state_dim + lstm_feature_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=2
        ).to(device)
        
        # Network for when LSTM features are NOT available (testing)
        self.policy_without_lstm = PPONetwork(
            input_dim=state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=2
        ).to(device)
        
        # Share weights between networks? No - they have different input sizes
        # But we'll use the same optimizer for both
        self.optimizer = torch.optim.AdamW(
            list(self.policy_with_lstm.parameters()) + 
            list(self.policy_without_lstm.parameters()),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # Flag to track which network we're using
        self.using_lstm = False
        
        # For tracking
        self.name = "Hedger"
        
    def act(
        self,
        state: np.ndarray,
        lstm_predictions: Dict[int, Tuple[float, float]] = None,
        deterministic: bool = False
    ) -> Tuple[float, float, float]:
        """
        Decide how many shares to trade
        
        Args:
            state: Current market state (20-dim)
            lstm_predictions: LSTM predictions for this instrument
            deterministic: Whether to act deterministically
            
        Returns:
            action: Number of shares to trade (scaled to [-2, 2])
            log_prob: Log probability of this action
            value: State value
        """
        # ===== ADD THIS VALIDATION =====
        # Check for NaN/Inf in state
        if np.any(~np.isfinite(state)):
            print(f"⚠️ Non-finite values in hedger state, replacing with zeros")
            state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)

        # Check if we have LSTM predictions
        if lstm_predictions is not None and len(lstm_predictions) > 0:
            self.using_lstm = True
            # Add predictions to state
            pred_features = []
            for h in [1, 5, 390]:  # 1min, 5min, 1day
                if h in lstm_predictions:
                    mean, std = lstm_predictions[h]
                    pred_features.extend([mean / 100, std / 100])  # Normalize
                else:
                    pred_features.extend([0, 0])
            
            full_state = np.concatenate([state, pred_features])
            state_tensor = torch.FloatTensor(full_state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action, log_prob, value = self.policy_with_lstm.get_action(
                    state_tensor,
                    deterministic=deterministic
                )
        else:
            self.using_lstm = False
            # Use base state only
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                action, log_prob, value = self.policy_without_lstm.get_action(
                    state_tensor,
                    deterministic=deterministic
                )
        
        return (
            action.cpu().numpy()[0, 0],
            log_prob.cpu().numpy()[0],
            value.cpu().numpy()[0, 0]
        )
    
    def update(self, loss: torch.Tensor):
        """Update the appropriate policy"""
        self.optimizer.zero_grad()
        loss.backward()
        
        # Clip gradients for both networks
        if self.using_lstm:
            torch.nn.utils.clip_grad_norm_(self.policy_with_lstm.parameters(), max_norm=1.0)
        else:
            torch.nn.utils.clip_grad_norm_(self.policy_without_lstm.parameters(), max_norm=1.0)
            
        self.optimizer.step()
    
    def save_models(self, path_prefix: str):
        """Save both networks"""
        torch.save(self.policy_with_lstm.state_dict(), f"{path_prefix}_hedger_with_lstm.pt")
        torch.save(self.policy_without_lstm.state_dict(), f"{path_prefix}_hedger_without_lstm.pt")
    
    def load_models(self, path_prefix: str):
        """Load both networks"""
        self.policy_with_lstm.load_state_dict(torch.load(f"{path_prefix}_hedger_with_lstm.pt"))
        self.policy_without_lstm.load_state_dict(torch.load(f"{path_prefix}_hedger_without_lstm.pt"))


class MarketMakerAgent:
    """
    Market Maker - sets bid/ask prices for options
    State dimension: 10 (market state for MM)
    """
    
    def __init__(
        self,
        state_dim: int = 10,  # Market maker specific state (from _build_mm_state)
        action_dim: int = 2,  # [bid_multiplier, ask_multiplier]
        hidden_dim: int = 256,
        learning_rate: float = 3e-4,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        self.action_dim = action_dim
        
        # Custom network for MM (not using PPONetwork directly due to special output)
        self.network = nn.Sequential(
            nn.Linear(state_dim + 2, hidden_dim),  # +2 for inventory info
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        ).to(device)
        
        self.bid_head = nn.Linear(hidden_dim, 1).to(device)
        self.ask_head = nn.Linear(hidden_dim, 1).to(device)
        self.value_head = nn.Linear(hidden_dim, 1).to(device)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            list(self.network.parameters()) + 
            list(self.bid_head.parameters()) + 
            list(self.ask_head.parameters()) + 
            list(self.value_head.parameters()),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # Inventory tracking
        self.inventory = 0
        self.inventory_risk_aversion = 0.5
        
        self.name = "MarketMaker"
        
    def forward(self, state_tensor):
        """Forward pass through network"""
        features = self.network(state_tensor)
        
        # Get bid/ask multipliers (centered around 1.0)
        bid_raw = torch.tanh(self.bid_head(features)) * 0.05  # [-0.05, 0.05]
        ask_raw = torch.tanh(self.ask_head(features)) * 0.05
        
        bid_mult = 1.0 - torch.abs(bid_raw)  # [0.95, 1.0]
        ask_mult = 1.0 + torch.abs(ask_raw)  # [1.0, 1.05]
        
        # Ensure bid < ask
        bid_mult = torch.min(bid_mult, ask_mult - 0.01)
        
        value = self.value_head(features)
        
        return torch.cat([bid_mult, ask_mult], dim=-1), value
        
    def act(
        self,
        state: np.ndarray,
        fair_price: float,
        deterministic: bool = False
    ) -> Tuple[float, float, float]:
        """
        Set bid and ask prices - returns spread adjustment as scalar
        
        Args:
            state: Current market state (10-dim)
            fair_price: Fair value of the option
            deterministic: Whether to act deterministically
            
        Returns:
            action: Spread adjustment scalar (0 = neutral, positive = wider spread)
            log_prob: Log probability
            value: State value
        """
        # Add inventory info to state
        inventory_state = np.concatenate([
            state,
            [self.inventory / 100, self.inventory_risk_aversion]
        ])
        
        state_tensor = torch.FloatTensor(inventory_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, value = self.forward(state_tensor)
            
            # action is now [bid_mult, ask_mult] as a 2-element tensor
            # Convert to a single spread adjustment scalar
            bid_mult = action[0, 0].item()
            ask_mult = action[0, 1].item()
            
            # Calculate spread as a single scalar
            spread = ask_mult - bid_mult  # How wide the spread is
            mid = (bid_mult + ask_mult) / 2  # Mid price
            
            # Return a scalar that represents the market maker's decision
            # Positive = wider spread, negative = tighter spread
            action_scalar = spread - 0.02  # Center around 0.02 (2% spread)
            
            # Deterministic for MM
            log_prob = torch.tensor(0.0)
        
        return (
            float(action_scalar),
            log_prob.cpu().numpy(),
            value.cpu().numpy()[0, 0]
        )
    
    def update_inventory(self, trade: float):
        """Update inventory after trade"""
        self.inventory += trade
        
    def get_loss(self, states, actions, returns, advantages):
        """Calculate loss for MM"""
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        returns_tensor = torch.FloatTensor(returns).unsqueeze(1).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).unsqueeze(1).to(self.device)
        
        # Forward pass
        pred_actions, values = self.forward(states_tensor)
        
        # Value loss
        value_loss = F.mse_loss(values, returns_tensor)
        
        # Action loss (simplified - just try to match target actions)
        action_loss = F.mse_loss(pred_actions, actions_tensor)
        
        total_loss = value_loss + action_loss
        
        return total_loss, {
            'value_loss': value_loss.item(),
            'action_loss': action_loss.item()
        }
    
    def update(self, loss: torch.Tensor):
        """Update policy"""
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.network.parameters()) + 
            list(self.bid_head.parameters()) + 
            list(self.ask_head.parameters()) + 
            list(self.value_head.parameters()), 
            max_norm=1.0
        )
        self.optimizer.step()


class AdversaryAgent:
    """
    Adversary - tries to detect and front-run hedger
    Full RL agent that learns from patterns
    State dimension: 15 (adversary specific state)
    """
    
    def __init__(
        self,
        state_dim: int = 15,  # Adversary specific state (from _build_adversary_state)
        pattern_dim: int = 5,  # Pattern features we add
        action_dim: int = 1,  # [-1, 1] aggressiveness
        hidden_dim: int = 256,
        learning_rate: float = 3e-4,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.device = device
        self.action_dim = action_dim
        
        # Combined state dimension
        total_state_dim = state_dim + pattern_dim
        
        # Policy network
        self.policy = PPONetwork(
            input_dim=total_state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            num_layers=2
        ).to(device)
        
        # Pattern detection network (separate)
        self.pattern_detector = nn.Sequential(
            nn.Linear(total_state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # Probability that pattern exists
        ).to(device)
        
        # Optimizers
        self.policy_optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        self.detector_optimizer = torch.optim.AdamW(
            self.pattern_detector.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        
        # Track hedger's trades for pattern detection
        self.trade_history = []
        self.detection_history = []
        
        self.name = "Adversary"
        
    def _calculate_pattern_features(self, recent_trades: List[float]) -> np.ndarray:
        """Calculate pattern features from recent trades"""
        if len(recent_trades) > 5:
            trades = recent_trades[-10:] if len(recent_trades) >= 10 else recent_trades
            pattern_features = [
                np.mean(trades),
                np.std(trades) if len(trades) > 1 else 0,
                np.mean(np.abs(trades)),
                len([t for t in trades if abs(t) > 0.5]) / len(trades),  # Frequency of large trades
                self._calculate_autocorrelation(trades)
            ]
        else:
            pattern_features = [0, 0, 0, 0, 0]
        
        return np.array(pattern_features, dtype=np.float32)
    
    def _calculate_autocorrelation(self, series: List[float]) -> float:
        """Calculate autocorrelation of trade series"""
        if len(series) < 3:
            return 0
        try:
            return np.corrcoef(series[:-1], series[1:])[0, 1]
        except:
            return 0
    
    def act(
        self,
        state: np.ndarray,
        recent_hedger_trades: List[float],
        deterministic: bool = False
    ) -> Tuple[float, float, float, float]:
        """
        Decide whether to front-run
        
        Args:
            state: Current market state (15-dim)
            recent_hedger_trades: Last N hedger trades
            deterministic: Whether to act deterministically
            
        Returns:
            action: Aggressiveness [-1, 1] (sign indicates direction)
            log_prob: Log probability
            value: State value
            detection_prob: Probability that hedger is detected
        """
        # Update trade history
        self.trade_history.extend(recent_hedger_trades)
        if len(self.trade_history) > 100:
            self.trade_history = self.trade_history[-100:]
        
        # Calculate pattern features
        pattern_features = self._calculate_pattern_features(self.trade_history)
        
        # Augment state with pattern features
        full_state = np.concatenate([state, pattern_features])
        state_tensor = torch.FloatTensor(full_state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # Detect pattern
            detection_prob = self.pattern_detector(state_tensor).item()
            
            # Decide action using policy
            action, log_prob, value = self.policy.get_action(
                state_tensor,
                deterministic=deterministic
            )
            
            # Action is already in [-1, 1] due to tanh in PPONetwork
            
            # Adjust based on detection confidence
            action_scaled = action.cpu().numpy()[0, 0] * detection_prob
        
        return (
            action_scaled,
            log_prob.cpu().numpy()[0],
            value.cpu().numpy()[0, 0],
            detection_prob
        )
    
    def update_policy(self, loss: torch.Tensor):
        """Update policy network"""
        self.policy_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=1.0)
        self.policy_optimizer.step()
    
    def update_detector(
        self,
        state: np.ndarray,
        recent_trades: List[float],
        was_successful: bool
    ):
        """Update pattern detector based on success"""
        pattern_features = self._calculate_pattern_features(recent_trades)
        full_state = np.concatenate([state, pattern_features])
        state_tensor = torch.FloatTensor(full_state).unsqueeze(0).to(self.device)
        target = torch.FloatTensor([[1.0 if was_successful else 0.0]]).to(self.device)
        
        prediction = self.pattern_detector(state_tensor)
        loss = F.binary_cross_entropy(prediction, target)
        
        self.detector_optimizer.zero_grad()
        loss.backward()
        self.detector_optimizer.step()
        
        return loss.item()