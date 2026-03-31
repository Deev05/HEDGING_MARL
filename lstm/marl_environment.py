# marl_environment.py
"""
MARL environment wrapper for the 3-agent hedging game
Integrates with real data and LSTM predictions
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from three_agent_market import ThreeAgentMarketEnv
from lstm_model import MultiHorizonLSTM
from lstm_features import FeatureEngineer
import pandas as pd

class MARLEnvironment:
    """
    Wrapper that connects:
    - Real market data (from Phase 1)
    - LSTM predictions (from Phase 2)
    - MARL agents (from Phase 3)
    """
    
    def __init__(
        self,
        market_env: ThreeAgentMarketEnv,
        lstm_model: MultiHorizonLSTM,
        feature_engineer: FeatureEngineer,
        config: dict
    ):
        self.market_env = market_env
        self.lstm_model = lstm_model
        self.feature_engineer = feature_engineer
        self.config = config
        
        # State dimensions for each agent
        self.hedger_state_dim = 15 + 6  # Base state + LSTM features
        self.mm_state_dim = 10
        self.adv_state_dim = 12
        
        # Store recent data for LSTM
        self.recent_features = []
        self.sequence_length = config.get('sequence_length', 30)
        
        # Tracking
        self.episode_count = 0
        self.step_count = 0
        
    def reset(self) -> Tuple[Dict[str, np.ndarray], Dict]:
        """
        Reset environment and return initial states for all agents
        
        Returns:
            states: Dict with keys 'hedger', 'market_maker', 'adversary'
            info: Additional info
        """
        # Reset market environment
        market_state = self.market_env.reset()
        
        # Get LSTM features for current market
        lstm_features = self._get_lstm_features()
        
        # Build states for each agent
        states = {
            'hedger': self._build_hedger_state(market_state, lstm_features),
            'market_maker': self._build_mm_state(market_state),
            'adversary': self._build_adversary_state(market_state)
        }
        
        self.step_count = 0
        
        info = {
            'market_state': market_state,
            'lstm_features': lstm_features,
            'current_price': self.market_env.current_price
        }
        
        return states, info
    
    def step(
        self,
        actions: Dict[str, np.ndarray]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        bool,
        Dict
    ]:
        """
        Execute one step with all agents' actions
        
        Args:
            actions: Dict with keys 'hedger', 'market_maker', 'adversary'
            
        Returns:
            next_states: New states for each agent
            rewards: Rewards for each agent
            done: Whether episode is done
            info: Additional info
        """
        self.step_count += 1
        
        # Parse actions
        hedger_action = actions['hedger']
        mm_action = actions['market_maker']
        adv_action = actions['adversary']
        
        # Execute in market environment
        next_market_state, hedger_reward, mm_reward, adv_reward, done, info = self.market_env.step(
            hedger_action,
            mm_action,
            adv_action
        )
        
        # Get updated LSTM features
        lstm_features = self._get_lstm_features()
        
        # Build next states
        next_states = {
            'hedger': self._build_hedger_state(next_market_state, lstm_features),
            'market_maker': self._build_mm_state(next_market_state),
            'adversary': self._build_adversary_state(next_market_state)
        }
        
        rewards = {
            'hedger': hedger_reward,
            'market_maker': mm_reward,
            'adversary': adv_reward
        }
        
        # Check if episode is done
        if self.step_count >= self.config.get('max_steps_per_episode', 252):
            done = True
        
        return next_states, rewards, done, info
    
    def _get_lstm_features(self) -> np.ndarray:
        """Get LSTM predictions for current market state with NaN/Inf handling"""
        try:
            # Get recent price data
            if hasattr(self.market_env, 'price_history') and len(self.market_env.price_history) >= self.sequence_length:
                recent_prices = self.market_env.price_history[-self.sequence_length:]
            else:
                # Generate synthetic recent prices if not enough history
                recent_prices = [self.market_env.current_price * (1 + 0.001 * i) for i in range(self.sequence_length)]
            
            # Create DataFrame with recent data
            df = pd.DataFrame({
                'close': recent_prices,
                'high': [p * 1.001 for p in recent_prices],
                'low': [p * 0.999 for p in recent_prices],
                'open': recent_prices,
                'volume': [1000000] * len(recent_prices)
            })
            
            # Engineer features
            df_features = self.feature_engineer.create_all_features(df)
            feature_cols = self.feature_engineer.get_feature_names()
            
            if len(df_features) >= self.sequence_length:
                features = df_features[feature_cols].values[-self.sequence_length:]
            else:
                # Pad with zeros if not enough data
                features = np.zeros((self.sequence_length, len(feature_cols)))
            
            # Get LSTM predictions
            with torch.no_grad():
                x = torch.FloatTensor(features).unsqueeze(0)
                output = self.lstm_model(x)
                
                predictions = {}
                for h in self.lstm_model.forecast_horizons:
                    if h in output['predictions']:
                        mean = output['predictions'][h].item()
                        std = torch.sqrt(output['uncertainties'][h]).item() if h in output['uncertainties'] else 0.01
                        
                        # ===== CRITICAL FIX: Handle NaN/Inf values =====
                        if np.isnan(mean) or np.isinf(mean):
                            print(f"⚠️ LSTM prediction for horizon {h} is {mean}, replacing with 0")
                            mean = 0.0
                        if np.isnan(std) or np.isinf(std):
                            std = 0.01
                        
                        predictions[h] = (mean, std)
                    else:
                        predictions[h] = (0.0, 0.01)
            
            # Flatten predictions for state
            pred_features = []
            for h in self.lstm_model.forecast_horizons:
                mean, std = predictions.get(h, (0.0, 0.01))
                
                # Additional safety check
                if np.isnan(mean) or np.isinf(mean):
                    mean = 0.0
                if np.isnan(std) or np.isinf(std):
                    std = 0.01
                    
                pred_features.extend([mean / 100, std / 100])
            
            # Final array with all values finite
            pred_array = np.array(pred_features, dtype=np.float32)
            
            # One last check
            if not np.all(np.isfinite(pred_array)):
                print(f"⚠️ Non-finite values in LSTM features, replacing with zeros")
                pred_array = np.zeros_like(pred_array)
            
            return pred_array
            
        except Exception as e:
            print(f"⚠️ LSTM feature extraction failed: {e}")
            # Return zeros as fallback
            return np.zeros(len(self.lstm_model.forecast_horizons) * 2, dtype=np.float32)


    def _build_hedger_state(
        self,
        market_state: np.ndarray,
        lstm_features: np.ndarray
    ) -> np.ndarray:
        """Build state for hedger agent"""
        return np.concatenate([market_state, lstm_features])
    
    def _build_mm_state(self, market_state: np.ndarray) -> np.ndarray:
        """Build state for market maker"""
        # Extract relevant features for MM
        return np.array([
            market_state[0],  # price
            market_state[6],  # volatility
            self.market_env.mm_inventory / 10,
            market_state[9],  # VIX
            market_state[14],  # order imbalance
            len(self.market_env.hedger_trade_history) / 100 if hasattr(self.market_env, 'hedger_trade_history') else 0,
            market_state[5],  # time to expiry
            market_state[1],  # delta
            market_state[2],  # gamma
            market_state[3],  # vega
        ])
    
    def _build_adversary_state(self, market_state: np.ndarray) -> np.ndarray:
        """Build state for adversary"""
        # Add pattern features
        if hasattr(self.market_env, 'hedger_trade_history'):
            trades = self.market_env.hedger_trade_history[-20:] if len(self.market_env.hedger_trade_history) >= 20 else []
            if trades:
                pattern_features = [
                    np.mean(trades),
                    np.std(trades),
                    np.mean(np.abs(trades)),
                    len([t for t in trades if abs(t) > 0.5]) / 20,
                    np.corrcoef(trades[:-1], trades[1:])[0,1] if len(trades) > 2 else 0
                ]
            else:
                pattern_features = [0, 0, 0, 0, 0]
        else:
            pattern_features = [0, 0, 0, 0, 0]
        
        return np.concatenate([
            market_state[[0, 6, 9, 10, 11, 13, 14]],  # price, vol, VIX, volume, rate, adv_activity, imbalance
            pattern_features
        ])