# train_marl.py
"""
Main script to train the MARL hedging system
"""
import sys
sys.path.insert(0, "../")
import torch
import numpy as np
from three_agent_market import ThreeAgentMarketEnv
from lstm_model import MultiHorizonLSTM
from lstm_features import FeatureEngineer
from marl_environment import MARLEnvironment
from mappo_trainer import MAPPOTrainer
from config import MARL_CONFIG, LSTM_CONFIG, DATA_CONFIG
import os
import joblib
import glob
import re

def find_latest_checkpoint(directory, pattern="best_model_*.pt"):
    """Find the latest checkpoint file"""
    files = glob.glob(os.path.join(directory, pattern))
    if not files:
        return None
    return sorted(files)[-1]

def detect_model_architecture(checkpoint_path):
    """
    Detect the model architecture from checkpoint
    Returns: (input_size, forecast_horizons)
    """
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['model_state_dict']
    
    # Detect input size from LSTM weight shape
    # LSTM weights shape: (4*hidden_size, input_size)
    lstm_weight = state_dict['lstm.weight_ih_l0']
    hidden_size = lstm_weight.shape[0] // 4  # LSTM has 4 gates
    input_size = lstm_weight.shape[1]
    
    # Detect forecast horizons from output heads
    horizons = []
    pattern = r'output_heads\.horizon_(\d+)\.'
    for key in state_dict.keys():
        match = re.search(pattern, key)
        if match:
            h = int(match.group(1))
            if h not in horizons:
                horizons.append(h)
    
    horizons.sort()
    print(f"📊 Detected model architecture:")
    print(f"   • Input size: {input_size}")
    print(f"   • Hidden size: {hidden_size}")
    print(f"   • Forecast horizons: {horizons}")
    
    return input_size, horizons

def main():
    print("\n" + "="*70)
    print("Phase 3: MARL Hedging System Training")
    print("="*70)
    
    # Step 1: Load trained LSTM model
    print("\n📥 Step 1: Loading trained LSTM model...")
    
    # Find latest LSTM checkpoint
    lstm_dir = './models/lstm'
    latest_lstm = find_latest_checkpoint(lstm_dir)
    
    if latest_lstm:
        print(f"Found checkpoint: {latest_lstm}")
        
        # Detect architecture from checkpoint
        input_size, forecast_horizons = detect_model_architecture(latest_lstm)
        
        # Create model with correct architecture
        lstm_model = MultiHorizonLSTM(
            input_size=input_size,
            hidden_size=LSTM_CONFIG.get('hidden_size', 256),
            num_layers=LSTM_CONFIG.get('lstm_layers', 2),
            num_heads=LSTM_CONFIG.get('attention_heads', 4),
            forecast_horizons=forecast_horizons,
            dropout=LSTM_CONFIG.get('dropout', 0.1)
        )
        
        # Load state dict
        checkpoint = torch.load(latest_lstm, map_location='cpu')
        lstm_model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ LSTM model loaded from {os.path.basename(latest_lstm)}")
    else:
        print("⚠️ No trained LSTM found. Using untrained model.")
        # Use default configuration
        lstm_model = MultiHorizonLSTM(
            input_size=LSTM_CONFIG.get('input_size', 50),
            hidden_size=LSTM_CONFIG.get('hidden_size', 256),
            num_layers=LSTM_CONFIG.get('lstm_layers', 2),
            num_heads=LSTM_CONFIG.get('attention_heads', 4),
            forecast_horizons=[1, 5, 390],
            dropout=LSTM_CONFIG.get('dropout', 0.1)
        )
    
    lstm_model.eval()
    
    # Load feature scaler if exists
    scaler_path = './models/lstm/feature_scaler.pkl'
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
        print("✅ Feature scaler loaded")
    else:
        scaler = None
        print("⚠️ No feature scaler found")
    
    feature_engineer = FeatureEngineer()
    
    # Step 2: Create market environment
    print("\n🏗️ Step 2: Creating market environment...")
    market_env = ThreeAgentMarketEnv(
        config={
            'initial_price': 100.0,
            'volatility': 0.2,
            'time_to_maturity': 30/365,
            'max_steps': 252
        }
    )
    
    # Step 3: Create MARL environment
    print("\n🤝 Step 3: Creating MARL environment...")
    marl_env = MARLEnvironment(
        market_env=market_env,
        lstm_model=lstm_model,
        feature_engineer=feature_engineer,
        config=MARL_CONFIG
    )
    
    # Step 4: Initialize MAPPO trainer
    print("\n🧠 Step 4: Initializing MAPPO trainer...")
    trainer = MAPPOTrainer(
        env=marl_env,
        config=MARL_CONFIG,
        use_wandb=False  # Set to True if you want Weights & Biases logging
    )
    
    # Step 5: Train!
    print("\n🎯 Step 5: Starting training...")
    print(f"Training config:")
    print(f"  • Episodes: {MARL_CONFIG.get('num_episodes', 10000)}")
    print(f"  • Decision interval: {MARL_CONFIG.get('decision_interval', 15)} seconds")
    print(f"  • Hidden dim: {MARL_CONFIG.get('hidden_dim', 256)}")
    print(f"  • Using {'centralized' if MARL_CONFIG.get('use_centralized_critic', True) else 'decentralized'} critic")
    
    # LSTM info
    print(f"\n📊 LSTM Model Info:")
    print(f"  • Input size: {lstm_model.input_size}")
    print(f"  • Forecast horizons: {lstm_model.forecast_horizons}")
    
    trainer.train(
        num_episodes=MARL_CONFIG.get('num_episodes', 10000),
        update_frequency=MARL_CONFIG.get('update_frequency', 10),
        save_frequency=MARL_CONFIG.get('save_frequency', 100)
    )
    
    print("\n✅ Phase 3 complete!")

if __name__ == "__main__":
    main()