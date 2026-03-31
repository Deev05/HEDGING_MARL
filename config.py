# config.py
"""
Configuration for your MARL Hedging System
"""

# Data Pipeline Configuration
DATA_CONFIG = {
    'data_dir': './market_data',
    'use_zerodha': False,  # Set to True when ready for live trading
    
    # Zerodha credentials (when ready) [citation:6]
    'zerodha_api_key': 'your_api_key',
    'zerodha_api_secret': 'your_secret',
    'zerodha_user_id': 'your_user_id',
    
    # NIFTY50 stocks (will be auto-populated, but you can override)
    'custom_stocks': [],  # Add specific stocks if needed
    
    # Date ranges for training/validation
    'train_start_date': '01-01-2023',
    'train_end_date': '31-12-2023',
    'val_start_date': '01-01-2024',
    'val_end_date': '31-03-2024',
}

# LSTM Model Configuration
LSTM_CONFIG = {
    # Multi-horizon prediction [citation:3]
    'horizons': {
        '15s': {'enabled': False, 'interval': '1m', 'forecast': 1},  # Disabled until we have tick data
        '1min': {'enabled': True, 'interval': '1m', 'forecast': 1},
        '5min': {'enabled': True, 'interval': '5m', 'forecast': 1},
        '1day': {'enabled': True, 'interval': '1d', 'forecast': 1},
    },
    
    # Model architecture (based on HAL-Net/TFT [citation:3][citation:8])
    'sequence_length': 30,  # Past 30 steps
    'hidden_size': 128,
    'lstm_layers': 2,
    'attention_heads': 4,
    'dropout': 0.1,
    
    # Training
    'batch_size': 64,
    'learning_rate': 0.001,
    'epochs': 100,
}

# MARL Configuration (based on TorchRL PPO [citation:4][citation:10])
MARL_CONFIG = {
    'n_agents': 3,  # Hedger, Market Maker, Adversary
    
    # PPO parameters
    'frames_per_batch': 6000,
    'num_epochs': 30,
    'minibatch_size': 400,
    'max_grad_norm': 1.0,
    'clip_epsilon': 0.2,
    'gamma': 0.99,
    'lmbda': 0.9,
    'gae_lambda': 0.95,
    'entropy_coef': 0.01,  # Lower = less exploration, more exploitation 
    # Learning rate (try increasing for faster profit-seeking)
    'learning_rate': 5e-4,  # Slightly higher than default
    
    # Training duration
    'num_episodes': 20000,  # More episodes to learn profit strategies
    
    # Network architecture
    'hidden_dim': 256,
    'num_layers': 2,
    
    # MAPPO or IPPO [citation:4]
    'use_centralized_critic': True,  # MAPPO if True, IPPO if False
    'share_parameters': True,  # Share parameters across agents
    
    # Decision frequency (seconds)
    'decision_interval': 15,
}

# Hedging Strategy Configuration
HEDGING_CONFIG = {
    # Available instruments
    'instruments': {
        'stocks': True,
        'atm_options': True,
        'otm_options': True,
        'itm_options': True,
        'expiries': [7, 30, 60],  # Days
        'index_options': True,
    },
    
    # Reward weights [w1, w2, w3, w4 from our formula]
    'reward_weights': {
        'profit_weight': 1.0,      # w1
        'risk_reduction_weight': 2.0,  # w2  
        'cost_weight': 1.5,         # w3
        'stealth_weight': 1.0,       # w4
    },
    
    # Risk limits
    'max_delta': 100,  # Maximum allowed delta exposure
    'max_gamma': 10,   # Maximum allowed gamma
    'max_position': 500,  # Maximum shares/contracts
    
    # Transaction costs
    'brokerage': 0.0001,  # 0.01%
    'impact_cost': 0.001,  # Estimated market impact per unit
}

# Logging and Checkpoints
LOG_CONFIG = {
    'log_dir': './logs',
    'model_dir': './models',
    'tensorboard_dir': './runs',
    'save_frequency': 10,  # Save model every N episodes
    'log_level': 'INFO',
}