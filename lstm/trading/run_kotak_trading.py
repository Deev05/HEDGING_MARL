# run_kotak_trading.py
"""
Main script to run trading with Kotak Neo
"""

import sys
import os
import torch
import numpy as np
from datetime import datetime
import argparse
import json
import time
import threading

# Add paths
sys.path.append('../')
sys.path.insert(0, '../lstm')
from marl_agents import HedgerAgent
from lstm_model import MultiHorizonLSTM
from lstm_features import FeatureEngineer
from kotak_neo_connector import KotakNeoConnector
from live_trading_engine_kotak import KotakTradingEngine

# ===== ADD DASHBOARD IMPORT =====
sys.path.append('.')  # Add current directory
from dashboard_kotak import update_dashboard, run_dashboard

def load_models():
    """Load trained MARL and LSTM models"""
    import torch
    from marl_agents import HedgerAgent
    from lstm_model import MultiHorizonLSTM
    from lstm_features import FeatureEngineer
    
    # ===== LOAD MARL MODEL =====
    print("Loading MARL model...")
    marl_checkpoint_path = '../models/marl/checkpoint_9999.pt'  # or find latest
    
    checkpoint = torch.load(marl_checkpoint_path, map_location='cpu')
    
    # Create MARL agent with correct dimensions
    marl_model = HedgerAgent(
        state_dim=21,  # From training logs
        lstm_feature_dim=6,
        action_dim=1,
        hidden_dim=256
    )
    
    # Load the nested state dicts correctly
    if 'agents' in checkpoint and 'hedger' in checkpoint['agents']:
        hedger_state = checkpoint['agents']['hedger']
        
        # Check if it's a dict with 'with_lstm' and 'without_lstm' keys
        if isinstance(hedger_state, dict) and 'with_lstm' in hedger_state:
            # Load the LSTM version
            marl_model.policy_with_lstm.load_state_dict(hedger_state['with_lstm'])
            print("✅ Loaded MARL with_lstm network")
            
            # Also load the without_lstm version if available
            if 'without_lstm' in hedger_state:
                marl_model.policy_without_lstm.load_state_dict(hedger_state['without_lstm'])
                print("✅ Loaded MARL without_lstm network")
        else:
            # If it's a direct state dict, load to both
            marl_model.policy_with_lstm.load_state_dict(hedger_state)
            marl_model.policy_without_lstm.load_state_dict(hedger_state)
            print("✅ Loaded MARL model (applied to both networks)")
    
    # Set to eval mode and use LSTM version for trading
    marl_model.policy_with_lstm.eval()
    marl_model.policy_without_lstm.eval()
    marl_model.using_lstm = True  # Use LSTM version for live trading
    
    # ===== LOAD LSTM MODEL =====
    print("Loading LSTM model...")
    lstm_checkpoint_path = '../models/lstm/best_model_20260318_102550.pt'  # or find latest
    
    lstm_checkpoint = torch.load(lstm_checkpoint_path, map_location='cpu')
    
    # Detect LSTM architecture
    lstm_state = lstm_checkpoint['model_state_dict']
    input_size = lstm_state['lstm.weight_ih_l0'].shape[1]
    hidden_size = lstm_state['lstm.weight_ih_l0'].shape[0] // 4
    
    # Get horizons
    horizons = []
    for key in lstm_state.keys():
        if 'output_heads.horizon_' in key:
            h = int(key.split('_')[2].split('.')[0])
            if h not in horizons:
                horizons.append(h)
    
    print(f"📊 LSTM: input={input_size}, hidden={hidden_size}, horizons={horizons}")
    
    lstm_model = MultiHorizonLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=2,
        num_heads=4,
        forecast_horizons=horizons,
        dropout=0.1
    )
    lstm_model.load_state_dict(lstm_state)
    lstm_model.eval()
    
    # ===== FEATURE ENGINEER =====
    feature_engineer = FeatureEngineer()
    
    print("✅ All models loaded successfully")
    
    return marl_model, lstm_model, feature_engineer

def main():
    parser = argparse.ArgumentParser(description='Run MARL trading with Kotak Neo')
    parser.add_argument('--paper', action='store_true', default=True,
                       help='Run in paper trading mode (default)')
    parser.add_argument('--live', action='store_true',
                       help='Run in live trading mode (use with caution!)')
    parser.add_argument('--uat', action='store_true',
                       help='Use UAT environment for testing')
    parser.add_argument('--symbols', nargs='+', 
                       default=['RELIANCE', 'TCS', 'HDFC', 'INFY', 'NIFTY'],
                       help='Symbols to trade')
    parser.add_argument('--interval', type=int, default=15,
                       help='Decision interval in seconds')
    parser.add_argument('--dashboard-port', type=int, default=5001,  # Changed from 5000 to 5001
                   help='Dashboard port')
    
    args = parser.parse_args()
    
    # Determine mode
    if args.live:
        mode = "LIVE"
        paper_trading = False
        environment = 'prod'
    elif args.uat:
        mode = "UAT TESTING"
        paper_trading = True
        environment = 'uat'
    else:
        mode = "PAPER"
        paper_trading = True
        environment = 'uat'
    
    print("\n" + "="*70)
    print(f"Kotak Neo Trading - {mode} MODE")
    print("="*70)
    
    # Step 1: Load models
    marl_model, lstm_model, feature_engineer = load_models()
    
    # Step 2: Load Kotak credentials
    print("\n🔑 Loading Kotak Neo credentials...")
    creds_file = './config/kotak_credentials.json'
    
    if not os.path.exists(creds_file):
        print(f"❌ Credentials file not found: {creds_file}")
        print("Please run setup_kotak_neo.py first")
        return
    
    with open(creds_file, 'r') as f:
        creds = json.load(f)
    
    # Step 3: Initialize connector
    print(f"\n🔌 Initializing Kotak Neo connector ({environment})...")
    connector = KotakNeoConnector(
        consumer_key=creds['consumer_key'],
        consumer_secret=creds['consumer_secret'],
        mobile_number=creds['mobile_number'],
        mpin=creds['mpin'],
        totp_secret=creds.get('totp_secret'),
        ucc=creds['ucc'],
        environment=environment
    )
    
    # Login if live or UAT
    login_success = False  
    if not paper_trading or args.uat:
        login_success = connector.login()
        if not login_success:
            print("❌ Login failed. Switching to paper trading.")
            paper_trading = True
    else:
        print("   Paper trading mode - no login required")
        login_success = True
    
    # ===== START DASHBOARD IN SEPARATE THREAD =====
    print(f"\n📊 Starting dashboard on port {args.dashboard_port}...")
    dashboard_thread = threading.Thread(
        target=run_dashboard,
        args=(args.dashboard_port,),
        daemon=True
    )
    dashboard_thread.start()
    
    # Step 4: Initialize trading engine
    print("\n⚙️ Initializing trading engine...")
    engine = KotakTradingEngine(
        marl_model=marl_model,
        lstm_model=lstm_model,
        feature_engineer=feature_engineer,
        connector=connector,
        symbols=args.symbols,
        decision_interval=args.interval,
        paper_trading=paper_trading,
        dashboard_update_callback=update_dashboard  # Pass the callback
    )
    
    # Initial dashboard update
    update_dashboard({
        'positions': {},
        'cash': 1000000,
        'pnl': 0,
        'trades': [],
        'mode': mode,
        'environment': environment,
        'connection_status': 'connected' if login_success else 'disconnected'
    })
    
    # Step 5: Start trading
    try:
        engine.start()
        
        # Keep running
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        print("\n\n🛑 Received shutdown signal")
        engine.stop()
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        engine.stop()

if __name__ == "__main__":
    main()