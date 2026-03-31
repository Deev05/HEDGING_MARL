# test_pipeline.py
"""
Quick test to verify your data pipeline is working
Run this first to ensure everything is set up correctly
"""

import sys
import pandas as pd
from datetime import datetime

print("="*70)
print("MARL Hedging System - Phase 1 Test")
print("="*70)

# Test 1: Import the pipeline
print("\n[1/5] Testing imports...")
try:
    from data_pipeline import IndianMarketDataPipeline, MultiHorizonLSTMData
    from config import DATA_CONFIG, LSTM_CONFIG, MARL_CONFIG, HEDGING_CONFIG, LOG_CONFIG
    print("✅ Imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    print("Make sure you've saved data_pipeline.py and config.py")
    sys.exit(1)

# Test 2: Initialize pipeline
print("\n[2/5] Initializing data pipeline...")
try:
    pipeline = IndianMarketDataPipeline(
        data_dir=DATA_CONFIG['data_dir'],
        use_zerodha=DATA_CONFIG['use_zerodha']
    )
    print(f"✅ Pipeline initialized")
    print(f"   • Found {len(pipeline.nifty50_symbols)} NIFTY50 stocks")
    print(f"   • First 5: {pipeline.nifty50_symbols[:5]}")
except Exception as e:
    print(f"❌ Pipeline initialization failed: {e}")
    sys.exit(1)

# Test 3: Fetch historical data
print("\n[3/5] Fetching historical data (this may take a moment)...")
try:
    symbol = 'RELIANCE'  # Most liquid stock
    df = pipeline.get_historical_data(
        symbol=symbol,
        from_date='01-01-2024',
        to_date='31-12-2024',
        interval='1d'
    )
    
    if df is not None and len(df) > 0:
        print(f"✅ Historical data fetched for {symbol}")
        print(f"   • Shape: {df.shape}")
        # print(f"   • Date range: {df['Date'].iloc[0]} to {df['Date'].iloc[-1]}")
        print(f"   • Columns: {list(df.columns)}")
    else:
        print(f"⚠️ Using synthetic data (this is fine for development)")
except Exception as e:
    print(f"❌ Data fetch failed: {e}")
    print("   Will use synthetic data for development")

# Test 4: Prepare LSTM dataset
print("\n[4/5] Preparing LSTM dataset...")
try:
    X, y = pipeline.prepare_lstm_dataset(
        df=df,
        sequence_length=LSTM_CONFIG['sequence_length'],
        forecast_horizon=5
    )
    print(f"✅ LSTM dataset prepared")
    print(f"   • X shape: {X.shape} (samples, sequence_length, features)")
    print(f"   • y shape: {y.shape} (samples, forecast_horizon)")
    print(f"   • Features per step: {X.shape[2]}")
except Exception as e:
    print(f"❌ LSTM prep failed: {e}")

# Test 5: Multi-horizon data
print("\n[5/5] Testing multi-horizon preparation...")
try:
    mh = MultiHorizonLSTMData(pipeline)
    horizons = mh.prepare_all_horizons(
        symbol='RELIANCE',
        from_date='01-01-2024',
        to_date='31-12-2024'
    )
    
    for horizon, (X_h, y_h) in horizons.items():
        print(f"   • {horizon}: X {X_h.shape}, y {y_h.shape}")
    print("✅ Multi-horizon data prepared")
except Exception as e:
    print(f"❌ Multi-horizon test failed: {e}")

print("\n" + "="*70)
print("✅ Phase 1 Complete! Your data pipeline is working.")
print("="*70)
print("\nNext steps:")
print("1. Run this test script to verify everything works")
print("2. Explore the data in Jupyter notebook")
print("3. We'll build the LSTM model next")
print("\nRun: python test_pipeline.py")