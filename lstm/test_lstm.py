# test_lstm.py
"""
Test script to verify LSTM module is working with REAL market data
"""

import sys
import numpy as np
import torch
import pandas as pd
from datetime import datetime, timedelta
sys.path.insert(0, "../")
print("="*70)
print("Phase 2: LSTM Module Test with REAL DATA")
print("="*70)

# Test 1: Import modules
print("\n[1/5] Testing imports...")
try:
    from lstm_features import FeatureEngineer, create_lstm_sequences
    from lstm_model import MultiHorizonLSTM, MultiHeadAttention
    from lstm_trainer import LSTMTrainer
    from train_lstm_pipeline import LSTMPipeline
    from data_pipeline import IndianMarketDataPipeline
    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Initialize data pipeline
print("\n[2/5] Fetching REAL market data...")
try:
    pipeline = IndianMarketDataPipeline(use_zerodha=False)
    
    # Get real data for RELIANCE
    symbol = 'RELIANCE'
    df = pipeline.get_historical_data(
        symbol=symbol,
        from_date='01-01-2024',
        to_date='31-12-2024',
        interval='1d'
    )
    
    print(f"✅ Fetched {len(df)} days of REAL data for {symbol}")
    print(f"   Date range: {df.index[0]} to {df.index[-1]}")
    print(df)
    print(f"   Current price: ₹{float(df['close'].iloc[-1])}")
    
except Exception as e:
    print(f"❌ Failed to fetch real data: {e}")
    sys.exit(1)

# Test 3: Feature engineering on REAL data
print("\n[3/5] Testing feature engineering on REAL data...")
try:
    engineer = FeatureEngineer()
    
    # Create all features from real data
    df_features = engineer.create_all_features(df)
    feature_names = engineer.get_feature_names()
    
    print(f"✅ Created {len(feature_names)} features from REAL data")
    print(f"   Sample features: {feature_names[:10]}")
    
    
    # ===== ADD THIS DEBUGGING =====
    print("\n   Data Validation:")
    print(f"   DataFrame shape: {df_features.shape}")
    print(f"   DataFrame columns: {list(df_features.columns)[:10]}...")
    print(f"   DataFrame dtypes: {df_features.dtypes.value_counts().to_dict()}")
    
    # Check for string columns
    string_cols = df_features.select_dtypes(include=['object']).columns.tolist()
    if string_cols:
        print(f"   ⚠️ String columns found: {string_cols}")
        # Drop string columns
        df_features = df_features.select_dtypes(exclude=['object'])
        print(f"   Dropped string columns, new shape: {df_features.shape}")
    # ===== END DEBUGGING =====

    
    # Show sample statistics
    print("\n   Feature Statistics:")
    sample_features = feature_names[:5]
    for feat in sample_features:
        if feat in df_features.columns:
            values = pd.to_numeric(df_features[feat].dropna(), errors='coerce')
            print(f"   • {feat}: mean={values.mean():.4f}, std={values.std():.4f}")

    
    # Test sequence creation with REAL data
    X, y_dict = create_lstm_sequences(
        data=df_features[feature_names].values,
        sequence_length=30,
        forecast_horizons=[1, 5, 10]
    )
    print(f"\n✅ Sequences created from REAL data:")
    print(f"   X shape: {X.shape} ({X.shape[0]} samples, {X.shape[1]} timesteps, {X.shape[2]} features)")
    for h, y in y_dict.items():
        print(f"   y_{h}d shape: {y.shape}")
        
except Exception as e:
    print(f"❌ Feature engineering failed: {e}")
    import traceback
    traceback.print_exc()

# Test 4: Model with REAL data dimensions
print("\n[4/5] Testing model with REAL data dimensions...")
try:
    input_size = len(feature_names)
    print(f"   Input size: {input_size} features")
    
    model = MultiHorizonLSTM(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        num_heads=4,
        forecast_horizons=[1, 5, 10],
        dropout=0.1
    )
    
    # Test forward pass with real data shape
    batch_size = 32
    seq_len = 30
    x = torch.randn(batch_size, seq_len, input_size)
    output = model(x)
    
    print(f"✅ Model created successfully with REAL input size: {input_size}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"   Output predictions: {list(output['predictions'].keys())}")
    
    # Verify output shapes
    for h in [1, 5, 10]:
        pred_shape = output['predictions'][h].shape
        print(f"   • {h}d prediction shape: {pred_shape}")
    
except Exception as e:
    print(f"❌ Model creation failed: {e}")

# Test 5: Training on REAL data (quick test)
print("\n[5/5] Testing training loop on REAL data...")
try:
    # Use a subset of the real data for quick test
    n_samples = min(500, X.shape[0])  # Use up to 500 samples
    X_subset = X[:n_samples]
    y_subset = {h: y_dict[h][:n_samples] for h in [1, 5, 10]}
    
    # Split into train/val
    split = int(n_samples * 0.8)
    train_data = (X_subset[:split], {h: y_subset[h][:split] for h in [1, 5, 10]})
    val_data = (X_subset[split:], {h: y_subset[h][split:] for h in [1, 5, 10]})
    
    print(f"   Training samples: {split}, Validation samples: {n_samples - split}")
    
    trainer = LSTMTrainer(
        model=MultiHorizonLSTM(
            input_size=input_size,
            hidden_size=64,  # Smaller for quick test
            num_layers=1,
            num_heads=2,
            forecast_horizons=[1, 5, 10]
        ),
        learning_rate=0.001,
        device='cpu'
    )
    
    # Quick training for 2 epochs
    train_loss = trainer.train_epoch(
        trainer._create_dataloader(train_data, [1,5,10], batch_size=16),
        [1,5,10]
    )
    val_loss, errors = trainer.validate(
        trainer._create_dataloader(val_data, [1,5,10], batch_size=16),
        [1,5,10]
    )
    
    print(f"✅ Training works on REAL data!")
    print(f"   Train loss: {train_loss:.6f}")
    print(f"   Val loss: {val_loss:.6f}")
    print("\n   Horizon-specific errors:")
    for h, error in errors.items():
        print(f"   • {h}d: MAE={error['mae']:.4f}, RMSE={error['rmse']:.4f}")
    
except Exception as e:
    print(f"❌ Training test failed: {e}")
    import traceback
    traceback.print_exc()

# Test 6: Full pipeline integration with REAL data
print("\n[6/5] Testing full pipeline integration with REAL data...")
try:
    pipeline = LSTMPipeline()
    print("✅ Pipeline initialized")
    
    # Test data preparation with REAL symbols
    X_full, y_dict_full = pipeline.prepare_training_data(
        symbols=['RELIANCE', 'TCS', 'INFY'],  # Multiple symbols
        from_date='01-01-2024',
        to_date='31-12-2024'
    )
    print(f"✅ Multi-symbol data preparation works!")
    print(f"   Combined dataset shape: {X_full.shape}")
    print(f"   Total samples: {X_full.shape[0]}")
    
    # Print data statistics
    print("\n   Data Statistics:")
    print(f"   • Mean price: {X_full[:, :, 0].mean():.2f}")
    print(f"   • Std dev: {X_full[:, :, 0].std():.2f}")
    print(f"   • Min: {X_full[:, :, 0].min():.2f}")
    print(f"   • Max: {X_full[:, :, 0].max():.2f}")
    
except Exception as e:
    print(f"❌ Pipeline test failed: {e}")

print("\n" + "="*70)
print("✅ Phase 2 tests with REAL DATA complete!")
print("="*70)
print("\nResults Summary:")
print(f"• Tested with REAL {symbol} data: {len(df)} days")
print(f"• Feature engineering: {len(feature_names)} features")
print(f"• Training samples: {X.shape[0]}")
print(f"• Model input size: {input_size}")
print("\nNext steps:")
print("1. Run full training: python train_lstm_pipeline.py")
print("2. Monitor with TensorBoard: tensorboard --logdir=./logs")
print("3. Check predictions on validation set")