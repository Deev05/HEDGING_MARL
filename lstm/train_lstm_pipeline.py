# train_lstm_pipeline.py
"""
Complete pipeline for training LSTM on Indian market data
"""

import numpy as np
import pandas as pd
import sys
sys.path.insert(0, "../")
from data_pipeline import IndianMarketDataPipeline
from lstm_features import FeatureEngineer, create_lstm_sequences
from lstm_model import MultiHorizonLSTM
from lstm_trainer import LSTMTrainer
from config import LSTM_CONFIG, DATA_CONFIG
import torch
from sklearn.preprocessing import StandardScaler
import joblib
import os

class LSTMPipeline:
    """
    End-to-end pipeline for LSTM training and prediction
    """
    
    def __init__(self):
        self.data_pipeline = IndianMarketDataPipeline(use_zerodha=False)
        self.feature_engineer = FeatureEngineer()
        self.scaler = StandardScaler()
        
        # Get forecast horizons from config
        self.forecast_horizons = [
            # h['forecast'] for h in LSTM_CONFIG['horizons'].values() 
            # if h['enabled']
            1,5,390
        ]
        
        # Model will be initialized after we know feature size
        self.model = None
        self.trainer = None
        
    def prepare_training_data(
        self,
        symbols: list,
        from_date: str,
        to_date: str,
        interval: str = '1d'
    ) -> tuple:
        """
        Prepare training data for multiple symbols
        
        Returns:
            X: Features array
            y_dict: Dictionary of targets for each horizon
        """
        all_X = []
        all_y_dict = {h: [] for h in self.forecast_horizons}
        
        for symbol in symbols:
            print(f"\nProcessing {symbol}...")
            
            # Get data
            df = self.data_pipeline.get_historical_data(
                symbol=symbol,
                from_date=from_date,
                to_date=to_date,
                interval=interval
            )
            
            # Engineer features
            df_features = self.feature_engineer.create_all_features(df)
            
            # Drop NaN values
            df_features = df_features.dropna()
            
            if len(df_features) < 100:
                print(f"  Insufficient data for {symbol}, skipping")
                continue
            
            # Select feature columns
            feature_cols = self.feature_engineer.get_feature_names()
            feature_data = df_features[feature_cols].values
            # Create sequences
            X, y_dict = create_lstm_sequences(
                data=feature_data,
                sequence_length=LSTM_CONFIG['sequence_length'],
                forecast_horizons=self.forecast_horizons,
                target_col_idx=feature_cols.index('close')  # Assumes 'close' is in features
            )
            
            all_X.append(X)
            for h in self.forecast_horizons:
                all_y_dict[h].append(y_dict[h])
        
        # Combine all symbols
        X_combined = np.vstack(all_X)
        y_combined = {h: np.concatenate(all_y_dict[h]) for h in self.forecast_horizons}
        
        print(f"\nCombined dataset shape: {X_combined.shape}")
        
        return X_combined, y_combined
    
    def train(self):
        """Train the LSTM model"""
        
        print("="*70)
        print("LSTM Training Pipeline")
        print("="*70)
        
        # Step 1: Prepare training data
        print("\n📊 Step 1: Preparing training data...")
        X, y_dict = self.prepare_training_data(
            symbols=self.data_pipeline.nifty50_symbols,  # Start with 10 stocks
            from_date=DATA_CONFIG['train_start_date'],
            to_date=DATA_CONFIG['train_end_date'],
            interval='1d'  # Start with daily data
        )
        
        # Step 2: Scale features
        print("\n📏 Step 2: Scaling features...")
        original_shape = X.shape
        X_reshaped = X.reshape(-1, X.shape[-1])
        X_scaled = self.scaler.fit_transform(X_reshaped)
        X = X_scaled.reshape(original_shape)
        
        # Save scaler
        os.makedirs('./models/lstm', exist_ok=True)
        joblib.dump(self.scaler, './models/lstm/feature_scaler.pkl')
        
        # Step 3: Split into train/val
        print("\n✂️ Step 3: Splitting data...")
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train = {h: y_dict[h][:split_idx] for h in self.forecast_horizons}
        y_val = {h: y_dict[h][split_idx:] for h in self.forecast_horizons}
        
        # Step 4: Initialize model
        print("\n🧠 Step 4: Initializing model...")
        feature_size = X.shape[-1]
        self.model = MultiHorizonLSTM(
            input_size=feature_size,
            hidden_size=LSTM_CONFIG['hidden_size'],
            num_layers=LSTM_CONFIG['lstm_layers'],
            num_heads=LSTM_CONFIG['attention_heads'],
            forecast_horizons=self.forecast_horizons,
            dropout=LSTM_CONFIG['dropout']
        )
        
        # Step 5: Train
        print("\n🎯 Step 5: Training model...")
        self.trainer = LSTMTrainer(
            model=self.model,
            learning_rate=LSTM_CONFIG['learning_rate'],
            model_dir='./models/lstm'
        )
        
        self.trainer.train(
            train_data=(X_train, y_train),
            val_data=(X_val, y_val),
            forecast_horizons=self.forecast_horizons,
            batch_size=LSTM_CONFIG['batch_size'],
            epochs=LSTM_CONFIG['epochs']
        )
        
        print("\n✅ Training complete!")
        
    def predict(
        self,
        symbol: str,
        features: np.ndarray
    ) -> Dict[int, Tuple[float, float]]:
        """
        Make prediction for a single instrument
        
        Returns:
            Dictionary horizon -> (predicted_price, uncertainty)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        # Scale features
        features_reshaped = features.reshape(-1, features.shape[-1])
        features_scaled = self.scaler.transform(features_reshaped)
        features = features_scaled.reshape(features.shape)
        
        # Add batch dimension
        x = torch.FloatTensor(features).unsqueeze(0)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            output = self.model(x)
        
        # Format results
        results = {}
        for h in self.forecast_horizons:
            mean = output['predictions'][h].item()
            uncertainty = output['uncertainties'][h].item()
            results[h] = (mean, np.sqrt(uncertainty))  # Return std dev
        
        return results


# Example usage
if __name__ == "__main__":
    # Initialize pipeline
    pipeline = LSTMPipeline()
    
    # Train model
    pipeline.train()
    
    # Test prediction
    print("\n🔮 Testing prediction on sample data...")
    sample_symbol = 'RELIANCE'
    sample_df = pipeline.data_pipeline.get_historical_data(
        symbol=sample_symbol,
        from_date='01-01-2024',
        to_date='31-01-2024',
        interval='1d'
    )
    
    # Engineer features
    sample_features = pipeline.feature_engineer.create_all_features(sample_df)
    feature_cols = pipeline.feature_engineer.get_feature_names()
    feature_data = sample_features[feature_cols].values[-30:]  # Last 30 days
    
    # Predict
    predictions = pipeline.predict(sample_symbol, feature_data)
    
    print(f"\nPredictions for {sample_symbol}:")
    current_price = sample_df['close'].iloc[-1]
    print(f"Current Price: {current_price}")
    
    for horizon, (pred, std) in predictions.items():
        print(f"Horizon {horizon}: {pred:.2f} ± {std:.2f}")