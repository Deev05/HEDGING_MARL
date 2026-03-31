# lstm_trainer.py
"""
Training module for multi-horizon LSTM
Handles data loading, training, validation, and checkpointing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import os
import json
from tqdm import tqdm
import matplotlib.pyplot as plt

class LSTMDataset(Dataset):
    """Custom Dataset for multi-horizon LSTM data"""
    
    def __init__(self, X, y_dict, horizons):
        self.X = X
        self.y_dict = y_dict
        self.horizons = horizons
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        
        # Create target dict for this sample
        y = {}
        for h in self.horizons:
            val = self.y_dict[h][idx]
            # Ensure scalar value
            if isinstance(val, (np.ndarray, list)):
                val = val[0] if len(val) > 0 else 0.0
            y[h] = torch.FloatTensor([float(val)])
        
        return x, y

class LSTMTrainer:
    """
    Handles training of multi-horizon LSTM models
    """
    
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 0.001,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        model_dir: str = './models/lstm'
    ):
        self.model = model.to(device)
        self.device = device
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        
        # Optimizer and scheduler
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }
        
    def train_epoch(
        self,
        train_loader: DataLoader,
        forecast_horizons: List[int]
    ) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_x, batch_y_dict in tqdm(train_loader, desc="Training"):
            # Move data to device
            batch_x = batch_x.to(self.device)
            
            # Move targets to device
            targets = {}
            for h in forecast_horizons:
                targets[h] = batch_y_dict[h].to(self.device)
            
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(batch_x)
            
            # Calculate loss (use predictions only, ignore uncertainties for now)
            loss = 0
            for h in forecast_horizons:
                pred = output['predictions'][h]
                loss += self.criterion(pred, targets[h])
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0
    
    def validate(
    self,
    val_loader: DataLoader,
    forecast_horizons: List[int]
) -> Tuple[float, Dict[int, Dict[str, float]]]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        horizon_errors = {h: {'mae': [], 'rmse': []} for h in forecast_horizons}
        
        with torch.no_grad():
            for batch_x, batch_y_dict in tqdm(val_loader, desc="Validating"):
                batch_x = batch_x.to(self.device)
                
                # Move targets to device
                targets = {}
                for h in forecast_horizons:
                    targets[h] = batch_y_dict[h].to(self.device)
                
                # Forward pass
                output = self.model(batch_x)
                
                # Calculate loss
                loss = 0
                for h in forecast_horizons:
                    pred = output['predictions'][h]
                    loss += self.criterion(pred, targets[h])
                
                total_loss += loss.item()
                num_batches += 1
                
                # Calculate errors per horizon
                for h in forecast_horizons:
                    pred = output['predictions'][h].cpu().numpy()
                    true = targets[h].cpu().numpy()
                    mae = np.mean(np.abs(pred - true))
                    rmse = np.sqrt(np.mean((pred - true)**2))
                    horizon_errors[h]['mae'].append(mae)
                    horizon_errors[h]['rmse'].append(rmse)
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        
        # Average errors across batches
        avg_errors = {}
        for h in forecast_horizons:
            avg_errors[h] = {
                'mae': float(np.mean(horizon_errors[h]['mae'])),
                'rmse': float(np.mean(horizon_errors[h]['rmse']))
            }
        
        return avg_loss, avg_errors
    
    def train(
        self,
        train_data: Tuple[np.ndarray, Dict[int, np.ndarray]],
        val_data: Tuple[np.ndarray, Dict[int, np.ndarray]],
        forecast_horizons: List[int],
        batch_size: int = 64,
        epochs: int = 100,
        early_stopping_patience: int = 20
    ):
        """Main training loop"""
        # Prepare data loaders
        train_loader = self._create_dataloader(train_data, forecast_horizons, batch_size)
        val_loader = self._create_dataloader(val_data, forecast_horizons, batch_size)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss = self.train_epoch(train_loader, forecast_horizons)
            self.history['train_loss'].append(train_loss)
            
            # Validate
            val_loss, horizon_errors = self.validate(val_loader, forecast_horizons)
            self.history['val_loss'].append(val_loss)
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            print(f"  Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            print(f"  Horizon Errors: {horizon_errors}")
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self.save_checkpoint(epoch, val_loss)
                print(f"  ✓ New best model saved!")
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    print(f"  Early stopping triggered after {epoch+1} epochs")
                    break
        
        print("\n✅ Training complete!")
        self.plot_training_history()
    
    def _create_dataloader(
        self,
        data: Tuple[np.ndarray, Dict[int, np.ndarray]],
        forecast_horizons: List[int],
        batch_size: int
    ) -> DataLoader:
        """Create DataLoader from numpy arrays"""
        X, y_dict = data
        
        # Debug info
        print(f"  Creating dataloader with X shape: {X.shape}")
        
        # Ensure X is float32 and convert any object types
        if X.dtype == 'object' or not np.issubdtype(X.dtype, np.number):
            print(f"  Converting X from {X.dtype} to float32")
            try:
                X = X.astype(np.float32)
            except ValueError as e:
                print(f"  Error converting X: {e}")
                # Try to identify problematic values
                for i in range(min(5, X.shape[1])):
                    try:
                        float(X[0, i, 0])
                    except:
                        print(f"  Problem at column {i}: {X[0, i, 0]}")
                raise
        
        # Ensure X is float32
        X = X.astype(np.float32)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X)
        
        # Create dataset with custom class that returns dictionary
        dataset = LSTMDataset(X_tensor, y_dict, forecast_horizons)
        
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    def save_checkpoint(self, epoch: int, val_loss: float):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'history': self.history
        }
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        path = os.path.join(self.model_dir, f'best_model_{timestamp}.pt')
        torch.save(checkpoint, path)
        
        # Save config
        config_path = os.path.join(self.model_dir, 'model_config.json')
        with open(config_path, 'w') as f:
            json.dump({
                'forecast_horizons': self.model.forecast_horizons if hasattr(self.model, 'forecast_horizons') else [],
                'hidden_size': self.model.hidden_size if hasattr(self.model, 'hidden_size') else 128,
                'num_layers': self.model.num_layers if hasattr(self.model, 'num_layers') else 2,
                'num_heads': self.model.num_heads if hasattr(self.model, 'num_heads') else 4
            }, f)
        
        print(f"  Checkpoint saved to {path}")
    
    def plot_training_history(self):
        """Plot training curves"""
        if not self.history['train_loss']:
            print("No training history to plot")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss curves
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Loss Curves')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Learning rate
        axes[0, 1].plot(self.history['learning_rates'])
        axes[0, 1].set_title('Learning Rate')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('LR')
        axes[0, 1].grid(True)
        
        # Loss difference
        train_val_diff = np.array(self.history['train_loss']) - np.array(self.history['val_loss'])
        axes[1, 0].plot(train_val_diff)
        axes[1, 0].set_title('Train-Val Loss Difference')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Difference')
        axes[1, 0].axhline(y=0, color='r', linestyle='--')
        axes[1, 0].grid(True)
        
        # Final loss distribution
        if len(self.history['val_loss']) >= 10:
            axes[1, 1].hist(self.history['val_loss'][-10:], bins=10)
            axes[1, 1].set_title('Recent Validation Loss Distribution')
            axes[1, 1].set_xlabel('Loss')
            axes[1, 1].set_ylabel('Frequency')
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.model_dir, 'training_history.png'))
        plt.show()
    
    def load_best_model(self):
        """Load the best saved model"""
        model_files = [f for f in os.listdir(self.model_dir) if f.startswith('best_model_')]
        if not model_files:
            print("No saved models found")
            return
        
        latest_model = sorted(model_files)[-1]
        path = os.path.join(self.model_dir, latest_model)
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded model from epoch {checkpoint['epoch']} with val_loss {checkpoint['val_loss']:.6f}")
        return checkpoint