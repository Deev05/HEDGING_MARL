# lstm_model.py
"""
Multi-Horizon LSTM with Attention for Price Prediction
Based on HAL-Net and Transformer architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional

class MultiHeadAttention(nn.Module):
    """
    Multi-head attention mechanism for LSTM outputs
    Helps model focus on important time steps
    """
    
    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert hidden_size % num_heads == 0
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Linear layers for Q, K, V
        self.q_linear = nn.Linear(hidden_size, hidden_size)
        self.k_linear = nn.Linear(hidden_size, hidden_size)
        self.v_linear = nn.Linear(hidden_size, hidden_size)
        
        # Output projection
        self.out_linear = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = torch.sqrt(torch.FloatTensor([self.head_dim]))
        
    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask=None):
        """
        Args:
            query: [batch, seq_len, hidden_size]
            key:   [batch, seq_len, hidden_size]
            value: [batch, seq_len, hidden_size]
            mask: optional attention mask
        """
        batch_size = query.shape[0]
        seq_len = query.shape[1]
        
        # Linear projections and reshape for multi-head
        Q = self.q_linear(query).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K = self.k_linear(key).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V = self.v_linear(value).view(batch_size, seq_len, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Scaled dot-product attention
        energy = torch.matmul(Q, K.permute(0, 1, 3, 2)) / self.scale.to(Q.device)
        
        if mask is not None:
            energy = energy.masked_fill(mask == 0, -1e10)
        
        attention = F.softmax(energy, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        x = torch.matmul(attention, V)
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size, seq_len, self.hidden_size)
        
        # Output projection
        x = self.out_linear(x)
        
        return x, attention


class MultiHorizonLSTM(nn.Module):
    """
    LSTM with attention for multi-horizon price prediction
    
    Architecture:
    - LSTM layers to capture temporal patterns
    - Multi-head attention to focus on important time steps
    - Separate output heads for each prediction horizon
    - Monte Carlo dropout for uncertainty estimation
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        forecast_horizons: List[int] = [1, 5, 390],  # 1min, 5min, 1day
        dropout: float = 0.1,
        use_attention: bool = True
    ):
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.forecast_horizons = forecast_horizons
        self.use_attention = use_attention
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False
        )
        
        # Multi-head attention
        if use_attention:
            self.attention = MultiHeadAttention(hidden_size, num_heads, dropout)
        
        # Layer normalization for stability
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Output heads for each horizon
        self.output_heads = nn.ModuleDict()
        for horizon in forecast_horizons:
            self.output_heads[f'horizon_{horizon}'] = nn.Sequential(
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 2, hidden_size // 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_size // 4, 2)  # Mean and log variance
            )
        
        # Uncertainty estimation network
        self.uncertainty_net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softplus()  # Positive uncertainty
        )
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass
        
        Args:
            x: Input tensor [batch, seq_len, features]
            
        Returns:
            Dictionary with:
            - predictions: Dict[horizon -> mean]
            - uncertainties: Dict[horizon -> variance]
            - attention_weights: Optional attention weights
        """
        # LSTM forward
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention if using
        if self.use_attention:
            attended, attention_weights = self.attention(lstm_out, lstm_out, lstm_out)
            attended = self.layer_norm(attended + lstm_out)  # Residual connection
        else:
            attended = lstm_out
            attention_weights = None
        
        # Use last time step for predictions
        last_output = attended[:, -1, :]
        
        # Generate predictions for each horizon
        predictions = {}
        uncertainties = {}
        
        for horizon in self.forecast_horizons:
            output = self.output_heads[f'horizon_{horizon}'](last_output)
            mean = output[:, 0:1]
            log_var = output[:, 1:2]
            var = torch.exp(log_var) + 1e-6  # Ensure positivity
            
            predictions[horizon] = mean
            uncertainties[horizon] = var
        
        # Overall uncertainty
        overall_uncertainty = self.uncertainty_net(last_output)
        
        return {
            'predictions': predictions,
            'uncertainties': uncertainties,
            'overall_uncertainty': overall_uncertainty,
            'attention_weights': attention_weights,
            'lstm_output': last_output
        }
    
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        num_samples: int = 50
    ) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        """
        Monte Carlo dropout for uncertainty estimation
        
        Args:
            x: Input tensor
            num_samples: Number of MC samples
            
        Returns:
            Dictionary horizon -> (mean, std)
        """
        self.train()  # Enable dropout
        
        predictions = {h: [] for h in self.forecast_horizons}
        
        for _ in range(num_samples):
            with torch.no_grad():
                output = self.forward(x)
                for h in self.forecast_horizons:
                    predictions[h].append(output['predictions'][h].cpu().numpy())
        
        results = {}
        for h in self.forecast_horizons:
            preds = np.array(predictions[h])
            mean = np.mean(preds, axis=0)
            std = np.std(preds, axis=0)
            results[h] = (mean, std)
        
        self.eval()
        return results


class InstrumentPredictionManager:
    """
    Manages LSTM models for multiple instruments
    Handles different prediction horizons per instrument type
    """
    
    def __init__(
        self,
        feature_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.device = device
        
        # Different horizons for different instrument types
        self.horizons = {
            'stock': [1, 5, 390],     # 1min, 5min, 1day
            'option': [1, 5, 60],      # Options need shorter horizons
            'index': [1, 5, 390],       # Index similar to stocks
        }
        
        # Models for each instrument type
        self.models = {}
        
    def get_model_for_instrument(self, instrument_type: str) -> MultiHorizonLSTM:
        """Get or create LSTM model for instrument type"""
        if instrument_type not in self.models:
            horizons = self.horizons.get(instrument_type, [1, 5])
            self.models[instrument_type] = MultiHorizonLSTM(
                input_size=self.feature_size,
                hidden_size=self.hidden_size,
                num_layers=self.num_layers,
                num_heads=self.num_heads,
                forecast_horizons=horizons
            ).to(self.device)
        
        return self.models[instrument_type]
    
    def predict_all_instruments(
        self,
        instrument_data: Dict[str, Tuple[str, np.ndarray]]
    ) -> Dict[str, Dict[int, Tuple[float, float]]]:
        """
        Predict prices for multiple instruments
        
        Args:
            instrument_data: Dict mapping instrument_id -> (type, features)
            
        Returns:
            Dict mapping instrument_id -> {horizon: (predicted_price, uncertainty)}
        """
        results = {}
        
        for inst_id, (inst_type, features) in instrument_data.items():
            model = self.get_model_for_instrument(inst_type)
            
            # Convert to tensor
            x = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            
            # Get prediction with uncertainty
            preds = model.predict_with_uncertainty(x, num_samples=20)
            
            # Format results
            inst_results = {}
            for h, (mean, std) in preds.items():
                inst_results[h] = (float(mean[0, 0]), float(std[0, 0]))
            
            results[inst_id] = inst_results
        
        return results