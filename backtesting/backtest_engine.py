# backtesting/backtest_engine.py
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
from data.real_market_data import HistoricalDataProcessor
from models.hedger_agent import NeuralHedger  # IMPORT ADDED HERE

class BacktestEngine:
    """
    Test your trained model on historical data
    """
    
    def __init__(self, model_path, ticker='RELIANCE.NS', start_date='2022-01-01', end_date='2023-01-01'):
        
        print("📊 Initializing Backtest Engine")
        
        # Load model
        self.hedger = NeuralHedger(state_dim=20)  # Specify state_dim=20
        try:
            checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
            self.hedger.load_state_dict(checkpoint['hedger'])
            self.hedger.eval()
            print(f"✅ Model loaded from {model_path}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            raise
        
        # Load historical data
        print(f"📥 Loading data for {ticker} from {start_date} to {end_date}...")
        self.processor = HistoricalDataProcessor(ticker, start_date, end_date)
        self.data = self.processor.download_training_data()
        
        if self.data.empty:
            raise ValueError(f"No data downloaded for {ticker}")
        
        print(f"✅ Loaded {len(self.data)} days of data")
        
        # Results storage
        self.results = {}
        
    def run_backtest(self, initial_capital=100000):
        """Run backtest on historical data"""
        
        print(f"\n🔄 Running backtest on {len(self.data)} days...")
        
        # Initialize tracking
        portfolio = initial_capital
        inventory = 0
        cash = initial_capital
        pnl_history = []
        actions_history = []
        stealth_history = []
        
        # Option parameters
        K = self.data['price'].iloc[0]  # ATM strike
        T = 30/365  # 30 days
        
        for idx in tqdm(range(len(self.data) - 1)):
            row = self.data.iloc[idx]
            next_row = self.data.iloc[idx + 1]
            
            # Build state
            state = self._build_state(row, inventory, T)
            
            # Get action from model
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action, _, stealth = self.hedger.get_action_with_prediction(state_tensor)
                action = action.numpy()[0, 0] * 50  # Scale to shares
            
            # Update position
            trade = action - inventory
            inventory = action
            
            # Track
            actions_history.append(action)
            stealth_history.append(stealth.item())
            
            # Update cash
            cash -= trade * row['price']
            
            # Calculate option value (simplified)
            option_value = self._option_price(row['price'], K, T, row['volatility_20d'])
            
            # Portfolio value
            portfolio_value = cash + inventory * row['price'] - option_value
            pnl_history.append(portfolio_value - initial_capital)
            
            # Update time
            T = max(0, T - 1/365)
        
        # Store results
        final_portfolio = cash + inventory * self.data['price'].iloc[-1] - self._option_price(
            self.data['price'].iloc[-1], K, T, self.data['volatility_20d'].iloc[-1]
        )
        
        self.results = {
            'pnl': pnl_history,
            'actions': actions_history,
            'stealth': stealth_history,
            'total_return': (final_portfolio - initial_capital) / initial_capital,
            'sharpe': self._calculate_sharpe(pnl_history),
            'max_drawdown': self._calculate_max_drawdown(pnl_history)
        }
        
        print(f"\n✅ Backtest complete!")
        print(f"Total Return: {self.results['total_return']:.2%}")
        print(f"Sharpe Ratio: {self.results['sharpe']:.2f}")
        print(f"Max Drawdown: {self.results['max_drawdown']:.2%}")
        
        return self.results
    
    def _build_state(self, row, inventory, T):
        """Build state from historical row"""
        state = np.array([
            row['price'] / 100,           # [0] Normalized price
            0.5,                           # [1] Delta placeholder
            0.1 * 100,                      # [2] Gamma placeholder
            0.2,                             # [3] Vega placeholder
            -0.01 * 1000,                    # [4] Theta placeholder
            T,                                # [5] Time to maturity
            row['volatility_20d'],            # [6] Historical vol
            0.2,                               # [7] VIX placeholder
            0,                                 # [8] Sentiment placeholder
            0.001,                             # [9] Spread placeholder
            row['volume'] / 1e6,               # [10] Volume
            0.05,                               # [11] Interest rate
            row['price'] / 100,                 # [12] Strike
            inventory / 10,                      # [13] Inventory
            0,                                    # [14] Cash placeholder
            row['momentum_5d'],                   # [15] 5-day momentum
            row['momentum_20d'],                   # [16] 20-day momentum
            row['volume_ratio'],                    # [17] Volume ratio
            row['rsi'] / 100,                       # [18] RSI
            row['macd'] / 10                         # [19] MACD
        ], dtype=np.float32)
        
        # Replace any NaN/Inf with 0
        state = np.nan_to_num(state, nan=0.0, posinf=0.0, neginf=0.0)
        
        return state
    
    def _option_price(self, S, K, T, sigma, r=0.05):
        """Black-Scholes option price"""
        if T <= 0:
            return max(0, S - K)
        
        from scipy.stats import norm
        import math
        
        try:
            S = max(S, 1e-6)
            sigma = max(sigma, 0.01)
            T = max(T, 1e-6)
            
            d1 = (math.log(S/K) + (r + sigma**2/2)*T) / (sigma*math.sqrt(T))
            d2 = d1 - sigma*math.sqrt(T)
            
            d1 = np.clip(d1, -10, 10)
            d2 = np.clip(d2, -10, 10)
            
            return S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
        except:
            return max(0, S - K)
    
    def _calculate_sharpe(self, pnl):
        """Calculate Sharpe ratio"""
        if len(pnl) < 2:
            return 0
        
        pnl_series = pd.Series(pnl)
        returns = pnl_series.diff().dropna() / (abs(pnl_series.shift(1)) + 1e-8)
        returns = returns.replace([np.inf, -np.inf], 0).fillna(0)
        
        if returns.std() == 0:
            return 0
        
        return returns.mean() / returns.std() * np.sqrt(252)
    
    def _calculate_max_drawdown(self, pnl):
        """Calculate maximum drawdown"""
        if not pnl:
            return 0
        
        peak = pnl[0]
        max_dd = 0
        
        for value in pnl:
            if value > peak:
                peak = value
            if peak > 0:
                dd = (peak - value) / (peak + 1e-8)
                if dd > max_dd:
                    max_dd = dd
        
        return max_dd
    
    def plot_results(self):
        """Plot backtest results"""
        if not self.results:
            print("⚠️ No results to plot. Run backtest first.")
            return
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        # PnL
        axes[0].plot(self.results['pnl'])
        axes[0].set_title('Cumulative P&L')
        axes[0].set_ylabel('P&L ($)')
        axes[0].grid(True)
        axes[0].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        # Actions
        axes[1].plot(self.results['actions'])
        axes[1].set_title('Trading Actions')
        axes[1].set_ylabel('Position (shares)')
        axes[1].grid(True)
        axes[1].axhline(y=0, color='r', linestyle='--', alpha=0.3)
        
        # Stealth score
        axes[2].plot(self.results['stealth'])
        axes[2].set_title('Stealth Score')
        axes[2].set_ylabel('Stealth (higher = better)')
        axes[2].set_xlabel('Trading Days')
        axes[2].grid(True)
        axes[2].set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig('backtest_results.png', dpi=300)
        plt.show()
        print("📊 Plot saved to backtest_results.png")
    
    def print_summary(self):
        """Print summary statistics"""
        if not self.results:
            print("⚠️ No results to summarize. Run backtest first.")
            return
        
        print("\n" + "="*50)
        print("📈 BACKTEST RESULTS SUMMARY")
        print("="*50)
        print(f"Total Return: {self.results['total_return']:.2%}")
        print(f"Sharpe Ratio: {self.results['sharpe']:.2f}")
        print(f"Max Drawdown: {self.results['max_drawdown']:.2%}")
        print(f"Final P&L: ${self.results['pnl'][-1]:,.2f}")
        print(f"Avg Stealth: {np.mean(self.results['stealth']):.3f}")
        print("="*50)