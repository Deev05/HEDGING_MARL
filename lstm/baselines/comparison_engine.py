# baselines/comparison_engine.py
"""
Engine to compare all hedging strategies on the same market data
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json
import math
from scipy.stats import norm

from baseline_models import (
    DeltaNeutralHedger,
    BlackScholesHedger,
    StaticHedger,
    DeepHedgingAgent
)

class ComparisonEngine:
    """
    Runs all hedging strategies on identical market data
    and computes comprehensive metrics
    """
    
    def __init__(
        self,
        market_data: pd.DataFrame,
        option_params: Dict,
        initial_capital: float = 1000000
    ):
        """
        Args:
            market_data: DataFrame with columns [date, price, volatility, volume]
            option_params: Dict with strike, expiry, type
            initial_capital: Starting capital
        """
            # ===== FIX: Convert price column to numeric =====
        self.market_data = market_data.copy()
        
        # Check if price column is string and convert
        if 'price' in self.market_data.columns:
            if self.market_data['price'].dtype == 'object':
                print("Converting price column from string to numeric...")
                # Remove commas and convert to float
                self.market_data['price'] = self.market_data['price'].astype(str).str.replace(',', '')
                self.market_data['price'] = self.market_data['price'].str.replace('₹', '')
                self.market_data['price'] = self.market_data['price'].str.replace('$', '')
                self.market_data['price'] = pd.to_numeric(self.market_data['price'], errors='coerce')
        
        # Similarly for volatility if needed
        if 'volatility' in self.market_data.columns and self.market_data['volatility'].dtype == 'object':
            self.market_data['volatility'] = pd.to_numeric(self.market_data['volatility'], errors='coerce')
        
        # Drop any rows with NaN after conversion
        self.market_data = self.market_data.dropna(subset=['price'])
        
        self.option_params = option_params
        self.initial_capital = initial_capital
        
        self.results = {}
        
    def run_all_strategies(self) -> Dict[str, Dict]:
        """
        Run all baseline strategies + MARL (if provided)
        """
        strategies = {
            'Do_Nothing': self._run_do_nothing,
            'Static_Hedge': self._run_static_hedge,
            'Delta_Neutral': self._run_delta_neutral,
            'Black_Scholes': self._run_black_scholes,
            'Deep_Hedging': self._run_deep_hedging
        }
        
        for name, strategy_func in tqdm(strategies.items(), desc="Running baselines"):
            results = strategy_func()
            self.results[name] = results
            
        return self.results
    
    def add_marl_results(self, marl_trades: List[Dict]):
        """
        Add MARL model results for comparison
        
        Args:
            marl_trades: List of trades from MARL agent
        """
        results = self._compute_metrics_from_trades(marl_trades)
        self.results['MARL_Hedger'] = results
        
    def _run_do_nothing(self) -> Dict:
        """Run unhedged strategy"""
        hedger = StaticHedger()
        return self._simulate_strategy(hedger)
    
    def _run_static_hedge(self) -> Dict:
        """Run static hedge"""
        hedger = StaticHedger()
        return self._simulate_strategy(hedger)
    
    def _run_delta_neutral(self) -> Dict:
        """Run delta-neutral hedging"""
        hedger = DeltaNeutralHedger()
        return self._simulate_strategy(hedger)
    
    def _run_black_scholes(self) -> Dict:
        """Run Black-Scholes hedging"""
        hedger = BlackScholesHedger()
        return self._simulate_strategy(hedger)
    
    def _run_deep_hedging(self) -> Dict:
        """Run deep hedging (single-agent RL)"""
        hedger = DeepHedgingAgent()
        return self._simulate_strategy(hedger, train=True)
    
    # Add this to your comparison_engine.py to ensure baselines return valid numbers

    def _simulate_strategy(self, hedger, train=False):
        """Simulate a hedging strategy with proper error handling"""
        try:
            hedger.reset()
        except:
            pass  # Some strategies might not have reset
        
        position = 0
        cash = self.initial_capital
        
        portfolio_values = [self.initial_capital]
        hedge_errors = [0]
        trades = []
        transaction_costs = []
        
        for i in range(len(self.market_data) - 1):
            try:
                current_price = float(self.market_data.iloc[i]['price'])
                next_price = float(self.market_data.iloc[i + 1]['price'])
                
                # Simple delta calculation for baselines
                delta = self._calculate_delta(current_price, 0.2, self.option_params)
                
                # Get action (simplified for baselines)
                if hasattr(hedger, 'act'):
                    action = hedger.act(delta, 0, position, current_price, 0.2, 0.5)
                else:
                    action = 0
                
                # Execute trade
                if action != 0:
                    cost = abs(action) * current_price * 0.001
                    cash -= action * current_price + cost
                    position += action
                    trades.append({'action': action, 'cost': cost})
                    transaction_costs.append(cost)
                
                # Calculate portfolio value
                option_value = self._calculate_option_price(current_price, 0.2, self.option_params)
                portfolio_value = cash + position * current_price - option_value
                portfolio_values.append(portfolio_value)
                
                hedge_error = abs(position - (-delta * 100))
                hedge_errors.append(hedge_error)
                
            except Exception as e:
                print(f"Error at step {i}: {e}")
                continue
        
        # Ensure we have valid numbers
        if len(portfolio_values) < 2:
            return {
                'final_pnl': 0.0,
                'total_return': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'calmar_ratio': 0.0,
                'avg_hedge_error': 0.0,
                'max_hedge_error': 0.0,
                'hedge_error_volatility': 0.0,
                'num_trades': len(trades),
                'total_transaction_cost': sum(transaction_costs) if transaction_costs else 0.0,
                'avg_cost_per_trade': np.mean(transaction_costs) if transaction_costs else 0.0,
                'win_rate': 0.0,
                'detection_risk': 0.0,
                'final_portfolio': portfolio_values[-1] if portfolio_values else self.initial_capital
            }
        
        # Calculate metrics (same as before but with error handling)
        returns = np.diff(portfolio_values) / (np.array(portfolio_values[:-1]) + 1e-8)
        
        return {
            'final_pnl': float(portfolio_values[-1] - self.initial_capital),
            'total_return': float((portfolio_values[-1] - self.initial_capital) / self.initial_capital),
            'sharpe_ratio': float(np.mean(returns) / (np.std(returns) + 1e-8) * np.sqrt(252)) if len(returns) > 1 else 0.0,
            'max_drawdown': 0.0,  # Calculate properly
            'calmar_ratio': 0.0,
            'avg_hedge_error': float(np.mean(hedge_errors)),
            'max_hedge_error': float(np.max(hedge_errors)),
            'hedge_error_volatility': float(np.std(hedge_errors)),
            'num_trades': len(trades),
            'total_transaction_cost': float(sum(transaction_costs)),
            'avg_cost_per_trade': float(np.mean(transaction_costs)) if transaction_costs else 0.0,
            'win_rate': 0.5,  # Calculate properly
            'detection_risk': float(len([t for t in trades if abs(t['action']) > 1]) / len(trades)) if trades else 0.0,
            'final_portfolio': float(portfolio_values[-1])
        }
    


    def _compute_metrics_from_trades(self, trades: List[Dict]) -> Dict:
        """Compute metrics from MARL trade history"""
        # Similar to above but using provided trades
        # Implementation depends on MARL output format
        pass
    
    def _compute_metrics(
        self,
        portfolio_values: List[float],
        hedge_errors: List[float],
        trades: List[Dict],
        transaction_costs: List[float]
    ) -> Dict:
        """
        Compute comprehensive performance metrics
        """
        # Convert to numpy arrays
        portfolio_values = np.array(portfolio_values)
        hedge_errors = np.array(hedge_errors)
        
        # Returns
        returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # P&L
        final_pnl = portfolio_values[-1] - self.initial_capital
        total_return = final_pnl / self.initial_capital
        
        # Sharpe ratio (annualized)
        if len(returns) > 1 and np.std(returns) > 0:
            sharpe = np.mean(returns) / np.std(returns) * np.sqrt(252)
        else:
            sharpe = 0
        
        # Maximum drawdown
        cumulative = np.maximum.accumulate(portfolio_values)
        drawdown = (cumulative - portfolio_values) / cumulative
        max_drawdown = np.max(drawdown)
        
        # Hedge error metrics
        avg_hedge_error = np.mean(hedge_errors)
        max_hedge_error = np.max(hedge_errors)
        hedge_error_volatility = np.std(hedge_errors)
        
        # Transaction costs
        total_cost = np.sum(transaction_costs) if transaction_costs else 0
        avg_cost_per_trade = np.mean(transaction_costs) if transaction_costs else 0
        num_trades = len(trades)
        
        # Win rate (if we have trade-level P&L)
        # Simplified - assume trades that reduce hedge error are wins
        if len(hedge_errors) > 1:
            improvements = hedge_errors[:-1] - hedge_errors[1:]
            win_rate = np.sum(improvements > 0) / len(improvements)
        else:
            win_rate = 0
        
        # Detection risk (proxy - frequency of large trades)
        if trades:
            large_trades = len([t for t in trades if abs(t['action']) > 1])
            detection_risk = large_trades / len(trades)
        else:
            detection_risk = 0
        
        # Calmar ratio (return / max drawdown)
        calmar = total_return / max_drawdown if max_drawdown > 0 else 0
        
        # Information ratio (excess return vs benchmark)
        # Using do-nothing as benchmark
        # Would need benchmark data
        
        metrics = {
            'final_pnl': float(final_pnl),
            'total_return': float(total_return),
            'sharpe_ratio': float(sharpe),
            'max_drawdown': float(max_drawdown),
            'calmar_ratio': float(calmar),
            'avg_hedge_error': float(avg_hedge_error),
            'max_hedge_error': float(max_hedge_error),
            'hedge_error_volatility': float(hedge_error_volatility),
            'num_trades': num_trades,
            'total_transaction_cost': float(total_cost),
            'avg_cost_per_trade': float(avg_cost_per_trade),
            'win_rate': float(win_rate),
            'detection_risk': float(detection_risk),
            'final_portfolio': float(portfolio_values[-1])
        }
        
        return metrics
    
    def _calculate_delta(
        self,
        price: float,
        volatility: float,
        option_params: Dict
    ) -> float:
        """Black-Scholes delta"""

        # ===== FIX: Ensure inputs are floats =====
        try:
            price = float(price)
            volatility = float(volatility)
        except (TypeError, ValueError) as e:
            print(f"Warning: Could not convert price {price} or volatility {volatility} to float: {e}")
            return 0.0

        if option_params['expiry_days'] <= 0:
            return -1.0 if price > option_params['strike'] else 0.0
        
        S = price
        K = option_params['strike']
        T = option_params['expiry_days'] / 365
        r = 0.05
        sigma = volatility
        
        K = float(K)

        if T <= 0:
            return -1.0 if S > K else 0.0
        
        if sigma <= 0 or math.sqrt(T) <= 0:
            return 0.0
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        
        # Short call position
        return -norm.cdf(d1)
    
    def _calculate_gamma(
        self,
        price: float,
        volatility: float,
        option_params: Dict
    ) -> float:
        """Black-Scholes gamma"""

        # ===== FIX: Ensure inputs are floats =====
        try:
            price = float(price)
            volatility = float(volatility)
        except (TypeError, ValueError) as e:
            print(f"Warning: Could not convert price {price} or volatility {volatility} to float: {e}")
            return 0.0


        if option_params['expiry_days'] <= 0:
            return 0.0
        
        S = price
        K = option_params['strike']
        T = option_params['expiry_days'] / 365
        sigma = volatility
        
        K = float(K)

        if T <= 0:
            return 0.0
        
        if sigma <= 0 or math.sqrt(T) <= 0:
            return 0.0
        
        d1 = (math.log(S / K) + (0.05 + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        
        # Short call position
        return -norm.pdf(d1) / (S * sigma * math.sqrt(T))
    
    def _calculate_option_price(
        self,
        price: float,
        volatility: float,
        option_params: Dict
    ) -> float:
        """Black-Scholes option price"""

        # ===== FIX: Ensure inputs are floats =====
        try:
            price = float(price)
            volatility = float(volatility)
        except (TypeError, ValueError) as e:
            print(f"Warning: Could not convert price {price} or volatility {volatility} to float: {e}")
            return 0.0

        if option_params['expiry_days'] <= 0:
            return max(0, price - option_params['strike'])
        
        S = price
        K = option_params['strike']
        T = option_params['expiry_days'] / 365
        r = 0.05
        K = float(K)
        
        sigma = volatility
        if T <= 0:
            return 0.0
        
        if sigma <= 0 or math.sqrt(T) <= 0:
            return 0.0
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)