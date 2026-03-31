# evaluation/compare_models.py
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from environment.market_env import NeuralHedgingEnv
from models.hedger_agent import NeuralHedger
from models.adversary_agent import StrategicAdversary
import torch.serialization

# Add numpy scalar to safe globals for weights_only=True loading
torch.serialization.add_safe_globals([np._core.multiarray.scalar])

class ModelEvaluator:
    def __init__(self):
        self.env = NeuralHedgingEnv()
        
    def evaluate_hedger(self, hedger, num_episodes=100, adversary_type='none'):
        """
        Evaluate a hedger against different adversary types
        """
        rewards = []
        final_portfolios = []
        stealth_scores = []
        delta_errors = []
        
        for ep in range(num_episodes):
            state = self.env.reset()
            episode_reward = 0
            stealth_episode = []
            
            while True:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action, predicted_adv, stealth = hedger.get_action_with_prediction(state_tensor)
                action_value = action.detach().numpy()[0, 0]  # This is the hedge ratio
                stealth_episode.append(stealth.item())
                
                # Generate adversary action based on type
                if adversary_type == 'random':
                    adv_action = np.random.randn() * 0.5
                elif adversary_type == 'strategic':
                    # Simple strategic adversary
                    adv_action = -np.sign(action_value) * 0.7 if abs(action_value) > 0.5 else 0
                elif adversary_type == 'neural':
                    # Would load trained neural adversary
                    adv_action = 0  # Placeholder
                else:
                    adv_action = 0
                
                next_state, reward, done, info = self.env.step(action_value, adv_action)
                episode_reward += reward
                
                # Track metrics - use action_value instead of hedger.hedge_ratio
                if 'delta' in info:
                    delta_errors.append(abs(info['delta'] - action_value))
                
                state = next_state
                
                if done:
                    final_portfolios.append(info.get('portfolio_value', 0))
                    break
            
            rewards.append(episode_reward)
            stealth_scores.append(np.mean(stealth_episode))
        
        return {
            'mean_reward': np.mean(rewards),
            'reward_std': np.std(rewards),
            'sharpe_ratio': np.mean(rewards) / (np.std(rewards) + 1e-8),
            'mean_final_portfolio': np.mean(final_portfolios),
            'portfolio_std': np.std(final_portfolios),
            'stealth_score': np.mean(stealth_scores),
            'delta_error': np.mean(delta_errors) if delta_errors else 0
        }
    
    def compare_all_models(self, model_paths):
        """
        Compare different trained models
        """
        results = []
        
        for model_name, model_path in model_paths.items():
            print(f"\nLoading {model_name}...")
            
            # Load model with weights_only=True now that we've added safe globals
            hedger = NeuralHedger()
            try:
                # Try loading with weights_only=True (safer)
                checkpoint = torch.load(model_path, weights_only=True)
                print(f"✓ Loaded {model_name} with weights_only=True")
            except Exception as e:
                print(f"Warning: Could not load {model_name} with weights_only=True: {e}")
                print(f"Falling back to weights_only=False for {model_name}...")
                # Fall back to weights_only=False for trusted files
                checkpoint = torch.load(model_path, weights_only=False)
            
            hedger.load_state_dict(checkpoint['hedger'])
            hedger.eval()
            
            # Test against different adversaries
            for adv_type in ['none', 'random', 'strategic']:
                print(f"  Testing against {adv_type} adversary...")
                metrics = self.evaluate_hedger(hedger, adversary_type=adv_type)
                metrics['model'] = model_name
                metrics['adversary'] = adv_type
                results.append(metrics)
        
        return pd.DataFrame(results)
    
    def plot_comparison(self, results_df):
        """Generate publication-quality plots"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Plot 1: Reward comparison
        sns.barplot(
            data=results_df, 
            x='model', y='mean_reward', hue='adversary',
            ax=axes[0,0]
        )
        axes[0,0].set_title('Mean Episode Reward by Model and Adversary')
        axes[0,0].set_ylabel('Reward')
        
        # Plot 2: Sharpe Ratio
        sns.barplot(
            data=results_df, 
            x='model', y='sharpe_ratio', hue='adversary',
            ax=axes[0,1]
        )
        axes[0,1].set_title('Sharpe Ratio (Risk-Adjusted Return)')
        
        # Plot 3: Stealth Score
        sns.barplot(
            data=results_df, 
            x='model', y='stealth_score', hue='adversary',
            ax=axes[1,0]
        )
        axes[1,0].set_title('Stealth Score (Higher = Less Predictable)')
        
        # Plot 4: Portfolio Stability
        sns.barplot(
            data=results_df, 
            x='model', y='portfolio_std', hue='adversary',
            ax=axes[1,1]
        )
        axes[1,1].set_title('Portfolio Volatility (Lower = Better)')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300)
        plt.show()
        
    def generate_report_table(self, results_df):
        """Generate a LaTeX table for academic papers"""
        # Pivot the data for better presentation
        pivot = results_df.pivot_table(
            values=['mean_reward', 'sharpe_ratio', 'stealth_score', 'portfolio_std'],
            index='model',
            columns='adversary'
        )
        
        # Generate LaTeX table
        latex_table = pivot.to_latex(
            float_format="%.3f",
            caption="Model Performance Comparison Under Different Adversary Types",
            label="tab:model_comparison"
        )
        
        with open('results_table.tex', 'w') as f:
            f.write(latex_table)
        
        return pivot