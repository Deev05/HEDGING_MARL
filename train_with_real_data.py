# train_with_real_data.py
import torch
import numpy as np
from data.real_market_data import HistoricalDataProcessor
from environment.real_market_env import RealMarketHedgingEnv
from training.train_hedger import MARLTrainer
from backtesting.backtest_engine import BacktestEngine
from live_trading.live_trader import PaperTradingDemo
import yfinance as yf
def train_on_real_data():
    """
    Complete pipeline: Train on real historical data
    """
    
    print("="*60)
    print("🚀 MARL HEDGER - REAL MARKET TRAINING PIPELINE")
    print("="*60)
    
    
    # Step 1: Download historical data
    # print("\n📥 Step 1: Downloading historical data...")
    # processor = HistoricalDataProcessor('RELIANCE.NS', '2019-01-01', '2025-12-31')
    # episodes = processor.create_training_episodes(
    #     processor.download_training_data(),
    #     episode_length=20
    # )
    
    # # Step 2: Create environment with real data
    # print("\n🏗️ Step 2: Creating training environment...")
    

    # # Step 3: Train model
    # print("\n🧠 Step 3: Training MARL hedger on real data...")
    # print("This will take several hours. Get coffee! ☕")
    
    # trainer = MARLTrainer(use_neural_adversary=True)
    
    # # Train on each episode
    # all_rewards = []
    # for i, episode_data in enumerate(episodes[:50]):  # First 50 episodes
    #     print(f"\nTraining on episode {i+1}/50")
        
    #     # Create environment with this episode
    #     env = RealMarketHedgingEnv('RELIANCE.NS', mode='train', episode_data=episode_data)
    #     trainer.env = env
        
    #     # Train for this episode
    #     trainer.train_episodes(50, adversary_active=True)
        
    #     # Track progress
    #     all_rewards.extend(trainer.episode_rewards[-50:])
        
    #     # Save checkpoint
    #     if (i+1) % 10 == 0:
    #         trainer.save_models(f'models/checkpoint_episode_{i+1}.pth')
    
    # Save final model
    # trainer.save_models('models/real_market_hedger.pth')
    # print("\n✅ Training complete! Model saved as 'real_market_hedger.pth'")
    
    # Step 4: Backtest
    print("\n📊 Step 4: Running backtest...")
    backtester = BacktestEngine(
        'models/real_market_hedger.pth',
        ticker='RELIANCE.NS',
        start_date='2023-01-01',  # Out-of-sample
        end_date='2023-12-31'
    )
    
    results = backtester.run_backtest()
    backtester.plot_results()
    
    # Step 5: Paper trading demo
    print("\n💰 Step 5: Starting paper trading demo...")
    demo = PaperTradingDemo('models/real_market_hedger.pth')
    
    response = input("\nRun 10-minute paper trading demo? (y/n): ")
    if response.lower() == 'y':
        demo.run_demo(minutes=10)
    
    return results

if __name__ == "__main__":
    results = train_on_real_data()