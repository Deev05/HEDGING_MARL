# live_trading/live_trader.py
import time
import numpy as np
import torch
from environment.real_market_env import RealMarketHedgingEnv
from models.hedger_agent import NeuralHedger
from execution.broker_api import RealBrokerConnector, SmartOrderRouter
from data.real_market_data import RealMarketDataFeed
import threading
from datetime import datetime, time as dt_time

class LiveTradingSystem:
    """
    Complete live trading system that:
    1. Fetches real market data
    2. Runs AI model inference
    3. Executes trades through broker
    4. Monitors performance
    """
    
    def __init__(self, model_path, ticker='RELIANCE.NS', paper_trading=True):
        
        print("="*50)
        print("🚀 INITIALIZING LIVE TRADING SYSTEM")
        print("="*50)
        
        # Load trained model
        print(f"\n📂 Loading model from {model_path}...")
        self.hedger = NeuralHedger()
        checkpoint = torch.load(model_path , weights_only=False, map_location='cpu')
        self.hedger.load_state_dict(checkpoint['hedger'])
        self.hedger.eval()
        print("✅ Model loaded")
        
        # Initialize components
        print("\n🔌 Connecting to market data...")
        self.data_feed = RealMarketDataFeed(ticker, use_live_data=True)
        
        print("\n🏦 Connecting to broker...")
        self.broker = RealBrokerConnector(paper_trading=paper_trading)
        self.order_router = SmartOrderRouter(self.broker)
        
        # Environment for state management
        self.env = RealMarketHedgingEnv(ticker, mode='live')
        
        # Trading parameters
        self.ticker = ticker
        self.position_limit = 100  # Max shares
        self.update_frequency = 60  # Seconds between model runs
        self.trading_active = True
        
        # Performance tracking
        self.trades = []
        self.pnl_history = []
        
        print("\n✅ System ready for live trading!")
        
    def get_market_state(self):
        """Get current market state for model input"""
        state = self.env.reset()  # This will fetch latest data
        return state
    
    def decide_action(self, state):
        """Run model to decide what to do"""
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            action, predicted_adv, stealth = self.hedger.get_action_with_prediction(state_tensor)
            action = action.numpy()[0, 0]
            
            # Scale action to shares
            target_position = action * 50  # Scale to reasonable size
            target_position = np.clip(target_position, -self.position_limit, self.position_limit)
            
        return int(target_position), stealth.item()
    
    def execute_trade(self, target_position, current_position):
        """Execute the trade through broker"""
        if target_position == current_position:
            return None
        
        # Use stealth routing
        orders = self.order_router.execute_stealth_trade(
            symbol=self.ticker,
            target_shares=target_position,
            current_shares=current_position,
            time_horizon=5  # Spread over 5 minutes
        )
        
        return orders
    
    def check_market_hours(self):
        """Check if market is open"""
        now = datetime.now()
        
        # Market hours: 9:30 AM - 4:00 PM ET (simplified)
        market_open = now.replace(hour=9, minute=30, second=0)
        market_close = now.replace(hour=15, minute=30, second=0)
        
        if now < market_open or now > market_close:
            return False
        
        # Check weekend
        if now.weekday() >= 5:  # Saturday or Sunday
            return False
        
        return True
    
    def run_once(self):
        """Single iteration of trading logic"""
        
        # Check if market is open
        if not self.check_market_hours():
            print("⏰ Market closed")
            return
        
        # Get current state
        state = self.get_market_state()
        
        # Get positions
        positions = self.broker.get_positions()
        current_position = 0
        for pos in positions:
            if pos['symbol'] == self.ticker:
                current_position = pos['qty']
                break
        
        # Decide action
        target_position, stealth = self.decide_action(state)
        
        print(f"\n📊 Market State: Price=${self.env.price:.2f}, Delta={self.env.delta:.3f}")
        print(f"📈 Current Position: {current_position} shares")
        print(f"🎯 Target Position: {target_position} shares")
        print(f"🕵️ Stealth Score: {stealth:.3f}")
        
        # Execute if needed
        if abs(target_position - current_position) > 1:  # Need to trade
            print(f"🔄 Executing trade...")
            orders = self.execute_trade(target_position, current_position)
            
            if orders:
                self.trades.append({
                    'time': datetime.now(),
                    'target': target_position,
                    'orders': orders
                })
        else:
            print("⏸️ No action needed")
        
        # Calculate P&L
        account = self.broker.get_account_info()
        if account:
            pnl = account['portfolio_value'] - 100000  # Assuming $100k start
            self.pnl_history.append(pnl)
            print(f"💰 Current P&L: ${pnl:.2f}")
    
    def run_continuously(self):
        """Run trading continuously"""
        print("\n" + "="*50)
        print("🚀 STARTING CONTINUOUS TRADING")
        print("="*50)
        print("Press Ctrl+C to stop")
        
        try:
            while self.trading_active:
                self.run_once()
                
                # Wait before next iteration
                print(f"\n⏳ Waiting {self.update_frequency} seconds...")
                time.sleep(self.update_frequency)
                
        except KeyboardInterrupt:
            print("\n\n🛑 Trading stopped by user")
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Clean shutdown"""
        print("\n📊 Final Performance Summary:")
        if self.pnl_history:
            print(f"Total P&L: ${self.pnl_history[-1]:.2f}")
            print(f"Win Rate: {sum(1 for p in self.pnl_history if p > 0) / len(self.pnl_history):.1%}")
        
        # Close positions if desired
        response = input("\nClose all positions? (y/n): ")
        if response.lower() == 'y':
            self.broker.close_all_positions()
        
        print("👋 Trading system shut down")


class PaperTradingDemo:
    """
    Demo mode for testing without real money
    """
    
    def __init__(self, model_path):
        self.system = LiveTradingSystem(model_path, paper_trading=True)
        
    def run_demo(self, minutes=10):
        """Run demo for specified minutes"""
        print(f"\n📈 Running demo for {minutes} minutes...")
        
        end_time = time.time() + minutes * 60
        
        while time.time() < end_time:
            self.system.run_once()
            time.sleep(self.system.update_frequency)
        
        print("\n✅ Demo complete")
        self.system.shutdown()