# execution/broker_api.py
import alpaca_trade_api as tradeapi
import time
from datetime import datetime
import numpy as np
import yfinance as yf  # Add this import

class RealBrokerConnector:
    """
    Connects to real broker APIs for live trading
    """
    
    def __init__(self, api_key=None, api_secret=None, paper_trading=True):
        """
        Initialize broker connection
        paper_trading=True for testing (no real money)
        """
        self.paper_trading = paper_trading
        self.api = None
        self.use_yahoo_fallback = True  # Use Yahoo Finance as fallback
        
        # Store API keys for later use
        self.api_key = api_key or 'PK7CSQ7J5G7D5QD6C3P7'  # Your demo key
        self.api_secret = api_secret or 'your_secret_here'
        
        # Try to connect to Alpaca
        self._connect_alpaca()
        
        # If Alpaca fails, we'll use Yahoo Finance for data only (no trading)
        if self.api is None and not paper_trading:
            print("⚠️  Using Yahoo Finance for market data only (no trading)")
    
    def _connect_alpaca(self):
        """Establish Alpaca connection"""
        try:
            self.api = tradeapi.REST(
                self.api_key,
                self.api_secret,
                base_url='https://paper-api.alpaca.markets' if self.paper_trading else 'https://api.alpaca.markets'
            )
            
            # Test connection
            self.account = self.api.get_account()
            print(f"✅ Connected to {'PAPER' if self.paper_trading else 'REAL'} trading account")
            print(f"   Account status: {self.account.status}")
            print(f"   Buying Power: ${float(self.account.buying_power):,.2f}")
            
        except Exception as e:
            print(f"⚠️  Alpaca connection failed: {e}")
            print("   Will use Yahoo Finance for market data (read-only mode)")
            self.api = None
    
    def get_account_info(self):
        """Get current account information"""
        if not self.api:
            return {
                'cash': 100000.0,  # Simulated for demo
                'portfolio_value': 100000.0,
                'buying_power': 100000.0,
                'daytrade_count': 0,
                'mode': 'SIMULATED (Yahoo Finance)'
            }
        
        try:
            account = self.api.get_account()
            return {
                'cash': float(account.cash),
                'portfolio_value': float(account.portfolio_value),
                'buying_power': float(account.buying_power),
                'daytrade_count': int(account.daytrade_count),
                'mode': 'LIVE' if not self.paper_trading else 'PAPER'
            }
        except Exception as e:
            print(f"⚠️  Could not fetch account info: {e}")
            return None
    
    def place_order(self, symbol, qty, side, order_type='market'):
        """
        Place a real order
        
        Args:
            symbol: 'SPY', 'AAPL', etc.
            qty: number of shares
            side: 'buy' or 'sell'
            order_type: 'market' or 'limit'
        """
        if not self.api:
            print(f"📝 [SIMULATED] Would {side} {qty} shares of {symbol} at market price")
            # Return simulated order for demo purposes
            return {
                'id': 'sim_' + str(time.time()),
                'symbol': symbol,
                'qty': qty,
                'side': side,
                'type': order_type,
                'status': 'simulated',
                'filled_qty': qty,
                'filled_avg_price': self.get_current_price(symbol)
            }
        
        try:
            # Check if we have enough buying power
            if side == 'buy':
                account = self.api.get_account()
                cash = float(account.cash)
                current_price = self.get_current_price(symbol)
                if current_price is None:
                    print("⚠️  Cannot verify funds - price unavailable")
                    return None
                    
                cost = qty * current_price
                
                if cost > cash:
                    print(f"⚠️  Insufficient funds: Need ${cost:.2f}, have ${cash:.2f}")
                    return None
            
            # Place the order
            order = self.api.submit_order(
                symbol=symbol,
                qty=qty,
                side=side,
                type=order_type,
                time_in_force='day'
            )
            
            print(f"✅ Order placed: {side.upper()} {qty} {symbol}")
            return order
            
        except Exception as e:
            print(f"❌ Order failed: {e}")
            return None
    
    def get_current_price(self, symbol):
        """Get current price for a symbol with fallback"""
        # Try Alpaca first
        if self.api:
            try:
                barset = self.api.get_barset(symbol, 'minute', limit=1)
                if barset and symbol in barset and len(barset[symbol]) > 0:
                    return float(barset[symbol][0].c)
            except Exception as e:
                print(f"⚠️  Alpaca price fetch failed: {e}")
        
        # Fallback to Yahoo Finance
        try:
            ticker = yf.Ticker(symbol)
            data = ticker.history(period='1d')
            if not data.empty:
                price = float(data['Close'].iloc[-1])
                print(f"📊 Got price from Yahoo Finance: ${price:.2f}")
                return price
        except Exception as e:
            print(f"⚠️  Yahoo Finance price fetch failed: {e}")
        
        # Ultimate fallback - return a reasonable default for demo
        print("⚠️  Using simulated price for demo")
        if symbol == 'SPY':
            return 500.0  # Default SPY price
        elif symbol == 'AAPL':
            return 175.0
        elif symbol == 'RELIANCE.NS':
            return 2500.0
        else:
            return 100.0
    
    def get_positions(self):
        """Get current positions"""
        if not self.api:
            return []  # No positions in simulated mode
        
        try:
            positions = self.api.list_positions()
            return [{
                'symbol': p.symbol,
                'qty': float(p.qty),
                'market_value': float(p.market_value),
                'unrealized_pl': float(p.unrealized_pl)
            } for p in positions]
        except Exception as e:
            print(f"⚠️  Could not fetch positions: {e}")
            return []
    
    def close_all_positions(self):
        """Close all open positions (emergency only)"""
        if not self.api:
            print("📝 [SIMULATED] Would close all positions")
            return
        
        try:
            positions = self.api.list_positions()
            for position in positions:
                self.api.close_position(position.symbol)
                print(f"Closed {position.symbol} position")
        except Exception as e:
            print(f"⚠️  Error closing positions: {e}")


class SmartOrderRouter:
    """
    Smart order routing to minimize market impact
    """
    
    def __init__(self, broker):
        self.broker = broker
        
    def execute_stealth_trade(self, symbol, target_shares, current_shares, time_horizon=10):
        """
        Execute a trade over time to hide from adversaries
        
        Args:
            symbol: Stock to trade
            target_shares: Desired position
            current_shares: Current position
            time_horizon: Minutes to spread the trade over
        """
        shares_to_trade = target_shares - current_shares
        
        if abs(shares_to_trade) < 1:
            print("✅ Already at target position")
            return []
        
        # Get current price - with safety check
        current_price = self.broker.get_current_price(symbol)
        if current_price is None:
            print("⚠️  Cannot get current price, using default for demo")
            current_price = 500.0  # Default fallback
        
        # Split into smaller orders
        num_splits = min(time_horizon, 5)  # Max 5 splits
        shares_per_split = shares_to_trade / num_splits
        
        print(f"🎯 Stealth trading {abs(shares_to_trade)} shares over {num_splits} minutes")
        print(f"   Current price: ${current_price:.2f}")
        
        orders = []
        for i in range(num_splits):
            # Randomize size slightly (but ensure we don't go to zero)
            random_factor = 1 + 0.1 * np.random.randn()
            split_shares = int(shares_per_split * random_factor)
            
            # Ensure we trade at least 1 share if we need to trade
            if abs(split_shares) < 1:
                if shares_to_trade > 0:
                    split_shares = 1
                elif shares_to_trade < 0:
                    split_shares = -1
            
            side = 'buy' if split_shares > 0 else 'sell'
            
            # Calculate limit price with safety
            price_variation = 0.001 * np.random.randn()  # Small random variation
            limit_price = current_price * (1 + price_variation)
            limit_price = max(limit_price, 0.01)  # Ensure positive
            
            print(f"   ⏱️  Minute {i+1}: {'Buying' if side=='buy' else 'Selling'} {abs(split_shares)} shares @ ${limit_price:.2f}")
            
            order = self.broker.place_order(
                symbol=symbol,
                qty=abs(int(split_shares)),
                side=side,
                order_type='limit'
            )
            
            if order:
                orders.append(order)
            
            # Wait between orders (except after last)
            if i < num_splits - 1:
                print(f"   Waiting 1 minute before next trade...")
                time.sleep(60)  # Wait 1 minute
        
        return orders