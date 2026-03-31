# trading/kotak_neo_connector.py
"""
Kotak Neo API integration for live trading
Completely free alternative to Zerodha Kite
"""

import os
import json
import time
import logging
import pyotp
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Callable
import pandas as pd
import numpy as np
import threading
import queue

# Kotak Neo SDK
from neo_api_client import NeoAPI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class KotakNeoConnector:
    """
    Handles all Kotak Neo API interactions
    Completely free - no subscription fees
    """
    
    def __init__(
        self,
        consumer_key: str = "e43e2724-c425-43ba-9b6a-f8881570e12f",
        consumer_secret: str = None,
        mobile_number: str = "+919737785068",
        password: str = "Ds05052005@@",
        mpin: str = "050505",
        totp_secret: str = "25XYY2O5MOCPJW2R23S3TGF4QY",  # TOTP secret from Google Authenticator
        ucc: str = "X81IC",  # Unique Client Code from profile
        environment: str = 'uat',  # 'uat' for testing, 'prod' for live
        credentials_file: str = './config/kotak_credentials.json'
    ):
        """
        Initialize Kotak Neo connector
        
        Args:
            consumer_key: From Kotak Neo Trade API portal
            consumer_secret: From Kotak Neo Trade API portal
            mobile_number: Registered mobile number
            password: Login password
            mpin: MPIN for trading
            totp_secret: TOTP secret from Google Authenticator
            ucc: Unique Client Code from profile
            environment: 'uat' (testing) or 'prod' (live)
            credentials_file: Path to store credentials
        """
        self.consumer_key = consumer_key
        self.consumer_secret = consumer_secret
        self.mobile_number = mobile_number
        self.password = password
        self.mpin = mpin
        self.totp_secret = totp_secret
        self.ucc = ucc
        self.environment = environment
        self.credentials_file = credentials_file
        
        # Neo client
        self.client = None
        self.is_connected = False
        self.session_token = None
        self.sid = None
        self.server_id = None
        
        # Callbacks
        self.tick_callbacks = []
        
        # Data queue
        self.data_queue = queue.Queue()
        
        # Load credentials if file exists
        self._load_credentials()
        self._load_tokens()
        
    def _load_tokens(self):
        """Load saved session tokens"""
        token_file = './config/kotak_tokens.json'
        if os.path.exists(token_file):
            try:
                with open(token_file, 'r') as f:
                    tokens = json.load(f)
                
                # Check if tokens are still valid (less than 24 hours old)
                token_time = datetime.fromisoformat(tokens.get('timestamp', '2000-01-01'))
                if datetime.now() - token_time < timedelta(hours=23):
                    self.session_token = tokens.get('edit_token')
                    self.sid = tokens.get('edit_sid')
                    self.server_id = tokens.get('serverId')
                    logger.info("✅ Loaded saved tokens")
                    
                    # We'll let the login flow use these
                else:
                    logger.info("⏰ Saved tokens expired, will re-login")
            except Exception as e:
                logger.warning(f"Could not load saved tokens: {e}")



    def _load_credentials(self):
        """Load credentials from file"""
        if os.path.exists(self.credentials_file):
            with open(self.credentials_file, 'r') as f:
                creds = json.load(f)
                self.consumer_key = creds.get('consumer_key', self.consumer_key)
                self.consumer_secret = creds.get('consumer_secret', self.consumer_secret)
                self.mobile_number = creds.get('mobile_number', self.mobile_number)
                self.ucc = creds.get('ucc', self.ucc)
                self.totp_secret = creds.get('totp_secret', self.totp_secret)
                logger.info("✅ Credentials loaded from file")
    
    def _save_credentials(self):
        """Save credentials to file"""
        creds = {
            'consumer_key': self.consumer_key,
            'consumer_secret': self.consumer_secret,
            'mobile_number': self.mobile_number,
            'ucc': self.ucc,
            'totp_secret': self.totp_secret
        }
        with open(self.credentials_file, 'w') as f:
            json.dump(creds, f, indent=2)
        logger.info("✅ Credentials saved to file")
    
    def initialize_with_tokens(self) -> bool:
        """Initialize client with saved tokens"""
        if not self.session_token:
            return False
        
        try:
            logger.info("🔑 Initializing with saved tokens...")
            
            self.client = NeoAPI(
                consumer_key=self.consumer_key,
                environment=self.environment,
                access_token=self.session_token,  # Pass directly
                neo_fin_key="neotradeapi"
            )
            
            # Also set in configuration
            if hasattr(self.client.configuration, 'access_token'):
                self.client.configuration.access_token = self.session_token
            if hasattr(self.client.configuration, 'api_key'):
                self.client.configuration.api_key['access_token'] = self.session_token
            
            self.is_connected = True
            logger.info(f"✅ Initialized with saved tokens")
            
            # Test connection
            try:
                test_result = self.client.search_scrip(
                    exchange_segment="nse_cm",
                    symbol="RELIANCE"
                )
                logger.info(f"✅ Token validation successful")
                return True
            except Exception as e:
                logger.warning(f"Token validation failed: {e}")
                self.is_connected = False
                return False
                
        except Exception as e:
            logger.error(f"Failed to initialize with tokens: {e}")
            return False
        

    def login_with_password(self) -> bool:
        """Login using password + OTP (more reliable than TOTP)"""
        try:
            logger.info("🔐 Logging in with password + OTP...")
            
            # Initialize client
            self.client = NeoAPI(
                consumer_key=self.consumer_key,
                environment=self.environment,
                neo_fin_key="neotradeapi"
            )
            
            # Step 1: Login with password to get OTP
            logger.info("Step 1/2: Requesting OTP...")
            login_response = self.client.login(
                mobilenumber=self.mobile_number,
                password=self.password
            )
            logger.info(f"Login response: {login_response}")
            
            # Step 2: Ask user for OTP
            otp = input("📱 Enter OTP sent to your mobile: ")
            
            # Step 3: Complete 2FA with OTP
            logger.info("Step 2/2: Validating OTP...")
            session_response = self.client.session_2fa(OTP=otp)
            logger.info(f"Session response: {session_response}")
            
            # Check if login successful
            if hasattr(self.client.configuration, 'edit_token') and self.client.configuration.edit_token:
                self.session_token = self.client.configuration.edit_token
                self.sid = getattr(self.client.configuration, 'edit_sid', None)
                self.server_id = getattr(self.client.configuration, 'serverId', None)
                self.is_connected = True
                
                logger.info(f"✅ Login successful with password+OTP!")
                self._save_tokens()
                
                # Test the connection
                try:
                    test_result = self.client.search_scrip(
                        exchange_segment="nse_cm",
                        symbol="RELIANCE"
                    )
                    logger.info(f"✅ Test API call successful")
                except Exception as e:
                    logger.warning(f"Test API call failed: {e}")
                
                return True
            else:
                logger.error("❌ No edit_token received")
                return False
                
        except Exception as e:
            logger.error(f"❌ Password login failed: {e}")
            return False
        

    def _login_totp(self)->bool:
        """Login using TOTP (if MPIN method fails)"""
        
        self.client = NeoAPI(
            consumer_key=self.consumer_key,
            environment="prod",
            neo_fin_key="neotradeapi"
        )
        
        # Generate TOTP
        totp = pyotp.TOTP(self.totp_secret).now()
        logger.info(f"📱 Generated TOTP: {totp}")
        
        # Step 1: TOTP login
        logger.info("Step 1/2: TOTP login...")
        data_totp = self.client.totp_login(
            mobile_number=self.mobile_number,
            ucc=self.ucc,
            totp=totp
        )
        logger.debug(f"TOTP response: {data_totp}")
        
        # Check for errors in TOTP response
        if data_totp and 'error' in data_totp:
            logger.error(f"TOTP login failed: {data_totp['error']}")
            return False
        
        # Step 2: MPIN validation - THIS IS CRITICAL
        logger.info("Step 2/2: MPIN validation...")
        validate_response = self.client.totp_validate(mpin=self.mpin)
        logger.debug(f"Validate response: {validate_response}")
        
        # Check for errors in validation response
        if validate_response and 'error' in validate_response:
            logger.error(f"MPIN validation failed: {validate_response['error']}")
            return False
        
        # ===== CRITICAL: Wait for configuration to update =====
        time.sleep(2)
        
        # Check if configuration has edit_token
        if hasattr(self.client.configuration, 'edit_token') and self.client.configuration.edit_token:
            self.session_token = self.client.configuration.edit_token
            self.sid = getattr(self.client.configuration, 'edit_sid', None)
            self.server_id = getattr(self.client.configuration, 'hsServerId', None)

            
            if hasattr(self.client.configuration, 'bearer_token'):
                self.client.configuration.bearer_token = self.session_token
                logger.info("✅ Set bearer_token")
            
            if hasattr(self.client.configuration, 'access_token'):
                self.client.configuration.access_token = self.session_token
                logger.info("✅ Set access_token")
            
            # Also try to set via api_key if that's how it works
            if hasattr(self.client.configuration, 'api_key'):
                self.client.configuration.api_key = self.session_token


            self.is_connected = True

            logger.info(f"✅ Login successful with TOTP!")
            self._save_tokens()
            
            print(self.client.configuration)
            
            return True
        else:
            logger.error("❌ 2FA failed - no edit_token received in configuration")
            logger.error(f"Configuration attributes: {dir(self.client.configuration)}")
            return False
        


    def login(self) -> bool:
        """Login to Kotak Neo using TOTP authentication"""
        """Try multiple login methods"""
    
        # Try saved tokens first
        # if self.session_token:
        #     logger.info("🔑 Attempting login with saved tokens...")
        #     if self.initialize_with_tokens():
        #         return True
        #     else:
        #         logger.info("⚠️ Saved tokens failed")
        
        # Try TOTP (your existing code)
        logger.info("📱 Attempting TOTP login...")
        if self._login_totp():
            return True
        
        # Fallback to password + OTP
        logger.info("📞 Falling back to password + OTP login...")
        return self.login_with_password()
    
    
    def _save_tokens(self):
        """Save session tokens for future use"""
        try:
            token_file = './config/kotak_tokens.json'
            
            # Get tokens from client configuration
            tokens = {
                'edit_token': self.client.configuration.edit_token if hasattr(self.client.configuration, 'edit_token') else None,
                'edit_sid': self.client.configuration.edit_sid if hasattr(self.client.configuration, 'edit_sid') else None,
                'serverId': self.client.configuration.hsServerId if hasattr(self.client.configuration, 'hsServerId') else None,
                'consumer_key': self.consumer_key,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(token_file, 'w') as f:
                json.dump(tokens, f, indent=2)
            logger.info("✅ Tokens saved for future sessions")
        except Exception as e:
            logger.error(f"Failed to save tokens: {e}")


    def login_with_otp(self) -> bool:
        """
        Alternative login method using OTP (if TOTP not set up)
        """
        try:
            self.client = NeoAPI(
                consumer_key=self.consumer_key,
                # consumer_secret=self.consumer_secret,
                environment=self.environment,
                neo_fin_key="neotradeapi"
            )
            
            # Initial login to get OTP
            self.client.login(
                mobilenumber=self.mobile_number,
                password=self.password
            )
            
            # Ask for OTP
            otp = input("Enter OTP sent to your mobile: ")
            
            # Complete 2FA
            self.client.session_2fa(OTP=otp)
            
            self.is_connected = True
            logger.info("✅ Login successful!")
            return True
            
        except Exception as e:
            logger.error(f"❌ Login failed: {e}")
            return False
    
    def get_instruments(self, exchange_segment: str = 'nse_cm') -> List[Dict]:
        """
        Get all instruments for an exchange segment
        
        Args:
            exchange_segment: 'nse_cm', 'bse_cm', 'nse_fo', 'bse_fo', 'cde_fo', 'mcx_fo'
        """
        if not self.is_connected:
            logger.error("Not connected. Call login() first.")
            return []
        
        try:
            # Download scrip master
            self.client.scrip_master(exchange_segment=exchange_segment)
            
            # Search for scrips
            # Note: You'll need to parse the CSV file or use search_scrip
            # For now, we'll return empty list - you'll need to implement CSV parsing
            return []
            
        except Exception as e:
            logger.error(f"Failed to get instruments: {e}")
            return []
    
    def search_scrip(
        self,
        exchange_segment: str,
        symbol: str = None,
        expiry: str = None,
        option_type: str = None,
        strike_price: str = None
    ) -> List[Dict]:
        """
        Search for scrip details
        
        Args:
            exchange_segment: 'nse_cm', 'bse_cm', 'nse_fo', etc.
            symbol: Trading symbol (e.g., 'RELIANCE')
            expiry: Expiry date (for options)
            option_type: 'CE' or 'PE'
            strike_price: Strike price
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            
            result = self.client.search_scrip(
                exchange_segment=exchange_segment,
                symbol=symbol
                # expiry=expiry,
                # option_type=option_type,
                # strike_price=strike_price
            )
            
            return result
        except Exception as e:
            logger.error(f"Search failed: {e}")
            return []
    
    def get_ltp(self, symbol: str, exchange_segment: str = "nse_cm") -> float:
        """Get last traded price"""
        if not self.is_connected:
            logger.error("Not connected")
            return None
        
        try:
            print(f"🔍 Searching for {symbol} in {exchange_segment}...")
            scrips = self.search_scrip(exchange_segment=exchange_segment, symbol=symbol)
            
            # if(symbol == "NIFTY" or symbol == "BANKNIFTY"):
            #     print(f"Search results: {scrips}")

            if not scrips or len(scrips) == 0:
                logger.error(f"Symbol {symbol} not found")
                return None
            
            selected_scrip = None
            for scrip in scrips:
                pTrdSymbol = scrip.get('pTrdSymbol', '')
                if 'EQ' in pTrdSymbol or 'EQUITY' in pTrdSymbol:
                    selected_scrip = scrip
                    break
            
            if not selected_scrip and len(scrips) > 0:
                selected_scrip = scrips[0]
            # Get first matching scrip
            scrip = selected_scrip
            instrument_token = scrip.get('pSymbol')  # Adjust based on acstual response structure
            instrument_token = "" + str(instrument_token) + "" # Ensure it's a string
            

            # Get quote
            instrument_tokens = [{
                "instrument_token": instrument_token,
                "exchange_segment": exchange_segment
            }]
            
            quote = self.client.quotes(
                instrument_tokens=instrument_tokens,
                quote_type="ltp"
            )

            print(f"Quote response: {quote}")

            # Parse response correctly
            if quote and 'message' not in quote:
                ltp = float(quote[0]['ltp'])
                logger.info(f"✅ {symbol}: ₹{ltp:.2f}")
                return ltp
            else:
                logger.error(f"Unexpected quote response: {quote}")
                return None
                
        except Exception as e:
            logger.error(f"❌ Failed to get LTP: {e}")
            return None
        

    def get_option_chain(
        self,
        symbol: str,
        expiry_date: str = None,
        exchange_segment: str = 'nse_fo'
    ) -> List[Dict]:
        """
        Get option chain for a symbol
        
        Args:
            symbol: Underlying symbol (e.g., 'NIFTY', 'BANKNIFTY', 'RELIANCE')
            expiry_date: Expiry date (DDMMMYYYY format, e.g., '28MAR2024')
            exchange_segment: 'nse_fo' for index options, 'cde_fo' for stock options
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            # Search for all options with this symbol
            options = self.search_scrip(
                exchange_segment=exchange_segment,
                symbol=symbol,
                expiry=expiry_date
            )
            
            # Filter and format
            formatted_options = []
            for opt in options:
                formatted_options.append({
                    'token': opt.get('instrument_token'),
                    'symbol': opt.get('trading_symbol'),
                    'strike': float(opt.get('strike_price', 0)),
                    'expiry': opt.get('expiry'),
                    'type': opt.get('option_type'),  # 'CE' or 'PE'
                    'lot_size': int(opt.get('lot_size', 1)),
                    'exchange_segment': exchange_segment
                })
            
            return formatted_options
            
        except Exception as e:
            logger.error(f"Failed to get option chain: {e}")
            return []
    
    def place_order(
        self,
        symbol: str,
        quantity: int,
        transaction_type: str,  # 'B' for Buy, 'S' for Sell
        order_type: str = 'MKT',  # 'L' for Limit, 'MKT' for Market, 'SL' for Stop Loss, 'SL-M' for Stop Loss Market
        price: float = 0,
        trigger_price: float = 0,
        exchange_segment: str = 'nse_cm',
        product: str = 'MIS',  # 'MIS' for intraday, 'NRML' for delivery, 'CNC' for cash
        validity: str = 'DAY'  # 'DAY', 'IOC', 'GTC'
    ) -> Dict:
        """
        Place an order
        
        Args:
            symbol: Trading symbol
            quantity: Number of shares/contracts
            transaction_type: 'B' (Buy) or 'S' (Sell)
            order_type: 'L', 'MKT', 'SL', 'SL-M'
            price: Limit price (for LIMIT orders)
            trigger_price: Trigger price (for SL orders)
            exchange_segment: Exchange segment
            product: Product type
            validity: Order validity
            
        Returns:
            Order response dictionary
        """
        if not self.is_connected:
            logger.error("Not connected")
            return None
        
        try:
            # First get scrip details
            scrips = self.search_scrip(exchange_segment=exchange_segment, symbol=symbol)
            
            if not scrips or len(scrips) == 0:
                logger.error(f"Symbol {symbol} not found")
                return None
            
            scrip = scrips[0]
            trading_symbol = scrip.get('trading_symbol')
            
            # Place order
            order_response = self.client.place_order(
                exchange_segment=exchange_segment,
                product=product,
                price=str(price),
                order_type=order_type,
                quantity=str(quantity),
                validity=validity,
                trading_symbol=trading_symbol,
                transaction_type=transaction_type,
                amo="NO",
                disclosed_quantity="0",
                market_protection="0",
                pf="N",
                trigger_price=str(trigger_price),
                tag="MARL_HEDGE"
            )
            
            logger.info(f"✅ Order placed: {transaction_type} {quantity} {symbol}")
            
            return {
                'order_id': order_response.get('norenordno'),
                'symbol': symbol,
                'quantity': quantity,
                'transaction_type': transaction_type,
                'price': price,
                'status': 'pending'
            }
            
        except Exception as e:
            logger.error(f"❌ Order failed: {e}")
            return None
    
    def modify_order(
        self,
        order_id: str,
        price: float,
        quantity: int,
        trigger_price: float = 0,
        order_type: str = 'L',
        validity: str = 'DAY'
    ) -> bool:
        """
        Modify an existing order
        """
        if not self.is_connected:
            logger.error("Not connected")
            return False
        
        try:
            self.client.modify_order(
                order_id=order_id,
                price=str(price),
                quantity=str(quantity),
                disclosed_quantity="0",
                trigger_price=str(trigger_price),
                validity=validity,
                order_type=order_type
            )
            logger.info(f"✅ Order modified: {order_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Modify failed: {e}")
            return False
    
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel an order
        """
        if not self.is_connected:
            logger.error("Not connected")
            return False
        
        try:
            self.client.cancel_order(order_id=order_id)
            logger.info(f"✅ Order cancelled: {order_id}")
            return True
        except Exception as e:
            logger.error(f"❌ Cancel failed: {e}")
            return False
    
    def get_positions(self) -> List[Dict]:
        """
        Get current positions
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            positions = self.client.positions()
            return positions
        except Exception as e:
            logger.error(f"Failed to get positions: {e}")
            return []
    
    def get_holdings(self) -> List[Dict]:
        """
        Get portfolio holdings
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            holdings = self.client.holdings()
            return holdings
        except Exception as e:
            logger.error(f"Failed to get holdings: {e}")
            return []
    
    def get_limits(self) -> Dict:
        """
        Get account limits
        """
        if not self.is_connected:
            logger.error("Not connected")
            return {}
        
        try:
            limits = self.client.limits()
            return limits
        except Exception as e:
            logger.error(f"Failed to get limits: {e}")
            return {}
    
    def get_order_book(self) -> List[Dict]:
        """
        Get order book
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            orders = self.client.order_report()
            return orders
        except Exception as e:
            logger.error(f"Failed to get order book: {e}")
            return []
    
    def get_trade_book(self) -> List[Dict]:
        """
        Get trade book
        """
        if not self.is_connected:
            logger.error("Not connected")
            return []
        
        try:
            trades = self.client.trade_report()
            return trades
        except Exception as e:
            logger.error(f"Failed to get trade book: {e}")
            return []
    
    def start_websocket(
        self,
        tokens: List[Dict],
        callback: Callable,
        is_index: bool = False,
        is_depth: bool = False
    ):
        """
        Start WebSocket connection for real-time ticks
        
        Args:
            tokens: List of [{"instrument_token": "", "exchange_segment": ""}]
            callback: Function to call on each tick
            is_index: True for index scrips
            is_depth: True for market depth
        """
        if not self.is_connected:
            logger.error("Not connected")
            return
        
        def on_message(message):
            """Handle incoming WebSocket messages"""
            callback(message)
        
        def on_error(error):
            logger.error(f"WebSocket error: {error}")
        
        def on_close(message):
            logger.info("WebSocket closed")
        
        def on_open(message):
            logger.info("WebSocket opened")
            # Subscribe to tokens
            self.client.subscribe(
                instrument_tokens=tokens,
                isIndex=is_index,
                isDepth=is_depth
            )
        
        # Set callbacks
        self.client.on_message = on_message
        self.client.on_error = on_error
        self.client.on_close = on_close
        self.client.on_open = on_open
        
        logger.info(f"✅ WebSocket started, subscribed to {len(tokens)} tokens")
    
    def logout(self):
        """Logout and close session"""
        if self.client:
            try:
                self.client.logout()
                self.is_connected = False
                logger.info("✅ Logged out")
            except Exception as e:
                logger.error(f"Logout failed: {e}")


class KotakNeoPaperTrading:
    """
    Paper trading wrapper for Kotak Neo
    Simulates trading without real money
    """
    
    def __init__(self, real_connector: KotakNeoConnector = None):
        self.real = real_connector
        self.positions = {}
        self.orders = []
        self.cash = 1000000  # ₹10L virtual money
        self.prices = {}
        
    def search_scrip(self, exchange_segment: str, symbol: str , expiry: str = None) -> List[Dict]:
        if self.real and self.real.is_connected:
            try:
                return self.real.search_scrip(exchange_segment=exchange_segment,symbol=symbol, expiry=expiry)
            except:
                pass
        
        return None


    def get_ltp(self, symbol: str, exchange_segment: str = 'nse_cm') -> float:
        """Get simulated LTP"""
        if self.real and self.real.is_connected:
            # Try to get real price
            try:
                return self.real.get_ltp(symbol, exchange_segment)
            except:
                pass
        
        # Simulated price
        base_prices = {
            'RELIANCE': 2450, 'TCS': 3450, 'HDFC': 1650,
            'INFY': 1450, 'NIFTY': 22500, 'BANKNIFTY': 48000
        }
        base = base_prices.get(symbol, 1000)
        
        # Add random walk
        if symbol in self.prices:
            change = np.random.randn() * base * 0.001
            price = self.prices[symbol] + change
        else:
            price = base
        
        self.prices[symbol] = price
        return price
    
    def place_order(
        self,
        symbol: str,
        quantity: int,
        transaction_type: str,
        order_type: str = 'MKT',
        price: float = 0,
        **kwargs
    ) -> Dict:
        """Place simulated order"""
        current_price = self.get_ltp(symbol)
        
        if order_type == 'MKT':
            execution_price = current_price
        else:
            execution_price = price
        
        # Check if we have enough cash
        cost = quantity * execution_price
        if transaction_type == 'B' and cost > self.cash:
            return {'status': 'rejected', 'reason': 'insufficient funds'}
        
        # Update position
        if symbol not in self.positions:
            self.positions[symbol] = 0
        
        if transaction_type == 'B':
            self.positions[symbol] += quantity
            self.cash -= cost
        else:
            self.positions[symbol] -= quantity
            self.cash += cost
        
        order = {
            'order_id': f"PAPER_{len(self.orders)}",
            'symbol': symbol,
            'quantity': quantity,
            'transaction_type': transaction_type,
            'price': execution_price,
            'status': 'complete',
            'timestamp': datetime.now().isoformat()
        }
        
        self.orders.append(order)
        return order

