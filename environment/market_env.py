import numpy as np
import gym
from gym import spaces
from scipy.stats import norm
import math

class NeuralHedgingEnv(gym.Env):
    """
    Enhanced MARL Hedging Environment with:
    - Neural network-learnable Greeks
    - Realistic volatility dynamics
    - Adversarial interaction
    - Market microstructure effects
    - Stealth metrics
    """
    
    def __init__(self, mode='passive', use_realistic_volatility=True):
        super(NeuralHedgingEnv, self).__init__()
        
        # ========== ENHANCED STATE SPACE (20 dimensions) ==========
        # [0]  price
        # [1]  delta (neural/BS)
        # [2]  gamma
        # [3]  vega
        # [4]  theta
        # [5]  time_to_maturity
        # [6]  volatility (current)
        # [7]  volatility_regime (encoded)
        # [8]  volatility_trend
        # [9]  interest_rate
        # [10] spot_price
        # [11] strike_price
        # [12] inventory
        # [13] cash_balance
        # [14] order_imbalance
        # [15] market_momentum
        # [16] adv_activity_score
        # [17] stealth_score
        # [18] hedging_error
        # [19] days_to_expiry
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(20,))
        
        # Action space: hedge position (continuous, scaled)
        self.action_space = spaces.Box(low=-2.0, high=2.0, shape=(1,))
        
        # ========== ENHANCED ENVIRONMENT PARAMETERS ==========
        self.max_steps = 252  # One trading year
        self.current_step = 0
        
        # Option parameters
        self.S0 = 100.0
        self.K = 100.0
        self.T = 1.0
        self.r = 0.05
        self.base_sigma = 0.20  # Base volatility
        
        # ========== REALISTIC VOLATILITY PARAMETERS ==========
        self.vol_regime = 'normal'  # 'low', 'normal', 'high'
        self.regime_vols = {
            'low': 0.15,      # 15% annualized
            'normal': 0.20,   # 20% annualized
            'high': 0.35      # 35% annualized
        }
        self.regime_probabilities = [0.2, 0.6, 0.2]  # low, normal, high
        
        # Volatility clustering (GARCH-like)
        self.vol_persistence = 0.95
        self.vol_history = []
        
        # Jump parameters
        self.jump_probability = 0.01  # 1% chance of jump per day
        self.jump_sizes = [-0.03, -0.02, -0.01, 0.01, 0.02, 0.03]
        self.jump_probs = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1]
        
        # Leverage effect: volatility increases after negative returns
        self.leverage_effect = 1.5
        
        # ========== MARKET MICROSTRUCTURE PARAMETERS ==========
        self.price_impact = 0.001  # Base price impact per unit traded
        self.transaction_cost = 0.0005  # 5 basis points
        self.spread = 0.01  # Bid-ask spread percentage
        
        # Order book simulation
        self.order_book_depth = 10
        self.bid_volume = np.random.poisson(100, self.order_book_depth)
        self.ask_volume = np.random.poisson(100, self.order_book_depth)
        
        # ========== STATE VARIABLES ==========
        self.price = self.S0
        self.delta = 0.0
        self.gamma = 0.0
        self.vega = 0.0
        self.theta = 0.0
        self.time_to_maturity = self.T
        self.volatility = self.base_sigma
        self.interest_rate = self.r
        self.spot_price = self.S0
        self.strike_price = self.K
        self.inventory = 0.0
        self.cash_balance = 0.0
        
        # Enhanced state tracking
        self.price_history = []
        self.trade_history = []
        self.vol_history = []
        self.order_imbalance = 0.0
        self.market_momentum = 0.0
        self.adv_activity_score = 0.0
        self.stealth_score = 1.0  # 1 = completely stealthy, 0 = completely exposed
        self.hedging_error = 0.0
        
        # Mode
        self.mode = mode  # 'passive' or 'adversarial'
        
        # Initialize Greeks
        self._calculate_greeks()
    
    def _calculate_greeks(self, use_neural=True):
        """
        Calculate Greeks - can use Black-Scholes or be overridden by neural network
        In practice, this would be replaced by your neural pricer
        """
        if self.time_to_maturity <= 1e-6:
            self.delta = 1.0 if self.price > self.K else 0.0
            self.gamma = 0.0
            self.vega = 0.0
            self.theta = 0.0
            return
        
        S = self.price
        K = self.K
        T = max(self.time_to_maturity, 1e-6)
        r = self.r
        sigma = self.volatility
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        if use_neural:
            # In reality, these would come from your neural network
            # Here we add some "neural noise" to simulate learning from data
            neural_noise = 0.05 * np.random.randn()
            self.delta = norm.cdf(d1 + neural_noise)
            self.gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T)) * (1 + 0.1 * np.random.randn())
            self.vega = S * norm.pdf(d1) * math.sqrt(T) / 100 * (1 + 0.1 * np.random.randn())
        else:
            # Black-Scholes
            self.delta = norm.cdf(d1)
            self.gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
            self.vega = S * norm.pdf(d1) * math.sqrt(T) / 100
        
        # Theta (always calculated the same)
        self.theta = (-(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T)) 
                     - r * K * math.exp(-r * T) * norm.cdf(d2)) / 365
    
    def _update_volatility(self):
        """
        Realistic volatility dynamics with:
        - Regime switching
        - Clustering
        - Leverage effect
        """
        # Regime switch with small probability
        if np.random.random() < 0.02:  # 2% chance of regime change
            self.vol_regime = np.random.choice(
                ['low', 'normal', 'high'],
                p=self.regime_probabilities
            )
        
        # Base volatility from regime
        base_vol = self.regime_vols[self.vol_regime]
        
        # GARCH-like persistence
        if len(self.vol_history) > 0:
            # Volatility clusters
            persistence = self.vol_persistence * (self.vol_history[-1] / base_vol)
            random_shock = (1 - self.vol_persistence) * np.random.randn() * 0.1
            self.volatility = base_vol * (persistence + random_shock)
        else:
            self.volatility = base_vol
        
        # Leverage effect: vol increases after negative returns
        if len(self.price_history) >= 2:
            last_return = (self.price_history[-1] - self.price_history[-2]) / self.price_history[-2]
            if last_return < -0.01:  # Big down move
                self.volatility *= self.leverage_effect
        
        # Ensure positive and reasonable
        self.volatility = np.clip(self.volatility, 0.05, 0.80)
        self.vol_history.append(self.volatility)
        
        return self.volatility
    
    def _generate_return(self):
        """
        Generate realistic daily returns
        """
        # Update volatility first
        vol = self._update_volatility()
        daily_vol = vol / np.sqrt(252)
        
        # Base return with momentum
        momentum_effect = 0.1 * self.market_momentum if hasattr(self, 'market_momentum') else 0
        base_return = np.random.randn() * daily_vol + momentum_effect * daily_vol
        
        # Add jumps
        if np.random.random() < self.jump_probability:
            jump = np.random.choice(self.jump_sizes, p=self.jump_probs)
            base_return += jump
            
            # Jumps cause volatility spike
            self.volatility *= 1.3
        
        return base_return
    
    def _update_order_book(self, trade_size):
        """
    Simulate order book dynamics
        """
        # Update bid/ask based on recent trades
        if trade_size > 0:  # Buying
            self.ask_volume = np.roll(self.ask_volume, -1)
            self.ask_volume[-1] = np.random.poisson(100 * (1 - abs(trade_size)/10))
        elif trade_size < 0:  # Selling
            self.bid_volume = np.roll(self.bid_volume, -1)
            self.bid_volume[-1] = np.random.poisson(100 * (1 - abs(trade_size)/10))
        
        # Calculate order imbalance
        total_bid = np.sum(self.bid_volume)
        total_ask = np.sum(self.ask_volume)
        self.order_imbalance = (total_bid - total_ask) / (total_bid + total_ask + 1e-8)
    
    def _calculate_stealth_score(self, trade_size):
        """
        Calculate how "stealthy" the trade is
        Lower score = more detectable
        """
        if len(self.trade_history) < 5:
            return 1.0
        
        recent_trades = self.trade_history[-5:]
        
        # Detect patterns
        trade_consistency = np.std(recent_trades) / (np.mean(np.abs(recent_trades)) + 1e-8)
        trade_autocorrelation = np.corrcoef(recent_trades[:-1], recent_trades[1:])[0,1] if len(recent_trades) > 2 else 0
        
        # Size relative to market
        relative_size = abs(trade_size) / (np.mean(self.bid_volume) + 1e-8)
        
        # Stealth score (higher is better)
        stealth = 1.0 - (0.3 * (1 - trade_consistency) + 0.3 * abs(trade_autocorrelation) + 0.4 * min(relative_size, 1))
        
        return np.clip(stealth, 0, 1)
    
    def reset(self):
        """Reset environment with realistic initial conditions"""
        self.current_step = 0
        
        # Randomize initial conditions based on historical patterns
        self.price = self.S0 * (1 + 0.02 * np.random.randn())
        self.time_to_maturity = self.T
        
        # Random volatility regime
        self.vol_regime = np.random.choice(['low', 'normal', 'high'], p=self.regime_probabilities)
        self.volatility = self.regime_vols[self.vol_regime] * (1 + 0.1 * np.random.randn())
        
        self.interest_rate = max(0, self.r + 0.01 * np.random.randn())
        self.spot_price = self.price
        self.strike_price = self.K
        self.inventory = 0.0
        self.cash_balance = 0.0
        
        # Reset tracking variables
        self.price_history = [self.price]
        self.trade_history = []
        self.vol_history = [self.volatility]
        self.order_imbalance = 0.0
        self.market_momentum = 0.0
        self.adv_activity_score = 0.0
        self.stealth_score = 1.0
        
        # Initialize Greeks
        self._calculate_greeks()
        self.hedging_error = abs(self.inventory - self.delta)
        
        return self._get_state()
    
    def _get_state(self):
        """Build enhanced state vector"""
        # Volatility regime one-hot encoding
        regime_encoding = {
            'low': [1, 0, 0],
            'normal': [0, 1, 0],
            'high': [0, 0, 1]
        }
        regime_features = regime_encoding[self.vol_regime]
        
        # Volatility trend
        if len(self.vol_history) >= 5:
            vol_trend = (self.vol_history[-1] - self.vol_history[-5]) / self.vol_history[-5]
        else:
            vol_trend = 0
        
        # Market momentum (5-day return)
        if len(self.price_history) >= 5:
            self.market_momentum = (self.price_history[-1] - self.price_history[-5]) / self.price_history[-5]
        else:
            self.market_momentum = 0
        
        # Days to expiry (rounded)
        days_to_expiry = max(0, int(self.time_to_maturity * 365))
        
        state = np.array([
            self.price / 100,                    # [0] Normalized price
            self.delta,                           # [1] Delta
            self.gamma * 100,                      # [2] Gamma (scaled)
            self.vega,                             # [3] Vega
            self.theta * 1000,                     # [4] Theta (scaled)
            self.time_to_maturity,                 # [5] Time to maturity
            self.volatility,                        # [6] Current volatility
            *regime_features,                       # [7-9] Vol regime (3 features)
            vol_trend,                              # [10] Volatility trend
            self.interest_rate,                     # [11] Interest rate
            self.spot_price / 100,                  # [12] Spot price
            self.strike_price / 100,                 # [13] Strike price
            self.inventory / 10,                     # [14] Inventory (scaled)
            self.cash_balance / 10000,               # [15] Cash balance (scaled)
            self.order_imbalance,                    # [16] Order imbalance
            self.market_momentum,                    # [17] Market momentum
            self.adv_activity_score,                 # [18] Adversary activity
            self.stealth_score,                       # [19] Stealth score
        ], dtype=np.float32)
        
        return state
    
    def step(self, hedger_action, adversary_action=0):
        """
        Execute one step with optional adversary
        """
        self.current_step += 1
        
        # Ensure action is within bounds
        hedger_action = np.clip(hedger_action, -2.0, 2.0)[0]
        
        # ========== 1. PRICE IMPACT FROM HEDGER ==========
        # Larger trades have disproportionate impact
        price_impact = self.price_impact * hedger_action * (1 + 0.5 * abs(hedger_action))
        
        # Bid-ask spread cost
        spread_cost = self.spread * abs(hedger_action) * self.price / 2
        
        # Update price with hedger impact
        self.price *= (1 + price_impact)
        
        # ========== 2. ADVERSARY IMPACT ==========
        if self.mode == 'adversarial' and adversary_action != 0:
            # Adversary trades with slightly less impact (they're trying to be stealthy too)
            adv_impact = self.price_impact * adversary_action * 0.7
            self.price *= (1 + adv_impact)
            
            # Update adversary activity score
            self.adv_activity_score = 0.9 * self.adv_activity_score + 0.1 * abs(adversary_action)
        else:
            self.adv_activity_score *= 0.95  # Decay
        
        # ========== 3. MARKET DYNAMICS ==========
        # Generate realistic return
        market_return = self._generate_return()
        self.price *= np.exp(market_return)
        
        # Update time
        dt = 1/252
        self.time_to_maturity = max(0, self.time_to_maturity - dt)
        
        # ========== 4. EXECUTE HEDGE ==========
        trade_size = hedger_action - self.inventory
        self.trade_history.append(trade_size)
        
        # Update order book
        self._update_order_book(trade_size)
        
        # Update inventory and cash
        self.inventory = hedger_action
        execution_price = self.price * (1 + self.spread/2 * np.sign(trade_size))
        self.cash_balance -= trade_size * execution_price + spread_cost * self.price
        
        # ========== 5. UPDATE GREEKS ==========
        self._calculate_greeks(use_neural=True)  # Using "neural" Greeks
        
        # ========== 6. CALCULATE STEALTH SCORE ==========
        self.stealth_score = 0.9 * self.stealth_score + 0.1 * self._calculate_stealth_score(trade_size)
        
        # ========== 7. CALCULATE REWARD COMPONENTS ==========
        # Hedging error (gamma-weighted)
        self.hedging_error = abs(self.inventory - self.delta) * (1 + 0.5 * abs(self.gamma))
        
        # Transaction costs (including spread and impact)
        transaction_cost = abs(trade_size) * self.transaction_cost * self.price
        spread_paid = abs(trade_size) * self.spread * self.price / 2
        
        # Market impact cost (quadratic for large trades)
        impact_cost = self.price_impact * abs(trade_size)**1.5 * self.price
        
        # Adversary penalty
        adversary_penalty = abs(adversary_action) * self.price * 0.1
        
        # Stealth bonus - reward for being unpredictable
        stealth_bonus = 0.1 * self.stealth_score
        
        # Portfolio value change (for PnL)
        option_value = self._calculate_option_value()
        portfolio_value = -option_value + self.inventory * self.price + self.cash_balance
        
        if self.current_step == 1:
            self.initial_portfolio = portfolio_value
        
        pnl = portfolio_value - self.initial_portfolio if hasattr(self, 'initial_portfolio') else 0
        
        # Total reward (negative because we minimize cost/risk)
        reward = (
            -self.hedging_error          # Risk penalty
            - transaction_cost            # Transaction cost
            - spread_paid                 # Spread cost
            - impact_cost                  # Market impact
            - adversary_penalty            # Adversary damage
            + stealth_bonus                # Stealth bonus
            + 0.01 * pnl                   # Small PnL incentive
        )
        
        # Track history
        self.price_history.append(self.price)
        if len(self.price_history) > 50:
            self.price_history.pop(0)
        if len(self.trade_history) > 50:
            self.trade_history.pop(0)
        if len(self.vol_history) > 50:
            self.vol_history.pop(0)
        
        # Check if done
        done = self.current_step >= self.max_steps or self.time_to_maturity <= 1e-6
        
        # Additional info for analysis
        info = {
            'step': self.current_step,
            'hedge_error': self.hedging_error,
            'transaction_cost': transaction_cost,
            'spread_paid': spread_paid,
            'impact_cost': impact_cost,
            'inventory': self.inventory,
            'delta': self.delta,
            'gamma': self.gamma,
            'stealth': self.stealth_score,
            'adversary_activity': self.adv_activity_score,
            'volatility': self.volatility,
            'pnl': pnl,
            'portfolio_value': portfolio_value,
            'option_value': option_value
        }
        
        return self._get_state(), reward, done, info
    
    def _calculate_option_value(self):
        """Calculate current option value (for PnL tracking)"""
        if self.time_to_maturity <= 1e-6:
            return max(0, self.price - self.K)
        
        S = self.price
        K = self.K
        T = self.time_to_maturity
        r = self.r
        sigma = self.volatility
        
        d1 = (math.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        
        call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        
        return call_price
    
    def render(self, mode='human'):
        """Enhanced rendering with more information"""
        print(f"\n=== Step {self.current_step} ===")
        print(f"Price: {self.price:.2f} | Delta: {self.delta:.4f} | Gamma: {self.gamma:.4f}")
        print(f"Inventory: {self.inventory:.4f} | Hedge Error: {self.hedging_error:.4f}")
        print(f"Volatility: {self.volatility:.3f} ({self.vol_regime})")
        print(f"Stealth: {self.stealth_score:.3f} | Adversary: {self.adv_activity_score:.3f}")
        print(f"Time to Maturity: {self.time_to_maturity:.3f}")
        
        if mode == 'detailed':
            print(f"Cash: {self.cash_balance:.2f}")
            print(f"Order Imbalance: {self.order_imbalance:.3f}")
            print(f"Momentum: {self.market_momentum:.4f}")

# ========== ADDITIONAL UTILITY FUNCTIONS ==========

def test_environment():
    """Quick test to verify environment works"""
    env = NeuralHedgingEnv(mode='adversarial')
    
    # Test reset
    state = env.reset()
    print(f"Initial state shape: {state.shape}")
    print(f"Initial state: {state[:6]}...")  # First 6 components
    
    # Test steps with random actions
    total_reward = 0
    for i in range(10):
        # Random actions for hedger and adversary
        hedger_action = np.random.uniform(-2, 2, size=(1,))
        adversary_action = np.random.uniform(-1, 1) if np.random.random() > 0.5 else 0
        
        next_state, reward, done, info = env.step(hedger_action, adversary_action)
        total_reward += reward
        
        print(f"Step {i+1}: Reward={reward:.4f}, Total={total_reward:.4f}")
        
        if done:
            break
    
    print(f"\nTest completed. Final reward: {total_reward:.4f}")
    return env

if __name__ == "__main__":
    # Test the environment
    env = test_environment()
    
    # Show detailed render
    env.render(mode='detailed')