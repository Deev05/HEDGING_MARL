# test_marl.py
"""
Test script to verify MARL components
"""

import sys
import numpy as np
import torch

print("="*70)
print("Phase 3: MARL Module Test")
print("="*70)

# Test 1: Import modules
print("\n[1/5] Testing imports...")
try:
    from marl_core import PPONetwork, CentralizedCritic, ReplayBuffer
    from marl_agents import HedgerAgent, MarketMakerAgent, AdversaryAgent
    from marl_environment import MARLEnvironment
    from mappo_trainer import MAPPOTrainer
    print("✅ All imports successful")
except ImportError as e:
    print(f"❌ Import failed: {e}")
    sys.exit(1)

# Test 2: Agent creation
print("\n[2/5] Testing agent creation...")
try:
    hedger = HedgerAgent(state_dim=20, action_dim=1)
    mm = MarketMakerAgent(state_dim=10, action_dim=2)
    adv = AdversaryAgent(state_dim=15, action_dim=1)
    
    print(f"✅ Agents created:")
    print(f"   • Hedger: {hedger.name}")
    print(f"   • Market Maker: {mm.name}")
    print(f"   • Adversary: {adv.name}")
except Exception as e:
    print(f"❌ Agent creation failed: {e}")

# Test 3: Agent actions
print("\n[3/5] Testing agent actions...")
try:
    # Test states
    state_hedger = np.random.randn(20)
    state_mm = np.random.randn(10)
    state_adv = np.random.randn(15)
    
    # Get actions
    action_h, log_prob_h, value_h = hedger.act(state_hedger)
    action_mm, log_prob_mm, value_mm = mm.act(state_mm, fair_price=100)
    action_adv, log_prob_adv, value_adv, detection = adv.act(state_adv, [])
    
    print(f"✅ Agent actions:")
    print(f"   • Hedger: {action_h:.3f} (log_prob: {log_prob_h:.3f}, value: {value_h:.3f})")
    print(f"   • MM: bid={action_mm[0]:.3f}, ask={action_mm[1]:.3f}")
    print(f"   • Adversary: {action_adv:.3f} (detection: {detection:.3f})")
except Exception as e:
    print(f"❌ Agent actions failed: {e}")

# Test 4: Centralized critic
print("\n[4/5] Testing centralized critic...")
try:
    critic = CentralizedCritic(num_agents=3, obs_dim=20, action_dim=1)
    
    # Batch of data
    batch_size = 32
    all_obs = torch.randn(batch_size, 3, 20)
    all_actions = torch.randn(batch_size, 3, 1)
    
    values = critic(all_obs, all_actions)
    
    print(f"✅ Centralized critic works:")
    print(f"   • Input shapes: obs {all_obs.shape}, actions {all_actions.shape}")
    print(f"   • Output values: {values.shape}")
except Exception as e:
    print(f"❌ Centralized critic failed: {e}")

# Test 5: Replay buffer
print("\n[5/5] Testing replay buffer...")
try:
    buffer = ReplayBuffer(capacity=1000)
    
    # Push some transitions
    for i in range(100):
        buffer.push(
            states={'hedger': np.random.randn(20), 'market_maker': np.random.randn(10), 'adversary': np.random.randn(15)},
            actions={'hedger': np.random.randn(1), 'market_maker': np.random.randn(2), 'adversary': np.random.randn(1)},
            rewards={'hedger': np.random.randn(), 'market_maker': np.random.randn(), 'adversary': np.random.randn()},
            next_states={'hedger': np.random.randn(20), 'market_maker': np.random.randn(10), 'adversary': np.random.randn(15)},
            dones=False
        )
    
    # Sample
    batch = buffer.sample(32)
    
    print(f"✅ Replay buffer works:")
    print(f"   • Buffer size: {len(buffer)}")
    print(f"   • Batch size: {len(batch)}")
    print(f"   • Sample keys: {batch[0].keys()}")
except Exception as e:
    print(f"❌ Replay buffer failed: {e}")

print("\n" + "="*70)
print("✅ Phase 3 tests complete!")
print("="*70)
print("\nNext steps:")
print("1. Run full training: python train_marl.py")
print("2. Monitor training progress")
print("3. Phase 4: Comparison with baselines")