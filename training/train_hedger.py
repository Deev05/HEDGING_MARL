# training/train_hedger.py

import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from environment.market_env import NeuralHedgingEnv
from models.hedger_agent import NeuralHedger, ReplayBuffer
from models.adversary_agent import StrategicAdversary, AdaptiveRuleAdversary
import matplotlib.pyplot as plt

class MARLTrainer:
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def __init__(self, use_neural_adversary=True):
        self.env = NeuralHedgingEnv()
        self.hedger = NeuralHedger(state_dim=20)
        self.hedger_optimizer = optim.Adam(
            self.hedger.parameters(), 
            lr=1e-4,  # Already low, keep it
            weight_decay=1e-5  # Add weight decay for stability
        )
        
        if use_neural_adversary:
            self.adversary = StrategicAdversary(state_dim=21)
            self.adv_optimizer = optim.Adam(
                self.adversary.parameters(), 
                lr=1e-3,
                weight_decay=1e-5  # Add weight decay
            )
        else:
            self.adversary = AdaptiveRuleAdversary()
        
        self.buffer = ReplayBuffer(capacity=20000)
        
        # Tracking
        self.hedger_losses = []
        self.adversary_losses = []
        self.episode_rewards = []
    

    def train_curriculum(self, stages=3):
        """
        Curriculum learning:
        Stage 1: No adversary (learn basic hedging)
        Stage 2: Weak adversary
        Stage 3: Full strategic adversary
        """
        for stage in range(stages):
            print(f"\n=== Training Stage {stage+1} ===")
            
            if stage == 0:
                self.env.mode = 'passive'
                self.train_episodes(500, adversary_active=False)
            elif stage == 1:
                self.env.mode = 'adversarial'
                self.adversary.aggression = 0.3  # Weak
                self.train_episodes(500, adversary_active=True)
            else:
                self.env.mode = 'adversarial'
                self.adversary.aggression = 1.0  # Full
                self.train_episodes(1000, adversary_active=True)
    
    # In train_hedger.py, modify train_episodes method

    def train_episodes(self, num_episodes, adversary_active=True):
        for episode in tqdm(range(num_episodes)):
            state = self.env.reset()
            episode_reward = 0
            hedger_trade_history = []
            
            while True:
                state_tensor = torch.FloatTensor(state).unsqueeze(0)
                action, predicted_adv, stealth = self.hedger.get_action_with_prediction(state_tensor)
                action_value = action.detach().numpy()[0, 0]
                
                if adversary_active:
                    if hasattr(self.adversary, 'forward'):
                        adv_state = self._build_adversary_state(state, action_value)
                        adv_action_tensor = self.adversary(torch.FloatTensor(adv_state).unsqueeze(0))
                        adv_action = adv_action_tensor.detach().numpy()[0, 0]
                    else:
                        hedger_trade_history.append(action_value)
                        adv_action = self.adversary.act(state, hedger_trade_history)
                else:
                    adv_action = 0
                
                # Debug step
                next_state, reward, done, info = self.env.step(action_value, adv_action)
                
                # Check for NaN
                if np.isnan(reward) or np.isinf(reward):
                    print(f"\n⚠️ NaN detected at episode {episode}!")
                    print(f"  Action: {action_value}")
                    print(f"  Adv Action: {adv_action}")
                    print(f"  State: {state[:5]}...")  # Print first 5 state components
                    print(f"  Info: {info}")
                    reward = -10.0  # Replace with default penalty
                
                episode_reward += reward
                
                self.buffer.push(state, [action_value], reward, next_state, done, [adv_action])
                
                if len(self.buffer) > 128:
                    self._training_step(adversary_active)
                
                state = next_state
                
                if done:
                    break
            
            self.episode_rewards.append(episode_reward)
            
            if episode % 50 == 0:
                avg_reward = np.mean(self.episode_rewards[-50:])
                print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}")


    def _training_step(self, adversary_active):
        """Single training step for all agents"""
        batch = self.buffer.sample(128)
        states, actions, rewards, next_states, dones, adv_actions = batch
        
        # Convert to tensors
        states = torch.FloatTensor(states)
        actions = torch.FloatTensor(actions)  # Already [batch, 1]
        rewards = torch.FloatTensor(rewards).unsqueeze(1)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones).unsqueeze(1)
        adv_actions = torch.FloatTensor(adv_actions)  # Already [batch, 1]
        
        # Train hedger (actor-critic)
        current_actions, current_values = self.hedger(states)
        _, next_values = self.hedger(next_states)
        
        # TD target
        target_values = rewards + 0.99 * next_values * (1 - dones)
        
        # Critic loss
        critic_loss = F.mse_loss(current_values, target_values.detach())
        
        # Actor loss (with stealth penalty)
        stealth_penalty = torch.mean(self.hedger.stealth_estimator(states, actions))
        actor_loss = -torch.mean(current_values) + 0.01 * stealth_penalty
        
        # Update hedger
        self.hedger_optimizer.zero_grad()
        (actor_loss + critic_loss).backward()
        torch.nn.utils.clip_grad_norm_(self.hedger.parameters(), 1.0)
        self.hedger_optimizer.step()
        
        # Train adversary predictor
        pred_loss = self.hedger.update_adversary_predictor(states, actions, adv_actions)
        
        # Train neural adversary if present
        if adversary_active and hasattr(self.adversary, 'forward'):
            adv_states_list = []
            for i in range(len(states)):
                s = states[i].detach().numpy().flatten()
                a = actions[i].detach().numpy().flatten()[0]  # Get scalar action
                adv_state = self._build_adversary_state(s, a)
                adv_states_list.append(adv_state)
            
            adv_states = torch.FloatTensor(np.array(adv_states_list))
            adv_actions_pred = self.adversary(adv_states)
            adv_loss = F.mse_loss(adv_actions_pred, adv_actions)
            
            self.adv_optimizer.zero_grad()
            adv_loss.backward()
            self.adv_optimizer.step()
            
            self.adversary_losses.append(adv_loss.item())
        
        self.hedger_losses.append((actor_loss + critic_loss).item())
    
    def _build_adversary_state(self, state, last_hedge_trade):
        """Build state for adversary including hedger's last trade"""
        state = np.array(state).flatten()
        last_hedge_trade = float(last_hedge_trade)
        return np.concatenate([state, [last_hedge_trade]])
    
    def save_models(self, path):
        torch.save({
            'hedger': self.hedger.state_dict(),
            'adversary': self.adversary.state_dict() if hasattr(self.adversary, 'state_dict') else None,
            'hedger_losses': self.hedger_losses,
            'episode_rewards': self.episode_rewards
        }, path)