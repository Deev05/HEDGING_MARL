"""
MAPPO (Multi-Agent PPO) Trainer for the 3-agent game
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple
from collections import deque
import wandb
from tqdm import tqdm
import os

from marl_core import ReplayBuffer, CentralizedCritic
from marl_agents import HedgerAgent, MarketMakerAgent, AdversaryAgent
from marl_environment import MARLEnvironment


class MAPPOTrainer:
    """
    Multi-Agent PPO Trainer
    Supports centralized critic and decentralized actors
    """
    
    def __init__(
        self,
        env: MARLEnvironment,
        config: dict,
        use_wandb: bool = False
    ):
        self.env = env
        self.config = config
        
        # Create agents
        self.agents = {
            'hedger': HedgerAgent(
                state_dim=env.hedger_state_dim,
                action_dim=1,
                hidden_dim=config.get('hidden_dim', 256)
            ),
            'market_maker': MarketMakerAgent(
                state_dim=env.mm_state_dim,
                action_dim=2,  # Actually outputs scalar, but network expects 2 for compatibility
                hidden_dim=config.get('hidden_dim', 256)
            ),
            'adversary': AdversaryAgent(
                state_dim=env.adv_state_dim,
                action_dim=1,
                hidden_dim=config.get('hidden_dim', 256)
            )
        }
        
        # Get observation dimensions from environment
        self.obs_dims = {
            'hedger': env.hedger_state_dim,
            'market_maker': env.mm_state_dim,
            'adversary': env.adv_state_dim
        }
        
        self.action_dim = 1  # All agents output scalar actions
        
        # ===== FIX: Updated Centralized Critic with proper dimensions =====
        self.central_critic = CentralizedCritic(
            num_agents=3,
            obs_dims=self.obs_dims,
            action_dim=self.action_dim,
            hidden_dim=config.get('critic_hidden_dim', 512)
        ).to(self.agents['hedger'].device)
        
        self.critic_optimizer = torch.optim.AdamW(
            self.central_critic.parameters(),
            lr=config.get('critic_lr', 1e-3)
        )
        
        # Replay buffer
        self.buffer = ReplayBuffer(capacity=config.get('buffer_size', 100000))
        
        # Training parameters
        self.gamma = config.get('gamma', 0.99)
        self.lmbda = config.get('lmbda', 0.95)
        self.epsilon = config.get('clip_epsilon', 0.2)
        self.entropy_coef = config.get('entropy_coef', 0.01)
        self.value_coef = config.get('value_coef', 0.5)
        self.max_grad_norm = config.get('max_grad_norm', 1.0)
        
        # Tracking
        self.episode_rewards = {name: [] for name in self.agents.keys()}
        self.training_step = 0
        
        if use_wandb:
            wandb.init(project="marl-hedging", config=config)
    
    def collect_episode(self) -> Dict:
        """
        Collect one episode of experience
        """
        states, info = self.env.reset()
        
        episode_data = {
            'states': [],
            'actions': [],
            'rewards': [],
            'next_states': [],
            'log_probs': [],
            'values': [],
            'dones': []
        }
        
        done = False
        episode_reward = {name: 0 for name in self.agents.keys()}
        
        # ===== ADD THESE TRACKING LISTS =====
        episode_pnls = []  # Track P&L per step
        episode_hedge_errors = []  # Track hedge errors per step

        while not done:
            actions = {}
            log_probs = {}
            values = {}
            
            # Get actions from each agent
            for name, agent in self.agents.items():
                if name == 'hedger':
                    # Get LSTM predictions from env
                    lstm_preds = info.get('lstm_features', None)
                    if lstm_preds is not None:
                        print(f"Debug: LSTM features for hedger: {lstm_preds}")
                    action, log_prob, value = agent.act(
                        states[name],
                        lstm_predictions=lstm_preds
                    )
                elif name == 'market_maker':
                    fair_price = info.get('option_price', 100)
                    action, log_prob, value = agent.act(
                        states[name],
                        fair_price=fair_price
                    )
                else:  # adversary
                    recent_trades = self.env.market_env.hedger_trade_history[-10:] if hasattr(
                        self.env.market_env, 'hedger_trade_history'
                    ) else []
                    action, log_prob, value, _ = agent.act(
                        states[name],
                        recent_hedger_trades=recent_trades
                    )

                if isinstance(action, np.ndarray):
                    if action.size == 1:
                        action = float(action)  # Convert to scalar
            
                actions[name] = action
                log_probs[name] = log_prob
                values[name] = value
            
            # Step environment
            next_states, rewards, done, info = self.env.step(actions)

            # ===== TRACK METRICS HERE =====
            # Extract P&L and hedge error from info if available
            if 'pnl' in info:
                episode_pnls.append(info['pnl'])
            if 'hedge_error' in info:
                episode_hedge_errors.append(info['hedge_error'])
            
            # Store transition
            episode_data['states'].append(states)
            episode_data['actions'].append(actions)
            episode_data['rewards'].append(rewards)
            episode_data['next_states'].append(next_states)
            episode_data['log_probs'].append(log_probs)
            episode_data['values'].append(values)
            episode_data['dones'].append(done)
            
            # Track rewards
            for name in self.agents.keys():
                episode_reward[name] += rewards[name]
            
            states = next_states
        
        # Store in buffer
        for t in range(len(episode_data['states'])):
            self.buffer.push(
                states=episode_data['states'][t],
                actions=episode_data['actions'][t],
                rewards=episode_data['rewards'][t],
                next_states=episode_data['next_states'][t],
                dones=episode_data['dones'][t],
                info={
                    'log_probs': episode_data['log_probs'][t],
                    'values': episode_data['values'][t]
                }
            )
          
        # ===== LOG METRICS TO WANDB OR CONSOLE =====
        if episode_pnls:
            avg_pnl = np.mean(episode_pnls)
            total_pnl = np.sum(episode_pnls)
            avg_hedge_error = np.mean(episode_hedge_errors) if episode_hedge_errors else 0
            sharpe = total_pnl / (avg_hedge_error + 1e-8) if avg_hedge_error > 0 else 0
            
            # Print or log metrics
            print(f"Episode Metrics - P&L: ${total_pnl:.2f}, Hedge Error: {avg_hedge_error:.4f}, Sharpe: {sharpe:.4f}")
            
            # If using wandb
            if hasattr(self, 'wandb'):
                wandb.log({
                    'episode_pnl': total_pnl,
                    'episode_avg_pnl': avg_pnl,
                    'episode_hedge_error': avg_hedge_error,
                    'episode_sharpe': sharpe
                })
        
        return episode_reward
        
    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        dones: List[bool],
        next_value: float
    ) -> Tuple[List[float], List[float]]:
        """
        Compute Generalized Advantage Estimation
        """
        advantages = []
        returns = []
        
        gae = 0
        next_value = next_value
        
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_non_terminal = 1.0 - dones[t]
                next_values = next_value
            else:
                next_non_terminal = 1.0 - dones[t]
                next_values = values[t + 1]
            
            delta = rewards[t] + self.gamma * next_values * next_non_terminal - values[t]
            gae = delta + self.gamma * self.lmbda * next_non_terminal * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[t])
        
        return advantages, returns
    
    def update(self, batch_size: int = 64, epochs: int = 10):
        """
        Update all agents using collected experience
        Handles different state dimensions for each agent
        """
        if len(self.buffer) < batch_size:
            return
        
        # Sample batch
        batch = self.buffer.sample(batch_size)
        
        # Prepare data
        states_batch = {name: [] for name in self.agents.keys()}
        actions_batch = {name: [] for name in self.agents.keys()}
        rewards_batch = {name: [] for name in self.agents.keys()}
        dones_batch = []
        old_log_probs_batch = {name: [] for name in self.agents.keys()}
        old_values_batch = {name: [] for name in self.agents.keys()}
        
        for transition in batch:
            for name in self.agents.keys():
                states_batch[name].append(transition['states'][name])
                actions_batch[name].append(transition['actions'][name])
                rewards_batch[name].append(transition['rewards'][name])
                old_log_probs_batch[name].append(transition['info']['log_probs'][name])
                old_values_batch[name].append(transition['info']['values'][name])
            dones_batch.append(transition['dones'])
        
        # Convert to tensors
        device = self.agents['hedger'].device
        
        for name in self.agents.keys():
            actions_np = np.array(actions_batch[name], dtype=np.float32)
    
            # If actions are 1D [batch], keep as is - the critic will handle reshaping
            if actions_np.ndim == 1:
                actions_batch[name] = torch.FloatTensor(actions_np).to(device)
            else:
                # If already 2D, squeeze if last dimension is 1
                if actions_np.shape[-1] == 1:
                    actions_batch[name] = torch.FloatTensor(actions_np.squeeze(-1)).to(device)
                else:
                    actions_batch[name] = torch.FloatTensor(actions_np).to(device)


            states_batch[name] = torch.FloatTensor(np.array(states_batch[name])).to(device)
            rewards_batch[name] = torch.FloatTensor(np.array(rewards_batch[name])).to(device)
            old_log_probs_batch[name] = torch.FloatTensor(np.array(old_log_probs_batch[name])).to(device)
            old_values_batch[name] = torch.FloatTensor(np.array(old_values_batch[name])).to(device)
        
        dones_batch = torch.FloatTensor(np.array(dones_batch)).to(device)
        
        # Print dimensions for debugging (optional)
        # print(f"State dimensions - Hedger: {states_batch['hedger'].shape[1]}, "
        #       f"MM: {states_batch['market_maker'].shape[1]}, "
        #       f"Adv: {states_batch['adversary'].shape[1]}")
        
        # ===== FIX: Use dictionary-based critic input =====
        with torch.no_grad():
            # Get centralized values using dictionary inputs
            central_values = self.central_critic(states_batch, actions_batch)  # [batch, 3]
            
            # Compute advantages for each agent using GAE
            advantages = {}
            returns = {}
            
            for i, name in enumerate(self.central_critic.agent_names):
                rewards = rewards_batch[name].cpu().numpy()
                values = central_values[:, i].cpu().numpy()
                dones = dones_batch.cpu().numpy()
                
                # Bootstrap value for next state if not done
                next_value = 0 if dones[-1] else central_values[-1, i].item()
                
                adv, ret = self.compute_gae(rewards, values, dones, next_value)
                advantages[name] = torch.FloatTensor(adv).to(device)
                returns[name] = torch.FloatTensor(ret).to(device)
        
        # Update each agent
        for epoch in range(epochs):
            total_loss = 0
            
            for name, agent in self.agents.items():
                # Get current policy outputs
                if name == 'hedger':
                    # Hedger uses policy_with_lstm or policy_without_lstm
                    if hasattr(agent, 'using_lstm') and agent.using_lstm:
                        state_tensor = states_batch[name]
                        features = agent.policy_with_lstm.feature_net(state_tensor)
                        mean = torch.tanh(agent.policy_with_lstm.policy_head(features))
                        std = F.softplus(agent.policy_with_lstm.policy_head[-1].weight.mean()) * 0.1
                        values = agent.policy_with_lstm.value_head(features)
                    else:
                        state_tensor = states_batch[name]
                        features = agent.policy_without_lstm.feature_net(state_tensor)
                        mean = torch.tanh(agent.policy_without_lstm.policy_head(features))
                        std = F.softplus(agent.policy_without_lstm.policy_head[-1].weight.mean()) * 0.1
                        values = agent.policy_without_lstm.value_head(features)
                    
                elif name == 'market_maker':
                    state_tensor = states_batch[name]  # Original state [batch, 10]
    
                    # Get inventory info from agent or from memory
                    # For simplicity, we'll use zeros if not available
                    inventory_info = torch.zeros(state_tensor.shape[0], 2).to(device)
                    
                    # If you have inventory tracking, you can add it here
                    if hasattr(agent, 'inventory'):
                        inventory_info[:, 0] = agent.inventory / 100
                        inventory_info[:, 1] = agent.inventory_risk_aversion
                    
                    # Concatenate inventory info to state
                    full_state = torch.cat([state_tensor, inventory_info], dim=1)  # [batch, 12]
                    
                    features = agent.network(full_state)
                    
                    # Get bid/ask multipliers
                    bid_raw = torch.tanh(agent.bid_head(features))
                    ask_raw = torch.tanh(agent.ask_head(features))
                    
                    # Convert to mean action representation (simplified)
                    mean = (bid_raw + ask_raw) / 2
                    std = torch.ones_like(mean) * 0.1
                    values = agent.value_head(features)
                    
                elif name == 'adversary':
                    # FIX: Add pattern features to state like in act() method
                    state_tensor = states_batch[name]  # Base state [batch, 15]
                    
                    # Get recent trades from somewhere (you might need to store these)
                    # For now, we'll use zeros as a placeholder
                    batch_size = state_tensor.shape[0]
                    pattern_features = torch.zeros(batch_size, 5).to(device)  # 5 pattern features
                    
                    # If you have access to recent trades, you could calculate pattern features
                    # For example, if you stored them in the agent:
                    if hasattr(agent, 'trade_history') and len(agent.trade_history) > 0:
                        # This is simplified - you'd need to calculate for each batch item
                        recent_trades = agent.trade_history[-10:] if len(agent.trade_history) >= 10 else agent.trade_history
                        if recent_trades:
                            pattern_features = agent._calculate_pattern_features(recent_trades)
                            pattern_features = torch.FloatTensor(pattern_features).unsqueeze(0).repeat(batch_size, 1).to(device)
                    
                    # Concatenate base state with pattern features
                    full_state = torch.cat([state_tensor, pattern_features], dim=1)  # [batch, 20]
                    
                    # Now use the full state with the policy
                    if hasattr(agent.policy, 'get_action_stats'):
                        mean, std, values = agent.policy.get_action_stats(full_state)
                    else:
                        # Fallback
                        features = agent.policy.feature_net(full_state)
                        
                        # Apply hidden layers
                        for i in range(agent.policy.num_layers - 1):
                            features = getattr(agent.policy, f'hidden_{i}')(features)
                        
                        mean = torch.tanh(agent.policy.policy_head(features))
                        std = torch.ones_like(mean) * 0.1
                        values = agent.policy.value_head(features)
                    if hasattr(agent, 'policy_optimizer'):
                        agent.policy_optimizer.zero_grad()
                    else:
                        # Fallback - shouldn't happen
                        print("Warning: Adversary agent has no policy_optimizer")

                # Ensure actions have correct shape
                actions = actions_batch[name]
                if actions.dim() == 1:
                    actions = actions.unsqueeze(-1)
                
                # Create distribution
                dist = torch.distributions.Normal(mean.squeeze(-1), std.squeeze(-1))
                
                # Compute new log probs and entropy
                new_log_probs = dist.log_prob(actions.squeeze(-1))
                entropy = dist.entropy().mean()
                
                # Compute ratio
                ratio = torch.exp(new_log_probs - old_log_probs_batch[name])
                
                # Get advantage for this agent
                adv = advantages[name]
                
                # PPO clip
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.epsilon, 1 + self.epsilon) * adv
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(values.squeeze(), returns[name])
                
                # Total loss for this agent
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
                
                # After computing loss for each agent
                # Update agent
                if name == 'hedger':
                    if hasattr(agent, 'update'):
                        agent.update(loss)
                    else:
                        agent.optimizer.zero_grad()
                        loss.backward(retain_graph=True)
                        torch.nn.utils.clip_grad_norm_(agent.policy_with_lstm.parameters(), self.max_grad_norm)
                        torch.nn.utils.clip_grad_norm_(agent.policy_without_lstm.parameters(), self.max_grad_norm)
                        agent.optimizer.step()

                elif name == 'market_maker':
                    agent.optimizer.zero_grad()
                    loss.backward(retain_graph=True)
                    torch.nn.utils.clip_grad_norm_(
                        list(agent.network.parameters()) + 
                        list(agent.bid_head.parameters()) + 
                        list(agent.ask_head.parameters()) + 
                        list(agent.value_head.parameters()), 
                        self.max_grad_norm
                    )
                    agent.optimizer.step()

                elif name == 'adversary':
                    # FIX: Use policy_optimizer for adversary
                    if hasattr(agent, 'policy_optimizer'):
                        agent.policy_optimizer.zero_grad()
                        loss.backward(retain_graph=True)
                        torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), self.max_grad_norm)
                        agent.policy_optimizer.step()
                    else:
                        # Fallback
                        print("Warning: No policy_optimizer found")
                
                total_loss += loss.item()
            
            # Update centralized critic (once per epoch)
            pred_values = self.central_critic(states_batch, actions_batch)
            
            target_values = torch.stack([
                returns['hedger'],
                returns['market_maker'],
                returns['adversary']
            ], dim=1)
            
            critic_loss = F.mse_loss(pred_values, target_values)
            
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.central_critic.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()
            
            total_loss += critic_loss.item()
        
        self.training_step += 1
        return total_loss
    
    
    def train(
        self,
        num_episodes: int = 10000,
        update_frequency: int = 10,
        save_frequency: int = 100
    ):
        """
        Main training loop
        """
        print("\n" + "="*70)
        print("🚀 Starting MAPPO Training")
        print("="*70)
        
        pbar = tqdm(range(num_episodes), desc="Training")
        
        for episode in pbar:
            # Collect episode
            episode_reward = self.collect_episode()
            
            # Track rewards
            for name, reward in episode_reward.items():
                self.episode_rewards[name].append(reward)
            
            # Update policy
            if (episode + 1) % update_frequency == 0:
                loss = self.update()
                
                # Logging
                avg_rewards = {
                    name: np.mean(self.episode_rewards[name][-100:])
                    for name in self.agents.keys()
                }
                
                pbar.set_postfix({
                    'Hedger': f"{avg_rewards['hedger']:.2f}",
                    'MM': f"{avg_rewards['market_maker']:.2f}",
                    'Adv': f"{avg_rewards['adversary']:.2f}",
                    'Loss': f"{loss:.4f}" if loss else "N/A"
                })
                
                if hasattr(self, 'wandb'):
                    wandb.log({
                        'hedger_reward': avg_rewards['hedger'],
                        'mm_reward': avg_rewards['market_maker'],
                        'adv_reward': avg_rewards['adversary'],
                        'loss': loss
                    })
            
            # Save checkpoint
            if (episode + 1) % save_frequency == 0:
                self.save_checkpoint(episode)
        
        print("\n✅ Training complete!")
    
    def save_checkpoint(self, episode: int):
        """Save model checkpoints"""
        os.makedirs('./models/marl', exist_ok=True)
        
        checkpoint = {
            'episode': episode,
            'agents': {},
            'central_critic': self.central_critic.state_dict(),
            'config': self.config
        }
        
        for name, agent in self.agents.items():
            # Save appropriate policy based on agent type
            if name == 'hedger' and hasattr(agent, 'policy_with_lstm'):
                checkpoint['agents'][name] = {
                    'with_lstm': agent.policy_with_lstm.state_dict(),
                    'without_lstm': agent.policy_without_lstm.state_dict()
                }
            elif name == 'market_maker':
                checkpoint['agents'][name] = {
                    'network': agent.network.state_dict(),
                    'bid_head': agent.bid_head.state_dict(),
                    'ask_head': agent.ask_head.state_dict(),
                    'value_head': agent.value_head.state_dict()
                }
            else:
                checkpoint['agents'][name] = agent.policy.state_dict()
        
        torch.save(checkpoint, f'./models/marl/checkpoint_{episode}.pt')
        print(f"\n✅ Saved checkpoint at episode {episode}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path)
        
        for name, agent in self.agents.items():
            if name == 'hedger' and isinstance(checkpoint['agents'][name], dict):
                agent.policy_with_lstm.load_state_dict(checkpoint['agents'][name]['with_lstm'])
                agent.policy_without_lstm.load_state_dict(checkpoint['agents'][name]['without_lstm'])
            elif name == 'market_maker' and isinstance(checkpoint['agents'][name], dict):
                agent.network.load_state_dict(checkpoint['agents'][name]['network'])
                agent.bid_head.load_state_dict(checkpoint['agents'][name]['bid_head'])
                agent.ask_head.load_state_dict(checkpoint['agents'][name]['ask_head'])
                agent.value_head.load_state_dict(checkpoint['agents'][name]['value_head'])
            else:
                agent.policy.load_state_dict(checkpoint['agents'][name])
        
        self.central_critic.load_state_dict(checkpoint['central_critic'])
        print(f"✅ Loaded checkpoint from episode {checkpoint['episode']}")