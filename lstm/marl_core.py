# marl_core.py
"""
Core MARL components for the 3-agent hedging game
Based on MAPPO/ISPO architectures
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import deque
import random

class PPONetwork(nn.Module):
    """
    Base PPO network with shared feature extractor and separate heads
    """
    
    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2
    ):
        super().__init__()
        
        # Feature extractor
        self.feature_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        )
        
        # Additional layers
        for i in range(num_layers - 1):
            setattr(self, f'hidden_{i}', nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ))
        
        # Policy head (actor)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
        # Value head (critic)
        self.value_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (action_logits, value)"""
        features = self.feature_net(x)
        
        for i in range(self.num_layers - 1):
            features = getattr(self, f'hidden_{i}')(features)
        
        action_logits = self.policy_head(features)
        value = self.value_head(features)
        
        return action_logits, value
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy
        
        Returns:
            action: Sampled action
            log_prob: Log probability of action
            value: State value
        """
        action_logits, value = self.forward(state)
        
        # Create distribution (continuous actions)
        # For discrete actions, use Categorical
        mean = torch.tanh(action_logits)  # Bound to [-1, 1]
        std = F.softplus(self.policy_head[-1].weight.mean()) * 0.1  # Learnable std
        
        dist = torch.distributions.Normal(mean, std)
        
        if deterministic:
            action = mean
        else:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        
        return action, log_prob, value

# In marl_core.py or wherever CentralizedCritic is defined

class CentralizedCritic(torch.nn.Module):
    """
    Centralized critic for MAPPO
    Takes all agents' observations and actions
    Handles different observation dimensions by padding
    """
    
    def __init__(
        self,
        num_agents: int,
        obs_dims: dict,  # Dictionary with agent names and their obs dimensions
        action_dim: int,
        hidden_dim: int = 512
    ):
        super().__init__()
        
        self.num_agents = num_agents
        self.obs_dims = obs_dims
        
        # Determine max observation dimension
        self.max_obs_dim = max(obs_dims.values())
        
        print(f"Centralized Critic initialized with:")
        print(f"  • Agent observation dims: {obs_dims}")
        print(f"  • Max padded dim: {self.max_obs_dim}")
        print(f"  • Action dim per agent: {action_dim}")
        
        # Total dimension after padding all observations + all actions
        total_dim = num_agents * (self.max_obs_dim + action_dim)
        
        self.network = torch.nn.Sequential(
            torch.nn.Linear(total_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, num_agents)  # Value for each agent
        )
        
        # Store agent order for consistent indexing
        self.agent_names = list(obs_dims.keys())
        
    def pad_observations(self, obs_dict: dict) -> torch.Tensor:
        """
        Pad observations to same dimension
        
        Args:
            obs_dict: Dictionary with agent_name -> tensor of shape [batch, obs_dim_i]
            
        Returns:
            padded_obs: Tensor of shape [batch, num_agents, max_obs_dim]
        """
        batch_size = next(iter(obs_dict.values())).shape[0]
        device = next(iter(obs_dict.values())).device
        
        # Initialize padded tensor
        padded = torch.zeros(batch_size, self.num_agents, self.max_obs_dim).to(device)
        
        # Fill in observations for each agent
        for i, name in enumerate(self.agent_names):
            obs = obs_dict[name]  # [batch, obs_dim_i]
            obs_dim = obs.shape[1]
            padded[:, i, :obs_dim] = obs
            
        return padded
    
    def pad_actions(self, actions_dict: dict) -> torch.Tensor:
        """
        Pad/reshape actions to consistent dimension
        
        Args:
            actions_dict: Dictionary with agent_name -> tensor of shape [batch] or [batch, 1]
            
        Returns:
            actions_stack: Tensor of shape [batch, num_agents, 1]
        """
        batch_size = next(iter(actions_dict.values())).shape[0]
        device = next(iter(actions_dict.values())).device
        
        # Initialize actions tensor
        actions_stack = torch.zeros(batch_size, self.num_agents, 1).to(device)
        
        for i, name in enumerate(self.agent_names):
            action = actions_dict[name]  # Could be [batch] or [batch, 1]
            
            # Ensure action is [batch, 1]
            if action.dim() == 1:
                action = action.unsqueeze(-1)  # [batch] -> [batch, 1]
            elif action.dim() == 2 and action.shape[1] != 1:
                # If action has multiple dimensions, take mean or first dimension
                action = action.mean(dim=-1, keepdim=True)
            
            actions_stack[:, i, :] = action
            
        return actions_stack
    
    def forward(
        self,
        obs_dict: dict,  # Dictionary with agent_name -> tensor [batch, obs_dim_i]
        actions_dict: dict  # Dictionary with agent_name -> tensor [batch] or [batch, 1]
    ) -> torch.Tensor:
        """
        Args:
            obs_dict: Dictionary with agent_name -> tensor of shape [batch, obs_dim_i]
            actions_dict: Dictionary with agent_name -> tensor of shape [batch] or [batch, 1]
            
        Returns:
            values: [batch, num_agents] state values for each agent
        """
        batch_size = next(iter(obs_dict.values())).shape[0]
        device = next(iter(obs_dict.values())).device
        
        # Pad observations
        padded_obs = self.pad_observations(obs_dict)  # [batch, num_agents, max_obs_dim]
        
        # Pad actions to consistent shape
        actions_stack = self.pad_actions(actions_dict)  # [batch, num_agents, 1]
        
        # Flatten
        flat = torch.cat([
            padded_obs.reshape(batch_size, -1),  # [batch, num_agents * max_obs_dim]
            actions_stack.reshape(batch_size, -1)  # [batch, num_agents * 1]
        ], dim=-1)
        
        values = self.network(flat)  # [batch, num_agents]
        return values


class ReplayBuffer:
    """
    Experience replay buffer for MARL
    """
    
    def __init__(self, capacity: int = 100000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def push(
        self,
        states: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, float],
        next_states: Dict[str, np.ndarray],
        dones: bool,
        info: Dict = None
    ):
        """Store transition"""
        self.buffer.append({
            'states': states,
            'actions': actions,
            'rewards': rewards,
            'next_states': next_states,
            'dones': dones,
            'info': info
        })
        
    def sample(self, batch_size: int) -> List[Dict]:
        """Sample batch of transitions"""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self):
        return len(self.buffer)