"""
agent.py
PPO (Proximal Policy Optimization) Actor-Critic agent for NavGridEnv.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np


class ActorCritic(nn.Module):
    """Shared-trunk Actor-Critic MLP."""

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
        )
        self.actor_head = nn.Linear(64, n_actions)
        self.critic_head = nn.Linear(64, 1)

    def forward(self, x):
        features = self.trunk(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action(self, obs: np.ndarray, device: torch.device):
        x = torch.tensor(obs, dtype=torch.float32, device=device)
        logits, value = self(x)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action), value


class PPOAgent:
    """
    PPO agent with Generalized Advantage Estimation (GAE).
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 4,
        batch_size: int = 64,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.batch_size = batch_size

        self.policy = ActorCritic(obs_dim, n_actions).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)

    def select_action(self, obs: np.ndarray):
        return self.policy.get_action(obs, self.device)

    def update(self, rollout: dict):
        """Run PPO update on a collected rollout buffer."""
        obs = torch.tensor(rollout["obs"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(rollout["actions"], dtype=torch.long, device=self.device)
        old_log_probs = torch.tensor(rollout["log_probs"], dtype=torch.float32, device=self.device)
        returns = torch.tensor(rollout["returns"], dtype=torch.float32, device=self.device)
        advantages = torch.tensor(rollout["advantages"], dtype=torch.float32, device=self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = obs.shape[0]
        total_loss = 0.0

        for _ in range(self.epochs):
            indices = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = indices[start: start + self.batch_size]
                logits, values = self.policy(obs[idx])
                dist = Categorical(logits=logits)
                log_probs = dist.log_prob(actions[idx])
                entropy = dist.entropy().mean()

                ratio = torch.exp(log_probs - old_log_probs[idx])
                surr1 = ratio * advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages[idx]
                actor_loss = -torch.min(surr1, surr2).mean()
                critic_loss = nn.functional.mse_loss(values, returns[idx])
                loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
                self.optimizer.step()
                total_loss += loss.item()

        return total_loss

    def compute_gae(self, rewards, values, dones, last_value):
        """Compute returns and advantages using GAE."""
        advantages = []
        gae = 0.0
        values = values + [last_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return returns, advantages

    def save(self, path: str):
        torch.save(self.policy.state_dict(), path)

    def load(self, path: str):
        self.policy.load_state_dict(torch.load(path, map_location=self.device))
        self.policy.eval()
