"""
train.py
Training entry point for the PPO autonomous navigation agent.
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np

from environment import NavGridEnv
from agent import PPOAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(__file__).parent.parent / "models"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50_000)
    parser.add_argument("--map-size", type=int, default=20)
    parser.add_argument("--num-obstacles", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=5_000)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def collect_rollout(env, agent, n_steps):
    obs_list, act_list, logp_list, rew_list, done_list, val_list = [], [], [], [], [], []
    obs, _ = env.reset()

    for _ in range(n_steps):
        action, log_prob, value = agent.select_action(obs)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        obs_list.append(obs)
        act_list.append(action)
        logp_list.append(log_prob.item())
        rew_list.append(reward)
        done_list.append(float(done))
        val_list.append(value.item())

        obs = next_obs if not done else env.reset()[0]

    _, _, last_value = agent.select_action(obs)
    returns, advantages = agent.compute_gae(rew_list, val_list, done_list, last_value.item())

    return {
        "obs": np.array(obs_list, dtype=np.float32),
        "actions": np.array(act_list),
        "log_probs": np.array(logp_list),
        "returns": np.array(returns, dtype=np.float32),
        "advantages": np.array(advantages, dtype=np.float32),
    }


def main():
    args = parse_args()
    MODELS_DIR.mkdir(exist_ok=True)

    env = NavGridEnv(map_size=args.map_size, num_obstacles=args.num_obstacles)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    agent = PPOAgent(obs_dim=obs_dim, n_actions=n_actions, lr=args.lr, device=args.device)

    episode = 0
    steps_trained = 0
    successes = []

    logger.info("Starting training: %d episodes, map=%dx%d, obstacles=%d",
                args.episodes, args.map_size, args.map_size, args.num_obstacles)

    while episode < args.episodes:
        rollout = collect_rollout(env, agent, args.rollout_steps)
        loss = agent.update(rollout)
        steps_trained += args.rollout_steps
        episode += args.rollout_steps // env.max_steps or 1

        # Quick evaluation
        success_count = evaluate(env, agent, n_eval=20)
        successes.append(success_count / 20)

        if episode % 500 == 0:
            rate = np.mean(successes[-20:]) * 100 if successes else 0
            logger.info("Episode ~%d | Loss %.4f | Success rate %.1f%%", episode, loss, rate)

        if episode % args.save_every == 0:
            ckpt = MODELS_DIR / f"ppo_agent_ep{episode}.pt"
            agent.save(str(ckpt))
            logger.info("Checkpoint saved: %s", ckpt)

    agent.save(str(MODELS_DIR / "ppo_agent_final.pt"))
    logger.info("Training complete. Final model saved.")


def evaluate(env, agent, n_eval=20):
    successes = 0
    for _ in range(n_eval):
        obs, _ = env.reset()
        for _ in range(env.max_steps):
            action, _, _ = agent.select_action(obs)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated:
                if info.get("outcome") == "success":
                    successes += 1
                break
            if truncated:
                break
    return successes


if __name__ == "__main__":
    main()
