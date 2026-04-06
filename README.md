# Autonomous Navigation Agent

Deep reinforcement learning agent for autonomous pathfinding in simulated 2D environments. Trained using Proximal Policy Optimization (PPO), achieving a **92% obstacle avoidance success rate** across randomized test maps.

Developed as part of the Double Graduate Certificate in Autonomous Systems at the University of Dayton (2024–2025).

---

## Demo

The agent navigates from a start position to a goal while avoiding randomly placed obstacles. Green = agent path, Red = obstacles, Star = goal.

---

## Features

- **PPO-based RL agent** trained in a custom Gym environment
- **Randomized map generation** — obstacles, start, and goal positions vary each episode
- **92% success rate** on held-out test maps after training
- **Reward shaping** — penalizes collisions, rewards progress toward goal and efficiency
- **Visualization** — real-time rendering of agent navigation during evaluation

---

## Architecture

```
Custom Gym Environment (grid world)
        │
        ▼
State: [agent_pos, goal_pos, obstacle_map (flattened)]
        │
        ▼
Policy Network (Actor-Critic MLP)
    ├── Actor:  3 hidden layers (256 → 128 → 64) → action logits
    └── Critic: 3 hidden layers (256 → 128 → 64) → value estimate
        │
        ▼
PPO Training Loop
    ├── Rollout collection
    ├── Advantage estimation (GAE)
    └── Clipped surrogate objective
```

---

## Results

| Metric | Value |
|--------|-------|
| Success rate (test maps) | 92% |
| Avg. steps to goal | 34.2 |
| Training episodes | 50,000 |
| Collision rate | 8% |

---

## Tech Stack

- Python 3.11
- PyTorch 2.1
- OpenAI Gym (custom environment)
- NumPy, Matplotlib

---

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Train the agent

```bash
python src/train.py --episodes 50000 --map-size 20 --num-obstacles 8
```

### Evaluate a trained model

```bash
python src/evaluate.py --model-path models/ppo_agent_final.pt --episodes 100 --render
```

### Run tests

```bash
pytest tests/
```

---

## Project Structure

```
autonomous-nav-agent/
├── src/
│   ├── environment.py     # Custom OpenAI Gym environment (grid world)
│   ├── agent.py           # PPO agent (Actor-Critic network + training loop)
│   ├── train.py           # Training entry point
│   └── evaluate.py        # Evaluation + visualization
├── models/                # Saved model checkpoints (git-ignored)
├── tests/
│   ├── test_environment.py
│   └── test_agent.py
├── requirements.txt
└── README.md
```

---

## Reward Function

| Event | Reward |
|-------|--------|
| Reaching goal | +100 |
| Collision with obstacle | -50 |
| Step penalty | -0.1 |
| Distance improvement | +0.5 per unit closer |

---

## Author

**Lakshmi Sunekha Matlaparthi**  
[github.com/mlakshmisunekha](https://github.com/mlakshmisunekha) · lakshmi.sunekha@gmail.com  
University of Dayton — M.S. Computer Science, 2025
