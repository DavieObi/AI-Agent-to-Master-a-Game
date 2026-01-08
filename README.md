---

# AI Agent to Master a Game

A Deep Q-Learning (DQN) agent that learns to play **CartPole-v1** from the OpenAI Gymnasium environment. The project demonstrates the full workflow of training a reinforcement learning agent using PyTorch, from random exploration to mastering the game.

---

## Table of Contents

* [Overview](#overview)
* [Features](#features)
* [Installation](#installation)
* [Project Structure](#project-structure)
* [Usage](#usage)

  * [Random Play](#random-play)
  * [Training the DQN Agent](#training-the-dqn-agent)
  * [Testing the Trained Agent](#testing-the-trained-agent)
* [Results](#results)
* [Dependencies](#dependencies)
* [References](#references)
* [License](#license)

---

## Overview

This project uses **Deep Q-Learning (DQN)** to teach an AI agent to balance a pole on a moving cart in the **CartPole-v1** environment. The agent learns optimal actions through interaction with the environment, updating its neural network to maximize cumulative rewards.

Key highlights:

* The agent uses a **Neural Network** to approximate Q-values.
* Implements a **Replay Buffer** to store experiences and improve learning stability.
* Uses **epsilon-greedy action selection** to balance exploration and exploitation.
* Trains until the agent consistently achieves the target average score (≥195) to consider the environment solved.

---

## Features

* Random agent play demonstration.
* Deep Q-Network (DQN) implementation using PyTorch.
* Experience replay for efficient learning.
* Epsilon-greedy action selection for exploration.
* Training monitoring with average score calculation.
* Saving and loading trained model weights for testing.
* Visualization of the agent playing the game.

---

## Installation

1. Clone this repository:

```bash
git clone https://github.com/your-username/ai-agent-to-master-game.git
cd ai-agent-to-master-game
```

2. Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate    # Linux/Mac
.venv\Scripts\activate       # Windows
```

3. Install dependencies:

```bash
pip install gymnasium
pip install torch torchvision torchaudio
pip install numpy
```

4. Optional: restart your Python kernel if using Jupyter.

---

## Project Structure

```
ai-agent-to-master-game/
│
├─ main.py                # Main script to run training and testing
├─ dqn_agent.py           # DQN Agent and Q-Network implementation
├─ replay_buffer.py       # Experience Replay Buffer
├─ checkpoint.pth         # Saved model weights (after training)
├─ requirements.txt       # List of dependencies
└─ README.md              # Project documentation
```

---

## Usage

### Random Play

Before training, you can see how a random agent performs in the environment:

```python
import gymnasium as gym
env = gym.make("CartPole-v1", render_mode="human")
state, info = env.reset()

for _ in range(50):
    env.render()
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    state = next_state
    if terminated or truncated:
        state, info = env.reset()

env.close()
```

The agent chooses actions randomly, receiving a reward of `1.0` for every time step the pole remains upright.

---

### Training the DQN Agent

Train the agent using Deep Q-Learning:

```python
from dqn_agent import DQNAgent
import gymnasium as gym
import numpy as np
from collections import deque
import torch

# Initialize environment and agent
env = gym.make("CartPole-v1")
state_size = env.observation_space.shape[0]
action_size = env.action_space.n
agent = DQNAgent(state_size=state_size, action_size=action_size)

# Hyperparameters
n_episodes = 2000
max_t = 1000
eps_start = 1.0
eps_end = 0.01
eps_decay = 0.995

# Training loop
scores = []                 
scores_window = deque(maxlen=100)
eps = eps_start

for i_episode in range(1, n_episodes + 1):
    state, info = env.reset()
    score = 0
    for t in range(max_t):
        action = agent.act(state, eps)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        agent.step(state, action, reward, next_state, done)
        state = next_state
        score += reward
        if done:
            break
    scores_window.append(score)
    scores.append(score)
    eps = max(eps_end, eps_decay * eps)

    print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}', end="")
    if i_episode % 100 == 0:
        print(f'\rEpisode {i_episode}\tAverage Score: {np.mean(scores_window):.2f}')

    if np.mean(scores_window) >= 195.0:
        print(f'\nEnvironment solved in {i_episode-100:d} episodes!\tAverage Score: {np.mean(scores_window):.2f}')
        torch.save(agent.qnetwork_local.state_dict(), 'checkpoint.pth')
        break

env.close()
```

---

### Testing the Trained Agent

Watch the trained agent play:

```python
import torch
import time
from dqn_agent import DQNAgent
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")
state_size = env.observation_space.shape[0]
action_size = env.action_space.n
agent = DQNAgent(state_size=state_size, action_size=action_size)

# Load trained model
agent.qnetwork_local.load_state_dict(torch.load('checkpoint.pth'))

# Watch agent play
for i in range(10):
    state, info = env.reset()
    done = False
    episode_reward = 0
    while not done:
        env.render()
        action = agent.act(state, eps=0.0)
        next_state, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        state = next_state
        episode_reward += reward
        time.sleep(0.02)
    print(f"Score for Episode {i+1}: {episode_reward}")

env.close()
```

---

## Results

* Training progress (example output):

```
Episode 100  Average Score: 16.40
Episode 200  Average Score: 46.52
Episode 270  Average Score: 196.42
Environment solved in 170 episodes!  Average Score: 196.42
```

* After training, the agent can achieve high scores consistently, demonstrating that it has learned an effective policy for balancing the pole.

---

## Dependencies

* Python 3.11+
* [Gymnasium](https://gymnasium.farama.org/) (OpenAI Gym fork)
* PyTorch 2.9+ (`torch`, `torchvision`, `torchaudio`)
* Numpy

Install all dependencies via:

```bash
pip install -r requirements.txt
```

---

## References

1. [OpenAI Gym Documentation](https://gymnasium.farama.org/)
2. [Deep Q-Networks (DQN) Paper](https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf)
3. [PyTorch Official Documentation](https://pytorch.org/docs/stable/index.html)

---

## License

This project is licensed under the MIT License – see the LICENSE file for details.

---

✅ **Notes:**

* The project currently solves CartPole-v1 using a simple DQN without target networks or Double DQN enhancements.
* Future improvements could include **Prioritized Experience Replay**, **Double DQN**, and **Dueling Networks** for better performance.

---
