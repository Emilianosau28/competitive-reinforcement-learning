# Adversarial Reinforcement Learning in a Competitive MDP  
**1st Place Submission**

This repository contains a custom **adversarial reinforcement learning environment** and a **policy-gradient agent** designed for a competitive evaluation setting.  
The submission achieved **1st place overall**, with the agent outperforming **~50% of competing agents across unseen environments**.

The core challenge of this project was:
- build an environment that is difficult for other agents to solve, and
- design an agent that generalizes robustly across adversarial environments.

---

## Project Structure
Only `env.py` and `agent.py` were modifiable. All interfaces, state/action bounds, and runtime had constraints that must have been followed.

---

## Overview

- **State space**: continuous 2D position in `[0,1]²`
- **Action space**: scalar action in `[0,1]`, mapped to continuous movement
- **Goal**: reach a goal as efficiently as possible


---

## Environment Design (`env.py`)

### Adversarial Goal Dynamics

Instead of a static target, the environment includes a **learned adversarial goal**:

- A small neural network controls the goal’s movement accordingly which makes it difficult for the agent to actually reach it.
- The network observes:
  - agent position
  - goal position
  - relative distance vector
- The goal is optimized to **maximize its distance from the agent**
- Goal updates are clipped to remain within valid state bounds

This transforms the task into an **asymmetric two-player game**:
- the agent tries to minimize distance
- the environment tries to maximizes distance

This design intentionally punishes agents that only account for stationary goals.

---

### Reward Shaping

The reward function is binary and carefully shaped to:
- avoid extreme or exploding values

Rewards encourage consistent progress toward the goal rather than random exploration.

---

## Agent Design (`agent.py`)

### Policy with Bounded Actions

The agent uses a **policy-gradient approach** with a **Beta distribution** over actions:
- A neural network outputs unconstrained parameters
- `softplus` ensures valid `α, β > 0`
- The policy naturally respects the `[0,1]` action bounds

**Why Beta distribution?**
- No manual clipping required since the distribution lies between 0,1
- Stable gradients near boundaries
- it is suited for constrained continuous action spaces

---

### Variance Reduction via Baseline

A moving reward baseline is used:
- reduces gradient variance
- stabilizes learning in adversarial, non-stationary settings

---

### Training Characteristics

- Online REINFORCE-style updates
- Training completes well within the 3-minute timeout

---
## Agent Movement & Action Interpretation

Although the action space is defined as a **single scalar in `[0,1]`**, the agent is able to move freely in **2D continuous space** through a deliberate action-to-motion mapping.

### Action → Direction Mapping
The scalar action is interpreted as an **angle**:

This angle is then converted into a 2D movement vector using trigonometric projection:

- `cos(θ)` controls horizontal movement
- `sin(θ)` controls vertical movement

This allows the agent to select **any movement direction on the unit circle** while still respecting the strict action interface required by the assignment.

---



