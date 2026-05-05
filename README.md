# Space Invaders — Double Deep Q-Network Agent

A reinforcement learning agent that learns to play Space Invaders from raw pixels using Double Deep Q-Learning (DDQN). The agent receives no hand-crafted features, no game logic, and no domain knowledge, it observes the screen directly and learns entirely through trial and error across 4 million environment steps.

---

## Project Description

This project implements a complete Double DQN pipeline applied to Space Invaders using the Arcade Learning Environment. The agent processes raw pixel frames through a convolutional neural network, discovers that shooting aliens scores points, learns to dodge incoming bullets, and develops consistent strategies for clearing enemy rows, all without being told what any of these things are.

The implementation follows the architecture introduced in DeepMind's landmark paper "Human-level control through deep reinforcement learning" (Mnih et al., 2015), with the addition of the Double DQN improvement (van Hasselt et al., 2015) to address Q-value overestimation bias.

Training was conducted entirely on Google Colab's free T4 GPU across multiple sessions, with automatic checkpointing enabling seamless resumption between sessions.

---

## How It Works

### Reinforcement Learning Setup

The agent follows the standard RL loop: observe state, select action, receive reward, observe next state, repeat. The objective is to learn a policy that maximizes cumulative discounted reward over time.

```
Objective: maximize E[ sum(gamma^t * r_t) ]
```

Rewards are clipped to [-1, 1] during training, standard practice for Atari that prevents large score differences from destabilizing gradients and allows the same hyperparameters to work across games.

| Event                  | Raw Game Score | Clipped Reward |
|------------------------|----------------|----------------|
| Kill bottom row alien  | 10             | +1             |
| Kill middle row alien  | 20             | +1             |
| Kill top row alien     | 30             | +1             |
| Kill UFO               | 50–300         | +1             |
| Die                    | 0              | 0              |

### From Pixels to Actions

Unlike feature-engineered approaches, the agent observes the game through raw pixel frames. Each observation is a stack of 4 consecutive preprocessed frames, giving the agent temporal awareness, it can perceive motion by comparing object positions across frames.

```
Raw frame:          (210, 160, 3)  RGB pixels
Grayscale:          (210, 160)     color carries no useful information
Resize:             (84, 84)       reduces input dimensionality
Stack 4 frames:     (4, 84, 84)    final network input
```

### Deep Q-Network

A convolutional neural network approximates the Q-function. Given the stacked frame observation, it outputs Q-values for all 6 actions simultaneously. The agent selects the action with the highest Q-value during exploitation.

### Double DQN

Standard DQN has a known overestimation bias, the target network both selects and evaluates the best next action, causing Q-values to be systematically inflated over time. Double DQN decouples these two operations:

```
Standard DQN target:
  y = r + γ * max_a' Q_target(s', a')          ← target net selects AND evaluates

Double DQN target:
  a* = argmax_a' Q_policy(s', a')               ← policy net selects action
  y  = r + γ * Q_target(s', a*)                 ← target net evaluates it
```

This single change, two lines of code, consistently improves performance and training stability with no additional computational cost.

### Exploration Strategy

Epsilon-greedy exploration decays over steps rather than episodes, since Space Invaders episodes vary widely in length. The agent starts with fully random play to populate the replay buffer, then gradually shifts toward exploiting its learned policy.

```
Steps 0 – 50,000:            ε = 1.0          pure random exploration (warmup)
Steps 50,000 – 1,000,000:    ε = 1.0 → 0.1   linear decay
Steps 1,000,000 – 2,000,000: ε = 0.1          first phase minimum
Steps 2,000,000 – 4,000,000: ε = 0.05         second phase minimum
```

### Experience Replay

Every transition `(state, action, reward, next_state, done)` is stored in a 100,000-capacity replay buffer. During training, random mini-batches of 64 transitions are sampled for each gradient update. This breaks temporal correlation between consecutive experiences and prevents the network from overfitting to recent behavior.

States are stored as `uint8` (0–255) rather than `float32` to reduce RAM usage from ~2.5 GB to ~650 MB — a necessary constraint for Colab's memory limits. Normalization to [0, 1] is performed on the GPU after transfer, not on the CPU before.

---

## Neural Network Architecture

The DeepMind convolutional architecture, applied identically here:

```
Input:   (4, 84, 84)   — 4 stacked grayscale frames

Conv1:   32 filters, 8×8 kernel, stride 4, ReLU   →  (32, 20, 20)
Conv2:   64 filters, 4×4 kernel, stride 2, ReLU   →  (64, 9, 9)
Conv3:   64 filters, 3×3 kernel, stride 1, ReLU   →  (64, 7, 7)

Flatten: 64 × 7 × 7 = 3,136 neurons

FC:      512 neurons, ReLU
Output:  6 neurons — one Q-value per action
```

The convolutional layers act as automatic feature extractors. Nobody programs what to detect, these features emerge from training. Conv1 learns edges, Conv2 learns objects (cannon, aliens, bullets), Conv3 learns spatial relationships between them.

### Action Space

| Action | Meaning      |
|--------|--------------|
| 0      | No-op        |
| 1      | Fire         |
| 2      | Move right   |
| 3      | Move left    |
| 4      | Right + Fire |
| 5      | Left + Fire  |

---

## Atari Preprocessing

Standard preprocessing applied before every observation reaches the network:

| Step        | Operation                    | Purpose                                                          |
|-------------|------------------------------|------------------------------------------------------------------|
| No-op start | 0–30 random idle frames      | Randomizes starting alien positions, prevents fixed opening sequences |
| Frame skip  | Act every 4 frames           | Speeds training 4x, matches human reaction time                  |
| Max pooling | Max over 2 consecutive frames| Removes flickering sprites caused by Atari hardware limitations  |
| Grayscale   | RGB → single channel         | Color carries no strategic information                           |
| Resize      | 210×160 → 84×84              | Reduces input size while preserving spatial structure            |
| Frame stack | 4 consecutive frames         | Gives agent temporal awareness, motion is visible across frames  |

---

## Training Setup

### Two-Environment Design

A deliberate design choice separates training and evaluation environments:

**Training environment** — `terminal_on_life_loss=True`
Losing one of the three lives ends the episode immediately. This gives the agent tight, frequent feedback that dying is bad, significantly accelerating learning compared to waiting until all three lives are gone.

**Evaluation environment** — `terminal_on_life_loss=False`
The agent plays all three lives per episode. This measures true game performance and produces scores comparable to published benchmarks, which report full-game scores not per-life scores.

### Training Timeline

Training was conducted in two phases on Google Colab T4 GPU, with checkpoints saved every 250,000 steps to enable resumption across sessions.

**Phase 1 — Steps 0 to 2,000,000**
```
Hardware:       Google Colab T4 GPU
Duration:       ~12 hours across multiple sessions
Epsilon:        1.0 → 0.1
Batch size:     32
LR:             0.0001
Target sync:    every 10,000 steps
Result:         avg 482 per life, best 1,310 per life
```

**Phase 2 — Steps 2,000,000 to 4,000,000**
```
Hardware:       Google Colab T4 GPU
Duration:       ~12 hours across multiple sessions
Epsilon:        0.1 → 0.05
Batch size:     64
LR:             0.00005
Target sync:    every 15,000 steps
Result:         avg 475 per life, best 1,315 per life
```

Hyperparameters were adjusted between phases based on the Phase 1 training curve — lower learning rate for finer policy refinement, larger batches for more stable gradient updates, and reduced epsilon minimum to push exploitation further.

---

## Hyperparameters

| Parameter             | Phase 1   | Phase 2   | Notes                         |
|-----------------------|-----------|-----------|-------------------------------|
| `total_steps`         | 2,000,000 | 4,000,000 | cumulative                    |
| `warmup_steps`        | 50,000    | —         | random play before training   |
| `lr`                  | 0.0001    | 0.00005   | Adam optimizer                |
| `gamma`               | 0.99      | 0.99      | discount factor               |
| `epsilon_start`       | 1.0       | 0.1       | resumed from phase 1 end      |
| `epsilon_end`         | 0.1       | 0.05      | minimum exploration           |
| `epsilon_decay_steps` | 1,000,000 | 1,000,000 | linear decay window           |
| `batch_size`          | 32        | 64        | transitions per update        |
| `buffer_capacity`     | 50,000   | 100,000   | RAM constraint                |
| `target_sync_freq`    | 10,000    | 15,000    | steps between syncs           |
| `train_freq`          | 4         | 4         | gradient update every N steps |
| `grad_clip`           | 10.0      | 10.0      | max gradient norm             |

---

## Results

### Training Performance (per life, training environment)

```
Phase 1 best episode reward:   1,310
Phase 1 final avg (20 ep):     482.0
Phase 2 best episode reward:   1,315
Phase 2 final avg (20 ep):     475.2
```

### Evaluation Performance (full game, 3 lives)

**Phase 1 checkpoint — 10 episodes**
```
Average reward:   614.0
Best reward:      815
```

**Phase 2 checkpoint — 30 episodes**
```
Average reward:   591.5
Best reward:      780
Episodes:         30
```

The Phase 1 checkpoint produced stronger evaluation results despite fewer training steps. The Phase 2 hyperparameter adjustments — lower learning rate and reduced epsilon minimum — over-constrained the agent given the already-saturated 100k replay buffer, resulting in a slight regression in full-game performance.

### Benchmark Comparison

| Agent | Score | Notes |
|-------|-------|-------|
| Random play | 148 | no learning |
| **This agent (DDQN)** | **614.0** | **Phase 1 checkpoint, 2M steps, free T4 GPU** |
| Professional human | 1,652 | benchmark tester |
| DeepMind DQN (2015) | 1,976 | 1M buffer, 50M steps, dedicated hardware |

This agent achieves 4x the random baseline and 37% of professional human performance, using a replay buffer 20x smaller and 25x fewer training steps than DeepMind's published result. The architecture is otherwise identical, with the addition of Double DQN which was not present in DeepMind's original 2015 implementation.

### Score Distribution (Phase 1 checkpoint, 10-episode evaluation)

```
540–545  →  5 episodes
600      →  3 episodes
815      →  2 episodes
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/HmzaTa/space-invaders-ddqn.git
cd space-invaders-ddqn

# Install dependencies (run in Google Colab)
pip install "gymnasium[atari]" "gymnasium[accept-rom-license]" ale-py
pip install torch torchvision
pip install opencv-python-headless matplotlib imageio[ffmpeg]
```

---

## Usage

This project is designed to run in Google Colab with a T4 GPU. Open the notebook and run each section in order.

### Set GPU Runtime First
```
Runtime → Change runtime type → T4 GPU → Save
```

### Install Dependencies
Run the install commands from the Installation section above, then click Restart Runtime when prompted. After restarting, run Sections 1 through 11 in order.

### Start Training
In Section 12, uncomment and run:
```python
agent, rewards = train()
```

### Resume From Checkpoint
The training loop automatically detects and loads the latest checkpoint. To resume, simply run Sections 1–11 and then Section 12, no manual loading required.

### Evaluate
```python
scores = evaluate(agent, n_episodes=30)
```

### Record Video
```python
record_video(agent, path="videos/space_invaders.mp4", n_episodes=3)
```

Records the trained agent playing 3 full games (all 3 lives each) and saves as MP4.

---

## Technologies

- Python 3.10+
- PyTorch — neural network, training, GPU computation
- Gymnasium — environment interface and Atari wrappers
- ALE (Arcade Learning Environment) — Space Invaders ROM
- NumPy — numerical computation
- Matplotlib — training visualization
- imageio — video recording
- Google Colab T4 GPU — training hardware

---

## Limitations and Potential Improvements

**Replay buffer size** is the primary bottleneck. The 100k buffer filled quickly with successful episodes, reducing the diversity of training experiences and causing the agent to converge to a fixed set of strategies. A 500k–1M buffer would require Colab Pro or a machine with more RAM but would likely break the score ceiling and push performance closer to human level.

**Phase 2 regression** — the second training phase with adjusted hyperparameters did not improve over the Phase 1 checkpoint. The lower learning rate and reduced epsilon minimum over-constrained the agent given the already-saturated replay buffer. In hindsight, keeping the original Phase 1 hyperparameters and simply continuing training would have been the better approach.

**Training steps** — DeepMind's published result used 50M steps. At 2M steps for the best checkpoint this agent has seen roughly 4% of the experience DeepMind used. The training curve showed no sign of plateauing, suggesting meaningful improvement remains available with more compute.

**Prioritized experience replay** — sampling transitions by their temporal difference error rather than uniformly would help the agent learn more from rare but important experiences, partially compensating for the buffer size constraint.

**Dueling network architecture** — separating the value stream from the advantage stream within the network has been shown to improve performance on Atari games, particularly in states where the choice of action matters less than the value of being in that state.
