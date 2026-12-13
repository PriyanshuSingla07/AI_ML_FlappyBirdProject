# 🐦 Flappy Bird AI — Deep Q-Network (DQN)

### Teaching an AI Agent to Play Flappy Bird Using Deep Reinforcement Learning

An end-to-end Reinforcement Learning project that implements a **Deep Q-Network (DQN)** from scratch using PyTorch. The agent learns to play Flappy Bird through trial and error, gradually improving its decision-making by interacting with the game environment and maximizing cumulative rewards.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Project Highlights](#-project-highlights)
- [How It Works](#-how-it-works)
- [DQN Architecture](#-dqn-architecture)
- [Key Reinforcement Learning Concepts](#-key-reinforcement-learning-concepts)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Installation](#-installation-and-setup)
- [Running the Project](#-running-the-project)
- [Hyperparameter Configuration](#-hyperparameter-configuration)
- [Training and Evaluation](#-training-and-evaluation)
- [Results](#-results)
- [Challenges and Learnings](#-challenges-and-learnings)
- [Future Improvements](#-future-improvements)
- [Author](#-author)

---

## 🎯 Overview

Reinforcement Learning is a machine learning paradigm in which an agent learns to make decisions by interacting with an environment and receiving rewards or penalties.

In this project, I developed an intelligent Flappy Bird agent using **Deep Q-Learning**.

Instead of manually programming the bird's movements, the agent learns an effective action-selection strategy through repeated interactions with the game.

At every time step:

1. The agent observes the current game state.
2. The DQN predicts Q-values for available actions.
3. The agent selects an action using an epsilon-greedy strategy.
4. The environment returns the next state, reward and termination signal.
5. The experience is stored in replay memory.
6. The policy network is trained using sampled experiences.

The objective is to learn a policy that maximizes the expected cumulative reward.

---

## 🚀 Project Highlights

- Implemented a Deep Q-Network using PyTorch.
- Built separate Policy and Target neural networks.
- Implemented Experience Replay from scratch.
- Applied Epsilon-Greedy exploration and exploitation.
- Used Bellman Equation-based Q-value estimation.
- Implemented mini-batch training and gradient-based optimization.
- Configured hyperparameters using YAML.
- Implemented model checkpoint saving.
- Integrated the agent with the Gymnasium Flappy Bird environment.
- Supported both training and testing modes.

---

## 🧠 How It Works

The agent learns by continuously interacting with the Flappy Bird environment.

### Learning Workflow

```text
              START
                |
                v
        Initialize DQN Agent
                |
                v
         Reset Game Environment
                |
                v
          Observe Current State
                |
                v
        Predict Q-values using
          Policy Network
                |
                v
       Select Action using
       Epsilon-Greedy Policy
                |
                v
         Perform Game Action
                |
                v
       Receive Next State,
        Reward and Done
                |
                v
        Store Experience in
          Replay Memory
                |
                v
       Sample Mini-Batch
                |
                v
       Calculate Target Q
                |
                v
        Calculate Loss
                |
                v
       Backpropagation and
        Weight Optimization
                |
                v
        Update Target Network
                |
                v
        Continue Training
```

The process repeats across episodes until the agent learns an effective playing strategy.

---

## 🏗️ DQN Architecture

The project uses two neural networks:

### 1. Policy Network

The policy network predicts the Q-values corresponding to the available actions for a given state.

It is continuously updated through backpropagation and gradient descent.

### 2. Target Network

The target network provides more stable target Q-value estimates during training.

Its parameters are periodically synchronized with the policy network.

### Architecture Overview

```mermaid
flowchart LR
    P[Policy network] -->|action| E[Environment]
    E -->|state, reward| R[(Replay buffer)]
    R -->|random sample| B[Mini-batch]
    B --> T[Target network]
    T --> L[Loss]
    L -->|gradient update| P
    P -.->|copy every N steps| T
```

### Q-Value Estimation

The DQN learns an approximation of the action-value function:

[
Q(s,a;\theta)
]

Where:

- (s) = Current state
- (a) = Selected action
- (\theta) = Policy network parameters

The target Q-value is calculated using the Bellman equation:

[
Q\_{\text{target}} =
r + \gamma(1-d)\max\_{a'}Q\_{\text{target}}(s',a')
]

Where:

- (r) = Immediate reward
- (\gamma) = Discount factor
- (d) = Termination indicator
- (s') = Next state
- (a') = Possible next action

The policy network is trained to minimize the difference between its predicted Q-values and the target Q-values.

---

## 🔍 Key Reinforcement Learning Concepts

| Concept             | Implementation                               |
| ------------------- | -------------------------------------------- |
| Deep Q-Network      | Neural network-based Q-value estimation      |
| Experience Replay   | Stores and randomly samples past experiences |
| Target Network      | Provides stable target Q-value estimates     |
| Epsilon-Greedy      | Balances exploration and exploitation        |
| Bellman Equation    | Calculates target Q-values                   |
| Mini-Batch Training | Trains using sampled experiences             |
| Loss Function       | Mean Squared Error (MSE)                     |
| Optimizer           | Adam optimizer                               |

### Experience Replay

Each stored experience contains:

[
(s,a,s',r,d)
]

Where:

- (s): Current state
- (a): Action
- (s'): Next state
- (r): Reward
- (d): Termination status

Random mini-batches are sampled from replay memory to improve training stability and reduce the correlation between consecutive experiences.

### Epsilon-Greedy Strategy

The agent balances exploration and exploitation.

- **Exploration:** Selects random actions to discover new strategies.
- **Exploitation:** Selects the action with the highest predicted Q-value.

As training progresses, epsilon decays towards a minimum value, allowing the agent to increasingly use its learned policy.

---

## 📁 Project Structure

```text
ReinforceFlappyBird/
│
├── runs/
│   ├── flappybirdv0.log
│   └── flappybirdv0.pt
│
├── agent.py
├── dqn.py
├── experience_replay.py
├── flappy_bird.py
├── parameters.yaml
│
├── requirements.txt
├── .gitignore
└── README.md
```

### File Descriptions

| File                    | Description                                                |
| ----------------------- | ---------------------------------------------------------- |
| `agent.py`              | Main agent implementation, training loop and testing logic |
| `dqn.py`                | Defines the Deep Q-Network architecture                    |
| `experience_replay.py`  | Implements replay memory and mini-batch sampling           |
| `flappy_bird.py`        | Flappy Bird game-related implementation                    |
| `parameters.yaml`       | Stores configurable hyperparameters                        |
| `runs/flappybirdv0.pt`  | Saved trained model weights                                |
| `runs/flappybirdv0.log` | Training log containing best reward information            |
| `requirements.txt`      | Project dependencies                                       |

---

## 🛠️ Technologies Used

| Technology            | Purpose                                        |
| --------------------- | ---------------------------------------------- |
| Python                | Core programming language                      |
| PyTorch               | Neural network implementation and optimization |
| Gymnasium             | Reinforcement Learning environment interface   |
| Flappy Bird Gymnasium | Flappy Bird game environment                   |
| Pygame                | Game rendering                                 |
| NumPy                 | Numerical computations                         |
| PyYAML                | Hyperparameter configuration                   |
| Matplotlib            | Training visualization                         |

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Conda or Python virtual environment
- Git

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd ReinforceFlappyBird
```

### 3. Create a Conda Environment

```bash
conda create -n birdProject python=3.12 -y
```

### 4. Activate the Environment

```bash
conda activate birdProject
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note:** PyTorch installation may differ depending on your operating system and hardware. For Intel-based macOS systems, use a compatible PyTorch release.

---

## ▶️ Running the Project

### Train the Agent

Execute:

```bash
python agent.py flappybirdv0 --train
```

This starts the training process.

During training:

- The agent interacts with the environment.
- Experiences are collected in replay memory.
- The policy network is optimized using mini-batches.
- The target network is periodically synchronized.
- The best-performing model checkpoint is saved.

### Test the Trained Agent

Execute:

```bash
python agent.py flappybirdv0
```

This loads the saved model weights and runs the agent in the rendered Flappy Bird environment.

**Important:** Train the model first so that the checkpoint exists before running the testing command.

---

## ⚙️ Hyperparameter Configuration

Hyperparameters are stored separately in `parameters.yaml`, making experimentation easier without modifying the main Python implementation.

The configuration includes:

| Hyperparameter     | Description                                 |
| ------------------ | ------------------------------------------- |
| Alpha              | Learning rate                               |
| Gamma              | Discount factor                             |
| Epsilon Initial    | Initial exploration probability             |
| Epsilon Minimum    | Minimum exploration probability             |
| Epsilon Decay      | Controls exploration decay                  |
| Replay Memory Size | Maximum number of stored experiences        |
| Mini-Batch Size    | Number of experiences sampled per update    |
| Network Sync Rate  | Frequency of target network synchronization |
| Reward Threshold   | Episode reward stopping threshold           |

The values can be adjusted to experiment with different training behaviours.

---

## 📊 Training and Evaluation

The project records training information and saves the best-performing model.

The following visualizations can be used to analyse learning performance:

### Evaluation Metrics

The following metrics can be recorded to evaluate the trained agent:

- Average episode reward
- Maximum episode reward
- Average survival duration
- Number of successful pipe passages
- Performance across multiple evaluation episodes

---

## 💡 Challenges and Learnings

Building this project provided practical experience with several important Reinforcement Learning and software development concepts.

### Technical Challenges

- Setting up a compatible PyTorch and Python environment.
- Managing library and dependency compatibility.
- Understanding state and action representations.
- Implementing Experience Replay correctly.
- Calculating target Q-values using the Bellman equation.
- Synchronizing policy and target networks.
- Managing model saving and loading.
- Debugging the interaction between Gymnasium and the agent.

### Key Learnings

- Practical implementation of Deep Reinforcement Learning.
- Neural network training using PyTorch.
- Exploration versus exploitation.
- Experience Replay and Target Networks.
- Gradient-based optimization.
- Model checkpointing and evaluation.
- Organizing a machine learning project for reproducibility.

---

## 🔮 Future Improvements

Potential extensions to this project include:

- Implementing Double Deep Q-Networks (Double DQN).
- Experimenting with Prioritized Experience Replay.
- Comparing different exploration strategies.
- Performing systematic hyperparameter optimization.
- Adding training loss and moving-average reward visualizations.
- Comparing DQN performance with other Reinforcement Learning algorithms.

---

## 👨‍💻 Author

Priyanshu Singla

B.Tech Computer Science and Engineering

Interested in Artificial Intelligence, Machine Learning, Deep Learning and Reinforcement Learning.

---

\<p align="center">   \<b>If you found this project interesting, consider giving the repository a ⭐!\</b> \</p>
