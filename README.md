# DQN for EEG Classification

This repository contains the implementation of a Deep Q-Network (DQN) for EEG signal classification, supporting multiple datasets (KUL, Fatigue, DSR).

## Project Structure

```
project_root/
├── src/
│   ├── agents/             # DQN agent implementations
│   │   ├── dqn_prior.py    # DQN with Prioritized Experience Replay
│   │   └── dqn_standard.py # Standard DQN
│   ├── models/             # Neural network models
│   │   ├── tdgnn.py        # TDGNN model
│   │   └── transformer_conv.py
│   ├── data/               # Data loading and preparation
│   │   ├── loader.py
│   │   └── prepare.py
│   ├── utils/              # Utility functions
│   │   ├── tools.py
│   │   ├── replay_buffer.py
│   │   └── prior_replay_buffer.py
│   ├── train_prior.py      # Training script for DQN with Prior
│   └── train_standard.py   # Training script for Standard DQN
├── checkpoints/            # Directory for saving model checkpoints
├── dataset/                # Directory for data
├── main.py                 # Main entry point
└── requirements.txt        # Project dependencies
```

## Usage

To train the model with prioritized experience replay:

```bash
python main.py --dataset_type kul --num_episodes 200
```

## Requirements

Please install the required packages:

```bash
pip install -r requirements.txt
```
