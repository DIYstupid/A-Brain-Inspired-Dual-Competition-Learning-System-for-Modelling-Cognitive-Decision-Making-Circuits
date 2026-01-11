import torch
import torch.optim as optim
from torch import nn
from torch.optim.lr_scheduler import StepLR

# from src.utils.replay_buffer import *
from src.utils.prior_replay_buffer import *
import numpy as np

from src.models.BDCL import BDCL



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class DQNAgent:
    def __init__(self,args,dataset):
        if dataset == 'kul':
            self.policy_net = BDCL(args.output_dim, args.kul_HZ,args.kul_channels, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
            self.target_net = BDCL(args.output_dim, args.kul_HZ,args.kul_channels, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
        if dataset == 'dsr':
            self.policy_net = BDCL(args.output_dim, args.dsrDataset_feature,args.dsrDataset_channel, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
            self.target_net = BDCL(args.output_dim, args.dsrDataset_feature,args.dsrDataset_channel, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
        if dataset == 'fatigue':
            self.policy_net = BDCL(args.output_dim, args.fatigue_feature,args.fatigue_channels, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
            self.target_net = BDCL(args.output_dim, args.fatigue_feature,args.fatigue_channels, args.ffd,args.lay_num, args.Glay_num, args.dropout_rate).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=args.lr,weight_decay=args.weight_decay,betas=(0.9, 0.999), eps=1e-7, amsgrad=False)
        self.scheduler = StepLR(self.optimizer, step_size=20, gamma=0.1)
        self.gamma = args.gamma
        # self.replay_buffer = ReplayBuffer(args)
        self.replay_buffer = ReplayTree(capacity=args.buffer_size)
        self.batch_size = args.batch_size
        self.epsilon = args.epsilon
        self.epsilon_end = args.epsilon_min
        self.epsilon_decay = args.epsilon_decay
        self.update_idx = 1
        self.action_space = args.output_dim
    def update_target_model(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    def choose_action(self, state):
        # epsilon-greedy策略选择动作
        with torch.no_grad():
            if random.random() < self.epsilon:
                return torch.tensor([[random.randrange(2)] for _ in range(state.size(0))],
                                    device=device, dtype=torch.long)  # 假设动作空间是0或1
            else:
                q_values,_,_,_,_ = self.policy_net(state)
                return q_values.max(1)[1].view(-1, 1)
    def update_epsilon(self):
        # 减少epsilon值，逐渐减少随机探索
        self.epsilon = min(self.epsilon_end, self.epsilon * self.epsilon_decay)
    def optimize_model(self):
        if len(self.replay_buffer) < self.batch_size:
            return 0

        transitions,idxs,_ = self.replay_buffer.sample(self.batch_size)
        # states, actions, rewards, next_states, terminal = zip(*transitions)
        states = transitions[0]
        actions = transitions[1]
        rewards = transitions[2]
        next_states = transitions[3]
        terminal = transitions[4]
        states = torch.from_numpy(np.asarray(states)).float().to(device)
        actions = torch.from_numpy(np.asarray(actions)).long().to(device)
        rewards = torch.from_numpy(np.asarray(rewards)).float().to(device)
        next_states = torch.from_numpy(np.asarray(next_states)).float().to(device)
        terminal = torch.from_numpy(np.asarray(terminal)).float().to(device)

        q_values,_,_,_,_ = self.policy_net(states)

        with torch.no_grad():
            next_q_values_a,_,_,_,_= self.target_net(next_states)
            next_q_values = next_q_values_a.max(1)[0].detach()
        expected_q_values = rewards + self.gamma * next_q_values * (1 - terminal)
        q_cur = q_values.gather(1, actions.view(-1, 1))
        q_target = expected_q_values.unsqueeze(1)

        loss = nn.functional.smooth_l1_loss(q_target,q_cur)
        abs_errors = torch.abs(q_cur.cpu() - q_target.cpu()).detach().numpy().squeeze()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1)
        self.optimizer.step()

        self.replay_buffer.batch_update(idxs, abs_errors)  # 更新经验的优先级
        if self.update_idx % 10 == 0:
            self.update_target_model()
            self.update_epsilon()
        self.update_idx += 1
        return loss.item()
