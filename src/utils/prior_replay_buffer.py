import numpy as np
import random

# SumTree实现，用于管理优先级采样
class SumTree:
    def __init__(self, capacity: int):
        self.capacity = capacity          # 存储容量
        self.data_pointer = 0             # 数据指针
        self.n_entries = 0                # 当前存储的样本数量
        self.tree = np.zeros(2 * capacity - 1)  # 构建二叉树的数组
        self.data = np.zeros(capacity, dtype=object)  # 存储实际数据

    def update(self, tree_idx, p):
        change = p - self.tree[tree_idx]
        self.tree[tree_idx] = p
        while tree_idx != 0:
            tree_idx = (tree_idx - 1) // 2
            self.tree[tree_idx] += change

    def add(self, p, data):
        tree_idx = self.data_pointer + self.capacity - 1
        self.data[self.data_pointer] = data
        self.update(tree_idx, p)

        self.data_pointer += 1
        if self.data_pointer >= self.capacity:
            self.data_pointer = 0
        if self.n_entries < self.capacity:
            self.n_entries += 1

    def get_leaf(self, v):
        parent_idx = 0
        while True:
            cl_idx = 2 * parent_idx + 1
            cr_idx = cl_idx + 1
            if cl_idx >= len(self.tree):  # 已到叶子节点
                leaf_idx = parent_idx
                break
            else:
                if v <= self.tree[cl_idx]:
                    parent_idx = cl_idx
                else:
                    v -= self.tree[cl_idx]
                    parent_idx = cr_idx
        data_idx = leaf_idx - self.capacity + 1
        return leaf_idx, self.tree[leaf_idx], self.data[data_idx]

    def total(self):
        return self.tree[0]


# 基于SumTree的优先级经验回放ReplayTree
class ReplayTree:
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = SumTree(capacity)
        self.epsilon = 0.01                # 防止概率为0
        self.alpha = 0.6                   # 控制优先级程度
        self.beta = 0.4                    # 重要性采样权重补偿参数
        self.beta_increment_per_sampling = 0.001
        self.abs_err_upper = 1.0           # 绝对误差上限

    def __len__(self):
        return self.tree.n_entries

    def push(self, errors, transition_batch):
        """
        推入一个批次的转换数据，每个批次数据由 (states, actions, rewards, next_states, dones) 构成，
        errors: 与转换批次对应的误差数组，长度应等于批次大小
        transition_batch: 元组，内含各转换部分，第一维均为批次大小
        """
        batch_size = transition_batch[0].shape[0]
        for i in range(batch_size):
            sample = (
                transition_batch[0][i],
                transition_batch[1][i],
                transition_batch[2][i],
                transition_batch[3][i],
                transition_batch[4][i]
            )
            err = errors[i]
            p = (np.abs(err) + self.epsilon) ** self.alpha
            self.tree.add(p, sample)

    def sample(self, batch_size):
        """
        从缓冲区中采样一个批次数据。如果缓冲区中样本数不足 batch_size，则采样全部样本。
        返回：
            - 采样的转换数据，格式为 (states, actions, rewards, next_states, dones)
            - 对应的树中索引列表（用于后续更新）
            - 重要性采样权重数组
        """
        sample_size = min(batch_size, self.tree.n_entries)
        batch = []
        idxs = []
        priorities = []
        total_priority = self.tree.total()
        if sample_size == 0:
            return None, None, None
        segment = total_priority / sample_size
        # 每次采样时逐渐增大beta以补偿偏差
        self.beta = min(1.0, self.beta + self.beta_increment_per_sampling)
        for i in range(sample_size):
            a = segment * i
            b = segment * (i + 1)
            s = random.uniform(a, b)
            idx, p, data = self.tree.get_leaf(s)
            batch.append(data)
            priorities.append(p)
            idxs.append(idx)
        sampling_probabilities = np.array(priorities) / total_priority
        is_weights = np.power(self.tree.n_entries * sampling_probabilities, -self.beta)
        is_weights /= is_weights.max()
        return list(zip(*batch)), idxs, is_weights

    def batch_update(self, tree_idx, abs_errors):
        """
        根据新的 TD 误差更新对应样本的采样权重
        tree_idx: 采样时返回的索引列表
        abs_errors: 对应样本的新的绝对误差数组
        """
        abs_errors = np.array(abs_errors) + self.epsilon
        clipped_errors = np.minimum(abs_errors, self.abs_err_upper)
        ps = np.power(clipped_errors, self.alpha)
        for ti, p in zip(tree_idx, ps):
            self.tree.update(ti, p)


# 示例：如何使用ReplayTree替换ReplayBuffer，并处理批次数据
if __name__ == "__main__":
    # 定义参数（例如从配置中获得）
    class Args:
        buffer_size = 1000
        batch_size = 32

    args = Args()
    replay_memory = ReplayTree(capacity=args.buffer_size)

    # 模拟生成一个批次的转换数据
    # 假设状态为5维向量，动作为标量，奖励为标量，next_state为5维向量，done为布尔值
    batch_size = args.batch_size
    states = np.random.randn(batch_size, 5)
    actions = np.random.randint(0, 4, size=(batch_size,))
    rewards = np.random.randn(batch_size)
    next_states = np.random.randn(batch_size, 5)
    dones = np.random.choice([False, True], size=(batch_size,))

    # 构造转换批次数据（与ReplayBuffer.add接口类似）
    transition_batch = (states, actions, rewards, next_states, dones)
    # 模拟对应的误差批次（可设为常数或随机值）
    errors = np.ones(batch_size)  # 或者 np.random.rand(batch_size)

    # 推入一个批次数据
    replay_memory.push(errors, transition_batch)

    # 采样时若缓冲区样本不足 batch_size，则采样全部
    sampled_data, idxs, is_weights = replay_memory.sample(args.batch_size)
    if sampled_data is not None:
        states_sampled, actions_sampled, rewards_sampled, next_states_sampled, dones_sampled = sampled_data
        print("采样状态：", states_sampled)
        print("采样动作：", actions_sampled)
        print("采样奖励：", rewards_sampled)
        print("采样下一个状态：", next_states_sampled)
        print("采样终止标志：", dones_sampled)
        print("重要性采样权重：", is_weights)
    else:
        print("当前缓冲区无数据。")

    # 模拟计算新的TD误差，并更新采样权重
    new_td_errors = np.random.rand(len(idxs))
    print(new_td_errors)
    replay_memory.batch_update(idxs, new_td_errors)
