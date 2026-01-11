import numpy as np
import random


class ReplayBuffer:
    def __init__(self, args):
        self.buffer = []
        self.max_size = args.buffer_size
        self.batch_size = args.batch_size

    def add(self, transition):
        if len(self.buffer) > self.max_size:
            [self.buffer.pop(0) for _ in range(self.batch_size)]
        s = transition[0]
        a = transition[1]
        r = transition[2]
        ns = transition[3]
        terminal = transition[4]
        for i in range(s.shape[0]):
            self.buffer.append((s[i], a[i], r[i], ns[i], terminal[i]))

    def sample(self):
        return random.sample(self.buffer, self.batch_size)

    def __len__(self):
        return len(self.buffer)
