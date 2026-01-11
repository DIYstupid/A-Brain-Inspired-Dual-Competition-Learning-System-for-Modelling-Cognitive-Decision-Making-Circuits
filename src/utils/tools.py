import logging
import math

import mne
import numpy as np
import torch
from scipy.spatial.distance import pdist, squareform
import re
import networkx as nx
import matplotlib.pyplot as plt


def setup_logger(log_file):
    logger = logging.getLogger("TrainingLogger")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def compute_plv_adj(data):
    fft_data = torch.fft.fft(data, dim=1)  ## 时域
    phase_data = torch.angle(fft_data)
    phase_diff = phase_data.unsqueeze(3).transpose(1, 2) - phase_data.unsqueeze(1)
    complex_exp = torch.exp(1j * phase_diff)
    plv_values = torch.abs(complex_exp.mean(dim=2))  ##通道
    return plv_values


def choose_check(n):
    for i in range(2, int(math.sqrt(n)) + 1):
        if n % i == 0:
            return i
    return n


def sliding_window_split(data, window_size, step_size):
    num_samples = data.shape[0]
    num_windows = ((num_samples - window_size) // step_size + 1)
    result = np.zeros((num_windows, window_size, data.shape[1]))
    for i in range(num_windows):
        start_idx = i * step_size
        end_idx = start_idx + window_size
        if len(data[start_idx:end_idx]) == window_size:
            result[i] = data[start_idx:end_idx]
    return result


def get_num(str):
    pattern = r'\d+'
    # 匹配字符串中的数字
    num = re.findall(pattern, str)
    return num


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def Use_std(data):
    mean = data.mean(dim=(0, 1), keepdim=True)  # 计算均值
    std = data.std(dim=(0, 1), keepdim=True)  # 计算标准差
    X_train_scaled = (data - mean) / std  # 标准化
    return X_train_scaled


def Use_std_numpy(data):
    if type(data) == np.ndarray:
        data = torch.tensor(data, dtype=torch.float32)
    mean = data.mean(dim=(0, 1), keepdim=True)  # 计算均值
    std = data.std(dim=(0, 1), keepdim=True)  # 计算标准差
    X_train_scaled = (data - mean) / std  # 标准化
    return X_train_scaled.numpy()
