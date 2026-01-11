import argparse
import os
import numpy as np
import scipy

import os.path as osp
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torch
import pickle
from src.utils.tools import sliding_window_split, get_num
from torch.utils.data import Dataset as Dataset


class CustomDataset(Dataset):
    '''普通kul数据集'''
    def __init__(self, data, label):
        self.data = data
        self.label = label
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return self.data[index], self.label[index]

def kul_read_one_trial(args,i,data):
    window_len = args.kul_window_size * args.kul_HZ
    stribe = window_len // 2
    eegdata = data[0][i][0][0][0][0][0][1]
    label = data[0][i][0][0][3][0]
    pocessed_data = sliding_window_split(eegdata, window_len, stribe)
    n, _, _ = pocessed_data.shape
    if label == "R":
        pocessed_label = np.zeros(n)
    else:
        pocessed_label = np.ones(n)
    return pocessed_data, pocessed_label
def process_data_oneS(args,name):
    if args.dataset == 'kul':
        file = os.path.join(args.kul_Folder_Path, f'{name}.mat')
        window_len = args.kul_window_size * args.kul_HZ
        final_data = np.array([]).reshape(0,window_len,args.kul_channels)
        final_labels = np.array([]).reshape(0)
        mat_data = scipy.io.loadmat(file)['trials']
        for i in range(8):
            pocessed_data, pocessed_label = kul_read_one_trial(args,i,mat_data)
            if final_data.size == 0:
                final_data = pocessed_data
                final_labels = pocessed_label
            else:
                final_data = np.concatenate((final_data, pocessed_data), axis=0)
                final_labels = np.concatenate((final_labels, pocessed_label), axis=0)
            
        final_data = torch.tensor(final_data, dtype=torch.float32)
        final_labels = torch.tensor(final_labels, dtype=torch.uint8)
        return final_data, final_labels
    

def process_data_fatigue_s(args,subject_name):
    data_dir = args.fatigue_data
    label_dir = args.fatigue_label
    subject_data = []
    subject_label = []
    subject = int(get_num(subject_name)[0])
    for session in range(3):
        file_name = f'S{(subject - 1) * 3 + session + 1}.npy'  # 计算文件名，例如 S1, S2, S3
        data_file_path = os.path.join(data_dir, file_name)
        label_file_path = os.path.join(label_dir, file_name)
        if os.path.exists(data_file_path) and os.path.exists(label_file_path):
            session_data = np.load(data_file_path)
            session_label = np.load(label_file_path)
            subject_data.append(session_data)
            subject_label.append(session_label)
        else:
            print(f"文件 {file_name} 不存在！")
    # 将该被试的所有会话数据合并（假设是按行堆叠）
    subject_data = np.concatenate(subject_data, axis=0).transpose((0, 2, 1))  # 根据实际情况决定如何堆叠
    # print(subject_data.shape)
    subject_label = np.concatenate(subject_label, axis=0)
    # 将所有被试的数据堆叠起来
    print(f'fatigue {subject_name} load finsh')
    return subject_data, subject_label

def process_data_fatigue_all(args):
    all_subject_data = []
    all_subject_label = []
    for subject in range(1, 11):  # 10个被试
        subject_data,subject_label = process_data_fatigue_s(args,subject)
        all_subject_data.append(subject_data)
        all_subject_label.append(subject_label)
    # 将所有被试的数据堆叠起来
    return all_subject_data, all_subject_label


def process_kul_data(args, name):
    file = os.path.join(args.kul_Folder_Path, f'{name}.mat')
    window_len = args.kul_window_size * args.kul_HZ
    stribe = window_len // 2
    final_data = np.array([])
    final_labels = np.array([])
    mat_data = scipy.io.loadmat(file)['trials']
    file_name_with_extension = os.path.basename(file)
    file_name, _ = os.path.splitext(file_name_with_extension)
    for i in range(8):
        eegdata = mat_data[0][i][0][0][0][0][0][1]
        label = mat_data[0][i][0][0][3][0]
        pocessed_data = sliding_window_split(eegdata, window_len, stribe)
        n, m, k = pocessed_data.shape
        if label == "R":
            pocessed_label = np.zeros(n)
        else:
            pocessed_label = np.ones(n)
        if final_data.size == 0:
            final_data = pocessed_data
            final_labels = pocessed_label
        else:
            final_data = np.concatenate((final_data, pocessed_data), axis=0)
            final_labels = np.concatenate((final_labels, pocessed_label), axis=0)

    final_data = torch.tensor(final_data, dtype=torch.float32)
    final_labels = torch.tensor(final_labels, dtype=torch.uint8)
    return final_data, final_labels

def load_dsrdataSet(args, name):
    data = torch.load(os.path.join(args.dsrDataset,f'{name}_data.pt'))
    label = torch.load(os.path.join(args.dsrDataset,f'{name}_label.pt'))

    return data, label

def built_dataset(args, subject_name,dataset, id, save_path):
    if dataset == 'kul':
        data, label = load_data_per_subject(save_path, id)
    if dataset == 'dsr':
        data, label = load_dsrdataSet(args, subject_name)
    if dataset == 'fatigue':
        data, label = process_data_fatigue_s(args, subject_name)
        save(data, label, id, save_path)
    if not torch.is_tensor(data):
        data = torch.tensor(data, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.uint8).squeeze()
    
    # len = data.shape[0]
    indices = list(range(len(data)))
    train_indices, test_indices = train_test_split(
        indices, test_size=0.1, random_state=args.seed
    )
    train_data, train_label = data[train_indices],label[train_indices]
    test_data, test_label = data[test_indices],label[test_indices]
    train_data, test_data = normalize(train_data.numpy(), test_data.numpy())
    train_data = torch.tensor(train_data, dtype=torch.float32)
    test_data = torch.tensor(test_data, dtype=torch.float32)

    print(train_data.shape,train_label.shape, test_data.shape,test_label.shape)
    train_dataset = CustomDataset(train_data, train_label)
    test_dataset = CustomDataset(test_data, test_label)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    return train_loader, test_loader


def normalize(train, test):
    # input should be seg, chan, time/f
    # data: sample x channel x data
    for channel in range(train.shape[1]):
        mean = np.mean(train[:, channel, :])
        std = np.std(train[:, channel, :])
        train[:, channel, :] = (train[:, channel, :] - mean) / std
        test[:, channel, :] = (test[:, channel, :] - mean) / std
    return train, test




def load_data_per_subject(load_path, sub):
    sub_code = 'sub' + str(sub) + '.pkl'
    path = osp.join(load_path, sub_code)
    with open(path, 'rb') as file:
        dataset = pickle.load(file)
    data = dataset['data']
    label = dataset['label']
    return data, label


def save(data, label, sub, save_path):
    """
    This function save the processed data into target folder
    """
    save_path = osp.join(save_path)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    else:
        pass
    name = 'sub' + str(sub) + '.pkl'
    save_path_file = osp.join(save_path, name)
    file_dict = {
        'data': data,
        'label': label
    }
    with open(save_path_file, 'wb') as f:
        pickle.dump(file_dict, f)

        
if __name__ == '__main__':
    # 设置处理后数据文件夹路径
    folder_path = 'D:\\Dataset\\kul'
    window_size = 1  # 取1 = 1s
    kul_window_len = int(128 * window_size)
    save_folder = f'{window_size}s窗口/'
    name = 'S1'
    parser = argparse.ArgumentParser()
    # parser.add_argument('--dataset_type', type=list, default=['kul','dsr','fatigue'])
    parser.add_argument('--dataset_type', type=list, default=['fatigue'])
#kul
    parser.add_argument('--kul_Folder_Path', type=str, default='E:\\2024-\\dataset\\听觉注意力\\Kul_data', help='kul data directory')
    parser.add_argument('--kul_window_size', type=int, default=1, help='window_size')
    parser.add_argument('--kul_subject_number', type=int, default=16, help='kul_subject_number+1')
    parser.add_argument('--kul_HZ', type=int, default=128, help='HZ')
    parser.add_argument('--kul_channels', type=int, default=64, help='channels')
    parser.add_argument('--num_output', type=int, default=2, help='num_output')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--seed', type=int, default=42, help='seed')
#dsr
    parser.add_argument('--dsrDataset', type=str, default='D:\\Dataset\\EEG and NIRS during cognitive tasks\\data',
                        help='dataset')
    parser.add_argument('--dsrDataset_subject_number', type=int, default=26, help='number')
    parser.add_argument('--dsrDataset_channel', type=int, default=28, help='channel')
    parser.add_argument('--dsrDataset_feature', type=int, default=200, help='channel')
#fatigue
    parser.add_argument('--fatigue_data', type=str, default='E:\\2024-\\dataset\\My_fatigue\\DE', help='fatigue data directory')
    parser.add_argument('--fatigue_label', type=str, default='E:\\2024-\\dataset\\My_fatigue\\label', help='fatigue label directory')
    parser.add_argument('--fatigue_subject_number',type=int, default=10, help='number')
    parser.add_argument('--fatigue_channel', type=int, default=31, help='channel')
    parser.add_argument('--fatigue_feature', type=int, default=5, help='channel')

    save_kul_path = 'E:\\2024-\\dataset\\听觉注意力\\Kul_data'
    save_fatigue_path = 'E:\\2024-\\dataset\\My_fatigue\\data_process'
    args = parser.parse_args()
    # for i in range(3):
    #     dataset = args.dataset_type[i]
    #     if dataset == 'kul':
    #         for i in range(1, args.kul_subject_number+1):
    #             subject_name = 'S'+str(i)
    #             train_loader, test_loader = built_dataset(args, subject_name, dataset , i,save_kul_path)
    #     if dataset == 'dsr':
    #         for i in range(1, args.dsrDataset_subject_number+1):
    #             subject_name = 'S' + str(i)
    #             train_loader, test_loader = built_dataset(args, subject_name, dataset)
    #     if dataset == 'fatigue':
    #         for i in range(1, args.fatigue_subject_number+1):
    #             subject_name = 'S' + str(i)
    #             train_loader, test_loader = built_dataset(args, subject_name, dataset)
    # train_data,test_data = process_kul_data(args, name)
    # train_data,test_data = load_dsrdataSet(args, name)
    # F_all_subject_data ,F_all_subject_label = process_data_fatigue_all(args)
    for i in range(3):
        dataset = args.dataset_type[i]
        if dataset == 'kul':
            for i in range(1, args.kul_subject_number+1):
                subject_name = 'S'+str(i)
                train_loader, test_loader = built_dataset(args, subject_name, dataset , i,save_kul_path)
        if dataset == 'dsr':
            for i in range(1, args.dsrDataset_subject_number+1):
                subject_name = 'S' + str(i)
                train_loader, test_loader = built_dataset(args, subject_name, dataset)
        if dataset == 'fatigue':
            for i in range(1, args.fatigue_subject_number+1):
                subject_name = 'S' + str(i)
                train_loader, test_loader = built_dataset(args, subject_name, dataset,i,save_fatigue_path)

    print(1)