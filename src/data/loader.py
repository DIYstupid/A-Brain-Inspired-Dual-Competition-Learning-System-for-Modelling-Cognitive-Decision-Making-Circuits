from torch.utils.data import Dataset as Dataset
import pickle
import torch
from sklearn.model_selection import train_test_split
import os.path as osp
from torch.utils.data import DataLoader
import numpy as np
import argparse

class CustomDataset(Dataset):
    '''普通kul数据集'''
    def __init__(self, data, label):
        self.data = data
        self.label = label
    def __len__(self):
        return len(self.data)
    def __getitem__(self, index):
        return self.data[index], self.label[index]
    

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

def built_dataset(args,dataset, id):
    if dataset == 'kul':
        data, label = load_data_per_subject(args.kul_Folder_Path, id)
    if dataset == 'dsr':
        data, label = load_data_per_subject(args.dsr_Folder_Path, id)
    if dataset == 'fatigue':
        data, label = load_data_per_subject(args.fatigue_Folder_Path, id)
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
    print("train and test data shape:")
    print(train_data.shape,train_label.shape, test_data.shape,test_label.shape)
    train_dataset = CustomDataset(train_data, train_label)
    test_dataset = CustomDataset(test_data, test_label)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
    return train_loader, test_loader


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # parser.add_argument('--dataset_type', type=list, default=['kul','dsr','fatigue'])
    parser.add_argument('--dataset_type', type=list, default=['kul'])
#kul
    parser.add_argument('--kul_Folder_Path', type=str, default='E:\\2024-\\dataset\\听觉注意力\\Kul_data', help='kul data directory')
    parser.add_argument('--kul_subject_number', type=int, default=16, help='kul_subject_number')
#dsr
    parser.add_argument('--dsr_Folder_Path', type=str, default='E:\\2024-\\dataset\\听觉注意力\\DSR_data', help='dsr data directory')
    parser.add_argument('--dsrDataset_subject_number', type=int, default=26, help='dsr_subject_number')
    args = parser.parse_args()
    for i in range(3):
        dataset = args.dataset_type[i]
        if dataset == 'kul':
            for i in range(1, args.kul_subject_number+1):
                train_loader, test_loader = built_dataset(args, dataset ,i)
        if dataset == 'dsr':
            for i in range(0, args.dsrDataset_subject_number):
                train_loader, test_loader = built_dataset(args, dataset, i)
        if dataset == 'fatigue':
            for i in range(1, args.fatigue_subject_number+1):
                train_loader, test_loader = built_dataset(args, dataset, i)
