import argparse

import pandas as pd

from src.utils.tools import setup_logger
from src.train_prior import *
# from src.train_standard import *
import csv #调用数据保存文件


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    ##训练相关
    parser.add_argument('--num_episodes', type=int, default=200, help='Number of training episodes')
    parser.add_argument('--buffer_size', type=int, default=10000, help='buffer size')
    parser.add_argument('--batch_size', type=int, default=256, help='Batch size')
    parser.add_argument('--shuffle', type=bool, default=True, help='shuffle')
    parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor')
    parser.add_argument('--epsilon', type=float, default=1, help='Epsilon')
    parser.add_argument('--epsilon_decay', type=float, default=0.7, help='Epsilon decay')
    parser.add_argument('--epsilon_min', type=float, default=0.001, help='min_Epsilon decay')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--lr', type=float, default=0.0007, help='learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight_decay')
    ##模型相关
    parser.add_argument('--output_dim', type=int, default=2, help='two_classes')
    parser.add_argument('--ffd', type=int, default=32, help='forward hidden size')
    parser.add_argument('--lay_num', type=int, default=2, help='encoder_lay')
    parser.add_argument('--Glay_num', type=int, default=3, help='graph_lay')
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='dropout_rate')
    # 'kul','fatigue','dsr'
    parser.add_argument('--dataset_type', type=list, default=['kul'])
    ##KUL数据集相关
    parser.add_argument('--kul_Folder_Path', type=str, default='', help='data directory')
    parser.add_argument('--kul_window_size', type=int, default=1, help='window_size')
    parser.add_argument('--kul_subject_number', type=int, default=16, help='label')
    parser.add_argument('--kul_HZ', type=int, default=128, help='HZ')
    parser.add_argument('--kul_channels', type=int, default=64, help='channel')

    ##fatigue
    parser.add_argument('--fatigue_data', type=str, default='', help='fatigue data directory')
    parser.add_argument('--fatigue_label', type=str, default='', help='fatigue label directory')
    parser.add_argument('--fatigue_channels', type=int, default=31, help='channels')
    parser.add_argument('--fatigue_subject_number',type=int, default=10, help='number')
    parser.add_argument('--fatigue_feature', type=int, default=5, help='feature')
    #dsr
    parser.add_argument('--dsrDataset', type=str, default='',help='dataset data directory')
    parser.add_argument('--dsrDataset_subject_number', type=int, default=26, help='number')
    parser.add_argument('--dsrDataset_channel',type=int, default=28, help='channel')
    parser.add_argument('--dsrDataset_feature', type=int, default=400, help='feature')

    args = parser.parse_args()
    torch.manual_seed(args.seed)
    logger = setup_logger("training_DQN_log.log")
    for i in range(len(args.dataset_type)):
        dataset = args.dataset_type[i]
        if dataset == 'kul':
            losses = []
            arr = [i for i in range(1, 17)]
            logger.info(f'work on {dataset} dataset')
            for i in range(1,args.kul_subject_number+1):
                name = i
                loss = train_and_test(args,name,logger,dataset)
                losses.append(loss)
            loss_data = pd.DataFrame(index=arr, data=losses)
            loss_data.to_csv(f'{dataset}_loss.csv')
        if dataset == 'fatigue':
            losses = []
            arr = [i for i in range(1, 11)]
            logger.info(f'work on {dataset} dataset')
            for i in range(1,args.fatigue_subject_number+1):
                name = i
                subject_name = "S" + str(name)
                loss = train_and_test(args, subject_name, logger, dataset)
                losses.append(loss)
            loss_data = pd.DataFrame(index=arr, data=losses)
            loss_data.to_csv(f'{dataset}_loss.csv')
        if dataset == 'dsr':
            losses = []
            arr = [i for i in range(1, 27)]
            logger.info(f'work on {dataset} dataset')
            for i in range(1,args.dsrDataset_subject_number+1):
                name = i
                subject_name = "S" + str(name)
                loss = train_and_test(args, subject_name, logger, dataset)
                losses.append(loss)
            loss_data = pd.DataFrame(index=arr, data=losses)
            loss_data.to_csv(f'{dataset}_loss.csv')