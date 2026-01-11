import matplotlib.pyplot as plt
from tqdm import tqdm

from src.agents.dqn_standard import *
from src.data.prepare import *
from sklearn.metrics import f1_score

def train_and_test(args,subject_name,logger,dataset):

    train_loader, test_loader = built_dataset(args,subject_name,dataset)
    agent = DQNAgent(args,dataset)
    rewards = []
    accuracies = []
    losses = []
    num_episodes = args.num_episodes
    data_iter = iter(train_loader)
    for i in tqdm(range(num_episodes)):
        total_reward = 0
        episode_loss = 0
        correct_predictions = 0
        idx = 0
        try:
            current_state, label = next(data_iter)
            current_state, label = current_state.to(device), label.to(device)
            iter_end = False
            while True:
                idx += 1
                action = agent.choose_action(current_state).to(device)
                reward = torch.tensor(
                    [1.0 if a.item() == l.item() else -1.0 for a, l in zip(action, label)],
                    device=device
                )
                terminal = torch.tensor(
                    [1.0 if a.item() == l.item() else 0.0 for a, l in zip(action, label)],
                    device=device
                )
                # reward,terminal,cur_reward,cur_prediction = cal_reward_terminal(action.cpu(),label.cpu())
                total_reward += reward.sum().item()  # 记录奖励
                correct_predictions += (action.squeeze() == label).sum().item()
                # 获取下一个状态
                try:
                    next_state, next_label = next(data_iter)
                    next_state, next_label = next_state.to(device), next_label.to(device)
                    if next_state.shape[0] != current_state.shape[0]:
                        next_state, next_label = None, None
                        # 重新初始化 DataLoader 迭代器
                        data_iter = iter(train_loader)
                        iter_end = True  # 设置任务终止标志
                except StopIteration:
                    # 如果迭代器结束，重置或设置结束标志
                    next_state, next_label = None, None
                    # 重新初始化 DataLoader 迭代器
                    data_iter = iter(train_loader)
                    iter_end = True  # 设置任务终止标志
                # 添加到经验回放池
                agent.replay_buffer.add((current_state.cpu().numpy(), action.cpu().numpy(), reward.cpu().numpy(),
                                         next_state.cpu().numpy() if next_state is not None else current_state.cpu().numpy(),
                                          terminal.cpu().numpy()))
                # 更新当前状态
                current_state, label = next_state, next_label
                # 优化并记录损失
                episode_loss += agent.optimize_model()
                if iter_end:
                    iter_end = False
                    break

        except StopIteration:
            # 重新初始化 DataLoader 迭代器
            data_iter = iter(train_loader)
        min_acc = 0
        min_f1 = 0
        test_predictions = 0
        pred_label = []
        true_label = []
        with torch.no_grad():
            for data, label in test_loader:
                data, label = data.to(device), label.to(device)
                q_values, _,_,_,_ = agent.policy_net(data)
                action = q_values.max(1)[1].view(-1, 1)
                test_predictions += (action.squeeze() == label).sum().item()
                true_label.extend(label.cpu())
                pred_label.extend(action.squeeze().cpu())

        avg_accuracy = correct_predictions / len(train_loader.dataset)
        test_accuracy = test_predictions / len(test_loader.dataset)

        f1 = f1_score(true_label, pred_label)
        rewards.append(total_reward)
        accuracies.append(avg_accuracy)
        if  test_accuracy > min_acc:
            min_acc = test_accuracy
            min_f1 = f1
            torch.save(agent.policy_net.state_dict(), f'D:\\My_Code\\Dqn_kul\\model_data\\{dataset}\\{subject_name}.pth')
        if i % 5 == 0:
            tqdm.write(
                "episodes: {}/{},Loss: {:.4f},train_Accuracy: {:.4f},reward: {:.4f},test_Accuracy: {:.4f}  ".
                format(i + 1, num_episodes,episode_loss,avg_accuracy,total_reward,test_accuracy),
                )
        agent.scheduler.step()
        if (type(episode_loss) == int):
            losses.append(episode_loss)
        else:
            losses.append(episode_loss)

    # plot_metrics(rewards, accuracies, losses)
    logger.info(f"subject {subject_name} best test_Accuracy: {min_acc:.4f} and its f1 socre: {min_f1:.4f}")
def plot_metrics(rewards, accuracies, losses):
    episodes = range(len(rewards))

    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(episodes, rewards, label='Total Reward')
    plt.xlabel('Episodes')
    plt.ylabel('Total Reward')
    plt.legend()

    plt.subplot(3, 1, 2)
    plt.plot(episodes, accuracies, label='Accuracy', color='orange')
    plt.xlabel('Episodes')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(3, 1, 3)
    plt.plot(episodes, losses, label='Loss', color='red')
    plt.xlabel('Episodes')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.show()
