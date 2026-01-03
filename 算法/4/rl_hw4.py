import numpy as np
import matplotlib.pyplot as plt

# --- 1. 环境参数定义 (严格按照作业PDF要求) ---
SIDE_LENGTH = 30.0
NUM_SAMPLES = 400
INITIAL_W = np.array([50.0, 50.0])
TRUE_MEAN = np.array([0.0, 0.0]) # E[X] for U[-15, 15] is 0

# --- a) 根据期望公式求解均值E[X] ---
# 对于在[-L/2, L/2]上的均匀分布, 均值为0。因此 E[X] = (0, 0)。

# --- b) 随机采集样本 ---
def generate_samples(n, side_length):
    """在指定正方形区域内生成n个均匀分布的样本点"""
    half_side = side_length / 2
    samples = np.random.uniform(-half_side, half_side, size=(n, 2))
    return samples

# --- c) & d) 核心算法: 梯度下降 ---
def gradient_descent(samples, initial_w, learning_rate_schedule, batch_size=1):
    """
    通用梯度下降实现 (SGD and MBGD).
    
    Args:
        samples (np.array): 训练数据.
        initial_w (np.array): 初始权重.
        learning_rate_schedule (function): 接受迭代次数k, 返回学习率alpha.
        batch_size (int): 批量大小 (m). m=1时为SGD.
        
    Returns:
        tuple: (w的轨迹, 误差的历史记录)
    """
    n = len(samples)
    w = initial_w.copy()
    w_trajectory = [w.copy()]
    error_history = [np.linalg.norm(w - TRUE_MEAN)]
    
    num_updates = n // batch_size
    
    for k in range(1, num_updates + 1):
        # 从样本中随机选择一个mini-batch
        batch_indices = np.random.choice(n, batch_size, replace=False)
        batch = samples[batch_indices]
        
        # 计算梯度的均值
        gradient = np.mean(w - batch, axis=0)
        
        # 获取学习率并更新权重
        alpha = learning_rate_schedule(k)
        w -= alpha * gradient
        
        # 记录轨迹和误差
        w_trajectory.append(w.copy())
        error_history.append(np.linalg.norm(w - TRUE_MEAN))
        
    return np.array(w_trajectory), error_history

# --- 绘图函数 ---
def plot_sgd_results(samples, trajectories, errors):
    """为SGD部分(c)生成可视化图表"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Stochastic Gradient Descent (SGD) for Mean Estimation', fontsize=16)

    # 图1: 样本分布与SGD轨迹
    ax1 = axes[0]
    ax1.scatter(samples[:, 0], samples[:, 1], alpha=0.5, label='Data Samples', s=15)
    for name, trajectory in trajectories.items():
        ax1.plot(trajectory[:, 0], trajectory[:, 1], marker='o', markersize=3, linestyle='-', label=f'Trajectory ({name})')
    ax1.plot(INITIAL_W[0], INITIAL_W[1], 'rx', markersize=10, label='Start w1=(50,50)')
    ax1.plot(TRUE_MEAN[0], TRUE_MEAN[1], 'g*', markersize=15, label='True Mean E[X]=(0,0)')
    ax1.set_title('Sample Distribution and SGD Trajectories')
    ax1.set_xlabel('x1'); ax1.set_ylabel('x2')
    ax1.legend(); ax1.grid(True); ax1.axis('equal')

    # 图2: 迭代次数与误差
    ax2 = axes[1]
    for name, error in errors.items():
        ax2.plot(error, label=f'Error ({name})')
    ax2.set_title('Estimation Error vs. Iteration')
    ax2.set_xlabel('Iteration (k)'); ax2.set_ylabel('Error ||wk - E[X]||')
    ax2.legend(); ax2.grid(True); ax2.set_yscale('log')

    plt.savefig('sgd_results.png')
    print("Saved SGD results plot to 'sgd_results.png'")
    plt.close()

def plot_mbgd_results(samples, trajectories, errors):
    """为MBGD部分(d)生成可视化图表 (参考图3样例)"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Mini-Batch Gradient Descent (MBGD) for Mean Estimation', fontsize=16)

    # 图1: 样本分布与MBGD轨迹
    ax1 = axes[0]
    ax1.scatter(samples[:, 0], samples[:, 1], alpha=0.3, label='Data Samples', s=10, color='gray')
    for m, trajectory in trajectories.items():
        ax1.plot(trajectory[:, 0], trajectory[:, 1], marker='.', markersize=2, linestyle='-', label=f'm = {m}')
    ax1.plot(INITIAL_W[0], INITIAL_W[1], 'rx', markersize=10, label='Start w1=(50,50)')
    ax1.plot(TRUE_MEAN[0], TRUE_MEAN[1], 'g*', markersize=15, label='True Mean E[X]=(0,0)')
    ax1.set_title('Sample Distribution and MBGD Trajectories')
    ax1.set_xlabel('x1'); ax1.set_ylabel('x2')
    ax1.legend(); ax1.grid(True); ax1.axis('equal')

    # 图2: 迭代次数与误差
    ax2 = axes[1]
    for m, error in errors.items():
        ax2.plot(error, label=f'm = {m}')
    ax2.set_title('Estimation Error vs. Iteration')
    ax2.set_xlabel('Iteration (k)'); ax2.set_ylabel('Error ||wk - E[X]||')
    ax2.legend(); ax2.grid(True); ax2.set_yscale('log')
    
    plt.savefig('mbgd_results.png')
    print("Saved MBGD results plot to 'mbgd_results.png'")
    plt.close()

# --- 主函数 ---
def main():
    # b) 生成400个样本
    samples = generate_samples(NUM_SAMPLES, SIDE_LENGTH)
    
    # c) SGD实验
    print("--- Running SGD experiments (Part c) ---")
    sgd_trajectories = {}
    sgd_errors = {}
    
    # 定义不同的学习率
    learning_rate_schedules = {
        'αk = 1/k': lambda k: 1.0 / k,
        'αk = 0.005': lambda k: 0.005,
        'αk = 0.5/k': lambda k: 0.5 / k  # 示例: c1=5
    }
    
    for name, schedule in learning_rate_schedules.items():
        print(f"Running SGD with {name}...")
        trajectory, error = gradient_descent(samples, INITIAL_W, schedule, batch_size=1)
        sgd_trajectories[name] = trajectory
        sgd_errors[name] = error
    
    plot_sgd_results(samples, sgd_trajectories, sgd_errors)

    # d) MBGD实验
    print("\n--- Running MBGD experiments (Part d) ---")
    mbgd_trajectories = {}
    mbgd_errors = {}
    
    batch_sizes = [1, 10, 50, 100]
    mbgd_schedule = lambda k: 1.0 / k
    
    for m in batch_sizes:
        print(f"Running MBGD with m = {m}...")
        trajectory, error = gradient_descent(samples, INITIAL_W, mbgd_schedule, batch_size=m)
        mbgd_trajectories[m] = trajectory
        mbgd_errors[m] = error
        
    plot_mbgd_results(samples, mbgd_trajectories, mbgd_errors)
    
    print("\nAll tasks completed successfully.")

if __name__ == "__main__":
    main()