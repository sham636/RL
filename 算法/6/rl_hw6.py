import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import itertools

# --- 1. 环境参数定义 ---
GRID_SIZE = 5
NUM_STATES = GRID_SIZE * GRID_SIZE
NUM_ACTIONS = 5  # 0:上, 1:右, 2:下, 3:左, 4:静止
GAMMA = 0.9      # 折扣率

# --- 2. 奖励定义 ---
R_BOUNDARY = -1.0
R_FORBIDDEN = -1.0
R_TARGET = 1.0
R_OTHER = 0.0

# --- 3. 特殊状态位置 (根据图1) ---
FORBIDDEN_POS = [(1, 1), (1, 2), (2, 2),(3, 1), (3, 3), (4, 1)]  # 橙色格子 (假设图2中的橙色格子位置)
TARGET_POS = [(3, 2)]     # 蓝色格子

FORBIDDEN_STATES = [r * GRID_SIZE + c for r, c in FORBIDDEN_POS]
TARGET_STATES = [r * GRID_SIZE + c for r, c in TARGET_POS]

# --- 辅助函数 ---
def get_pos_from_state(state):
    return state // GRID_SIZE, state % GRID_SIZE

def get_state_from_pos(r, c):
    return r * GRID_SIZE + c

def get_next_state_and_reward(s, a):
    row, col = get_pos_from_state(s)
    
    # 动作映射: 0:上, 1:右, 2:下, 3:左, 4:静止
    if a == 0:   next_row, next_col = row - 1, col
    elif a == 1: next_row, next_col = row, col + 1
    elif a == 2: next_row, next_col = row + 1, col
    elif a == 3: next_row, next_col = row, col - 1
    else:        next_row, next_col = row, col
        
    reward = R_OTHER
    
    # 撞墙检测
    if next_row < 0 or next_row >= GRID_SIZE or next_col < 0 or next_col >= GRID_SIZE:
        next_row, next_col = row, col 
        reward = R_BOUNDARY
    
    next_state = next_row * GRID_SIZE + next_col
    
    # 特殊区域检测
    if next_state in TARGET_STATES:
        reward = R_TARGET
    elif next_state in FORBIDDEN_STATES:
        reward = R_FORBIDDEN
        
    return next_state, reward

# --- Ground Truth 计算 (策略评估) ---
def compute_ground_truth():
    print("Computing Ground Truth V_pi...")
    V = np.zeros(NUM_STATES)
    THETA = 1e-6
    # 策略 π(a|s) = 0.2 对所有 a
    prob = 0.2
    
    while True:
        delta = 0
        for s in range(NUM_STATES):
            v = V[s]
            expected_value = 0
            for a in range(NUM_ACTIONS):
                next_s, r = get_next_state_and_reward(s, a)
                expected_value += prob * (r + GAMMA * V[next_s])
            V[s] = expected_value
            delta = max(delta, abs(v - V[s]))
        if delta < THETA:
            break
    return V

# --- 特征构造函数 ---
# 归一化坐标到 [0, 1]
def normalize_state(s):
    r, c = get_pos_from_state(s)
    return r / (GRID_SIZE - 1), c / (GRID_SIZE - 1)

# 多项式特征
def get_polynomial_features(s, order):
    x, y = normalize_state(s)
    # order 1: [1, x, y] (R^3)
    if order == 1:
        return np.array([1, x, y])
    # order 2: [1, x, y, x^2, y^2, xy] (R^6)
    elif order == 2:
        return np.array([1, x, y, x**2, y**2, x*y])
    # order 3: [1, x, y, x^2, y^2, xy, x^3, y^3, x^2y, xy^2] (R^10)
    elif order == 3:
        return np.array([1, x, y, x**2, y**2, x*y, x**3, y**3, (x**2)*y, x*(y**2)])
    return np.array([1])

# 傅立叶特征
def get_fourier_features(s, order):
    x, y = normalize_state(s)
    state_vec = np.array([x, y])
    features = []
    # 构造系数 c = [c1, c2], 其中 0 <= ci <= order
    for i in range(order + 1):
        for j in range(order + 1):
            c = np.array([i, j])
            features.append(np.cos(np.pi * np.dot(c, state_vec)))
    return np.array(features) # R^((order+1)^2) -> q=1: R^4, q=2: R^9, q=3: R^16

# --- TD-Linear 算法 ---
def td_linear(episodes_data, feature_func, feature_dim, alpha=0.01, ground_truth_V=None):
    weights = np.zeros(feature_dim)
    rmse_history = []
    
    # 预计算所有状态的特征向量，加速误差计算
    all_state_features = np.zeros((NUM_STATES, feature_dim))
    for s in range(NUM_STATES):
        all_state_features[s] = feature_func(s)
        
    for episode in episodes_data:
        # 初始状态 s 从 episode 数据中获取
        for s, a, r, next_s in episode:
            phi_s = feature_func(s)
            phi_next_s = feature_func(next_s)
            
            # V(s) = w^T * phi(s)
            v_s = np.dot(weights, phi_s)
            v_next_s = np.dot(weights, phi_next_s)
            
            # TD Error: delta = R + gamma * V(S') - V(S)
            td_error = r + GAMMA * v_next_s - v_s
            
            # Update: w = w + alpha * delta * phi(s)
            weights += alpha * td_error * phi_s
            
        # 计算 RMSE (Root Mean Squared Error)
        if ground_truth_V is not None:
            V_est = np.dot(all_state_features, weights)
            mse = np.mean((ground_truth_V - V_est)**2)
            rmse = np.sqrt(mse)
            rmse_history.append(rmse)
            
    return weights, rmse_history

# --- 数据生成 ---
def generate_episodes(num_episodes, steps_per_episode):
    print(f"Generating {num_episodes} episodes...")
    data = []
    for _ in range(num_episodes):
        episode = []
        # 随机选择一个 "状态-动作对" 开始 -> 意味着随机选初始状态
        s = np.random.randint(NUM_STATES)
        for _ in range(steps_per_episode):
            # 策略是均匀随机: 0.2概率选择任一动作
            a = np.random.randint(NUM_ACTIONS)
            next_s, r = get_next_state_and_reward(s, a)
            episode.append((s, a, r, next_s))
            s = next_s
        data.append(episode)
    return data

# --- 可视化 ---
def plot_results(poly_results, fourier_results, ground_truth_V):
    # 1. RMSE 收敛图
    plt.figure(figsize=(14, 6))
    
    # 多项式特征 RMSE
    plt.subplot(1, 2, 1)
    for name, res in poly_results.items():
        plt.plot(res['rmse'], label=name)
    plt.title('RMSE vs Episodes (Polynomial Basis)')
    plt.xlabel('Episode')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True)
    
    # 傅立叶特征 RMSE
    plt.subplot(1, 2, 2)
    for name, res in fourier_results.items():
        plt.plot(res['rmse'], label=name)
    plt.title('RMSE vs Episodes (Fourier Basis)')
    plt.xlabel('Episode')
    plt.ylabel('RMSE')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('rmse_convergence.png')
    print("Saved 'rmse_convergence.png'")
    
    # 2. 3D 状态值图 (选择效果最好的模型)
    # 修复 Key Error: 确保这里使用的 key 与 main 中定义的一致
    best_poly_w = poly_results['Poly R^10']['weights']
    best_fourier_w = fourier_results['Fourier q=3 (R^16)']['weights'] # 修正了这里
    
    plot_3d_value_surface(ground_truth_V, "Ground Truth V_pi", "v_ground_truth_3d.png")
    plot_3d_value_surface_from_weights(best_poly_w, lambda s: get_polynomial_features(s, 3), "TD-Linear (Poly R^10)", "v_poly_3d.png")
    plot_3d_value_surface_from_weights(best_fourier_w, lambda s: get_fourier_features(s, 3), "TD-Linear (Fourier q=3)", "v_fourier_3d.png")

def plot_3d_value_surface(V, title, filename):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    x = np.arange(GRID_SIZE)
    y = np.arange(GRID_SIZE)
    X, Y = np.meshgrid(x, y)
    
    # V 是 1D array，需要 reshape 对应网格
    # 注意: matplotlib 的 meshgrid X 对应列索引(col), Y 对应行索引(row)
    # 我们之前的 V reshape 是 (row, col)，所以需要注意匹配
    Z = V.reshape(GRID_SIZE, GRID_SIZE)
    
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
    ax.set_title(title)
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    ax.set_zlabel('Value')
    ax.view_init(elev=30, azim=225) # 调整视角以匹配文档图示
    plt.colorbar(surf, shrink=0.5, aspect=5)
    plt.savefig(filename)
    print(f"Saved '{filename}'")
    plt.close()

def plot_3d_value_surface_from_weights(weights, feature_func, title, filename):
    V_est = np.zeros(NUM_STATES)
    for s in range(NUM_STATES):
        V_est[s] = np.dot(weights, feature_func(s))
    plot_3d_value_surface(V_est, title, filename)
    
    # 顺便打印 5x5 表格
    print(f"\n--- {title} (5x5 Table) ---")
    print(V_est.reshape(GRID_SIZE, GRID_SIZE).round(2))

# --- 主函数 ---
def main():
    # 1. Ground Truth
    ground_truth_V = compute_ground_truth()
    print("Ground Truth V_pi (5x5):\n", ground_truth_V.reshape(GRID_SIZE, GRID_SIZE).round(2))
    
    # 2. 生成数据
    # "500 个 episodes；每个 episode 有 500 步"
    episodes_data = generate_episodes(num_episodes=500, steps_per_episode=500)
    
    # 3. 实验配置
    alpha_poly = 0.0005 # 学习率，多项式通常需要较小
    alpha_fourier = 0.001
    
    # 4. 多项式特征实验
    print("\nRunning Polynomial Experiments...")
    poly_configs = [
        ('Poly R^3', 1, 3),
        ('Poly R^6', 2, 6),
        ('Poly R^10', 3, 10)
    ]
    poly_results = {}
    for name, order, dim in poly_configs:
        print(f"  Training {name}...")
        w, rmse = td_linear(episodes_data, lambda s: get_polynomial_features(s, order), dim, alpha=alpha_poly, ground_truth_V=ground_truth_V)
        poly_results[name] = {'weights': w, 'rmse': rmse}
        
    # 5. 傅立叶特征实验
    print("\nRunning Fourier Experiments...")
    fourier_configs = [
        ('Fourier q=1 (R^4)', 1, 4),
        ('Fourier q=2 (R^9)', 2, 9),
        ('Fourier q=3 (R^16)', 3, 16)
    ]
    fourier_results = {}
    for name, order, dim in fourier_configs:
        print(f"  Training {name}...")
        w, rmse = td_linear(episodes_data, lambda s: get_fourier_features(s, order), dim, alpha=alpha_fourier, ground_truth_V=ground_truth_V)
        fourier_results[name] = {'weights': w, 'rmse': rmse}
        
    # 6. 可视化
    plot_results(poly_results, fourier_results, ground_truth_V)
    
    print("\nAll tasks completed.")

if __name__ == "__main__":
    main()