import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. 环境参数定义 (严格按照作业要求) ---
GRID_SIZE = 5
NUM_STATES = GRID_SIZE * GRID_SIZE
NUM_ACTIONS = 5  # a1:上, a2:右, a3:下, a4:左, a5:静止
GAMMA = 0.9      # 折扣率
ALPHA = 0.1      # 学习率
EPISODE_LENGTH = 100000 # 10^5 步

# --- 2. 奖励定义 (严格按照作业要求) ---
R_BOUNDARY = -1.0
R_FORBIDDEN = -1.0
R_TARGET = 1.0
R_OTHER = 0.0

# --- 3. 特殊状态位置 (根据图示推断) ---
# 0-indexed (row, col)
FORBIDDEN_POS = [(1, 1), (1, 2), (2, 2),(3, 1), (3, 3), (4, 1)]  # 橙色格子 (假设图2中的橙色格子位置)
TARGET_POS = [(3, 2)]     # 蓝色格子

# 状态索引转换
FORBIDDEN_STATES = [r * GRID_SIZE + c for r, c in FORBIDDEN_POS]
TARGET_STATES = [r * GRID_SIZE + c for r, c in TARGET_POS]

# --- 辅助函数 ---
def get_pos_from_state(state):
    return state // GRID_SIZE, state % GRID_SIZE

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

# --- Ground Truth 计算 (新增：提取策略) ---
def compute_ground_truth_and_policy():
    print("Computing Ground Truth (V*) and Optimal Policy (pi*)...")
    V = np.zeros(NUM_STATES)
    policy = np.zeros(NUM_STATES, dtype=int)
    THETA = 1e-6
    
    # 1. 值迭代计算 V*
    while True:
        delta = 0
        for s in range(NUM_STATES):
            v = V[s]
            q_values = []
            for a in range(NUM_ACTIONS):
                next_s, r = get_next_state_and_reward(s, a)
                q_values.append(r + GAMMA * V[next_s])
            V[s] = max(q_values)
            delta = max(delta, abs(v - V[s]))
        if delta < THETA:
            break
            
    # 2. 提取最优策略 pi*
    for s in range(NUM_STATES):
        q_values = []
        for a in range(NUM_ACTIONS):
            next_s, r = get_next_state_and_reward(s, a)
            q_values.append(r + GAMMA * V[next_s])
        policy[s] = np.argmax(q_values)
        
    print("Ground Truth computed.")
    return V, policy

# --- Q-Learning 实现 ---
def q_learning(epsilon, ground_truth_V):
    print(f"Running Q-Learning with epsilon={epsilon}...")
    Q = np.zeros((NUM_STATES, NUM_ACTIONS))
    state_history = [] 
    error_history = []
    curr_state = 0 
    
    for step in range(EPISODE_LENGTH):
        if step < 100:
            state_history.append(curr_state)
            
        if np.random.rand() < epsilon:
            action = np.random.randint(NUM_ACTIONS)
        else:
            max_q = np.max(Q[curr_state])
            best_actions = np.where(Q[curr_state] == max_q)[0]
            action = np.random.choice(best_actions)
            
        next_state, reward = get_next_state_and_reward(curr_state, action)
        
        best_next_q = np.max(Q[next_state])
        td_target = reward + GAMMA * best_next_q
        Q[curr_state, action] += ALPHA * (td_target - Q[curr_state, action])
        
        current_V = np.max(Q, axis=1)
        error = np.mean(np.abs(ground_truth_V - current_V))
        error_history.append(error)
        
        curr_state = next_state
        
    return state_history, error_history, Q

# --- 绘图函数 ---
def plot_trajectory(trajectory, epsilon):
    fig, ax = plt.subplots(figsize=(6, 6))
    for x in range(GRID_SIZE + 1):
        ax.axhline(x, lw=1, color='k', zorder=1)
        ax.axvline(x, lw=1, color='k', zorder=1)
        
    for s in TARGET_STATES:
        r, c = get_pos_from_state(s)
        ax.add_patch(patches.Rectangle((c, GRID_SIZE-1-r), 1, 1, facecolor='cyan', alpha=0.5))
    for s in FORBIDDEN_STATES:
        r, c = get_pos_from_state(s)
        ax.add_patch(patches.Rectangle((c, GRID_SIZE-1-r), 1, 1, facecolor='orange', alpha=0.5))
        
    xs = [get_pos_from_state(s)[1] + 0.5 for s in trajectory]
    ys = [GRID_SIZE - 1 - get_pos_from_state(s)[0] + 0.5 for s in trajectory]
    
    ax.plot(xs, ys, marker='o', markersize=4, linestyle='-', linewidth=1, color='g', alpha=0.7)
    ax.plot(xs[0], ys[0], marker='*', markersize=10, color='r')
    
    ax.set_xlim(0, GRID_SIZE); ax.set_ylim(0, GRID_SIZE)
    ax.set_aspect('equal'); ax.axis('off')
    plt.title(f'Trajectory (epsilon={epsilon})')
    plt.tight_layout()
    plt.savefig(f'trajectory_eps_{epsilon}.png')
    plt.close()

def plot_error(error_history, epsilon):
    plt.figure(figsize=(10, 5))
    plt.plot(error_history, linewidth=0.5)
    plt.xlabel('Steps'); plt.ylabel('Error |V_true - V_est|')
    plt.title(f'Convergence (epsilon={epsilon})')
    plt.grid(True); plt.yscale('log')
    plt.tight_layout()
    plt.savefig(f'error_eps_{epsilon}.png')
    plt.close()

# --- 新增：绘制 Ground Truth (图3) ---
def plot_ground_truth(V, policy):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 绘制热力图背景 (根据 V 值)
    im = ax.imshow(V.reshape(GRID_SIZE, GRID_SIZE), cmap='YlGn', interpolation='nearest')
    
    # 动作箭头配置
    # 0:上, 1:右, 2:下, 3:左, 4:静止
    action_arrows = {0: (0, -0.3), 1: (0.3, 0), 2: (0, 0.3), 3: (-0.3, 0), 4: (0, 0)}
    
    for s in range(NUM_STATES):
        r, c = get_pos_from_state(s)
        
        # 1. 显示状态值
        text_color = 'black' if V[s] < np.max(V)/2 else 'white' # 根据背景深浅调整字体颜色
        ax.text(c, r, f"{V[s]:.2f}", ha="center", va="center", color=text_color, fontweight='bold', fontsize=10)
        
        # 2. 绘制策略箭头 (避开特殊区域上的箭头，虽然它们也有策略)
        # 如果要完全复刻图3，特殊区域也画箭头
        a = policy[s]
        dx, dy = action_arrows[a]
        if a == 4: # 静止画个圆点
            ax.scatter(c + 0.2, r + 0.2, s=20, c='blue', marker='o')
        else:
            # 偏移一点位置画箭头，以免遮挡文字
            ax.arrow(c, r, dx, dy, head_width=0.1, head_length=0.1, fc='blue', ec='blue', alpha=0.6)

    # 标记特殊区域边框
    for s in FORBIDDEN_STATES:
        r, c = get_pos_from_state(s)
        rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=2, edgecolor='orange', facecolor='none')
        ax.add_patch(rect)
    for s in TARGET_STATES:
        r, c = get_pos_from_state(s)
        rect = patches.Rectangle((c-0.5, r-0.5), 1, 1, linewidth=2, edgecolor='cyan', facecolor='none')
        ax.add_patch(rect)

    ax.set_title("Ground Truth: Optimal Value & Policy")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig('ground_truth.png')
    print("Saved ground truth plot to 'ground_truth.png'")
    plt.close()

# --- 主函数 ---
def main():
    # 1. 计算 Ground Truth 并获取最优策略
    ground_truth_V, optimal_policy = compute_ground_truth_and_policy()
    
    # 2. 绘制并保存 Ground Truth 图 (这是作业要求的图3)
    plot_ground_truth(ground_truth_V, optimal_policy)
    
    # 3. 对不同的 epsilon 进行实验
    epsilons = [1.0, 0.5, 0.1]
    
    for eps in epsilons:
        traj, err_hist, Q_table = q_learning(eps, ground_truth_V)
        plot_trajectory(traj, eps)
        plot_error(err_hist, eps)
        
    print("All tasks completed.")

if __name__ == "__main__":
    main()