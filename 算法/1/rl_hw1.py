import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# --- 环境参数 ---
GRID_SIZE = 5
NUM_STATES = GRID_SIZE * GRID_SIZE
NUM_ACTIONS = 4  # 0: Up, 1: Down, 2: Left, 3: Right
GAMMA = 0.9      # 折扣因子
THETA = 1e-6     # 迭代法收敛阈值

# --- 奖励设置 ---
# 默认奖励为 0
R_TARGET = 1.0
R_FORBIDDEN = -1.0
R_BOUNDARY = -1.0

# 特殊状态的位置 (0-indexed)
TARGET_STATES = [13] 
FORBIDDEN_STATES = [11]

def get_state_from_pos(row, col):
    return row * GRID_SIZE + col

def get_pos_from_state(state):
    return state // GRID_SIZE, state % GRID_SIZE

def build_matrices(policy):
    """根据给定策略构建期望奖励向量 r_pi 和状态转移矩阵 P_pi"""
    r_pi = np.zeros(NUM_STATES)
    P_pi = np.zeros((NUM_STATES, NUM_STATES))

    for s in range(NUM_STATES):
        row, col = get_pos_from_state(s)

        # 目标点和禁区是终止状态，转移到自身，奖励为0
        if s in TARGET_STATES or s in FORBIDDEN_STATES:
            P_pi[s, s] = 1.0
            continue

        for a in range(NUM_ACTIONS):
            prob = policy[s, a]
            if prob == 0:
                continue

            next_row, next_col = row, col
            if a == 0:  # Up
                next_row = max(0, row - 1)
            elif a == 1: # Down
                next_row = min(GRID_SIZE - 1, row + 1)
            elif a == 2: # Left
                next_col = max(0, col - 1)
            elif a == 3: # Right
                next_col = min(GRID_SIZE - 1, col + 1)
            
            s_prime = get_state_from_pos(next_row, next_col)
            
            # 确定奖励
            reward = 0.0
            if s_prime in TARGET_STATES:
                reward = R_TARGET
            elif s_prime in FORBIDDEN_STATES:
                reward = R_FORBIDDEN
            elif next_row != row or next_col != col: # 移动了
                if next_row == 0 or next_row == GRID_SIZE - 1 or \
                   next_col == 0 or next_col == GRID_SIZE - 1:
                     # 移动后处于边界
                    if not (row == 0 or row == GRID_SIZE-1 or col == 0 or col == GRID_SIZE-1):
                        # 如果不是从边界撞墙
                        reward = R_BOUNDARY
            
            r_pi[s] += prob * reward
            P_pi[s, s_prime] += prob
            
    return r_pi, P_pi

def solve_closed_form(r_pi, P_pi):
    """解析法求解"""
    I = np.eye(NUM_STATES)
    v_pi = np.linalg.inv(I - GAMMA * P_pi) @ r_pi
    return v_pi

def solve_iterative(r_pi, P_pi):
    """迭代法求解"""
    v = np.zeros(NUM_STATES)
    while True:
        v_old = v.copy()
        v = r_pi + GAMMA * (P_pi @ v)
        if np.max(np.abs(v - v_old)) < THETA:
            break
    return v

def visualize_results(policy, v_pi, title, filename):
    """可视化策略和状态值函数"""
    v_grid = v_pi.reshape((GRID_SIZE, GRID_SIZE))
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(title, fontsize=16)

    # 1. 可视化策略
    ax = axes[0]
    ax.set_title("Policy (π)")
    for s in range(NUM_STATES):
        if s in TARGET_STATES or s in FORBIDDEN_STATES:
            continue
        row, col = get_pos_from_state(s)
        best_a = np.argmax(policy[s])
        dx, dy = 0, 0
        if best_a == 0: dy = 0.4  # Up
        elif best_a == 1: dy = -0.4 # Down
        elif best_a == 2: dx = -0.4 # Left
        elif best_a == 3: dx = 0.4  # Right
        ax.arrow(col, row, dx, dy, head_width=0.2, head_length=0.2, fc='k', ec='k')

    # 绘制特殊格子
    target_pos = get_pos_from_state(TARGET_STATES[0])
    forbidden_pos = get_pos_from_state(FORBIDDEN_STATES[0])
    ax.add_patch(plt.Rectangle((target_pos[1]-0.5, target_pos[0]-0.5), 1, 1, facecolor='cyan', edgecolor='k'))
    ax.add_patch(plt.Rectangle((forbidden_pos[1]-0.5, forbidden_pos[0]-0.5), 1, 1, facecolor='orange', edgecolor='k'))
    
    ax.set_xlim(-0.5, GRID_SIZE - 0.5)
    ax.set_ylim(-0.5, GRID_SIZE - 0.5)
    ax.set_xticks(np.arange(GRID_SIZE))
    ax.set_yticks(np.arange(GRID_SIZE))
    ax.invert_yaxis()
    ax.grid(True)

    # 2. 可视化状态值
    ax = axes[1]
    ax.set_title("State Values (v_π)")
    sns.heatmap(v_grid, annot=True, fmt=".2f", cmap="viridis", ax=ax, cbar=False)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(filename)
    print(f"Saved visualization to {filename}")
    plt.close()


def main():
    # --- 定义四种策略 ---
    # 策略动作编码: 0:Up, 1:Down, 2:Left, 3:Right
    
    # 策略1: 作业图左上
    policy1 = np.zeros((NUM_STATES, NUM_ACTIONS))
    policy1_actions = [3,3,3,3,1, 0,0,3,0,1, 0,0,0,0,1, 0,0,3,0,1, 0,2,2,2,0]
    for s, a in enumerate(policy1_actions):
        policy1[s, a] = 1.0

    # 策略2: 作业图右上
    policy2 = np.zeros((NUM_STATES, NUM_ACTIONS))
    policy2_actions = [3,3,3,1,1, 3,3,1,1,1, 3,3,1,1,1, 3,3,0,0,0, 2,2,0,0,0]
    for s, a in enumerate(policy2_actions):
        policy2[s, a] = 1.0

    # 策略3: 作业图左下
    policy3 = np.zeros((NUM_STATES, NUM_ACTIONS))
    policy3_actions = [1,1,1,1,1, 3,3,1,1,1, 3,3,1,1,1, 3,3,0,0,0, 2,0,0,0,0]
    for s, a in enumerate(policy3_actions):
        policy3[s, a] = 1.0

    # 策略4: 随机策略
    policy4 = np.full((NUM_STATES, NUM_ACTIONS), 0.25)
    
    policies = {
        "Policy 1": policy1,
        "Policy 2": policy2,
        "Policy 3": policy3,
        "Policy 4 (Random)": policy4,
    }

    for i, (name, policy) in enumerate(policies.items()):
        print(f"\n--- Evaluating {name} ---")
        
        # 1. 构建矩阵
        r_pi, P_pi = build_matrices(policy)

        # 2. 解析法求解
        v_closed = solve_closed_form(r_pi, P_pi)
        print("Closed-form Solution Results (v_pi):")
        print(np.round(v_closed.reshape(GRID_SIZE, GRID_SIZE), 2))

        # 3. 迭代法求解
        v_iterative = solve_iterative(r_pi, P_pi)
        print("\nIterative Solution Results (v_pi):")
        print(np.round(v_iterative.reshape(GRID_SIZE, GRID_SIZE), 2))

        # 4. 验证两种方法结果是否一致
        assert np.allclose(v_closed, v_iterative, atol=1e-5), "Solutions do not match!"
        print("\n>>> Closed-form and Iterative solutions match. <<<")

        # 5. 可视化
        visualize_results(policy, v_closed, name, f"policy_{i+1}_results.png")

if __name__ == "__main__":
    main()