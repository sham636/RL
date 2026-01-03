# --- START OF FILE BellmanOptimizationEquation.py ---

import numpy as np
import matplotlib.pyplot as plt
import time

# --- 1. 环境配置 (Environment Configuration) ---

# 网格世界大小
GRID_SIZE = 5

# 折扣率 gamma
GAMMA = 0.9

# 收敛阈值
THETA = 0.001

# 特殊状态位置
TARGET_POS = (3, 2)
# 禁区坐标列表
FORBIDDEN_POS = [(1,1), (1,2), (2,2), (3,1), (3,3), (4,1)]

# 奖励定义
R_TARGET = 1
R_FORBIDDEN = -10
R_BOUNDARY = -1
R_OTHER_STEP = 0

# 动作集: a1(上), a2(右), a3(下), a4(左), a5(不动)
# 使用 (d_row, d_col) 表示移动方向
ACTIONS = {
    'a1': (-1, 0),  # 上
    'a2': (0, 1),   # 右
    'a3': (1, 0),   # 下
    'a4': (0, -1),  # 左
    'a5': (0, 0)    # 不动
}
ACTION_KEYS = list(ACTIONS.keys())

# 用于打印策略的符号
ACTION_SYMBOLS = {
    'a1': '^',
    'a2': '>',
    'a3': 'v',
    'a4': '<',
    'a5': 'o'
}


# --- 2. 辅助函数 (Helper Functions) ---

def is_valid_pos(r, c):
    """检查位置是否在网格内"""
    return 0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE

def get_next_state_and_reward(state, action):
    """
    计算给定状态和动作的下一个状态和即时奖励。
    环境是确定性的。
    """
    r, c = state
    dr, dc = ACTIONS[action]
    next_r, next_c = r + dr, c + dc

    # 检查是否撞到边界
    if not is_valid_pos(next_r, next_c):
        return state, R_BOUNDARY

    next_state = (next_r, next_c)

    # 检查是否到达目标
    if next_state == TARGET_POS:
        return next_state, R_TARGET
        
    # 检查是否进入禁区
    if next_state in FORBIDDEN_POS:
        return next_state, R_FORBIDDEN

    # 普通移动
    return next_state, R_OTHER_STEP

def print_values(V):
    """格式化打印状态值函数 V"""
    print("\n状态值函数 (V-table):")
    for r in range(GRID_SIZE):
        row_str = " | ".join([f"{V[r, c]:8.4f}" for c in range(GRID_SIZE)])
        print(row_str)
    print("-" * (GRID_SIZE * 11))

def print_policy(pi):
    """格式化打印策略 pi"""
    print("\n策略 (Policy π):")
    for r in range(GRID_SIZE):
        row_str = " | ".join([f"  {ACTION_SYMBOLS.get(pi[r, c], ' '):^3} " for c in range(GRID_SIZE)])
        print(row_str)
    print("-" * (GRID_SIZE * 8))


# --- 3. 算法实现 (Algorithm Implementations) ---

def value_iteration(V_optimal=None, track_state=(0,0)):
    """
    值迭代算法
    :param V_optimal: (可选) 用于计算每次迭代的误差
    :param track_state: (可选) 用于追踪其值函数变化的状态
    :return: V, pi, 迭代次数, 状态值历史, 误差历史
    """
    print("--- 开始执行值迭代 (Value Iteration) ---")
    start_time = time.time()

    # 1. 初始化: 状态值函数 V 初始化为 0
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    iterations = 0
    
    # 记录历史数据用于绘图
    value_history = []
    error_history = []

    # 2. 迭代循环
    while True:
        delta = 0  # 本次迭代中 V 的最大变化量
        V_old = V.copy() # 保存旧的V值
        
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)

                q_values = []
                for action in ACTION_KEYS:
                    next_s, reward = get_next_state_and_reward(s, action)
                    # 贝尔曼最优方程核心: R + γ * V(s')
                    q = reward + GAMMA * V_old[next_s]
                    q_values.append(q)
                
                # V(s) = max_a Q(s, a)
                V[s] = max(q_values)
                
        # 计算本次迭代的最大变化量
        delta = np.max(np.abs(V - V_old))
        iterations += 1
        
        # 记录历史数据
        value_history.append(V[track_state])
        if V_optimal is not None:
            error = np.max(np.abs(V - V_optimal))
            error_history.append(error)

        # 3. 检查收敛
        if delta < THETA:
            break
            
    # 4. 提取最优策略
    pi = np.full((GRID_SIZE, GRID_SIZE), '', dtype=object)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = (r, c)
            
            q_values = []
            for action in ACTION_KEYS:
                next_s, reward = get_next_state_and_reward(s, action)
                q = reward + GAMMA * V[next_s]
                q_values.append(q)
            
            # π(s) = argmax_a Q(s, a)
            best_action_idx = np.argmax(q_values)
            pi[s] = ACTION_KEYS[best_action_idx]
            
    end_time = time.time()
    print(f"值迭代收敛于 {iterations} 次迭代, 耗时 {end_time - start_time:.4f} 秒。")
    return V, pi, iterations, value_history, error_history

def policy_iteration(V_optimal=None, track_state=(0,0)):
    """
    策略迭代算法
    :param V_optimal: (可选) 用于计算每次迭代的误差
    :param track_state: (可选) 用于追踪其值函数变化的状态
    :return: V, pi, 迭代次数, 状态值历史, 误差历史
    """
    print("\n--- 开始执行策略迭代 (Policy Iteration) ---")
    start_time = time.time()

    # 1. 初始化: 作业要求: 全部选择 a5
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    pi = np.full((GRID_SIZE, GRID_SIZE), 'a5', dtype=object)
    iterations = 0

    value_history = []
    error_history = []

    while True:
        iterations += 1
        
        # 2. 策略评估 (Policy Evaluation)
        # 迭代计算当前策略 π 下的 V 值，直到收敛
        while True:
            delta = 0
            V_old_eval = V.copy()
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    s = (r, c)
                    action = pi[s]
                    next_s, reward = get_next_state_and_reward(s, action)
                    # 贝尔曼期望方程: R + γ * V(s')
                    V[s] = reward + GAMMA * V_old_eval[next_s]
            
            delta = np.max(np.abs(V - V_old_eval))
            if delta < THETA:
                break
        
        # 记录外层循环每次迭代后的V值
        value_history.append(V[track_state])
        if V_optimal is not None:
            error = np.max(np.abs(V - V_optimal))
            error_history.append(error)

        # 3. 策略改进 (Policy Improvement)
        policy_stable = True
        pi_old = pi.copy()
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)
                
                q_values = []
                for action in ACTION_KEYS:
                    next_s, reward = get_next_state_and_reward(s, action)
                    q = reward + GAMMA * V[next_s]
                    q_values.append(q)
                
                best_action_idx = np.argmax(q_values)
                new_action = ACTION_KEYS[best_action_idx]
                pi[s] = new_action
                
                if new_action != pi_old[s]:
                    policy_stable = False
        
        # 4. 如果策略稳定，则停止
        if policy_stable:
            break
            
    end_time = time.time()
    print(f"策略迭代收敛于 {iterations} 次迭代, 耗时 {end_time - start_time:.4f} 秒。")
    return V, pi, iterations, value_history, error_history

def truncated_policy_iteration(x, V_optimal=None, track_state=(0,0)):
    """
    截断式策略迭代算法
    :param x: 策略评估步骤的迭代次数
    :param V_optimal: (可选) 用于计算每次迭代的误差
    :param track_state: (可选) 用于追踪其值函数变化的状态
    :return: V, pi, 迭代次数, 状态值历史, 误差历史
    """
    print(f"\n--- 开始执行截断式策略迭代 (Truncated Policy Iteration) with x={x} ---")
    start_time = time.time()

    # 1. 初始化
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    pi = np.full((GRID_SIZE, GRID_SIZE), 'a5', dtype=object)
    iterations = 0

    value_history = []
    error_history = []

    # 停止条件与值迭代相同：V函数收敛
    while True:
        V_old_outer = V.copy()

        # 2. 截断式策略评估 (Truncated Policy Evaluation)
        # 只迭代固定的 x 次
        for _ in range(x):
            V_old_eval = V.copy()
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    s = (r, c)
                    action = pi[s]
                    next_s, reward = get_next_state_and_reward(s, action)
                    V[s] = reward + GAMMA * V_old_eval[next_s]

        # 3. 策略改进 (Policy Improvement)
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                s = (r, c)
                q_values = []
                for action in ACTION_KEYS:
                    next_s, reward = get_next_state_and_reward(s, action)
                    q = reward + GAMMA * V[next_s] 
                    q_values.append(q)
                
                best_action_idx = np.argmax(q_values)
                pi[s] = ACTION_KEYS[best_action_idx]

        iterations += 1
        
        # 计算本次外层迭代的 V 变化量
        delta_outer = np.max(np.abs(V - V_old_outer))
        
        # 记录历史数据
        value_history.append(V[track_state])
        if V_optimal is not None:
            error = np.max(np.abs(V - V_optimal))
            error_history.append(error)
        
        # 4. 检查收敛 (使用作业要求的 ||Vk - Vk-1|| < 0.001)
        if delta_outer < THETA:
            break
    
    end_time = time.time()
    print(f"截断式策略迭代 (x={x}) 收敛于 {iterations} 次迭代, 耗时 {end_time - start_time:.4f} 秒。")
    return V, pi, iterations, value_history, error_history


# --- 4. 主程序 (Main Execution) ---

if __name__ == "__main__":
    
    # 定义要追踪的状态，例如左上角 (0,0)
    state_to_track = (0, 0)

    # (Part 1) 运行值迭代，并将其结果作为最优解 V*
    V_vi, pi_vi, iters_vi, history_vi, error_vi_vs_self = value_iteration(track_state=state_to_track)
    print_values(V_vi)
    print_policy(pi_vi)
    
    V_optimal = V_vi # 将值迭代的结果作为基准最优值

    # (Part 1) 运行策略迭代
    V_pi, pi_pi, iters_pi, history_pi, error_pi_vs_vi = policy_iteration(V_optimal=V_optimal, track_state=state_to_track)
    print_values(V_pi)
    print_policy(pi_pi)
    
    # (Part 1 & 2) 运行截断式策略迭代
    tpi_histories = {}
    tpi_error_histories = {}
    tpi_iters = {}
    x_values = [1, 4, 12, 80]
    
    for x in x_values:
        V_tpi, pi_tpi, iters_tpi, history_tpi, error_tpi = truncated_policy_iteration(x=x, V_optimal=V_optimal, track_state=state_to_track)
        tpi_histories[x] = history_tpi
        tpi_error_histories[x] = error_tpi
        tpi_iters[x] = iters_tpi
        
    # --- 5. 绘图 (Plotting) ---
    
    # 设置matplotlib以支持中文显示
    plt.rcParams['font.sans-serif'] = ['SimHei'] 
    plt.rcParams['axes.unicode_minus'] = False 

    # 图1: (任务1) 比较三种算法的收敛速度
    plt.figure(figsize=(12, 8))
    plt.plot(history_vi, label=f'值迭代 (收敛于 {iters_vi} 次)')
    plt.plot(history_pi, label=f'策略迭代 (收敛于 {iters_pi} 次)', marker='o', linestyle='--')
    # 选择一个有代表性的x值进行比较，例如x=4
    plt.plot(tpi_histories[4], label=f'截断式策略迭代 (x=4, 收敛于 {tpi_iters[4]} 次)')
    
    plt.title(f'三种算法对状态 {state_to_track} 的值函数收敛过程比较', fontsize=16)
    plt.xlabel('迭代次数 (Iterations)', fontsize=12)
    plt.ylabel(f'状态 {state_to_track} 的值 (Value of State)', fontsize=12)
    plt.legend()
    plt.grid(True)
    plt.savefig("convergence_speed.png") # 保存图片
    plt.show()

    # 图2: (任务2) 比较不同 x 值的截断式策略迭代的误差收敛情况
    plt.figure(figsize=(12, 8))
    for x in x_values:
        plt.plot(tpi_error_histories[x], label=f'截断式策略迭代 (x = {x})')
    
    plt.title('不同截断深度 $x$ 下截断式策略迭代的误差收敛曲线', fontsize=16)
    plt.xlabel('迭代次数 (Iterations)', fontsize=12)
    plt.ylabel('状态值误差 $||V_k - V^*||_{\infty}$', fontsize=12)
    plt.yscale('log') # 使用对数坐标轴，以更好地显示早期的快速下降
    plt.legend()
    plt.grid(True)
    plt.savefig("truncated_pi_error.png") # 保存图片
    plt.show()