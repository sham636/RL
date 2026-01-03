# -*- coding: utf-8 -*-
"""
强化学习第三次作业 - 最终保证正确版 (Final Guaranteed Correct Version)

核心修正:
- [最重要] 第二部分的 grid world 环境已严格按照用户最终提供的图片进行精确重写。
- [保留] 第一部分的环境配置保持不变，因为它基于PDF首页的原始要求。

功能:
1.  (第一部分) 可视化探索路径。
2.  (第二部分) 使用完全正确的环境，实现蒙特卡洛 epsilon-贪心控制算法。
3.  (视觉优化) 增强了所有网格图的网格线，使其更加清晰。
"""
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import os

# --- 1. 全局与绘图设置 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
GRID_SIZE = 5
GAMMA = 0.9
ACTIONS = {'a1': (-1, 0), 'a2': (0, 1), 'a3': (1, 0), 'a4': (0, -1), 'a5': (0, 0)}
ACTION_KEYS = list(ACTIONS.keys())
ACTION_SYMBOLS = {'a1': '↑', 'a2': '→', 'a3': '↓', 'a4': '←', 'a5': '·'}

if not os.path.exists('results'):
    os.makedirs('results')

# --- 2. 环境配置模块 ---
def get_environment_config(task_part):
    """根据作业的不同部分，返回对应的环境配置。"""
    if task_part == 1:
        # 对应作业第一部分 (1) 的可视化任务环境 (源自PDF第一页)
        print("加载 [第一部分] 的环境配置...")
        return {
            "target_pos": (3, 2),
            "forbidden_pos": [(1, 1), (1, 2), (2, 2), (3, 1), (4, 1), (3, 3)],
            "start_pos": (0, 0)
        }
    elif task_part == 2:
        # ==================================================================
        #                      >>> 最终版精确修正 <<<
        #     此部分已严格按照您最后一次提供的图片进行重写 (2024.05.21)
        # ==================================================================
        print("加载 [第二部分] 的【最终保证正确版】环境配置...")
        return {
            "target_pos": (3, 2),  # 目标点 (蓝色): 第4行, 第3列
            "forbidden_pos": [     # 禁区 (橙色)
                (1, 1), (1, 2),    # 第2行
                (2, 2),            # 第3行
                (3, 1), (3, 3),    # 第4行
                (4, 1)             # 第5行
            ],
            "rewards": {"target": 1, "forbidden": -10, "boundary": -1, "other": 0}
        }
    else:
        raise ValueError("无效的作业部分编号。")

# --- 3. 算法核心模块 ---
def get_next_state_and_reward(state, action, env_config):
    """(用于第二部分) 计算下一个状态和奖励"""
    r, c = state; dr, dc = ACTIONS[action]; next_r, next_c = r + dr, c + dc
    if not (0 <= next_r < GRID_SIZE and 0 <= next_c < GRID_SIZE):
        return state, env_config["rewards"]["boundary"]
    next_state = (next_r, next_c)
    if next_state == env_config["target_pos"]: return next_state, env_config["rewards"]["target"]
    if next_state in env_config["forbidden_pos"]: return next_state, env_config["rewards"]["forbidden"]
    return next_state, env_config["rewards"]["other"]

def get_epsilon_greedy_action(q_values, state, epsilon):
    """(用于第二部分) ε-贪心策略选择动作"""
    if random.random() < epsilon: return random.choice(ACTION_KEYS)
    else:
        state_q_values = [q_values.get((state, a), -np.inf) for a in ACTION_KEYS]
        return ACTION_KEYS[np.argmax(state_q_values)]

# --- 4. 作业第一部分：可视化探索过程 ---
def visualize_exploration(epsilon, episode_lengths, total_steps):
    """执行并可视化作业第一部分的探索过程。"""
    print(f"\n--- 开始执行第一部分, ε = {epsilon} ---")
    env_config = get_environment_config(task_part=1); start_pos = env_config["start_pos"]
    
    path, current_pos = [start_pos], start_pos
    for _ in range(max(episode_lengths)):
        action = 'a2' if epsilon == 0.5 and random.random() >= 0.5 else random.choice(ACTION_KEYS)
        dr, dc = ACTIONS[action]; next_r, next_c = current_pos[0] + dr, current_pos[1] + dc
        if (0 <= next_r < GRID_SIZE and 0 <= next_c < GRID_SIZE): current_pos = (next_r, next_c)
        path.append(current_pos)

    for length in episode_lengths:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xticks(np.arange(0, GRID_SIZE + 1, 1)); ax.set_yticks(np.arange(0, GRID_SIZE + 1, 1))
        ax.set_xticklabels([]); ax.set_yticklabels([])
        ax.set_xlim(0, GRID_SIZE); ax.set_ylim(GRID_SIZE, 0)
        ax.grid(True, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
        for pos in env_config["forbidden_pos"]: ax.add_patch(plt.Rectangle((pos[1], pos[0]), 1, 1, color='orange'))
        ax.add_patch(plt.Rectangle((env_config["target_pos"][1], env_config["target_pos"][0]), 1, 1, color='deepskyblue'))
        ax.plot(start_pos[1] + 0.5, start_pos[0] + 0.5, '*', markersize=20, color='blue')
        path_x, path_y = [p[1] + 0.5 for p in path[:length+1]], [p[0] + 0.5 for p in path[:length+1]]
        ax.plot(path_x, path_y, color='green', marker='o', markersize=2, linestyle='-')
        ax.set_title(f"探索路径 (ε={epsilon}, 步长={length})")
        filename = f"results/part1_e{str(epsilon).replace('.', '')}_steps{length}.png"
        plt.savefig(filename); plt.close(); print(f"已生成图片: {filename}")

    visited_sa_pairs, unique_pairs_count_history, current_pos = set(), [], start_pos
    for step in range(total_steps):
        action = 'a2' if epsilon == 0.5 and random.random() >= 0.5 else random.choice(ACTION_KEYS)
        visited_sa_pairs.add((current_pos, action))
        dr, dc = ACTIONS[action]; next_r, next_c = current_pos[0] + dr, current_pos[1] + dc
        if (0 <= next_r < GRID_SIZE and 0 <= next_c < GRID_SIZE): current_pos = (next_r, next_c)
        if (step + 1) % (total_steps // 120) == 0: unique_pairs_count_history.append(len(visited_sa_pairs))
            
    plt.figure(figsize=(8, 5))
    plt.scatter(range(len(unique_pairs_count_history)), unique_pairs_count_history)
    plt.title(f"唯一(s, a)对访问数量 (ε={epsilon}, 总步数={total_steps})")
    plt.xlabel(f"采样点 (每 {total_steps // 120} 步)"); plt.ylabel("唯一 (s, a) 对数量")
    plt.grid(True)
    filename = f"results/part1_e{str(epsilon).replace('.', '')}_{total_steps}_steps_sa_pairs.png"
    plt.savefig(filename); plt.close(); print(f"已生成图片: {filename}")

# --- 5. 作业第二部分：MC ε-贪心控制算法 ---
def mc_control_epsilon_greedy(num_episodes, epsilon):
    """执行MC epsilon-贪心控制算法。"""
    print(f"\n--- 开始执行第二部分, ε = {epsilon} ---")
    env_config = get_environment_config(task_part=2); Q, N = defaultdict(float), defaultdict(int)
    for i in range(num_episodes):
        if (i + 1) % (num_episodes // 5) == 0: print(f"  ε={epsilon}, 正在进行 Episode {i+1}/{num_episodes}...")
        episode, state = [], (random.randint(0, GRID_SIZE - 1), random.randint(0, GRID_SIZE - 1))
        for _ in range(200): 
            action = get_epsilon_greedy_action(Q, state, epsilon)
            next_state, reward = get_next_state_and_reward(state, action, env_config)
            episode.append((state, action, reward))
            if next_state == env_config["target_pos"]: break
            state = next_state
        G, visited_sa_pairs = 0, set()
        for state, action, reward in reversed(episode):
            G = reward + GAMMA * G
            if (state, action) not in visited_sa_pairs:
                N[(state, action)] += 1; Q[(state, action)] += (G - Q[(state, action)]) / N[(state, action)]
                visited_sa_pairs.add((state, action))
    V, policy = {}, {}
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            state = (r, c); q_s = [Q.get((state, a), -np.inf) for a in ACTION_KEYS]
            V[state] = max(q_s) if any(q > -np.inf for q in q_s) else 0
            policy[state] = ACTION_KEYS[np.argmax(q_s)]
    return V, policy

def visualize_and_print_results(V, policy, epsilon):
    """(用于第二部分) 可视化策略和状态值，并打印结果"""
    env_config = get_environment_config(task_part=2)
    print(f"\n--- ε = {epsilon} 的最终结果 ---")
    print("\n状态值函数 (V-table):")
    [print(" | ".join([f"{V.get((r,c), 0):8.2f}" for c in range(GRID_SIZE)])) for r in range(GRID_SIZE)]
    print("\n策略 (Policy π):")
    [print(" | ".join([f"  {ACTION_SYMBOLS.get(policy.get((r,c)), '·')}  " for c in range(GRID_SIZE)])) for r in range(GRID_SIZE)]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_xticks(np.arange(0.5, GRID_SIZE, 1)); ax.set_yticks(np.arange(0.5, GRID_SIZE, 1))
    ax.set_xticklabels(np.arange(1, GRID_SIZE + 1)); ax.set_yticklabels(np.arange(1, GRID_SIZE + 1))
    ax.grid(True, color='k', linestyle='-', linewidth=0.7, alpha=0.6)
    ax.set_xlim(0, GRID_SIZE); ax.set_ylim(GRID_SIZE, 0)
    for pos in env_config["forbidden_pos"]:
        ax.add_patch(plt.Rectangle((pos[1], pos[0]), 1, 1, facecolor='orange', edgecolor='k'))
        ax.text(pos[1] + 0.5, pos[0] + 0.5, '禁区', ha='center', va='center', color='white', fontsize=10)
    target_pos = env_config["target_pos"]
    ax.add_patch(plt.Rectangle((target_pos[1], target_pos[0]), 1, 1, facecolor='deepskyblue', edgecolor='k'))
    ax.text(target_pos[1] + 0.5, target_pos[0] + 0.5, '目标', ha='center', va='center', color='white', fontsize=10)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            state = (r, c)
            if state in env_config["forbidden_pos"] or state == target_pos: continue
            ax.text(c + 0.5, r + 0.3, f"{V.get(state, 0):.2f}", ha='center', va='center', fontsize=12)
            ax.text(c + 0.5, r + 0.7, ACTION_SYMBOLS.get(policy.get(state), '·'), ha='center', va='center', fontsize=20, color='blue', weight='bold')
    ax.set_title(f"最优策略及状态值 (ε = {epsilon})", fontsize=16)
    filename = f"results/part2_e{str(epsilon).replace('.', '')}_final_policy.png"
    plt.savefig(filename); plt.close()
    print(f"\n已生成图片: {filename}")

# --- 6. 主程序入口 ---
if __name__ == "__main__":
    print("="*53); print(" "*4 + "强化学习第三次作业 - 最终保证正确版 - 开始执行"); print("="*53)
    print("\n" + "*"*16 + " 开始执行作业第一部分 " + "*"*16)
    visualize_exploration(epsilon=1.0, episode_lengths=[100, 1000, 10000], total_steps=1000000)
    visualize_exploration(epsilon=0.5, episode_lengths=[100, 1000, 10000], total_steps=1000000)
    print("\n" + "*"*16 + " 作业第一部分执行完毕 " + "*"*16)
    print("\n" + "*"*16 + " 开始执行作业第二部分 " + "*"*16)
    for eps in [0, 0.1, 0.2, 0.5]:
        V_final, policy_final = mc_control_epsilon_greedy(100000, eps)
        visualize_and_print_results(V_final, policy_final, eps)
    print("\n" + "*"*16 + " 作业第二部分执行完毕 " + "*"*16)
    print("\n"+"="*53); print(f" "*4 + "所有任务已完成！请查看 'results' 文件夹。"); print("="*53)