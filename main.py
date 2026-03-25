import numpy as np
from pettingzoo.sisl import multiwalker_v9
import os
# 假設你的演算法檔案命名為 algorithm.py
from Algorithm import Algorithm
from torch.utils.tensorboard import SummaryWriter
def main():
    # 1. 初始化 Multiwalker 環境
    # 訓練時先關閉 render 以提升速度。想看視覺化時可改為 render_mode="human"
    #env = multiwalker_v9.parallel_env(render_mode=None, shared_reward=True)
    env = multiwalker_v9.parallel_env(render_mode="human", shared_reward=True)
    # 取得環境參數
    possible_agents = env.possible_agents  # ['walker_0', 'walker_1', 'walker_2']
    n_agents = len(possible_agents)        # 3
    action_num = 4                         # 每個 walker 4 個關節連續動作
    state_dim = 31                         # 每個 walker 的觀察維度
    state_g_dim = state_dim * n_agents     # Global State: 31 * 3 = 93

    # 2. 實例化你的 Feudal RLIR 演算法
    alg = Algorithm(
        action_num=action_num,
        n_agents=n_agents,
        state_dim=state_dim,
        state_g_dim=state_g_dim
    )
    log_dir = "./log/multiwalker_exp_1"  
    # (這等同於 C:\Users\P\Desktop\Multiwalker\log\multiwalker_exp_1)
    
    writer = SummaryWriter(log_dir=log_dir)
    max_episodes = 1000

    # 3. 開始訓練迴圈
    for episode in range(max_episodes):
        observations, infos = env.reset()
        alg.episode_reset()

        # 初始化上一回合的變數
        reward_ext = None
        done = False
        step_count = 0
        episode_reward = 0.0

        # 當還有 agent 存活時
        while env.agents:
            # --- A. 狀態對齊與建立 Global State ---
            local_state = []
            alive_mask = []
            
            for agent in possible_agents:
                if agent in observations:
                    local_state.append(observations[agent])
                    alive_mask.append(1.0)
                else:
                    # 如果 agent 已經死亡，填補 0
                    local_state.append(np.zeros(state_dim, dtype=np.float32))
                    alive_mask.append(0.0)
            
            local_state_np = np.array(local_state, dtype=np.float32)  # shape: (3, 31)
            global_state_np = local_state_np.flatten()                # shape: (93,)

            # --- B. 透過演算法取得動作 ---
            # 這裡的 done 傳 False，因為迴圈還在跑
            actions_np = alg.sample_action(
                local_state=local_state_np,
                global_state=global_state_np,
                reward_ext=reward_ext,
                done=False, 
                alive_mask=alive_mask
            )

            # --- C. 將動作打包成 PettingZoo 接受的字典格式 ---
            env_actions = {}
            for i, agent in enumerate(possible_agents):
                if alive_mask[i] == 1.0:
                    # actions_np[i] 會是一個長度為 4 的 numpy array
                    env_actions[agent] = actions_np[i]

            # --- D. 與環境互動 ---
            next_observations, rewards, terminations, truncations, infos = env.step(env_actions)

            # --- E. 準備下一次迴圈的資料 ---
            observations = next_observations
            
            # 從 rewards 字典中提取所有 agent 的 reward (死亡的給 0)
            # 因為 Multiwalker 預設是 shared_reward，其實大家拿到的數字都一樣
            reward_ext = [rewards.get(agent, 0.0) for agent in possible_agents]
            
            episode_reward += sum(reward_ext) / max(sum(alive_mask), 1) # 簡單紀錄平均獎勵
            step_count += 1

        # --- F. 回合結束 (Episode Done) ---
        # 由於演算法是「下一步才存上一步的 Reward」，
        # 當迴圈結束時，我們必須多戳一次 sample_action，把最後的 Done 和 Reward 送進去！
        
        # 使用最後一次的 state，但標記 done=True
        alg.sample_action(
            local_state=local_state_np, 
            global_state=global_state_np,
            reward_ext=reward_ext,
            done=True,
            alive_mask=alive_mask
        )

        print(f"Episode: {episode + 1:4d} | Steps: {step_count:3d} | Total Reward: {episode_reward:8.2f} | Worker Loss: {alg.last_loss_worker:.4f} | Manager Loss: {alg.last_loss_manager:.4f}")
        # 3. 把這回合的數據寫入 TensorBoard
        writer.add_scalar("Train/Episode_Reward", episode_reward, episode)
        writer.add_scalar("Train/Survival_Steps", step_count, episode)
        writer.add_scalar("Loss/Worker_Loss", alg.last_loss_worker, episode)
        writer.add_scalar("Loss/Manager_Loss", alg.last_loss_manager, episode)
        if (episode + 1) % 100 == 0:
            import torch # 確保有 import torch
            # 確保 log 資料夾存在
            os.makedirs(log_dir, exist_ok=True) 
            
            # 定義存檔檔名，例如: model_ep_100.pth
            save_path = os.path.join(log_dir, f"model_ep_{episode + 1}.pth")
            
            # 呼叫你寫好的 save_model，把四個網路與優化器的權重包成字典並存檔
            ckpt_dict = alg.save_model({})
            torch.save(ckpt_dict, save_path)
            print(f"[*] 模型已成功存檔至: {save_path}")

    # 4. 訓練結束後關閉 Writer
    writer.close()
    env.close()
    print("訓練結束！")

if __name__ == "__main__":
    main()