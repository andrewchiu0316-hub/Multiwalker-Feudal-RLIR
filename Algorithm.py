from model import RLIR_ManagerAgent, RLIR_WorkerAgent

import torch
import torch.nn.functional as F
from types import SimpleNamespace
import os
import numpy as np   
import yaml

class Algorithm:
    """
    Feudal RLIR 演算法：
    - 1 個 Manager：吃 global state，每 c_steps 產生 goal，拿外在獎勵做 n-step actor-critic。
    - 多個 Worker：吃 local state + 各自 goal，用 Continuous (Normal) 決策 + value head，reward=內在+外在。
    - on-policy：每 c_steps 收一段 segment 再 train 一次，不用 replay buffer。
    """
    def __init__(self, action_num: int, **kwargs):
        # 1. 宣告裝置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 2. 讀取 Config (替換掉原本的 utils)
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
        with open(config_path, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f)
            
        # 轉成 namespace，方便用 args.xxx 存取
        self.cfg = cfg_dict
        self.args = SimpleNamespace(**cfg_dict)

        # ----------------- 來自 main.py / Worksapce 的基本資訊 -----------------
        self.action_num  = action_num
        self.n_agents    = kwargs["n_agents"]
        self.state_l_dim = kwargs["state_dim"]      # local state 維度
        self.state_g_dim = kwargs["state_g_dim"]    # global state 維度

        # 塞進 args 給網路使用
        self.args.n_agents  = self.n_agents
        self.args.n_actions = self.action_num

        # ----------------- 超參：全部從 config.yaml 讀 -----------------
        self.gamma        = self.cfg["gamma"]
        self.lam          = self.cfg["lambda"]
        self.c_steps      = self.cfg["c_steps"]
        self.alpha_int    = self.cfg["alpha"]          # 內在獎勵權重
        self.eta_ext      = self.cfg["eta"]            # 外在獎勵權重
        self.beta_mgr_v   = self.cfg["beta"]           # manager value loss 權重
        self.entropy_coef = self.cfg["entropy_coef"]

        # ----------------- 將 goal 維度綁定到 local state 維度 -----------------
        self.goal_dim = self.state_l_dim
        self.state_dim_d = self.state_l_dim
        self.args.goal_dim = self.goal_dim
        self.args.state_dim_d = self.state_dim_d

        # ----------------- 建立 Manager / Worker 網路 -----------------
        self.manager = RLIR_ManagerAgent(
            input_shape=self.state_g_dim,
            args=self.args
        ).to(self.device)

        self.worker = RLIR_WorkerAgent(
            input_shape=self.state_l_dim,
            args=self.args
        ).to(self.device)

        # Optimizers
        mgr_lr = self.cfg["manager_lr"]
        wkr_lr = self.cfg["worker_lr"]

        self.manager_opt = torch.optim.Adam(self.manager.parameters(), lr=mgr_lr)
        self.worker_opt  = torch.optim.Adam(self.worker.parameters(),  lr=wkr_lr)

        # 初始化 RNN hidden
        self.manager_hidden = self.manager.init_hidden(batch_size=1)
        self.worker_hidden  = self.worker.init_hidden(batch_size=1)

        # on-policy segment buffer（一段長度 <= c_steps）
        self.seg_buffer = []   # list[dict]，每個 dict 是一個 time step 的資料
        self.seg_step   = 0

        # 暫存上一個 step 的 (s, g, logp, v)
        self._last_step_cache = None

        # 紀錄最近一次 train 的 loss
        self.last_loss_worker  = 0.0
        self.last_loss_manager = 0.0

    # ----------------- buffer helper -----------------
    def _store_step(self, s_l, s_g, goal, action, logp_w, v_w, logp_m, v_m, r_ext, done, alive_mask):
        """把一個 time step 的資料丟進 segment buffer。"""
        step = {
            "s_l": s_l.detach().clone(),
            "s_g": s_g.detach().clone(),
            "goal": goal.detach().clone(),
            "a": action.detach().clone(),
            "logp_w": logp_w.detach().clone(),
            "v_w": v_w.detach().clone(),
            "logp_m": None if logp_m is None else logp_m.detach().clone(),
            "v_m": None if v_m is None else v_m.detach().clone(),
            "r_ext": float(r_ext),
            "done": bool(done),
            "alive": alive_mask.detach().clone(),
        }
        self.seg_buffer.append(step)
        self.seg_step += 1

    # ----------------- Worker / Manager update -----------------
    def train(self):
        """用 seg_buffer 的一段資料做一次 manager + worker 更新。"""
        if len(self.seg_buffer) == 0:
            return None

        device = self.device
        L = len(self.seg_buffer)        # segment 長度
        A = self.n_agents
        d = self.state_dim_d
        Dl = self.state_l_dim          # local state 維度

        s_l = torch.stack([step["s_l"] for step in self.seg_buffer], dim=0).to(device)
        s_g = torch.stack([step["s_g"] for step in self.seg_buffer], dim=0).to(device)
        goal = torch.stack([step["goal"] for step in self.seg_buffer], dim=0).to(device)
        a = torch.stack([step["a"] for step in self.seg_buffer], dim=0).to(device)
        
        r_ext = torch.as_tensor([step["r_ext"] for step in self.seg_buffer], dtype=torch.float32, device=device)
        done = torch.as_tensor([float(step["done"]) for step in self.seg_buffer], dtype=torch.float32, device=device)
        alive = torch.stack([step["alive"] for step in self.seg_buffer], dim=0).to(device)

        # ================== 1. Worker: 重新 forward ==================
        s_l_seq  = s_l.view(L, 1, A, Dl)
        goal_seq = goal.view(L, 1, A, d)
        h0 = self.worker.init_hidden(batch_size=1)
        
        mu_seq, logstd, v_w_seq, _ = self.worker(s_l_seq, h0, goal_seq)  
        
        mu = mu_seq[:, 0]            # [L, A, action_dim]
        v_w = v_w_seq[:, 0]          # [L, A]
        
        std = torch.exp(logstd).expand_as(mu)
        dist_w = torch.distributions.Normal(mu, std)
        
        # 計算實際採取動作 a 的機率 
        logp_w = dist_w.log_prob(a).sum(dim=-1)   # [L, A]
        
        # ====== Worker reward = 內在 + 外在 ======
        s_l_prev = torch.roll(s_l, shifts=1, dims=0)
        s_l_prev[0] = s_l[0]
        delta_s_l = s_l - s_l_prev
        
        eps = 1e-8
        goal_norm  = F.normalize(goal,      dim=-1, eps=eps)
        delta_norm = F.normalize(delta_s_l, dim=-1, eps=eps)
        r_int = (goal_norm * delta_norm).sum(dim=-1)        # [L, A]
        
        r_ext_agents = r_ext.unsqueeze(-1).expand(L, A)     # [L, A]
        r_w = self.alpha_int * r_int + self.eta_ext * r_ext_agents    # [L, A]
        
        # ----------------- Worker GAE -----------------
        with torch.no_grad():
            v_w_next = torch.zeros_like(v_w)
            v_w_next[:-1] = v_w[1:]
            v_w_next[-1] = 0.0
        
            delta = r_w + self.gamma * (1.0 - done.view(L, 1)) * v_w_next - v_w
            adv = torch.zeros_like(delta)
            gae = torch.zeros(A, device=device)
            for t in reversed(range(L)):
                gae = delta[t] + self.gamma * self.lam * (1.0 - done[t]) * gae
                adv[t] = gae
            R_w = adv + v_w
        
        # ----------------- Worker Loss -----------------
        valid_mask = alive  # [L,A]
        denom = valid_mask.sum().clamp(min=1.0)
        
        worker_policy_loss = - (adv.detach() * logp_w * valid_mask).sum() / denom
        worker_value_loss  = ((R_w.detach() - v_w)**2 * valid_mask).sum() / denom
        
        entropy = dist_w.entropy().sum(dim=-1)
        worker_entropy = (entropy * valid_mask).sum() / denom
        worker_loss = worker_policy_loss + worker_value_loss - self.entropy_coef * worker_entropy

        # ================== 2. Manager ==================
        s_g_seq = s_g.view(L, 1, -1)
        h_m0 = self.manager.init_hidden(batch_size=1)
        _, _, v_m_seq, _ = self.manager(s_g_seq, h_m0)
        v_m = v_m_seq[:, 0]
        
        t_anchor = L - 1
        with torch.no_grad():
            R_ext_anchor = torch.tensor(0.0, device=device)
            discount = 1.0
            for t in range(L):
                R_ext_anchor = R_ext_anchor + discount * r_ext[t]
                discount *= self.gamma
                if done[t].item() > 0.5:
                    break
            if done[t_anchor].item() > 0.5:
                v_bootstrap = torch.tensor(0.0, device=device)
            else:
                v_bootstrap = v_m[t_anchor]
            R_ext_anchor = R_ext_anchor + discount * v_bootstrap
        
        A_mgr_anchor = R_ext_anchor - v_m[t_anchor]
        
        delta_mgr = (s_l[t_anchor] - s_l[0]).reshape(-1)
        goal_anchor = goal[t_anchor].reshape(-1)
        
        delta_norm = F.normalize(delta_mgr.unsqueeze(0), dim=-1, eps=1e-8)
        goal_norm  = F.normalize(goal_anchor.unsqueeze(0), dim=-1, eps=1e-8)
        cos_anchor = F.cosine_similarity(delta_norm, goal_norm, dim=-1)[0]
        
        manager_policy_loss = - A_mgr_anchor.detach() * cos_anchor
        manager_value_loss  = (R_ext_anchor.detach() - v_m[t_anchor]) ** 2
        manager_loss = manager_policy_loss + self.beta_mgr_v * manager_value_loss

        # ================== 3. 反向傳遞 ==================
        self.worker_opt.zero_grad()
        worker_loss.backward(retain_graph=True)
        torch.nn.utils.clip_grad_norm_(self.worker.parameters(), max_norm=5.0)
        self.worker_opt.step()

        self.manager_opt.zero_grad()
        manager_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.manager.parameters(), max_norm=5.0)
        self.manager_opt.step()

        self.last_loss_worker  = float(worker_loss.item())
        self.last_loss_manager = float(manager_loss.item())

        self.seg_buffer = []
        self.seg_step   = 0

        return self.last_loss_worker + self.last_loss_manager

    # ----------------- sample_action -----------------
    def sample_action(self, local_state, global_state, reward_ext, done, alive_mask):
        device = self.device
        A = self.n_agents

        if isinstance(local_state, np.ndarray):
            local_state_arr = local_state.astype(np.float32, copy=False)
        else:
            local_state_arr = np.asarray(local_state, dtype=np.float32)
        
        s_l = torch.from_numpy(local_state_arr).to(device=device)
        s_g = torch.as_tensor(global_state, dtype=torch.float32, device=device)
        alive = torch.as_tensor(alive_mask, dtype=torch.float32, device=device)

        if reward_ext is not None and self._last_step_cache is not None:
            if isinstance(reward_ext, (list, tuple)):
                r_ext_scalar = float(sum(reward_ext) / max(len(reward_ext), 1))
            else:
                r_ext_scalar = float(reward_ext)

            cache = self._last_step_cache
            self._store_step(
                s_l=cache["s_l"], s_g=cache["s_g"], goal=cache["goal"], action=cache["action"],
                logp_w=cache["logp_w"], v_w=cache["v_w"], logp_m=cache.get("logp_m", None),
                v_m=cache.get("v_m", None), r_ext=r_ext_scalar, done=cache["done"], alive_mask=cache["alive"]
            )

        if (self.seg_step >= self.c_steps) or (reward_ext is not None and self._last_step_cache is not None and self._last_step_cache["done"]):
            with torch.enable_grad():
                self.train()

        new_segment = (self.seg_step == 0)

        if new_segment:
            sg_seq = s_g.view(1, 1, -1)
            goals_seq, logp_m_seq, values_m_seq, self.manager_hidden = self.manager(sg_seq, self.manager_hidden)
            goal = goals_seq[0, 0]
            logp_m = logp_m_seq[0, 0]
            v_m = values_m_seq[0]
            self.current_goal  = goal
            self.current_logp_m = logp_m
            self.current_v_m    = v_m
        else:
            goal   = self.current_goal
            logp_m = self.current_logp_m
            v_m    = self.current_v_m

        s_l_seq = s_l.view(1, 1, A, -1)
        goal_seq = goal.view(1, 1, A, -1)

        mu_seq, logstd, v_w_seq, self.worker_hidden = self.worker(s_l_seq, self.worker_hidden, goal_seq)
            
        mu = mu_seq[0, 0]
        v_w = v_w_seq[0, 0]

        std = torch.exp(logstd).expand_as(mu)
        dist_w = torch.distributions.Normal(mu, std)
        
        action = dist_w.sample()
        action = torch.clamp(action, -1.0, 1.0) 
        logp_w = dist_w.log_prob(action).sum(dim=-1)

        self._last_step_cache = {
            "s_l": s_l, "s_g": s_g, "goal": goal, "action": action, "logp_w": logp_w,
            "v_w": v_w, "logp_m": logp_m, "v_m": v_m, "done": bool(done), "alive": alive,
        }

        return action.detach().cpu().numpy()

    # ----------------- Episode 控制 -----------------
    def episode_reset(self):
        self.reset_hidden()

    def reset_hidden(self):
        self.manager_hidden = self.manager.init_hidden(batch_size=1)
        self.worker_hidden  = self.worker.init_hidden(batch_size=1)
        self.seg_buffer = []
        self.seg_step   = 0
        self._last_step_cache = None

    def update_target_network(self):
        return
        
    def save_model(self, ckpt: dict):
        ckpt["manager"] = self.manager.state_dict()
        ckpt["worker"]  = self.worker.state_dict()
        ckpt["manager_opt"] = self.manager_opt.state_dict()
        ckpt["worker_opt"]  = self.worker_opt.state_dict()
        return ckpt

    def load_model(self, ckpt: dict):
        if "manager" in ckpt: self.manager.load_state_dict(ckpt["manager"])
        if "worker" in ckpt: self.worker.load_state_dict(ckpt["worker"])
        if "manager_opt" in ckpt: self.manager_opt.load_state_dict(ckpt["manager_opt"])
        if "worker_opt" in ckpt: self.worker_opt.load_state_dict(ckpt["worker_opt"])
        return self