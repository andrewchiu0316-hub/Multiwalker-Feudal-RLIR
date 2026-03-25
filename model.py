import torch
import torch.nn as nn
import torch.nn.functional as F


class RLIR_ManagerAgent(nn.Module):
    """
    Feudal Manager 網路

    - Input:
        state_seq : [T, B, state_g_dim]
    - Output:
        goals     : [T, B, n_agents, goal_dim]
        logp      : [T, B, n_agents]       # 每艘船對應 goal 的 log-prob
        values    : [T, B]                 # manager value
        hidden    : (h, c) LSTM hidden
    """
    def __init__(self, input_shape: int, args):
        """
        input_shape: global state 維度 (state_g_dim)
        args 需要至少有:
            args.manager_hidden_dim
            args.goal_dim
            args.n_agents
        """
        super().__init__()
        self.args = args
        self.state_g_dim = input_shape
        self.hidden_dim  = args.manager_hidden_dim
        self.n_agents    = args.n_agents
        self.goal_dim    = args.goal_dim

        # global state -> hidden
        self.fc1 = nn.Linear(self.state_g_dim, self.hidden_dim)
        self.rnn = nn.LSTM(self.hidden_dim, self.hidden_dim, batch_first=False)

        # goal 的均值 μ (一次輸出所有 agent 的 goal)
        self.mu_head = nn.Linear(self.hidden_dim, self.n_agents * self.goal_dim)

        # log σ：用一個可學參數，對所有 agent / 維度共用
        # shape: [goal_dim]，之後會 broadcast 成 [T,B,A,d]
        self.logstd = nn.Parameter(torch.zeros(self.goal_dim))

        # Manager 的 value head
        self.value_head = nn.Linear(self.hidden_dim, 1)

    # -------------------------------------------------
    #  hidden 初始化
    # -------------------------------------------------
    def init_hidden(self, batch_size: int = 1):
        """
        LSTM hidden state 初始化：
            h, c : [1, B, hidden_dim]
        """
        device = next(self.parameters()).device
        h = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(1, batch_size, self.hidden_dim, device=device)
        return (h, c)

    # -------------------------------------------------
    #  前向傳遞
    # -------------------------------------------------
    def forward(self, state_seq, hidden):
        """
        state_seq: [T, B, state_g_dim]
        hidden   : (h, c)  [1, B, hidden_dim]

        return:
            goals : [T, B, n_agents, goal_dim]
            logp  : [T, B, n_agents]
            values: [T, B]
            new_hidden: (h', c')
        """
        # Encode global state
        x = F.relu(self.fc1(state_seq))      # [T,B,H]
        out, (h, c) = self.rnn(x, hidden)    # [T,B,H]
        T, B, H = out.shape

        # ----- Critic -----
        values = self.value_head(out).squeeze(-1)   # [T,B]

        # ----- Goal distribution -----
        mu_flat = self.mu_head(out)                # [T,B,A*d]
        mu = mu_flat.view(T, B, self.n_agents, self.goal_dim)  # [T,B,A,d]

        # logstd: [d] -> [1,1,1,d] -> [T,B,A,d]
        logstd = self.logstd.view(1, 1, 1, self.goal_dim)
        logstd = logstd.expand(T, B, self.n_agents, self.goal_dim)
        logstd = torch.clamp(logstd, -5.0, 1.0)     # 限制一下範圍避免數值爆炸
        std = torch.exp(logstd)

        dist = torch.distributions.Normal(mu, std)

        # 使用 reparameterization 取樣 goal
        goals = dist.rsample()                     # [T,B,A,d]
        # log_prob: [T,B,A,d] -> sum over dim -> [T,B,A]
        logp = dist.log_prob(goals).sum(dim=-1)

        return goals, logp, values, (h, c)


class RLIR_WorkerAgent(nn.Module):
    """
    Feudal Worker 網路

    - Input:
        local_state_seq : [T, B, n_agents, state_l_dim]
        goal_seq        : [T, B, n_agents, goal_dim]
    - Output:
        logits : [T, B, n_agents, n_actions]   # 給 Categorical 用
        values : [T, B, n_agents]             # worker value
        hidden : (h, c)
    """
    def __init__(self, input_shape: int, args):
        """
        input_shape: local state 維度 (state_l_dim)
        args 需要至少有:
            args.worker_hidden_dim
            args.goal_dim
            args.n_agents
            args.n_actions
        """
        super().__init__()
        self.args = args
        self.state_l_dim = input_shape
        self.hidden_dim  = args.worker_hidden_dim
        self.n_agents    = args.n_agents
        self.goal_dim    = args.goal_dim
        self.n_actions   = args.n_actions

        in_dim = self.state_l_dim + self.goal_dim

        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        # 我們把 agents 維度併入 batch：batch_size = B * n_agents
        self.rnn = nn.LSTM(self.hidden_dim, self.hidden_dim, batch_first=False)

        # 改成連續動作的 Actor head (輸出均值)
        self.mu_head = nn.Linear(self.hidden_dim, self.n_actions)
        # 動作的 log standard deviation
        self.logstd = nn.Parameter(torch.zeros(self.n_actions))

        # Critic head：每個 hidden -> 1 value
        self.critic_head = nn.Linear(self.hidden_dim, 1)

    # -------------------------------------------------
    #  hidden 初始化
    # -------------------------------------------------
    def init_hidden(self, batch_size: int = 1):
        """
        Worker 的 LSTM 看到的 batch 大小 = B * n_agents
        所以 hidden 的維度會是 [1, B*A, hidden_dim]
        """
        BA = batch_size * self.n_agents
        device = next(self.parameters()).device
        h = torch.zeros(1, BA, self.hidden_dim, device=device)
        c = torch.zeros(1, BA, self.hidden_dim, device=device)
        return (h, c)

    # -------------------------------------------------
    #  前向傳遞
    # -------------------------------------------------
    def forward(self, local_state_seq, hidden, goal_seq):
        T, B, A, Dl = local_state_seq.shape
        
        x = torch.cat([local_state_seq, goal_seq], dim=-1)
        x = x.view(T, B * A, Dl + self.goal_dim)
        x = F.relu(self.fc1(x))
        out, (h, c) = self.rnn(x, hidden)

        # Actor: 計算連續動作的 mu 並用 Tanh 壓在 [-1, 1] 之間
        mu = self.mu_head(out)                     # [T, B*A, action_dim]
        mu = torch.tanh(mu)                        # Multiwalker 環境要求動作在 [-1, 1]
        mu = mu.view(T, B, A, self.n_actions)     # [T, B, A, action_dim]

        # Critic
        values = self.critic_head(out).squeeze(-1)
        values = values.view(T, B, A)

        # 回傳 mu 與 logstd (後續在 Agent.py 中組成 Normal 分配抽樣)
        return mu, self.logstd, values, (h, c)