import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

def build_net(layer_shape, hidden_activation, output_activation):
    '''Build net with for loop'''
    layers = []
    for j in range(len(layer_shape)-1):
        act = hidden_activation if j < len(layer_shape)-2 else output_activation
        layers += [nn.Linear(layer_shape[j], layer_shape[j+1]), act()]
    return nn.Sequential(*layers)

class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (optional, works with variable n_tokens)."""
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)  # (max_len, d_model)

    def forward(self, x):
        # x: (seq_len, batch, d_model)
        seq_len = x.size(0)
        return x + self.pe[:seq_len].unsqueeze(1)


class TransformerStateEncoder(nn.Module):
    """
    Encode flat state vector into a feature vector using a Transformer.
    Approaches: project state -> (batch, n_tokens * embed_dim) -> reshape to (n_tokens, batch, embed_dim)
    """
    def __init__(self, state_dim, n_tokens=8, embed_dim=128, n_heads=8, n_layers=2, dim_feedforward=256, dropout=0.1, use_pos_enc=True):
        super().__init__()
        self.state_dim = state_dim
        self.n_tokens = n_tokens
        self.embed_dim = embed_dim

        # project state vector to token embeddings
        self.state_to_tokens = nn.Linear(state_dim, n_tokens * embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads, dim_feedforward=dim_feedforward, dropout=dropout, activation='relu')
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.use_pos_enc = use_pos_enc
        if use_pos_enc:
            self.pos_enc = PositionalEncoding(embed_dim, max_len=n_tokens)
        # final layer norm
        self.ln = nn.LayerNorm(embed_dim)

    def forward(self, state):
        # state: (batch, state_dim)
        batch = state.shape[0]
        tokens = self.state_to_tokens(state)  # (batch, n_tokens * embed_dim)
        tokens = tokens.view(batch, self.n_tokens, self.embed_dim)  # (batch, n_tokens, embed_dim)
        # transformer expects (seq_len, batch, embed)
        tokens = tokens.permute(1, 0, 2).contiguous()  # (n_tokens, batch, embed_dim)
        if self.use_pos_enc:
            tokens = self.pos_enc(tokens)
        encoded = self.transformer_encoder(tokens)  # (n_tokens, batch, embed_dim)
        encoded = encoded.permute(1, 0, 2).contiguous()  # (batch, n_tokens, embed_dim)
        # pool across tokens (mean pool)
        pooled = encoded.mean(dim=1)  # (batch, embed_dim)
        pooled = self.ln(pooled)
        return pooled  # (batch, embed_dim)


class Actor(nn.Module):
    """
    Transformer-based Actor for SAC.
    - state_dim: dimension of state input
    - action_dim: dimension of raw action output before domain-specific packing
    - hid_shape: MLP shape applied after transformer pooled features (list or tuple)
    - Transformer hyperparameters: n_tokens, embed_dim, n_heads, n_layers, dim_feedforward
    Other args kept for compatibility with your original code: M,N,K,power_t,device
    """
    def __init__(self, state_dim, action_dim, hid_shape, M, K, power_t, device,
                 n_experts=4,  # MoE experts 数量
                 n_tokens=8, embed_dim=128, n_heads=8, n_layers=2, dim_feedforward=256, dropout=0.1,
                 hidden_activation=nn.ReLU, output_activation=nn.ReLU):
        super().__init__()
        self.device = device
        self.n_experts = n_experts
        self.M = M
        self.K = K
        self.power_t = power_t

        # --- Transformer encoder 提取状态特征 ---
        self.encoder = TransformerStateEncoder(
            state_dim, n_tokens=n_tokens, embed_dim=embed_dim,
            n_heads=n_heads, n_layers=n_layers,
            dim_feedforward=dim_feedforward, dropout=dropout)

        # --- Experts: 每个是一个 MLP + mu/log_std 层 ---
        layers = [embed_dim] + list(hid_shape)
        self.experts = nn.ModuleList([
            nn.ModuleDict({
                "mlp": build_net(layers, hidden_activation, output_activation),
                "mu": nn.Linear(layers[-1], action_dim),
                "log_std": nn.Linear(layers[-1], action_dim)
            })
            for _ in range(n_experts)
        ])

        # --- Gating 网络 ---
        # 输入同样是 transformer 特征，输出 n_experts 个权重（通过 softmax 归一化）
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, n_experts)
        )

        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20

    def forward(self, state, deterministic=False, with_logprob=True):
        """
        state: (batch, state_dim)
        return: full_action, logp_pi_a
        """
        batch = state.shape[0]
        feat = self.encoder(state)  # (batch, embed_dim)

        # --- Gating 计算权重 ---
        gate_logits = self.gate_net(feat)  # (batch, n_experts)
        gate_weights = F.softmax(gate_logits, dim=-1)  # 保证 sum=1

        # --- 汇总 experts 输出 ---
        mu_all, log_std_all = [], []
        for i in range(self.n_experts):
            net_out = self.experts[i]["mlp"](feat)
            mu_i = self.experts[i]["mu"](net_out)
            log_std_i = self.experts[i]["log_std"](net_out)
            log_std_i = torch.clamp(log_std_i, self.LOG_STD_MIN, self.LOG_STD_MAX)
            mu_all.append(mu_i)
            log_std_all.append(log_std_i)

        # 堆叠 (batch, n_experts, action_dim)
        mu_all = torch.stack(mu_all, dim=1)
        log_std_all = torch.stack(log_std_all, dim=1)
        std_all = torch.exp(log_std_all)

        # --- MoE 融合 ---
        # 权重 shape: (batch, n_experts, 1)
        weights = gate_weights.unsqueeze(-1)
        mu = torch.sum(weights * mu_all, dim=1)
        std = torch.sum(weights * std_all, dim=1)

        dist = Normal(mu, std)
        if deterministic:
            u = mu
        else:
            u = dist.rsample()

        # --- 动作约束 ---
        a = torch.tanh(u)

        if with_logprob:
            # stable tanh-squash correction (from SAC paper)
            # dist.log_prob(u) shape: (batch, action_dim)
            logp_u = dist.log_prob(u)
            # sum over action dims
            logp_u = logp_u.sum(dim=1, keepdim=True)
            # correction term
            # NOTE: use the numerically-stable formula for log(1 - tanh(u)^2) via softplus
            logp_pi_a = logp_u - (2 * (np.log(2) - u - F.softplus(-2 * u))).sum(axis=1, keepdim=True)
        else:
            logp_pi_a = None

        # --- domain-specific packing: build complex precoder and scaled G, and pack Phi ---
        # assume `a` layout: [G_real_flat, G_imag_flat, Phi_raw]
        batch = a.shape[0]
        # compute expected sizes
        GK = self.M * (self.K + 1)
        # ensure a has enough dims
        assert a.shape[1] >= 2 * GK, "Actor output action_dim incompatible with M,K,N"

        G_real = a[:, :GK].reshape(batch, self.M, self.K+1)  # (batch, M, K)
        G_imag = a[:, GK:2*GK].reshape(batch, self.M, self.K+1)  # (batch, M, K)
        # stack to complex tensor (last dim real/imag)
        G_ri = torch.stack([G_real, G_imag], dim=-1)  # (batch, M, K, 2)
        # view as complex
        G_complex = torch.view_as_complex(G_ri.to(torch.float32))  # (batch, M, K), dtype=complex64

        # compute Frobenius norm s = sqrt(trace(G G^H)) robustly
        # G @ G^H -> (batch, M, M), but we only need diagonal sum.
        # compute absolute squared and sum
        abs2 = (G_complex.real ** 2 + G_complex.imag ** 2)  # (batch, M, K)
        s = torch.sqrt(abs2.sum(dim=(1, 2)) + 1e-12)  # (batch,)

        scale = torch.sqrt(torch.tensor(self.power_t, device=self.device, dtype=torch.float32)) / (s + 1e-8)  # (batch,)
        scale = scale.view(-1, 1, 1)  # (batch,1,1)
        G_scaled = G_complex * scale  # (batch, M, K), complex

        # Phi handling: raw in [-1,1] -> mapped to phase in [0, pi] as original code did
        # finally construct full_action: use real/imag parts of scaled G and phi_scaled
        G_real_new = G_scaled.real.reshape(batch, -1)  # (batch, M*K)
        G_imag_new = G_scaled.imag.reshape(batch, -1)  # (batch, M*K)
        full_action = torch.cat([G_real_new.to(torch.float32), G_imag_new.to(torch.float32)], dim=1)  # (batch, 2*M*K + N^2)

        return full_action, logp_pi_a


class Double_Q_Critic(nn.Module):
    """
    Transformer-enhanced Double Q critic.
    It uses transformer to encode state to a feature vector, then concatenates action and passes
    through two separate MLP Q-networks (as in original Double Q).
    - state_dim, action_dim, hid_shape: similar to original.
    - transformer hyperparams are same as Actor's encoder and controllable by kwargs.
    """
    def __init__(self, state_dim, action_dim, hid_shape,
                 n_tokens=8, embed_dim=128, n_heads=8, n_layers=2, dim_feedforward=256, dropout=0.1):
        super().__init__()
        # transformer encoder for state
        self.encoder = TransformerStateEncoder(state_dim, n_tokens=n_tokens, embed_dim=embed_dim,
                                               n_heads=n_heads, n_layers=n_layers,
                                               dim_feedforward=dim_feedforward, dropout=dropout)
        # after pooling encoder gives embed_dim features
        layers = [embed_dim + action_dim] + list(hid_shape) + [1]
        # Q networks (two heads)
        self.Q_1 = build_net(layers, nn.ReLU, nn.Identity)
        self.Q_2 = build_net(layers, nn.ReLU, nn.Identity)

    def forward(self, state, action):
        # state: (batch, state_dim), action: (batch, action_dim)
        feat = self.encoder(state)  # (batch, embed_dim)
        sa = torch.cat([feat, action], dim=1)  # (batch, embed_dim + action_dim)
        q1 = self.Q_1(sa)
        q2 = self.Q_2(sa)
        return q1, q2
