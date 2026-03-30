# Network_Trans.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(timesteps, dim):
    # timesteps: [B] long -> [B, dim]
    half = dim // 2
    device = timesteps.device
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device).float() / max(half, 1))
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb


def sinusoidal_pos_encoding(T, dim, device):
    # [T, dim] sinusoidal positions
    position = torch.arange(T, device=device).unsqueeze(1).float()  # [T,1]
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe  # [T, dim]


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.1, use_dwconv=True, dw_kernel=3):
        super().__init__()
        self.use_dwconv = use_dwconv
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        # 局部深度可分离卷积分支（时间维）
        if use_dwconv:
            pad = (dw_kernel - 1) // 2
            self.dwconv = nn.Conv1d(d_model, d_model, kernel_size=dw_kernel, padding=pad, groups=d_model)
            self.dwproj = nn.Linear(d_model, d_model)
            self.dwdrop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # x: [B, T, d]
        n1 = self.norm1(x)
        a, _ = self.attn(n1, n1, n1, need_weights=False)
        x = x + a

        if self.use_dwconv:
            y = x.transpose(1, 2)  # [B,d,T]
            y = self.dwconv(y)
            y = y.transpose(1, 2)  # [B,T,d]
            y = self.dwproj(y)
            x = x + self.dwdrop(y)

        x = x + self.ff(self.norm2(x))
        return x


class TransEps1D(nn.Module):
    """
    Transformer-based epsilon predictor for 1D time series diffusion.
    - x: [B, C, L]
    - t: [B]
    - returns eps: [B, C, L]
    """

    def __init__(self, n_steps, in_channels, d_model=256, n_heads=8, depth=6,
                 patch_size=4, temb_dim=128, mlp_ratio=4.0, dropout=0.1,
                 use_pos_enc=True,
                 use_conv_stem=True,
                 use_conv_patch=True,
                 dw_kernel=3):
        super().__init__()
        self.n_steps = n_steps
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.temb_dim = temb_dim
        self.d_model = d_model
        self.use_pos_enc = use_pos_enc
        self.use_conv_stem = use_conv_stem
        self.use_conv_patch = use_conv_patch

        # time-step embedding -> d_model，用于 Add + FiLM
        self.temb_mlp = nn.Sequential(
            nn.Linear(temb_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.film = nn.Linear(d_model, 2 * d_model)  # -> gamma, beta

        # stem：卷积提取局部短期模式
        if use_conv_stem:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, in_channels, kernel_size=7, padding=3, groups=in_channels),
                nn.Conv1d(in_channels, d_model, kernel_size=1),
                nn.GELU(),
            )
        else:
            self.stem = None

        # token 投影
        if use_conv_patch:
            # 卷积分块：d_model -> d_model，stride=patch_size 形成 token
            self.patch_conv = nn.Conv1d(d_model, d_model, kernel_size=patch_size, stride=patch_size)
            self.in_proj = None
        else:
            # 旧路径：扁平 C*P 再线性投影
            self.in_proj = nn.Linear(in_channels * patch_size, d_model)
            self.patch_conv = None

        # Transformer 堆叠
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout, use_dwconv=True, dw_kernel=dw_kernel)
            for _ in range(depth)
        ])

        # 输出投影：d_model -> C*P
        self.out_proj = nn.Linear(d_model, in_channels * patch_size)

    def _patchify_flat(self, x):
        # x: [B, C, L] -> tokens: [B, T, C*P]
        B, C, L = x.shape
        P = self.patch_size
        pad = (P - (L % P)) % P
        if pad > 0:
            x = F.pad(x, (0, pad))  # pad time dim on the right
        Lp = x.shape[-1]
        T = Lp // P
        x = x.view(B, C, T, P).permute(0, 2, 1, 3).contiguous().view(B, T, C * P)
        return x, L, pad  # keep original L to crop later

    def _patchify_conv(self, x):
        # x: [B, d_model, L] -> tokens: [B, T, d_model]
        B, D, L = x.shape
        P = self.patch_size
        pad = (P - (L % P)) % P
        if pad > 0:
            x = F.pad(x, (0, pad))
        tokens = self.patch_conv(x)  # [B, D, T]
        tokens = tokens.transpose(1, 2)  # [B, T, D]
        return tokens, L, pad

    def _unpatchify(self, tokens, L_orig, pad):
        # tokens: [B, T, C*P] -> x: [B, C, L_orig]
        B, T, CP = tokens.shape
        C = self.in_channels
        P = self.patch_size
        x = tokens.view(B, T, C, P).permute(0, 2, 1, 3).contiguous().view(B, C, T * P)
        if pad > 0:
            x = x[..., :L_orig]
        return x

    def forward(self, x, t):
        # x: [B, C, L], t: [B]
        B = x.size(0)

        if self.use_conv_stem:
            x_feat = self.stem(x)  # [B, d_model, L]
        else:
            x_feat = x  # [B, C, L]

        if self.use_conv_patch:
            tokens, L_orig, pad = self._patchify_conv(x_feat)  # [B, T, d_model]
        else:
            tokens, L_orig, pad = self._patchify_flat(x)  # [B, T, C*P]
            tokens = self.in_proj(tokens)  # [B, T, d_model]

        # 位置编码（时间 token 的顺序信息）
        if self.use_pos_enc:
            T = tokens.size(1)
            pe = sinusoidal_pos_encoding(T, self.d_model, tokens.device)  # [T, d_model]
            tokens = tokens + pe.unsqueeze(0)

        # 时间步嵌入：Add + FiLM
        temb = timestep_embedding(t, self.temb_dim)  # [B, temb_dim]
        temb = self.temb_mlp(temb)  # [B, d_model]
        tokens = tokens + temb.unsqueeze(1)  # 广播到 T
        gamma, beta = self.film(temb).chunk(2, dim=-1)  # [B, d_model], [B, d_model]
        tokens = (1 + gamma.unsqueeze(1)) * tokens + beta.unsqueeze(1)

        # Transformer blocks
        for blk in self.blocks:
            tokens = blk(tokens)  # [B, T, d_model]

        tokens = self.out_proj(tokens)  # [B, T, C*P]
        eps = self._unpatchify(tokens, L_orig, pad)  # [B, C, L]
        return eps


# 配置（与 UNet 版本一致的工厂接口）
trans_1_cfg = {
    'type': 'Trans1D',
    'd_model': 256,
    'n_heads': 8,
    'depth': 12,
    'patch_size': 4,
    'temb_dim': 128,
    'mlp_ratio': 4.0,
    'dropout': 0.2,
    'use_pos_enc': True,
    'use_conv_stem': True,
    'use_conv_patch': True,
    'dw_kernel': 3,
}


def build_network(config: dict, n_steps, in_channels):
    cfg = dict(config)
    network_type = cfg.pop('type', 'Trans1D')
    if network_type != 'Trans1D':
        raise ValueError(f'Network_Trans only supports Trans1D, got {network_type}')
    return TransEps1D(n_steps, in_channels=in_channels, **cfg)
