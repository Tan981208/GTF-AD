import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pos_encoding(T, dim, device):
    position = torch.arange(T, device=device).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(T, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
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
        h = self.norm1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + a
        x = x + self.ff(self.norm2(x))
        return x


class TSTransformerEncoder(nn.Module):
    """
    经典 Transformer 编码器（时序）
    输入: x [B, C, L]
    输出: tokens Z [B, T, d_model], 以及 (L_orig, pad) 供解码器还原
    """
    def __init__(self, in_channels, d_model=256, n_heads=8, depth=6, patch_size=4,
                 dropout=0.1, mlp_ratio=4.0, use_pos_enc=True):
        super().__init__()
        self.in_channels = in_channels
        self.d_model = d_model
        self.patch_size = patch_size
        self.use_pos_enc = use_pos_enc

        self.in_proj = nn.Linear(in_channels * patch_size, d_model)
        self.blocks = nn.ModuleList([
            EncoderBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])

    def _patchify(self, x):
        # x: [B, C, L] -> [B, T, C*P]
        B, C, L = x.shape
        P = self.patch_size
        pad = (P - (L % P)) % P
        if pad > 0:
            x = F.pad(x, (0, pad))
        Lp = x.shape[-1]
        T = Lp // P
        tokens = x.view(B, C, T, P).permute(0, 2, 1, 3).contiguous().view(B, T, C * P)
        return tokens, L, pad

    def forward(self, x):
        # x: [B, C, L]
        tokens, L_orig, pad = self._patchify(x)          # [B, T, C*P]
        tokens = self.in_proj(tokens)                    # [B, T, d]
        if self.use_pos_enc:
            T = tokens.size(1)
            pe = sinusoidal_pos_encoding(T, self.d_model, tokens.device)
            tokens = tokens + pe.unsqueeze(0)

        for blk in self.blocks:
            tokens = blk(tokens)

        return tokens, L_orig, pad

