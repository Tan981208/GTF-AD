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


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        hidden = int(d_model * mlp_ratio)
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, tgt, memory):
        # tgt: [B,T,d], memory: [B,S,d]
        h = self.norm1(tgt)
        a, _ = self.self_attn(h, h, h, need_weights=False)
        tgt = tgt + a

        h = self.norm2(tgt)
        a, _ = self.cross_attn(h, memory, memory, need_weights=False)
        tgt = tgt + a

        tgt = tgt + self.ff(self.norm3(tgt))
        return tgt


class TSTransformerDecoder(nn.Module):
    """
    经典 Transformer 解码器（包含自注意力、交叉注意力、残差与前馈层）。
    兼容先前最简实现：若不提供 memory，则使用 tokens 自身作为 memory。
    输入: tokens [B, T, d_model]
    输出: x_hat [B, C, L_orig]
    """
    def __init__(self, out_channels, d_model=256, patch_size=4, depth=6, n_heads=8,
                 dropout=0.1, mlp_ratio=4.0, use_pos_enc=True):
        super().__init__()
        self.out_channels = out_channels
        self.d_model = d_model
        self.patch_size = patch_size
        self.use_pos_enc = use_pos_enc

        self.blocks = nn.ModuleList([
            DecoderBlock(d_model, n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(depth)
        ])
        self.out_proj = nn.Linear(d_model, out_channels * patch_size)

    def _unpatchify(self, tokens, L_orig, pad):
        # tokens: [B, T, C*P] -> [B, C, L_orig]
        B, T, CP = tokens.shape
        C = self.out_channels
        P = self.patch_size
        x = tokens.view(B, T, C, P).permute(0, 2, 1, 3).contiguous().view(B, C, T * P)
        if pad > 0:
            x = x[..., :L_orig]
        return x

    def forward(self, tokens, L_orig, pad, memory=None):
        # tokens: [B,T,d]
        if memory is None:
            memory = tokens  # 兼容自回归/自编码重构场景

        y = tokens
        if self.use_pos_enc:
            T = y.size(1)
            pe = sinusoidal_pos_encoding(T, self.d_model, y.device)
            y = y + pe.unsqueeze(0)

        for blk in self.blocks:
            y = blk(y, memory)

        y = self.out_proj(y)  # [B, T, C*P]
        x_hat = self._unpatchify(y, L_orig, pad)
        return x_hat
