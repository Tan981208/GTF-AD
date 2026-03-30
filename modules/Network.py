import torch
import torch.nn as nn
import math


def timestep_embedding(timesteps, dim):
    # timesteps: [B] long
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
    if dim % 2 == 1:
        emb = torch.nn.functional.pad(emb, (0, 1))
    return emb  # [B, dim]


class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.act = nn.SiLU()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, padding=1)
        self.temb_proj = nn.Linear(temb_dim, out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        # x: [B, C, L], temb: [B, temb_dim]
        h = self.conv1(self.act(self.norm1(x)))
        # add time embedding as bias per channel
        h = h + self.temb_proj(temb).unsqueeze(-1)
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, temb_dim):
        super().__init__()
        self.block1 = ResBlock1D(in_ch, out_ch, temb_dim)
        self.block2 = ResBlock1D(out_ch, out_ch, temb_dim)
        self.down = nn.Conv1d(out_ch, out_ch, 4, stride=2, padding=1)

    def forward(self, x, temb):
        x = self.block1(x, temb)
        x = self.block2(x, temb)
        skip = x
        x = self.down(x)
        return x, skip


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch, temb_dim):
        super().__init__()
        self.up = nn.ConvTranspose1d(in_ch, out_ch, 4, stride=2, padding=1)
        # 注意：block1 的输入通道 = out_ch(上采样输出) + skip_ch(跳连)
        self.block1 = ResBlock1D(out_ch + skip_ch, out_ch, temb_dim)
        self.block2 = ResBlock1D(out_ch, out_ch, temb_dim)

    def forward(self, x, skip, temb):
        x = self.up(x)
        if x.size(-1) != skip.size(-1):  # 长度对齐
            diff = skip.size(-1) - x.size(-1)
            x = nn.functional.pad(x, (0, diff))
        x = torch.cat([skip, x], dim=1)  # [B, skip_ch + out_ch, L]
        x = self.block1(x, temb)
        x = self.block2(x, temb)
        return x


class UNet1D(nn.Module):
    def __init__(self, n_steps, in_channels, channels=(64, 128, 256), temb_dim=128):
        super().__init__()
        self.n_steps = n_steps
        self.in_channels = in_channels
        self.temb_dim = temb_dim

        self.temb_mlp = nn.Sequential(
            nn.Linear(temb_dim, temb_dim * 4),
            nn.SiLU(),
            nn.Linear(temb_dim * 4, temb_dim),
        )

        self.in_conv = nn.Conv1d(in_channels, channels[0], 3, padding=1)

        # Down path
        self.downs = nn.ModuleList()
        chs = [channels[0]]
        skip_chs = []
        for ch in channels[1:]:
            self.downs.append(Down(chs[-1], ch, temb_dim))
            chs.append(ch)
            skip_chs.append(ch)  # Down 返回的 skip 通道数 = out_ch

        # Bottleneck
        self.mid1 = ResBlock1D(chs[-1], chs[-1], temb_dim)
        self.mid2 = ResBlock1D(chs[-1], chs[-1], temb_dim)

        # Up path：按 skip_chs 的反序对齐
        self.ups = nn.ModuleList()
        curr_ch = chs[-1]  # bottleneck 通道
        for skip_ch in reversed(skip_chs):
            self.ups.append(Up(in_ch=curr_ch, out_ch=skip_ch, skip_ch=skip_ch, temb_dim=temb_dim))
            curr_ch = skip_ch  # Up 后的当前通道数

        # 输出层：使用最终通道数 curr_ch
        self.out_norm = nn.GroupNorm(8, curr_ch)
        self.out_act = nn.SiLU()
        self.out_conv = nn.Conv1d(curr_ch, in_channels, 3, padding=1)

    def forward(self, x, t):
        temb = timestep_embedding(t, self.temb_dim)
        temb = self.temb_mlp(temb)

        x = self.in_conv(x)
        skips = []
        for down in self.downs:
            x, skip = down(x, temb)
            skips.append(skip)

        x = self.mid1(x, temb)
        x = self.mid2(x, temb)

        for up in self.ups:
            skip = skips.pop()
            x = up(x, skip, temb)

        x = self.out_conv(self.out_act(self.out_norm(x)))
        return x


# Network Configuration
unet_1_cfg = {
    'type': 'UNet1D',
    'channels': (64, 128, 256),
    'temb_dim': 128
}


def build_network(config: dict, n_steps, in_channels):
    cfg = dict(config)  # avoid pop side-effects
    network_type = cfg.pop('type')
    if network_type == 'UNet1D':
        network_cls = UNet1D
    else:
        raise ValueError(f'Unknown network type: {network_type}')
    return network_cls(n_steps, in_channels=in_channels, **cfg)