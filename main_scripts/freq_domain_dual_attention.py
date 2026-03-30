# -*- coding: utf-8 -*-
"""
Dual-attention + half-wave frequency anomaly detector.
1. 双注意力：分别关注向上/向下偏差（短期/长期窗口），放大异常。
2. 半波卷积：将输入拆成正半波/负半波，做普通卷积后拼回。
两种模式可切换；频域部分沿用 freq_domain_mace 的掩码+卷积重构逻辑。
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from modules.Dataset import prepare_data
from PIL import Image, ImageDraw


def load_cae_features(train_path: str, test_path: str):
    train = np.load(train_path).astype(np.float32)
    test = np.load(test_path).astype(np.float32)
    return train, test


def sanitize_tensor(tensor: torch.Tensor, clamp_val: float = 1e4):
    tensor = torch.nan_to_num(tensor, nan=0.0, posinf=clamp_val, neginf=-clamp_val)
    return torch.clamp(tensor, min=-clamp_val, max=clamp_val)


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WindowDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_length: int):
        self.data = data.astype(np.float32)
        self.seq_length = seq_length

    def __len__(self):
        return max(len(self.data) - self.seq_length + 1, 0)

    def __getitem__(self, idx):
        window = self.data[idx:idx + self.seq_length]
        return torch.from_numpy(window.T)


def sliding_windows(arr: np.ndarray, seq: int, max_windows: int):
    total = max(len(arr) - seq + 1, 0)
    if total == 0:
        return np.zeros((0, seq, arr.shape[1]), dtype=np.float32)
    step = max(total // max_windows, 1)
    idx = list(range(0, total, step))
    windows = [arr[i:i + seq] for i in idx[:max_windows]]
    return np.stack(windows, axis=0)


def compute_frequency_mask(data: np.ndarray, seq: int, topk: int, sample_windows: int, ratio: float):
    freq_bins = seq // 2 + 1
    channels = data.shape[1]
    sampled = sliding_windows(data, seq, sample_windows)
    if sampled.shape[0] == 0:
        mask = np.ones((channels, freq_bins), dtype=np.float32)
        return mask, np.arange(freq_bins, dtype=np.int64)[:1][None, :]
    amp_sum = np.zeros((channels, freq_bins), dtype=np.float64)
    for win in sampled:
        fft = np.fft.rfft(win, axis=0)
        amp = np.abs(fft).T
        amp_sum += amp
    mask = np.zeros_like(amp_sum)
    idx_list = []
    for c in range(channels):
        vals = amp_sum[c]
        sorted_idx = np.argsort(-vals)
        cumulative = np.cumsum(vals[sorted_idx])
        total = cumulative[-1] if cumulative.size else 1.0
        need = max(int(np.searchsorted(cumulative, total * ratio)) + 1, 1)
        if topk > 0:
            need = min(need, topk)
        keep = np.sort(sorted_idx[:need])
        mask[c, keep] = 1.0
        idx_list.append(keep)
    max_bins = max(len(v) for v in idx_list)
    indices = np.full((channels, max_bins), -1, dtype=np.int64)
    for c, keep in enumerate(idx_list):
        indices[c, :len(keep)] = keep
    return mask.astype(np.float32), indices


class DualAttentionAmplifier(nn.Module):
    """两条 attention 分支：短期和长期，分别强调上升/下降偏差。"""

    def __init__(self, channels: int, seq_len: int, short_ratio: float = 0.2, dropout: float = 0.2):
        super().__init__()
        short_len = max(1, int(seq_len * short_ratio))
        self.short_pool = nn.AvgPool1d(kernel_size=short_len, stride=1, padding=short_len // 2, count_include_pad=False)
        self.long_pool = nn.AvgPool1d(kernel_size=seq_len, stride=1, padding=seq_len // 2, count_include_pad=False)
        reduce_dim = max(1, channels // 4)
        dropout_p = 0.2
        self.short_fc = nn.Sequential(
            nn.Conv1d(channels, reduce_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(reduce_dim, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.long_fc = nn.Sequential(
            nn.Conv1d(channels, reduce_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(reduce_dim, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        short_feat = self.short_pool(x)
        long_feat = self.long_pool(x)
        if short_feat.size(-1) != x.size(-1):
            short_feat = F.interpolate(short_feat, size=x.size(-1), mode='linear', align_corners=False)
        if long_feat.size(-1) != x.size(-1):
            long_feat = F.interpolate(long_feat, size=x.size(-1), mode='linear', align_corners=False)
        short_att = self.short_fc(short_feat)
        long_att = self.long_fc(long_feat)
        att = torch.clamp(0.5 * short_att + 0.5 * long_att, min=0.0, max=2.0)
        return x * att


class HalfWaveConv(nn.Module):
    """将输入拆成正半波/负半波，各自卷积后再拼回。"""

    def __init__(self, channels: int, kernel: int = 5, dropout: float = 0.2):
        super().__init__()
        padding = kernel // 2
        self.pos_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel, padding=padding, groups=channels, bias=True),
            nn.Dropout(dropout),
        )
        self.neg_conv = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel, padding=padding, groups=channels, bias=True),
            nn.Dropout(dropout),
        )
        for conv, bias_val in ((self.pos_conv[0], 0.05), (self.neg_conv[0], -0.05)):
            nn.init.kaiming_uniform_(conv.weight, a=0.1)
            nn.init.constant_(conv.bias, bias_val)

    def forward(self, x: torch.Tensor):
        pos = torch.relu(x)
        neg = torch.relu(-x)
        pos_out = self.pos_conv(pos)
        neg_out = self.neg_conv(neg)
        return pos_out - neg_out


class FrequencyAutoencoder(nn.Module):
    """频域卷积重构，与 freq_domain_mace 相同。"""

    def __init__(self, channels: int, freq_bins: int, hidden: int):
        super().__init__()
        self.freq_in = channels * 2
        self.net = nn.Sequential(
            nn.Conv1d(self.freq_in, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, self.freq_in, kernel_size=3, padding=1),
        )

    def forward(self, feat: torch.Tensor):
        return self.net(feat)


class DualAttentionMACE(nn.Module):
    def __init__(self, channels: int, seq_len: int, mask: np.ndarray, indices: np.ndarray,
                 mode: str, freq_hidden: int, dropout: float):
        super().__init__()
        self.channels = channels
        self.seq_len = seq_len
        self.freq_bins_full = seq_len // 2 + 1
        self.register_buffer('mask_full', torch.from_numpy(mask))
        self.register_buffer('sel_idx', torch.from_numpy(indices))
        self.freq_bins = indices.shape[1]
        self.register_buffer('bin_mask', (self.sel_idx >= 0).float().unsqueeze(0).unsqueeze(0))
        if mode == 'attention':
            self.amplifier = DualAttentionAmplifier(channels, seq_len, dropout=dropout)
        else:
            self.amplifier = HalfWaveConv(channels, dropout=dropout)
        self.freq_model = FrequencyAutoencoder(channels, self.freq_bins, freq_hidden)

    def amplify(self, x: torch.Tensor):
        return self.amplifier(x)

    def _to_frequency(self, x: torch.Tensor):
        fft = torch.fft.rfft(x, dim=-1)
        mask = self.mask_full.to(x.device).unsqueeze(0)
        fft = fft * mask
        idx = self.sel_idx.to(x.device)
        safe_idx = torch.clamp(idx, min=0)
        gather = safe_idx.unsqueeze(0).expand(x.size(0), -1, -1)
        real = fft.real.gather(2, gather)
        imag = fft.imag.gather(2, gather)
        valid = (idx >= 0).float().unsqueeze(0)
        real *= valid
        imag *= valid
        denom = torch.sqrt(real.pow(2) + imag.pow(2)).amax(dim=2, keepdim=True).clamp_min(1e-6)
        feat = torch.cat([real / denom, imag / denom], dim=1)
        return fft, feat, denom

    def _feat_to_complex(self, feat: torch.Tensor, denom: torch.Tensor):
        B, _, _ = feat.size()
        C = self.channels
        real = feat[:, :C] * denom
        imag = feat[:, C:] * denom
        full_real = torch.zeros(B, C, self.freq_bins_full, device=feat.device)
        full_imag = torch.zeros_like(full_real)
        idx = self.sel_idx.to(feat.device)
        safe_idx = torch.clamp(idx, min=0).unsqueeze(0).expand(B, -1, -1)
        valid = (idx >= 0).unsqueeze(0)
        full_real.scatter_(2, safe_idx, real * valid)
        full_imag.scatter_(2, safe_idx, imag * valid)
        return torch.complex(full_real, full_imag)

    def reconstruct_all(self, x: torch.Tensor):
        amplified = self.amplify(x)
        _, feat, denom = self._to_frequency(amplified)
        recon_feat = self.freq_model(feat)
        recon_fft = self._feat_to_complex(recon_feat, denom)
        recon_time = torch.fft.irfft(recon_fft, n=self.seq_len, dim=-1)
        recon_time = sanitize_tensor(recon_time)
        recon_feat = sanitize_tensor(recon_feat)
        return amplified, recon_time, feat, recon_feat


def sanitize_error(tensor: torch.Tensor, fill: float = 1e4):
    tensor = torch.where(torch.isfinite(tensor), tensor, torch.full_like(tensor, fill))
    return torch.clamp_min(tensor, 0.0)


def aggregate_channels(values: torch.Tensor, mode: str, ratio: float):
    if mode == 'mean':
        return values.mean(dim=1)
    if mode == 'max':
        return values.max(dim=1).values
    topk = max(1, int(values.size(1) * ratio))
    top_vals, _ = torch.topk(values, topk, dim=1, largest=True)
    return top_vals.mean(dim=1)


def collect_scales(loader, model, device, stat: str, q: float):
    model.eval()
    vals = []
    with torch.no_grad():
        for x in loader:
            x = x.to(device)
            amplified, recon_time, feat, recon_feat = model.reconstruct_all(x)
            err_t = sanitize_error(F.mse_loss(recon_time, x, reduction='none').mean(dim=2))
            err_f = sanitize_error((recon_feat - feat).pow(2).mean(dim=2))
            vals.append((err_t.detach().cpu(), err_f.detach().cpu()))
    if not vals:
        return np.ones(model.channels), np.ones(model.channels)
    err_t = torch.cat([v[0] for v in vals], dim=0)
    err_f = torch.cat([v[1] for v in vals], dim=0)
    if stat == 'quantile':
        scale_t = torch.quantile(err_t, q, dim=0).clamp_min(1e-6)
        scale_f = torch.quantile(err_f, q, dim=0).clamp_min(1e-6)
    else:
        scale_t = err_t.mean(dim=0).clamp_min(1e-6)
        scale_f = err_f.mean(dim=0).clamp_min(1e-6)
    return scale_t.numpy(), scale_f.numpy()


def save_score_plot(train_scores: np.ndarray, test_scores: np.ndarray, out_path: Path):
    def make_strip(values, color, title):
        values = values.astype(float)
        width = 1200
        if values.size > width:
            idx = np.linspace(0, values.size - 1, width).astype(int)
            values = values[idx]
        x_coords = np.linspace(0, width - 1, values.size)
        vmin, vmax = np.min(values), np.max(values)
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        norm = (values - vmin) / (vmax - vmin)
        height = 300
        margin = 20
        canvas = Image.new('RGB', (width + 100, height + 2 * margin + 40), 'white')
        draw = ImageDraw.Draw(canvas)
        draw.text((60, 5), title, fill='black')
        top = margin + 20
        draw.rectangle([60, top, width + 60, top + height], outline='#CCCCCC')
        last = None
        for xv, n in zip(x_coords, norm):
            x = 60 + xv
            y = top + (1.0 - n) * height
            if last is not None:
                draw.line([last[0], last[1], x, y], fill=color, width=2)
            last = (x, y)
        draw.text((5, top - 5), f'max={vmax:.4f}', fill='#444444')
        draw.text((5, top + height - 10), f'min={vmin:.4f}', fill='#444444')
        return canvas

    panel_train = make_strip(train_scores, color=(31, 119, 180), title='Train Window Scores')
    panel_test = make_strip(test_scores, color=(214, 39, 40), title='Test Window Scores')
    sep = Image.new('RGB', (panel_train.width, 40), 'white')
    combined = Image.new('RGB', (panel_train.width, panel_train.height + panel_test.height + sep.height), 'white')
    combined.paste(panel_train, (0, 0))
    combined.paste(sep, (0, panel_train.height))
    combined.paste(panel_test, (0, panel_train.height + sep.height))
    combined.save(out_path, format='PNG')


def main():
    parser = argparse.ArgumentParser(description='Dual-attention/Half-wave frequency anomaly detector')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--use_cae_features', action='store_true')
    parser.add_argument('--cae_train_path', type=str, default=r'work_dirs\cae_features\train_cae.npy')
    parser.add_argument('--cae_test_path', type=str, default=r'work_dirs\cae_features\test_cae.npy')
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--mode', choices=['attention', 'halfwave'], default='halfwave')
    parser.add_argument('--freq_topk', type=int, default=30)
    parser.add_argument('--freq_energy_ratio', type=float, default=0.8)
    parser.add_argument('--freq_sample_windows', type=int, default=2000)
    parser.add_argument('--freq_hidden', type=int, default=64)
    parser.add_argument('--freq_weight', type=float, default=0.3)
    parser.add_argument('--channel_agg', choices=['mean', 'max', 'topk'], default='topk')
    parser.add_argument('--channel_topk_ratio', type=float, default=0.2)
    parser.add_argument('--scale_stat', choices=['mean', 'quantile'], default='mean')
    parser.add_argument('--scale_quantile', type=float, default=0.9)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--warmup_mode', choices=['attention', 'halfwave'], default='halfwave')
    parser.add_argument('--warmup_epochs', type=int, default=10)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--work_dir', type=str, default='work_dirs/freq_mace_dual')
    args = parser.parse_args()

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    set_seed(args.seed)

    if args.use_cae_features:
        train_scaled, test_scaled = load_cae_features(args.cae_train_path, args.cae_test_path)
        print(f'[Data] 使用 CAE 特征 train={train_scaled.shape}, test={test_scaled.shape}')
    else:
        train_scaled, test_scaled = prepare_data(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            test_row_start=args.test_row_start,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            remove_zero_var=True,
        )
        print(f'[Data] train={train_scaled.shape}, test={test_scaled.shape}')

    mask, freq_idx = compute_frequency_mask(
        train_scaled,
        args.seq_length,
        args.freq_topk,
        args.freq_sample_windows,
        args.freq_energy_ratio,
    )
    os.makedirs(args.work_dir, exist_ok=True)
    np.save(Path(args.work_dir) / 'freq_mask.npy', mask)
    np.save(Path(args.work_dir) / 'freq_indices.npy', freq_idx)

    train_dataset = WindowDataset(train_scaled, args.seq_length)
    test_dataset = WindowDataset(test_scaled, args.seq_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    def build_model(mode: str):
        return DualAttentionMACE(
            channels=train_scaled.shape[1],
            seq_len=args.seq_length,
            mask=mask,
            indices=freq_idx,
            mode=mode,
            freq_hidden=args.freq_hidden,
            dropout=args.dropout,
        ).to(device)

    def train_phase(model, epochs, phase_name):
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        for ep in range(1, epochs + 1):
            model.train()
            total, count = 0.0, 0
            for batch in train_loader:
                batch = batch.to(device)
                _, recon_time, _, _ = model.reconstruct_all(batch)
                loss = torch.nan_to_num(F.mse_loss(recon_time, batch), nan=0.0, posinf=1e4, neginf=1e4)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * batch.size(0)
                count += batch.size(0)
            print(f'[{phase_name}] Epoch {ep}/{epochs} - recon_loss={total / max(1, count):.6f}')
        return model

    model = None
    if args.warmup_epochs > 0:
        model = build_model(args.warmup_mode)
        print(f'[Warmup] mode={args.warmup_mode}, epochs={args.warmup_epochs}')
        model = train_phase(model, args.warmup_epochs, 'Warmup')
        if args.mode != args.warmup_mode:
            new_model = build_model(args.mode)
            new_model.freq_model.load_state_dict(model.freq_model.state_dict())
            model = new_model
    else:
        model = build_model(args.mode)

    print(f'[Final Training] mode={args.mode}, epochs={args.epochs}')
    model = train_phase(model, args.epochs, 'Final')

    time_scale, freq_scale = collect_scales(
        train_loader, model, device,
        stat=args.scale_stat,
        q=args.scale_quantile,
    )
    np.save(Path(args.work_dir) / 'time_channel_scale.npy', time_scale)
    np.save(Path(args.work_dir) / 'freq_channel_scale.npy', freq_scale)

    def compute_scores(loader):
        model.eval()
        out = []
        t_scale = torch.from_numpy(time_scale).to(device).view(1, -1)
        f_scale = torch.from_numpy(freq_scale).to(device).view(1, -1)
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                amplified, recon_time, feat, recon_feat = model.reconstruct_all(batch)
                err_time = sanitize_error(F.mse_loss(recon_time, batch, reduction='none').mean(dim=2) / t_scale)
                err_freq = sanitize_error((recon_feat - feat).pow(2).mean(dim=2) / f_scale)
                score_time = aggregate_channels(err_time, args.channel_agg, args.channel_topk_ratio)
                score_freq = aggregate_channels(err_freq, args.channel_agg, args.channel_topk_ratio)
                final_score = (1 - args.freq_weight) * score_time + args.freq_weight * score_freq
                out.append(final_score.detach().cpu().numpy())
        return np.concatenate(out, axis=0)

    train_scores = compute_scores(train_loader)
    test_scores = compute_scores(test_loader)
    thr = float(np.quantile(train_scores, args.quantile))

    np.save(Path(args.work_dir) / 'train_window_scores.npy', train_scores)
    np.save(Path(args.work_dir) / 'test_window_scores.npy', test_scores)
    save_score_plot(train_scores, test_scores, Path(args.work_dir) / 'score_plot.png')

    meta = {
        "file_path": args.file_path,
        "use_cae_features": args.use_cae_features,
        "cae_train_path": args.cae_train_path,
        "cae_test_path": args.cae_test_path,
        "mode": args.mode,
        "freq_topk": args.freq_topk,
        "freq_energy_ratio": args.freq_energy_ratio,
        "freq_weight": args.freq_weight,
        "channel_agg": args.channel_agg,
        "channel_topk_ratio": args.channel_topk_ratio,
        "scale_stat": args.scale_stat,
        "scale_quantile": args.scale_quantile,
        "quantile": args.quantile,
        "threshold": thr,
        "score_plot_path": str(Path(args.work_dir) / 'score_plot.png'),
        "dropout": args.dropout,
        "warmup_mode": args.warmup_mode,
        "warmup_epochs": args.warmup_epochs,
    }
    with open(Path(args.work_dir) / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved scores to {args.work_dir}, threshold={thr:.6f}')


if __name__ == '__main__':
    main()
