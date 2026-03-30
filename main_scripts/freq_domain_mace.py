# -*- coding: utf-8 -*-
"""
Simplified frequency-domain anomaly detector motivated by
"Learning Multi-Pattern Normalities in the Frequency Domain".

Pipeline:
1. Load SWaT data and build sliding windows.
2. Stage-1 dualistic convolution in time domain to amplify anomalies.
3. Stage-2 context-aware DFT using top-k dominant frequencies per channel.
4. Stage-3 dual-branch frequency auto-encoders to reconstruct masked spectra.
5. Stage-4 inverse DFT back to time domain, compute reconstruction gaps,
   and aggregate anomaly scores.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Tuple

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules.HVAE import HierarchicalVAE
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from modules.Dataset import prepare_data


def sanitize_error(tensor: torch.Tensor, fill: float = 1e4) -> torch.Tensor:
    tensor = torch.where(torch.isfinite(tensor), tensor, torch.full_like(tensor, fill))
    return torch.clamp_min(tensor, 0.0)


def load_cae_features(train_path: str, test_path: str):
    train = np.load(train_path)
    test = np.load(test_path)
    return train.astype(np.float32), test.astype(np.float32)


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
        return torch.from_numpy(window.T)  # [C,L]


def sliding_windows(arr: np.ndarray, seq_length: int, max_windows: int) -> np.ndarray:
    total = max(len(arr) - seq_length + 1, 0)
    step = max(total // max_windows, 1)
    idx = list(range(0, total, step))
    windows = []
    for i in idx[:max_windows]:
        windows.append(arr[i:i + seq_length])
    if not windows:
        return np.zeros((0, seq_length, arr.shape[1]), dtype=np.float32)
    return np.stack(windows, axis=0)


def compute_frequency_mask(data: np.ndarray, seq_length: int, topk: int, sample_windows: int, energy_ratio: float):
    freq_bins = seq_length // 2 + 1
    channels = data.shape[1]
    sampled = sliding_windows(data, seq_length, sample_windows)
    if sampled.shape[0] == 0:
        mask = np.ones((channels, freq_bins), dtype=np.float32)
        indices = np.arange(freq_bins, dtype=np.int64)[:1]
        indices = np.tile(indices, (channels, 1))
        return mask, indices
    amp_sum = np.zeros((channels, freq_bins), dtype=np.float64)
    for win in sampled:
        fft = np.fft.rfft(win, axis=0)  # [freq, C]
        amp = np.abs(fft).T  # [C, freq]
        amp_sum += amp
    mask = np.zeros_like(amp_sum)
    selections = []
    for c in range(channels):
        vals = amp_sum[c]
        sorted_idx = np.argsort(-vals)
        cumulative = np.cumsum(vals[sorted_idx])
        total = cumulative[-1] if cumulative.size > 0 else 1.0
        threshold_energy = total * energy_ratio
        count = np.searchsorted(cumulative, threshold_energy) + 1
        k = min(max(count, 1), len(vals))
        if topk > 0:
            k = min(k, topk)
        idx = np.sort(sorted_idx[:k])
        mask[c, idx] = 1.0
        selections.append(idx)
    max_bins = max((len(sel) for sel in selections), default=1)
    indices = np.full((channels, max_bins), -1, dtype=np.int64)
    for c, sel in enumerate(selections):
        if sel.size > 0:
            indices[c, :len(sel)] = sel
    return mask.astype(np.float32), indices


def _sanitize_gamma(value: float) -> int:
    g = int(round(abs(value)))
    if g < 1:
        g = 1
    if g % 2 == 0:
        g += 1
    return g


class DualisticConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int, gamma: float, sigma: float,
                 stride: int = 1, flip: bool = False, target_len: int = None):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv1d(
            channels, channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=channels,
            bias=False,
        )
        self.gamma = float(_sanitize_gamma(gamma))
        self.sigma = max(float(sigma), 1e-6)
        self.flip = flip
        self.target_len = target_len
        self.pow_clip = 1e3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = -x if self.flip else x
        base = torch.clamp(torch.abs(inp) / self.sigma, min=1e-6, max=self.pow_clip)
        scaled = torch.sign(inp) * torch.pow(base, self.gamma)
        out = self.conv(scaled)
        if self.target_len is not None and out.size(-1) != self.target_len:
            out = F.interpolate(out, size=self.target_len, mode='linear', align_corners=False)
        out = self.gamma * out
        return -out if self.flip else out


class TemporalDualisticAmplifier(nn.Module):
    def __init__(self, channels: int, kernel: int, gamma_peak: float, gamma_valley: float, sigma: float,
                 dualistic: bool):
        super().__init__()
        padding = kernel // 2
        if dualistic:
            self.peak = DualisticConv1d(channels, kernel, gamma_peak, sigma, stride=1, flip=False)
            self.valley = DualisticConv1d(channels, kernel, gamma_valley, sigma, stride=1, flip=True)
            self.mode = 'dualistic'
        else:
            self.conv = nn.Conv1d(channels, channels, kernel_size=kernel, padding=padding, groups=channels, bias=False)
            self.act = nn.ReLU(inplace=True)
            self.mode = 'conv'

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'dualistic':
            peak = self.peak(x)
            valley = self.valley(x)
            return 0.5 * (peak + valley)
        out = self.act(self.conv(x))
        return out


class DualisticFreqBranch(nn.Module):
    def __init__(self, channels: int, bins: int, kernel: int, gamma: float, sigma: float, flip: bool):
        super().__init__()
        stride = max(1, kernel)
        self.dual = DualisticConv1d(
            channels=channels,
            kernel_size=kernel,
            gamma=gamma,
            sigma=sigma,
            stride=stride,
            flip=flip,
            target_len=bins,
        )
        self.mix = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=True),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        out = self.dual(feat)
        return self.mix(out)


class FrequencyHVAE(nn.Module):
    def __init__(self, channels: int, freq_bins: int, hidden: int, latent1: int, latent2: int):
        super().__init__()
        self.channels = channels
        self.freq_bins = freq_bins
        input_dim = channels * 2 * freq_bins
        self.model = HierarchicalVAE(input_dim, hidden, latent1, latent2)

    def forward(self, feat: torch.Tensor):
        B = feat.size(0)
        flat = feat.reshape(B, -1)
        recon, mu1, logvar1, mu2, logvar2 = self.model(flat)
        recon = recon.view_as(feat)
        return recon, mu1, logvar1, mu2, logvar2

    @staticmethod
    def kl_mean(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    @staticmethod
    def kl_per_sample(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


class FrequencyMACE(nn.Module):
    def __init__(self, channels: int, seq_length: int,
                 mask: np.ndarray, indices: np.ndarray,
                 time_kernel: int, time_gamma_peak: float, time_gamma_valley: float, time_sigma: float,
                 time_dualistic: bool,
                 freq_kernel: int, freq_gamma_peak: float, freq_gamma_valley: float, freq_sigma: float,
                 freq_hidden: int, freq_latent1: int, freq_latent2: int,
                 freq_model: str):
        super().__init__()
        self.channels = channels
        self.seq_length = seq_length
        self.freq_bins_full = seq_length // 2 + 1
        mask_tensor = torch.from_numpy(mask.astype(np.float32))
        self.register_buffer('freq_mask', mask_tensor)
        idx_tensor = torch.from_numpy(indices.astype(np.int64))
        self.register_buffer('freq_indices', idx_tensor)
        self.freq_bins = idx_tensor.shape[1]
        bin_mask = (idx_tensor >= 0).float().unsqueeze(0).unsqueeze(0)
        self.register_buffer('freq_bin_mask', bin_mask)
        self.stage1 = TemporalDualisticAmplifier(
            channels=channels,
            kernel=time_kernel,
            gamma_peak=time_gamma_peak,
            gamma_valley=time_gamma_valley,
            sigma=time_sigma,
            dualistic=time_dualistic,
        )
        self.freq_in_channels = channels * 2
        self.freq_model = freq_model
        if freq_model == 'dualistic':
            self.peak_model = DualisticFreqBranch(
                channels=self.freq_in_channels,
                bins=self.freq_bins,
                kernel=freq_kernel,
                gamma=freq_gamma_peak,
                sigma=freq_sigma,
                flip=False,
            )
            self.valley_model = DualisticFreqBranch(
                channels=self.freq_in_channels,
                bins=self.freq_bins,
                kernel=freq_kernel,
                gamma=freq_gamma_valley,
                sigma=freq_sigma,
                flip=True,
            )
        elif freq_model == 'hvae':
            self.peak_model = FrequencyHVAE(channels, self.freq_bins, freq_hidden, freq_latent1, freq_latent2)
            self.valley_model = FrequencyHVAE(channels, self.freq_bins, freq_hidden, freq_latent1, freq_latent2)
        else:
            self.peak_model = nn.Sequential(
                nn.Conv1d(self.freq_in_channels, freq_hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(freq_hidden, freq_hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(freq_hidden, self.freq_in_channels, kernel_size=3, padding=1),
            )
            self.valley_model = nn.Sequential(
                nn.Conv1d(self.freq_in_channels, freq_hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(freq_hidden, freq_hidden, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv1d(freq_hidden, self.freq_in_channels, kernel_size=3, padding=1),
            )

    def _gather_subset(self, fft: torch.Tensor):
        idx = self.freq_indices.to(fft.device)
        safe_idx = torch.clamp(idx, min=0)
        gather_idx = safe_idx.unsqueeze(0).expand(fft.size(0), -1, -1)
        mask = (idx >= 0).unsqueeze(0).to(fft.device)
        real = torch.gather(fft.real, 2, gather_idx) * mask
        imag = torch.gather(fft.imag, 2, gather_idx) * mask
        return real, imag, mask

    def _to_frequency(self, x: torch.Tensor):
        fft = torch.fft.rfft(x, dim=-1)
        real, imag, mask = self._gather_subset(fft)
        denom = torch.sqrt(real.pow(2) + imag.pow(2)).amax(dim=2, keepdim=True).clamp_min(1e-6)
        norm_real = torch.clamp(real / denom, -1.0, 1.0)
        norm_imag = torch.clamp(imag / denom, -1.0, 1.0)
        feat = torch.cat([norm_real, norm_imag], dim=1)
        return fft, feat, denom, mask

    def _feat_to_complex(self, feat: torch.Tensor, denom: torch.Tensor) -> torch.Tensor:
        B = feat.size(0)
        C = self.channels
        real = feat[:, :C] * denom
        imag = feat[:, C:] * denom
        device = feat.device
        full_real = torch.zeros(B, C, self.freq_bins_full, device=device)
        full_imag = torch.zeros_like(full_real)
        idx = self.freq_indices.to(device)
        safe_idx = torch.clamp(idx, min=0).unsqueeze(0).expand(B, -1, -1)
        valid = (idx >= 0).unsqueeze(0)
        full_real.scatter_(2, safe_idx, real * valid)
        full_imag.scatter_(2, safe_idx, imag * valid)
        return torch.complex(full_real, full_imag)

    def _reconstruct_components(self, x: torch.Tensor):
        amp = self.stage1(x)
        orig_fft, feat, denom, _ = self._to_frequency(amp)
        extra = None
        if self.freq_model == 'dualistic':
            peak_feat = self.peak_model(feat)
            valley_feat = self.valley_model(feat)
        elif self.freq_model == 'hvae':
            peak_feat, p_mu1, p_logvar1, p_mu2, p_logvar2 = self.peak_model(feat)
            valley_feat, v_mu1, v_logvar1, v_mu2, v_logvar2 = self.valley_model(feat)
            extra = (
                (p_mu1, p_logvar1, p_mu2, p_logvar2),
                (v_mu1, v_logvar1, v_mu2, v_logvar2),
            )
        else:
            peak_feat = self.peak_model(feat)
            valley_feat = self.valley_model(feat)
        peak_fft = self._feat_to_complex(peak_feat, denom)
        valley_fft = self._feat_to_complex(valley_feat, denom)
        peak_time = torch.fft.irfft(peak_fft, n=self.seq_length, dim=-1)
        valley_time = torch.fft.irfft(valley_fft, n=self.seq_length, dim=-1)
        return (
            peak_time,
            valley_time,
            orig_fft,
            peak_fft,
            valley_fft,
            feat,
            peak_feat,
            valley_feat,
            extra,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        peak_time, valley_time, *_ = self._reconstruct_components(x)
        return peak_time, valley_time

    def reconstruct_all(self, x: torch.Tensor):
        return self._reconstruct_components(x)


def evaluate(scores: np.ndarray, labels: np.ndarray, thr: float = None, name: str = 'Test'):
    labels = np.asarray(labels).astype(np.int32).reshape(-1)
    scores = np.asarray(scores).reshape(-1)
    L = min(len(labels), len(scores))
    labels = labels[:L]
    scores = scores[:L]
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
    if thr is not None:
        preds = (scores >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={thr:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')


def load_point_labels(file_path, train_slice, test_slice):
    import pandas as pd
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    y_train = y_all[s1:e1]
    y_test = y_all[s2:e2]
    return y_train, y_test


def make_window_labels(point_labels: np.ndarray, L: int) -> np.ndarray:
    N = len(point_labels)
    W = max(N - L + 1, 0)
    out = np.zeros(W, dtype=np.int32)
    for i in range(W):
        out[i] = 1 if np.max(point_labels[i:i + L]) > 0 else 0
    return out


def window_to_point_scores(scores: np.ndarray, L: int) -> np.ndarray:
    W = len(scores)
    T = W + L - 1
    pts = np.full(T, -np.inf, dtype=np.float32)
    for i, s in enumerate(scores):
        pts[i:i + L] = np.maximum(pts[i:i + L], s)
    pts[pts == -np.inf] = 0.0
    return pts


def plot_point_series(point_scores: np.ndarray, labels_point: np.ndarray, title: str, path: Path, threshold: float):
    T = min(len(point_scores), len(labels_point))
    xs = np.arange(T)
    ys = point_scores[:T]
    labs = labels_point[:T]
    plt.figure(figsize=(14, 4), dpi=150)
    plt.plot(xs, ys, linewidth=0.8, color='#1f77b4', label='score')
    if np.any(labs == 1):
        idx = np.where(labs == 1)[0]
        plt.scatter(idx, ys[idx], s=8, c='#d62728', alpha=0.6, label='label=1')
    if np.isfinite(threshold):
        plt.axhline(threshold, color='#ff7f0e', linestyle='--', linewidth=1.0, label=f'thr={threshold:.4f}')
    plt.title(title)
    plt.xlabel('Time index')
    plt.ylabel('Point score')
    plt.legend(loc='upper right')
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Frequency-domain anomaly detection (MACE-like)')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--use_cae_features', action='store_true', default=False, help='使用 CAE 预计算特征 (train/test npy)')
    parser.add_argument('--cae_train_path', type=str, default=r'work_dirs\cae_features\train_cae.npy')
    parser.add_argument('--cae_test_path', type=str, default=r'work_dirs\cae_features\test_cae.npy')
    parser.add_argument('--cae_meta_path', type=str, default=r'work_dirs\cae_features\meta.json')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--time_kernel', type=int, default=5, help='时间域卷积核大小')
    parser.add_argument('--time_dualistic', action='store_true', help='开启时间域 dualistic 卷积（默认普通卷积）')
    parser.add_argument('--freq_kernel', type=int, default=5, help='频域 dualistic 卷积核大小')
    parser.add_argument('--time_gamma_peak', type=float, default=3.0, help='时间域峰值卷积 γ（dualistic 下有效）')
    parser.add_argument('--time_gamma_valley', type=float, default=-3.0, help='时间域谷值卷积 γ')
    parser.add_argument('--freq_gamma_peak', type=float, default=3.0, help='频域峰值卷积 γ')
    parser.add_argument('--freq_gamma_valley', type=float, default=-3.0, help='频域谷值卷积 γ')
    parser.add_argument('--time_sigma', type=float, default=3.0, help='时间域 dualistic 卷积缩放 σ')
    parser.add_argument('--freq_sigma', type=float, default=3.0, help='频域 dualistic 卷积缩放 σ')
    parser.add_argument('--freq_hidden', type=int, default=128)
    parser.add_argument('--freq_hvae_latent1', type=int, default=128)
    parser.add_argument('--freq_hvae_latent2', type=int, default=32)
    parser.add_argument('--freq_model', choices=['dualistic', 'conv', 'hvae'], default='conv', help='频域重建模块类型')
    parser.add_argument('--freq_topk', type=int, default=100, help='最大主频数，0 表示只按能量比例')
    parser.add_argument('--freq_energy_ratio', type=float, default=0.1, help='主频累计能量比例')
    parser.add_argument('--freq_sample_windows', type=int, default=2000)
    parser.add_argument('--freq_beta', type=float, default=1.0, help='频域 HVAE 损失权重')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--freq_score_weight', type=float, default=0.77 , help='频域残差在最终得分中的权重')
    parser.add_argument('--scale_stat', choices=['mean', 'quantile'], default='mean', help='每通道尺度的统计方式')
    parser.add_argument('--scale_quantile', type=float, default=0.9, help='scale_stat=quantile 时的分位数')
    parser.add_argument('--channel_score_agg', choices=['mean', 'max', 'topk'], default='mean', help='通道归一化误差的聚合方式')
    parser.add_argument('--channel_topk_ratio', type=float, default=0.2, help='当 channel_score_agg=topk 时的占比')
    parser.add_argument('--work_dir', type=str, default='work_dirs/freq_mace')
    return parser.parse_args()


def pick_device(arg: str) -> str:
    if arg == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    if arg == 'cuda' and not torch.cuda.is_available():
        print('[Warn] CUDA 不可用，自动切回 CPU')
        return 'cpu'
    return arg


def main():
    args = parse_args()
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f'[Device] 使用 {device}')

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

    mask, freq_indices = compute_frequency_mask(
        train_scaled,
        args.seq_length,
        args.freq_topk,
        args.freq_sample_windows,
        args.freq_energy_ratio,
    )
    mask_path = Path(args.work_dir) / 'freq_mask.npy'
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(mask_path, mask)
    idx_path = Path(args.work_dir) / 'freq_indices.npy'
    np.save(idx_path, freq_indices)
    print(f'[Pattern] Saved frequency mask to {mask_path}')
    print(f'[Pattern] Saved frequency indices to {idx_path}')

    train_dataset = WindowDataset(train_scaled, args.seq_length)
    test_dataset = WindowDataset(test_scaled, args.seq_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    channels = train_scaled.shape[1]
    model = FrequencyMACE(
        channels=channels,
        seq_length=args.seq_length,
        mask=mask,
        indices=freq_indices,
        time_kernel=args.time_kernel,
        time_gamma_peak=args.time_gamma_peak,
        time_gamma_valley=args.time_gamma_valley,
        time_sigma=args.time_sigma,
        time_dualistic=args.time_dualistic,
        freq_kernel=args.freq_kernel,
        freq_gamma_peak=args.freq_gamma_peak,
        freq_gamma_valley=args.freq_gamma_valley,
        freq_sigma=args.freq_sigma,
        freq_hidden=args.freq_hidden,
        freq_latent1=args.freq_hvae_latent1,
        freq_latent2=args.freq_hvae_latent2,
        freq_model=args.freq_model,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    freq_beta = args.freq_beta

    def channel_time_error(peak_rec, valley_rec, x):
        err_peak = F.mse_loss(peak_rec, x, reduction='none').mean(dim=2)
        err_valley = F.mse_loss(valley_rec, x, reduction='none').mean(dim=2)
        out = torch.maximum(err_peak, err_valley)
        return sanitize_error(out)

    def channel_freq_error(feat, peak_feat, valley_feat):
        diff_peak = (peak_feat - feat).pow(2)
        diff_valley = (valley_feat - feat).pow(2)
        diff = torch.maximum(diff_peak, diff_valley)
        B = diff.size(0)
        reshaped = diff.view(B, 2, channels, model.freq_bins)
        mask = model.freq_bin_mask.to(diff.device)
        mask = mask.expand(B, mask.size(1), -1, -1)
        counts = mask.sum(dim=3).clamp_min(1.0)
        masked = reshaped * mask
        per_channel = (masked.sum(dim=3) / counts).mean(dim=1)
        return sanitize_error(per_channel)

    def collect_channel_scales(loader: DataLoader):
        model.eval()
        time_vals = []
        freq_vals = []
        with torch.no_grad():
            for x in loader:
                x = x.to(device)
                peak_rec, valley_rec, _, _, _, feat, peak_feat, valley_feat, _ = model.reconstruct_all(x)
                time_err_c = channel_time_error(peak_rec, valley_rec, x)
                freq_err_c = channel_freq_error(feat, peak_feat, valley_feat)
                time_vals.append(time_err_c.detach().cpu())
                freq_vals.append(freq_err_c.detach().cpu())
        time_stack = torch.clamp(torch.cat(time_vals, dim=0), min=0.0) if time_vals else torch.zeros((1, channels))
        freq_stack = torch.clamp(torch.cat(freq_vals, dim=0), min=0.0) if freq_vals else torch.zeros((1, channels))
        if args.scale_stat == 'mean':
            time_scale_t = time_stack.mean(dim=0)
            freq_scale_t = freq_stack.mean(dim=0)
        else:
            q = float(np.clip(args.scale_quantile, 0.0, 1.0))
            time_scale_t = torch.quantile(time_stack, q, dim=0, keepdim=False)
            freq_scale_t = torch.quantile(freq_stack, q, dim=0, keepdim=False)
        time_scale = torch.clamp(time_scale_t, min=1e-6).numpy()
        freq_scale = torch.clamp(freq_scale_t, min=1e-6).numpy()
        return time_scale, freq_scale

    for ep in range(1, args.epochs + 1):
        model.train()
        total, count = 0.0, 0
        time_acc, freq_acc = 0.0, 0.0
        sample_acc = 0
        for x in train_loader:
            x = x.to(device)
            peak_rec, valley_rec, _, _, _, feat, peak_feat, valley_feat, extra = model.reconstruct_all(x)
            time_err_c = channel_time_error(peak_rec, valley_rec, x)
            time_loss = time_err_c.mean()
            freq_err_c = channel_freq_error(feat, peak_feat, valley_feat)
            if args.freq_model == 'hvae':
                (p_mu1, p_logvar1, p_mu2, p_logvar2), (v_mu1, v_logvar1, v_mu2, v_logvar2) = extra
                peak_kl = FrequencyHVAE.kl_mean(p_mu1, p_logvar1) + FrequencyHVAE.kl_mean(p_mu2, p_logvar2)
                valley_kl = FrequencyHVAE.kl_mean(v_mu1, v_logvar1) + FrequencyHVAE.kl_mean(v_mu2, v_logvar2)
                freq_loss = freq_err_c.mean() + peak_kl + valley_kl
            else:
                freq_loss = freq_err_c.mean()
            loss = time_loss + freq_beta * freq_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
            time_acc += time_loss.item() * x.size(0)
            freq_acc += freq_loss.item() * x.size(0)
            sample_acc += x.size(0)
        avg_total = total / max(count, 1)
        avg_time = time_acc / max(sample_acc, 1)
        avg_freq = freq_acc / max(sample_acc, 1)
        print(f'Epoch {ep}/{args.epochs} - Loss: {avg_total:.6f} (time={avg_time:.6f}, freq={avg_freq:.6f})')

    time_scale, freq_scale = collect_channel_scales(train_loader)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    time_scale_path = Path(args.work_dir) / 'time_channel_scale.npy'
    freq_scale_path = Path(args.work_dir) / 'freq_channel_scale.npy'
    np.save(time_scale_path, time_scale)
    np.save(freq_scale_path, freq_scale)

    freq_weight = float(np.clip(args.freq_score_weight, 0.0, 1.0))

    def aggregate_channels(values: torch.Tensor) -> torch.Tensor:
        if args.channel_score_agg == 'mean':
            return values.mean(dim=1)
        if args.channel_score_agg == 'max':
            return values.max(dim=1).values
        r = float(np.clip(args.channel_topk_ratio, 0.0, 1.0))
        topk = max(1, int(values.size(1) * r))
        top_vals, _ = torch.topk(values, topk, dim=1, largest=True)
        return top_vals.mean(dim=1)

    def compute_scores(loader: DataLoader, time_scale_np: np.ndarray, freq_scale_np: np.ndarray) -> np.ndarray:
        model.eval()
        out = []
        time_scale_t = torch.from_numpy(time_scale_np).to(device).view(1, -1)
        freq_scale_t = torch.from_numpy(freq_scale_np).to(device).view(1, -1)
        with torch.no_grad():
            for x in loader:
                x = x.to(device)
                peak_rec, valley_rec, _, _, _, feat, peak_feat, valley_feat, extra = model.reconstruct_all(x)
                time_err_c = channel_time_error(peak_rec, valley_rec, x)
                freq_err_c = channel_freq_error(feat, peak_feat, valley_feat)
                if args.freq_model == 'hvae':
                    (p_mu1, p_logvar1, p_mu2, p_logvar2), (v_mu1, v_logvar1, v_mu2, v_logvar2) = extra
                    freq_kl = FrequencyHVAE.kl_per_sample(p_mu1, p_logvar1) + FrequencyHVAE.kl_per_sample(p_mu2, p_logvar2)
                    freq_kl += FrequencyHVAE.kl_per_sample(v_mu1, v_logvar1) + FrequencyHVAE.kl_per_sample(v_mu2, v_logvar2)
                    freq_kl = freq_kl / channels
                    freq_err_c = freq_err_c + freq_kl.unsqueeze(1)
                norm_time = sanitize_error(time_err_c / time_scale_t)
                norm_freq = sanitize_error(freq_err_c / freq_scale_t)
                agg_time = aggregate_channels(norm_time)
                agg_freq = aggregate_channels(norm_freq)
                combined = (1.0 - freq_weight) * agg_time + freq_weight * agg_freq
                out.append(combined.detach().cpu().numpy())
        if out:
            return np.concatenate(out, axis=0)
        return np.zeros(0, dtype=np.float32)

    train_scores = compute_scores(train_loader, time_scale, freq_scale)
    test_scores = compute_scores(test_loader, time_scale, freq_scale)
    thr = float(np.quantile(train_scores, args.quantile))
    np.save(Path(args.work_dir) / 'freq_mace_train_window_scores.npy', train_scores)
    np.save(Path(args.work_dir) / 'freq_mace_test_window_scores.npy', test_scores)

    labels_train, labels_test = load_point_labels(
        args.file_path,
        (args.train_row_start, args.train_row_end),
        (args.test_row_start, None)
    )
    train_win = make_window_labels(labels_train, args.seq_length)
    test_win = make_window_labels(labels_test, args.seq_length)
    Wtr = min(len(train_scores), len(train_win))
    Wte = min(len(test_scores), len(test_win))
    train_scores = train_scores[:Wtr]
    test_scores = test_scores[:Wte]
    train_win = train_win[:Wtr]
    test_win = test_win[:Wte]

    print('\n== Window metrics ==')
    evaluate(train_scores, train_win, name='Train')
    evaluate(test_scores, test_win, thr, name='Test')

    point_scores = window_to_point_scores(test_scores, args.seq_length)
    train_point_scores = window_to_point_scores(train_scores, args.seq_length)
    pts_path = Path(args.work_dir) / 'freq_mace_point_scores.npy'
    np.save(pts_path, point_scores)
    np.save(Path(args.work_dir) / 'freq_mace_train_point_scores.npy', train_point_scores)
    print(f'[Save] point scores -> {pts_path}')
    plot_path = Path(args.work_dir) / 'freq_mace_point_scores.png'
    plot_point_series(point_scores, labels_test, 'Frequency-domain point scores', plot_path, thr)
    print(f'[Plot] 保存点级曲线: {plot_path}')

    meta = {
        "file_path": args.file_path,
        "use_cae_features": args.use_cae_features,
        "cae_train_path": args.cae_train_path,
        "cae_test_path": args.cae_test_path,
        "train_rows": args.train_row_end - args.train_row_start,
        "seq_length": args.seq_length,
        "freq_topk": args.freq_topk,
        "freq_energy_ratio": args.freq_energy_ratio,
        "mask_avg_bins": float(mask.sum() / max(mask.shape[0], 1)),
        "quantile": args.quantile,
        "freq_score_weight": freq_weight,
        "freq_beta": freq_beta,
        "freq_model": args.freq_model,
        "time_kernel": args.time_kernel,
        "freq_kernel": args.freq_kernel,
        "time_gamma_peak": args.time_gamma_peak,
        "time_gamma_valley": args.time_gamma_valley,
        "freq_gamma_peak": args.freq_gamma_peak,
        "freq_gamma_valley": args.freq_gamma_valley,
        "time_sigma": args.time_sigma,
        "freq_sigma": args.freq_sigma,
        "time_dualistic": args.time_dualistic,
        "freq_subset_bins": int(freq_indices.shape[1]),
        "scale_stat": args.scale_stat,
        "scale_quantile": args.scale_quantile,
        "channel_score_agg": args.channel_score_agg,
        "channel_topk_ratio": args.channel_topk_ratio,
        "time_scale_path": str(time_scale_path),
        "freq_scale_path": str(freq_scale_path),
        "train_window_scores": str((Path(args.work_dir) / 'freq_mace_train_window_scores.npy')),
        "test_window_scores": str((Path(args.work_dir) / 'freq_mace_test_window_scores.npy')),
        "train_point_scores_path": str((Path(args.work_dir) / 'freq_mace_train_point_scores.npy')),
        "test_point_scores_path": str(pts_path),
        "freq_mask_path": str(mask_path),
        "freq_indices_path": str(idx_path),
        "threshold": thr,
    }
    with open(Path(args.work_dir) / 'freq_mace_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] results saved to {args.work_dir}')


if __name__ == '__main__':
    main()
