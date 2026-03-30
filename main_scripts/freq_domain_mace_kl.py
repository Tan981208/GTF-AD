# -*- coding: utf-8 -*-
"""
参考 MACE 论文的窗口得分：时间域残差 + 频域 KL 差。
实现要点：
1. 时间域：可选 dualistic 卷积放大，再计算峰/谷重构 MSE。
2. 频域：对被选的主频子空间计算幅度概率，train 阶段聚合成参考分布。
3. 频域得分：窗口谱与参考谱的 KL 差（同论文的 log sum 比例）。
4. 最终得分：(1-w) * time_score + w * freq_score。
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules.Dataset import prepare_data
from modules.HVAE import window_to_point_scores
from sklearn.cluster import KMeans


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
    def __init__(self, data: np.ndarray, seq: int):
        self.data = data.astype(np.float32)
        self.seq = seq

    def __len__(self):
        return max(len(self.data) - self.seq + 1, 0)

    def __getitem__(self, idx):
        window = self.data[idx:idx + self.seq]
        return torch.from_numpy(window.T)


def build_window_array(arr: np.ndarray, seq: int) -> np.ndarray:
    total = max(len(arr) - seq + 1, 0)
    if total == 0:
        return np.zeros((0, seq, arr.shape[1]), dtype=np.float32)
    windows = [arr[i:i + seq] for i in range(total)]
    return np.stack(windows, axis=0).astype(np.float32)


def sample_windows(windows: np.ndarray, max_windows: int) -> np.ndarray:
    if len(windows) == 0:
        return windows
    if max_windows <= 0 or len(windows) <= max_windows:
        return windows
    idx = np.linspace(0, len(windows) - 1, max_windows).astype(int)
    return windows[idx]


def compute_frequency_mask_from_windows(windows: np.ndarray, topk: int, sample_windows_num: int, ratio: float):
    if windows.ndim != 3:
        raise ValueError(f'windows must have shape [W, L, C], got {windows.shape}')
    freq_bins = windows.shape[1] // 2 + 1
    channels = windows.shape[2]
    sampled = sample_windows(windows, sample_windows_num)
    if sampled.shape[0] == 0:
        mask = np.ones((channels, freq_bins), dtype=np.float32)
        return mask, np.arange(freq_bins, dtype=np.int64)[:1][None, :]
    amp_sum = np.zeros((channels, freq_bins), dtype=np.float64)
    for win in sampled:
        fft = np.fft.rfft(win, axis=0)
        amp = np.abs(fft).T
        amp_sum += amp
    mask = np.zeros_like(amp_sum)
    indices = []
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
        indices.append(keep)
    max_bins = max(len(v) for v in indices)
    idx_arr = np.full((channels, max_bins), -1, dtype=np.int64)
    for c, keep in enumerate(indices):
        idx_arr[c, :len(keep)] = keep
    return mask.astype(np.float32), idx_arr


def compute_mode_features(windows: np.ndarray, feature_type: str) -> np.ndarray:
    if len(windows) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    mean_feat = windows.mean(axis=1)
    if feature_type == 'mean':
        return mean_feat.astype(np.float32)
    std_feat = windows.std(axis=1)
    return np.concatenate([mean_feat, std_feat], axis=1).astype(np.float32)


def cluster_normal_modes(windows: np.ndarray, mode_count: int, feature_type: str, seed: int):
    features = compute_mode_features(windows, feature_type)
    if len(features) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, features.shape[1]), dtype=np.float32), None
    n_modes = max(1, min(int(mode_count), len(features)))
    if n_modes == 1:
        centers = features.mean(axis=0, keepdims=True)
        return np.zeros(len(features), dtype=np.int64), centers.astype(np.float32), None
    kmeans = KMeans(n_clusters=n_modes, random_state=seed, n_init=10)
    assignments = kmeans.fit_predict(features)
    return assignments.astype(np.int64), kmeans.cluster_centers_.astype(np.float32), kmeans


def assign_modes(windows: np.ndarray, centers: np.ndarray, feature_type: str) -> np.ndarray:
    if len(windows) == 0:
        return np.zeros(0, dtype=np.int64)
    if centers.shape[0] <= 1:
        return np.zeros(len(windows), dtype=np.int64)
    features = compute_mode_features(windows, feature_type)
    dists = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(dists, axis=1).astype(np.int64)


class DualConv(nn.Module):
    def __init__(self, channels: int, kernel: int, gamma: float):
        super().__init__()
        padding = kernel // 2
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel, padding=padding,
                              groups=channels, bias=False)
        self.gamma = max(1.0, abs(gamma))

    def forward(self, x: torch.Tensor, flip: bool = False):
        inp = -x if flip else x
        base = torch.clamp(inp, min=-5.0, max=5.0)
        scaled = torch.sign(base) * torch.pow(torch.abs(base) + 1e-6, self.gamma)
        out = self.conv(scaled)
        return -out if flip else out


class ContextMACE(nn.Module):
    def __init__(self, channels: int, seq: int, mask: np.ndarray, indices: np.ndarray, dualistic: bool):
        super().__init__()
        self.channels = channels
        self.seq = seq
        self.freq_bins_full = seq // 2 + 1
        self.register_buffer('mask_full', torch.from_numpy(mask))
        self.register_buffer('sel_idx', torch.from_numpy(indices))
        self.freq_bins = indices.shape[1]
        self.dualistic = dualistic
        if dualistic:
            self.peak = DualConv(channels, kernel=5, gamma=3.0)
            self.valley = DualConv(channels, kernel=5, gamma=3.0)
        else:
            padding = 2
            self.conv = nn.Conv1d(channels, channels, kernel_size=5, padding=padding, groups=channels, bias=False)

    def amplify(self, x: torch.Tensor):
        if self.dualistic:
            peak = self.peak(x, flip=False)
            valley = self.valley(x, flip=True)
            return (peak - valley) / 2
        return torch.relu(self.conv(x))

    def context_fft(self, x: torch.Tensor, mask_full: torch.Tensor | None = None,
                    sel_idx: torch.Tensor | None = None):
        fft = torch.fft.rfft(x, dim=-1)
        mask = self.mask_full if mask_full is None else mask_full
        idx = self.sel_idx if sel_idx is None else sel_idx
        mask = mask.to(x.device).unsqueeze(0)
        fft = fft * mask
        idx = idx.to(x.device)
        safe_idx = torch.clamp(idx, min=0)
        gather = safe_idx.unsqueeze(0).expand(fft.size(0), -1, -1)
        real = fft.real.gather(2, gather)
        imag = fft.imag.gather(2, gather)
        valid = (idx >= 0).float().unsqueeze(0)
        return real * valid, imag * valid

    def forward(self, x: torch.Tensor, mask_full: torch.Tensor | None = None,
                sel_idx: torch.Tensor | None = None):
        strong = self.amplify(x)
        real, imag = self.context_fft(strong, mask_full=mask_full, sel_idx=sel_idx)
        amp = torch.sqrt(real.pow(2) + imag.pow(2))
        amp = torch.clamp(amp, min=1e-6)
        amp_sum = amp.sum(dim=2, keepdim=True)
        prob = amp / amp_sum
        return strong, prob


def make_window_labels(point_labels: np.ndarray, seq: int) -> np.ndarray:
    N = len(point_labels)
    W = max(N - seq + 1, 0)
    out = np.zeros(W, dtype=np.int32)
    for i in range(W):
        out[i] = 1 if np.max(point_labels[i:i + seq]) > 0 else 0
    return out


def load_point_labels(file_path: str, train_slice, test_slice):
    df = pd.read_excel(file_path)
    labels = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values

    def slice_range(start, end):
        if end is None:
            return labels[start:]
        return labels[start:end]

    s1, e1 = train_slice
    s2, e2 = test_slice
    return slice_range(s1, e1), slice_range(s2, e2)


def build_reference(model: ContextMACE, loader: DataLoader, device: str):
    with torch.no_grad():
        agg = None
        total = 0
        for batch in loader:
            batch = batch.to(device)
            _, prob = model(batch)
            if agg is None:
                agg = prob.sum(dim=0)
            else:
                agg += prob.sum(dim=0)
            total += prob.size(0)
        ref = agg / max(total, 1)
        return ref.clamp(min=1e-6)


def build_reference_from_windows(model: ContextMACE,
                                 windows: np.ndarray,
                                 mask: np.ndarray,
                                 indices: np.ndarray,
                                 batch_size: int,
                                 device: str):
    if len(windows) == 0:
        raise RuntimeError('cannot build reference from empty windows')
    mask_t = torch.from_numpy(mask.astype(np.float32))
    idx_t = torch.from_numpy(indices.astype(np.int64))
    agg = None
    total = 0
    with torch.no_grad():
        for start in range(0, len(windows), batch_size):
            chunk = windows[start:start + batch_size]
            batch = torch.from_numpy(np.transpose(chunk, (0, 2, 1))).to(device)
            _, prob = model(batch, mask_full=mask_t, sel_idx=idx_t)
            prob_sum = prob.sum(dim=0)
            agg = prob_sum if agg is None else agg + prob_sum
            total += prob.size(0)
    ref = agg / max(total, 1)
    return ref.clamp(min=1e-6).cpu()


def time_loss(x: torch.Tensor, recon: torch.Tensor):
    return F.mse_loss(recon, x, reduction='none').mean(dim=2)


def freq_kl(prob: torch.Tensor, ref: torch.Tensor):
    prob = prob.clamp(min=1e-8)
    ref = ref.clamp(min=1e-8)
    return torch.sum(prob * torch.log(prob / ref.unsqueeze(0)), dim=2).mean(dim=1)


def save_score_plot(test_scores: np.ndarray,
                    out_path: Path,
                    test_labels=None):
    values = np.asarray(test_scores, dtype=float)
    xs = np.arange(len(values))
    plt.figure(figsize=(12, 4), dpi=150)
    if len(values) > 0:
        plt.plot(xs, values, color='#2c3e50', label='score')
        if test_labels is not None and len(test_labels) == len(values):
            labels = np.array(test_labels) > 0
            if labels.any():
                padded = np.pad(labels.astype(int), (1, 1), constant_values=0)
                edges = np.diff(padded)
                starts = np.where(edges == 1)[0]
                ends = np.where(edges == -1)[0]
                for idx, (s, e) in enumerate(zip(starts, ends)):
                    plt.axvspan(s, e, color='#e74c3c', alpha=0.18,
                                label='label=1' if idx == 0 else None)
    else:
        plt.text(0.5, 0.5, 'No data', transform=plt.gca().transAxes,
                 ha='center', va='center', color='#7f8c8d')
    plt.title('Frequency-Domain Discrimination Path Scores')
    plt.xlabel('Time Step')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def aggregate_channels(values: torch.Tensor, mode: str, ratio: float):
    if mode == 'mean':
        return values.mean(dim=1)
    if mode == 'max':
        return values.max(dim=1).values
    topk = max(1, int(values.size(1) * ratio))
    top_vals, _ = torch.topk(values, topk, dim=1, largest=True)
    return top_vals.mean(dim=1)


def compute_mode_scores(model: ContextMACE,
                        windows: np.ndarray,
                        assignments: np.ndarray,
                        mode_masks: list[np.ndarray],
                        mode_indices: list[np.ndarray],
                        mode_refs: list[torch.Tensor],
                        batch_size: int,
                        device: str,
                        freq_weight: float,
                        channel_agg: str,
                        channel_topk_ratio: float):
    scores = np.zeros(len(windows), dtype=np.float32)
    for mode_id in range(len(mode_masks)):
        mode_pos = np.where(assignments == mode_id)[0]
        if len(mode_pos) == 0:
            continue
        mask_t = torch.from_numpy(mode_masks[mode_id].astype(np.float32))
        idx_t = torch.from_numpy(mode_indices[mode_id].astype(np.int64))
        ref_t = mode_refs[mode_id].to(device)
        mode_scores = []
        with torch.no_grad():
            for start in range(0, len(mode_pos), batch_size):
                sel = mode_pos[start:start + batch_size]
                batch_np = windows[sel]
                batch = torch.from_numpy(np.transpose(batch_np, (0, 2, 1))).to(device)
                amplified, prob = model(batch, mask_full=mask_t, sel_idx=idx_t)
                t_err = time_loss(batch, amplified)
                t_score = aggregate_channels(t_err, channel_agg, channel_topk_ratio)
                f_score = freq_kl(prob, ref_t)
                score = (1 - freq_weight) * t_score + freq_weight * f_score
                mode_scores.append(score.cpu().numpy())
        scores[mode_pos] = np.concatenate(mode_scores, axis=0)
    return scores


def main():
    parser = argparse.ArgumentParser(description='Context-aware FFT + KL anomaly detector')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--use_cae_features', action='store_true', default=False, help='使用 CAE 预计算特征 (train/test npy)')
    parser.add_argument('--cae_train_path', type=str, default=r'work_dirs\cae_features\train_cae.npy')
    parser.add_argument('--cae_test_path', type=str, default=r'work_dirs\cae_features\test_cae.npy')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--dualistic', action='store_true', help='使用 dualistic 卷积放大')
    parser.add_argument('--freq_topk', type=int, default=30)
    parser.add_argument('--freq_energy_ratio', type=float, default=0.2)
    parser.add_argument('--freq_sample_windows', type=int, default=2000)
    parser.add_argument('--freq_weight', type=float, default=0.5)
    parser.add_argument('--channel_agg', choices=['mean', 'max', 'topk'], default='topk')
    parser.add_argument('--channel_topk_ratio', type=float, default=0.2)
    parser.add_argument('--mode_count', type=int, default=3,
                        help='正常模式数量，1 表示退化为单全局频谱参考')
    parser.add_argument('--mode_feature', choices=['mean', 'meanstd'], default='meanstd',
                        help='用于正常模式聚类的窗口特征')
    parser.add_argument('--mode_min_windows', type=int, default=64,
                        help='模式窗口过少时回退到全局参考')
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--work_dir', type=str, default='work_dirs/freq_mace_kl')
    args = parser.parse_args()

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    set_seed(args.seed)

    if not os.path.isfile(args.file_path) and not args.use_cae_features:
        raise FileNotFoundError(
            f'Dataset file not found: {args.file_path}. '
            'Please download the dataset from its official source and pass the local path via --file_path.'
        )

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

    labels_test = None
    if os.path.isfile(args.file_path):
        _, labels_test = load_point_labels(
            args.file_path,
            train_slice=(args.train_row_start, args.train_row_end),
            test_slice=(args.test_row_start, None)
        )
    elif args.use_cae_features:
        print('[Warn] file_path unavailable, skip label-based evaluation/plot overlays.')

    train_windows = build_window_array(train_scaled, args.seq_length)
    test_windows = build_window_array(test_scaled, args.seq_length)
    train_mode_assign, mode_centers, _ = cluster_normal_modes(
        train_windows, args.mode_count, args.mode_feature, args.seed
    )
    test_mode_assign = assign_modes(test_windows, mode_centers, args.mode_feature)

    train_dataset = WindowDataset(train_scaled, args.seq_length)
    test_dataset = WindowDataset(test_scaled, args.seq_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    global_mask, global_freq_idx = compute_frequency_mask_from_windows(
        train_windows,
        args.freq_topk,
        args.freq_sample_windows,
        args.freq_energy_ratio,
    )
    model = ContextMACE(train_scaled.shape[1], args.seq_length, global_mask, global_freq_idx, args.dualistic).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            batch = batch.to(device)
            amplified, prob = model(batch)
            recon = batch  # 这里直接用放大后的信号与原信号对齐
            t_loss = time_loss(batch, amplified).mean()
            optimizer.zero_grad()
            t_loss.backward()
            optimizer.step()
            total += t_loss.item() * batch.size(0)
            count += batch.size(0)
        print(f'Epoch {ep}/{args.epochs} - time_loss={total / max(1, count):.6f}')

    model.eval()
    global_ref = build_reference_from_windows(
        model, train_windows, global_mask, global_freq_idx, args.batch_size, device
    )
    mode_total = max(1, mode_centers.shape[0])
    mode_masks = []
    mode_indices = []
    mode_refs = []
    mode_sizes = []
    mode_sources = []
    for mode_id in range(mode_total):
        mode_windows = train_windows[train_mode_assign == mode_id]
        mode_sizes.append(int(len(mode_windows)))
        if len(mode_windows) < max(1, args.mode_min_windows):
            mode_masks.append(global_mask.copy())
            mode_indices.append(global_freq_idx.copy())
            mode_refs.append(global_ref.clone())
            mode_sources.append('global_fallback')
            continue
        mask, freq_idx = compute_frequency_mask_from_windows(
            mode_windows,
            args.freq_topk,
            args.freq_sample_windows,
            args.freq_energy_ratio,
        )
        ref_prob = build_reference_from_windows(
            model, mode_windows, mask, freq_idx, args.batch_size, device
        )
        mode_masks.append(mask)
        mode_indices.append(freq_idx)
        mode_refs.append(ref_prob)
        mode_sources.append('mode_specific')

    train_scores = compute_mode_scores(
        model, train_windows, train_mode_assign,
        mode_masks, mode_indices, mode_refs,
        args.batch_size, device,
        args.freq_weight, args.channel_agg, args.channel_topk_ratio,
    )
    test_scores = compute_mode_scores(
        model, test_windows, test_mode_assign,
        mode_masks, mode_indices, mode_refs,
        args.batch_size, device,
        args.freq_weight, args.channel_agg, args.channel_topk_ratio,
    )
    thr = float(np.quantile(train_scores, args.quantile))

    y_test_win = None
    if labels_test is not None:
        y_test_win = make_window_labels(labels_test, args.seq_length)
        Wte = min(len(test_scores), len(y_test_win))
        test_scores = test_scores[:Wte]
        y_test_win = y_test_win[:Wte]

    os.makedirs(args.work_dir, exist_ok=True)
    np.save(Path(args.work_dir) / 'train_window_scores.npy', train_scores)
    np.save(Path(args.work_dir) / 'test_window_scores.npy', test_scores)
    np.save(Path(args.work_dir) / 'train_mode_assignments.npy', train_mode_assign)
    np.save(Path(args.work_dir) / 'test_mode_assignments.npy', test_mode_assign)
    np.save(Path(args.work_dir) / 'mode_centers.npy', mode_centers)
    save_score_plot(test_scores, Path(args.work_dir) / 'score_plot.png', test_labels=y_test_win)
    if len(train_scores) >= 1:
        train_point_scores = window_to_point_scores(train_scores, args.seq_length, agg='mean')
        np.save(Path(args.work_dir) / 'freq_train_point_scores.npy', train_point_scores)
    if labels_test is not None and len(labels_test) >= args.seq_length and len(test_scores) >= 1:
        point_scores = window_to_point_scores(test_scores, args.seq_length, agg='mean')
        point_labels = labels_test[:len(point_scores)]
        np.save(Path(args.work_dir) / 'freq_point_scores.npy', point_scores)
        np.save(Path(args.work_dir) / 'freq_point_labels.npy', point_labels)
    meta = {
        "file_path": args.file_path,
        "use_cae_features": args.use_cae_features,
        "cae_train_path": args.cae_train_path,
        "cae_test_path": args.cae_test_path,
        "freq_topk": args.freq_topk,
        "freq_energy_ratio": args.freq_energy_ratio,
        "freq_weight": args.freq_weight,
        "dualistic": args.dualistic,
        "channel_agg": args.channel_agg,
        "channel_topk_ratio": args.channel_topk_ratio,
        "mode_count": int(mode_total),
        "mode_feature": args.mode_feature,
        "mode_min_windows": args.mode_min_windows,
        "mode_sizes": mode_sizes,
        "mode_sources": mode_sources,
        "quantile": args.quantile,
        "threshold": thr,
    }
    with open(Path(args.work_dir) / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved scores to {args.work_dir}, threshold={thr:.6f}')


if __name__ == '__main__':
    main()
