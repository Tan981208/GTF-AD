# -*- coding: utf-8 -*-
"""
FFT -> normalization -> IFFT reconstruction -> CNN autoencoder for anomaly detection.
- 直接从原始序列提取滑动窗口，按时间维做 FFT
- 对频域系数做归一化，再 IFFT 回时域，得到滤波/归一化后的窗口
- 将每个窗口 reshape 为 [1, channels, seq_length] 的“图像”，用 2D CNN 自编码器重构
- 重构误差作为窗口分数，再映射到点级进行评估/可视化
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score

from modules.Dataset import prepare_data


class FFTIFFTDataset(Dataset):
    def __init__(self, data: np.ndarray, seq_length: int, norm: str = 'max'):
        super().__init__()
        self.data = torch.tensor(data, dtype=torch.float32)
        self.seq_length = int(seq_length)
        self.norm = norm.lower()

    def __len__(self):
        return max(0, self.data.shape[0] - self.seq_length + 1)

    def _normalize(self, spec: torch.Tensor) -> torch.Tensor:
        if self.norm == 'max':
            denom = spec.abs().amax(dim=0, keepdim=True).clamp_min(1e-8)
            return spec / denom
        if self.norm == 'l2':
            denom = torch.sqrt(torch.sum(spec.abs() ** 2, dim=0, keepdim=True)).clamp_min(1e-8)
            return spec / denom
        if self.norm == 'mean':
            denom = spec.abs().mean(dim=0, keepdim=True).clamp_min(1e-8)
            return spec / denom
        return spec

    def __getitem__(self, idx):
        seg = self.data[idx:idx + self.seq_length]  # [L, C]
        spec = torch.fft.rfft(seg, dim=0)
        spec = self._normalize(spec)
        recon = torch.fft.irfft(spec, n=self.seq_length, dim=0)  # [L, C]
        img = recon.transpose(0, 1).unsqueeze(0)  # [1, C, L]
        return img, 0


class TimeFreqCAE(nn.Module):
    def __init__(self, in_channels=1, base_ch=32):
        super().__init__()
        c = base_ch
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c * 4, c * 2, 3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c * 2, c * 2, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, 3, stride=2, padding=1, output_padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, in_channels, 3, padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        if y.size(-2) != x.size(-2) or y.size(-1) != x.size(-1):
            y = nn.functional.interpolate(y, size=(x.size(-2), x.size(-1)), mode='bilinear', align_corners=False)
        return y


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train(model, loader, device, epochs=50, lr=3e-4, ckpt='work_dirs/fft_ifft_cnn.pth'):
    model = model.to(device)
    model.train()
    opt = optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    for ep in range(1, epochs + 1):
        total, cnt = 0.0, 0
        for x, _ in loader:
            x = x.to(device)
            y = model(x)
            loss = loss_fn(y, x)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * x.size(0); cnt += x.size(0)
        print(f'Epoch {ep}/{epochs} - Recon MSE: {total/max(cnt,1):.6f}')
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)


@torch.no_grad()
def collect_scores(model, loader, device, agg='topk', topk_ratio=0.1):
    model.eval()
    scores = []
    for x, _ in loader:
        x = x.to(device)
        y = model(x)
        err = (x - y).pow(2)
        if agg == 'topk':
            vals = err.flatten(start_dim=1)
            k = max(1, int(vals.size(1) * float(topk_ratio)))
            topk_vals, _ = torch.topk(vals, k=k, dim=1)
            s = topk_vals.mean(dim=1)
        elif agg == 'max':
            s = err.amax(dim=(1, 2, 3))
        elif agg == 'hybrid':
            mean_s = err.mean(dim=(1, 2, 3))
            vals = err.flatten(start_dim=1)
            k = max(1, int(vals.size(1) * float(topk_ratio)))
            topk_vals, _ = torch.topk(vals, k=k, dim=1)
            s = 0.5 * (mean_s + topk_vals.mean(dim=1))
        else:
            s = err.mean(dim=(1, 2, 3))
        scores.append(s.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)


def make_window_labels(point_labels: np.ndarray, L: int) -> np.ndarray:
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i + L]) > 0 else 0
    return y


def window_to_point_scores(window_scores: np.ndarray, L: int, agg='max'):
    W = len(window_scores)
    T = W + L - 1
    if agg == 'max':
        pts = np.full(T, -np.inf, dtype=np.float32)
        for i, s in enumerate(window_scores):
            pts[i:i + L] = np.maximum(pts[i:i + L], s)
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros(T, dtype=np.float64)
        cnts = np.zeros(T, dtype=np.int32)
        for i, s in enumerate(window_scores):
            sums[i:i + L] += s
            cnts[i:i + L] += 1
        pts = (sums / np.maximum(cnts, 1)).astype(np.float32)
    return pts


def plot_point_series(points: np.ndarray, labels: np.ndarray, title: str, path: str, threshold=None):
    xs = np.arange(len(points))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, points, color='#2c3e50')
    if threshold is not None:
        plt.axhline(threshold, color='#e74c3c', linestyle='--')
    if labels is not None and len(labels) >= len(xs):
        anom = np.where(labels[:len(xs)] > 0)[0]
        if len(anom) > 0:
            plt.scatter(anom, points[anom], color='#e67e22', s=10)
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def evaluate(scores, labels, threshold=None, name='Test'):
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc, ap


def load_point_labels(file_path, train_slice, test_slice):
    import pandas as pd
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    return y_all[s1:e1], y_all[s2:e2]


def main():
    ap = argparse.ArgumentParser(description='FFT-normalize-IFFT CNN anomaly detection')
    ap.add_argument('--file_path', type=str,
                    default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=5000)
    ap.add_argument('--test_row_start', type=int, default=5000)
    ap.add_argument('--feature_col_start', type=int, default=1)
    ap.add_argument('--feature_col_end', type=int, default=77)
    ap.add_argument('--seq_length', type=int, default=100)
    ap.add_argument('--fft_norm', choices=['max', 'l2', 'mean', 'none'], default='max')
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--base_ch', type=int, default=32)
    ap.add_argument('--score_agg', choices=['mean', 'max', 'topk', 'hybrid'], default='topk')
    ap.add_argument('--topk_ratio', type=float, default=0.1)
    ap.add_argument('--quantile', type=float, default=0.99)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--agg', choices=['max', 'mean'], default='max')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs('work_dirs', exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_scaled, test_scaled = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        augment_anomaly=False,
        augment_value=1.0,
        remove_zero_var=True,
    )

    train_ds = FFTIFFTDataset(train_scaled, seq_length=int(args.seq_length), norm=args.fft_norm)
    test_ds = FFTIFFTDataset(test_scaled, seq_length=int(args.seq_length), norm=args.fft_norm)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    net = TimeFreqCAE(in_channels=1, base_ch=int(args.base_ch))
    ckpt = 'work_dirs/fft_ifft_cnn.pth'
    train(net, train_loader, device=device, epochs=int(args.epochs), lr=float(args.lr), ckpt=ckpt)
    net.load_state_dict(torch.load(ckpt, map_location=device))

    train_scores = collect_scores(net, train_loader, device=device, agg=args.score_agg, topk_ratio=args.topk_ratio)
    test_scores = collect_scores(net, test_loader, device=device, agg=args.score_agg, topk_ratio=args.topk_ratio)
    thr = float(np.quantile(train_scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={thr:.6f}')
    np.save('work_dirs/fft_ifft_train_scores.npy', train_scores)
    np.save('work_dirs/fft_ifft_test_scores.npy', test_scores)

    plot_point_series(train_scores, None, 'FFT-IFFT CNN train scores', 'work_dirs/fft_ifft_train_scores.png')
    plot_point_series(test_scores, None, 'FFT-IFFT CNN test scores', 'work_dirs/fft_ifft_test_scores.png', threshold=thr)

    try:
        y_train_point, y_test_point = load_point_labels(
            args.file_path,
            train_slice=(args.train_row_start, args.train_row_end),
            test_slice=(args.test_row_start, None),
        )
        y_train_win = make_window_labels(y_train_point, args.seq_length)
        y_test_win = make_window_labels(y_test_point, args.seq_length)
        Wtr = min(len(train_scores), len(y_train_win))
        Wte = min(len(test_scores), len(y_test_win))
        train_scores_eval = train_scores[:Wtr]
        test_scores_eval = test_scores[:Wte]
        y_train_win = y_train_win[:Wtr]
        y_test_win = y_test_win[:Wte]

        print('\n== Window-level metrics (Train/Test) ==')
        evaluate(train_scores_eval, y_train_win, threshold=None, name='Train')
        evaluate(test_scores_eval, y_test_win, threshold=thr, name='Test')

        pts_test = window_to_point_scores(test_scores_eval, args.seq_length, agg=args.agg)
        plot_point_series(pts_test, y_test_point, 'FFT-IFFT point-wise score (Test)',
                          'work_dirs/fft_ifft_point_scores.png', threshold=thr)
        print('Saved: work_dirs/fft_ifft_point_scores.png')
    except Exception as e:
        print(f'[Warn] label evaluation skipped: {e}')


if __name__ == '__main__':
    main()
