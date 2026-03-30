# -*- coding: utf-8 -*-
"""
CNN autoencoder anomaly detection on 2D FFT embeddings.
- FFT 特征来自 precompute_fft_features.py（train_fft.npy/test_fft.npy）
- 每个时间步 reshape 为 [1, channels, freq_bins]，用卷积自编码器重构
- 重构误差 -> 窗口/点级分数，并输出指标与可视化
"""
import os
import argparse
import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score


class FreqImageDataset(Dataset):
    def __init__(self, arr: np.ndarray, channels: int, freq_bins: int):
        super().__init__()
        assert arr.shape[1] == channels * freq_bins, 'FFT feature dimension mismatch meta info'
        self.arr = arr.reshape(-1, channels, freq_bins).astype(np.float32)

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, idx):
        x = torch.from_numpy(self.arr[idx])  # [C, F]
        x = x.unsqueeze(0)  # [1,C,F]
        return x, 0


class FFTCAE(nn.Module):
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


def train(model, loader, device, epochs=60, lr=3e-4, ckpt='work_dirs/fft_cnn.pth'):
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
def scores_fft(model, loader, device, agg='topk', topk_ratio=0.1):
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


def load_point_labels(file_path, train_slice, test_slice):
    import pandas as pd
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    return y_all[s1:e1], y_all[s2:e2]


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


def plot_series(scores, labels, title, path, threshold=None):
    xs = np.arange(len(scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, scores, color='#2c3e50')
    if threshold is not None:
        plt.axhline(threshold, color='#e74c3c', linestyle='--')
    if labels is not None and len(labels) >= len(xs):
        anom = np.where(labels[:len(xs)] > 0)[0]
        if len(anom) > 0:
            plt.scatter(anom, scores[anom], color='#e67e22', s=10)
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser(description='FFT 2D CNN anomaly detection')
    ap.add_argument('--fft_train', type=str, default='work_dirs/fft_features/train_fft.npy')
    ap.add_argument('--fft_test', type=str, default='work_dirs/fft_features/test_fft.npy')
    ap.add_argument('--meta_path', type=str, default='work_dirs/fft_features/meta.json')
    ap.add_argument('--file_path', type=str,
                    default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=5000)
    ap.add_argument('--test_row_start', type=int, default=5000)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--base_ch', type=int, default=32)
    ap.add_argument('--quantile', type=float, default=0.99)
    ap.add_argument('--score_agg', choices=['mean', 'max', 'topk', 'hybrid'], default='topk')
    ap.add_argument('--topk_ratio', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    if not (os.path.isfile(args.fft_train) and os.path.isfile(args.fft_test)):
        raise FileNotFoundError('FFT 特征文件缺失，请先运行 precompute_fft_features.py')
    if not os.path.isfile(args.meta_path):
        raise FileNotFoundError('缺少 FFT meta.json')
    meta = json.load(open(args.meta_path, encoding='utf-8'))
    channels = int(meta.get('channels', 0))
    freq_bins = int(meta.get('freq_bins', 0))
    if channels <= 0 or freq_bins <= 0:
        raise ValueError('meta.json 缺少 channels/freq_bins')

    train_fft = np.load(args.fft_train)
    test_fft = np.load(args.fft_test)
    print(f'[FFT] train shape={train_fft.shape}, test shape={test_fft.shape}')

    set_seed(args.seed)
    os.makedirs('work_dirs', exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    train_ds = FreqImageDataset(train_fft, channels, freq_bins)
    test_ds = FreqImageDataset(test_fft, channels, freq_bins)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    net = FFTCAE(in_channels=1, base_ch=int(args.base_ch))
    ckpt = 'work_dirs/fft_cnn.pth'
    train(net, train_loader, device=device, epochs=int(args.epochs), lr=float(args.lr), ckpt=ckpt)
    net.load_state_dict(torch.load(ckpt, map_location=device))

    train_scores = scores_fft(net, train_loader, device=device, agg=args.score_agg, topk_ratio=args.topk_ratio)
    test_scores = scores_fft(net, test_loader, device=device, agg=args.score_agg, topk_ratio=args.topk_ratio)
    thr = float(np.quantile(train_scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={thr:.6f}')
    np.save('work_dirs/fft_cnn_train_scores.npy', train_scores)
    np.save('work_dirs/fft_cnn_test_scores.npy', test_scores)

    plot_series(train_scores, None, 'FFT-CNN train window score', 'work_dirs/fft_cnn_train_scores.png')
    plot_series(test_scores, None, 'FFT-CNN test window score', 'work_dirs/fft_cnn_test_scores.png', threshold=thr)

    try:
        y_tr, y_te = load_point_labels(
            args.file_path,
            train_slice=(args.train_row_start, args.train_row_end),
            test_slice=(args.test_row_start, None),
        )
        train_len = min(len(train_scores), len(y_tr))
        test_len = min(len(test_scores), len(y_te))
        train_scores_eval = train_scores[:train_len]
        y_tr_eval = y_tr[:train_len]
        test_scores_eval = test_scores[:test_len]
        y_te_eval = y_te[:test_len]

        print('\n== Window-level metrics (Train/Test) ==')
        evaluate(train_scores_eval, y_tr_eval, threshold=None, name='Train')
        evaluate(test_scores_eval, y_te_eval, threshold=thr, name='Test')
        plot_series(test_scores_eval, y_te_eval,
                    'FFT-CNN point-wise score (Test)', 'work_dirs/fft_cnn_point_scores.png', threshold=thr)
    except Exception as e:
        print(f'[Warn] label-based evaluation skipped: {e}')


if __name__ == '__main__':
    main()
