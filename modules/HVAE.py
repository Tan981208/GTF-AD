# -*- coding: utf-8 -*-
"""
Hierarchical VAE baseline for time-series anomaly detection.
Builds upon VAE.py but introduces two latent levels (z1 global, z2 refinement)
to provide a stronger generative prior when comparing with Transformer-AD.
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.optim as optim  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from modules.Dataset import prepare_data, get_dataloader  # noqa: E402


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class HierarchicalVAE(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int,
                 latent_dim1: int, latent_dim2: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # first latent level
        self.mu1 = nn.Linear(hidden_dim, latent_dim1)
        self.logvar1 = nn.Linear(hidden_dim, latent_dim1)
        # combine encoder hidden + z1 for second level
        self.combine = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim1, hidden_dim),
            nn.GELU(),
        )
        self.mu2 = nn.Linear(hidden_dim, latent_dim2)
        self.logvar2 = nn.Linear(hidden_dim, latent_dim2)
        # decoder consumes concatenated z1+z2
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim1 + latent_dim2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def encode(self, x):
        h = self.encoder(x)
        mu1 = self.mu1(h)
        logvar1 = self.logvar1(h)
        z1 = self.reparameterize(mu1, logvar1)
        comb = self.combine(torch.cat([h, z1], dim=1))
        mu2 = self.mu2(comb)
        logvar2 = self.logvar2(comb)
        z2 = self.reparameterize(mu2, logvar2)
        return z1, z2, mu1, logvar1, mu2, logvar2

    def decode(self, z1, z2):
        return self.decoder(torch.cat([z1, z2], dim=1))

    def forward(self, x):
        z1, z2, mu1, logvar1, mu2, logvar2 = self.encode(x)
        recon = self.decode(z1, z2)
        return recon, mu1, logvar1, mu2, logvar2

    @staticmethod
    def kl_loss(mu, logvar):
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def window_to_point_scores(window_scores, L, agg='max'):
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


def load_point_labels(file_path, train_slice, test_slice):
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    return y_all[s1:e1], y_all[s2:e2]


def make_window_labels(point_labels, L):
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i + L]) > 0 else 0
    return y


def evaluate_window_metrics(scores, labels, threshold=None, name='Test'):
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
        p, r, f1, _ = precision_recall_fscore_support(
            labels, preds, average='binary', zero_division=0
        )
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc, ap


def plot_point_series(point_scores, labels_point, title, path, threshold=None):
    xs = np.arange(len(point_scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores, color='#2c3e50', label='score')
    if threshold is not None:
        plt.axhline(threshold, color='#d35400', linestyle='--', label=f'thr={threshold:.4f}')
    if labels_point is not None and len(labels_point) == len(point_scores):
        anomaly_idx = np.where(labels_point > 0)[0]
        if len(anomaly_idx) > 0:
            plt.scatter(anomaly_idx, point_scores[anomaly_idx], color='#e74c3c', s=6, label='label=1')
    plt.title(title)
    plt.xlabel('Point index')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Hierarchical VAE baseline for anomaly detection.')
    parser.add_argument('--dataset', choices=['swat', 'custom'], default='swat')
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=8000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--augment_anomaly', action='store_true', default=False)
    parser.add_argument('--augment_value', type=float, default=1.0)
    parser.add_argument('--remove_zero_var', action='store_true', default=True)

    parser.add_argument('--use_precomputed', action='store_true', default=True)
    parser.add_argument('--precomputed_source', choices=['gat', 'cae'], default='cae')
    parser.add_argument('--precomputed_train', type=str,
                        default='work_dirs/gat_features/train_gat.npy')
    parser.add_argument('--precomputed_test', type=str,
                        default='work_dirs/gat_features/test_gat.npy')

    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--latent_dim1', type=int, default=128)
    parser.add_argument('--latent_dim2', type=int, default=64)
    parser.add_argument('--beta1', type=float, default=1e-3)
    parser.add_argument('--beta2', type=float, default=5e-4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--point_agg', choices=['max', 'mean'], default='max')

    parser.add_argument('--work_dir', type=str, default='work_dirs/hvae_baseline')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.use_precomputed:
        gat_tr, gat_te = 'work_dirs/gat_features/train_gat.npy', 'work_dirs/gat_features/test_gat.npy'
        cae_tr, cae_te = 'work_dirs/cae_features/train_cae.npy', 'work_dirs/cae_features/test_cae.npy'
        if args.precomputed_source == 'cae' and args.precomputed_train == gat_tr and args.precomputed_test == gat_te:
            args.precomputed_train, args.precomputed_test = cae_tr, cae_te
        if args.precomputed_source == 'gat' and args.precomputed_train == cae_tr and args.precomputed_test == cae_te:
            args.precomputed_train, args.precomputed_test = gat_tr, gat_te

    if args.dataset == 'swat' and not args.use_precomputed:
        args.file_path = 'data/swat/SWaT_dataset.xlsx'
        args.feature_col_start = 1
        args.feature_col_end = 77
        args.train_row_start = 4
        args.train_row_end = 5000
        args.test_row_start = 5000

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[Device] 使用 {device}')

    if args.use_precomputed and os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test):
        train_scaled = np.load(args.precomputed_train)
        test_scaled = np.load(args.precomputed_test)
        print(f"[Data] 读取预计算特征: {train_scaled.shape} / {test_scaled.shape}")
    else:
        train_scaled, test_scaled = prepare_data(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            test_row_start=args.test_row_start,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            augment_anomaly=args.augment_anomaly,
            augment_value=args.augment_value,
            remove_zero_var=args.remove_zero_var,
        )
        print(f"[Data] 从 Excel 加载特征: {train_scaled.shape} / {test_scaled.shape}")

    train_loader = get_dataloader(
        train_scaled, test_scaled,
        batch_size=args.batch_size, seq_length=args.seq_length,
        data_type='train', shuffle=True,
    )
    test_loader = get_dataloader(
        train_scaled, test_scaled,
        batch_size=args.batch_size, seq_length=args.seq_length,
        data_type='test', shuffle=False,
    )
    if len(train_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError('滑动窗口数量为 0，请检查 seq_length 与数据切分。')

    sample_batch = next(iter(train_loader))[0]
    c, l = sample_batch.shape[1], sample_batch.shape[2]
    in_dim = c * l
    model = HierarchicalVAE(in_dim, args.hidden_dim, args.latent_dim1, args.latent_dim2).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    recon_loss_fn = nn.MSELoss()

    def flatten_batch(batch):
        return batch.reshape(batch.size(0), -1)

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = total_recon = total_kl1 = total_kl2 = 0.0
        count = 0
        for x, _ in train_loader:
            x = x.to(device)
            x_flat = flatten_batch(x)
            recon, mu1, logvar1, mu2, logvar2 = model(x_flat)
            recon_loss = recon_loss_fn(recon, x_flat)
            kl1 = HierarchicalVAE.kl_loss(mu1, logvar1)
            kl2 = HierarchicalVAE.kl_loss(mu2, logvar2)
            loss = recon_loss + args.beta1 * kl1 + args.beta2 * kl2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            bs = x.size(0)
            total_loss += loss.item() * bs
            total_recon += recon_loss.item() * bs
            total_kl1 += kl1.item() * bs
            total_kl2 += kl2.item() * bs
            count += bs
        print(f'Epoch {ep}/{args.epochs} - Loss: {total_loss / max(count,1):.6f} '
              f'(Recon={total_recon / max(count,1):.6f}, KL1={total_kl1 / max(count,1):.6f}, '
              f'KL2={total_kl2 / max(count,1):.6f})')

    model.eval()

    def compute_scores(loader):
        scores = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                x_flat = flatten_batch(x)
                recon, _, _, _, _ = model(x_flat)
                err = torch.mean((recon - x_flat).pow(2), dim=1)
                scores.append(err.detach().cpu().numpy())
        return np.concatenate(scores, axis=0)

    train_scores = compute_scores(train_loader)
    test_scores = compute_scores(test_loader)

    threshold = float(np.quantile(train_scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={threshold:.6f}')

    train_slice = (args.train_row_start, args.train_row_end)
    test_slice = (args.test_row_start, args.test_row_start + test_scaled.shape[0])
    y_train_point, y_test_point = load_point_labels(args.file_path, train_slice, test_slice)

    L = args.seq_length
    y_train_win = make_window_labels(y_train_point, L)
    y_test_win = make_window_labels(y_test_point, L)

    Wtr = min(len(train_scores), len(y_train_win))
    Wte = min(len(test_scores), len(y_test_win))
    train_scores = train_scores[:Wtr]
    test_scores = test_scores[:Wte]
    y_train_win = y_train_win[:Wtr]
    y_test_win = y_test_win[:Wte]

    print('\n== Window metrics (Train/Test) ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name='Train')
    evaluate_window_metrics(test_scores, y_test_win, threshold=threshold, name='Test')

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(work_dir / 'hvae_train_window_scores.npy', train_scores)
    np.save(work_dir / 'hvae_test_window_scores.npy', test_scores)

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = y_test_point[:len(point_scores)] if len(y_test_point) >= len(point_scores) else None
    plot_path = work_dir / f'hvae_point_scores_{args.point_agg}.png'
    plot_point_series(point_scores, point_labels,
                      title='HVAE baseline point scores', path=str(plot_path),
                      threshold=threshold)
    print(f'[Plot] 保存点级曲线: {plot_path}')


if __name__ == '__main__':
    main()
