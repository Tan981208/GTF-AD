# -*- coding: utf-8 -*-
"""
LSTM autoencoder for time-series reconstruction-based anomaly detection.
Matches Dataset.prepare_data / get_dataloader pipeline so it can compare with Transformer-AD.
"""
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

from modules.Dataset import prepare_data, get_dataloader


class LSTMAE(nn.Module):
    def __init__(self, input_dim, hidden_dim=128, latent_dim=64,
                 num_layers=2, dropout=0.1, bidirectional=False):
        super().__init__()
        self.bidirectional = bool(bidirectional)
        enc_dirs = 2 if self.bidirectional else 1
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.to_latent = nn.Linear(hidden_dim * enc_dirs, latent_dim)
        dec_dirs = enc_dirs
        self.decoder = nn.LSTM(
            latent_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=self.bidirectional,
        )
        self.to_output = nn.Linear(hidden_dim * dec_dirs, input_dim)

    def forward(self, x):
        x_t = x.transpose(1, 2)
        h, _ = self.encoder(x_t)
        z = self.to_latent(h)
        h_dec, _ = self.decoder(z)
        y = self.to_output(h_dec)
        return y.transpose(1, 2)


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


def evaluate(scores, labels, threshold=None, name='Test'):
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f"{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}")
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f"{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}")
    return roc, ap


def plot_point_series(point_scores, labels_point, title, path, threshold=None):
    xs = np.arange(len(point_scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores, color='#2c3e50')
    if threshold is not None:
        plt.axhline(threshold, color='red', linestyle='--')
    if labels_point is not None and len(labels_point) >= len(xs):
        anom = np.where(labels_point[:len(xs)] > 0)[0]
        if len(anom) > 0:
            plt.scatter(anom, point_scores[anom], color='#e67e22', s=10)
    plt.title(title)
    plt.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'Saved: {path}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--file_path', type=str,
                    default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=7000)
    ap.add_argument('--test_row_start', type=int, default=7000)
    ap.add_argument('--feature_col_start', type=int, default=1)
    ap.add_argument('--feature_col_end', type=int, default=77)
    ap.add_argument('--seq_length', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--hidden_dim', type=int, default=128)
    ap.add_argument('--latent_dim', type=int, default=64)
    ap.add_argument('--num_layers', type=int, default=2)
    ap.add_argument('--dropout', type=float, default=0.1)
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--topk_ratio', type=float, default=0.1)
    ap.add_argument('--quantile', type=float, default=0.99)
    ap.add_argument('--agg', choices=['max', 'mean'], default='mean')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--bidirectional', action='store_true', default=True,
                    help='启用后 LSTM 编码器/解码器使用双向结构')
    ap.add_argument('--dataset', choices=['swat', 'custom'], default='swat',
                    help='swat 模式使用默认 Excel 配置，custom 需要自行指定文件与列范围')
    ap.add_argument('--use_precomputed', action='store_true', default=True,
                    help='若可用则直接加载预计算特征 (GAT/CAE)')
    ap.add_argument('--precomputed_source', choices=['gat', 'cae'], default='gat',
                    help='默认选择的预计算特征类型')
    ap.add_argument('--precomputed_train', type=str, default='work_dirs/gat_features/train_gat.npy')
    ap.add_argument('--precomputed_test', type=str, default='work_dirs/gat_features/test_gat.npy')
    ap.add_argument('--use_fft_features', action='store_true', default=False,
                    help='加载预计算 FFT 特征并与输入拼接')
    ap.add_argument('--fft_train', type=str, default='work_dirs/fft_features/train_fft.npy')
    ap.add_argument('--fft_test', type=str, default='work_dirs/fft_features/test_fft.npy')
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def concat_fft(base, extra, tag):
        if base.shape[0] != extra.shape[0]:
            raise ValueError(f'FFT {tag} length {extra.shape[0]} != base length {base.shape[0]}')
        return np.concatenate([base, extra], axis=1)

    def maybe_attach_fft(train_arr, test_arr):
        if not args.use_fft_features:
            return train_arr, test_arr
        if not (os.path.isfile(args.fft_train) and os.path.isfile(args.fft_test)):
            raise FileNotFoundError('FFT 特征文件缺失，请先运行 precompute_fft_features.py')
        fft_train = np.load(args.fft_train)
        fft_test = np.load(args.fft_test)
        train_new = concat_fft(train_arr, fft_train, 'train')
        test_new = concat_fft(test_arr, fft_test, 'test')
        return train_new, test_new

    if args.use_precomputed:
        gat_tr, gat_te = 'work_dirs/gat_features/train_gat.npy', 'work_dirs/gat_features/test_gat.npy'
        cae_tr, cae_te = 'work_dirs/cae_features/train_cae.npy', 'work_dirs/cae_features/test_cae.npy'
        if (args.precomputed_source == 'cae'
                and args.precomputed_train == gat_tr
                and args.precomputed_test == gat_te):
            args.precomputed_train, args.precomputed_test = cae_tr, cae_te
        if (args.precomputed_source == 'gat'
                and args.precomputed_train == cae_tr
                and args.precomputed_test == cae_te):
            args.precomputed_train, args.precomputed_test = gat_tr, gat_te

    if args.dataset == 'swat' and not args.use_precomputed:
        args.file_path = 'data/swat/SWaT_dataset.xlsx'
        args.feature_col_start = 1
        args.feature_col_end = 77
        args.train_row_start = 4
        args.train_row_end = 7000
        args.test_row_start = 5000

    if args.use_precomputed and os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test):
        train_scaled = np.load(args.precomputed_train)
        test_scaled = np.load(args.precomputed_test)
        print(f"[Data] 使用预计算特征: {train_scaled.shape} / {test_scaled.shape}")
    else:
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

    train_scaled, test_scaled = maybe_attach_fft(train_scaled, test_scaled)
    train_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                  seq_length=args.seq_length, data_type='train')
    test_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                 seq_length=args.seq_length, data_type='test', shuffle=False)

    sample_x = next(iter(train_loader))[0]
    in_dim = sample_x.shape[1]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = LSTMAE(
        in_dim,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        bidirectional=args.bidirectional,
    ).to(device)
    optimizer = optim.AdamW(net.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for ep in range(1, args.epochs + 1):
        net.train()
        total, count = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            x_hat = net(x)
            loss = loss_fn(x_hat, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        print(f"Epoch {ep}/{args.epochs} - Recon MSE: {total / max(count, 1):.6f}")
        os.makedirs('work_dirs', exist_ok=True)
        torch.save(net.state_dict(), 'work_dirs/lstm_ae.pth')

    def collect_scores(loader):
        net.eval()
        all_scores = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                x_hat = net(x)
                err = (x - x_hat).pow(2)
                vals = err.flatten(start_dim=1)
                k = max(1, int(vals.size(1) * float(args.topk_ratio)))
                topk_vals, _ = torch.topk(vals, k=k, dim=1)
                s = topk_vals.mean(dim=1)
                all_scores.append(s.detach().cpu().numpy())
        return np.concatenate(all_scores, axis=0)

    train_scores = collect_scores(train_loader)
    test_scores = collect_scores(test_loader)

    thr = float(np.quantile(train_scores, args.quantile))
    print(f"[Threshold] q={args.quantile} -> thr={thr:.6f}")
    np.save('work_dirs/lstm_train_window_scores.npy', train_scores)
    np.save('work_dirs/lstm_test_window_scores.npy', test_scores)

    y_train_point, y_test_point = load_point_labels(
        args.file_path,
        train_slice=(args.train_row_start, args.train_row_end),
        test_slice=(args.test_row_start, None),
    )
    y_train_win = make_window_labels(y_train_point, args.seq_length)
    y_test_win = make_window_labels(y_test_point, args.seq_length)

    Wtr = min(len(train_scores), len(y_train_win))
    Wte = min(len(test_scores), len(y_test_win))
    train_scores = train_scores[:Wtr]
    y_train_win = y_train_win[:Wtr]
    test_scores = test_scores[:Wte]
    y_test_win = y_test_win[:Wte]

    print('\n== Window-level metrics (Train/Test) ==')
    evaluate(train_scores, y_train_win, threshold=None, name='Train')
    evaluate(test_scores, y_test_win, threshold=thr, name='Test')

    pts_train = window_to_point_scores(train_scores, args.seq_length, agg=args.agg)
    pts_test = window_to_point_scores(test_scores, args.seq_length, agg=args.agg)
    plot_point_series(
        pts_train,
        y_train_point,
        'LSTM-AE point-wise score (Train)',
        'work_dirs/lstm_train_point_scores.png',
        threshold=None,
    )
    plot_point_series(
        pts_test,
        y_test_point,
        'LSTM-AE point-wise score (Test)',
        'work_dirs/lstm_point_scores.png',
        threshold=thr,
    )
    combined_scores = np.concatenate([pts_train, pts_test], axis=0)
    combined_labels = np.concatenate([
        y_train_point[:len(pts_train)],
        y_test_point[:len(pts_test)],
    ], axis=0)
    plot_point_series(
        combined_scores,
        combined_labels,
        'LSTM-AE point-wise score (Train+Test)',
        'work_dirs/lstm_combined_point_scores.png',
        threshold=thr,
    )


if __name__ == '__main__':
    main()
