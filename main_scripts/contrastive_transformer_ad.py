# -*- coding: utf-8 -*-
"""
对比学习异常检测：从 Excel 数据构造滑动窗口，使用监督式对比损失
在正常/异常窗口之间拉开距离，再用正常簇中心做距离检测。
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

from modules.Dataset import prepare_data


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_point_labels(file_path, train_slice, test_slice):
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    y_train = y_all[s1:e1]
    y_test = y_all[s2:e2]
    return y_train, y_test


def make_window_labels(point_labels, L):
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int64)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i+L]) > 0 else 0
    return y


def window_to_point_scores(window_scores: np.ndarray, L: int) -> np.ndarray:
    W = len(window_scores)
    T = W + L - 1
    pts = np.full(T, -np.inf, dtype=np.float32)
    for i, s in enumerate(window_scores):
        pts[i:i+L] = np.maximum(pts[i:i+L], s)
    pts[pts == -np.inf] = 0.0
    return pts


def plot_point_series(point_scores: np.ndarray, labels_point: np.ndarray, path: Path, threshold: float):
    T = min(len(point_scores), len(labels_point))
    x = np.arange(T)
    pts = point_scores[:T]
    labels = labels_point[:T]
    plt.figure(figsize=(14, 4))
    plt.plot(x, pts, linewidth=0.8, color='#4e79a7', label='Score')
    anom = np.where(labels == 1)[0]
    if len(anom) > 0:
        plt.scatter(x[anom], pts[anom], s=8, c='#e15759', alpha=0.65, label='Label=1')
    plt.axhline(threshold, color='#f28e2c', linestyle='--', linewidth=1.0, label='Threshold')
    plt.xlabel('Time index')
    plt.ylabel('Point score')
    plt.title('Contrastive AD point-wise scores (Test)')
    plt.legend(loc='upper right')
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'[Plot] saved {path}')


class WindowDataset(Dataset):
    def __init__(self, data: np.ndarray, point_labels: np.ndarray, seq_length: int):
        self.data = data
        self.seq_length = seq_length
        self.window_labels = make_window_labels(point_labels, seq_length)

    def __len__(self):
        return max(len(self.data) - self.seq_length + 1, 0)

    def __getitem__(self, idx):
        window = self.data[idx:idx+self.seq_length]
        window = torch.tensor(window, dtype=torch.float32).transpose(0, 1)  # [C,L]
        label = torch.tensor(self.window_labels[idx], dtype=torch.long)
        return window, label


class ContrastiveEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 128, proj_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, proj_dim)
        )

    def forward(self, x):
        feats = self.net(x)
        pooled = self.pool(feats).squeeze(-1)
        emb = self.proj(pooled)
        return emb


def supervised_contrastive_loss(embeddings: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2):
    embeddings = F.normalize(embeddings, dim=1)
    sim = torch.matmul(embeddings, embeddings.t()) / temperature
    N = embeddings.size(0)
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
    logits_mask = torch.ones_like(mask) - torch.eye(N, device=mask.device)
    sim = sim - 1e9 * (1.0 - logits_mask)
    exp_sim = torch.exp(sim)
    log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True))
    positives = mask * logits_mask
    denom = positives.sum(dim=1)
    denom = torch.clamp(denom, min=1.0)
    loss = -(positives * log_prob).sum(dim=1) / denom
    finite_mask = torch.isfinite(loss)
    if finite_mask.any():
        return loss[finite_mask].mean()
    return torch.tensor(0.0, device=embeddings.device, requires_grad=True)


def evaluate_window(scores: np.ndarray, labels: np.ndarray, threshold: float, name: str):
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
    if np.isfinite(threshold):
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc, ap


def extract_embeddings(model: nn.Module, loader: DataLoader, device: str):
    outputs = []
    labels = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            emb = model(x)
            outputs.append(emb.detach().cpu().numpy())
            labels.append(y.numpy())
    if outputs:
        return np.concatenate(outputs, axis=0), np.concatenate(labels, axis=0)
    return np.zeros((0, model.proj[-1].out_features), dtype=np.float32), np.array([], dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description='对比学习 Transformer-AD')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--proj_dim', type=int, default=64)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='work_dirs/contrastive_ad')
    args = parser.parse_args()

    set_seed(args.seed)

    device = args.device
    if device == 'auto':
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
    print(f'[Data] train={train_scaled.shape}, test={test_scaled.shape}')

    y_train_point, y_test_point = load_point_labels(
        args.file_path,
        (args.train_row_start, args.train_row_end),
        (args.test_row_start, None)
    )
    train_dataset = WindowDataset(train_scaled, y_train_point, seq_length=args.seq_length)
    test_dataset = WindowDataset(test_scaled, y_test_point, seq_length=args.seq_length)
    if len(train_dataset) == 0 or len(test_dataset) == 0:
        raise RuntimeError('窗口数量为 0，请检查 seq_length 与数据长度')

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    in_channels = train_scaled.shape[1]
    model = ContrastiveEncoder(in_channels=in_channels, hidden=128, proj_dim=args.proj_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        count = 0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            emb = model(x)
            loss = supervised_contrastive_loss(emb, y, temperature=args.temperature)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            count += x.size(0)
        print(f'Epoch {ep}/{args.epochs} - Loss: {total_loss / max(count, 1):.6f}')

    train_emb, train_labels = extract_embeddings(model, train_loader, device)
    test_emb, test_labels = extract_embeddings(model, test_loader, device)
    if train_emb.size == 0 or test_emb.size == 0:
        raise RuntimeError('未能提取到任何嵌入，检查数据或 seq_length')

    normal_mask = train_labels == 0
    if normal_mask.sum() == 0:
        print('[Warn] 训练集中无正常窗口，使用全部窗口估计中心')
        normal_mask = np.ones_like(train_labels, dtype=bool)
    normal_emb = train_emb[normal_mask]
    centroid = normal_emb.mean(axis=0, keepdims=True)
    train_scores = np.sum((train_emb - centroid) ** 2, axis=1)
    test_scores = np.sum((test_emb - centroid) ** 2, axis=1)

    thr = float(np.quantile(train_scores[normal_mask], 0.99))
    train_win_labels = train_dataset.window_labels[:len(train_scores)]
    test_win_labels = test_dataset.window_labels[:len(test_scores)]

    evaluate_window(train_scores, train_win_labels, thr, 'Train')
    evaluate_window(test_scores, test_win_labels, thr, 'Test')

    point_scores = window_to_point_scores(test_scores, args.seq_length)
    plot_point_series(point_scores, y_test_point, Path(args.out_dir) / 'contrastive_point_scores.png', thr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'train_embeddings.npy', train_emb)
    np.save(out_dir / 'test_embeddings.npy', test_emb)
    np.save(out_dir / 'train_scores.npy', train_scores)
    np.save(out_dir / 'test_scores.npy', test_scores)
    np.save(out_dir / 'point_scores_test.npy', point_scores)
    summary = {
        'threshold': thr,
        'train_windows': len(train_scores),
        'test_windows': len(test_scores),
        'seq_length': args.seq_length,
        'proj_dim': args.proj_dim,
    }
    with (out_dir / 'summary.json').open('w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved outputs to {out_dir}')


if __name__ == '__main__':
    main()
