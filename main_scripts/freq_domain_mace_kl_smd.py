"""
Frequency-domain MACE + KL detector adapted for SMD text files.
Loads train/test matrices from txt, uses provided labels for window and point evaluation,
reusing the architecture from freq_domain_mace_kl.py.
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

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from modules.HVAE import window_to_point_scores, make_window_labels
from freq_domain_mace_kl import (
    set_seed,
    WindowDataset,
    compute_frequency_mask,
    ContextMACE,
    build_reference,
    time_loss,
    freq_kl,
    aggregate_channels,
    save_score_plot,
)


def load_matrix(path: str) -> np.ndarray:
    if not os.path.isfile(path):
        raise FileNotFoundError(f'数据文件不存在: {path}')
    try:
        arr = np.loadtxt(path, delimiter=',', dtype=np.float32)
    except Exception:
        arr = np.loadtxt(path, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    return arr


def load_labels(path: str, length: int) -> np.ndarray:
    if not path or not os.path.isfile(path):
        return np.zeros(length, dtype=np.int32)
    try:
        labels = np.loadtxt(path, delimiter=',', dtype=np.int32)
    except Exception:
        labels = np.loadtxt(path, dtype=np.int32)
    labels = np.asarray(labels, dtype=np.int32).reshape(-1)
    if len(labels) < length:
        pad = np.zeros(length - len(labels), dtype=np.int32)
        labels = np.concatenate([labels, pad], axis=0)
    return labels[:length]


def parse_args():
    parser = argparse.ArgumentParser(description='Context-aware FFT + KL anomaly detector (SMD)')
    parser.add_argument('--train_path', type=str,
                        default='data/smd/train/machine-1-1.txt')
    parser.add_argument('--test_path', type=str,
                        default='data/smd/test/machine-1-1.txt')
    parser.add_argument('--label_path', type=str,
                        default='data/smd/test_label/machine-1-1.txt')
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--dualistic', action='store_true',
                        help='使用 dualistic 卷积放大')
    parser.add_argument('--freq_topk', type=int, default=30)
    parser.add_argument('--freq_energy_ratio', type=float, default=0.2)
    parser.add_argument('--freq_sample_windows', type=int, default=200)
    parser.add_argument('--freq_weight', type=float, default=0.5)
    parser.add_argument('--channel_agg', choices=['mean', 'max', 'topk'], default='topk')
    parser.add_argument('--channel_topk_ratio', type=float, default=0.2)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--work_dir', type=str, default='work_dirs/freq_mace_kl_smd')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device

    train_raw = load_matrix(args.train_path)
    test_raw = load_matrix(args.test_path)
    labels_test = load_labels(args.label_path, test_raw.shape[0])

    train_dataset = WindowDataset(train_raw, args.seq_length)
    test_dataset = WindowDataset(test_raw, args.seq_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

    mask, freq_idx = compute_frequency_mask(
        train_raw,
        args.seq_length,
        args.freq_topk,
        args.freq_sample_windows,
        args.freq_energy_ratio,
    )

    model = ContextMACE(train_raw.shape[1], args.seq_length, mask, freq_idx, args.dualistic).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            batch = batch.to(device)
            amplified, _ = model(batch)
            t_loss = time_loss(batch, amplified).mean()
            optimizer.zero_grad()
            t_loss.backward()
            optimizer.step()
            total += t_loss.item() * batch.size(0)
            count += batch.size(0)
        print(f'Epoch {ep}/{args.epochs} - time_loss={total / max(1, count):.6f}')

    model.eval()
    ref_prob = build_reference(model, train_loader, device)

    def compute_scores(loader: DataLoader):
        scores = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(device)
                amplified, prob = model(batch)
                t_err = time_loss(batch, amplified)
                t_score = aggregate_channels(t_err, args.channel_agg, args.channel_topk_ratio)
                f_score = freq_kl(prob, ref_prob.to(device))
                score = (1 - args.freq_weight) * t_score + args.freq_weight * f_score
                scores.append(score.cpu().numpy())
        return np.concatenate(scores, axis=0)

    train_scores = compute_scores(train_loader)
    test_scores = compute_scores(test_loader)
    thr = float(np.quantile(train_scores, args.quantile))

    y_test_win = make_window_labels(labels_test, args.seq_length)
    Wte = min(len(test_scores), len(y_test_win))
    test_scores = test_scores[:Wte]
    y_test_win = y_test_win[:Wte]

    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    np.save(Path(args.work_dir) / 'train_window_scores.npy', train_scores)
    np.save(Path(args.work_dir) / 'test_window_scores.npy', test_scores)

    save_score_plot(test_scores, Path(args.work_dir) / 'score_plot.png', test_labels=y_test_win)

    point_scores = window_to_point_scores(test_scores, args.seq_length, agg='mean')
    point_labels = labels_test[:len(point_scores)]
    np.save(Path(args.work_dir) / 'freq_point_scores.npy', point_scores)
    np.save(Path(args.work_dir) / 'freq_point_labels.npy', point_labels)

    meta = {
        "train_path": args.train_path,
        "test_path": args.test_path,
        "label_path": args.label_path,
        "freq_topk": args.freq_topk,
        "freq_energy_ratio": args.freq_energy_ratio,
        "freq_weight": args.freq_weight,
        "dualistic": args.dualistic,
        "channel_agg": args.channel_agg,
        "channel_topk_ratio": args.channel_topk_ratio,
        "quantile": args.quantile,
        "threshold": thr,
    }
    with open(Path(args.work_dir) / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved scores to {args.work_dir}, threshold={thr:.6f}')


if __name__ == '__main__':
    main()
