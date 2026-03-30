# -*- coding: utf-8 -*-
"""
Use reconstruction loss from graph_cae_gnn outputs for anomaly detection.
Assumes graph_cae_gnn produced train_recon.npy/test_recon.npy and
that original inputs are available.
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from modules.HVAE import load_point_labels, make_window_labels, window_to_point_scores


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


def evaluate(scores, labels, threshold=None, name='Test'):
    try:
        roc_auc = roc_auc_score(labels, scores)
    except Exception:
        roc_auc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} ROC-AUC={roc_auc:.6f}, PR-AUC={ap:.6f}')
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc_auc, ap


def main():
    parser = argparse.ArgumentParser(description='Graph CAE reconstruction anomaly scoring')
    parser.add_argument('--graph_cae_dir', type=str, default='swat_a6/work_dirs/a6/graph_cae')
    parser.add_argument('--orig_train', type=str, default='swat_a6/work_dirs/a6/gat/train_gat.npy')
    parser.add_argument('--orig_test', type=str, default='swat_a6/work_dirs/a6/gat/test_gat.npy')
    parser.add_argument('--file_path', type=str,
                        default='data/swat_a6/Dec2019_processed.xlsx')
    parser.add_argument('--train_row_start', type=int, default=0)
    parser.add_argument('--train_row_end', type=int, default=1400)
    parser.add_argument('--test_row_start', type=int, default=1400)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--point_agg', choices=['max', 'mean'], default='max')
    args = parser.parse_args()

    dir_path = Path(args.graph_cae_dir)
    train_recon = np.load(dir_path / 'train_recon.npy')
    test_recon = np.load(dir_path / 'test_recon.npy')
    orig_train = np.load(args.orig_train).reshape(train_recon.shape)
    orig_test = np.load(args.orig_test).reshape(test_recon.shape)

    train_err = ((train_recon - orig_train) ** 2).mean(axis=(1, 2, 3))
    test_err = ((test_recon - orig_test) ** 2).mean(axis=(1, 2, 3))

    thr = float(np.quantile(train_err, args.quantile))
    y_train, y_test = load_point_labels(
        args.file_path,
        train_slice=(args.train_row_start, args.train_row_end),
        test_slice=(args.test_row_start, None)
    )
    L = args.seq_length
    y_train_win = make_window_labels(y_train, L)
    y_test_win = make_window_labels(y_test, L)
    Wtr = min(len(train_err), len(y_train_win))
    Wte = min(len(test_err), len(y_test_win))
    train_scores = train_err[:Wtr]
    test_scores = test_err[:Wte]
    y_train_win = y_train_win[:Wtr]
    y_test_win = y_test_win[:Wte]

    print('\n== Graph-CAE reconstruction metrics ==')
    evaluate(train_scores, y_train_win, threshold=None, name='Train')
    evaluate(test_scores, y_test_win, threshold=thr, name='Test')

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = y_test[:len(point_scores)] if len(y_test) >= len(point_scores) else None
    out_dir = dir_path / 'anomaly_scores'
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'window_scores.npy', test_scores)
    np.save(out_dir / 'point_scores.npy', point_scores)

    plt.figure(figsize=(12, 4), dpi=150)
    xs = np.arange(len(point_scores))
    plt.plot(xs, point_scores, color='#4e79a7', label='Graph-CAE score')
    if thr is not None:
        plt.axhline(thr, color='#d36027', linestyle='--', label=f'thr={thr:.4f}')
    if point_labels is not None and len(point_labels) == len(point_scores):
        anomaly_idx = np.where(point_labels > 0)[0]
        if len(anomaly_idx) > 0:
            plt.scatter(anomaly_idx, point_scores[anomaly_idx], color='#e15759', s=6, label='Label=1')
    plt.title('Graph CAE reconstruction point scores')
    plt.xlabel('Time index')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plot_path = out_dir / 'graph_cae_point_scores.png'
    plt.savefig(plot_path, dpi=160)
    plt.close()
    print(f'[OK] Saved scores + plot to {out_dir}')


if __name__ == '__main__':
    main()
