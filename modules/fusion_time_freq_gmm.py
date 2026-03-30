# -*- coding: utf-8 -*-
"""
Fuse time-domain and frequency-domain window scores via normalization + GMM.
Usage example:
python fusion_time_freq_gmm.py \
  --time_train_scores work_dirs/transformer_hvae/transformer_hvae_train_scores.npy \
  --time_test_scores work_dirs/transformer_hvae/transformer_hvae_test_scores.npy \
  --freq_train_scores work_dirs/freq_mace_kl/freq_mace_train_window_scores.npy \
  --freq_test_scores work_dirs/freq_mace_kl/freq_mace_test_window_scores.npy \
  --file_path "data/swat/SWaT_dataset.xlsx"
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from modules.HVAE import load_point_labels, make_window_labels, window_to_point_scores


def align_scores(a: np.ndarray, b: np.ndarray):
    n = min(len(a), len(b))
    return a[:n], b[:n]


def normalize_scores(arr: np.ndarray, method: str):
    if method == 'zscore':
        mu = float(np.mean(arr))
        sigma = float(np.std(arr) + 1e-6)
        normed = (arr - mu) / sigma
        stats = {'mu': mu, 'sigma': sigma}
    elif method == 'minmax':
        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        denom = max(vmax - vmin, 1e-6)
        normed = (arr - vmin) / denom
        stats = {'min': vmin, 'max': vmax}
    else:
        raise ValueError(f'Unknown norm method: {method}')
    return normed, stats


def evaluate_window(scores, labels, thr=None, name='Test'):
    labels = labels[:len(scores)]
    scores = scores[:len(labels)]
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'[{name}] ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
    if thr is not None:
        preds = (scores >= thr).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'[{name}] @thr={thr:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')


def plot_scores(scores, labels_point, path, title, thr=None):
    T = min(len(scores), len(labels_point))
    xs = np.arange(T)
    ys = scores[:T]
    labs = labels_point[:T]
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, ys, linewidth=0.8, color='#1f77b4', label='score')
    if np.any(labs == 1):
        idx = np.where(labs == 1)[0]
        plt.scatter(idx, ys[idx], s=8, c='#d62728', alpha=0.6, label='label=1')
    if thr is not None and np.isfinite(thr):
        plt.axhline(thr, color='#ff7f0e', linestyle='--', linewidth=1.0, label=f'thr={thr:.4f}')
    plt.xlabel('Index')
    plt.ylabel('Fused score')
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description='Fuse time/frequency window scores via GMM')
    base = Path(__file__).resolve().parent
    parser.add_argument('--time_train_scores', type=str,
                        default=str(base / 'work_dirs/transformer_hvae/transformer_hvae_train_scores.npy'))
    parser.add_argument('--time_test_scores', type=str,
                        default=str(base / 'work_dirs/transformer_hvae/transformer_hvae_test_scores.npy'))
    parser.add_argument('--freq_train_scores', type=str,
                        default=str(base / 'work_dirs/freq_mace_kl/train_window_scores.npy'))
    parser.add_argument('--freq_test_scores', type=str,
                        default=str(base / 'work_dirs/freq_mace_kl/test_window_scores.npy'))
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--norm', choices=['zscore', 'minmax'], default='zscore')
    parser.add_argument('--fuse_mode', choices=['gmm', 'max', 'mean'], default='mean',
                        help='gmm=GaussianMixture(-log p), max=take max of normalized scores, mean=take average')
    parser.add_argument('--gmm_components', type=int, default=2)
    parser.add_argument('--gmm_covariance', choices=['full', 'diag', 'spherical', 'tied'], default='full')
    parser.add_argument('--gmm_weight_time', type=float, default=0.5, help='only used when fuse_mode=gmm')
    parser.add_argument('--quantile', type=float, default=0.90, help='lenient threshold quantile')
    parser.add_argument('--device', choices=['cpu', 'cuda', 'auto'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='work_dirs/fusion_time_freq_gmm')
    return parser.parse_args()


def main():
    args = parse_args()
    np.random.seed(args.seed)

    time_train = np.load(args.time_train_scores)
    time_test = np.load(args.time_test_scores)
    freq_train = np.load(args.freq_train_scores)
    freq_test = np.load(args.freq_test_scores)

    time_train, freq_train = align_scores(time_train, freq_train)
    time_test, freq_test = align_scores(time_test, freq_test)

    time_train_norm, time_stats = normalize_scores(time_train, args.norm)
    time_test_norm, _ = normalize_scores(time_test, args.norm)
    freq_train_norm, freq_stats = normalize_scores(freq_train, args.norm)
    freq_test_norm, _ = normalize_scores(freq_test, args.norm)

    train_data = np.stack([time_train_norm, freq_train_norm], axis=1)
    test_data = np.stack([time_test_norm, freq_test_norm], axis=1)

    if args.fuse_mode == 'gmm':
        wt = float(np.clip(args.gmm_weight_time, 0.0, 1.0))
        wf = 1.0 - wt
        train_vec = np.stack([wt * train_data[:, 0], wf * train_data[:, 1]], axis=1)
        test_vec = np.stack([wt * test_data[:, 0], wf * test_data[:, 1]], axis=1)
        gmm = GaussianMixture(n_components=args.gmm_components,
                              covariance_type=args.gmm_covariance,
                              random_state=args.seed)
        gmm.fit(train_vec)
        train_scores = -gmm.score_samples(train_vec)
        test_scores = -gmm.score_samples(test_vec)
        # 保留显著单域异常：与每域取最大
        train_scores = np.maximum(train_scores, np.maximum(train_data[:, 0], train_data[:, 1]))
        test_scores = np.maximum(test_scores, np.maximum(test_data[:, 0], test_data[:, 1]))
    elif args.fuse_mode == 'mean':
        train_scores = 0.5 * (train_data[:, 0] + train_data[:, 1])
        test_scores = 0.5 * (test_data[:, 0] + test_data[:, 1])
    else:  # 'max'
        train_scores = np.maximum(train_data[:, 0], train_data[:, 1])
        test_scores = np.maximum(test_data[:, 0], test_data[:, 1])

    labels_train, labels_test = load_point_labels(
        args.file_path,
        train_slice=(args.train_row_start, args.train_row_end),
        test_slice=(args.test_row_start, None)
    )
    L = args.seq_length
    win_train = make_window_labels(labels_train, L)[:len(train_scores)]
    win_test = make_window_labels(labels_test, L)[:len(test_scores)]

    thr = float(np.quantile(train_scores, args.quantile))
    evaluate_window(train_scores, win_train, name='Train')
    evaluate_window(test_scores, win_test, thr=thr, name='Test')

    point_scores = window_to_point_scores(test_scores, L)
    point_labels = labels_test[:len(point_scores)]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_scores(test_scores, win_test, out_dir / 'fused_test_window.png',
                'Fused window scores', thr)
    plot_scores(point_scores, point_labels, out_dir / 'fused_test_point.png',
                'Fused point scores', thr)
    np.save(out_dir / 'train_fused_scores.npy', train_scores)
    np.save(out_dir / 'test_fused_scores.npy', test_scores)
    np.save(out_dir / 'test_point_scores.npy', point_scores)

    meta = {
        "time_train_scores": args.time_train_scores,
        "time_test_scores": args.time_test_scores,
        "freq_train_scores": args.freq_train_scores,
        "freq_test_scores": args.freq_test_scores,
        "norm": args.norm,
        "time_norm_stats": time_stats,
        "freq_norm_stats": freq_stats,
        "gmm_components": args.gmm_components,
        "gmm_covariance": args.gmm_covariance,
        "fuse_mode": args.fuse_mode,
        "gmm_weight_time": args.gmm_weight_time,
        "quantile": args.quantile,
        "threshold": thr,
        "window_auc_test": None,
        "point_plot": str(out_dir / 'fused_test_point.png'),
    }
    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] fused scores saved to {out_dir}, threshold={thr:.6f}')


if __name__ == '__main__':
    main()
