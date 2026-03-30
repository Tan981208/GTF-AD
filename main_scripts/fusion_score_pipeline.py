# -*- coding: utf-8 -*-
"""
Score-level fusion for Transformer-HVAE + Frequency-domain MACE.
Reads window-level scores from both pipelines, fuses them, evaluates metrics,
and saves fused scores/plots.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score  # noqa: E402

from modules.HVAE import load_point_labels, make_window_labels, window_to_point_scores  # noqa: E402


def evaluate_window(scores, labels, threshold=None, name='Test'):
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


def plot_point_scores(point_scores, labels_point, threshold, path):
    T = min(len(point_scores), len(labels_point))
    xs = np.arange(T)
    ys = point_scores[:T]
    labs = labels_point[:T]
    plt.figure(figsize=(14, 4), dpi=150)
    plt.plot(xs, ys, linewidth=0.8, color='#1f77b4', label='score')
    idx = np.where(labs == 1)[0]
    if idx.size > 0:
        plt.scatter(idx, ys[idx], s=8, c='#d62728', alpha=0.6, label='label=1')
    if np.isfinite(threshold):
        plt.axhline(threshold, color='#ff7f0e', linestyle='--', linewidth=1.0, label=f'thr={threshold:.4f}')
    plt.title('Score-level fusion point scores')
    plt.xlabel('Time index')
    plt.ylabel('Score')
    plt.legend(loc='upper right')
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def zscore_by_train(train_scores, test_scores, eps=1e-8):
    mean = float(np.mean(train_scores))
    std = float(np.std(train_scores))
    if std < eps:
        std = 1.0
    return (train_scores - mean) / std, (test_scores - mean) / std, mean, std


def mahalanobis_2d(train_t, train_f, test_t, test_f, eps=1e-6):
    train_vec = np.stack([train_t, train_f], axis=1)
    test_vec = np.stack([test_t, test_f], axis=1)
    cov = np.cov(train_vec, rowvar=False)
    if cov.shape != (2, 2):
        cov = np.eye(2, dtype=np.float64)
    cov = cov + np.eye(2, dtype=np.float64) * eps
    inv_cov = np.linalg.pinv(cov)
    train_maha = np.einsum('bi,ij,bj->b', train_vec, inv_cov, train_vec)
    test_maha = np.einsum('bi,ij,bj->b', test_vec, inv_cov, test_vec)
    return train_maha, test_maha, cov


def dual_path_fuse(train_t, train_f, test_t, test_f, alpha, penalty):
    train_comp = np.maximum(train_t, train_f) + penalty * np.abs(train_t - train_f)
    test_comp = np.maximum(test_t, test_f) + penalty * np.abs(test_t - test_f)
    train_maha, test_maha, cov = mahalanobis_2d(train_t, train_f, test_t, test_f)
    fused_train = alpha * train_comp + (1.0 - alpha) * train_maha
    fused_test = alpha * test_comp + (1.0 - alpha) * test_maha
    return fused_train, fused_test, cov


def main():
    parser = argparse.ArgumentParser(description='Score-level fusion (Transformer HVAE + freq MACE)')
    parser.add_argument('--tf_train_scores', type=str, required=True)
    parser.add_argument('--tf_test_scores', type=str, required=True)
    parser.add_argument('--freq_train_scores', type=str, required=True)
    parser.add_argument('--freq_test_scores', type=str, required=True)
    parser.add_argument('--alpha', type=float, default=0.5,
                        help='paper fusion weight alpha: alpha*comp + (1-alpha)*maha')
    parser.add_argument('--penalty', type=float, default=0.2,
                        help='disagreement penalty gamma in max-enhanced fusion')
    parser.add_argument('--legacy_linear_weight', type=float, default=None,
                        help='optional legacy fusion weight; if set, use (1-w)*time + w*freq')
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--out_dir', type=str, default='work_dirs/fusion_score')
    args = parser.parse_args()

    if not Path(args.file_path).is_file():
        raise FileNotFoundError(
            f'Dataset file not found: {args.file_path}. '
            'Please download the dataset from its official source and pass the local path via --file_path.'
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tf_tr = np.load(args.tf_train_scores)
    tf_te = np.load(args.tf_test_scores)
    freq_tr = np.load(args.freq_train_scores)
    freq_te = np.load(args.freq_test_scores)

    Wtr = min(len(tf_tr), len(freq_tr))
    Wte = min(len(tf_te), len(freq_te))
    tf_tr = tf_tr[:Wtr]
    freq_tr = freq_tr[:Wtr]
    tf_te = tf_te[:Wte]
    freq_te = freq_te[:Wte]

    tf_tr_z, tf_te_z, tf_mean, tf_std = zscore_by_train(tf_tr, tf_te)
    freq_tr_z, freq_te_z, freq_mean, freq_std = zscore_by_train(freq_tr, freq_te)
    if args.legacy_linear_weight is not None:
        w = float(np.clip(args.legacy_linear_weight, 0.0, 1.0))
        fused_train = (1 - w) * tf_tr_z + w * freq_tr_z
        fused_test = (1 - w) * tf_te_z + w * freq_te_z
        fusion_mode = 'legacy_linear'
        cov = None
    else:
        alpha = float(np.clip(args.alpha, 0.0, 1.0))
        penalty = max(float(args.penalty), 0.0)
        fused_train, fused_test, cov = dual_path_fuse(
            tf_tr_z, freq_tr_z, tf_te_z, freq_te_z, alpha=alpha, penalty=penalty
        )
        fusion_mode = 'paper_dual_path'
    thr = float(np.quantile(fused_train, args.quantile))

    labels_train, labels_test = load_point_labels(
        args.file_path,
        (args.train_row_start, args.train_row_end),
        (args.test_row_start, None),
    )
    y_train_win = make_window_labels(labels_train, args.seq_length)[:len(fused_train)]
    y_test_win = make_window_labels(labels_test, args.seq_length)[:len(fused_test)]

    print('\n== Fused window metrics ==')
    evaluate_window(fused_train, y_train_win, name='Train')
    evaluate_window(fused_test, y_test_win, threshold=thr, name='Test')

    fused_point = window_to_point_scores(fused_test, args.seq_length)
    labels_point = labels_test[:len(fused_point)]
    plot_point_scores(fused_point, labels_point, thr, out_dir / 'fusion_score_point_scores.png')

    np.save(out_dir / 'fused_train_window_scores.npy', fused_train)
    np.save(out_dir / 'fused_test_window_scores.npy', fused_test)
    np.save(out_dir / 'fused_point_scores.npy', fused_point)

    meta = {
        "file_path": args.file_path,
        "fusion_mode": fusion_mode,
        "alpha": None if args.legacy_linear_weight is not None else alpha,
        "penalty": None if args.legacy_linear_weight is not None else penalty,
        "legacy_linear_weight": args.legacy_linear_weight,
        "quantile": args.quantile,
        "threshold": thr,
        "tf_train_scores": args.tf_train_scores,
        "freq_train_scores": args.freq_train_scores,
        "tf_mean": tf_mean,
        "tf_std": tf_std,
        "freq_mean": freq_mean,
        "freq_std": freq_std,
        "covariance": None if cov is None else cov.tolist(),
    }
    (out_dir / 'fusion_score_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[OK] Fused scores saved to {out_dir}')


if __name__ == '__main__':
    main()
