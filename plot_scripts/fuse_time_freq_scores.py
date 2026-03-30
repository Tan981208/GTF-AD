import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from modules.HVAE import window_to_point_scores


def load_scores(path: Path) -> np.ndarray:
    arr = np.load(path)
    return np.asarray(arr, dtype=float).reshape(-1)


def load_labels(path: Path) -> np.ndarray:
    arr = np.load(path)
    return np.asarray(arr).reshape(-1)


def make_normal_mask(labels: np.ndarray | None, normal_value: int) -> np.ndarray | None:
    if labels is None or labels.size == 0:
        return None
    mask = labels == normal_value
    return mask if mask.any() else None


def standardize(scores: np.ndarray, mask: np.ndarray | None):
    eps = 1e-8
    subset = scores[mask] if mask is not None else scores
    mean = float(np.mean(subset))
    std = float(np.std(subset) + eps)
    normalized = (scores - mean) / std
    return normalized, mean, std


def subset(arr: np.ndarray, mask: np.ndarray | None):
    return arr[mask] if mask is not None else arr


def compute_stats(time_norm: np.ndarray,
                  freq_norm: np.ndarray,
                  mask: np.ndarray | None):
    eps = 1e-8
    time_subset = subset(time_norm, mask)
    freq_subset = subset(freq_norm, mask)
    sigma_time = float(np.std(time_subset) + eps)
    sigma_freq = float(np.std(freq_subset) + eps)
    if time_subset.size < 2 or freq_subset.size < 2:
        rho = 0.0
    else:
        rho = float(np.corrcoef(time_subset, freq_subset)[0, 1])
        rho = float(np.clip(rho, -0.999, 0.999))
    return sigma_time, sigma_freq, rho


def composite_fusion(time_norm: np.ndarray,
                     freq_norm: np.ndarray,
                     alpha: float) -> np.ndarray:
    return np.maximum(time_norm, freq_norm) + alpha * np.abs(time_norm - freq_norm)


def mahalanobis_fusion(time_norm: np.ndarray,
                       freq_norm: np.ndarray,
                       sigma_time: float,
                       sigma_freq: float,
                       rho: float) -> np.ndarray:
    eps = 1e-8
    denom = max(1.0 - rho ** 2, eps)
    denom_time = max(sigma_time ** 2, eps)
    denom_freq = max(sigma_freq ** 2, eps)
    cross = max(sigma_time * sigma_freq, eps)
    term_time = (time_norm ** 2) / denom_time
    term_freq = (freq_norm ** 2) / denom_freq
    term_cross = 2 * rho * time_norm * freq_norm / cross
    return (term_time - term_cross + term_freq) / denom


def quantile_threshold(scores: np.ndarray,
                       mask: np.ndarray | None,
                       quantile: float) -> float:
    subset_scores = subset(scores, mask)
    if subset_scores.size == 0:
        subset_scores = scores
    return float(np.quantile(subset_scores, quantile))


def plot_series(values: np.ndarray,
                labels: np.ndarray | None,
                out_path: Path,
                title: str,
                threshold: float | None = None,
                threshold_label: str = 'tau'):
    xs = np.arange(len(values))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, values, color='#2c3e50', label='score')
    if labels is not None and len(labels) == len(values):
        labels_bool = np.asarray(labels) > 0
        if labels_bool.any():
            padded = np.pad(labels_bool.astype(int), (1, 1), constant_values=0)
            edges = np.diff(padded)
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            for idx, (s, e) in enumerate(zip(starts, ends)):
                plt.axvspan(s, e, color='#e74c3c', alpha=0.18,
                            label='label=1' if idx == 0 else None)
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Normalized score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Fuse time/frequency anomaly scores')
    parser.add_argument('--time_scores', type=str,
                        default='work_dirs/transformer_hvae/transformer_hvae_point_scores.npy',
                        help='Path to Transformer-HVAE point-level scores (npy)')
    parser.add_argument('--freq_scores', type=str,
                        default='work_dirs/freq_mace_kl/test_window_scores.npy',
                        help='Path to frequency-domain window scores (npy)')
    parser.add_argument('--label_path', type=str,
                        default='work_dirs/transformer_hvae/transformer_hvae_point_labels.npy',
                        help='Optional point-level label npy for identifying normal samples')
    parser.add_argument('--freq_window_to_point', action='store_true', default=True,
                        help='Convert frequency-window scores to point-level before fusion')
    parser.add_argument('--no_freq_window_to_point', dest='freq_window_to_point', action='store_false')
    parser.add_argument('--freq_window_length', type=int, default=100,
                        help='Window length used by the frequency model')
    parser.add_argument('--freq_point_agg', choices=['max', 'mean'], default='mean',
                        help='Aggregation used when projecting window scores to points')
    parser.add_argument('--normal_label_value', type=int, default=0,
                        help='Label value that represents normal samples')
    parser.add_argument('--alpha', type=float, default=0.1,
                        help='Penalty strength in the max-based fusion')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Mixing weight between max-based and Mahalanobis fusion')
    parser.add_argument('--quantile', type=float, default=0.995,
                        help='Quantile on normal samples used to set the detection threshold')
    parser.add_argument('--output_dir', type=str, default='work_dirs/fused_scores',
                        help='Directory for saving normalized and fused scores')
    args = parser.parse_args()

    time_scores = load_scores(Path(args.time_scores))
    freq_scores = load_scores(Path(args.freq_scores))

    if args.freq_window_to_point:
        freq_scores = window_to_point_scores(freq_scores,
                                             args.freq_window_length,
                                             agg=args.freq_point_agg)

    length = min(len(time_scores), len(freq_scores))
    time_scores = time_scores[:length]
    freq_scores = freq_scores[:length]

    labels = None
    mask = None
    if args.label_path:
        label_file = Path(args.label_path)
        if label_file.exists():
            labels = load_labels(label_file)[:length]
            mask = make_normal_mask(labels, args.normal_label_value)
        else:
            print(f'[Warn] label file not found: {label_file}, skip mask based normalization')

    time_norm, mean_time, std_time = standardize(time_scores, mask)
    freq_norm, mean_freq, std_freq = standardize(freq_scores, mask)

    sigma_time, sigma_freq, rho = compute_stats(time_norm, freq_norm, mask)
    comp_scores = composite_fusion(time_norm, freq_norm, args.alpha)
    maha_scores = mahalanobis_fusion(time_norm, freq_norm, sigma_time, sigma_freq, rho)
    fused_scores = args.gamma * comp_scores + (1 - args.gamma) * maha_scores

    threshold = quantile_threshold(fused_scores, mask, args.quantile)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / 'time_scores_normalized.npy', time_norm)
    np.save(output_dir / 'freq_scores_normalized.npy', freq_norm)
    np.save(output_dir / 'scores_comp.npy', comp_scores)
    np.save(output_dir / 'scores_maha.npy', maha_scores)
    np.save(output_dir / 'scores_fused.npy', fused_scores)

    plot_series(time_norm, labels, output_dir / 'time_scores_normalized.png',
                title='Time-domain normalized score')
    plot_series(freq_norm, labels, output_dir / 'freq_scores_normalized.png',
                title='Frequency-domain normalized score')
    plot_series(fused_scores, labels, output_dir / 'fused_scores_plot.png',
                title='Fused anomaly score', threshold=threshold)

    meta = {
        'time_scores_path': args.time_scores,
        'freq_scores_path': args.freq_scores,
        'label_path': args.label_path,
        'alpha': args.alpha,
        'gamma': args.gamma,
        'quantile': args.quantile,
        'threshold': threshold,
        'mean_time': mean_time,
        'mean_freq': mean_freq,
        'std_time': std_time,
        'std_freq': std_freq,
        'sigma_time': sigma_time,
        'sigma_freq': sigma_freq,
        'rho': rho,
        'length': length,
        'freq_window_to_point': args.freq_window_to_point,
        'freq_window_length': args.freq_window_length,
        'freq_point_agg': args.freq_point_agg,
    }
    with open(output_dir / 'fusion_meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f'[OK] fused scores saved to {output_dir}, threshold={threshold:.6f}')


if __name__ == '__main__':
    main()
