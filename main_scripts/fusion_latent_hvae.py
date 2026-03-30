# -*- coding: utf-8 -*-
"""
Latent-level fusion using Transformer window scores + freq-domain window scores.
We treat the two scores as a 2-D latent vector per window and train a fresh HVAE.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from modules.HVAE import HierarchicalVAE, load_point_labels, make_window_labels, window_to_point_scores  # noqa: E402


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
    plt.title('Latent-level fusion point scores')
    plt.xlabel('Time index')
    plt.ylabel('Score')
    plt.legend(loc='upper right')
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def train_hvae(latents: np.ndarray, hidden: int, latent1: int, latent2: int,
               epochs: int, lr: float, batch: int, device: str):
    input_dim = latents.shape[1]
    hvae = HierarchicalVAE(input_dim, hidden, latent1, latent2).to(device)
    dataset = TensorDataset(torch.tensor(latents, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=min(batch, len(dataset)), shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(hvae.parameters(), lr=lr)
    for ep in range(1, epochs + 1):
        hvae.train()
        total, count = 0.0, 0
        for (z,) in loader:
            z = z.to(device)
            recon, mu1, logvar1, mu2, logvar2 = hvae(z)
            recon_loss = F.mse_loss(recon, z, reduction='mean')
            kl1 = hvae.kl_loss(mu1, logvar1)
            kl2 = hvae.kl_loss(mu2, logvar2)
            loss = recon_loss + kl1 + kl2
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * z.size(0)
            count += z.size(0)
        print(f'[Fusion HVAE] Epoch {ep}/{epochs} - Loss: {total / max(count, 1):.6f}')
    hvae.eval()
    return hvae


def hvae_scores(model: HierarchicalVAE, latents: np.ndarray, device: str) -> np.ndarray:
    dataset = TensorDataset(torch.tensor(latents, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    scores = []
    with torch.no_grad():
        for (z,) in loader:
            z = z.to(device)
            recon, mu1, logvar1, mu2, logvar2 = model(z)
            recon_loss = F.mse_loss(recon, z, reduction='none').mean(dim=1)
            kl = HierarchicalVAE.kl_loss(mu1, logvar1) + HierarchicalVAE.kl_loss(mu2, logvar2)
            per_sample = recon_loss + kl
            scores.append(per_sample.detach().cpu().numpy())
    return np.concatenate(scores, axis=0)


def _load_meta_candidates(meta_path: str, train_keys=None, test_keys=None):
    if not meta_path:
        return [], []
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
    except FileNotFoundError:
        print(f'[Warn] 元信息文件不存在: {meta_path}')
        return [], []
    except Exception as exc:
        print(f'[Warn] 读取元信息失败 ({meta_path}): {exc}')
        return [], []

    base = Path(meta_path).parent
    train_keys = train_keys or ['train_window_scores', 'train_scores_path', 'train_scores']
    test_keys = test_keys or ['test_window_scores', 'test_scores_path', 'test_scores']

    def extract(keys):
        out = []
        for key in keys:
            val = meta.get(key)
            if not val:
                continue
            out.append(val)
            if base and not os.path.isabs(val):
                out.append(str(base / val))
        return out

    return extract(train_keys), extract(test_keys)


def resolve_score_files(label: str,
                        prefix: str,
                        explicit_train: str,
                        explicit_test: str,
                        meta_path: str,
                        default_dir: str,
                        default_train_name: str,
                        default_test_name: str):
    def deduplicate(paths):
        seen = set()
        for p in paths:
            if not p:
                continue
            path = Path(p).expanduser()
            key = str(path).lower()
            if key in seen:
                continue
            seen.add(key)
            yield path

    def pick(paths):
        for candidate in deduplicate(paths):
            if candidate.is_file():
                return str(candidate)
        return None

    meta_train, meta_test = _load_meta_candidates(meta_path)
    train_candidates = []
    test_candidates = []
    if explicit_train:
        train_candidates.append(explicit_train)
    if explicit_test:
        test_candidates.append(explicit_test)
    train_candidates.extend(meta_train)
    test_candidates.extend(meta_test)
    if default_dir and default_train_name:
        train_candidates.append(str(Path(default_dir) / default_train_name))
    if default_dir and default_test_name:
        test_candidates.append(str(Path(default_dir) / default_test_name))

    train_path = pick(train_candidates)
    test_path = pick(test_candidates)

    missing = []
    if train_path is None:
        missing.append('train')
    if test_path is None:
        missing.append('test')
    if missing:
        raise FileNotFoundError(
            f'{label} 窗口得分缺失: {"/".join(missing)}. '
            f'请通过 --{prefix}_train_scores/--{prefix}_test_scores 或提供 --{prefix}_meta / --{prefix}_dir.')

    print(f'[Input] {label}窗口得分 -> train={train_path}, test={test_path}')
    return train_path, test_path


def main():
    parser = argparse.ArgumentParser(description='Latent-level fusion HVAE')
    parser.add_argument('--tf_train_scores', type=str, default='',
                        help='Transformer 窗口得分（训练集）路径，留空则自动搜索')
    parser.add_argument('--tf_test_scores', type=str, default='',
                        help='Transformer 窗口得分（测试集）路径，留空则自动搜索')
    parser.add_argument('--freq_train_scores', type=str, default='',
                        help='频域窗口得分（训练集）路径，留空则自动搜索')
    parser.add_argument('--freq_test_scores', type=str, default='',
                        help='频域窗口得分（测试集）路径，留空则自动搜索')
    parser.add_argument('--tf_meta', type=str, default='',
                        help='可选 Transformer 元信息 JSON（如果其中记录了窗口得分路径）')
    parser.add_argument('--freq_meta', type=str, default='',
                        help='可选频域元信息 JSON（默认使用 freq_domain_mace 输出的 meta）')
    parser.add_argument('--tf_dir', type=str, default='work_dirs/transformer_hvae',
                        help='Transformer 默认输出目录，用于自动定位窗口得分')
    parser.add_argument('--freq_dir', type=str, default='work_dirs/freq_mace',
                        help='频域默认输出目录，用于自动定位窗口得分')
    parser.add_argument('--freq_latent_weight', type=float, default=0.00000000000000001,
                        help='拼接到 latent 之前对 freq 分数的缩放系数')
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--seq_length', type=int, default=50)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--hvae_hidden', type=int, default=64)
    parser.add_argument('--hvae_latent1', type=int, default=16)
    parser.add_argument('--hvae_latent2', type=int, default=8)
    parser.add_argument('--hvae_epochs', type=int, default=80)
    parser.add_argument('--hvae_lr', type=float, default=1e-3)
    parser.add_argument('--hvae_batch', type=int, default=256)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--out_dir', type=str, default='work_dirs/fusion_latent')
    args = parser.parse_args()

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        tf_train_path, tf_test_path = resolve_score_files(
            label='Transformer',
            prefix='tf',
            explicit_train=args.tf_train_scores,
            explicit_test=args.tf_test_scores,
            meta_path=args.tf_meta,
            default_dir=args.tf_dir,
            default_train_name='transformer_hvae_train_scores.npy',
            default_test_name='transformer_hvae_test_scores.npy',
        )
    except FileNotFoundError as exc:
        print(f'[Error] {exc}')
        raise SystemExit(2)
    try:
        freq_train_path, freq_test_path = resolve_score_files(
            label='频域',
            prefix='freq',
            explicit_train=args.freq_train_scores,
            explicit_test=args.freq_test_scores,
            meta_path=args.freq_meta,
            default_dir=args.freq_dir,
            default_train_name='freq_mace_train_window_scores.npy',
            default_test_name='freq_mace_test_window_scores.npy',
        )
    except FileNotFoundError as exc:
        print(f'[Error] {exc}')
        raise SystemExit(2)

    tf_tr = np.load(tf_train_path)
    tf_te = np.load(tf_test_path)
    freq_tr = np.load(freq_train_path)
    freq_te = np.load(freq_test_path)

    Wtr = min(len(tf_tr), len(freq_tr))
    Wte = min(len(tf_te), len(freq_te))
    weight = float(args.freq_latent_weight)
    fused_train = np.stack([tf_tr[:Wtr], weight * freq_tr[:Wtr]], axis=1)
    fused_test = np.stack([tf_te[:Wte], weight * freq_te[:Wte]], axis=1)

    hvae = train_hvae(fused_train, args.hvae_hidden, args.hvae_latent1, args.hvae_latent2,
                      args.hvae_epochs, args.hvae_lr, args.hvae_batch, device)
    train_scores = hvae_scores(hvae, fused_train, device)
    test_scores = hvae_scores(hvae, fused_test, device)
    thr = float(np.quantile(train_scores, args.quantile))

    labels_train, labels_test = load_point_labels(
        args.file_path,
        (args.train_row_start, args.train_row_end),
        (args.test_row_start, None),
    )
    y_train_win = make_window_labels(labels_train, args.seq_length)[:len(train_scores)]
    y_test_win = make_window_labels(labels_test, args.seq_length)[:len(test_scores)]

    print('\n== Latent fusion window metrics ==')
    from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
    for name, scores, labels, thr_val in [('Train', train_scores, y_train_win, None),
                                          ('Test', test_scores, y_test_win, thr)]:
        try:
            roc = roc_auc_score(labels, scores)
        except Exception:
            roc = float('nan')
        try:
            ap = average_precision_score(labels, scores)
        except Exception:
            ap = float('nan')
        print(f'{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
        if thr_val is not None:
            preds = (scores >= thr_val).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
            print(f'{name} @thr={thr_val:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')

    point_scores = window_to_point_scores(test_scores, args.seq_length)
    plot_point_scores(point_scores, labels_test, thr, out_dir / 'fusion_latent_point_scores.png')

    np.save(out_dir / 'fusion_latent_train_scores.npy', train_scores)
    np.save(out_dir / 'fusion_latent_test_scores.npy', test_scores)

    meta = {
        "file_path": args.file_path,
        "quantile": args.quantile,
        "threshold": thr,
        "tf_train_scores": args.tf_train_scores,
        "freq_train_scores": args.freq_train_scores,
    }
    (out_dir / 'fusion_latent_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[OK] Latent fusion scores saved to {out_dir}')


if __name__ == '__main__':
    main()

