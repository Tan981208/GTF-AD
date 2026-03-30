"""
Transformer + HVAE pipeline for SMD (Server Machine Dataset) text files.
Loads train/test matrices plus test labels directly from .txt files and
reuses the Transformer/HVAE logic from main_transformer_hvae.py.
"""

import argparse
import os
from pathlib import Path

import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch

from modules.Dataset import get_dataloader
from modules.HVAE import window_to_point_scores, make_window_labels
from modules.ITransformerRecon import ITransformerRecon, load_graph_matrix
from main_transformer_hvae import (
    set_seed,
    pick_device,
    train_transformer,
    collect_latents,
    train_hvae,
    hv_score,
    evaluate_window_metrics,
    plot_point_series,
    LatentNormalizer,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Transformer-HVAE for SMD dataset')
    parser.add_argument('--train_path', type=str,
                        default='data/smd/train/machine-1-1.txt',
                        help='训练数据 txt (仅正常片段)')
    parser.add_argument('--test_path', type=str,
                        default='data/smd/test/machine-1-1.txt',
                        help='测试数据 txt')
    parser.add_argument('--label_path', type=str,
                        default='data/smd/test_label/machine-1-1.txt',
                        help='测试标签 txt（0 正常，1 异常）')
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--kernel_size', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--graph_path', type=str, default='',
                        help='可选邻接矩阵 .npy，启用时需设置 graph_gain > 0')
    parser.add_argument('--graph_gain', type=float, default=0.0,
                        help='图注意力增益，0 表示禁用')

    parser.add_argument('--latent_pool', choices=['mean', 'flatten'], default='flatten')
    parser.add_argument('--hvae_hidden', type=int, default=128)
    parser.add_argument('--hvae_latent1', type=int, default=64)
    parser.add_argument('--hvae_latent2', type=int, default=32)
    parser.add_argument('--hvae_epochs', type=int, default=50)
    parser.add_argument('--hvae_lr', type=float, default=1e-3)
    parser.add_argument('--hvae_batch', type=int, default=64)

    parser.add_argument('--quantile', type=float, default=0.995,
                        help='阈值分位数 (train_scores)')
    parser.add_argument('--point_agg', choices=['max', 'mean'], default='max')

    parser.add_argument('--work_dir', type=str, default='work_dirs/transformer_hvae_smd')
    parser.add_argument('--latent_norm', action='store_true', default=True)
    parser.add_argument('--no_latent_norm', dest='latent_norm', action='store_false')
    parser.add_argument('--export_latents', action='store_true', default=True)
    parser.add_argument('--no_export_latents', dest='export_latents', action='store_false')
    return parser.parse_args()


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


def main():
    args = parse_args()
    set_seed(args.seed)

    train_raw = load_matrix(args.train_path)
    test_raw = load_matrix(args.test_path)

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    labels_train = np.zeros(train_scaled.shape[0], dtype=np.int32)
    labels_test = load_labels(args.label_path, test_scaled.shape[0])

    device = pick_device(args.device)
    print(f'[Device] use {device}')

    train_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                  seq_length=args.seq_length, data_type='train', shuffle=True)
    test_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                 seq_length=args.seq_length, data_type='test', shuffle=False)

    graph_adj = None
    if args.graph_gain > 0 and args.graph_path:
        graph_adj = load_graph_matrix(args.graph_path, train_scaled.shape[1])
        if graph_adj is None:
            print(f'[Warn] failed to load graph from {args.graph_path}, continue without graph.')

    model = ITransformerRecon(
        seq_len=args.seq_length,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        graph_adj=graph_adj,
        graph_gain=args.graph_gain if graph_adj is not None else 0.0,
    ).to(device)

    train_transformer(model, train_loader, device, args.epochs, args.lr)

    train_latents = collect_latents(model, train_loader, device, args.latent_pool)
    test_latents = collect_latents(model, test_loader, device, args.latent_pool)

    normalizer = LatentNormalizer(args.latent_norm)
    train_latents = normalizer.fit_transform(train_latents)
    test_latents = normalizer.transform(test_latents)
    Path(args.work_dir).mkdir(parents=True, exist_ok=True)
    if args.export_latents:
        np.save(Path(args.work_dir) / 'train_latents.npy', train_latents)
        np.save(Path(args.work_dir) / 'test_latents.npy', test_latents)

    hvae = train_hvae(train_latents, args, device)
    train_scores = hv_score(hvae, train_latents, device)
    test_scores = hv_score(hvae, test_latents, device)

    thr = float(np.quantile(train_scores, args.quantile))
    L = args.seq_length
    y_train_win = make_window_labels(labels_train, L)
    y_test_win = make_window_labels(labels_test, L)

    train_scores = train_scores[:len(y_train_win)]
    test_scores = test_scores[:len(y_test_win)]
    y_train_win = y_train_win[:len(train_scores)]
    y_test_win = y_test_win[:len(test_scores)]

    np.save(Path(args.work_dir) / 'transformer_hvae_train_scores.npy', train_scores)
    np.save(Path(args.work_dir) / 'transformer_hvae_test_scores.npy', test_scores)

    print('\n== Window metrics (Train/Test) ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name='Train')
    evaluate_window_metrics(test_scores, y_test_win, threshold=thr, name='Test')

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = labels_test[:len(point_scores)] if len(labels_test) >= len(point_scores) else None
    np.save(Path(args.work_dir) / 'transformer_hvae_point_scores.npy', point_scores)
    if point_labels is not None:
        np.save(Path(args.work_dir) / 'transformer_hvae_point_labels.npy', point_labels)

    plot_path = Path(args.work_dir) / f'transformer_hvae_point_scores_{args.point_agg}_smd.png'
    plot_point_series(point_scores, point_labels,
                      title='Fused Anomaly Scores (SMD)', path=str(plot_path),
                      threshold=None)
    print(f'[Plot] 保存点级曲线: {plot_path}')


if __name__ == '__main__':
    main()
