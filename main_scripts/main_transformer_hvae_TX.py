"""
Transformer-HVAE pipeline for TX communication dataset stored in CSV.
First column is label (0=normal, 1=anomaly). Remaining columns are sensors.
Zero-variance columns are removed and each feature is MinMax normalized.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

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
    parser = argparse.ArgumentParser(description='Transformer-HVAE for TX CSV dataset')
    parser.add_argument('--csv_path', type=str,
                        default='data/tx/TX_data.csv',
                        help='CSV 文件路径，第一列为标签，后续列为传感器')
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

    parser.add_argument('--work_dir', type=str, default='work_dirs/transformer_hvae_tx')
    parser.add_argument('--latent_norm', action='store_true', default=True)
    parser.add_argument('--no_latent_norm', dest='latent_norm', action='store_false')
    parser.add_argument('--export_latents', action='store_true', default=True)
    parser.add_argument('--no_export_latents', dest='export_latents', action='store_false')
    return parser.parse_args()


def load_tx_dataset(csv_path: str):
    if not Path(csv_path).is_file():
        raise FileNotFoundError(
            f'Dataset file not found: {csv_path}. '
            'Please place the CSV locally and pass its path via --csv_path.'
        )
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError('CSV 至少需要 2 列 (label + features)')
    labels = pd.to_numeric(df.iloc[:, 0], errors='coerce').fillna(0).astype(int).to_numpy()
    features = df.iloc[:, 1:].apply(pd.to_numeric, errors='coerce')
    features = features.fillna(method='ffill').fillna(method='bfill').fillna(0.0)
    variances = features.var(axis=0, numeric_only=True)
    keep_cols = variances[variances > 0].index.tolist()
    if not keep_cols:
        raise ValueError('所有传感器列方差为 0，无法训练')
    removed = set(features.columns) - set(keep_cols)
    if removed:
        print(f'[Data] 去除方差为 0 的列: {len(removed)} 个')
    features = features[keep_cols]
    data = features.to_numpy(dtype=np.float32)
    return data, labels, keep_cols


def main():
    args = parse_args()
    set_seed(args.seed)

    data, labels, kept_cols = load_tx_dataset(args.csv_path)
    normal_mask = labels == 0
    if not normal_mask.any():
        raise ValueError('数据集中没有标签为 0 的行，无法构建训练集')

    train_raw = data[normal_mask]
    test_raw = data

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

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
    output_dir = Path(args.work_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.export_latents:
        np.save(output_dir / 'train_latents.npy', train_latents)
        np.save(output_dir / 'test_latents.npy', test_latents)

    hvae = train_hvae(train_latents, args, device)
    train_scores = hv_score(hvae, train_latents, device)
    test_scores = hv_score(hvae, test_latents, device)

    thr = float(np.quantile(train_scores, args.quantile))
    L = args.seq_length
    labels_train = np.zeros(train_scaled.shape[0], dtype=np.int32)
    labels_test = labels
    y_train_win = make_window_labels(labels_train, L)
    y_test_win = make_window_labels(labels_test, L)

    train_scores = train_scores[:len(y_train_win)]
    test_scores = test_scores[:len(y_test_win)]
    y_train_win = y_train_win[:len(train_scores)]
    y_test_win = y_test_win[:len(test_scores)]

    np.save(output_dir / 'transformer_hvae_train_scores.npy', train_scores)
    np.save(output_dir / 'transformer_hvae_test_scores.npy', test_scores)

    print('\n== Window metrics (Train/Test) ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name='Train')
    evaluate_window_metrics(test_scores, y_test_win, threshold=thr, name='Test')

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = labels_test[:len(point_scores)] if len(labels_test) >= len(point_scores) else None
    np.save(output_dir / 'transformer_hvae_point_scores.npy', point_scores)
    if point_labels is not None:
        np.save(output_dir / 'transformer_hvae_point_labels.npy', point_labels)

    plot_path = output_dir / f'transformer_hvae_point_scores_{args.point_agg}_tx.png'
    plot_point_series(point_scores, point_labels,
                      title='Transformer-HVAE point scores (TX)', path=str(plot_path),
                      threshold=None)
    print(f'[Plot] 保存 TX 点级曲线: {plot_path}')


if __name__ == '__main__':
    main()
