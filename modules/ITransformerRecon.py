# -*- coding: utf-8 -*-
"""
iTransformer-style reconstruction baseline for anomaly detection.
Encodes each variable's time window via Conv1d, applies attention across variables,
then decodes to reconstruct windows.
"""

import argparse
import csv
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
import torch.optim as optim
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from modules.Dataset import prepare_data, get_dataloader

SWAT_FILE_PATH = 'data/swat/SWaT_dataset.xlsx'
A6_FILE_PATH = 'data/swat_a6/Dec2019_processed.xlsx'

SWAT_TRAIN_ROW_START = 4
SWAT_TRAIN_ROW_END = 5000
SWAT_TEST_ROW_START = 5000
SWAT_FEATURE_COL_START = 1
SWAT_FEATURE_COL_END = 77

A6_TRAIN_ROW_START = 0
A6_TRAIN_ROW_END = 1400
A6_TEST_ROW_START = 1400
A6_FEATURE_COL_START = 1
A6_FEATURE_COL_END = 42

SWAT_GAT_TRAIN = 'work_dirs/gat_features/train_gat.npy'
SWAT_GAT_TEST = 'work_dirs/gat_features/test_gat.npy'
SWAT_CAE_TRAIN = 'work_dirs/cae_features/train_cae.npy'
SWAT_CAE_TEST = 'work_dirs/cae_features/test_cae.npy'

A6_GAT_TRAIN = 'swat_a6/work_dirs/a6/gat/train_gat.npy'
A6_GAT_TEST = 'swat_a6/work_dirs/a6/gat/test_gat.npy'
A6_GAT_META = 'swat_a6/work_dirs/a6/gat/meta.json'
A6_CAE_TRAIN = 'swat_a6/work_dirs/a6/cae/train_cae.npy'
A6_CAE_TEST = 'swat_a6/work_dirs/a6/cae/test_cae.npy'
A6_GRAPH_PATH = 'swat_a6/work_dirs/a6/graph/corr_matrix.csv'


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TemporalConvEncoder(nn.Module):
    def __init__(self, seq_len: int, d_model: int, kernel_size: int = 5):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=padding, bias=False),
            nn.GELU(),
        )
        self.proj = nn.Linear(d_model * seq_len, d_model)
        self.seq_len = seq_len
        self.d_model = d_model

    def forward(self, x):
        B, V, L = x.shape  # assume L == seq_len
        x = x.view(B * V, 1, L)
        h = self.conv(x)
        h = h.reshape(B, V, -1)
        return self.proj(h)


class ITransformerRecon(nn.Module):
    def __init__(self, seq_len: int, d_model: int, depth: int,
                 nhead: int, kernel_size: int = 5, dropout: float = 0.1,
                 graph_adj: torch.Tensor | None = None, graph_gain: float = 0.0):
        super().__init__()
        self.seq_len = seq_len
        self.temporal_encoder = TemporalConvEncoder(seq_len, d_model, kernel_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, seq_len),
        )
        if graph_adj is not None:
            self.register_buffer('graph_adj', graph_adj)
        else:
            self.graph_adj = None
        self.graph_gain = float(graph_gain)

    def forward(self, x):
        tokens = self.temporal_encoder(x)  # [B, V, d_model]
        tokens = self.transformer(tokens)
        if self.graph_adj is not None and self.graph_gain > 0:
            if self.graph_adj.size(0) == tokens.size(1):
                neighbor = torch.einsum('ij,bjd->bid', self.graph_adj, tokens)
                tokens = tokens + self.graph_gain * neighbor
        recon = self.decoder(tokens)  # [B, V, seq_len]
        return recon


def window_to_point_scores(scores, L, agg='max'):
    W = len(scores)
    T = W + L - 1
    if agg == 'max':
        pts = np.full(T, -np.inf, dtype=np.float32)
        for i, s in enumerate(scores):
            pts[i:i + L] = np.maximum(pts[i:i + L], s)
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros(T, dtype=np.float64)
        cnts = np.zeros(T, dtype=np.int32)
        for i, s in enumerate(scores):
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
    labels = np.zeros(W, dtype=np.int32)
    for i in range(W):
        labels[i] = 1 if np.max(point_labels[i:i + L]) > 0 else 0
    return labels


def evaluate_window_metrics(scores, labels, threshold=None, name='Test'):
    try:
        roc = roc_auc_score(labels, scores)
    except Exception:
        roc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} ROC-AUC={roc:.6f}, PR-AUC={ap:.6f}')
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc, ap


def plot_point_series(point_scores, labels_point, title, path, threshold=None):
    xs = np.arange(len(point_scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores, color='#2c3e50', label='score')
    if threshold is not None:
        plt.axhline(threshold, color='#d35400', linestyle='--', label=f'thr={threshold:.4f}')
    if labels_point is not None and len(labels_point) == len(point_scores):
        anomalies = np.where(labels_point > 0)[0]
        if len(anomalies) > 0:
            plt.scatter(anomalies, point_scores[anomalies], color='#e74c3c', s=6, label='label=1')
    plt.title(title)
    plt.xlabel('Point index')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def generate_graph_from_data(data: np.ndarray, feature_names: list[str] | None,
                             threshold: float, save_dir: str, tag: str = '') -> str:
    corr = np.corrcoef(data, rowvar=False)
    corr = np.nan_to_num(corr.astype(np.float32))
    corr = np.abs(corr)
    if threshold > 0:
        mask = (corr >= float(threshold)).astype(np.float32)
        corr = corr * mask
    np.fill_diagonal(corr, 1.0)
    names = feature_names if feature_names and len(feature_names) == corr.shape[0] else [
        f'feat{i}' for i in range(corr.shape[0])
    ]
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = tag.strip('_') if tag else f'{corr.shape[0]}'
    out_path = out_dir / f'auto_graph_{suffix}.csv'
    with out_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([''] + names)
        for name, row in zip(names, corr):
            writer.writerow([name] + [f'{float(v):.6f}' for v in row])
    print(f'[Graph] Generated auto graph: {out_path}')
    return str(out_path)


def load_feature_names_from_excel(file_path: str, start: int, end: int) -> list[str] | None:
    if not os.path.isfile(file_path):
        return None
    try:
        df = pd.read_excel(file_path, nrows=1)
    except Exception as exc:
        print(f'[Warn] failed to read Excel for feature names: {exc}')
        return None
    cols = df.columns.tolist()
    if end > len(cols):
        end = len(cols)
    feat_cols = cols[start:end]
    return [str(c) for c in feat_cols]


def load_graph_matrix(path: str, num_nodes: int,
                      feature_names: list[str] | None = None) -> torch.Tensor | None:
    if not path:
        return None
    if not os.path.isfile(path):
        print(f'[Warn] graph file not found: {path}')
        return None
    labels = None
    mat = None
    try:
        df = pd.read_csv(path, index_col=0)
        if df.shape[0] > 0:
            mat = df.to_numpy(dtype=np.float32)
            labels = df.index.astype(str).tolist()
            col_labels = df.columns.astype(str).tolist()
            if col_labels and len(col_labels) == mat.shape[1]:
                labels = col_labels
    except Exception:
        pass
    if mat is None:
        try:
            mat = np.loadtxt(path, delimiter=',', dtype=np.float32)
        except Exception as exc:
            print(f'[Warn] failed to read graph file ({path}): {exc}')
            return None
    if labels and feature_names:
        name_to_idx = {name: idx for idx, name in enumerate(labels)}
        indices = [name_to_idx[name] for name in feature_names if name in name_to_idx]
        if len(indices) == len(feature_names):
            mat = mat[np.ix_(indices, indices)]
        else:
            print('[Warn] graph labels do not fully cover feature names, skipping name alignment')
    if mat.shape[0] != num_nodes:
        if num_nodes % mat.shape[0] == 0:
            rep = num_nodes // mat.shape[0]
            mat = np.kron(np.eye(rep, dtype=np.float32), mat)
        else:
            print(f'[Warn] graph size {mat.shape} != num_vars {num_nodes}, skip graph bias')
            return None
    mat = mat + np.eye(num_nodes, dtype=np.float32)
    row_sum = np.maximum(mat.sum(axis=1, keepdims=True), 1e-6)
    mat = mat / row_sum
    return torch.tensor(mat, dtype=torch.float32)


def parse_args():
    parser = argparse.ArgumentParser(description='iTransformer reconstruction baseline.')
    parser.add_argument('--dataset', choices=['swat', 'a6', 'custom'], default='a6')
    parser.add_argument('--file_path', type=str, default=SWAT_FILE_PATH)
    parser.add_argument('--train_row_start', type=int, default=SWAT_TRAIN_ROW_START)
    parser.add_argument('--train_row_end', type=int, default=SWAT_TRAIN_ROW_END)
    parser.add_argument('--test_row_start', type=int, default=SWAT_TEST_ROW_START)
    parser.add_argument('--feature_col_start', type=int, default=SWAT_FEATURE_COL_START)
    parser.add_argument('--feature_col_end', type=int, default=SWAT_FEATURE_COL_END)
    parser.add_argument('--augment_anomaly', action='store_true', default=False)
    parser.add_argument('--augment_value', type=float, default=1.0)
    parser.add_argument('--remove_zero_var', action='store_true', default=True)

    parser.add_argument('--use_precomputed', action='store_true', default=False)
    parser.add_argument('--precomputed_source', choices=['gat', 'cae'], default='gat')
    parser.add_argument('--precomputed_train', type=str, default=SWAT_GAT_TRAIN)
    parser.add_argument('--precomputed_test', type=str, default=SWAT_GAT_TEST)
    parser.add_argument('--precomputed_meta', type=str, default='',
                        help='可选 JSON（例如 swat_a6/work_dirs/a6/gat/meta.json）用于提供 train_rows 等信息')

    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--d_model', type=int, default=360)
    parser.add_argument('--nhead', type=int, default=6)
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--kernel_size', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--graph_path', type=str, default='',
                        help='图结构 CSV，用于邻域增益')
    parser.add_argument('--graph_gain', type=float, default=0.03,
                        help='邻域增益系数 (0 表示禁用)')
    parser.add_argument('--graph_auto_threshold', type=float, default=0.4,
                        help='自动生成图时 abs(corr) 的阈值')
    parser.add_argument('--graph_auto_dir', type=str, default='work_dirs/itransformer_recon',
                        help='自动生成图文件的输出目录')
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--point_agg', choices=['max', 'mean'], default='max')

    parser.add_argument('--work_dir', type=str, default='work_dirs/itransformer_recon')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    feature_names: list[str] | None = None

    if args.dataset == 'a6':
        if args.file_path == SWAT_FILE_PATH:
            args.file_path = A6_FILE_PATH
        if args.train_row_start == SWAT_TRAIN_ROW_START:
            args.train_row_start = A6_TRAIN_ROW_START
        if args.train_row_end == SWAT_TRAIN_ROW_END:
            args.train_row_end = A6_TRAIN_ROW_END
        if args.test_row_start == SWAT_TEST_ROW_START:
            args.test_row_start = A6_TEST_ROW_START
        if args.feature_col_start == SWAT_FEATURE_COL_START:
            args.feature_col_start = A6_FEATURE_COL_START
        if args.feature_col_end == SWAT_FEATURE_COL_END:
            args.feature_col_end = A6_FEATURE_COL_END
        if not args.graph_path:
            args.graph_path = A6_GRAPH_PATH
    elif args.dataset == 'swat' and not args.use_precomputed:
        args.file_path = SWAT_FILE_PATH
        args.feature_col_start = SWAT_FEATURE_COL_START
        args.feature_col_end = SWAT_FEATURE_COL_END
        args.train_row_start = SWAT_TRAIN_ROW_START
        args.train_row_end = SWAT_TRAIN_ROW_END
        args.test_row_start = SWAT_TEST_ROW_START

    if args.use_precomputed:
        base_defaults = {
            'gat': (SWAT_GAT_TRAIN, SWAT_GAT_TEST),
            'cae': (SWAT_CAE_TRAIN, SWAT_CAE_TEST),
        }
        if args.precomputed_source == 'cae' and \
                args.precomputed_train == SWAT_GAT_TRAIN and args.precomputed_test == SWAT_GAT_TEST:
            args.precomputed_train, args.precomputed_test = base_defaults['cae']
        if args.precomputed_source == 'gat' and \
                args.precomputed_train == SWAT_CAE_TRAIN and args.precomputed_test == SWAT_CAE_TEST:
            args.precomputed_train, args.precomputed_test = base_defaults['gat']

        if args.dataset == 'a6':
            dataset_override = {
                'gat': (A6_GAT_TRAIN, A6_GAT_TEST, A6_GAT_META),
                'cae': (A6_CAE_TRAIN, A6_CAE_TEST, ''),
            }
            override = dataset_override.get(args.precomputed_source)
            base_pair = base_defaults.get(args.precomputed_source)
            if override and base_pair and \
                    args.precomputed_train == base_pair[0] and args.precomputed_test == base_pair[1]:
                args.precomputed_train, args.precomputed_test = override[:2]
                meta_path = override[2] if len(override) > 2 else ''
                if meta_path and not args.precomputed_meta:
                    args.precomputed_meta = meta_path

    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[Device] 使用 {device}')

    if args.use_precomputed and os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test):
        train_scaled = np.load(args.precomputed_train)
        test_scaled = np.load(args.precomputed_test)
        print(f"[Data] 读取预计算特征: {train_scaled.shape} / {test_scaled.shape}")
        if args.precomputed_meta and os.path.isfile(args.precomputed_meta):
            try:
                with open(args.precomputed_meta, 'r', encoding='utf-8') as f:
                    meta_info = json.load(f)
                train_rows_meta = int(meta_info.get('train_rows', 0) or 0)
                if train_rows_meta > 0:
                    args.train_row_end = args.train_row_start + train_rows_meta
                    args.test_row_start = args.train_row_start + train_rows_meta
                if meta_info.get('file_path'):
                    args.file_path = meta_info['file_path']
                columns_meta = meta_info.get('columns')
                if isinstance(columns_meta, list):
                    feature_names = [str(c) for c in columns_meta]
                print(f"[Meta] 应用预计算描述: train_rows={train_rows_meta}, train_samples={meta_info.get('train_samples')}, file={args.file_path}")
            except Exception as exc:
                print(f"[Warn] 读取 precomputed_meta 失败 ({args.precomputed_meta}): {exc}")
    else:
        train_scaled, test_scaled = prepare_data(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            test_row_start=args.test_row_start,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            augment_anomaly=args.augment_anomaly,
            augment_value=args.augment_value,
            remove_zero_var=args.remove_zero_var,
        )
        feature_names = load_feature_names_from_excel(
            args.file_path, args.feature_col_start, args.feature_col_end
        )
        print(f"[Data] 从 Excel 加载特征: {train_scaled.shape} / {test_scaled.shape}")

    num_vars = train_scaled.shape[1]
    if feature_names:
        if len(feature_names) > num_vars:
            print(f'[Info] feature names ({len(feature_names)}) more than vars ({num_vars}); trimming extra names.')
            feature_names = feature_names[:num_vars]
        elif len(feature_names) < num_vars:
            print(f'[Info] feature names ({len(feature_names)}) fewer than vars ({num_vars}); padding placeholders.')
            feature_names = feature_names + [f'feat_{i}' for i in range(len(feature_names), num_vars)]
    graph_tensor = None
    graph_path_used = None
    if args.graph_gain > 0:
        candidate_path = args.graph_path
        if candidate_path:
            graph_tensor = load_graph_matrix(candidate_path, num_vars, feature_names)
            if graph_tensor is None:
                candidate_path = ''
            else:
                graph_path_used = candidate_path
        if not candidate_path:
            auto_path = generate_graph_from_data(
                train_scaled, feature_names, args.graph_auto_threshold,
                args.graph_auto_dir, tag=Path(args.file_path).stem if args.file_path else ''
            )
            graph_tensor = load_graph_matrix(auto_path, num_vars)
            graph_path_used = auto_path
        if graph_tensor is not None and graph_path_used:
            print(f'[Graph] Loaded adjacency from {graph_path_used} (gain={args.graph_gain})')

    train_loader = get_dataloader(
        train_scaled, test_scaled,
        batch_size=args.batch_size, seq_length=args.seq_length,
        data_type='train', shuffle=True,
    )
    test_loader = get_dataloader(
        train_scaled, test_scaled,
        batch_size=args.batch_size, seq_length=args.seq_length,
        data_type='test', shuffle=False,
    )
    if len(train_loader.dataset) == 0 or len(test_loader.dataset) == 0:
        raise RuntimeError('滑动窗口数量为 0，请检查 seq_length 与数据切分。')

    model = ITransformerRecon(
        seq_len=args.seq_length,
        d_model=args.d_model,
        depth=args.depth,
        nhead=args.nhead,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        graph_adj=graph_tensor,
        graph_gain=args.graph_gain,
    ).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        total_loss, count = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            recon = model(x)
            loss = loss_fn(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)
            count += x.size(0)
        print(f'Epoch {ep}/{args.epochs} - Loss: {total_loss / max(count,1):.6f}')

    model.eval()

    def compute_scores(loader):
        scores = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                recon = model(x)
                err = torch.mean((recon - x).pow(2), dim=(1, 2))
                scores.append(err.detach().cpu().numpy())
        return np.concatenate(scores, axis=0)

    train_scores = compute_scores(train_loader)
    test_scores = compute_scores(test_loader)

    threshold = float(np.quantile(train_scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={threshold:.6f}')

    train_slice = (args.train_row_start, args.train_row_end)
    test_slice = (args.test_row_start, args.test_row_start + test_scaled.shape[0])
    y_train_point, y_test_point = load_point_labels(args.file_path, train_slice, test_slice)

    L = args.seq_length
    y_train_win = make_window_labels(y_train_point, L)
    y_test_win = make_window_labels(y_test_point, L)

    Wtr = min(len(train_scores), len(y_train_win))
    Wte = min(len(test_scores), len(y_test_win))
    train_scores = train_scores[:Wtr]
    test_scores = test_scores[:Wte]
    y_train_win = y_train_win[:Wtr]
    y_test_win = y_test_win[:Wte]

    print('\n== Window metrics (Train/Test) ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name='Train')
    evaluate_window_metrics(test_scores, y_test_win, threshold=threshold, name='Test')

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(work_dir / 'itransformer_train_window_scores.npy', train_scores)
    np.save(work_dir / 'itransformer_test_window_scores.npy', test_scores)

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = y_test_point[:len(point_scores)] if len(y_test_point) >= len(point_scores) else None
    plot_path = work_dir / f'itransformer_point_scores_{args.point_agg}.png'
    plot_point_series(point_scores, point_labels,
                      title='iTransformer reconstruction point scores', path=str(plot_path),
                      threshold=threshold)
    print(f'[Plot] 保存点级曲线: {plot_path}')


if __name__ == '__main__':
    main()
