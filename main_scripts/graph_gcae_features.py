# -*- coding: utf-8 -*-
"""
Graph-aware CAE (GCAE) feature extractor and diagnosis helper.

流程：
1. 读取时间序列并标准化，得到 train/test 矩阵 [T, D]。
2. 使用邻接矩阵训练图卷积自编码器，逐时间点重构节点信号。
3. 输出时间点级嵌入 [T, embed_dim] 供时间分支复用。
4. 同时导出节点级重构残差、点级分数和 post-hoc diagnosis 结果。
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset

from modules.Dataset import prepare_data
from modules.HVAE import load_point_labels
from modules.ITransformerRecon import load_feature_names_from_excel


def load_adj_matrix(path: Path, nodes: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f'Graph adjacency file not found: {path}')
    try:
        df = pd.read_csv(path, index_col=0)
    except Exception:
        df = pd.read_csv(path, header=None)
    df = df.apply(pd.to_numeric, errors='coerce').fillna(0.0)
    adj = df.values.astype(np.float32)
    if adj.shape[0] != adj.shape[1]:
        raise ValueError(f'Adjacency must be square, got {adj.shape}')
    if adj.shape[0] > nodes:
        adj = adj[:nodes, :nodes]
    elif adj.shape[0] < nodes:
        pad = np.eye(nodes, dtype=np.float32)
        pad[:adj.shape[0], :adj.shape[0]] = adj
        adj = pad
    adj = adj + np.eye(nodes, dtype=np.float32)
    rowsum = np.maximum(adj.sum(axis=1, keepdims=True), 1e-6)
    return adj / rowsum


class GraphSampleDataset(Dataset):
    def __init__(self, arr: np.ndarray):
        super().__init__()
        self.arr = arr.astype(np.float32)

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, idx):
        x = self.arr[idx]
        return torch.from_numpy(x).unsqueeze(-1)  # [N,1]


class GraphLayer(nn.Module):
    def __init__(self, in_feats: int, out_feats: int, activation: bool = True):
        super().__init__()
        self.linear = nn.Linear(in_feats, out_feats)
        self.activation = activation

    def forward(self, x: torch.Tensor, adj: torch.Tensor):
        agg = torch.matmul(adj, x)
        out = self.linear(agg)
        if self.activation:
            out = torch.relu(out)
        return out


class GraphGCAE(nn.Module):
    def __init__(self, nodes: int, embed_dim: int, hidden_dim: int, adj: np.ndarray):
        super().__init__()
        self.nodes = nodes
        self.hidden_dim = hidden_dim
        self.register_buffer('adj', torch.from_numpy(adj))
        self.enc1 = GraphLayer(1, hidden_dim)
        self.enc2 = GraphLayer(hidden_dim, hidden_dim)
        self.embed_fc = nn.Linear(nodes * hidden_dim, embed_dim)
        self.dec_fc = nn.Linear(embed_dim, nodes * hidden_dim)
        self.dec1 = GraphLayer(hidden_dim, hidden_dim)
        self.dec2 = GraphLayer(hidden_dim, 1, activation=False)

    def forward(self, x: torch.Tensor):
        adj = self.adj.type_as(x)
        h1 = self.enc1(x, adj)
        h2 = self.enc2(h1, adj)
        flat = h2.reshape(x.size(0), -1)
        embed = self.embed_fc(flat)
        dec = self.dec_fc(embed).view(x.size(0), self.nodes, self.hidden_dim)
        d1 = self.dec1(dec, adj)
        recon = self.dec2(d1, adj)
        return recon.squeeze(-1), embed

    def encode(self, x: torch.Tensor):
        adj = self.adj.type_as(x)
        h1 = self.enc1(x, adj)
        h2 = self.enc2(h1, adj)
        flat = h2.reshape(x.size(0), -1)
        return self.embed_fc(flat)


def train_epoch(model, loader, optimizer, device):
    model.train()
    total, count = 0.0, 0
    for batch in loader:
        batch = batch.to(device)  # [B,N,1]
        target = batch.squeeze(-1)
        recon, _ = model(batch)
        loss = F.mse_loss(recon, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * batch.size(0)
        count += batch.size(0)
    return total / max(1, count)


@torch.no_grad()
def extract_outputs(model, loader, device):
    model.eval()
    recons = []
    embs = []
    node_errs = []
    for batch in loader:
        batch = batch.to(device)
        target = batch.squeeze(-1)
        recon, embed = model(batch)
        node_err = (recon - target).pow(2)
        recons.append(recon.cpu().numpy())
        embs.append(embed.cpu().numpy())
        node_errs.append(node_err.cpu().numpy())
    return (
        np.concatenate(recons, axis=0),
        np.concatenate(embs, axis=0),
        np.concatenate(node_errs, axis=0),
    )


def evaluate_point_metrics(scores: np.ndarray, labels: np.ndarray | None,
                           threshold: float | None = None, name: str = 'Test'):
    if labels is None or len(labels) != len(scores):
        print(f'{name} point labels unavailable, skip metrics.')
        return float('nan'), float('nan')
    try:
        roc_auc = roc_auc_score(labels, scores)
    except Exception:
        roc_auc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} Point ROC-AUC={roc_auc:.6f}, PR-AUC={ap:.6f}')
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @thr={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc_auc, ap


def plot_point_scores(scores: np.ndarray, labels: np.ndarray | None, path: Path, title: str,
                      threshold: float | None = None):
    xs = np.arange(len(scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, scores, color='#355070', linewidth=1.1, label='GCAE score')
    if threshold is not None:
        plt.axhline(threshold, color='#d62828', linestyle='--', linewidth=1.0, label=f'thr={threshold:.4f}')
    if labels is not None and len(labels) == len(scores):
        labels = np.asarray(labels) > 0
        if labels.any():
            padded = np.pad(labels.astype(int), (1, 1), constant_values=0)
            edges = np.diff(padded)
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            for idx, (start, end) in enumerate(zip(starts, ends)):
                plt.axvspan(start, end, color='#f77f00', alpha=0.16, label='label=1' if idx == 0 else None)
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_topk_bar(feature_names: list[str], values: np.ndarray, path: Path):
    order = np.argsort(values)
    feats = [feature_names[i] for i in order]
    vals = values[order]
    plt.figure(figsize=(10, max(3, 0.36 * len(feats))), dpi=160)
    plt.barh(np.arange(len(feats)), vals, color='#457b9d')
    plt.yticks(np.arange(len(feats)), feats, fontsize=8)
    plt.xlabel('Mean node reconstruction error')
    plt.title('Top suspicious variables from GCAE diagnosis')
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def plot_node_heatmap(node_errors: np.ndarray, feature_names: list[str], path: Path,
                      max_points: int, max_nodes: int):
    if node_errors.size == 0:
        return
    node_strength = node_errors.mean(axis=0)
    top_nodes = np.argsort(-node_strength)[:max_nodes]
    data = node_errors[:, top_nodes]
    if data.shape[0] > max_points:
        idx = np.linspace(0, data.shape[0] - 1, max_points).astype(int)
        data = data[idx]
    plt.figure(figsize=(12, 0.45 * len(top_nodes) + 2.5), dpi=160)
    plt.imshow(data.T, aspect='auto', cmap='magma')
    plt.yticks(np.arange(len(top_nodes)), [feature_names[i] for i in top_nodes], fontsize=8)
    plt.xlabel('Focused time step')
    plt.title('GCAE node-level reconstruction residual heatmap')
    plt.colorbar(fraction=0.02, pad=0.02)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def build_focus_mask(test_scores: np.ndarray,
                     labels_test: np.ndarray | None,
                     alert_scores: np.ndarray | None,
                     alert_quantile: float,
                     alert_threshold: float | None,
                     diagnosis_quantile: float):
    if alert_scores is not None and len(alert_scores) > 0:
        limit = min(len(test_scores), len(alert_scores))
        focus_mask = np.zeros(len(test_scores), dtype=bool)
        ref = alert_scores[:limit]
        thr = float(alert_threshold) if alert_threshold is not None else float(np.quantile(ref, alert_quantile))
        focus_mask[:limit] = ref >= thr
        return focus_mask, {'source': 'alert_scores', 'threshold': thr}
    if labels_test is not None and len(labels_test) == len(test_scores) and np.any(labels_test > 0):
        return labels_test > 0, {'source': 'labels', 'threshold': 1.0}
    thr = float(np.quantile(test_scores, diagnosis_quantile))
    return test_scores >= thr, {'source': 'self_scores', 'threshold': thr}


def summarize_diagnosis(node_errors: np.ndarray,
                        feature_names: list[str],
                        focus_mask: np.ndarray,
                        topk: int):
    if node_errors.size == 0:
        return {'focus_count': 0, 'top_nodes': []}
    if focus_mask.sum() == 0:
        focus_mask = np.ones(len(node_errors), dtype=bool)
    focused = node_errors[focus_mask]
    mean_err = focused.mean(axis=0)
    top_idx = np.argsort(-mean_err)[:topk]
    summary = []
    for rank, idx in enumerate(top_idx, start=1):
        summary.append({
            'rank': rank,
            'feature_index': int(idx),
            'feature_name': feature_names[idx],
            'mean_error': float(mean_err[idx]),
        })
    return {
        'focus_count': int(focus_mask.sum()),
        'top_nodes': summary,
        'top_node_indices': [int(i) for i in top_idx],
        'top_node_scores': [float(mean_err[i]) for i in top_idx],
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Graph-aware CAE feature extractor')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--graph_path', type=str, default=r'work_dirs\itransformer_recon\auto_graph_Dec2019_processed.csv')
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--hidden_dim', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--topk_nodes', type=int, default=10)
    parser.add_argument('--max_heatmap_points', type=int, default=400)
    parser.add_argument('--max_heatmap_nodes', type=int, default=20)
    parser.add_argument('--alert_score_path', type=str, default='',
                        help='可选点级告警分数，用于聚焦 diagnosis')
    parser.add_argument('--alert_quantile', type=float, default=0.995)
    parser.add_argument('--alert_threshold', type=float, default=None)
    parser.add_argument('--diagnosis_quantile', type=float, default=0.995)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--work_dir', type=str, default='work_dirs/gcae_features')
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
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
    nodes = train_scaled.shape[1]
    feature_names = load_feature_names_from_excel(args.file_path, args.feature_col_start, args.feature_col_end)
    if feature_names is None:
        feature_names = [f'feat_{i}' for i in range(nodes)]
    elif len(feature_names) > nodes:
        feature_names = feature_names[:nodes]
    elif len(feature_names) < nodes:
        feature_names = feature_names + [f'feat_{i}' for i in range(len(feature_names), nodes)]
    adj = load_adj_matrix(Path(args.graph_path), nodes)
    if adj.shape[0] != nodes:
        new_nodes = adj.shape[0]
        print(f'[Warn] adjacency size {adj.shape[0]} != data nodes {nodes}, slicing to {new_nodes}')
        train_scaled = train_scaled[:, :new_nodes]
        test_scaled = test_scaled[:, :new_nodes]
        nodes = new_nodes
        feature_names = feature_names[:new_nodes]

    train_dataset = GraphSampleDataset(train_scaled)
    test_dataset = GraphSampleDataset(test_scaled)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    train_eval_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    model = GraphGCAE(nodes, args.embed_dim, args.hidden_dim, adj).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        print(f'Epoch {epoch}/{args.epochs} - recon_loss={loss:.6f}')

    train_recon, train_emb, train_node_err = extract_outputs(model, train_eval_loader, device)
    test_recon, test_emb, test_node_err = extract_outputs(model, test_loader, device)
    train_scores = train_node_err.mean(axis=1)
    test_scores = test_node_err.mean(axis=1)
    thr = float(np.quantile(train_scores, args.quantile))

    labels_train = labels_test = None
    if Path(args.file_path).is_file():
        try:
            labels_train, labels_test = load_point_labels(
                args.file_path,
                train_slice=(args.train_row_start, args.train_row_end),
                test_slice=(args.test_row_start, args.test_row_start + test_scaled.shape[0]),
            )
            labels_train = labels_train[:len(train_scores)]
            labels_test = labels_test[:len(test_scores)]
        except Exception as exc:
            print(f'[Warn] failed to load labels for diagnosis: {exc}')

    print('\n== GCAE point-level metrics ==')
    evaluate_point_metrics(train_scores, labels_train, threshold=None, name='Train')
    evaluate_point_metrics(test_scores, labels_test, threshold=thr, name='Test')

    out_dir = Path(args.work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / 'train_gcae_recon.npy', train_recon)
    np.save(out_dir / 'test_gcae_recon.npy', test_recon)
    np.save(out_dir / 'train_gcae.npy', train_emb)
    np.save(out_dir / 'test_gcae.npy', test_emb)
    np.save(out_dir / 'train_gcae_node_errors.npy', train_node_err)
    np.save(out_dir / 'test_gcae_node_errors.npy', test_node_err)
    np.save(out_dir / 'train_gcae_point_scores.npy', train_scores)
    np.save(out_dir / 'test_gcae_point_scores.npy', test_scores)
    if labels_test is not None and len(labels_test) == len(test_scores):
        np.save(out_dir / 'test_gcae_point_labels.npy', labels_test)

    alert_scores = None
    if args.alert_score_path:
        alert_path = Path(args.alert_score_path)
        if alert_path.is_file():
            alert_scores = np.load(alert_path)
        else:
            print(f'[Warn] alert score file not found: {alert_path}')
    focus_mask, focus_meta = build_focus_mask(
        test_scores, labels_test, alert_scores,
        args.alert_quantile, args.alert_threshold, args.diagnosis_quantile,
    )
    diagnosis = summarize_diagnosis(test_node_err, feature_names, focus_mask, args.topk_nodes)
    focus_errors = test_node_err[focus_mask] if focus_mask.sum() > 0 else test_node_err
    if focus_errors.size > 0:
        top_ids = diagnosis.get('top_node_indices', [])
        top_values = np.array(diagnosis.get('top_node_scores', []), dtype=np.float32)
        plot_topk_bar([feature_names[i] for i in top_ids], top_values, out_dir / 'gcae_diagnosis_topk.png')
        plot_node_heatmap(
            focus_errors,
            feature_names,
            out_dir / 'gcae_diagnosis_heatmap.png',
            max_points=args.max_heatmap_points,
            max_nodes=args.max_heatmap_nodes,
        )

    plot_point_scores(train_scores, labels_train, out_dir / 'gcae_train_scores.png',
                      title='GCAE train point scores')
    plot_point_scores(test_scores, labels_test, out_dir / 'gcae_test_scores.png',
                      title='GCAE test point scores', threshold=thr)
    meta = {
        "embed_dim": args.embed_dim,
        "graph_path": args.graph_path,
        "hidden_dim": args.hidden_dim,
        "epochs": args.epochs,
        "lr": args.lr,
        "file_path": args.file_path,
        "train_rows": int(train_scaled.shape[0]),
        "test_rows": int(test_scaled.shape[0]),
        "train_samples": int(train_emb.shape[0]),
        "test_samples": int(test_emb.shape[0]),
        "columns": feature_names,
        "quantile": args.quantile,
        "threshold": thr,
        "diagnosis_focus": focus_meta,
        "diagnosis_top_nodes": diagnosis.get('top_nodes', []),
    }
    with open(out_dir / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(out_dir / 'diagnosis_summary.json', 'w', encoding='utf-8') as f:
        json.dump({
            'focus': focus_meta,
            'summary': diagnosis,
        }, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved GCAE embeddings to {out_dir}')


if __name__ == '__main__':
    main()
