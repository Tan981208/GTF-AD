# -*- coding: utf-8 -*-
"""
Train iTransformer reconstruction model, then feed encoder latents into HVAE
for density-based anomaly scoring.
"""

import argparse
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
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

from modules.Dataset import prepare_data, get_dataloader
from modules.HVAE import HierarchicalVAE, window_to_point_scores, load_point_labels, make_window_labels
from modules.ITransformerRecon import (
    ITransformerRecon,
    load_graph_matrix,
    generate_graph_from_data,
    load_feature_names_from_excel,
    SWAT_FILE_PATH,
    A6_FILE_PATH,
    SWAT_TRAIN_ROW_START,
    SWAT_TRAIN_ROW_END,
    SWAT_TEST_ROW_START,
    SWAT_FEATURE_COL_START,
    SWAT_FEATURE_COL_END,
    A6_TRAIN_ROW_START,
    A6_TRAIN_ROW_END,
    A6_TEST_ROW_START,
    A6_FEATURE_COL_START,
    A6_FEATURE_COL_END,
    SWAT_GAT_TRAIN,
    SWAT_GAT_TEST,
    SWAT_CAE_TRAIN,
    SWAT_CAE_TEST,
    A6_GAT_TRAIN,
    A6_GAT_TEST,
    A6_GAT_META,
    A6_CAE_TRAIN,
    A6_CAE_TEST,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(description='Time-Domain Generation Path Score')
    parser.add_argument('--dataset', choices=['swat', 'a6', 'custom'], default='swat')
    parser.add_argument('--file_path', type=str, default=SWAT_FILE_PATH)
    parser.add_argument('--train_row_start', type=int, default=SWAT_TRAIN_ROW_START)
    parser.add_argument('--train_row_end', type=int, default=SWAT_TRAIN_ROW_END)
    parser.add_argument('--test_row_start', type=int, default=SWAT_TEST_ROW_START)
    parser.add_argument('--feature_col_start', type=int, default=SWAT_FEATURE_COL_START)
    parser.add_argument('--feature_col_end', type=int, default=SWAT_FEATURE_COL_END)
    parser.add_argument('--remove_zero_var', action='store_true', default=True)

    parser.add_argument('--use_precomputed', action='store_true', default=True)
    parser.add_argument('--precomputed_source', choices=['gat', 'cae', 'graph', 'gcae', 'fusion_feature'], default='cae')
    parser.add_argument('--precomputed_train', type=str, default=SWAT_GAT_TRAIN)
    parser.add_argument('--precomputed_test', type=str, default=SWAT_GAT_TEST)
    parser.add_argument('--precomputed_meta', type=str, default='')

    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--nhead', type=int, default=4)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--kernel_size', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--graph_path', type=str, default='')
    parser.add_argument('--graph_gain', type=float, default=0.0)
    parser.add_argument('--graph_auto_threshold', type=float, default=0.4)
    parser.add_argument('--graph_auto_dir', type=str, default='work_dirs/itransformer_recon')

    parser.add_argument('--latent_pool', choices=['mean', 'flatten'], default='flatten')
    parser.add_argument('--temporal_seq_len', type=int, default=16)
    parser.add_argument('--temporal_d_model', type=int, default=128)
    parser.add_argument('--temporal_nhead', type=int, default=4)
    parser.add_argument('--temporal_depth', type=int, default=3)
    parser.add_argument('--temporal_epochs', type=int, default=50)
    parser.add_argument('--temporal_lr', type=float, default=1e-3)
    parser.add_argument('--temporal_batch', type=int, default=64)

    parser.add_argument('--hvae_hidden', type=int, default=64)
    parser.add_argument('--hvae_latent1', type=int, default=32)
    parser.add_argument('--hvae_latent2', type=int, default=16)
    parser.add_argument('--hvae_epochs', type=int, default=150)
    parser.add_argument('--hvae_lr', type=float, default=1e-3)
    parser.add_argument('--hvae_batch', type=int, default=64)

    parser.add_argument('--quantile', type=float, default=0.995)
    parser.add_argument('--point_agg', choices=['max', 'mean'], default='max')
    parser.add_argument('--work_dir', type=str, default='work_dirs/transformer_hvae')
    parser.add_argument('--latent_norm', action='store_true', default=True,
                        help='对 Transformer latent 逐通道归一化')
    parser.add_argument('--no_latent_norm', dest='latent_norm', action='store_false')
    parser.add_argument('--export_latents', action='store_true', default=True,
                        help='保存 Transformer encoder latent 到 work_dir')
    parser.add_argument('--no_export_latents', dest='export_latents', action='store_false')
    return parser.parse_args()


def pick_device(arg: str) -> str:
    if arg in {'cpu', 'cuda'}:
        if arg == 'cuda' and not torch.cuda.is_available():
            print('[Warn] CUDA ÃÂ¤ÃÂ¸ÃÂÃÂ¥ÃÂÃÂ¯ÃÂ§ÃÂÃÂ¨ÃÂ¯ÃÂ¼ÃÂÃÂ¨ÃÂÃÂªÃÂ¥ÃÂÃÂ¨ÃÂ¥ÃÂÃÂÃÂ¥ÃÂÃÂ CPU')
            return 'cpu'
        return arg
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def transformer_tokens(model: ITransformerRecon, x: torch.Tensor) -> torch.Tensor:
    tokens = model.temporal_encoder(x)
    tokens = model.transformer(tokens)
    graph_adj = getattr(model, 'graph_adj', None)
    graph_gain = getattr(model, 'graph_gain', 0.0)
    if graph_adj is not None and graph_gain > 0:
        neighbor = torch.einsum('ij,bjd->bid', graph_adj, tokens)
        tokens = tokens + graph_gain * neighbor
    return tokens


def collect_latents(model: ITransformerRecon, loader, device, pool: str) -> np.ndarray:
    model.eval()
    feats = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            tokens = transformer_tokens(model, x)  # [B,V,D]
            if pool == 'mean':
                lat = tokens.mean(dim=1)
            else:
                lat = tokens.reshape(tokens.size(0), -1)
            feats.append(lat.detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


class TemporalSequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, seq_len: int):
        self.features = np.asarray(features, dtype=np.float32)
        self.seq_len = int(seq_len)

    def __len__(self):
        return max(self.features.shape[0] - self.seq_len, 0)

    def __getitem__(self, idx):
        src = self.features[idx:idx + self.seq_len]
        tgt = self.features[idx + 1:idx + self.seq_len + 1]
        return torch.from_numpy(src), torch.from_numpy(tgt)


class TemporalSequenceTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int, nhead: int, depth: int,
                 dropout: float, max_len: int):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.start_token = nn.Parameter(torch.zeros(1, 1, input_dim))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=depth)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=depth)
        self.output_proj = nn.Linear(d_model, input_dim)
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.start_token, std=0.02)

    def forward(self, src: torch.Tensor):
        batch, steps, _ = src.shape
        pos = self.pos_embed[:, :steps, :]
        memory = self.encoder(self.input_proj(src) + pos)
        dec_in = torch.cat([self.start_token.expand(batch, 1, -1), src[:, :-1, :]], dim=1)
        dec = self.decoder(self.input_proj(dec_in) + pos, memory)
        pred = self.output_proj(dec)
        pooled = memory.mean(dim=1)
        return pred, pooled


def train_temporal_sequence_model(features: np.ndarray, args, device):
    dataset = TemporalSequenceDataset(features, args.temporal_seq_len)
    if len(dataset) == 0:
        raise RuntimeError('窗口序列数量为 0，请减小 temporal_seq_len 或检查数据长度。')
    model = TemporalSequenceTransformer(
        input_dim=features.shape[1],
        d_model=args.temporal_d_model,
        nhead=args.temporal_nhead,
        depth=args.temporal_depth,
        dropout=args.dropout,
        max_len=args.temporal_seq_len,
    ).to(device)
    loader = DataLoader(dataset, batch_size=args.temporal_batch, shuffle=True, drop_last=False)
    optimizer = optim.AdamW(model.parameters(), lr=args.temporal_lr)
    loss_fn = nn.MSELoss()
    for ep in range(1, args.temporal_epochs + 1):
        model.train()
        total, count = 0.0, 0
        for src, tgt in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            pred, _ = model(src)
            loss = loss_fn(pred, tgt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * src.size(0)
            count += src.size(0)
        print(f'[Temporal] Epoch {ep}/{args.temporal_epochs} - PredLoss: {total / max(count,1):.6f}')
    model.eval()
    return model


def collect_temporal_pooled_features(model: TemporalSequenceTransformer,
                                     features: np.ndarray,
                                     seq_len: int,
                                     batch_size: int,
                                     device: str):
    dataset = TemporalSequenceDataset(features, seq_len)
    if len(dataset) == 0:
        raise RuntimeError('窗口序列数量为 0，无法收集 temporal pooled features。')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    pooled_feats = []
    pred_errors = []
    with torch.no_grad():
        for src, tgt in loader:
            src = src.to(device)
            tgt = tgt.to(device)
            pred, pooled = model(src)
            err = F.mse_loss(pred, tgt, reduction='none').mean(dim=(1, 2))
            pooled_feats.append(pooled.detach().cpu().numpy())
            pred_errors.append(err.detach().cpu().numpy())
    return np.concatenate(pooled_feats, axis=0), np.concatenate(pred_errors, axis=0)


def make_sequence_labels(window_labels: np.ndarray, seq_len: int) -> np.ndarray:
    total = len(window_labels)
    count = max(total - seq_len, 0)
    out = np.zeros(count, dtype=np.int32)
    for i in range(count):
        out[i] = 1 if np.max(window_labels[i:i + seq_len + 1]) > 0 else 0
    return out


def span_scores_to_length(span_scores: np.ndarray, span_len: int, total_len: int, agg: str = 'max') -> np.ndarray:
    if total_len <= 0:
        return np.zeros(0, dtype=np.float32)
    if agg == 'max':
        values = np.full(total_len, -np.inf, dtype=np.float32)
        for i, score in enumerate(span_scores):
            end = min(i + span_len, total_len)
            values[i:end] = np.maximum(values[i:end], score)
        values[values == -np.inf] = 0.0
        return values
    sums = np.zeros(total_len, dtype=np.float64)
    cnts = np.zeros(total_len, dtype=np.int32)
    for i, score in enumerate(span_scores):
        end = min(i + span_len, total_len)
        sums[i:end] += score
        cnts[i:end] += 1
    return (sums / np.maximum(cnts, 1)).astype(np.float32)


def train_transformer(model, train_loader, device, epochs, lr):
    optimizer = optim.AdamW(model.parameters(), lr=lr)
    loss_fn = torch.nn.MSELoss()
    for ep in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            recon = model(x)
            loss = loss_fn(recon, x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        print(f'[Transformer] Epoch {ep}/{epochs} - Loss: {total / max(count,1):.6f}')


def train_hvae(latents: np.ndarray, args, device):
    input_dim = latents.shape[1]
    hvae = HierarchicalVAE(input_dim, args.hvae_hidden, args.hvae_latent1, args.hvae_latent2).to(device)
    dataset = TensorDataset(torch.tensor(latents, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=args.hvae_batch, shuffle=True, drop_last=False)
    optimizer = optim.Adam(hvae.parameters(), lr=args.hvae_lr)
    for ep in range(1, args.hvae_epochs + 1):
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
        print(f'[HVAE] Epoch {ep}/{args.hvae_epochs} - Loss: {total / max(count,1):.6f}')
    hvae.eval()
    return hvae


class LatentNormalizer:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.max_abs: np.ndarray | None = None

    def fit(self, latents: np.ndarray):
        if not self.enabled:
            return
        max_vals = np.max(np.abs(latents), axis=0)
        max_vals[max_vals < 1e-6] = 1.0
        self.max_abs = max_vals

    def transform(self, latents: np.ndarray) -> np.ndarray:
        if not self.enabled or self.max_abs is None:
            return latents
        return np.clip(latents / self.max_abs, -1.0, 1.0)

    def fit_transform(self, latents: np.ndarray) -> np.ndarray:
        self.fit(latents)
        return self.transform(latents)


def hv_score(hvae: HierarchicalVAE, latents: np.ndarray, device, normalizer: LatentNormalizer | None = None) -> np.ndarray:
    dataset = TensorDataset(torch.tensor(latents, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=512, shuffle=False)
    scores = []
    with torch.no_grad():
        for (z,) in loader:
            z = z.to(device)
            recon, mu1, logvar1, mu2, logvar2 = hvae(z)
            recon_loss = F.mse_loss(recon, z, reduction='none').mean(dim=1)
            kl1 = hvae.kl_loss(mu1, logvar1)
            kl2 = hvae.kl_loss(mu2, logvar2)
            per_sample = recon_loss + kl1 + kl2
            batch_scores = per_sample.detach().cpu().numpy()
            scores.append(batch_scores)
    return np.concatenate(scores, axis=0)


def evaluate_window_metrics(scores, labels, threshold=None, name='Test'):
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


def plot_point_series(point_scores, labels_point, title, path, threshold=None):
    xs = np.arange(len(point_scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores, color='#2c3e50', label='score')
    if labels_point is not None and len(labels_point) == len(point_scores):
        labels_point = np.array(labels_point) > 0
        if labels_point.any():
            padded = np.pad(labels_point.astype(int), (1, 1), constant_values=0)
            edges = np.diff(padded)
            starts = np.where(edges == 1)[0]
            ends = np.where(edges == -1)[0]
            for idx, (s, e) in enumerate(zip(starts, ends)):
                plt.axvspan(s, e, color='#e74c3c', alpha=0.18,
                            label='label=1' if idx == 0 else None)
    plt.title(title)
    plt.xlabel('Time Step')
    plt.ylabel('Score')
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    feature_names = None

    if args.dataset == 'a6':
        args.file_path = A6_FILE_PATH if args.file_path == SWAT_FILE_PATH else args.file_path
        args.train_row_start = A6_TRAIN_ROW_START if args.train_row_start == SWAT_TRAIN_ROW_START else args.train_row_start
        args.train_row_end = A6_TRAIN_ROW_END if args.train_row_end == SWAT_TRAIN_ROW_END else args.train_row_end
        args.test_row_start = A6_TEST_ROW_START if args.test_row_start == SWAT_TEST_ROW_START else args.test_row_start
        args.feature_col_start = A6_FEATURE_COL_START if args.feature_col_start == SWAT_FEATURE_COL_START else args.feature_col_start
        args.feature_col_end = A6_FEATURE_COL_END if args.feature_col_end == SWAT_FEATURE_COL_END else args.feature_col_end

    if args.use_precomputed:
        defaults = {
            'gat': (SWAT_GAT_TRAIN, SWAT_GAT_TEST),
            'cae': (SWAT_CAE_TRAIN, SWAT_CAE_TEST),
            'graph': ('swat_a6/work_dirs/a6/graph_cae/train_latents.npy',
                      'swat_a6/work_dirs/a6/graph_cae/test_latents.npy'),
            'gcae': ('work_dirs/gcae_features/train_gcae.npy',
                     'work_dirs/gcae_features/test_gcae.npy'),
        }
        for src_name, pair in defaults.items():
            other = defaults.get('cae' if src_name == 'gat' else 'gat', pair)
            if args.precomputed_source == src_name and args.precomputed_train == other[0] and args.precomputed_test == other[1]:
                args.precomputed_train, args.precomputed_test = pair
        if args.dataset == 'a6':
            overrides = {
                'gat': (A6_GAT_TRAIN, A6_GAT_TEST, A6_GAT_META),
                'cae': (A6_CAE_TRAIN, A6_CAE_TEST, ''),
                'graph': ('swat_a6/work_dirs/a6/graph_cae/train_latents.npy',
                          'swat_a6/work_dirs/a6/graph_cae/test_latents.npy',
                          'swat_a6/work_dirs/a6/graph_cae/meta.json'),
                'gcae': ('work_dirs/gcae_features/train_gcae.npy',
                         'work_dirs/gcae_features/test_gcae.npy',
                         'work_dirs/gcae_features/meta.json'),
            }
            override = overrides.get(args.precomputed_source)
            base = defaults.get(args.precomputed_source)
            if override and base and args.precomputed_train == base[0] and args.precomputed_test == base[1]:
                args.precomputed_train, args.precomputed_test = override[:2]
                if override[2] and not args.precomputed_meta:
                    args.precomputed_meta = override[2]
        elif args.precomputed_source == 'gcae' and not args.precomputed_meta and \
                args.precomputed_train == defaults['gcae'][0] and args.precomputed_test == defaults['gcae'][1]:
            args.precomputed_meta = 'work_dirs/gcae_features/meta.json'

    device = pick_device(args.device)
    print(f'[Device] ÃÂ¤ÃÂ½ÃÂ¿ÃÂ§ÃÂÃÂ¨ {device}')

    if args.use_precomputed and os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test):
        train_scaled = np.load(args.precomputed_train)
        test_scaled = np.load(args.precomputed_test)
        print(f"[Data] ÃÂ¨ÃÂ¯ÃÂ»ÃÂ¥ÃÂÃÂÃÂ©ÃÂ¢ÃÂÃÂ¨ÃÂ®ÃÂ¡ÃÂ§ÃÂ®ÃÂÃÂ§ÃÂÃÂ¹ÃÂ¥ÃÂ¾? {train_scaled.shape} / {test_scaled.shape}")
        if args.precomputed_meta and os.path.isfile(args.precomputed_meta):
            try:
                with open(args.precomputed_meta, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                tr_rows = int(meta.get('train_rows', 0) or 0)
                if tr_rows > 0:
                    args.train_row_end = args.train_row_start + tr_rows
                    args.test_row_start = args.train_row_start + tr_rows
                if meta.get('file_path'):
                    args.file_path = meta['file_path']
                cols = meta.get('columns')
                if isinstance(cols, list):
                    feature_names = [str(c) for c in cols]
                print(f"[Meta] ÃÂ¥ÃÂºÃÂÃÂ§ÃÂÃÂ¨ÃÂ©ÃÂ¢ÃÂÃÂ¨ÃÂ®ÃÂ¡ÃÂ§ÃÂ®ÃÂÃÂ¦ÃÂÃÂÃÂ¨ÃÂ¿? train_rows={tr_rows}, train_samples={meta.get('train_samples')}, file={args.file_path}")
            except Exception as exc:
                print(f'[Warn] ÃÂ¨ÃÂ¯ÃÂ»ÃÂ¥ÃÂÃÂ precomputed_meta ÃÂ¥ÃÂ¤ÃÂ±ÃÂ¨ÃÂ´ÃÂ¥ ({args.precomputed_meta}): {exc}')
    else:
        if not os.path.isfile(args.file_path):
            raise FileNotFoundError(
                f'Dataset file not found: {args.file_path}. '
                'Please download the dataset from its official source and pass the local path via --file_path.'
            )
        train_scaled, test_scaled = prepare_data(
            file_path=args.file_path,
            train_row_start=args.train_row_start,
            train_row_end=args.train_row_end,
            test_row_start=args.test_row_start,
            feature_col_start=args.feature_col_start,
            feature_col_end=args.feature_col_end,
            remove_zero_var=args.remove_zero_var,
        )
        feature_names = load_feature_names_from_excel(args.file_path, args.feature_col_start, args.feature_col_end)
        print(f"[Data] ÃÂ¤ÃÂ»?Excel ÃÂ¥ÃÂÃÂ ÃÂ¨ÃÂ½ÃÂ½ÃÂ§ÃÂÃÂ¹ÃÂ¥ÃÂ¾ÃÂ: {train_scaled.shape} / {test_scaled.shape}")

    if not os.path.isfile(args.file_path):
        raise FileNotFoundError(
            f'Label file not found: {args.file_path}. '
            'Please provide a local dataset file via --file_path for evaluation.'
        )

    num_vars = train_scaled.shape[1]
    if feature_names:
        if len(feature_names) > num_vars:
            feature_names = feature_names[:num_vars]
        elif len(feature_names) < num_vars:
            feature_names = feature_names + [f'feat_{i}' for i in range(len(feature_names), num_vars)]

    train_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                  seq_length=args.seq_length, data_type='train', shuffle=True)
    test_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                 seq_length=args.seq_length, data_type='test', shuffle=False)

    graph_tensor = None
    graph_path_used = None
    if args.graph_gain > 0:
        if args.graph_path:
            graph_tensor = load_graph_matrix(args.graph_path, train_scaled.shape[1], feature_names)
            graph_path_used = args.graph_path if graph_tensor is not None else None
        if graph_tensor is None:
            auto_path = generate_graph_from_data(train_scaled, feature_names, args.graph_auto_threshold,
                                                 args.graph_auto_dir, tag=Path(args.file_path).stem)
            graph_tensor = load_graph_matrix(auto_path, train_scaled.shape[1])
            graph_path_used = auto_path
        if graph_tensor is not None and graph_path_used:
            print(f'[Graph] Loaded adjacency from {graph_path_used} (gain={args.graph_gain})')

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

    train_transformer(model, train_loader, device, args.epochs, args.lr)

    train_window_feats = collect_latents(model, train_loader, device, args.latent_pool)
    test_window_feats = collect_latents(model, test_loader, device, args.latent_pool)

    normalizer = LatentNormalizer(args.latent_norm)
    train_window_feats = normalizer.fit_transform(train_window_feats)
    test_window_feats = normalizer.transform(test_window_feats)
    if args.export_latents:
        Path(args.work_dir).mkdir(parents=True, exist_ok=True)
        np.save(Path(args.work_dir) / 'train_window_features.npy', train_window_feats)
        np.save(Path(args.work_dir) / 'test_window_features.npy', test_window_feats)

    labels_train, labels_test = load_point_labels(
        args.file_path,
        train_slice=(args.train_row_start, args.train_row_end),
        test_slice=(args.test_row_start, None)
    )
    L = args.seq_length
    y_train_win = make_window_labels(labels_train, L)
    y_test_win = make_window_labels(labels_test, L)

    temporal_model = train_temporal_sequence_model(train_window_feats, args, device)
    train_temporal_feats, train_pred_errors = collect_temporal_pooled_features(
        temporal_model, train_window_feats, args.temporal_seq_len, args.temporal_batch, device
    )
    test_temporal_feats, test_pred_errors = collect_temporal_pooled_features(
        temporal_model, test_window_feats, args.temporal_seq_len, args.temporal_batch, device
    )
    if args.export_latents:
        np.save(Path(args.work_dir) / 'train_temporal_pooled.npy', train_temporal_feats)
        np.save(Path(args.work_dir) / 'test_temporal_pooled.npy', test_temporal_feats)
        np.save(Path(args.work_dir) / 'train_temporal_pred_errors.npy', train_pred_errors)
        np.save(Path(args.work_dir) / 'test_temporal_pred_errors.npy', test_pred_errors)

    hvae = train_hvae(train_temporal_feats, args, device)
    train_seq_scores = hv_score(hvae, train_temporal_feats, device, normalizer=None)
    test_seq_scores = hv_score(hvae, test_temporal_feats, device, normalizer=None)
    seq_thr = float(np.quantile(train_seq_scores, args.quantile))

    y_train_seq = make_sequence_labels(y_train_win, args.temporal_seq_len)
    y_test_seq = make_sequence_labels(y_test_win, args.temporal_seq_len)
    Wtr_seq = min(len(train_seq_scores), len(y_train_seq))
    Wte_seq = min(len(test_seq_scores), len(y_test_seq))
    train_seq_scores = train_seq_scores[:Wtr_seq]
    test_seq_scores = test_seq_scores[:Wte_seq]
    y_train_seq = y_train_seq[:Wtr_seq]
    y_test_seq = y_test_seq[:Wte_seq]

    span_len = args.temporal_seq_len + 1
    train_scores = span_scores_to_length(train_seq_scores, span_len, len(y_train_win), agg='max')
    test_scores = span_scores_to_length(test_seq_scores, span_len, len(y_test_win), agg='max')
    win_thr = float(np.quantile(train_scores, args.quantile))

    os.makedirs(args.work_dir, exist_ok=True)
    np.save(os.path.join(args.work_dir, 'transformer_hvae_train_scores.npy'), train_scores)
    np.save(os.path.join(args.work_dir, 'transformer_hvae_test_scores.npy'), test_scores)
    np.save(os.path.join(args.work_dir, 'transformer_hvae_train_seq_scores.npy'), train_seq_scores)
    np.save(os.path.join(args.work_dir, 'transformer_hvae_test_seq_scores.npy'), test_seq_scores)

    print('\n== Sequence metrics (Train/Test) ==')
    evaluate_window_metrics(train_seq_scores, y_train_seq, threshold=None, name='TrainSeq')
    evaluate_window_metrics(test_seq_scores, y_test_seq, threshold=seq_thr, name='TestSeq')

    print('\n== Window metrics (Train/Test) ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name='Train')
    evaluate_window_metrics(test_scores, y_test_win, threshold=win_thr, name='Test')

    point_scores = window_to_point_scores(test_scores, L, agg=args.point_agg)
    point_labels = labels_test[:len(point_scores)] if len(labels_test) >= len(point_scores) else None
    np.save(os.path.join(args.work_dir, 'transformer_hvae_point_scores.npy'), point_scores)
    if point_labels is not None:
        np.save(os.path.join(args.work_dir, 'transformer_hvae_point_labels.npy'), point_labels)
    plot_path = os.path.join(args.work_dir, f'transformer_hvae_point_scores_{args.point_agg}.png')
    plot_point_series(point_scores, point_labels,
                      title='Time-Domain Generation Path Score', path=plot_path,
                      threshold=win_thr)
    print(f'[Plot] ÃÂ¤ÃÂ¿ÃÂÃÂ¥ÃÂ­ÃÂÃÂ§ÃÂÃÂ¹ÃÂ§ÃÂºÃÂ§ÃÂ¦ÃÂÃÂ²ÃÂ§ÃÂºÃÂ¿: {plot_path}')


if __name__ == '__main__':
    main()

