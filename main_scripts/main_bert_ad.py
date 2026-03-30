# -*- coding: utf-8 -*-
import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

from modules.Dataset import get_dataloader, prepare_data


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # [max_len,1,d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor):
        # x: [S,B,E]
        S = x.size(0)
        return x + self.pe[:S]


class BERTAD(nn.Module):
    """Encoder-only Transformer for masked reconstruction (BERT-style).
    x: [B,C,L] -> embed -> add pos -> TransformerEncoder -> out head -> x_hat [B,C,L]
    Masking handled in embedding space with a learnable mask token.
    """
    def __init__(self, in_channels: int, d_model: int = 128, nhead: int = 8,
                 enc_layers: int = 6, dim_ffn: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_proj = nn.Conv1d(in_channels, d_model, kernel_size=1)
        self.pos_enc = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                               dim_feedforward=dim_ffn, dropout=dropout, batch_first=False)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        self.out_proj = nn.Conv1d(d_model, in_channels, kernel_size=1)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.mask_token, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, mask_bool: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B,C,L], mask_bool: [B,1,L] (True means masked)
        emb = self.in_proj(x).contiguous()  # [B,E,L]
        if mask_bool is not None:
            mt = self.mask_token.view(1, -1, 1)  # [1,E,1]
            emb = emb * (~mask_bool) + mt * mask_bool
        feats = emb.permute(2, 0, 1)  # [L,B,E]
        feats = self.pos_enc(feats)
        mem = self.encoder(feats)  # [L,B,E]
        dec = mem.permute(1, 2, 0)  # [B,E,L]
        x_hat = self.out_proj(dec)  # [B,C,L]
        return x_hat


def random_mask(B: int, L: int, ratio: float, span_len: int = 1, device: str = 'cpu') -> torch.Tensor:
    """Generate boolean mask [B,1,L]. If span_len>1, use span masking.
    Ensure at least one masked position per sequence when ratio>0.
    """
    mask = torch.zeros(B, L, dtype=torch.bool, device=device)
    if ratio <= 0:
        return mask.unsqueeze(1)
    m = max(1, int(L * ratio / max(span_len, 1)))
    for b in range(B):
        idx = torch.randperm(L - span_len + 1, device=device)[:m]
        for s in idx:
            mask[b, s:s + span_len] = True
    return mask[:, None, :]


def window_to_point_scores_full(window_scores: np.ndarray, L: int, agg: str = 'max') -> np.ndarray:
    W = len(window_scores)
    T = W + L - 1
    if agg == 'max':
        pts = np.full(T, -np.inf, dtype=np.float32)
        for i, s in enumerate(window_scores):
            pts[i:i+L] = np.maximum(pts[i:i+L], s)
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros(T, dtype=np.float64)
        cnts = np.zeros(T, dtype=np.int32)
        for i, s in enumerate(window_scores):
            sums[i:i+L] += s
            cnts[i:i+L] += 1
        pts = (sums / np.maximum(cnts, 1)).astype(np.float32)
    return pts


def window_to_point_scores_future(window_scores: np.ndarray, L: int, past_len: int, agg: str = 'max') -> np.ndarray:
    W = len(window_scores)
    T = W + L - 1
    if agg == 'max':
        pts = np.full(T, -np.inf, dtype=np.float32)
        for i, s in enumerate(window_scores):
            a, b = i + past_len, i + L
            pts[a:b] = np.maximum(pts[a:b], s)
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros(T, dtype=np.float64)
        cnts = np.zeros(T, dtype=np.int32)
        for i, s in enumerate(window_scores):
            a, b = i + past_len, i + L
            sums[a:b] += s
            cnts[a:b] += 1
        pts = (sums / np.maximum(cnts, 1)).astype(np.float32)
    return pts


def plot_point_series_with_labels(point_scores: np.ndarray, labels_point: np.ndarray,
                                  title: str, path: str, threshold: float | None = None,
                                  max_points: int = 20000):
    N = len(point_scores)
    labels_point = labels_point[:N]
    x = np.arange(N)
    ps = point_scores
    if N > max_points:
        step = int(np.ceil(N / max_points))
        x = x[::step]
        ps = ps[::step]
        labels_point = labels_point[::step]
    plt.figure(figsize=(14, 4))
    plt.plot(x, ps, linewidth=0.8, color='#4e79a7', label='Point-wise score')
    anom = labels_point == 1
    if np.any(anom):
        plt.scatter(x[anom], ps[anom], s=6, c='#e15759', alpha=0.6, label='Label=1')
    if threshold is not None:
        plt.axhline(threshold, color='red', linestyle='--', linewidth=1.0, label='Threshold (window)')
    plt.xlabel('Time index (test)')
    plt.ylabel('Point-wise score')
    plt.title(title)
    plt.legend(loc='upper right')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f'Saved: {path}')


def evaluate_window_metrics(scores, labels, threshold=None, name='Test'):
    try:
        roc_auc = roc_auc_score(labels, scores)
    except Exception:
        roc_auc = float('nan')
    try:
        ap = average_precision_score(labels, scores)
    except Exception:
        ap = float('nan')
    print(f'{name} window-level ROC-AUC: {roc_auc:.6f}')
    print(f'{name} window-level PR-AUC : {ap:.6f}')
    if threshold is not None:
        preds = (scores >= threshold).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        print(f'{name} @threshold={threshold:.6f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}')
    return roc_auc, ap


def load_point_labels(file_path, train_slice, test_slice):
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice
    s2, e2 = test_slice
    y_train = y_all[s1:e1]
    y_test = y_all[s2:e2]
    return y_train, y_test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['recon', 'predict'], default='predict', help='BERT-AD mode')
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--enc_layers', type=int, default=6)
    parser.add_argument('--ffn_dim', type=int, default=256)
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=8000)
    parser.add_argument('--test_row_start', type=int, default=8000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--past_ratio', type=float, default=0.5, help='predict mode: fraction of past within L')

    parser.add_argument('--mask_ratio', type=float, default=0.2, help='training random mask ratio')
    parser.add_argument('--span_len', type=int, default=1, help='training span length for masking')

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--score_agg', choices=['mean', 'max', 'topk'], default='topk')
    parser.add_argument('--topk_ratio', type=float, default=0.1)

    args = parser.parse_args()

    set_seed(args.seed)

    def pick_device(arg):
        if arg == 'cpu':
            return 'cpu'
        if arg == 'cuda':
            return 'cuda' if torch.cuda.is_available() else 'cpu'
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        if dev == 'cuda':
            try:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                _ = torch.zeros(1, device='cuda')
            except Exception as e:
                print(f'[Warn] CUDA not usable ({e}); falling back to CPU.')
                dev = 'cpu'
        return dev

    device = pick_device(args.device)
    os.makedirs('work_dirs', exist_ok=True)

    # 数据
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
    orig_feat = args.feature_col_end - args.feature_col_start
    eff_feat = int(train_scaled.shape[1])
    print(f"[Data] effective features: {eff_feat} / {orig_feat} (removed {orig_feat - eff_feat} zero-variance cols)")
    train_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                  seq_length=args.seq_length, data_type='train')
    test_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size,
                                 seq_length=args.seq_length, data_type='test')

    # 模型
    sample_batch = next(iter(train_loader))[0]
    in_channels = sample_batch.shape[1]
    net = BERTAD(in_channels, d_model=args.d_model, nhead=args.nhead,
                 enc_layers=args.enc_layers, dim_ffn=args.ffn_dim, dropout=args.dropout).to(device)
    optim_ = optim.AdamW(net.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss(reduction='sum')  # sum over masked positions; normalize by count

    # 训练（随机/Span 掩码，仅在掩码处计算损失）
    for ep in range(1, args.epochs + 1):
        net.train()
        total, count = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            B, C, L = x.shape
            m = random_mask(B, L, ratio=args.mask_ratio, span_len=max(1, int(args.span_len)), device=device)  # [B,1,L]
            x_hat = net(x, m)
            diff2 = (x_hat - x).pow(2) * m  # only masked positions
            denom = m.sum() * C
            denom = denom.clamp(min=1)
            loss = diff2.sum() / denom
            optim_.zero_grad()
            loss.backward()
            optim_.step()
            total += loss.item() * B
            count += B
        print(f'Epoch {ep}/{args.epochs} - Loss: {total/max(count,1):.6f}')

    # 评分
    def scores_recon(loader):
        net.eval()
        all_scores = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                x_hat = net(x, None)
                err = (x - x_hat).pow(2)
                if args.score_agg == 'topk':
                    vals = err.flatten(start_dim=1)
                    k = max(1, int(vals.size(1) * float(args.topk_ratio)))
                    topk_vals, _ = torch.topk(vals, k=k, dim=1)
                    s = topk_vals.mean(dim=1)
                elif args.score_agg == 'max':
                    s = err.max(dim=2).values.max(dim=1).values
                else:
                    s = err.mean(dim=(1, 2))
                all_scores.append(s.detach().cpu().numpy())
        return np.concatenate(all_scores, axis=0)

    def scores_predict(loader, past_ratio: float):
        net.eval()
        all_scores = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                B, C, L = x.shape
                past_len = max(1, int(L * float(past_ratio)))
                # mask only future span
                m = torch.zeros(B, 1, L, dtype=torch.bool, device=device)
                m[:, :, past_len:] = True
                x_hat = net(x, m)
                err = (x_hat - x).pow(2)[:, :, past_len:]
                if args.score_agg == 'topk':
                    vals = err.flatten(start_dim=1)
                    k = max(1, int(vals.size(1) * float(args.topk_ratio)))
                    topk_vals, _ = torch.topk(vals, k=k, dim=1)
                    s = topk_vals.mean(dim=1)
                elif args.score_agg == 'max':
                    s = err.max(dim=2).values.max(dim=1).values
                else:
                    s = err.mean(dim=(1, 2))
                all_scores.append(s.detach().cpu().numpy())
        return np.concatenate(all_scores, axis=0)

    if args.mode == 'recon':
        train_scores = scores_recon(train_loader)
        test_scores = scores_recon(test_loader)
    else:
        train_scores = scores_predict(train_loader, past_ratio=args.past_ratio)
        test_scores = scores_predict(test_loader, past_ratio=args.past_ratio)

    # 阈值与评估
    thr = float(np.quantile(train_scores, 0.99))
    y_train_point, y_test_point = load_point_labels(
        args.file_path,
        train_slice=(args.train_row_start, args.train_row_end),
        test_slice=(args.test_row_start, None)
    )
    L = args.seq_length
    past_len = max(1, int(L * float(args.past_ratio)))
    if args.mode == 'recon':
        y_train_win = make_window_labels(y_train_point, L)
        y_test_win = make_window_labels(y_test_point, L)
    else:
        y_train_win = make_future_window_labels(y_train_point, L, past_len)
        y_test_win = make_future_window_labels(y_test_point, L, past_len)

    # 对齐
    Wtr = min(len(train_scores), len(y_train_win))
    Wte = min(len(test_scores), len(y_test_win))
    train_scores = train_scores[:Wtr]
    test_scores = test_scores[:Wte]
    y_train_win = y_train_win[:Wtr]
    y_test_win = y_test_win[:Wte]

    print('\n== Window-level metrics ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name=f'Train-{args.mode}')
    evaluate_window_metrics(test_scores, y_test_win, threshold=thr, name=f'Test-{args.mode}')

    # 点级可视化
    if args.mode == 'recon':
        pts_test = window_to_point_scores_full(test_scores, L, agg='max')
        plot_point_series_with_labels(pts_test, y_test_point,
                                      title='BERT-AD (Reconstruction) point-wise score (Test)',
                                      path='work_dirs/bert_recon_test_point_scores.png',
                                      threshold=thr)
    else:
        pts_test = window_to_point_scores_future(test_scores, L, past_len=past_len, agg='max')
        plot_point_series_with_labels(pts_test, y_test_point,
                                      title='BERT-AD (Predictive span-mask) point-wise score (Test)',
                                      path='work_dirs/bert_predict_test_point_scores.png',
                                      threshold=thr)

    print('Done.')


def make_window_labels(point_labels, L):
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i+L]) > 0 else 0
    return y


def make_future_window_labels(point_labels, L, past_len):
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        s = i + past_len
        e = i + L
        y[i] = 1 if np.max(point_labels[s:e]) > 0 else 0
    return y


if __name__ == '__main__':
    main()
