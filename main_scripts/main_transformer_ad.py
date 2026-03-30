# -*- coding: utf-8 -*-
import os
import argparse
import math
import json
from pathlib import Path
from pickle import FALSE

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from sklearn.mixture import GaussianMixture

from modules.Dataset import get_dataloader, prepare_data

try:
    from numpy.core._exceptions import _ArrayMemoryError as ArrayMemoryError
except Exception:  # pragma: no cover
    ArrayMemoryError = MemoryError


class ChannelNormalizer:
    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.max_abs: torch.Tensor | None = None

    def update(self, err: torch.Tensor):
        if not self.enabled:
            return
        max_vals = err.detach().abs().amax(dim=2).amax(dim=0)  # [C]
        if self.max_abs is None:
            self.max_abs = max_vals
        else:
            if self.max_abs.device != max_vals.device:
                self.max_abs = self.max_abs.to(max_vals.device)
            self.max_abs = torch.maximum(self.max_abs, max_vals)

    def finalize(self):
        if not self.enabled:
            return
        if self.max_abs is None:
            self.max_abs = torch.ones(1)

    def apply(self, err: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.max_abs is None:
            return err
        scale = torch.clamp(self.max_abs, min=1e-6).to(err.device).view(1, -1, 1)
        normed = err / scale
        return torch.clamp(normed, 0.0, 1.0)


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_with_memmap(path: str, prefer_memmap: bool = False):
    if prefer_memmap:
        arr = np.load(path, mmap_mode='r')
        return arr, True
    try:
        arr = np.load(path)
        return arr, isinstance(arr, np.memmap)
    except (MemoryError, ArrayMemoryError):
        print(f"[Warn] 无法直接加载 {path}，改用 memmap")
        arr = np.load(path, mmap_mode='r')
        return arr, True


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
        x = x + self.pe[:S]
        return x


class TransformerTS(nn.Module):
    def __init__(self, in_channels: int, d_model: int = 128, nhead: int = 8,
                 enc_layers: int = 4, dec_layers: int = 2, dim_feedforward: int = 256, dropout: float = 0.1,
                 use_causal: bool = True):
        super().__init__()
        self.in_proj = nn.Conv1d(in_channels, d_model, kernel_size=1)
        self.pos_enc = PositionalEncoding(d_model)
        self.use_causal = use_causal
        # 用于自回归时将已生成的连续值映射到解码器特征空间
        self.tgt_in = nn.Conv1d(in_channels, d_model, kernel_size=1)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=False)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=enc_layers)

        # decoder for predictive mode
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead,
                                                   dim_feedforward=dim_feedforward, dropout=dropout, batch_first=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers)

        self.out_proj = nn.Conv1d(d_model, in_channels, kernel_size=1)

    def encode(self, x: torch.Tensor):
        # x: [B,C,L] -> feats: [L,B,E]
        feats = self.in_proj(x).contiguous()  # [B,E,L]
        feats = feats.permute(2, 0, 1)  # [L,B,E]
        feats = self.pos_enc(feats)
        mem = self.encoder(feats)  # [L,B,E]
        return mem

    def reconstruct(self, x: torch.Tensor):
        # x: [B,C,L] -> x_hat: [B,C,L]
        mem = self.encode(x)  # [L,B,E]
        dec = mem  # 直接用编码结果作为解码序列
        dec = dec.permute(1, 2, 0)  # [B,E,L]
        x_hat = self.out_proj(dec)  # [B,C,L]
        return x_hat

    def predict_future(self, x_past: torch.Tensor, future_len: int, use_causal: bool | None = None):
        # x_past: [B,C,Lp] -> y_hat: [B,C,Lf]
        mem = self.encode(x_past)  # [Lp,B,E]
        # 构造零起点的解码输入（仅位置信息）
        B = x_past.size(0)
        E = mem.size(2)
        tgt = torch.zeros(future_len, B, E, device=x_past.device)
        tgt = self.pos_enc(tgt)
        # 因果mask：禁止解码器自注意力看到未来
        if use_causal is None:
            use_causal = self.use_causal
        tgt_mask = None
        if use_causal:
            # 上三角为 -inf（不可见）
            tgt_mask = torch.triu(
                torch.full((future_len, future_len), float('-inf'), device=x_past.device),
                diagonal=1
            )
        dec = self.decoder(tgt=tgt, memory=mem, tgt_mask=tgt_mask)  # [Lf,B,E]
        dec = dec.permute(1, 2, 0)  # [B,E,Lf]
        y_hat = self.out_proj(dec)  # [B,C,Lf]
        return y_hat

    def predict_future_ar(self, x_past: torch.Tensor, future_len: int, y_truth: torch.Tensor | None = None,
                           teacher_forcing: bool = False, use_causal: bool | None = None):
        """
        自回归逐步预测未来：每次只解出当前步，输入为已生成的历史（或真值，用于teacher forcing）。
        返回 y_hat: [B,C,Lf]
        """
        mem = self.encode(x_past)  # [Lp,B,E]
        B = x_past.size(0)
        E = mem.size(2)
        if use_causal is None:
            use_causal = self.use_causal
        preds = []
            # prev sequence will be built from predictions
        for t in range(1, future_len + 1):
            # 构造解码器输入：前 t-1 步的嵌入 + 第 t 步的查询位（零向量，仅位置信息）
            if t > 1:
                if teacher_forcing and (y_truth is not None):
                    prev_seq = y_truth[:, :, :t-1]
                else:
                    prev_seq = torch.cat(preds, dim=2)  # [B,C,t-1]
                emb_prev = self.tgt_in(prev_seq).contiguous()  # [B,E,t-1]
                emb_prev = emb_prev.permute(2, 0, 1)  # [t-1,B,E]
                emb_prev = self.pos_enc(emb_prev)
                query = torch.zeros(1, B, E, device=x_past.device)
                query = self.pos_enc(query)
                tgt = torch.cat([emb_prev, query], dim=0)  # [t,B,E]
            else:
                tgt = torch.zeros(1, B, E, device=x_past.device)
                tgt = self.pos_enc(tgt)  # [1,B,E]
            tgt_mask = None
            if use_causal:
                tgt_mask = torch.triu(
                    torch.full((t, t), float('-inf'), device=x_past.device), diagonal=1
                )
            dec = self.decoder(tgt=tgt, memory=mem, tgt_mask=tgt_mask)  # [t,B,E]
            last = dec[-1].unsqueeze(0)  # [1,B,E]
            last = last.permute(1, 2, 0)  # [B,E,1]
            y_step = self.out_proj(last)  # [B,C,1]
            preds.append(y_step)
        y_hat = torch.cat(preds, dim=2)  # [B,C,Lf]
        return y_hat

    def predict_future_head(self, x_past: torch.Tensor, future_len: int):
        """
        Encoder-only 并行预测头：不使用 Decoder。对 past 的编码进行池化，注入到未来位置嵌入上，再通过输出头生成未来序列。
        """
        mem = self.encode(x_past)  # [Lp,B,E]
        g = mem.mean(dim=0)        # [B,E]
        B, E = g.shape
        q = torch.zeros(future_len, B, E, device=x_past.device)  # [Lf,B,E]
        q = self.pos_enc(q)
        q = q + g.unsqueeze(0)
        dec = q.permute(1, 2, 0)   # [B,E,Lf]
        y_hat = self.out_proj(dec) # [B,C,Lf]
        return y_hat


class ConditionalAffineCoupling(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int, mlp_layers: int, mask: torch.Tensor):
        super().__init__()
        self.dim = dim
        self.register_buffer('mask', mask)
        layers = []
        input_dim = dim + cond_dim
        current_dim = input_dim
        for _ in range(max(1, mlp_layers - 1)):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.ReLU())
            current_dim = hidden_dim
        layers.append(nn.Linear(current_dim, dim * 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        mask = self.mask
        x_masked = x * mask
        h = torch.cat([x_masked, cond], dim=1)
        shift, log_scale = self.net(h).chunk(2, dim=1)
        log_scale = torch.tanh(log_scale)
        y = x_masked + (1 - mask) * (x * torch.exp(log_scale) + shift)
        log_det = ((1 - mask) * log_scale).sum(dim=1)
        return y, log_det


class ConditionalRealNVP(nn.Module):
    def __init__(self, dim: int, cond_dim: int, hidden_dim: int = 128, num_layers: int = 4, mlp_layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            mask = self._make_mask(dim, parity=i % 2)
            layer = ConditionalAffineCoupling(dim, cond_dim, hidden_dim, mlp_layers, mask)
            self.layers.append(layer)

    @staticmethod
    def _make_mask(dim: int, parity: int):
        mask = torch.zeros(dim)
        mask[parity::2] = 1.0
        return mask

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        log_det = torch.zeros(x.size(0), device=x.device)
        z = x
        for layer in self.layers:
            z, ld = layer(z, cond)
            log_det = log_det + ld
        return z, log_det

    def log_prob(self, x: torch.Tensor, cond: torch.Tensor):
        z, log_det = self.forward(x, cond)
        log_base = -0.5 * (z.pow(2) + math.log(2 * math.pi))
        log_base = log_base.sum(dim=1)
        return log_base + log_det


def extract_error_features(err: torch.Tensor) -> torch.Tensor:
    """Channel-level residual summaries for density estimation."""
    mean_feat = err.mean(dim=2)
    max_feat = err.max(dim=2).values
    return torch.cat([mean_feat, max_feat], dim=1)


def extract_context_features(x: torch.Tensor) -> torch.Tensor:
    """Use per-channel average as conditioning signal."""
    return x.mean(dim=2)


class ResidualScorer:
    def __init__(self,
                 method: str,
                 score_agg: str,
                 topk_ratio: float,
                 feature_dim: int,
                 context_dim: int,
                 device: str,
                 gmm_components: int = 5,
                 gmm_covariance: str = 'full',
                 gmm_max_iter: int = 200,
                 cnf_hidden: int = 128,
                 cnf_layers: int = 4,
                 cnf_mlp_layers: int = 2,
                 cnf_epochs: int = 20,
                 cnf_lr: float = 1e-3,
                 cnf_batch_size: int = 256):
        self.method = method
        self.score_agg = score_agg
        self.topk_ratio = topk_ratio
        self.feature_dim = feature_dim
        self.context_dim = context_dim
        self.device = device

        self.requires_model = method in {'gmm', 'cnf'}
        self.gmm_components = gmm_components
        self.gmm_covariance = gmm_covariance
        self.gmm_max_iter = gmm_max_iter
        self.cnf_hidden = cnf_hidden
        self.cnf_layers = cnf_layers
        self.cnf_mlp_layers = cnf_mlp_layers
        self.cnf_epochs = cnf_epochs
        self.cnf_lr = cnf_lr
        self.cnf_batch_size = cnf_batch_size

        self.train_features: list[torch.Tensor] | None = [] if self.requires_model else None
        self.train_contexts: list[torch.Tensor] | None = [] if self.requires_model else None
        self.feature_mean: torch.Tensor | None = None
        self.feature_std: torch.Tensor | None = None
        self.gmm: GaussianMixture | None = None
        self.flow: ConditionalRealNVP | None = None
        self.cached_train_scores: np.ndarray | None = None

    def collect_batch(self, err: torch.Tensor, context: torch.Tensor):
        if not self.requires_model:
            return
        feat = extract_error_features(err).detach().cpu()
        ctx = extract_context_features(context).detach().cpu()
        self.train_features.append(feat)
        self.train_contexts.append(ctx)

    def finalize_density(self) -> np.ndarray:
        if not self.requires_model:
            raise RuntimeError('finalize_density called without density requirement.')
        if not self.train_features:
            self.cached_train_scores = np.array([])
            return self.cached_train_scores
        feats = torch.cat(self.train_features, dim=0)
        ctxs = torch.cat(self.train_contexts, dim=0)
        self.feature_mean = feats.mean(dim=0, keepdim=True)
        self.feature_std = torch.clamp(feats.std(dim=0, keepdim=True), min=1e-6)

        if self.method == 'gmm':
            data = self._normalize(feats).numpy()
            self.gmm = GaussianMixture(
                n_components=self.gmm_components,
                covariance_type=self.gmm_covariance,
                max_iter=self.gmm_max_iter,
                reg_covar=1e-4
            )
            self.gmm.fit(data)
            self.cached_train_scores = (-self.gmm.score_samples(data)).astype(np.float64)
        else:
            normed = self._normalize(feats).to(self.device)
            ctxs = ctxs.to(self.device)
            self.flow = ConditionalRealNVP(
                dim=self.feature_dim,
                cond_dim=self.context_dim,
                hidden_dim=self.cnf_hidden,
                num_layers=self.cnf_layers,
                mlp_layers=self.cnf_mlp_layers
            ).to(self.device)
            self._train_flow(normed, ctxs)
            self.flow.eval()
            with torch.no_grad():
                neg_log_lik = -self.flow.log_prob(normed, ctxs)
            self.cached_train_scores = neg_log_lik.detach().cpu().numpy()

        self.train_features = None
        self.train_contexts = None
        return self.cached_train_scores

    def score_batch(self, err: torch.Tensor, context: torch.Tensor) -> np.ndarray:
        if self.method == 'mse':
            return self._aggregate_mse(err)
        feat = extract_error_features(err).detach().cpu()
        ctx = extract_context_features(context).detach().cpu()
        return self._score_density(feat, ctx)

    def get_cached_train_scores(self) -> np.ndarray:
        if self.cached_train_scores is None:
            raise RuntimeError('Density model is not yet fit.')
        return self.cached_train_scores

    def _aggregate_mse(self, err: torch.Tensor) -> np.ndarray:
        if self.score_agg == 'topk':
            vals = err.flatten(start_dim=1)
            k = max(1, int(vals.size(1) * float(self.topk_ratio)))
            topk_vals, _ = torch.topk(vals, k=k, dim=1)
            score = topk_vals.mean(dim=1)
        elif self.score_agg == 'max':
            score = err.max(dim=2).values.max(dim=1).values
        else:
            score = err.mean(dim=(1, 2))
        return score.detach().cpu().numpy()

    def _normalize(self, feats: torch.Tensor) -> torch.Tensor:
        if self.feature_mean is None or self.feature_std is None:
            return feats
        return (feats - self.feature_mean) / self.feature_std

    def _score_density(self, feats: torch.Tensor, ctx: torch.Tensor) -> np.ndarray:
        normed = self._normalize(feats)
        if self.method == 'gmm':
            data = normed.numpy()
            return (-self.gmm.score_samples(data)).astype(np.float64)
        feats_dev = normed.to(self.device)
        ctx_dev = ctx.to(self.device)
        with torch.no_grad():
            neg_log_lik = -self.flow.log_prob(feats_dev, ctx_dev)
        return neg_log_lik.detach().cpu().numpy()

    def _train_flow(self, feats: torch.Tensor, ctxs: torch.Tensor):
        dataset = TensorDataset(feats, ctxs)
        if len(dataset) == 0:
            return
        batch_size = min(self.cnf_batch_size, len(dataset))
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        optimizer = optim.Adam(self.flow.parameters(), lr=self.cnf_lr)
        for ep in range(self.cnf_epochs):
            total, count = 0.0, 0
            for feat_batch, ctx_batch in loader:
                optimizer.zero_grad()
                log_prob = self.flow.log_prob(feat_batch, ctx_batch)
                loss = -log_prob.mean()
                loss.backward()
                clip_grad_norm_(self.flow.parameters(), 5.0)
                optimizer.step()
                total += loss.item() * feat_batch.size(0)
                count += feat_batch.size(0)
            print(f'[CNF] Epoch {ep + 1}/{self.cnf_epochs} - loss: {total / max(count, 1):.6f}')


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
            a = i + past_len
            b = i + L
            pts[a:b] = np.maximum(pts[a:b], s)
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros(T, dtype=np.float64)
        cnts = np.zeros(T, dtype=np.int32)
        for i, s in enumerate(window_scores):
            a = i + past_len
            b = i + L
            sums[a:b] += s
            cnts[a:b] += 1
        pts = (sums / np.maximum(cnts, 1)).astype(np.float32)
    return pts


def channel_window_to_point_scores(channel_window_scores: np.ndarray | None,
                                   L: int,
                                   mode: str,
                                   past_len: int,
                                   agg: str = 'max') -> np.ndarray | None:
    if channel_window_scores is None or len(channel_window_scores) == 0:
        return None
    W, C = channel_window_scores.shape
    T = W + L - 1
    shift = 0 if mode == 'recon' else past_len
    if agg == 'max':
        pts = np.full((T, C), -np.inf, dtype=np.float32)
        for idx in range(W):
            s = idx + shift
            e = idx + L
            if s >= e:
                continue
            pts[s:e] = np.maximum(pts[s:e], channel_window_scores[idx])
        pts[pts == -np.inf] = 0.0
    else:
        sums = np.zeros((T, C), dtype=np.float64)
        cnts = np.zeros((T, C), dtype=np.int32)
        for idx in range(W):
            s = idx + shift
            e = idx + L
            if s >= e:
                continue
            sums[s:e] += channel_window_scores[idx]
            cnts[s:e] += 1
        pts = (sums / np.maximum(cnts, 1)).astype(np.float32)
    return pts


def resolve_feature_names(args, eff_feat: int) -> list[str]:
    names: list[str] = []
    if getattr(args, 'precomputed_meta', None) and os.path.isfile(args.precomputed_meta):
        try:
            with open(args.precomputed_meta, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            columns = meta.get('columns')
            if isinstance(columns, list) and len(columns) >= eff_feat:
                names = [str(c) for c in columns]
            elif isinstance(columns, list):
                names = [str(c) for c in columns]
        except Exception:
            names = []
    if not names:
        try:
            df_head = pd.read_excel(args.file_path, nrows=1)
            names = df_head.columns.tolist()[args.feature_col_start:args.feature_col_end]
        except Exception:
            names = []
    zero_path = Path('work_dirs/zero_var_dropped.txt')
    if zero_path.is_file():
        try:
            dropped = {
                line.strip()
                for line in zero_path.read_text(encoding='utf-8').splitlines()
                if line.strip()
            }
            if dropped:
                names = [n for n in names if n not in dropped]
        except Exception:
            pass
    if len(names) < eff_feat:
        for i in range(len(names), eff_feat):
            names.append(f'feat_{i}')
    return names[:eff_feat]


def plot_channel_heatmap(channel_point_scores: np.ndarray | None,
                         labels_point: np.ndarray,
                         channel_names: list[str],
                         path: str):
    if channel_point_scores is None or channel_point_scores.size == 0:
        return
    T = min(channel_point_scores.shape[0], len(labels_point))
    data = channel_point_scores[:T].T  # [C, T]
    labels = labels_point[:T]
    fig_h = max(5.0, min(12.0, data.shape[0] * 0.25))
    fig_w = max(8.0, min(18.0, T * 0.01 + 6.0))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(data, aspect='auto', origin='lower', cmap='magma')
    ax.set_xlabel('Time index')
    ax.set_ylabel('Channel')
    ax.set_title('Per-channel point reconstruction error')
    if channel_names:
        step = max(1, data.shape[0] // 30)
        yticks = np.arange(0, data.shape[0], step)
        ax.set_yticks(yticks)
        ax.set_yticklabels([channel_names[i] if i < len(channel_names) else f'ch_{i}' for i in yticks])
    anom_idx = np.where(labels == 1)[0]
    if anom_idx.size > 0:
        for idx in anom_idx:
            ax.axvline(idx, color='#00ffff', linewidth=0.4, alpha=0.4)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02, label='Error')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f'[Per-Sensor] Saved heatmap to {path}')


def _safe_name(name: str, fallback: str) -> str:
    safe = ''.join(ch if ch.isalnum() or ch in ('-', '_') else '_' for ch in name).strip('_')
    return safe if safe else fallback


def plot_channel_series(channel_point_scores: np.ndarray | None,
                        labels_point: np.ndarray,
                        channel_names: list[str],
                        thresholds: np.ndarray | None,
                        out_dir: Path,
                        max_plots: int = 0):
    if channel_point_scores is None or channel_point_scores.size == 0:
        return
    T = min(channel_point_scores.shape[0], len(labels_point))
    arr = channel_point_scores[:T]
    labels = labels_point[:T]
    num_channels = arr.shape[1]
    idx_order = np.arange(num_channels)
    if max_plots > 0 and max_plots < num_channels:
        order = np.argsort(-arr.max(axis=0))
        idx_order = order[:max_plots]
    out_dir.mkdir(parents=True, exist_ok=True)
    anom_idx_full = np.where(labels == 1)[0]
    for idx in idx_order:
        name = channel_names[idx] if idx < len(channel_names) else f'ch_{idx}'
        safe = _safe_name(name, f'ch_{idx}')
        series = arr[:, idx]
        fig, ax = plt.subplots(figsize=(12, 3))
        ax.plot(series, linewidth=0.8, color='#4e79a7', label='Error')
        if anom_idx_full.size > 0:
            ax.scatter(anom_idx_full, series[anom_idx_full], s=8, c='#e15759', alpha=0.6, label='Label=1')
        thr = thresholds[idx] if thresholds is not None and idx < len(thresholds) else None
        if thr is not None and np.isfinite(thr):
            ax.axhline(thr, color='#f28e2c', linestyle='--', linewidth=1.0, label='Channel threshold')
        ax.set_title(f'Channel {idx}: {name}')
        ax.set_xlabel('Time index')
        ax.set_ylabel('Point error')
        ax.legend(loc='upper right')
        fig.tight_layout()
        fig.savefig(out_dir / f'{idx:03d}_{safe}.png', dpi=150)
        plt.close(fig)
    print(f'[Per-Sensor] Saved channel curves to {out_dir}')


def plot_point_series_with_labels(point_scores: np.ndarray, labels_point: np.ndarray,
                                  title: str, path: str, threshold: float | None = None,
                                  max_points: int = 20000, timestamps: np.ndarray | None = None):
    N = len(point_scores)
    labels_point = labels_point[:N]
    ps = point_scores[:N]
    if timestamps is not None and len(timestamps) >= N:
        x = np.asarray(timestamps)[:N]
        use_time_axis = True
    else:
        x = np.arange(N)
        use_time_axis = False
    if N > max_points:
        step = int(np.ceil(N / max_points))
        ps = ps[::step]
        labels_point = labels_point[::step]
        x = x[::step]
    plt.figure(figsize=(14, 4))
    plt.plot(x, ps, linewidth=0.8, color='#4e79a7', label='Point-wise score')
    anom = labels_point == 1
    if np.any(anom):
        plt.scatter(x[anom], ps[anom], s=6, c='#e15759', alpha=0.6, label='Label=1')
    if threshold is not None:
        plt.axhline(threshold, color='red', linestyle='--', linewidth=1.0, label='Threshold (window)')
    plt.xlabel('Time' if use_time_axis else 'Time index (test)')
    if use_time_axis:
        plt.gcf().autofmt_xdate()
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



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['predict', 'recon'], default='predict', help='Transformer AD mode')
    parser.add_argument('--d_model', type=int, default=16)
    parser.add_argument('--nhead', type=int, default=8)
    parser.add_argument('--enc_layers', type=int, default=12)
    parser.add_argument('--dec_layers', type=int, default=12)
    parser.add_argument('--ffn_dim', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.3)

    # 数据集选择与文件
    parser.add_argument('--dataset', choices=['swat', 'custom', 'graph'], default='swat', help='默认数据集选择')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)
    parser.add_argument('--seq_length', type=int, default=200)
    parser.add_argument('--past_ratio', type=float, default=0.68)
    parser.add_argument('--predict_mode', choices=['parallel', 'ar', 'head'], default='parallel', help='predictive mode')

    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=42)

    parser.add_argument('--score_method', choices=['mse', 'gmm', 'cnf'], default='gmm',
                        help='mse=传统 MSE 聚合，gmm=基于残差特征的 GMM，cnf=条件归一化流')
    parser.add_argument('--score_agg', choices=['mean', 'max', 'topk'], default='topk',
                        help='仅在 score_method=mse 时生效')
    parser.add_argument('--topk_ratio', type=float, default=0.1)
    parser.add_argument('--gmm_components', type=int, default=4, help='GMM mixture components')
    parser.add_argument('--gmm_covariance', choices=['full', 'diag', 'tied', 'spherical'], default='full')
    parser.add_argument('--gmm_max_iter', type=int, default=200)
    parser.add_argument('--cnf_hidden', type=int, default=128)
    parser.add_argument('--cnf_layers', type=int, default=4)
    parser.add_argument('--cnf_mlp_layers', type=int, default=2)
    parser.add_argument('--cnf_epochs', type=int, default=200)
    parser.add_argument('--cnf_lr', type=float, default=1e-3)
    parser.add_argument('--cnf_batch_size', type=int, default=256)
    parser.add_argument('--causal', action='store_true', default=True, help='use causal mask in decoder self-attention (predict mode)')
    parser.add_argument('--no_causal', dest='causal', action='store_false')
    parser.add_argument('--per_sensor', action='store_true', default=True,
                        help='输出逐通道异常分数（默认开启，可用 --no_per_sensor 关闭）')
    parser.add_argument('--no_per_sensor', dest='per_sensor', action='store_false',
                        help='显式关闭逐通道输出')
    parser.add_argument('--channel_point_agg', choices=['max', 'mean'], default='max',
                        help='逐通道窗口分数投影到点级分数时的聚合方式')
    parser.add_argument('--channel_quantile', type=float, default=0.99,
                        help='逐通道阈值量化分位，默认 0.99')
    parser.add_argument('--per_sensor_max_plots', type=int, default=0,
                        help='逐通道曲线可视化数量（0 表示全部输出）')
    parser.add_argument('--channel_norm', action='store_true', default=True,
                        help='对每个通道残差做归一化（除以训练最大值，并裁剪到[0,1]）')
    parser.add_argument('--no_channel_norm', dest='channel_norm', action='store_false')

    # 预计算特征（由 precompute_gat_features.py 生成）
    memmap_used = False
    parser.add_argument('--use_precomputed', action='store_true', default=FALSE, help='使用预计算特征（跳过Excel读取）')
    parser.add_argument('--precomputed_source', choices=['gat','cae','graph'], default='cae', help='预计算特征来源：GAT/CAE/Graph-CAE')
    parser.add_argument('--precomputed_train', type=str, default='', help='预计算 train.npy，如留空则按 source 推断')
    parser.add_argument('--precomputed_test', type=str, default='', help='预计算 test.npy，如留空则按 source 推断')
    parser.add_argument('--precomputed_meta', type=str, default='', help='可选 meta.json，记录 train_rows / columns 等')
    parser.add_argument('--memmap_precomputed', action='store_true', default=False,
                        help='使用 numpy.memmap 加载预计算特征，降低 CPU 内存占用')

    args = parser.parse_args()
    # 根据来源在未自定义路径时切换默认
    memmap_used = False
    if args.use_precomputed:
        default_map = {
            'gat': ('work_dirs/gat_features/train_gat.npy', 'work_dirs/gat_features/test_gat.npy'),
            'cae': ('work_dirs/cae_features/train_cae.npy', 'work_dirs/cae_features/test_cae.npy'),
            'graph': ('work_dirs/graph_transformer/train_latents.npy', 'work_dirs/graph_transformer/test_latents.npy'),
        }
        if (not args.precomputed_train) or (not args.precomputed_test):
            if args.precomputed_source in default_map:
                args.precomputed_train, args.precomputed_test = default_map[args.precomputed_source]
        else:
            gat_tr, gat_te = default_map['gat']
            cae_tr, cae_te = default_map['cae']
            if args.precomputed_source == 'cae' and args.precomputed_train == gat_tr and args.precomputed_test == gat_te:
                args.precomputed_train, args.precomputed_test = cae_tr, cae_te
            if args.precomputed_source == 'gat' and args.precomputed_train == cae_tr and args.precomputed_test == cae_te:
                args.precomputed_train, args.precomputed_test = gat_tr, gat_te

    # 数据集预设
    if args.dataset == 'swat' and not args.use_precomputed:
        args.file_path = 'data/swat/SWaT_dataset.xlsx'
        args.feature_col_start = 1
        args.feature_col_end = 77
        args.train_row_start = 4
        args.train_row_end = 5000
        args.test_row_start = 5000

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
    memmap_used = False

    # 数据：优先使用预计算特征
    if args.use_precomputed and os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test):
        train_scaled, mem_train = load_with_memmap(args.precomputed_train, args.memmap_precomputed)
        test_scaled, mem_test = load_with_memmap(args.precomputed_test, args.memmap_precomputed)
        memmap_used = mem_train or mem_test
        orig_feat = int(train_scaled.shape[1])
        eff_feat = orig_feat
        print(f"[Data] 使用预计算特征: {train_scaled.shape} / {test_scaled.shape}")
        if args.precomputed_meta and os.path.isfile(args.precomputed_meta):
            try:
                with open(args.precomputed_meta, 'r', encoding='utf-8') as f:
                    meta_info = json.load(f)
                tr_rows = int(meta_info.get('train_rows', 0) or 0)
                if tr_rows > 0:
                    args.train_row_end = args.train_row_start + tr_rows
                    args.test_row_start = args.train_row_start + tr_rows
                if meta_info.get('file_path'):
                    args.file_path = meta_info['file_path']
                print(f"[Meta] 应用预计算描述: train_rows={tr_rows}, file={args.file_path}")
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
            augment_anomaly=False,
            augment_value=1.0,
            remove_zero_var=True,
        )
        orig_feat = args.feature_col_end - args.feature_col_start
        eff_feat = int(train_scaled.shape[1])
        print(f"[Data] effective features: {eff_feat} / {orig_feat} (removed {orig_feat - eff_feat} zero-variance cols)")

    channel_names = resolve_feature_names(args, eff_feat) if args.per_sensor else None

    cache_tensor_flag = not memmap_used

    train_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size, seq_length=args.seq_length, data_type='train', cache_tensor=cache_tensor_flag)
    test_loader = get_dataloader(train_scaled, test_scaled, batch_size=args.batch_size, seq_length=args.seq_length, data_type='test', cache_tensor=cache_tensor_flag)

    # 模型
    sample_batch = next(iter(train_loader))[0]
    in_channels = sample_batch.shape[1]
    net = TransformerTS(in_channels, d_model=args.d_model, nhead=args.nhead,
                        enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                        dim_feedforward=args.ffn_dim, dropout=args.dropout,
                        use_causal=args.causal).to(device)

    def init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(3))
            if module.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if module.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(module.weight)
                bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                nn.init.uniform_(module.bias, -bound, bound)

    net.apply(init_weights)

    optim_ = optim.AdamW(net.parameters(), lr=args.lr)
    loss_fn = nn.MSELoss()

    feature_dim = in_channels * 2
    context_dim = in_channels
    scorer = ResidualScorer(
        method=args.score_method,
        score_agg=args.score_agg,
        topk_ratio=args.topk_ratio,
        feature_dim=feature_dim,
        context_dim=context_dim,
        device=device,
        gmm_components=args.gmm_components,
        gmm_covariance=args.gmm_covariance,
        gmm_max_iter=args.gmm_max_iter,
        cnf_hidden=args.cnf_hidden,
        cnf_layers=args.cnf_layers,
        cnf_mlp_layers=args.cnf_mlp_layers,
        cnf_epochs=args.cnf_epochs,
        cnf_lr=args.cnf_lr,
        cnf_batch_size=args.cnf_batch_size
    )
    normalizer = ChannelNormalizer(args.channel_norm)

    # 训练
    for ep in range(1, args.epochs + 1):
        net.train()
        total, count = 0.0, 0
        for x, _ in train_loader:
            x = x.to(device)
            if args.mode == 'recon':
                x_hat = net.reconstruct(x)
                loss = loss_fn(x_hat, x)
            else:
                L = x.size(2)
                past_len = max(1, int(L * float(args.past_ratio)))
                y = x[:, :, past_len:]
                x_past = x[:, :, :past_len]
                if args.predict_mode == 'ar':
                    y_hat = net.predict_future_ar(x_past, future_len=y.size(2), teacher_forcing=False)
                elif args.predict_mode == 'head':
                    y_hat = net.predict_future_head(x_past, future_len=y.size(2))
                else:
                    y_hat = net.predict_future(x_past, future_len=y.size(2))
                loss = loss_fn(y_hat, y)
            optim_.zero_grad()
            loss.backward()
            optim_.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        print(f'Epoch {ep}/{args.epochs} - Loss: {total/max(count,1):.6f}')

    # ����
    def process_loader(loader, collect_only: bool = False, stats_only: bool = False):
        net.eval()
        outputs = []
        channel_outputs = []
        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                if args.mode == 'recon':
                    x_hat = net.reconstruct(x)
                    err = (x - x_hat).pow(2)
                    context = x
                else:
                    L = x.size(2)
                    past_len = max(1, int(L * float(args.past_ratio)))
                    y = x[:, :, past_len:]
                    x_past = x[:, :, :past_len]
                    if args.predict_mode == 'ar':
                        y_hat = net.predict_future_ar(x_past, future_len=y.size(2), teacher_forcing=False)
                    elif args.predict_mode == 'head':
                        y_hat = net.predict_future_head(x_past, future_len=y.size(2))
                    else:
                        y_hat = net.predict_future(x_past, future_len=y.size(2))
                    err = (y - y_hat).pow(2)
                    context = x_past
                if stats_only and normalizer.enabled:
                    normalizer.update(err)
                    continue
                err = normalizer.apply(err)
                if args.per_sensor:
                    channel_score = err.mean(dim=2).detach().cpu().numpy()
                    channel_outputs.append(channel_score)
                if collect_only and scorer.requires_model:
                    scorer.collect_batch(err, context)
                    continue
                score = scorer.score_batch(err, context)
                outputs.append(score)
        merged = np.concatenate(outputs, axis=0) if outputs else np.array([])
        channel_scores = None
        if args.per_sensor and channel_outputs:
            channel_scores = np.concatenate(channel_outputs, axis=0)
        return merged, channel_scores

    if normalizer.enabled:
        process_loader(train_loader, stats_only=True)
        normalizer.finalize()

    if scorer.requires_model:
        _, channel_scores_train = process_loader(
            train_loader, collect_only=True)
        train_scores = scorer.finalize_density()
        test_scores, channel_scores_test = process_loader(
            test_loader, collect_only=False)
    else:
        train_scores, channel_scores_train = process_loader(
            train_loader, collect_only=False)
        test_scores, channel_scores_test = process_loader(
            test_loader, collect_only=False)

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

    Wtr = min(len(train_scores), len(y_train_win))
    Wte = min(len(test_scores), len(y_test_win))
    train_scores = train_scores[:Wtr]
    test_scores = test_scores[:Wte]
    y_train_win = y_train_win[:Wtr]
    y_test_win = y_test_win[:Wte]
    if channel_scores_train is not None:
        channel_scores_train = channel_scores_train[:Wtr]
    if channel_scores_test is not None:
        channel_scores_test = channel_scores_test[:Wte]

    channel_point_train = None
    channel_point_test = None
    if args.per_sensor and channel_scores_test is not None:
        if channel_scores_train is not None:
            channel_point_train = channel_window_to_point_scores(
                channel_scores_train, L=L, mode=args.mode, past_len=past_len, agg=args.channel_point_agg)
            if channel_point_train is not None:
                channel_point_train = channel_point_train[:len(y_train_point)]
        channel_point_test = channel_window_to_point_scores(
            channel_scores_test, L=L, mode=args.mode, past_len=past_len, agg=args.channel_point_agg)
        if channel_point_test is not None:
            channel_point_test = channel_point_test[:len(y_test_point)]

    print('\n== Window-level metrics ==')
    evaluate_window_metrics(train_scores, y_train_win, threshold=None, name=f'Train-{args.mode}')
    evaluate_window_metrics(test_scores, y_test_win, threshold=thr, name=f'Test-{args.mode}')

    if args.per_sensor and channel_scores_test is not None:
        channel_dir = Path('work_dirs/per_sensor')
        channel_dir.mkdir(parents=True, exist_ok=True)
        np.save(channel_dir / 'channel_scores_train.npy', channel_scores_train if channel_scores_train is not None else np.array([]))
        np.save(channel_dir / 'channel_scores_test.npy', channel_scores_test)
        np.save(channel_dir / 'channel_point_scores_train.npy', channel_point_train if channel_point_train is not None else np.array([]))
        np.save(channel_dir / 'channel_point_scores_test.npy', channel_point_test if channel_point_test is not None else np.array([]))
        channel_thr = None
        if channel_scores_train is not None and len(channel_scores_train) > 0:
            channel_thr = np.quantile(channel_scores_train, args.channel_quantile, axis=0)
        channel_thr_point = None
        if channel_point_train is not None and len(channel_point_train) > 0:
            channel_thr_point = np.quantile(channel_point_train, args.channel_quantile, axis=0)
        np.save(channel_dir / 'channel_thresholds.npy', channel_thr if channel_thr is not None else np.array([]))
        np.save(channel_dir / 'channel_thresholds_point.npy', channel_thr_point if channel_thr_point is not None else np.array([]))
        eps = 1e-6
        win_ratio_test = None
        if channel_thr is not None:
            win_ratio_test = channel_scores_test / np.maximum(channel_thr.reshape(1, -1), eps)
            np.save(channel_dir / 'channel_window_ratio_test.npy', win_ratio_test)
        else:
            np.save(channel_dir / 'channel_window_ratio_test.npy', np.array([]))
        point_ratio_test = None
        if channel_thr_point is not None and channel_point_test is not None:
            point_ratio_test = channel_point_test / np.maximum(channel_thr_point.reshape(1, -1), eps)
            np.save(channel_dir / 'channel_point_ratio_test.npy', point_ratio_test)
        else:
            np.save(channel_dir / 'channel_point_ratio_test.npy', np.array([]))
        if channel_thr is not None:
            win_flags = (channel_scores_test >= channel_thr.reshape(1, -1)).astype(np.int8)
            np.save(channel_dir / 'channel_window_flags_test.npy', win_flags)
        if channel_thr_point is not None and channel_point_test is not None:
            point_flags = (channel_point_test >= channel_thr_point.reshape(1, -1)).astype(np.int8)
            np.save(channel_dir / 'channel_point_flags_test.npy', point_flags)
        names = channel_names if channel_names and len(channel_names) >= channel_scores_test.shape[1] else None
        if names is None or len(names) < channel_scores_test.shape[1]:
            names = [f'ch_{idx}' for idx in range(channel_scores_test.shape[1])]
        win_max = channel_scores_test.max(axis=0)
        win_mean = channel_scores_test.mean(axis=0)
        point_max = channel_point_test.max(axis=0) if channel_point_test is not None else None
        win_ratio_max = win_ratio_test.max(axis=0) if win_ratio_test is not None else None
        point_ratio_max = point_ratio_test.max(axis=0) if point_ratio_test is not None else None
        summary = []
        for idx, name in enumerate(names[:channel_scores_test.shape[1]]):
            summary.append({
                'channel': name,
                'window_max': float(win_max[idx]),
                'window_mean': float(win_mean[idx]),
                'window_threshold': float(channel_thr[idx]) if channel_thr is not None else float('nan'),
                'window_max_ratio': float(win_ratio_max[idx]) if win_ratio_max is not None else float('nan'),
                'point_max': float(point_max[idx]) if point_max is not None else float('nan'),
                'point_threshold': float(channel_thr_point[idx]) if channel_thr_point is not None else float('nan'),
                'point_max_ratio': float(point_ratio_max[idx]) if point_ratio_max is not None else float('nan'),
            })
        pd.DataFrame(summary).to_csv(channel_dir / 'channel_summary.csv', index=False, encoding='utf-8-sig')
        heatmap_path = channel_dir / 'channel_point_heatmap.png'
        plot_channel_heatmap(channel_point_test, y_test_point, names, str(heatmap_path))
        plots_dir = channel_dir / 'channel_plots'
        plot_channel_series(channel_point_test, y_test_point, names,
                            channel_thr_point if channel_thr_point is not None else None,
                            plots_dir, max_plots=args.per_sensor_max_plots)
        print(f'[Per-Sensor] Saved per-channel scores/thresholds to {channel_dir}')

    # 点级可视化
    if args.mode == 'recon':
        pts_test = window_to_point_scores_full(test_scores, L, agg='max')
        plot_point_series_with_labels(pts_test, y_test_point,
                                      title='Transformer (Reconstruction) point-wise score (Test)',
                                      path='work_dirs/transformer_recon_test_point_scores.png',
                                      threshold=thr)
    else:
        pts_test = window_to_point_scores_future(test_scores, L, past_len=past_len, agg='max')
        plot_point_series_with_labels(pts_test, y_test_point,
                                      title='Transformer (Predict) point-wise score (Test)',
                                      path='work_dirs/transformer_predict_test_point_scores.png',
                                      threshold=thr)

    print('Done.')


if __name__ == '__main__':
    main()
