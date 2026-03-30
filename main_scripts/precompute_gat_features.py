# -*- coding: utf-8 -*-
"""
预计算基于邻接矩阵的 GAT 特征，将原始时间序列按时间步做图聚合，输出同形状的特征矩阵，
供 main_transformer_ad.py 通过 --use_precomputed 直接加载。

输出：
  - work_dirs/gat_features/train_gat.npy  [T_train, C_eff * Fout]
  - work_dirs/gat_features/test_gat.npy   [T_test,  C_eff * Fout]
  - work_dirs/gat_features/meta.json      {"channels": C_eff, "gat_out_dim": Fout, "flattened_channels": C_eff*Fout}

邻接来源：默认 work_dirs/graph/A_combined.csv（若无则回退 A_prior.csv）
数据来源：调用 Dataset.prepare_data，列范围/行范围与 Transformer 一致；移除零方差列；缩放到 [0,1]
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from modules.Dataset import prepare_data


class SimpleGAT(nn.Module):
    """简化版 GAT（单层，多头），按给定邻接做掩码，支持先验偏置。
    输入 x: [B,N,Fin] 输出: [B,N,Fout]
    Fin=1, Fout=1 时即可作为图平滑特征。
    """
    def __init__(self, N: int, Fin: int = 1, Fout: int = 1, heads: int = 2, prior_bias: float = 1.0,
                 A_prior: torch.Tensor | None = None):
        super().__init__()
        self.N = N
        self.H = int(heads)
        self.prior_bias = float(prior_bias)
        self.W = nn.Parameter(torch.Tensor(self.H, Fin, Fout))
        self.a = nn.Parameter(torch.Tensor(self.H, 2 * Fout, 1))
        nn.init.xavier_uniform_(self.W)
        nn.init.xavier_uniform_(self.a)
        self.leaky = nn.LeakyReLU(0.2)
        self.register_buffer('A_prior', None)
        if A_prior is not None:
            self.register_buffer('A_prior', A_prior.float())

    def forward(self, x: torch.Tensor):
        # x: [B,N,Fin]
        B, N, Fin = x.shape
        H = self.H
        h = torch.einsum('bnf,hfo->bhno', x, self.W)  # [B,H,N,Fout]
        Hi = h.unsqueeze(3).expand(B, H, N, N, h.size(-1))
        Hj = h.unsqueeze(2).expand(B, H, N, N, h.size(-1))
        cat = torch.cat([Hi, Hj], dim=-1)             # [B,H,N,N,2*Fout]
        e = self.leaky(torch.einsum('bhijc,hco->bhij', cat, self.a).squeeze(-1))  # [B,H,N,N]
        if self.A_prior is not None and self.prior_bias != 0.0:
            e = e + self.prior_bias * self.A_prior[None, None, :, :]
        if self.A_prior is not None:
            mask = (self.A_prior <= 0)[None, None, :, :]
            e = e.masked_fill(mask, float('-inf'))
        alpha = torch.softmax(e, dim=-1)              # [B,H,N,N]
        out = torch.einsum('bhij,bhjo->bhio', alpha, h)  # [B,H,N,Fout]
        out = out.mean(dim=1)                         # [B,N,Fout]
        return out


def apply_gat_over_time(arr: np.ndarray, gat: SimpleGAT, device: str = 'cpu',
                        batch_size: int = 1024) -> np.ndarray:
    """arr: [T, C] -> 经GAT聚合后 [T, C, Fout]（每个时间步一张图，Fin=1,Fout=K）"""
    T, C = arr.shape
    out_list = []
    with torch.no_grad():
        for s in range(0, T, batch_size):
            e = min(T, s + batch_size)
            x = torch.from_numpy(arr[s:e].astype(np.float32)).to(device)  # [B,N]
            x = x.unsqueeze(-1)  # [B,N,1]
            y = gat(x)  # [B,N,Fout]
            out_list.append(y.detach().cpu().numpy())
    return np.concatenate(out_list, axis=0)


def main():
    ap = argparse.ArgumentParser(description='预计算 GAT 特征用于 Transformer-AD')
    ap.add_argument('--dataset', choices=['swat', 'custom'], default='swat', help='数据集快捷选择，swat 将使用预设路径')
    ap.add_argument('--file_path', type=str, default=None, help='数据文件（Excel/CSV），custom 模式需显式提供')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=5000)
    ap.add_argument('--test_row_start', type=int, default=5000)
    ap.add_argument('--feature_col_start', type=int, default=1)
    ap.add_argument('--feature_col_end', type=int, default=77)

    ap.add_argument('--adj_path', type=str, default='work_dirs/graph/A_combined.csv')
    ap.add_argument('--gat_heads', type=int, default=4)
    ap.add_argument('--gat_out_dim', type=int, default=8, help='GAT 输出的每节点特征维度 Fout（例如 4）')
    ap.add_argument('--prior_bias', type=float, default=0.5, help='先验邻接对注意力的加性偏置强度')
    ap.add_argument('--gat_epochs', type=int, default=150, help='GAT 训练轮数（自监督重构）')
    ap.add_argument('--gat_lr', type=float, default=1e-3)
    ap.add_argument('--gat_batch', type=int, default=32)
    ap.add_argument('--device', type=str, choices=['cpu', 'cuda', 'auto'], default='cuda')
    ap.add_argument('--out_dir', type=str, default='work_dirs/gat_features')
    ap.add_argument('--normalize', action='store_true',
                    help='对展平后的 GAT 输出做归一化（基于训练集统计量）')
    ap.add_argument('--norm_method', choices=['minmax', 'standard'], default='minmax')
    args = ap.parse_args()

    # 数据集预设
    if args.dataset == 'swat' and not args.file_path:
        args.file_path = 'data/swat/SWaT_dataset.xlsx'
    if args.dataset == 'custom' and not args.file_path:
        raise SystemExit('请通过 --file_path 指定自定义数据文件路径（Excel/CSV）')

    # device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 数据（缩放 + 去零方差）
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

    # 2) 邻接
    adj_path = args.adj_path
    if not os.path.isfile(adj_path):
        fallback = 'work_dirs/graph/A_prior.csv'
        if os.path.isfile(fallback):
            adj_path = fallback
            print(f"[Graph] 使用回退邻接: {adj_path}")
        else:
            raise FileNotFoundError('未找到邻接矩阵 CSV：A_combined.csv 或 A_prior.csv')
    dfA = pd.read_csv(adj_path, index_col=0)
    A = dfA.values.astype(np.float32)
    # 保证至少存在自环，避免整行被 -inf 掩码导致 softmax(NaN)
    nA = A.shape[0]
    for i in range(nA):
        if not np.any(A[i] > 0):
            A[i, i] = 1.0
    # 对角线自环
    np.fill_diagonal(A, 1.0)

    # 3) 维度对齐
    C_eff = train_scaled.shape[1]
    if A.shape[0] != C_eff:
        m = min(A.shape[0], C_eff)
        print(f"[Graph] 通道数({C_eff})与邻接维度({A.shape[0]})不一致，截断对齐到 {m}")
        A = A[:m, :m]
        train_scaled = train_scaled[:, :m]
        test_scaled = test_scaled[:, :m]

    # 4) 构建 GAT
    A_tensor = torch.tensor(A, device=device)
    Fout = int(args.gat_out_dim)
    gat = SimpleGAT(N=A_tensor.size(0), Fin=1, Fout=Fout, heads=int(args.gat_heads),
                    prior_bias=float(args.prior_bias), A_prior=A_tensor).to(device)

    # 5) 训练 GAT（自监督重构：输出逼近输入）
    # 若 Fout>1，用一个可学习的读出层将多维特征回归到标量进行重构监督；
    # 保持导出特征仍为多维，不做均值。
    readout = None
    if Fout > 1:
        readout = nn.Linear(Fout, 1, bias=True).to(device)
    params = list(gat.parameters()) + (list(readout.parameters()) if readout is not None else [])
    opt = torch.optim.AdamW(params, lr=float(args.gat_lr))
    loss_fn = nn.MSELoss()
    Ttr = train_scaled.shape[0]
    for ep in range(1, int(args.gat_epochs) + 1):
        gat.train()
        total, cnt = 0.0, 0
        for s in range(0, Ttr, int(args.gat_batch)):
            e = min(Ttr, s + int(args.gat_batch))
            x = torch.from_numpy(train_scaled[s:e].astype(np.float32)).to(device)  # [B,N]
            x = x.unsqueeze(-1)  # [B,N,1]
            y = gat(x)  # [B,N,Fout] 或 [B,N,1]
            if readout is not None:
                y_for_loss = readout(y).squeeze(-1)  # [B,N]
            else:
                y_for_loss = y.squeeze(-1)          # [B,N]
            loss = loss_fn(y_for_loss, x.squeeze(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * (e - s)
            cnt += (e - s)
        print(f"[GAT] Epoch {ep}/{args.gat_epochs} - recon MSE: {total/max(cnt,1):.6f}")

    gat.eval()
    # 6) 应用 GAT（按时间步并行）
    train_out = apply_gat_over_time(train_scaled, gat, device=device, batch_size=int(args.gat_batch))  # [T,C,Fout]
    test_out = apply_gat_over_time(test_scaled, gat, device=device, batch_size=int(args.gat_batch))    # [T,C,Fout]
    # 展平到 [T, C*Fout] 以便直接作为 Transformer 通道输入
    Ttr, Ceff, Fout = train_out.shape
    Tte = test_out.shape[0]
    train_out = train_out.reshape(Ttr, Ceff * Fout)
    test_out = test_out.reshape(Tte, Ceff * Fout)

    def apply_normalize(train_arr, test_arr):
        if not args.normalize:
            return train_arr, test_arr
        if args.norm_method == 'minmax':
            min_v = train_arr.min(axis=0)
            max_v = train_arr.max(axis=0)
            denom = max_v - min_v
            denom[denom < 1e-8] = 1.0
            train_norm = (train_arr - min_v) / denom
            test_norm = (test_arr - min_v) / denom
        else:  # standard
            mean = train_arr.mean(axis=0)
            std = train_arr.std(axis=0)
            std[std < 1e-8] = 1.0
            train_norm = (train_arr - mean) / std
            test_norm = (test_arr - mean) / std
        return train_norm.astype(np.float32), test_norm.astype(np.float32)

    train_out, test_out = apply_normalize(train_out, test_out)

    # 7) 保存
    np.save(os.path.join(args.out_dir, 'train_gat.npy'), train_out)
    np.save(os.path.join(args.out_dir, 'test_gat.npy'), test_out)
    with open(os.path.join(args.out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        meta = {
            "channels": int(Ceff),
            "gat_out_dim": int(Fout),
            "flattened_channels": int(train_out.shape[1]),
            "normalized": bool(args.normalize),
            "norm_method": args.norm_method if args.normalize else None
        }
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('[OK] 已保存:', os.path.join(args.out_dir, 'train_gat.npy'))
    print('[OK] 已保存:', os.path.join(args.out_dir, 'test_gat.npy'))


if __name__ == '__main__':
    main()
