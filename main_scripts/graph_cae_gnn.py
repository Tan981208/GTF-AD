# -*- coding: utf-8 -*-
"""
Graph-aware CAE autoencoder:
1. 读取传感器拓扑（KG）生成邻接矩阵
2. 图卷积层 (GCN) + CAE 卷积层结合，学习拓扑+时序联合编码
3. 解码器镜像结构，还原整体传感器数据
4. 损失 = 重构误差 + 图一致性约束

输入数据形状：假定 .npy 为 [T, N * L]，即每个时间点包含 N 个节点、每节点 L 维特征（如时序切片或通道）
可通过 --nodes 指定 N，L = total_dim / N 需为整数
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


def normalize_adj(adj: np.ndarray) -> np.ndarray:
    adj = adj.astype(np.float32)
    adj = adj + np.eye(adj.shape[0], dtype=np.float32)
    rowsum = np.maximum(adj.sum(axis=1, keepdims=True), 1e-6)
    return adj / rowsum


class FramesDataset(Dataset):
    def __init__(self, arr: np.ndarray, nodes: int):
        super().__init__()
        self.nodes = int(nodes)
        total = arr.shape[1]
        self.length = total // self.nodes
        self.arr = arr.reshape(arr.shape[0], self.nodes, self.length)

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, idx):
        frame = self.arr[idx].astype(np.float32)  # [N, L]
        frame = torch.from_numpy(frame).unsqueeze(0)  # [1, N, L]
        return frame, 0


class GraphConvLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(in_dim, out_dim) * 0.02)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, adj):
        # x: [B,N,F]; adj: [N,N]
        support = torch.matmul(x, self.weight) + self.bias
        out = torch.matmul(adj, support)
        return F.relu(out)


class GraphTemporalCAE(nn.Module):
    def __init__(self, nodes: int, seq_len: int, gcn_dim: int = 64,
                 cae_channels: int = 64, latent_dim: int = 128, adj: torch.Tensor | None = None):
        super().__init__()
        self.nodes = nodes
        self.seq_len = seq_len
        self.enc_h = max(4, nodes)
        self.enc_w = max(4, seq_len)
        if adj is None:
            adj = torch.eye(nodes)
        self.register_buffer('adj', adj)

        self.gcn1 = GraphConvLayer(seq_len, gcn_dim)
        self.gcn2 = GraphConvLayer(gcn_dim, gcn_dim)

        self.encoder = nn.Sequential(
            nn.Conv2d(2, cae_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels, cae_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels, cae_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels * 2, cae_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels * 2, cae_channels * 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels * 4, cae_channels * 4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.to_latent = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(cae_channels * 4, latent_dim),
        )
        self.from_latent = nn.Sequential(
            nn.Linear(latent_dim, cae_channels * 4),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(cae_channels * 4, cae_channels * 2, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels * 2, cae_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(cae_channels * 2, cae_channels, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels, cae_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(cae_channels, 1, kernel_size=3, padding=1),
        )

    def forward(self, x):
        # x: [B,1,N,L]
        g = x.squeeze(1)  # [B,N,L]
        g = self.gcn1(g, self.adj)
        g = self.gcn2(g, self.adj)  # [B,N,gcn_dim]
        g = g.permute(0, 2, 1).unsqueeze(1)  # [B,1,gcn_dim,N]
        g = F.interpolate(g, size=(self.enc_h, self.enc_w), mode='bilinear', align_corners=False)
        base = F.interpolate(x, size=(self.enc_h, self.enc_w), mode='bilinear', align_corners=False)
        fused = torch.cat([base, g], dim=1)
        enc = self.encoder(fused)
        latent = self.to_latent(enc)
        z = self.from_latent(latent).view(enc.size(0), enc.size(1), 1, 1)
        z = F.interpolate(z, size=(enc.size(-2), enc.size(-1)), mode='bilinear', align_corners=False)
        recon = self.decoder(z)
        recon = F.interpolate(recon, size=(self.nodes, self.seq_len), mode='bilinear', align_corners=False)
        return recon, latent


def graph_consistency(recon: torch.Tensor, adj_target: torch.Tensor):
    # recon: [B,1,N,L]
    x = recon.squeeze(1)  # [B,N,L]
    node_feat = x.mean(dim=2)  # [B,N]
    sim = torch.matmul(node_feat.unsqueeze(2), node_feat.unsqueeze(1)).mean(dim=0)
    sim = F.normalize(sim, dim=1)
    return F.mse_loss(sim, adj_target)


def train_epoch(model, loader, optimizer, alpha, adj_target, device):
    model.train()
    total, count = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        recon, _ = model(x)
        recon_loss = F.mse_loss(recon, x)
        graph_loss = graph_consistency(recon, adj_target)
        loss = recon_loss + alpha * graph_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


@torch.no_grad()
def encode_all(model, loader, device):
    model.eval()
    latents = []
    recons = []
    for x, _ in loader:
        x = x.to(device)
        recon, lat = model(x)
        latents.append(lat.detach().cpu().numpy())
        recons.append(recon.detach().cpu().numpy())
    return np.concatenate(latents, axis=0), np.concatenate(recons, axis=0)


def main():
    parser = argparse.ArgumentParser(description='Graph-aware CAE for sensor data')
    parser.add_argument('--train_path', type=str,
                        default=r'swat_a6/work_dirs/a6/gat/train_gat.npy')
    parser.add_argument('--test_path', type=str,
                        default=r'swat_a6/work_dirs/a6/gat/test_gat.npy')
    parser.add_argument('--adj_path', type=str,
                        default=r'swat_a6/work_dirs/a6/graph/A_corr.csv')
    parser.add_argument('--nodes', type=int, default=41, help='number of sensors')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--gcn_dim', type=int, default=64)
    parser.add_argument('--cae_channels', type=int, default=64)
    parser.add_argument('--latent_dim', type=int, default=128)
    parser.add_argument('--alpha_graph', type=float, default=0.1, help='graph consistency weight')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out_dir', type=str, default='swat_a6/work_dirs/a6/graph_cae')
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_arr = np.load(args.train_path)
    test_arr = np.load(args.test_path)
    nodes = int(args.nodes)
    total_dim = train_arr.shape[1]
    seq_len = total_dim // nodes
    if total_dim % nodes != 0:
        raise ValueError('train 数据维度无法整除节点数')
    adj_raw = pd.read_csv(args.adj_path, index_col=0)
    adj = adj_raw.to_numpy(dtype=np.float32)
    adj_norm = normalize_adj(adj)

    ds_train = FramesDataset(train_arr, nodes=nodes)
    ds_test = FramesDataset(test_arr, nodes=nodes)
    loader_train = DataLoader(ds_train, batch_size=args.batch_size, shuffle=True)
    loader_test = DataLoader(ds_test, batch_size=args.batch_size, shuffle=False)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = GraphTemporalCAE(
        nodes=nodes,
        seq_len=seq_len,
        gcn_dim=args.gcn_dim,
        cae_channels=args.cae_channels,
        latent_dim=args.latent_dim,
        adj=torch.tensor(adj_norm, dtype=torch.float32),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    adj_target = torch.tensor(adj_norm, device=device)

    for ep in range(1, args.epochs + 1):
        loss = train_epoch(model, loader_train, optimizer, args.alpha_graph, adj_target, device)
        print(f'Epoch {ep}/{args.epochs} - Loss: {loss:.6f}')

    os.makedirs(args.out_dir, exist_ok=True)
    train_lat, train_rec = encode_all(model, loader_train, device)
    test_lat, test_rec = encode_all(model, loader_test, device)
    np.save(Path(args.out_dir) / 'train_latents.npy', train_lat)
    np.save(Path(args.out_dir) / 'test_latents.npy', test_lat)
    np.save(Path(args.out_dir) / 'train_recon.npy', train_rec)
    np.save(Path(args.out_dir) / 'test_recon.npy', test_rec)
    with open(Path(args.out_dir) / 'meta.json', 'w', encoding='utf-8') as f:
        json.dump({
            "train_latents": train_lat.shape,
            "test_latents": test_lat.shape,
            "nodes": nodes,
            "seq_len": seq_len,
            "gcn_dim": args.gcn_dim,
            "latent_dim": args.latent_dim,
            "adj_path": args.adj_path,
        }, f, ensure_ascii=False, indent=2)
    print(f'[OK] saved latent & recon to {args.out_dir}')


if __name__ == '__main__':
    main()
