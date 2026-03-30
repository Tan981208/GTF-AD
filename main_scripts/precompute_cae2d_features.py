# -*- coding: utf-8 -*-
"""
预计算 CAE 的时空特征，作为 Transformer-AD 的输入。

思路：
- 读取 GAT 预处理后的特征（[T, N*Fout]），将每个时间点重排为图像 [1, N, Fout]
- 使用二维卷积自编码器（CAE2D_Frame）做逐帧重构自监督训练
- 取编码器瓶颈特征（全局平均池化）作为该帧的表征 embedding，得到 [T, D]
- 保存为 .npy，供 main_transformer_ad.py 通过 --use_precomputed 使用

输出：
- work_dirs/cae_features/train_cae.npy  [T_train, D]
- work_dirs/cae_features/test_cae.npy   [T_test,  D]
- work_dirs/cae_features/meta.json      {"embed_dim": D}
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader


class FramesDataset(Dataset):
    def __init__(self, arr: np.ndarray, N: int, Fout: int):
        super().__init__()
        self.arr = arr  # [T, N*F]
        self.N = int(N)
        self.F = int(Fout)

    def __len__(self):
        return self.arr.shape[0]

    def __getitem__(self, idx):
        x = self.arr[idx].astype(np.float32).reshape(self.N, self.F)  # [N,F]
        x = torch.from_numpy(x).unsqueeze(0)  # [1,N,F]
        return x, 0


class CAE2D_Frame(nn.Module):
    def __init__(self, in_channels: int = 1, base_ch: int = 64, embed_dim: int = 128):
        super().__init__()
        c = base_ch
        # Encoder
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c*2, 4, stride=2, padding=1), nn.ReLU(inplace=True),  # /2
            nn.Conv2d(c*2, c*2, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c*2, c*4, 4, stride=2, padding=1), nn.ReLU(inplace=True),  # /4
        )
        # Bottleneck to embedding
        self.to_embed = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(c*4, embed_dim),
        )
        # Decoder（仅训练用重构监督，推理时可不走）
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(c*4, c*2, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c*2, c*2, 3, padding=1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(c*2, c, 4, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(c, in_channels, 3, padding=1)
        )

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        if y.size(-2) != x.size(-2) or y.size(-1) != x.size(-1):
            y = nn.functional.interpolate(y, size=(x.size(-2), x.size(-1)), mode='bilinear', align_corners=False)
        emb = self.to_embed(z)  # [B, D]
        return y, emb


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_epoch(model, loader, device, opt, loss_fn):
    model.train()
    total, cnt = 0.0, 0
    for x, _ in loader:
        x = x.to(device)
        y, _ = model(x)
        loss = loss_fn(y, x)
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * x.size(0); cnt += x.size(0)
    return total / max(cnt, 1)


@torch.no_grad()
def encode_all(model, loader, device) -> np.ndarray:
    model.eval()
    embs = []
    for x, _ in loader:
        x = x.to(device)
        _, e = model(x)
        embs.append(e.detach().cpu().numpy())
    return np.concatenate(embs, axis=0)  # [T, D]


def main():
    ap = argparse.ArgumentParser(description='预计算基于 CAE 的时空表征（逐帧），作为 Transformer-AD 输入')
    ap.add_argument('--precomputed_train', type=str, default='work_dirs/gat_features/train_gat.npy')
    ap.add_argument('--precomputed_test', type=str, default='work_dirs/gat_features/test_gat.npy')
    ap.add_argument('--meta_path', type=str, default='work_dirs/gat_features/meta.json')

    ap.add_argument('--embed_dim', type=int, default=128)
    ap.add_argument('--base_ch', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out_dir', type=str, default='work_dirs/cae_features')
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # load GAT features + meta
    if not (os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test)):
        raise FileNotFoundError('未找到 GAT 预计算特征，请先运行 precompute_gat_features.py')
    tr = np.load(args.precomputed_train); te = np.load(args.precomputed_test)
    if not os.path.isfile(args.meta_path):
        raise FileNotFoundError('缺少 meta.json，无从恢复 N 和 Fout')
    with open(args.meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    N = int(meta.get('channels', 0)); Fout = int(meta.get('gat_out_dim', 1))
    if N <= 0:
        raise ValueError('meta.json 缺少 channels')
    print(f'[Meta] N={N}, Fout={Fout}; 输入帧形状= [1,{N},{Fout}]')

    # datasets & loaders (逐帧)
    ds_tr = FramesDataset(tr, N=N, Fout=Fout)
    ds_te = FramesDataset(te, N=N, Fout=Fout)
    ld_tr = DataLoader(ds_tr, batch_size=int(args.batch_size), shuffle=True)
    ld_te = DataLoader(ds_te, batch_size=int(args.batch_size), shuffle=False)

    # model
    model = CAE2D_Frame(in_channels=1, base_ch=int(args.base_ch), embed_dim=int(args.embed_dim)).to(device)
    opt = optim.AdamW(model.parameters(), lr=float(args.lr))
    loss_fn = nn.MSELoss()

    for ep in range(1, int(args.epochs) + 1):
        loss = train_epoch(model, ld_tr, device, opt, loss_fn)
        print(f'Epoch {ep}/{args.epochs} - Recon MSE: {loss:.6f}')
        torch.save(model.state_dict(), os.path.join(args.out_dir, 'cae2d_frame.pth'))

    # encode all frames -> [T,D]
    emb_tr = encode_all(model, ld_tr, device=device)
    emb_te = encode_all(model, ld_te, device=device)
    np.save(os.path.join(args.out_dir, 'train_cae.npy'), emb_tr)
    np.save(os.path.join(args.out_dir, 'test_cae.npy'), emb_te)
    with open(os.path.join(args.out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump({"embed_dim": int(args.embed_dim)}, f, ensure_ascii=False, indent=2)
    print('[OK] 已保存:', os.path.join(args.out_dir, 'train_cae.npy'))
    print('[OK] 已保存:', os.path.join(args.out_dir, 'test_cae.npy'))


if __name__ == '__main__':
    main()

