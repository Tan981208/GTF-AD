# -*- coding: utf-8 -*-
"""
2D Variational Autoencoder (VAE) for anomaly detection using precomputed GAT features.
将每个时间窗口重组为图像堆栈 [C=L, H=N, W=Fout]，用 2D VAE 做重构，
以重构误差(或ELBO)作为异常分数。包含窗口级/点级可视化与Top-K误差热力图。

依赖：precompute_gat_features.py 生成的 GAT 特征 + meta.json(N, Fout)
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score


class WindowImageDataset(Dataset):
    def __init__(self, arr: np.ndarray, seq_length: int, N: int, Fout: int):
        super().__init__()
        self.arr = arr  # [T, N*F]
        self.L = int(seq_length)
        self.N = int(N)
        self.F = int(Fout)

    def __len__(self):
        return max(self.arr.shape[0] - self.L + 1, 0)

    def __getitem__(self, idx):
        w = self.arr[idx:idx + self.L]
        x = torch.from_numpy(w.astype(np.float32).reshape(self.L, self.N, self.F))  # [C,H,W]
        return x, 0


class VAE2D(nn.Module):
    def __init__(self, in_channels: int, base_ch: int = 64, latent_dim: int = 256):
        super().__init__()
        c = base_ch
        # Encoder -> feature map -> mean/logvar via conv1x1
        self.enc = nn.Sequential(
            nn.Conv2d(in_channels, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, c*2, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c*2, c*2, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c*2, c*4, 4, stride=2, padding=1), nn.SiLU(),
        )
        self.enc_head_mu = nn.Conv2d(c*4, latent_dim, 1)
        self.enc_head_logvar = nn.Conv2d(c*4, latent_dim, 1)

        # Decoder：用转置卷积从 latent map 逐步上采样回到输入通道
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent_dim, c*2, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c*2, c*2, 3, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(c*2, c, 4, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c, c, 3, padding=1), nn.SiLU(),
            nn.Conv2d(c, in_channels, 3, padding=1)
        )

    def reparameterize(self, mu, logvar):
        std = (0.5 * logvar).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):  # x: [B,C,H,W]
        h = self.enc(x)
        mu = self.enc_head_mu(h)
        logvar = self.enc_head_logvar(h)
        z = self.reparameterize(mu, logvar)
        y = self.dec(z)
        # 对齐可能的奇偶引起的空间一像素差
        if y.size(-2) != x.size(-2) or y.size(-1) != x.size(-1):
            y = nn.functional.interpolate(y, size=(x.size(-2), x.size(-1)), mode='bilinear', align_corners=False)
        return y, mu, logvar


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def elbo_loss(x, x_recon, mu, logvar, beta: float = 1.0, recon: str = 'mse'):
    if recon == 'l1':
        rec = (x - x_recon).abs().mean()
    else:
        rec = ((x - x_recon) ** 2).mean()
    # KL (per-feature avg)
    kld = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()
    return rec + beta * kld, rec, kld


def train_vae(model, loader, device='cuda', n_epochs: int = 400, lr: float = 3e-4, beta: float = 1.0,
              ckpt_path='work_dirs/vae2d.pth'):
    model = model.to(device)
    model.train()
    opt = optim.AdamW(model.parameters(), lr=lr)
    for e in range(1, n_epochs + 1):
        total, cnt = 0.0, 0
        total_rec, total_kld = 0.0, 0.0
        for x, _ in loader:
            x = x.to(device)
            y, mu, logvar = model(x)
            loss, rec, kld = elbo_loss(x, y, mu, logvar, beta=beta)
            opt.zero_grad(); loss.backward(); opt.step()
            b = x.size(0)
            total += loss.item() * b; total_rec += rec.item() * b; total_kld += kld.item() * b; cnt += b
        print(f'Epoch {e}/{n_epochs} - ELBO: {total/max(cnt,1):.6f} (rec {total_rec/max(cnt,1):.6f}, kl {total_kld/max(cnt,1):.6f})')
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)


@torch.no_grad()
def window_scores_vae(model, loader, device='cuda', score_type: str = 'recon', beta: float = 1.0):
    """返回窗口分数：score_type=recon(重构MSE)或 elbo(ELBO)"""
    model.eval()
    scores = []
    for x, _ in loader:
        x = x.to(device)
        y, mu, logvar = model(x)
        if score_type == 'elbo':
            loss, rec, kld = elbo_loss(x, y, mu, logvar, beta=beta)
            s = loss.detach().cpu().numpy()
        else:
            s = ((x - y) ** 2).mean(dim=(1, 2, 3)).detach().cpu().numpy()
        scores.append(s)
    return np.concatenate(scores, axis=0)


def load_point_labels(file_path, train_slice, test_slice):
    import pandas as pd
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice; s2, e2 = test_slice
    return y_all[s1:e1], y_all[s2:e2]


def make_window_labels(point_labels: np.ndarray, L: int) -> np.ndarray:
    N = len(point_labels); W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i+L]) > 0 else 0
    return y


def window_to_point_scores_full(window_scores: np.ndarray, L: int) -> np.ndarray:
    W = len(window_scores); T = W + L - 1
    pts = np.zeros(T, dtype=np.float32); cnt = np.zeros(T, dtype=np.int32)
    for i in range(W):
        pts[i:i+L] += window_scores[i]; cnt[i:i+L] += 1
    cnt[cnt == 0] = 1; return pts / cnt


def plot_point_series_with_labels(point_scores: np.ndarray, labels_point: np.ndarray,
                                  title: str, path: str, threshold: float | None = None,
                                  max_points: int = 20000):
    T = len(point_scores)
    xs = np.arange(min(T, max_points))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores[:len(xs)], label='score', color='#2c3e50')
    if threshold is not None:
        plt.axhline(y=threshold, color='#e74c3c', linestyle='--', label=f'thr={threshold:.4f}')
    if labels_point is not None and len(labels_point) >= len(xs):
        y = labels_point[:len(xs)]
        anom_x = xs[y > 0]
        if len(anom_x) > 0:
            plt.scatter(anom_x, point_scores[anom_x], color='#e67e22', s=10, label='label=1')
    plt.title(title)
    plt.legend()
    plt.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=150); plt.close()


@torch.no_grad()
def save_topk_error_maps(model, loader, topk_idx: np.ndarray, out_dir: str, K: int = 5):
    os.makedirs(out_dir, exist_ok=True)
    idx_set = set(topk_idx[:K].tolist()); cur = 0; saved = 0
    device = next(model.parameters()).device
    for x, _ in loader:
        B = x.size(0); sel = [i for i in range(B) if (cur + i) in idx_set]
        if len(sel) == 0: cur += B; continue
        x = x.to(device)
        y, mu, logvar = model(x)
        err = (x - y).pow(2).mean(dim=1)  # [B,H,W]
        for s in sel:
            e = err[s].detach().cpu().numpy()
            plt.figure(figsize=(5,4), dpi=150); plt.imshow(e, cmap='hot', aspect='auto'); plt.colorbar(fraction=0.046, pad=0.04)
            plt.title(f'Top-{saved+1} VAE error map'); fp = os.path.join(out_dir, f'top{saved+1}_errmap.png')
            plt.tight_layout(); plt.savefig(fp, dpi=150); plt.close(); saved += 1
            if saved >= K: return
        cur += B


def main():
    ap = argparse.ArgumentParser(description='2D VAE anomaly detection with precomputed GAT features')
    ap.add_argument('--seq_length', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--base_ch', type=int, default=64)
    ap.add_argument('--latent_dim', type=int, default=64)
    ap.add_argument('--beta', type=float, default=1.0, help='ELBO中的KL权重')
    ap.add_argument('--score_type', choices=['recon','elbo'], default='recon')
    ap.add_argument('--score_agg', choices=['mean','max','topk'], default='topk')
    ap.add_argument('--topk_ratio', type=float, default=0.1)
    ap.add_argument('--quantile', type=float, default=0.99)

    ap.add_argument('--precomputed_train', type=str, default='work_dirs/gat_features/train_gat.npy')
    ap.add_argument('--precomputed_test', type=str, default='work_dirs/gat_features/test_gat.npy')
    ap.add_argument('--meta_path', type=str, default='work_dirs/gat_features/meta.json')

    ap.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=5000)
    ap.add_argument('--test_row_start', type=int, default=5000)
    ap.add_argument('--save_topk_maps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs('work_dirs', exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # load GAT features + meta
    if not (os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test)):
        raise FileNotFoundError('未找到预计算特征，请先运行 precompute_gat_features.py')
    tr = np.load(args.precomputed_train); te = np.load(args.precomputed_test)
    if not os.path.isfile(args.meta_path):
        raise FileNotFoundError('缺少 meta.json')
    with open(args.meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    N = int(meta.get('channels', 0)); Fout = int(meta.get('gat_out_dim', 1))
    if N <= 0: raise ValueError('meta.json 缺少 channels')
    print(f'[Meta] N={N}, Fout={Fout} -> image HxW={N}x{Fout}, channels=L')

    tr_ds = WindowImageDataset(tr, seq_length=args.seq_length, N=N, Fout=Fout)
    te_ds = WindowImageDataset(te, seq_length=args.seq_length, N=N, Fout=Fout)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    te_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False)

    in_channels = args.seq_length
    vae = VAE2D(in_channels=in_channels, base_ch=int(args.base_ch), latent_dim=int(args.latent_dim)).to(device)
    train_vae(vae, tr_loader, device=device, n_epochs=int(args.epochs), lr=float(args.lr), beta=float(args.beta), ckpt_path='work_dirs/vae2d.pth')
    vae.load_state_dict(torch.load('work_dirs/vae2d.pth', map_location=device))

    # scoring
    scores = window_scores_vae(vae, te_loader, device=device, score_type=args.score_type, beta=float(args.beta))
    thr = float(np.quantile(scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={thr:.6f}')
    np.save('work_dirs/vae2d_window_scores.npy', scores)
    plt.figure(figsize=(12,3), dpi=150); plt.plot(np.arange(len(scores)), scores, color='#34495e'); plt.axhline(thr, color='#e74c3c', linestyle='--')
    plt.title('VAE2D Window Scores'); plt.tight_layout(); plt.savefig('work_dirs/vae2d_window_scores.png', dpi=150); plt.close()

    # window F1/ROC-AUC/PR-AUC（基于Excel标签转换的窗口标签）
    try:
        y_tr, y_te = load_point_labels(args.file_path, (args.train_row_start, args.train_row_end), (args.test_row_start, None))
        L = int(args.seq_length)
        y_win = make_window_labels(y_te, L)
        W = min(len(scores), len(y_win)); y_win = y_win[:W]; s_win = scores[:W]
        y_pred = (s_win >= thr).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_win, y_pred, average='binary', zero_division=0)
        try: roc = roc_auc_score(y_win, s_win)
        except Exception: roc = float('nan')
        try: ap = average_precision_score(y_win, s_win)
        except Exception: ap = float('nan')
        print(f'[Window] F1={f1:.4f}, P={prec:.4f}, R={rec:.4f}, ROC-AUC={roc:.4f}, PR-AUC={ap:.4f}')
        with open('work_dirs/vae2d_metrics.txt', 'w', encoding='utf-8') as f:
            f.write(f'quantile={args.quantile}, thr={thr:.6f}\n')
            f.write(f'Window: F1={f1:.4f}, P={prec:.4f}, R={rec:.4f}, ROC-AUC={roc:.4f}, PR-AUC={ap:.4f}\n')
    except Exception as e:
        print(f'[Warn] window metrics skipped: {e}')

    # point-level plot
    try:
        pts = window_to_point_scores_full(scores, int(args.seq_length))
        y_tr, y_te = load_point_labels(args.file_path, (args.train_row_start, args.train_row_end), (args.test_row_start, None))
        plot_point_series_with_labels(pts, y_te, 'VAE2D point-wise score (Test)', 'work_dirs/vae2d_point_scores.png', thr)
        print('Saved: work_dirs/vae2d_point_scores.png')
    except Exception as e:
        print(f'[Warn] point-level plot skipped: {e}')

    if int(args.save_topk_maps) > 0:
        topk_idx = np.argsort(scores)[::-1]
        save_topk_error_maps(vae, te_loader, topk_idx, out_dir='work_dirs/vae2d_topk_maps', K=int(args.save_topk_maps))
        print('Saved top-K error maps to work_dirs/vae2d_topk_maps')


if __name__ == '__main__':
    main()

