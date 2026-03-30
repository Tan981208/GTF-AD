# -*- coding: utf-8 -*-
"""
2D Convolutional Autoencoder (CAE) for anomaly detection using precomputed GAT features.
把每个时间窗口重组为“图像堆栈” [C=L, H=N, W=Fout]，通过二维卷积自编码器做重构，
用重构误差作为异常分数。提供窗口级/点级曲线与Top-K窗口误差热力图可视化。

依赖：已生成的 GAT 预计算特征与 meta.json（含 N=channels, Fout=gat_out_dim）。
"""

import os
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score


class WindowImageDataset(Dataset):
    def __init__(self, arr: np.ndarray, seq_length: int, N: int, Fout: int, layout: str = 'channel_time'):
        super().__init__()
        self.arr = arr  # [T, N*F]
        self.L = int(seq_length)
        self.N = int(N)
        self.F = int(Fout)
        self.layout = layout

    def __len__(self):
        return max(self.arr.shape[0] - self.L + 1, 0)

    def __getitem__(self, idx):
        w = self.arr[idx:idx + self.L].astype(np.float32).reshape(self.L, self.N, self.F)
        if self.layout == 'feature_channel':
            x = torch.from_numpy(w).permute(2, 0, 1)  # [F, L, N]
        else:
            x = torch.from_numpy(w)  # [L, N, F]
        return x, 0


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


def conv_block(in_ch, out_ch, kernel, stride, padding, use_se=False, reduction=4, dropout=0.0):
    layers = [
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout and dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    if use_se:
        layers.append(SEBlock(out_ch, reduction))
    return nn.Sequential(*layers)


def deconv_block(in_ch, out_ch, kernel, stride, padding, use_se=False, reduction=4, dropout=0.0):
    layers = [
        nn.ConvTranspose2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    ]
    if dropout and dropout > 0:
        layers.append(nn.Dropout2d(dropout))
    if use_se:
        layers.append(SEBlock(out_ch, reduction))
    return nn.Sequential(*layers)


class CAE2D(nn.Module):
    def __init__(self, in_channels: int, base_ch: int = 64, use_se: bool = True,
                 se_reduction: int = 4, dropout2d: float = 0.0):
        super().__init__()
        c = base_ch
        self.enc = nn.Sequential(
            conv_block(in_channels, c, 3, 1, 1, use_se, se_reduction, dropout2d),
            conv_block(c, c, 3, 1, 1, use_se, se_reduction, dropout2d),
            conv_block(c, c * 2, 4, 2, 1, use_se, se_reduction, dropout2d),
            conv_block(c * 2, c * 2, 3, 1, 1, use_se, se_reduction, dropout2d),
            conv_block(c * 2, c * 4, 4, 2, 1, use_se, se_reduction, dropout2d),
        )
        self.dec = nn.Sequential(
            deconv_block(c * 4, c * 2, 4, 2, 1, use_se, se_reduction, dropout2d),
            conv_block(c * 2, c * 2, 3, 1, 1, use_se, se_reduction, dropout2d),
            deconv_block(c * 2, c, 4, 2, 1, use_se, se_reduction, dropout2d),
            conv_block(c, c, 3, 1, 1, use_se, se_reduction, dropout2d),
            nn.Conv2d(c, in_channels, 3, padding=1),
        )

    def forward(self, x):
        z = self.enc(x)
        y = self.dec(z)
        # 对齐空间尺寸（防止奇偶导致的1像素差异）
        if y.size(-2) != x.size(-2) or y.size(-1) != x.size(-1):
            y = nn.functional.interpolate(y, size=(x.size(-2), x.size(-1)), mode='bilinear', align_corners=False)
        return y


def set_seed(seed: int = 42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train(net, loader, device='cuda', ckpt_path='work_dirs/cae2d.pth', n_epochs: int = 100,
          lr: float = 3e-4, weight_decay: float = 0.0, mask_prob: float = 0.0, mask_ratio: float = 0.0):
    net = net.to(device)
    net.train()
    opt = optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()
    for e in range(1, n_epochs + 1):
        total, cnt = 0.0, 0
        for x, _ in loader:
            x = x.to(device)
            x_aug = x.clone() if (mask_prob > 0 and mask_ratio > 0) else x
            x_aug = apply_random_mask(x_aug, mask_prob, mask_ratio)
            y = net(x_aug)
            loss = loss_fn(y, x)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * x.size(0); cnt += x.size(0)
        print(f'Epoch {e}/{n_epochs} - Recon MSE: {total/max(cnt,1):.6f}')
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(net.state_dict(), ckpt_path)


@torch.no_grad()
def window_scores_cae(net, loader, device='cuda', score_agg: str = 'topk', topk_ratio: float = 0.1,
                      smooth_kernel: int = 0):
    net.eval()
    all_scores = []
    for x, _ in loader:
        x = x.to(device)
        y = net(x)
        err = (x - y).pow(2)  # [B,C,H,W]
        if smooth_kernel and smooth_kernel > 1:
            pad = smooth_kernel // 2
            err = F.avg_pool2d(err, kernel_size=smooth_kernel, stride=1, padding=pad)
        if score_agg == 'topk':
            vals = err.flatten(start_dim=1)
            k = max(1, int(vals.size(1) * float(topk_ratio)))
            topk_vals, _ = torch.topk(vals, k=k, dim=1)
            s = topk_vals.mean(dim=1)
        elif score_agg == 'max':
            s = err.amax(dim=(1, 2, 3))
        elif score_agg == 'hybrid':
            mean_s = err.mean(dim=(1, 2, 3))
            vals = err.flatten(start_dim=1)
            k = max(1, int(vals.size(1) * float(topk_ratio)))
            topk_vals, _ = torch.topk(vals, k=k, dim=1)
            topk_s = topk_vals.mean(dim=1)
            s = 0.5 * (mean_s + topk_s)
        else:
            s = err.mean(dim=(1, 2, 3))
        all_scores.append(s.detach().cpu().numpy())
    return np.concatenate(all_scores, axis=0)


def load_point_labels(file_path, train_slice, test_slice):
    import pandas as pd
    df = pd.read_excel(file_path)
    y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int).values
    s1, e1 = train_slice; s2, e2 = test_slice
    return y_all[s1:e1], y_all[s2:e2]


def window_to_point_scores_full(window_scores: np.ndarray, L: int) -> np.ndarray:
    W = len(window_scores); T = W + L - 1
    pts = np.zeros(T, dtype=np.float32); cnt = np.zeros(T, dtype=np.int32)
    for i in range(W): pts[i:i+L] += window_scores[i]; cnt[i:i+L] += 1
    cnt[cnt == 0] = 1; return pts / cnt


def make_window_labels(point_labels: np.ndarray, L: int) -> np.ndarray:
    N = len(point_labels)
    W = max(N - L + 1, 0)
    y = np.zeros(W, dtype=np.int32)
    for i in range(W):
        y[i] = 1 if np.max(point_labels[i:i+L]) > 0 else 0
    return y


def plot_point_series_with_labels(point_scores: np.ndarray, labels_point: np.ndarray,
                                  title: str, path: str, thr: float | None = None):
    xs = np.arange(len(point_scores))
    plt.figure(figsize=(12, 4), dpi=150)
    plt.plot(xs, point_scores, color='#2c3e50', label='score')
    if thr is not None: plt.axhline(thr, color='#e74c3c', linestyle='--', label=f'thr={thr:.4f}')
    if labels_point is not None and len(labels_point) >= len(xs):
        y = labels_point[:len(xs)]; anom_x = xs[y > 0]
        if len(anom_x) > 0: plt.scatter(anom_x, point_scores[anom_x], color='#e67e22', s=8, label='label=1')
    plt.title(title); plt.legend(); plt.tight_layout(); os.makedirs(os.path.dirname(path), exist_ok=True); plt.savefig(path, dpi=150); plt.close()


def apply_random_mask(x, mask_prob: float, mask_ratio: float):
    if mask_prob <= 0.0 or mask_ratio <= 0.0:
        return x
    B, C, H, W = x.shape
    area = H * W
    mask_pixels = max(1, int(area * float(mask_ratio)))
    mask_h = max(1, int(math.sqrt(mask_pixels)))
    mask_w = max(1, mask_pixels // mask_h)
    mask_h = min(mask_h, H)
    mask_w = min(mask_w, W)
    for b in range(B):
        if torch.rand(1, device=x.device).item() >= mask_prob:
            continue
        top = torch.randint(0, H - mask_h + 1, (1,), device=x.device).item()
        left = torch.randint(0, W - mask_w + 1, (1,), device=x.device).item()
        x[b, :, top:top + mask_h, left:left + mask_w] = 0.0
    return x

@torch.no_grad()
def save_topk_error_maps(net, loader, topk_idx: np.ndarray, out_dir: str, K: int = 5):
    os.makedirs(out_dir, exist_ok=True)
    idx_set = set(topk_idx[:K].tolist()); cur = 0; saved = 0
    for x, _ in loader:
        B = x.size(0); sel = [i for i in range(B) if (cur + i) in idx_set]
        if len(sel) == 0: cur += B; continue
        device = next(net.parameters()).device
        x = x.to(device); y = net(x)
        err = (x - y).pow(2).mean(dim=1)  # [B,H,W]
        for s in sel:
            e = err[s].detach().cpu().numpy()
            plt.figure(figsize=(5, 4), dpi=150); plt.imshow(e, cmap='hot', aspect='auto'); plt.colorbar(fraction=0.046, pad=0.04)
            plt.title(f'Top-{saved+1} error map'); fp = os.path.join(out_dir, f'top{saved+1}_errmap.png')
            plt.tight_layout(); plt.savefig(fp, dpi=150); plt.close(); saved += 1
            if saved >= K: return
        cur += B


def main():
    ap = argparse.ArgumentParser(description='2D CAE anomaly detection with precomputed GAT features')
    ap.add_argument('--seq_length', type=int, default=100)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--base_ch', type=int, default=64)
    ap.add_argument('--score_agg', choices=['mean', 'max', 'topk', 'hybrid'], default='topk')
    ap.add_argument('--topk_ratio', type=float, default=0.1)
    ap.add_argument('--quantile', type=float, default=0.99)
    ap.add_argument('--use_se', action='store_true', default=True,
                    help='在卷积块中启用 SE 注意力 (默认开启)')
    ap.add_argument('--no_use_se', dest='use_se', action='store_false')
    ap.add_argument('--se_reduction', type=int, default=4)
    ap.add_argument('--dropout2d', type=float, default=0.2, help='卷积块中的 Dropout2d 比例')
    ap.add_argument('--weight_decay', type=float, default=5e-4, help='AdamW Ȩ�أ�weight decay��')
    ap.add_argument('--mask_prob', type=float, default=0.2, help='ѵ�������Զ���遮挡输入的概率')
    ap.add_argument('--mask_ratio', type=float, default=0.1, help='遮挡区域占 HxW 的比例')
    ap.add_argument('--smooth_kernel', type=int, default=4,
                    help='>1 时对误差图做均值平滑（窗口大小）')
    ap.add_argument('--normalize', dest='normalize', action='store_true', default=True,
                    help='对加载的特征再做归一化（基于训练集统计）')
    ap.add_argument('--no_normalize', dest='normalize', action='store_false',
                    help='关闭特征归一化')
    ap.add_argument('--norm_method', choices=['minmax', 'standard'], default='minmax')
    ap.add_argument('--layout', choices=['channel_time', 'feature_channel'], default='channel_time',
                    help='channel_time: C=L; feature_channel: C=Fout（决定 CAE 输入通道）')

    ap.add_argument('--precomputed_train', type=str, default='work_dirs/gat_features/train_gat.npy')
    ap.add_argument('--precomputed_test', type=str, default='work_dirs/gat_features/test_gat.npy')
    ap.add_argument('--meta_path', type=str, default='work_dirs/gat_features/meta.json')

    ap.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=6000)
    ap.add_argument('--test_row_start', type=int, default=6000)
    ap.add_argument('--save_topk_maps', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    os.makedirs('work_dirs', exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if not (os.path.isfile(args.precomputed_train) and os.path.isfile(args.precomputed_test)):
        raise FileNotFoundError('未找到预计算特征，请先运行 precompute_gat_features.py')
    tr = np.load(args.precomputed_train)
    te = np.load(args.precomputed_test)
    if args.normalize:
        if args.norm_method == 'minmax':
            min_v = tr.min(axis=0)
            max_v = tr.max(axis=0)
            denom = max_v - min_v
            denom[denom < 1e-8] = 1.0
            tr = (tr - min_v) / denom
            te = (te - min_v) / denom
        else:
            mean = tr.mean(axis=0)
            std = tr.std(axis=0)
            std[std < 1e-8] = 1.0
            tr = (tr - mean) / std
            te = (te - mean) / std
        print(f'[Norm] Applied {args.norm_method} normalization to features.')
    if os.path.isfile(args.meta_path):
        with open(args.meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        N = int(meta.get('channels', 0)); Fout = int(meta.get('gat_out_dim', 1))
        if N <= 0: raise ValueError('meta.json 缺少 channels')
    else:
        raise FileNotFoundError('缺少 meta.json，无法恢复 N 与 Fout')
    print(f'[Meta] N={N}, Fout={Fout} -> image size HxW={N}x{Fout}')

    tr_ds = WindowImageDataset(tr, seq_length=args.seq_length, N=N, Fout=Fout, layout=args.layout)
    te_ds = WindowImageDataset(te, seq_length=args.seq_length, N=N, Fout=Fout, layout=args.layout)
    train_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False)

    if args.layout == 'channel_time':
        in_channels = int(args.seq_length)
    else:
        in_channels = int(Fout)
    net = CAE2D(
        in_channels=in_channels,
        base_ch=int(args.base_ch),
        use_se=bool(args.use_se),
        se_reduction=int(args.se_reduction),
        dropout2d=float(args.dropout2d),
    ).to(device)
    train(
        net,
        train_loader,
        device=device,
        ckpt_path='work_dirs/cae2d.pth',
        n_epochs=int(args.epochs),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
        mask_prob=float(args.mask_prob),
        mask_ratio=float(args.mask_ratio),
    )
    net.load_state_dict(torch.load('work_dirs/cae2d.pth', map_location=device))

    scores = window_scores_cae(
        net,
        test_loader,
        device=device,
        score_agg=args.score_agg,
        topk_ratio=args.topk_ratio,
        smooth_kernel=int(args.smooth_kernel),
    )
    thr = float(np.quantile(scores, args.quantile))
    print(f'[Threshold] q={args.quantile} -> thr={thr:.6f}')
    np.save('work_dirs/cae2d_window_scores.npy', scores)
    plt.figure(figsize=(12,3), dpi=150); plt.plot(np.arange(len(scores)), scores, color='#34495e'); plt.axhline(thr, color='#e74c3c', linestyle='--')
    plt.title('CAE2D Window Scores'); plt.tight_layout(); plt.savefig('work_dirs/cae2d_window_scores.png', dpi=150); plt.close()

    # 点级曲线
    try:
        import pandas as pd
        y_tr, y_te = load_point_labels(args.file_path, (args.train_row_start, args.train_row_end), (args.test_row_start, None))
        L = int(args.seq_length)
        pts_test = window_to_point_scores_full(scores, L)
        xs = np.arange(len(pts_test))
        plot_point_series_with_labels(pts_test, y_te, 'CAE2D point-wise score (Test)', 'work_dirs/cae2d_point_scores.png', thr)
        print('Saved: work_dirs/cae2d_point_scores.png')

        # 计算窗口级 F1/ROC-AUC/PR-AUC
        y_win = make_window_labels(y_te, L)
        W = min(len(scores), len(y_win))
        y_win = y_win[:W]
        s_win = scores[:W]
        y_pred = (s_win >= thr).astype(int)
        prec, rec, f1, supp = precision_recall_fscore_support(y_win, y_pred, average='binary', zero_division=0)
        try:
            roc = roc_auc_score(y_win, s_win)
        except Exception:
            roc = float('nan')
        try:
            ap = average_precision_score(y_win, s_win)
        except Exception:
            ap = float('nan')
        print(f'[Window] F1={f1:.4f}, P={prec:.4f}, R={rec:.4f}, ROC-AUC={roc:.4f}, PR-AUC={ap:.4f}')
        with open('work_dirs/cae2d_metrics.txt', 'w', encoding='utf-8') as f:
            f.write(f'quantile={args.quantile}, thr={thr:.6f}\n')
            f.write(f'Window: F1={f1:.4f}, P={prec:.4f}, R={rec:.4f}, ROC-AUC={roc:.4f}, PR-AUC={ap:.4f}\n')
    except Exception as e:
        print(f'[Warn] point-level plot skipped: {e}')

    if int(args.save_topk_maps) > 0:
        topk_idx = np.argsort(scores)[::-1]
        save_topk_error_maps(net, test_loader, topk_idx, out_dir='work_dirs/cae2d_topk_maps', K=int(args.save_topk_maps))
        print('Saved top-K error maps to work_dirs/cae2d_topk_maps')


if __name__ == '__main__':
    main()
