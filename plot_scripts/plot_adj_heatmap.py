# -*- coding: utf-8 -*-
"""
读取邻接矩阵 CSV 并绘制热力图（支持 A_prior / A_norm / A_learned）。

默认：
  输入  = work_dirs/graph/A_prior.csv
  输出  = work_dirs/graph/A_prior_heatmap.png

也可以传入 --csv_path 以及 --out_path 来自定义。
如果同目录存在 A_norm.csv / A_learned.csv，会一并绘制对应的热力图。
"""

import os
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_heatmap(csv_path: str, out_path: str, title: str = ''):
    df = pd.read_csv(csv_path, index_col=0)
    mat = df.values.astype(float)
    nodes = list(df.index)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(min(12, 0.15*len(nodes)+3), min(10, 0.15*len(nodes)+3)))
    im = plt.imshow(mat, cmap='viridis', aspect='auto')
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(title or os.path.basename(csv_path))
    # 对于大图，不显示全部刻度；仅抽样部分刻度
    N = len(nodes)
    if N <= 30:
        plt.xticks(range(N), nodes, rotation=90, fontsize=8)
        plt.yticks(range(N), nodes, fontsize=8)
    else:
        step = max(1, N // 20)
        idx = list(range(0, N, step))
        plt.xticks(idx, [nodes[i] for i in idx], rotation=90, fontsize=7)
        plt.yticks(idx, [nodes[i] for i in idx], fontsize=7)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f'Saved: {out_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv_path', type=str, default='work_dirs/graph/A_prior.csv')
    parser.add_argument('--out_path', type=str, default='work_dirs/graph/A_prior_heatmap.png')
    args = parser.parse_args()

    if not os.path.exists(args.csv_path):
        print(f'[错误] 找不到邻接矩阵：{args.csv_path}')
        return
    plot_heatmap(args.csv_path, args.out_path, title='Adjacency Heatmap')

    # 自动查找同目录下的 A_norm / A_learned
    base_dir = os.path.dirname(args.csv_path)
    cand = [
        ('A_norm.csv', 'Normalized Adjacency Heatmap', 'A_norm_heatmap.png'),
        ('A_learned.csv', 'Learned Adjacency Heatmap', 'A_learned_heatmap.png'),
    ]
    for fname, title, oname in cand:
        fpath = os.path.join(base_dir, fname)
        if os.path.exists(fpath):
            outp = os.path.join(base_dir, oname)
            plot_heatmap(fpath, outp, title=title)


if __name__ == '__main__':
    main()

