import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def read_rows(path: Path):
    rows = []
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'dataset', 'method', 'f1', 'auc'}
        if not required.issubset(reader.fieldnames or set()):
            raise ValueError('CSV must contain columns: dataset, method, f1, auc')
        for row in reader:
            rows.append({
                'dataset': row['dataset'],
                'method': row['method'],
                'f1': float(row['f1']),
                'auc': float(row['auc']),
            })
    if not rows:
        raise ValueError('No rows found in ablation CSV')
    return rows


def build_matrix(rows):
    datasets = list(dict.fromkeys(row['dataset'] for row in rows))
    methods = list(dict.fromkeys(row['method'] for row in rows))
    f1 = np.full((len(methods), len(datasets)), np.nan, dtype=np.float32)
    auc = np.full((len(methods), len(datasets)), np.nan, dtype=np.float32)
    dataset_to_idx = {name: idx for idx, name in enumerate(datasets)}
    method_to_idx = {name: idx for idx, name in enumerate(methods)}
    for row in rows:
        mi = method_to_idx[row['method']]
        di = dataset_to_idx[row['dataset']]
        f1[mi, di] = row['f1']
        auc[mi, di] = row['auc']
    if np.isnan(f1).any() or np.isnan(auc).any():
        raise ValueError('CSV must provide a complete method-dataset table')
    return datasets, methods, f1, auc


def main():
    parser = argparse.ArgumentParser(description='Plot ablation results from a CSV table')
    parser.add_argument('--input_csv', type=str, required=True,
                        help='CSV with columns: dataset, method, f1, auc')
    parser.add_argument('--out_path', type=str, default='work_dirs/plots/ablation_results.png')
    parser.add_argument('--title', type=str, default='Ablation Study Results (F1 and AUC)')
    args = parser.parse_args()

    rows = read_rows(Path(args.input_csv))
    datasets, methods, f1, auc = build_matrix(rows)

    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 10

    palette = [
        '#274853', '#297270', '#299d8f', '#8ab07c',
        '#A30543', '#e7c66b', '#f3a361', '#e66d50'
    ]

    x = np.arange(len(datasets))
    width = 0.8 / max(len(methods), 1)
    fig, ax1 = plt.subplots(figsize=(8, 4))

    for i, method in enumerate(methods):
        ax1.bar(
            x + (i - (len(methods) - 1) / 2) * width,
            f1[i],
            width,
            color=palette[i % len(palette)],
            edgecolor='black',
            label=f'{method} F1',
            zorder=2,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(datasets)
    ax1.set_ylabel('F1 Score')
    ax1.set_ylim(0, 1.0)

    ax2 = ax1.twinx()
    ax2.set_ylim(0, 1.0)
    ax2.set_ylabel('AUC')

    for i, method in enumerate(methods):
        color = palette[(i + len(methods)) % len(palette)]
        offsets = x + (i - (len(methods) - 1) / 2) * width
        ax2.plot(offsets, auc[i], marker='o', linestyle='-', linewidth=2.0,
                 color=color, label=f'{method} AUC', zorder=3)
        ax2.scatter(offsets, auc[i], color=color, edgecolors='black', zorder=4)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,
               bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)

    plt.title(args.title, fontsize=12)
    plt.tight_layout()
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=160)
    plt.close()
    print(f'[OK] saved ablation plot to {out_path}')


if __name__ == '__main__':
    main()
