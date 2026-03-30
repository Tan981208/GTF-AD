# -*- coding: utf-8 -*-
"""
Pipeline to:
1. Use Dataset.py to load/scale Excel data.
2. (Optionally auto-generate correlation graph) and run graph_cae_gnn.py to
   learn graph-aware CAE latents.
3. Feed the latents into main_transformer_ad.py via --use_precomputed --precomputed_source graph.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from modules.Dataset import prepare_data


def run_cmd(cmd):
    print('[CMD]', ' '.join(cmd))
    subprocess.check_call(cmd)


def auto_corr_graph(train_arr: np.ndarray, columns: list[str], path: Path):
    nodes = min(len(columns), train_arr.shape[1])
    if nodes == 0:
        raise ValueError('No columns provided for adjacency graph')
    columns = columns[:nodes]
    data = train_arr[:, :nodes]
    corr = np.eye(nodes, dtype=np.float32)
    stds = data.std(axis=0)
    keep_mask = stds > 1e-8
    if keep_mask.sum() >= 2:
        safe = np.corrcoef(data[:, keep_mask], rowvar=False)
        safe = np.nan_to_num(np.abs(safe).astype(np.float32))
        corr[np.ix_(keep_mask, keep_mask)] = safe
    elif keep_mask.sum() == 1:
        idx = np.where(keep_mask)[0][0]
        corr[idx, idx] = 1.0
    zero_cnt = nodes - int(keep_mask.sum())
    if zero_cnt > 0:
        print(f'[Graph] {zero_cnt} zero-variance nodes -> keep self-loops only')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        f.write(',' + ','.join(columns) + '\n')
        for name, row in zip(columns, corr):
            f.write(name + ',' + ','.join(f'{float(v):.6f}' for v in row) + '\n')
    print(f'[Graph] Saved auto adjacency to {path}')
    return path


def main():
    parser = argparse.ArgumentParser(description='Run graph-CAE + Transformer-AD pipeline')
    parser.add_argument('--project_dir', type=str, default='.')
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)

    parser.add_argument('--graph_nodes', type=int, default=None,
                        help='Number of sensors (defaults to feature_col_end - feature_col_start)')
    parser.add_argument('--adj_path', type=str, default='',
                        help='Optional adjacency CSV; if empty, use correlation graph from training data')
    parser.add_argument('--graph_out', type=str, default='work_dirs/graph_transformer')
    parser.add_argument('--graph_epochs', type=int, default=50)
    parser.add_argument('--graph_batch', type=int, default=128)
    parser.add_argument('--graph_lr', type=float, default=1e-3)
    parser.add_argument('--graph_alpha', type=float, default=0.1)
    parser.add_argument('--graph_latent_dim', type=int, default=128)
    parser.add_argument('--graph_skip', action='store_true', default=False,
                        help='Skip graph_cae_gnn (assume latents already exist)')

    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--extra_args', nargs=argparse.REMAINDER,
                        help='Extra args passed to main_transformer_ad.py')
    args = parser.parse_args()

    proj = Path(args.project_dir)
    graph_dir = proj / args.graph_out
    graph_dir.mkdir(parents=True, exist_ok=True)

    train_scaled, test_scaled = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        augment_anomaly=False,
        augment_value=1.0,
        remove_zero_var=False,
    )
    raw_train = graph_dir / 'train_raw.npy'
    raw_test = graph_dir / 'test_raw.npy'
    np.save(raw_train, train_scaled)
    np.save(raw_test, test_scaled)

    num_features = train_scaled.shape[1]
    nodes = args.graph_nodes or num_features
    columns = list(pd.read_excel(args.file_path, nrows=1).columns[args.feature_col_start:args.feature_col_end])

    if args.adj_path:
        adj_path = Path(args.adj_path)
    else:
        adj_path = graph_dir / 'auto_adj.csv'
        auto_corr_graph(train_scaled, columns[:nodes], adj_path)

    train_latents = graph_dir / 'train_latents.npy'
    test_latents = graph_dir / 'test_latents.npy'

    if not args.graph_skip:
        cmd = [
            sys.executable,
            str(proj / 'graph_cae_gnn.py'),
            '--train_path', str(raw_train),
            '--test_path', str(raw_test),
            '--adj_path', str(adj_path),
            '--nodes', str(nodes),
            '--epochs', str(args.graph_epochs),
            '--batch_size', str(args.graph_batch),
            '--lr', str(args.graph_lr),
            '--alpha_graph', str(args.graph_alpha),
            '--latent_dim', str(args.graph_latent_dim),
            '--out_dir', str(graph_dir),
        ]
        run_cmd(cmd)
    else:
        if not (train_latents.is_file() and test_latents.is_file()):
            raise FileNotFoundError('Graph latents not found; cannot skip graph stage')

    tf_cmd = [
        sys.executable,
        str(proj / 'main_transformer_ad.py'),
        '--dataset', 'graph',
        '--use_precomputed',
        '--precomputed_source', 'graph',
        '--precomputed_train', str(train_latents),
        '--precomputed_test', str(test_latents),
        '--file_path', args.file_path,
        '--train_row_start', str(args.train_row_start),
        '--train_row_end', str(args.train_row_end),
        '--test_row_start', str(args.test_row_start),
        '--feature_col_start', str(0),
        '--feature_col_end', str(nodes),
        '--seq_length', str(args.seq_length),
    ]
    if args.extra_args:
        tf_cmd.extend(args.extra_args)

    graph_meta_path = graph_dir / 'meta.json'
    if graph_meta_path.is_file():
        with graph_meta_path.open('r', encoding='utf-8') as f:
            graph_meta = json.load(f)
        latent_dim = int(graph_meta.get('latent_dim', args.graph_latent_dim))
    else:
        latent_dim = args.graph_latent_dim
    meta_transformer = graph_dir / 'meta_transformer.json'
    feature_cols = [f'graph_latent_{i}' for i in range(latent_dim)]
    meta_out = {
        "file_path": args.file_path,
        "train_rows": args.train_row_end - args.train_row_start,
        "train_samples": train_scaled.shape[0],
        "columns": feature_cols,
    }
    with meta_transformer.open('w', encoding='utf-8') as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)

    tf_cmd = [
        sys.executable,
        str(proj / 'main_transformer_ad.py'),
        '--dataset', 'graph',
        '--use_precomputed',
        '--precomputed_source', 'graph',
        '--precomputed_train', str(train_latents),
        '--precomputed_test', str(test_latents),
        '--precomputed_meta', str(meta_transformer),
        '--file_path', args.file_path,
        '--train_row_start', str(args.train_row_start),
        '--train_row_end', str(args.train_row_end),
        '--test_row_start', str(args.test_row_start),
        '--feature_col_start', '0',
        '--feature_col_end', str(latent_dim),
        '--seq_length', str(args.seq_length),
    ]
    if args.extra_args:
        tf_cmd.extend(args.extra_args)

    run_cmd(tf_cmd)


if __name__ == '__main__':
    main()
