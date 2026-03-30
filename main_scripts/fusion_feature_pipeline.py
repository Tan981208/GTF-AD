# -*- coding: utf-8 -*-
"""
Feature-level fusion:
Append frequency-domain point scores as an extra feature channel,
then call main_transformer_hvae.py using precomputed arrays.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from modules.Dataset import prepare_data


def run_cmd(cmd):
    print('[CMD]', ' '.join(cmd))
    subprocess.check_call(cmd)


def main():
    parser = argparse.ArgumentParser(description='Feature-level fusion pipeline (time + freq)')
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=5000)
    parser.add_argument('--test_row_start', type=int, default=5000)
    parser.add_argument('--feature_col_start', type=int, default=1)
    parser.add_argument('--feature_col_end', type=int, default=77)

    parser.add_argument('--freq_train_point', type=str,
                        default='work_dirs/freq_mace_kl/freq_train_point_scores.npy',
                        help='frequency branch train point scores')
    parser.add_argument('--freq_test_point', type=str,
                        default='work_dirs/freq_mace_kl/freq_point_scores.npy',
                        help='frequency branch test point scores')
    parser.add_argument('--out_dir', type=str, default='work_dirs/fusion_feature')
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--freq_feature_weight', type=float, default=1.0,
                        help='拼接 freq point score 前的缩放系数')
    parser.add_argument('--extra_args', nargs=argparse.REMAINDER,
                        help='extra args passed to main_transformer_hvae.py')
    args = parser.parse_args()

    if not Path(args.file_path).is_file():
        raise FileNotFoundError(
            f'Dataset file not found: {args.file_path}. '
            'Please download the dataset from its official source and pass the local path via --file_path.'
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    freq_train_path = Path(args.freq_train_point)
    freq_test_path = Path(args.freq_test_point)
    if not (freq_train_path.is_file() and freq_test_path.is_file()):
        raise FileNotFoundError('请先运行 freq_domain_mace.py，并检查 freq_mace 目录下的点级分数文件。')

    freq_weight = float(args.freq_feature_weight)
    freq_train = np.load(freq_train_path).reshape(-1, 1) * freq_weight
    freq_test = np.load(freq_test_path).reshape(-1, 1) * freq_weight

    if len(freq_train) != len(train_scaled):
        raise ValueError(f'freq_train length {len(freq_train)} != train rows {len(train_scaled)}')
    if len(freq_test) != len(test_scaled):
        raise ValueError(f'freq_test length {len(freq_test)} != test rows {len(test_scaled)}')

    train_aug = np.concatenate([train_scaled, freq_train], axis=1)
    test_aug = np.concatenate([test_scaled, freq_test], axis=1)

    train_path = out_dir / 'train_aug.npy'
    test_path = out_dir / 'test_aug.npy'
    np.save(train_path, train_aug)
    np.save(test_path, test_aug)

    meta = {
        "file_path": args.file_path,
        "train_rows": args.train_row_end - args.train_row_start,
        "train_samples": train_aug.shape[0],
        "columns": [f'feat_{i}' for i in range(train_aug.shape[1])],
    }
    meta_path = out_dir / 'fusion_meta.json'
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')

    cmd = [
        sys.executable,
        str(Path(__file__).with_name('main_transformer_hvae.py')),
        '--dataset', 'custom',
        '--use_precomputed',
        '--precomputed_source', 'fusion_feature',
        '--precomputed_train', str(train_path),
        '--precomputed_test', str(test_path),
        '--precomputed_meta', str(meta_path),
        '--file_path', args.file_path,
        '--train_row_start', str(args.train_row_start),
        '--train_row_end', str(args.train_row_end),
        '--test_row_start', str(args.test_row_start),
        '--feature_col_start', '0',
        '--feature_col_end', str(train_aug.shape[1]),
        '--seq_length', str(args.seq_length),
    ]
    if args.extra_args:
        cmd.extend(args.extra_args)

    run_cmd(cmd)


if __name__ == '__main__':
    main()
