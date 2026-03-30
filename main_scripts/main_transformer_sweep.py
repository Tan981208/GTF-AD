# -*- coding: utf-8 -*-
"""
Hyperparameter sweep for pure-Transformer AD (main_transformer_ad.py),
searching the config that maximizes Test F1.

It runs main_transformer_ad.py as a subprocess with different args,
parses its stdout for the line:
  "Test-<mode> @threshold=... -> P=..., R=..., F1=..."
and saves all results to CSV sorted by F1.

Usage (examples):
  python main_transformer_sweep.py --device auto --epochs 30 --batch_size 64
  python main_transformer_sweep.py --quick   # quick, reduced search space

Outputs:
  work_dirs/sweeps/transformer_ad_results.csv
  work_dirs/sweeps/transformer_ad_best.txt
"""

import os
import sys
import csv
import itertools
import argparse
import subprocess
import re
from datetime import datetime


def parse_f1_from_stdout(text: str):
    """Return dict with P,R,F1,threshold if a Test-* summary line is found, else None."""
    # Example line: Test-predict @threshold=0.824725 -> P=0.3814, R=0.0174, F1=0.0334
    m = re.search(r"Test-[^\s]+\s+@threshold=([0-9\.\-eE]+)\s+->\s+P=([0-9\.\-eE]+),\s+R=([0-9\.\-eE]+),\s+F1=([0-9\.\-eE]+)", text)
    if not m:
        return None
    thr, p, r, f1 = map(float, m.groups())
    return {"threshold": thr, "P": p, "R": r, "F1": f1}


def run_one(args_main_py):
    """Run main_transformer_ad.py with args_main_py (list of strings). Return (ok, stdout)."""
    cmd = [sys.executable, os.path.join(os.path.dirname(__file__), 'main_transformer_ad.py')] + args_main_py
    try:
        cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        return (cp.returncode == 0, cp.stdout)
    except Exception as e:
        return (False, f"<exception> {e}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quick', action='store_true', default=True, help='reduced search space for a quick sweep (default: on)')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--seq_length', type=int, default=100)
    parser.add_argument('--file_path', type=str,
                        default='data/swat/SWaT_dataset.xlsx')
    parser.add_argument('--train_row_start', type=int, default=4)
    parser.add_argument('--train_row_end', type=int, default=8000)
    parser.add_argument('--test_row_start', type=int, default=8000)
    args = parser.parse_args()

    os.makedirs('work_dirs/sweeps', exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_csv = f'work_dirs/sweeps/transformer_ad_results_{timestamp}.csv'
    best_txt = f'work_dirs/sweeps/transformer_ad_best_{timestamp}.txt'

    # Search space
    if args.quick:
        modes = ['predict']
        predict_modes = ['head','parallel']
        d_models = [64]
        nheads = [8]
        enc_layers_list = [6]
        dec_layers_list = [1, 2, 3]
        topk_ratios = [0.1]
        past_ratios = [0.6]
        lrs = [3e-4]
        causals = [True]
    else:
        modes = ['predict', 'recon']
        predict_modes = ['parallel', 'ar', 'head']
        d_models = [64]
        nheads = [8]
        enc_layers_list = [6]
        dec_layers_list = [1, 2, 3]
        topk_ratios = [0.1]
        past_ratios = [0.6]
        lrs = [3e-4]
        causals = [True, False]

    results = []
    total = 0
    for mode in modes:
        for d_model in d_models:
            for nhead in nheads:
                if d_model % nhead != 0:
                    continue
                for enc_layers in enc_layers_list:
                    for topk_ratio in topk_ratios:
                        for lr in lrs:
                            if mode == 'recon':
                                # recon ignores predict-specific args
                                args_main = [
                                    '--mode', mode,
                                    '--d_model', str(d_model),
                                    '--nhead', str(nhead),
                                    '--enc_layers', str(enc_layers),
                                    '--epochs', str(args.epochs),
                                    '--batch_size', str(args.batch_size),
                                    '--lr', str(lr),
                                    '--seq_length', str(args.seq_length),
                                    '--score_agg', 'topk',
                                    '--topk_ratio', str(topk_ratio),
                                    '--device', args.device,
                                    '--file_path', args.file_path,
                                    '--train_row_start', str(args.train_row_start),
                                    '--train_row_end', str(args.train_row_end),
                                    '--test_row_start', str(args.test_row_start),
                                ]
                                print(f'[Run {total+1}] Launching: ' + ' '.join(args_main)); ok, out = run_one(args_main)
                                total += 1
                                rec = {
                                    'mode': mode, 'predict_mode': '', 'd_model': d_model, 'nhead': nhead,
                                    'enc_layers': enc_layers, 'dec_layers': '', 'topk_ratio': topk_ratio,
                                    'past_ratio': '', 'lr': lr, 'causal': '', 'ok': ok,
                                }
                                metrics = parse_f1_from_stdout(out)
                                rec.update(metrics or {})
                                rec['stdout_tail'] = '\n'.join(out.splitlines()[-10:])
                                results.append(rec)
                            else:
                                for predict_mode in predict_modes:
                                    for past_ratio in past_ratios:
                                        for dec_layers in dec_layers_list:
                                            for causal in causals:
                                                args_main = [
                                                    '--mode', mode,
                                                    '--predict_mode', predict_mode,
                                                    '--d_model', str(d_model),
                                                    '--nhead', str(nhead),
                                                    '--enc_layers', str(enc_layers),
                                                    '--dec_layers', str(dec_layers),
                                                    '--epochs', str(args.epochs),
                                                    '--batch_size', str(args.batch_size),
                                                    '--lr', str(lr),
                                                    '--seq_length', str(args.seq_length),
                                                    '--past_ratio', str(past_ratio),
                                                    '--score_agg', 'topk',
                                                    '--topk_ratio', str(topk_ratio),
                                                    '--device', args.device,
                                                    '--file_path', args.file_path,
                                                    '--train_row_start', str(args.train_row_start),
                                                    '--train_row_end', str(args.train_row_end),
                                                    '--test_row_start', str(args.test_row_start),
                                                ]
                                                if causal:
                                                    args_main.append('--causal')
                                                else:
                                                    args_main.append('--no_causal')
                                                print(f'[Run {total+1}] Launching: ' + ' '.join(args_main)); ok, out = run_one(args_main)
                                                total += 1
                                                rec = {
                                                    'mode': mode, 'predict_mode': predict_mode, 'd_model': d_model,
                                                    'nhead': nhead, 'enc_layers': enc_layers, 'dec_layers': dec_layers,
                                                    'topk_ratio': topk_ratio, 'past_ratio': past_ratio, 'lr': lr,
                                                    'causal': causal, 'ok': ok,
                                                }
                                                metrics = parse_f1_from_stdout(out)
                                                rec.update(metrics or {})
                                                rec['stdout_tail'] = '\n'.join(out.splitlines()[-10:])
                                                results.append(rec)

    # Save CSV
    fieldnames = ['mode','predict_mode','d_model','nhead','enc_layers','dec_layers','topk_ratio','past_ratio','lr','causal','ok','threshold','P','R','F1','stdout_tail']
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        # Sort by F1 desc; missing F1 as 0
        for r in sorted(results, key=lambda x: (x.get('F1') or 0.0), reverse=True):
            w.writerow({k: r.get(k, '') for k in fieldnames})

    # Write best
    best = max(results, key=lambda x: (x.get('F1') or 0.0)) if results else None
    with open(best_txt, 'w', encoding='utf-8') as f:
        f.write(f'Total runs: {total}\n')
        if best:
            f.write(f'Best F1: {best.get("F1")}\n')
            f.write('\n'.join([f'{k}: {best.get(k)}' for k in fieldnames if k not in ('stdout_tail',)]))
            f.write('\n\nLast stdout lines:\n')
            f.write(best.get('stdout_tail',''))

    print(f'[Sweep] Done. Total runs: {total}')
    print(f'[Sweep] Results CSV: {out_csv}')
    if best:
        print(f'[Sweep] Best F1: {best.get("F1")} | mode={best.get("mode")} predict_mode={best.get("predict_mode")} d_model={best.get("d_model")} nhead={best.get("nhead")} enc_layers={best.get("enc_layers")} topk_ratio={best.get("topk_ratio")} past_ratio={best.get("past_ratio")} lr={best.get("lr")} causal={best.get("causal")}')


if __name__ == '__main__':
    main()








