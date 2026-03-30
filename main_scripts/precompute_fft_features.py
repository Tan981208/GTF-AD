# -*- coding: utf-8 -*-
"""
预计算频域嵌入特征：
- 对每个传感器节点取长度 freq_window 的滑动窗口，做 rFFT
- 取前 freq_bins 个频率的幅值（可选零填充），拼成 [窗口数, N * freq_bins] 的矩阵
- 用于 Transformer/LSTM/扩散等模型的预计算输入，结构与 GAT/CAE 预特征类似
"""
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt

from modules.Dataset import prepare_data


def rolling_fft_full_length(arr: np.ndarray, window: int, freq_bins: int) -> np.ndarray:
    """
    arr: [T, C] -> 返回 [T, C * freq_bins]
    每个时间步使用以当前时刻为末尾的 window 长度片段（不足时在前面补零）做 rFFT，
    方便与原始时间步对齐。
    """
    T, C = arr.shape
    fft_len = window // 2 + 1
    keep = min(freq_bins, fft_len)
    out = np.zeros((T, C * keep), dtype=np.float32)

    for t in range(T):
        start = max(0, t - window + 1)
        seg = arr[start:t + 1]
        if seg.shape[0] < window:
            pad = np.zeros((window - seg.shape[0], C), dtype=seg.dtype)
            seg = np.concatenate([pad, seg], axis=0)
        else:
            seg = seg[-window:]
        spec = np.fft.rfft(seg, axis=0)
        mag = np.abs(spec)
        if keep < fft_len:
            mag = mag[:keep]
        elif keep > fft_len:
            pad = np.zeros((keep - fft_len, C), dtype=mag.dtype)
            mag = np.concatenate([mag, pad], axis=0)
        out[t] = mag.reshape(-1)
    return out


def main():
    ap = argparse.ArgumentParser(description='预计算频域嵌入特征')
    ap.add_argument('--file_path', type=str,
                    default='data/swat/SWaT_dataset.xlsx')
    ap.add_argument('--train_row_start', type=int, default=4)
    ap.add_argument('--train_row_end', type=int, default=5000)
    ap.add_argument('--test_row_start', type=int, default=5000)
    ap.add_argument('--feature_col_start', type=int, default=1)
    ap.add_argument('--feature_col_end', type=int, default=77)
    ap.add_argument('--freq_window', type=int, default=128, help='FFT 滑动窗口长度')
    ap.add_argument('--freq_bins', type=int, default=32, help='保留的频率数量（幅值）')
    ap.add_argument('--augment_anomaly', action='store_true')
    ap.add_argument('--augment_value', type=float, default=1.0)
    ap.add_argument('--out_dir', type=str, default='work_dirs/fft_features')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_scaled, test_scaled = prepare_data(
        file_path=args.file_path,
        train_row_start=args.train_row_start,
        train_row_end=args.train_row_end,
        test_row_start=args.test_row_start,
        feature_col_start=args.feature_col_start,
        feature_col_end=args.feature_col_end,
        augment_anomaly=args.augment_anomaly,
        augment_value=args.augment_value,
        remove_zero_var=True,
    )

    print('[FFT] computing train features...')
    tr_fft = rolling_fft_full_length(train_scaled, args.freq_window, args.freq_bins)
    print('[FFT] computing test features...')
    te_fft = rolling_fft_full_length(test_scaled, args.freq_window, args.freq_bins)

    np.save(os.path.join(args.out_dir, 'train_fft.npy'), tr_fft)
    np.save(os.path.join(args.out_dir, 'test_fft.npy'), te_fft)

    meta = {
        'channels': int(train_scaled.shape[1]),
        'freq_bins': int(args.freq_bins),
        'freq_window': int(args.freq_window),
        'train_windows': int(tr_fft.shape[0]),
        'test_windows': int(te_fft.shape[0]),
    }
    meta_path = os.path.join(args.out_dir, 'meta.json')
    with open(meta_path, 'w', encoding='utf-8') as f:
        import json
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f'[Done] train_fft: {tr_fft.shape}, test_fft: {te_fft.shape}')
    print(f'Meta saved to {meta_path}')

    # 可视化 train/test 第一帧频谱
    def show_frame(frame, title):
        plt.figure(figsize=(10, 5))
        plt.imshow(frame, aspect='auto', origin='lower', cmap='magma')
        plt.colorbar(label='Amplitude')
        plt.xlabel('freq bin')
        plt.ylabel('sensor')
        plt.title(title)
        plt.tight_layout()
        plt.show()

    if tr_fft.shape[0] > 0:
        show_frame(tr_fft[0].reshape(meta['channels'], args.freq_bins), 'Train FFT (index 0)')
    if te_fft.shape[0] > 0:
        show_frame(te_fft[0].reshape(meta['channels'], args.freq_bins), 'Test FFT (index 0)')


if __name__ == '__main__':
    main()
