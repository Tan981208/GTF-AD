import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'STIXGeneral', 'DejaVu Serif']
plt.rcParams['axes.unicode_minus'] = False


def load_series(file_path: str, column: str | int, start: int, length: int) -> np.ndarray:
    df = pd.read_excel(file_path)
    if isinstance(column, int):
        series = df.iloc[:, column]
    else:
        if column in df.columns:
            series = df[column]
        else:
            try:
                series = df.iloc[:, int(column)]
            except Exception as exc:
                raise ValueError(f'Column {column} not found') from exc
    numeric = pd.to_numeric(series, errors='coerce').dropna()
    if numeric.empty:
        raise ValueError(f'Column {column} has no numeric samples')
    series = numeric.values.astype(float)
    total = len(series)
    if start >= total:
        raise ValueError('Start index exceeds data length')
    end = min(total, start + length)
    window = series[start:end]
    if end - start < length:
        print(f'[WARN] Only {end - start} samples available; truncated automatically')
    return window


def compute_fft(values: np.ndarray):
    centered = values - np.mean(values)
    spec = np.abs(np.fft.rfft(centered))
    freqs = np.fft.rfftfreq(len(values), d=1.0)
    return freqs, spec


def generate_synthetic(length: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, length, endpoint=False)
    series = np.zeros_like(t)
    square_params = [(1, 7.0), (1, 11.0)]
    for amp, freq in square_params:
        waveform = np.where(np.sin(2 * np.pi * freq * t) >= 0, 1.0, -1.0)
        series += amp * waveform
    sine_params = [(1.0, 2.0, 0.0), (0.9, 5.0, np.pi / 6), (0.7, 9.0, np.pi / 3), (0.6, 12.0, np.pi / 2), (0.5, 18.0, np.pi * 0.75)]
    for amp, freq, phase in sine_params:
        series += amp * np.sin(2 * np.pi * freq * t + phase)
    return series


def derive_related_signal(base: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(2024)
    shifted = np.roll(base, 5)
    noise = rng.normal(0.0, 0.05 * (np.std(base) or 1.0), size=len(base))
    drift = np.linspace(0.0, 0.2, len(base))
    return 0.8 * base + 0.2 * shifted + noise + drift


def generate_unrelated_signal(length: int) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.linspace(0.0, 4.0, length, endpoint=False)
    combo = (
        1.4 * np.sin(2 * np.pi * 0.8 * t)
        + 0.9 * np.sin(2 * np.pi * 3.0 * t + 0.6)
        + 0.7 * np.sin(2 * np.pi * 8.5 * t + 1.1)
    )
    combo += rng.normal(0.0, 0.3, size=length)
    return combo


def plot_time(series: np.ndarray, title: str, path: Path,
              anomaly_idx: list[int] | None = None,
              anomaly_range: tuple[int, int] | None = None):
    t = np.arange(len(series))
    plt.figure(figsize=(10, 4), dpi=150)
    ax = plt.gca()
    ax.plot(t, series, color='#1f77b4', label='Signal')
    if anomaly_idx:
        ax.scatter(t[anomaly_idx], series[anomaly_idx], color='red', label='Anomaly point', zorder=3)
    if anomaly_range:
        start, end = anomaly_range
        start = max(0, min(len(series), start))
        end = max(start + 1, min(len(series), end))
        ax.axvspan(
            t[start],
            t[end - 1],
            color='red',
            alpha=0.2,
            label='Anomalous interval'
        )
    ax.set_title(title)
    ax.set_xlabel('Time')
    ax.set_ylabel('Amplitude')
    ax.legend(loc='upper right')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def plot_freq(freqs: np.ndarray, spectrum: np.ndarray, title: str,
              path: Path, highlight_idx: int | None = None):
    plt.figure(figsize=(10, 4), dpi=150)
    plt.plot(freqs, spectrum, color='#1f77b4', label='Magnitude')
    if highlight_idx is not None:
        freq = freqs[highlight_idx]
        amp = spectrum[highlight_idx]
        plt.axvline(freq, color='blue', linestyle='--', label=f'Anomalous frequency {freq:.3f}')
        plt.scatter([freq], [amp], color='blue')
    plt.title(title)
    plt.xlabel('Frequency')
    plt.ylabel('Magnitude')
    plt.legend(loc='upper right')
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def inject_spike(series: np.ndarray, index: int, amplitude: float) -> tuple[np.ndarray, int]:
    mutated = series.copy()
    idx = max(0, min(len(series) - 1, index))
    mutated[idx] += amplitude
    return mutated, idx


def inject_fast_segment(series: np.ndarray, start: int, freq: float, amplitude: float) -> tuple[np.ndarray, int]:
    mutated = series.copy()
    start = max(0, min(len(series) - 1, start))
    t = np.arange(len(series))
    mask = t >= start
    mutated[mask] += amplitude * np.sin(2 * np.pi * freq * (t[mask] - start))
    return mutated, start


def dominant_freq(base_spec: np.ndarray, target_spec: np.ndarray) -> int:
    diff = np.abs(target_spec - base_spec)
    return int(np.argmax(diff))


def main():
    parser = argparse.ArgumentParser(
        description='Illustrative time-frequency visualization of nominal versus anomalous signals'
    )
    parser.add_argument(
        '--file_path',
        default='data/swat/SWaT_dataset.xlsx',
        help='Excel file path')
    parser.add_argument(
        '--column',
        default='P1',
        help='Column name or 0-based index (default: P1)')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--length', type=int, default=1000)
    parser.add_argument('--synthetic', action='store_true', default=False,
                        help='Use a synthetic illustrative waveform instead of reading real data')
    parser.add_argument('--synthetic_length', type=int, default=1000,
                        help='Length of the synthetic waveform (default: 1000)')
    parser.add_argument('--spike_index', type=int, default=550)
    parser.add_argument('--spike_amplitude', type=float, default=5.0)
    parser.add_argument('--fast_start', type=int, default=850)
    parser.add_argument('--fast_freq', type=float, default=0.15)
    parser.add_argument('--fast_amplitude', type=float, default=2.0)
    parser.add_argument('--out_dir', type=str, default='work_dirs/anomaly_viz')
    args = parser.parse_args()

    try:
        column = int(args.column)
    except ValueError:
        column = args.column

    if args.synthetic:
        base = generate_synthetic(args.synthetic_length)
        print(f'[INFO] Using synthetic waveform of length {len(base)}')
    else:
        base = load_series(args.file_path, column, args.start, args.length)
    out_dir = Path(args.out_dir)
    prefix = 'Synthetic ' if args.synthetic else ''

    freqs, base_spec = compute_fft(base)
    plot_time(base, f'{prefix}Nominal time series', out_dir / 'normal_time.png')
    plot_freq(freqs, base_spec, f'{prefix}Nominal spectrum', out_dir / 'normal_freq.png')

    spike, spike_pos = inject_spike(base, args.spike_index, args.spike_amplitude)
    spike_freqs, spike_spec = compute_fft(spike)
    spike_idx = dominant_freq(base_spec, spike_spec)
    plot_time(spike, f'{prefix}Instantaneous anomaly - time domain', out_dir / 'spike_time.png', anomaly_idx=[spike_pos])
    plot_freq(spike_freqs, spike_spec, f'{prefix}Instantaneous anomaly - frequency domain', out_dir / 'spike_freq.png', highlight_idx=spike_idx)

    fast, fast_start_pos = inject_fast_segment(base, args.fast_start, args.fast_freq, args.fast_amplitude)
    fast_freqs, fast_spec = compute_fft(fast)
    fast_idx = dominant_freq(base_spec, fast_spec)
    plot_time(fast, f'{prefix}Frequency drift anomaly - time domain', out_dir / 'fast_time.png',
              anomaly_range=(fast_start_pos, len(base)))
    plot_freq(fast_freqs, fast_spec, f'{prefix}Frequency drift anomaly - frequency domain', out_dir / 'fast_freq.png', highlight_idx=fast_idx)

    related = derive_related_signal(base)
    unrelated = generate_unrelated_signal(len(base))
    for name, signal in [('sensor_related', related), ('sensor_unrelated', unrelated)]:
        freqs_sig, spec_sig = compute_fft(signal)
        plot_time(signal, f'{prefix}{name} time series', out_dir / f'{name}_time.png')
        plot_freq(freqs_sig, spec_sig, f'{prefix}{name} spectrum', out_dir / f'{name}_freq.png')

    print(f'[OK] Figures written to {out_dir.resolve()}')


if __name__ == '__main__':
    main()
