import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset, DataLoader
import torch


def prepare_data(
    file_path: str,
    train_row_start: int,
    train_row_end: int,
    test_row_start: int,
    feature_col_start: int = 1,
    feature_col_end: int = 77,
    augment_anomaly: bool = False,
    augment_value: float = 1.0,
    remove_zero_var: bool = False,
):
    """
    Load Excel once, slice rows/columns, clean, and scale features to [0,1].
    Returns (train_scaled, test_scaled) numpy arrays.
    """
    df = pd.read_excel(file_path)

    train_df = df.iloc[train_row_start:train_row_end, feature_col_start:feature_col_end].copy()
    test_df = df.iloc[test_row_start:, feature_col_start:feature_col_end].copy()

    # anomaly labels from last column (point-level 0/1)
    try:
        y_all = pd.to_numeric(df.iloc[:, -1], errors='coerce').fillna(0).astype(int)
    except Exception:
        y_all = pd.Series([0] * len(df))
    y_train = y_all.iloc[train_row_start:train_row_end]
    y_test = y_all.iloc[test_row_start:]

    mapping = {'Inactive': 0, 'Active': 1}
    train_df = train_df.replace(mapping)
    test_df = test_df.replace(mapping)

    train_df = train_df.apply(pd.to_numeric, errors='coerce')
    test_df = test_df.apply(pd.to_numeric, errors='coerce')

    # anomaly augmentation removed (no-op)

    if train_df.isnull().any().any():
        train_df = train_df.fillna(train_df.mean(numeric_only=True))
    if test_df.isnull().any().any():
        test_df = test_df.fillna(test_df.mean(numeric_only=True))

    # optionally drop zero-variance columns based on train set
    if remove_zero_var:
        nunique = train_df.nunique(dropna=False)
        keep_mask = nunique.values > 1
        if keep_mask.sum() == 0:
            keep_mask[:] = True
        kept_cols = [c for c, k in zip(train_df.columns.tolist(), keep_mask) if k]
        drop_cols = [c for c, k in zip(train_df.columns.tolist(), keep_mask) if not k]
        if len(drop_cols) > 0:
            train_df = train_df[kept_cols]
            test_df = test_df[kept_cols]
            try:
                import os
                os.makedirs('work_dirs', exist_ok=True)
                with open('work_dirs/zero_var_dropped.txt', 'w', encoding='utf-8') as f:
                    for name in drop_cols:
                        f.write(str(name) + '\n')
            except Exception:
                pass

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_df.values.astype(np.float32))
    test_scaled = scaler.transform(test_df.values.astype(np.float32))
    return train_scaled, test_scaled


class TimeSeriesDataset(Dataset):
    def __init__(self, data, seq_length=100, cache_tensor=True):
        self.seq_length = seq_length
        self.cache_tensor = cache_tensor
        if cache_tensor:
            if isinstance(data, np.ndarray):
                if data.dtype != np.float32:
                    data = data.astype(np.float32, copy=False)
                if not data.flags['C_CONTIGUOUS']:
                    data = np.ascontiguousarray(data)
                self.data = torch.from_numpy(data)
            elif isinstance(data, torch.Tensor):
                self.data = data.detach().cpu().to(dtype=torch.float32)
            else:
                self.data = torch.tensor(np.asarray(data), dtype=torch.float32)
        else:
            if isinstance(data, torch.Tensor):
                data = data.detach().cpu().numpy()
            self.data = np.asarray(data)
            if self.data.dtype != np.float32:
                self.data = self.data.astype(np.float32, copy=False)

    def __len__(self):
        total = self.data.shape[0] if self.cache_tensor else self.data.shape[0]
        return max(0, total - self.seq_length)

    def __getitem__(self, idx):
        end = idx + self.seq_length
        if self.cache_tensor:
            window = self.data[idx:end]
            x = window.transpose(0, 1).contiguous()
            y = self.data[end]
        else:
            window = self.data[idx:end]
            x = torch.as_tensor(window, dtype=torch.float32).transpose(0, 1).contiguous()
            y = torch.as_tensor(self.data[end], dtype=torch.float32)
        return x, y


def get_dataloader(
    train_scaled: np.ndarray,
    test_scaled: np.ndarray,
    batch_size: int = 64,
    seq_length: int = 100,
    data_type: str = "train",
    shuffle: bool = True,
    cache_tensor: bool = True,
):
    data = train_scaled if data_type == "train" else test_scaled
    dataset = TimeSeriesDataset(data, seq_length, cache_tensor=cache_tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=(shuffle and data_type == "train"))
