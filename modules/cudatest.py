import torch
import numpy as np
import pandas as pd
if torch.cuda.is_available():
    device = torch.cuda.get_device_name(0)
    print(f"当前GPU型号: {device}")
else:
    print("未检测到可用的GPU")


print("NumPy version:", np.__version__)
print("pandas version:", pd.__version__)