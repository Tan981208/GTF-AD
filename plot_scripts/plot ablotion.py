import numpy as np
import matplotlib.pyplot as plt

# 设置 Times New Roman
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["font.size"] = 10

datasets = ['SWaT', 'SMD', 'WCD']
methods = ['GTF-AD', 'GTF-AD\\G', 'GTF-AD\\F', 'GTF-AD\\T']

# F1 和 AUC 数据
f1 = np.array([
    [0.901, 0.909, 0.782],
    [0.872, 0.856, 0.710],
    [0.887, 0.889, 0.691],
    [0.789, 0.813, 0.644]
])

auc = np.array([
    [0.92, 0.94, 0.89],
    [0.86, 0.82, 0.75],
    [0.89, 0.90, 0.82],
    [0.80, 0.83, 0.61]
])

# 调色板：前4个用于柱状 F1，后4个用于折线 AUC
PALETTE = [
    '#274853', '#297270', '#299d8f', '#8ab07c',
    '#A30543', '#e7c66b', '#f3a361', '#e66d50'
]

x = np.arange(len(datasets))
width = 0.18

fig, ax1 = plt.subplots(figsize=(8, 4))

# 画 F1 的柱状图
for i, m in enumerate(methods):
    ax1.bar(
        x + (i - 1.5) * width, f1[i], width,
        color=PALETTE[i], edgecolor='black',
        label=f'{m} F1', zorder=2
    )

ax1.set_xticks(x)
ax1.set_xticklabels(datasets)
ax1.set_ylabel('F1 Score')
ax1.set_ylim(0, 1.0)

# 为 AUC 创建第二个坐标轴
ax2 = ax1.twinx()
ax2.set_ylim(0, 1.0)
ax2.set_ylabel('AUC')

# 画 AUC 折线和点
for i, m in enumerate(methods):
    auc_color = PALETTE[4 + i]
    offsets = x + (i - 1.5) * width

    ax2.plot(
        offsets, auc[i],
        marker='o', linestyle='-', linewidth=2.2,
        color=auc_color, label=f'{m} AUC', zorder=3
    )
    ax2.scatter(
        offsets, auc[i],
        color=auc_color, edgecolors='black', zorder=4
    )

# 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(
    lines1 + lines2, labels1 + labels2,
    bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9
)

plt.title('Ablation Study Results (F1 and AUC)', fontsize=12)  # <-- 修改后的标题
plt.tight_layout()
plt.show()
