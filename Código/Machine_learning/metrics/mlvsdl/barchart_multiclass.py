import numpy as np
import matplotlib.pyplot as plt

metrics = ["Accuracy", "M. Precision", "M. Recall", "M. F1", "Weighted-F1"]

mlp = [0.929, 0.929, 0.925, 0.927, 0.929]
bert = [0.928, 0.929, 0.925, 0.928, 0.930]

COLOR_MLP = "#3182bd"   
COLOR_BERT = "#f16913" 

VALUE_ROTATION = 45 

x = np.arange(len(metrics))
width = 0.32         
gap = 0.08

fig, ax = plt.subplots(figsize=(9, 5.5))

offset = width / 2 + gap / 2
bars_mlp = ax.bar(x - offset, mlp, width, label="MLP",
                  color=COLOR_MLP, edgecolor="white", linewidth=0.8)
bars_bert = ax.bar(x + offset, bert, width, label="BERT",
                   color=COLOR_BERT, edgecolor="white", linewidth=0.8)

ax.set_ylabel("Score", fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=15)
ax.tick_params(axis="y", labelsize=14)

ax.set_ylim(0.90, 0.945)

ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)

ax.legend(fontsize=14, frameon=False, loc="upper left", ncol=2)

for bars in [bars_mlp, bars_bert]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="left",
            va="bottom",
            rotation=VALUE_ROTATION,
            rotation_mode="anchor",
            fontsize=12,
        )

plt.tight_layout()
plt.savefig("ml_vs_dl_multiclass_performance.png", dpi=500, bbox_inches="tight")
plt.show()