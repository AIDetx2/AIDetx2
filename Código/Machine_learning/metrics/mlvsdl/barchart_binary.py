import numpy as np
import matplotlib.pyplot as plt

metrics = ["Accuracy", "Precision", "Recall", "F1", "AUROC", "AUPRC"]

mlp = [0.931, 0.931, 0.931, 0.931, 0.931, 0.931]
bert = [0.949, 0.945, 0.946, 0.946, 0.949, 0.948]

COLOR_MLP = "#1f77b4"    
COLOR_BERT = "#ff7f0e"

VALUE_ROTATION = 45

x = np.arange(len(metrics))
width = 0.32 
gap = 0.08            

fig, ax = plt.subplots(figsize=(10, 5.5))

offset = width / 2 + gap / 2
bars_mlp = ax.bar(x - offset, mlp, width, label="MLP",
                  color=COLOR_MLP, edgecolor="white", linewidth=0.8)
bars_bert = ax.bar(x + offset, bert, width, label="BERT",
                   color=COLOR_BERT, edgecolor="white", linewidth=0.8)

ax.set_ylabel("Score", fontsize=16)
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=15)
ax.tick_params(axis="y", labelsize=14)

ax.set_ylim(0.90, 0.975)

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
plt.savefig("ml_vs_dl_binary_performance.png", dpi=500, bbox_inches="tight")
plt.savefig("ml_vs_dl_binary_performance.pdf", bbox_inches="tight")
plt.show()