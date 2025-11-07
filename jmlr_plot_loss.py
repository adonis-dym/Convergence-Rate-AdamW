import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# Load Times New Roman from the local TTF file
times_new_roman = font_manager.FontProperties(fname="./times.ttf")  # <- Use correct path

# Keep seaborn import; explicit colors for clarity
adamw_color = "red"
nadamw_color = "blue"

# Read and process CIFAR (AdamW & NAdamW)
df_cifar = pd.read_csv("cifar_AdamW_log.csv")
loss_cifar = df_cifar["Average Training Loss"].dropna().tolist()

df_cifar_na = pd.read_csv("cifar_NAdamW_log.csv")
loss_cifar_na = df_cifar_na["Average Training Loss"].dropna().tolist()

# Read and process ImageNet (AdamW & NAdamW)
df_imagenet = pd.read_csv("imagenet_AdamW_log.csv")
loss_imagenet = df_imagenet["sum_loss"].dropna().tolist()
loss_imagenet = [x / 1281167 for x in loss_imagenet]

df_imagenet_na = pd.read_csv("imagenet_NAdamW_log.csv")
loss_imagenet_na = df_imagenet_na["sum_loss"].dropna().tolist()
loss_imagenet_na = [x / 1281167 for x in loss_imagenet_na]

# Read and process Megatron (AdamW & NAdamW)
df_megatron = pd.read_csv("megatron_AdamW_log.csv")
loss_megatron = df_megatron["Average Sample loss"].dropna().tolist()

df_megatron_na = pd.read_csv("megatron_NAdamW_log.csv")
loss_megatron_na = df_megatron_na["Average Sample loss"].dropna().tolist()

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(13/1.4, 4/1.4))

# CIFAR
axes[0].plot(loss_cifar, color=adamw_color)   # AdamW
axes[0].plot(loss_cifar_na, color=nadamw_color)  # NAdamW
axes[0].set_title("ResNet50 - CIFAR100", fontproperties=times_new_roman, fontweight='bold', fontsize=15)
axes[0].set_ylabel("Average Training Loss", rotation=90, fontproperties=times_new_roman, fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch", fontproperties=times_new_roman, fontsize=13)
axes[0].grid(True)

# ImageNet
axes[1].plot(loss_imagenet, color=adamw_color)    # AdamW
axes[1].plot(loss_imagenet_na, color=nadamw_color)  # NAdamW
axes[1].set_title("ResNet50 - ImageNet", fontproperties=times_new_roman, fontweight='bold', fontsize=15)
axes[1].set_xlabel("Epoch", fontproperties=times_new_roman, fontsize=13)
axes[1].grid(True)

# Megatron (keep your original fixed x-axis)
axes[2].plot(range(0, 50000, 100), loss_megatron, color=adamw_color)      # AdamW
axes[2].plot(range(0, 50000, 100), loss_megatron_na, color=nadamw_color)  # NAdamW
axes[2].set_title("GPT2 - OpenWebText", fontproperties=times_new_roman, fontweight='bold', fontsize=15)
axes[2].set_xlabel("Step", fontproperties=times_new_roman, fontsize=13)
axes[2].grid(True)
xticks = [0, 10000, 20000, 30000, 40000, 50000]
xtick_labels = ['0', '10k', '20k', '30k', '40k', '50k']
axes[2].set_xticks(xticks)
axes[2].set_xticklabels(xtick_labels, fontproperties=times_new_roman)

# === Pad ytick labels with spaces ===


def pad_ytick_labels(ax, total_width=6):
    yticks = ax.get_yticks()
    ylabels = [f"{tick:.0f}" if tick == int(tick) else f"{tick:.2f}" for tick in yticks]
    padded_labels = [label.rjust(total_width) for label in ylabels]
    ax.set_yticklabels(padded_labels, fontproperties=times_new_roman)


for ax in axes:
    pad_ytick_labels(ax)

# Optional: Set font for x tick labels
for ax in axes:
    for label in ax.get_xticklabels():
        label.set_fontproperties(times_new_roman)

plt.tight_layout()
plt.savefig("training_loss_plots.pdf")
print("Saved figure as training_loss_plots.pdf (no legends)")
