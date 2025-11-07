import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import ScalarFormatter
from matplotlib import font_manager

# Load Times New Roman font and register globally
font_path = "./times.ttf"
font_prop = font_manager.FontProperties(fname=font_path)
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams["mathtext.fontset"] = "stix"

# Use seaborn color palette (kept for minimal changes)
palette = sns.color_palette("colorblind")

# Explicit colors for optimizers
adamw_color = "red"
nadamw_color = "blue"

# Read and process CIFAR (AdamW & NAdamW)
df_cifar = pd.read_csv("cifar_AdamW_log.csv")
noise_cifar_series = df_cifar["Noise L2 Norm"].dropna()
noise_cifar = (noise_cifar_series ** 2 / 23705252).tolist()

df_cifar_na = pd.read_csv("cifar_NAdamW_log.csv")
noise_cifar_series_na = df_cifar_na["Noise L2 Norm"].dropna()
noise_cifar_na = (noise_cifar_series_na ** 2 / 23705252).tolist()

# Read and process ImageNet (AdamW & NAdamW)
df_imagenet = pd.read_csv("imagenet_AdamW_log.csv")
noise_imagenet_series = df_imagenet["noise_l2_norm"].dropna()
noise_imagenet = (noise_imagenet_series ** 2 / 25557032).tolist()

df_imagenet_na = pd.read_csv("imagenet_NAdamW_log.csv")
noise_imagenet_series_na = df_imagenet_na["noise_l2_norm"].dropna()
noise_imagenet_na = (noise_imagenet_series_na ** 2 / 25557032).tolist()

# Read and process Megatron (AdamW & NAdamW)
df_megatron = pd.read_csv("megatron_AdamW_log.csv")
noise_megatron_series = df_megatron["Noise L2 norm"].dropna()
noise_megatron = (noise_megatron_series ** 2 / 124279296).tolist()

df_megatron_na = pd.read_csv("megatron_NAdamW_log.csv")
noise_megatron_series_na = df_megatron_na["Noise L2 norm"].dropna()
noise_megatron_na = (noise_megatron_series_na ** 2 / 124279296).tolist()

x_megatron = list(range(0, 50000, 100))

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(13 / 1.4, 4.2 / 1.4))


def apply_scalar_format(ax):
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(formatter)
    ax.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
    ax.yaxis.offsetText.set_visible(False)


# CIFAR plot
axes[0].plot(noise_cifar, color=adamw_color)        # AdamW
axes[0].plot(noise_cifar_na, color=nadamw_color)    # NAdamW
axes[0].set_ylabel(r"Magnitude of $\sigma_s^2/d$", rotation=90, fontsize=13)
axes[0].grid(True)
axes[0].set_xticks([0, 20, 40, 60, 80, 100])
axes[0].set_xlabel("Epoch", fontsize=13)
apply_scalar_format(axes[0])

# ImageNet plot
axes[1].plot(noise_imagenet, color=adamw_color)         # AdamW
axes[1].plot(noise_imagenet_na, color=nadamw_color)     # NAdamW
axes[1].grid(True)
axes[1].set_xlabel("Epoch", fontsize=13)
apply_scalar_format(axes[1])

# Megatron plot
axes[2].plot(x_megatron, noise_megatron, color=adamw_color)         # AdamW
axes[2].plot(x_megatron, noise_megatron_na, color=nadamw_color)     # NAdamW
axes[2].grid(True)
axes[2].set_xticks([0, 10000, 20000, 30000, 40000, 50000])
axes[2].set_xticklabels(['0', '10k', '20k', '30k', '40k', '50k'])
axes[2].set_xlabel("Step", fontsize=13)
apply_scalar_format(axes[2])

# Apply custom font to all tick labels
for ax in axes:
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font_prop)

plt.tight_layout()

# --- Add LaTeX-style offset labels above each subplot ---
offset_labels = [r'$\times 10^{-6}$', r'$\times 10^{-9}$', r'$\times 10^{-10}$']
for ax, label in zip(axes, offset_labels):
    pos = ax.get_position()
    x = pos.x0
    y = pos.y1 + 0.01
    fig.text(x, y, label, ha='left', va='bottom', fontsize=11)

# Save the figure
plt.savefig("noise_magnitude.pdf", format='pdf', bbox_inches='tight')
print("Saved figure as noise_magnitude.pdf")
plt.show()
