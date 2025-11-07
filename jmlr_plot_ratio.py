import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# Load Times New Roman font and register globally
font_path = "./times.ttf"
font_prop = font_manager.FontProperties(fname=font_path)
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams["font.weight"] = "bold"

# Use seaborn color palette (kept for minimal changes; not required)
palette = sns.color_palette("colorblind")

# Explicit colors for the two optimizers
adamw_color = "red"
nadamw_color = "blue"

# Read and process CIFAR (AdamW & NAdamW)
df_cifar = pd.read_csv("cifar_AdamW_log.csv")
gnr_cifar = df_cifar["Gradient Norm Ratio"].dropna().tolist()

df_cifar_na = pd.read_csv("cifar_NAdamW_log.csv")
gnr_cifar_na = df_cifar_na["Gradient Norm Ratio"].dropna().tolist()

# Read and process ImageNet (AdamW & NAdamW)
df_imagenet = pd.read_csv("imagenet_AdamW_log.csv")
gnr_imagenet = df_imagenet["ratio"].dropna().tolist()

df_imagenet_na = pd.read_csv("imagenet_NAdamW_log.csv")
gnr_imagenet_na = df_imagenet_na["ratio"].dropna().tolist()

# Read and process Megatron (AdamW & NAdamW)
df_megatron = pd.read_csv("megatron_AdamW_log.csv")
gnr_megatron_series = df_megatron["Gradient norm ratio"].dropna()
gnr_megatron = gnr_megatron_series.tolist()

df_megatron_na = pd.read_csv("megatron_NAdamW_log.csv")
gnr_megatron_na = df_megatron_na["Gradient norm ratio"].dropna().tolist()

x_megatron = list(range(0, 50000, 100))

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(13/1.4, 4/1.4))

# CIFAR plot
axes[0].plot(gnr_cifar, color=adamw_color)      # AdamW
axes[0].plot(gnr_cifar_na, color=nadamw_color)  # NAdamW
axes[0].set_ylabel("Gradient Norm Ratio", rotation=90, fontproperties=font_prop, fontsize=13, fontweight="bold")
axes[0].set_xlabel("Epoch", fontsize=13, fontweight="bold", fontproperties=font_prop)
axes[0].grid(True)
axes[0].set_xticks([0, 20, 40, 60, 80, 100])

# ImageNet plot
axes[1].plot(gnr_imagenet, color=adamw_color)       # AdamW
axes[1].plot(gnr_imagenet_na, color=nadamw_color)   # NAdamW
axes[1].set_xlabel("Epoch", fontsize=13, fontweight="bold", fontproperties=font_prop)
axes[1].grid(True)

# Megatron plot (fixed x-axis)
axes[2].plot(x_megatron, gnr_megatron, color=adamw_color)        # AdamW
axes[2].plot(x_megatron, gnr_megatron_na, color=nadamw_color)    # NAdamW
axes[2].set_xlabel("Step", fontsize=13, fontweight="bold", fontproperties=font_prop)
axes[2].grid(True)
xticks = [0, 10000, 20000, 30000, 40000, 50000]
xtick_labels = ['0', '10k', '20k', '30k', '40k', '50k']
axes[2].set_xticks(xticks)
axes[2].set_xticklabels(xtick_labels)

# Apply font to tick labels
for ax in axes:
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontproperties(font_prop)

plt.tight_layout()
plt.savefig("gradient_norm_ratio_plots.pdf")
print("Saved figure as gradient_norm_ratio_plots.pdf")
