import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# Load Times New Roman font and register globally
font_path = "./times.ttf"
font_prop = font_manager.FontProperties(fname=font_path)
font_manager.fontManager.addfont(font_path)
plt.rcParams["font.family"] = font_prop.get_name()
plt.rcParams["mathtext.fontset"] = "cm"

# Use seaborn color palette (kept; not required for fixed colors)
palette = sns.color_palette("colorblind")

# Explicit colors for optimizers
adamw_color = "red"
nadamw_color = "blue"

# Read and process CIFAR (AdamW & NAdamW)
df_cifar = pd.read_csv("cifar_AdamW_log.csv")
norm_cifar = df_cifar["Model L-inf Norm"].dropna().tolist()

df_cifar_na = pd.read_csv("cifar_NAdamW_log.csv")
norm_cifar_na = df_cifar_na["Model L-inf Norm"].dropna().tolist()

# Read and process ImageNet (AdamW & NAdamW)
df_imagenet = pd.read_csv("imagenet_AdamW_log.csv")
norm_imagenet = df_imagenet["model_linf_norm"].dropna().tolist()

df_imagenet_na = pd.read_csv("imagenet_NAdamW_log.csv")
norm_imagenet_na = df_imagenet_na["model_linf_norm"].dropna().tolist()

# Read and process Megatron (AdamW & NAdamW)
df_megatron = pd.read_csv("megatron_AdamW_log.csv")
norm_megatron_series = df_megatron["Model Linf norm"].dropna()
norm_megatron = norm_megatron_series.tolist()

df_megatron_na = pd.read_csv("megatron_NAdamW_log.csv")
norm_megatron_na = df_megatron_na["Model Linf norm"].dropna().tolist()

x_megatron = list(range(0, 50000, 100))

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(13/1.4, 4/1.4))

# CIFAR plot
axes[0].plot(norm_cifar, color=adamw_color)        # AdamW
axes[0].plot(norm_cifar_na, color=nadamw_color)    # NAdamW
axes[0].set_title("ResNet50 - CIFAR100", fontproperties=font_prop, fontweight='bold', fontsize=15)
axes[0].set_ylabel(r"Model $\ell_\infty$ Norm", rotation=90, fontsize=13)
axes[0].set_xlabel("Epoch", fontsize=13, fontproperties=font_prop)
axes[0].grid(True)
axes[0].set_xticks([0, 20, 40, 60, 80, 100])

# ImageNet plot
axes[1].plot(norm_imagenet, color=adamw_color)         # AdamW
axes[1].plot(norm_imagenet_na, color=nadamw_color)     # NAdamW
axes[1].set_title("ResNet50 - ImageNet", fontproperties=font_prop, fontweight='bold', fontsize=15)
axes[1].set_xlabel("Epoch", fontsize=13, fontproperties=font_prop)
axes[1].grid(True)

# Megatron plot (fixed x-axis)
axes[2].plot(x_megatron, norm_megatron, color=adamw_color)        # AdamW
axes[2].plot(x_megatron, norm_megatron_na, color=nadamw_color)    # NAdamW
axes[2].set_title("GPT2 - OpenWebText", fontproperties=font_prop, fontweight='bold', fontsize=15)
axes[2].set_xlabel("Step", fontsize=13, fontproperties=font_prop)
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
plt.savefig("model_linf_norm_plots.pdf")
print("Saved figure as model_linf_norm_plots.pdf")
