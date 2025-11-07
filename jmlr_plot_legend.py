import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

# Load Times New Roman
times_new_roman = font_manager.FontProperties(fname="./times.ttf")

adamw_color = "red"
nadamw_color = "blue"

# 建议适当缩小高度；外部留白主要由 figsize + tight_layout 控制
fig, ax = plt.subplots(figsize=(2.6, 0.35))

# legend 句柄
handles = [
    Line2D([0], [0], color=adamw_color, lw=2),
    Line2D([0], [0], color=nadamw_color, lw=2),
]
labels = ["AdamW", "NAdamW"]

# 用 ax.legend（而非 fig.legend），并开启边框
leg = ax.legend(
    handles, labels,
    loc="center", ncol=2,
    prop=times_new_roman,
    frameon=True, framealpha=1.0,  # 方框+不透明
    fancybox=True,                # 直角框；想要圆角可设 True
    borderpad=0.5,                # 框内留白（调小更紧）
    columnspacing=4.0,
)

# 细化边框线宽
leg.get_frame().set_linewidth(0.8)

# 关闭坐标轴
ax.axis("off")

# 外部留白交给 tight_layout；pad 越小外边距越小
plt.tight_layout(pad=0.0)

# 直接保存（不使用 bbox_inches='tight'，避免把边框“贴掉”）
plt.savefig("legend.pdf", format="pdf")
print("Saved legend as legend.pdf")
