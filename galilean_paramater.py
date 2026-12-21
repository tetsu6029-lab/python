import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams['font.family'] = 'IPAexGothic'

# ==========================================
# 1. データ定義
#    各リストの順番: [Io, Europa, Ganymede, Callisto]
#    r   : 軌道位置 [R_J]
#    M   : 質量 [10^25 g]  (※ kg なら 1e22 で割る)
#    ice : 氷質量比 [wt%]
# ==========================================
sat_names = ["Io", "Europa", "Ganymede", "Callisto"]

# 観測値（実際のガリレオ衛星）
obs = {
    "r":   np.array([5.89,  9.38, 14.8, 26.3]),
    "M":   np.array([8.93,  4.80, 14.8, 10.8]),
    "ice": np.array([0,  6-9,  46-48,  49-55]),
}

# 先行研究（Vis: beta.py の最終値に差し替えてください）
data_vis = {
    "r":   np.array([5.89,  9.35, 14.8, 23.6]),
    "M":   np.array([9.14,  6.98, 15.8,  8.08]),
    "ice": np.array([0.28,  11,  50,  50]),
}

# 本研究（Vis+Irr: central_flax.py の最終値に差し替えてください）
data_vis_irr = {
    "r":   np.array([5.89,  9.35, 5.89, 14.84]),
    "M":   np.array([9.33,  6.51, 5.05,  13.2]),
    "ice": np.array([0.2,  10.9,  0.40,  50]),
}

# ==========================================
# 2. プロット作成
# ==========================================
fig, ax = plt.subplots(figsize=(8.5, 6.0))

cmap = "coolwarm_r"  # 岩石(0.0)=赤系、氷(0.5)=青系（好みで "viridis", "YlGnBu" 等に変更可）
vmin, vmax = 0.0, 0.5

# (1) 先行研究 (△) -> 本研究 (●) への細い矢印
for i in range(len(sat_names)):
    ax.annotate(
        "",
        xy=(data_vis_irr["r"][i], data_vis_irr["M"][i]),      # 矢印の先端（本研究）
        xytext=(data_vis["r"][i], data_vis["M"][i]),          # 矢印の始点（先行研究）
        arrowprops=dict(
            arrowstyle="-|>",
            color="0.35",
            lw=1.1,
            mutation_scale=11,
            shrinkA=6,   # 始点マーカーとの余白 [pt]
            shrinkB=6,   # 終点マーカーとの余白 [pt]
        ),
        zorder=2,
    )

# (2) 先行研究（Vis）：△・少し薄め
ax.scatter(
    data_vis["r"], data_vis["M"],
    c=data_vis["ice"], cmap=cmap, vmin=vmin, vmax=vmax,
    marker="^", s=110, alpha=0.55,
    edgecolors="0.3", linewidths=0.8,
    zorder=3,
)

# (3) 本研究（Vis+Irr）：●・濃いめ
sc = ax.scatter(
    data_vis_irr["r"], data_vis_irr["M"],
    c=data_vis_irr["ice"], cmap=cmap, vmin=vmin, vmax=vmax,
    marker="o", s=120, alpha=1.0,
    edgecolors="black", linewidths=1.0,
    zorder=4,
)

# (4) 観測値（実際のガリレオ衛星）：★・黒枠
ax.scatter(
    obs["r"], obs["M"],
    c=obs["ice"], cmap=cmap, vmin=vmin, vmax=vmax,
    marker="*", s=240, alpha=1.0,
    edgecolors="black", linewidths=1.0,
    zorder=5,
)

# 衛星名のラベルを観測値の近くに配置
for i, name in enumerate(sat_names):
    ax.annotate(
        name,
        (obs["r"][i], obs["M"][i]),
        textcoords="offset points",
        xytext=(0, 10),
        ha="center",
        fontsize=10,
        fontweight="bold",
    )

# カラーバー（氷質量比）
cbar = fig.colorbar(sc, ax=ax, pad=0.02)
cbar.set_label("氷質量比 (Ice Mass Fraction)", fontsize=11)

# マーカー形状の凡例
legend_handles = [
    Line2D([0], [0], marker="*", color="w", label="観測値（ガリレオ衛星）",
           markerfacecolor="0.6", markeredgecolor="black", markersize=13),
    Line2D([0], [0], marker="^", color="w", label="先行研究 (Vis)",
           markerfacecolor="0.6", markeredgecolor="0.3", alpha=0.55, markersize=9),
    Line2D([0], [0], marker="o", color="w", label="本研究 (Vis+Irr)",
           markerfacecolor="0.6", markeredgecolor="black", markersize=9),
    Line2D([0], [0], color="0.35", lw=1.1, marker=">", markersize=5, label="モデル変更による変化"),
]
ax.legend(handles=legend_handles, loc="upper left", frameon=True, fontsize=9.5)

# 軸設定（必要に応じて yscale / xscale を 'log' に変更）
ax.set_xlabel(r"軌道位置 [$R_J$]", fontsize=12)
ax.set_ylabel(r"質量 [$10^{25}\ \mathrm{g}$]", fontsize=12)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(4.5, 40.0)
ax.grid(True, which="both", linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("galilean_comparison_scatter.png", dpi=200)
plt.show()