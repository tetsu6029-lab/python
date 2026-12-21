import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'IPAexGothic'

# ==========================================
# 1. パラメータ設定 (時間は Myr、光度は L_sun 単位)
# ==========================================
L_sun = 3.828e33  # 太陽光度 [erg/s]

t_gap = 1.0       # ギャップ形成時刻 [Myr]
t_dep = 30.0      # 円盤散逸時刻 [Myr]
    

L_gap = 1.5e-5    # t = t_gap での木星光度 [L_sun]
L_dep = 3.0e-7    # t = t_dep での木星光度 [L_sun]

# ==========================================
# 2. 木星光度の計算関数
# ==========================================
def calculate_L_jupiter(t_myr):
    """時間 t [Myr] に対する木星光度 [L_sun] を返す"""
    return np.where(
        t_myr <= t_gap,
        L_gap,
        L_gap * (L_dep / L_gap) ** ((t_myr - t_gap) / (t_dep - t_gap))
    )

# ==========================================
# 3. データ生成とグラフ描画
# ==========================================
t_myr = np.linspace(0.0, t_dep, 500)
L_jup = calculate_L_jupiter(t_myr)
# erg/s 単位でプロットしたい場合は下の行のコメントを外して L_jup の代わりに使う
# L_jup_cgs = L_jup * L_sun

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(t_myr, L_jup, color='tab:orange', linewidth=2.2, label=r'$L_{\mathrm{jupiter}}$')

ax.axvline(t_gap, color='gray', linestyle='--', linewidth=1.0,label=fr'$t_{{\mathrm{{gap}}}} = {t_gap}\ \mathrm{{Myr}}$')

ax.set_xlabel('Time [Myr]', fontsize=16)
ax.set_ylabel(r'Jupiter Luminosity [$L_\odot$]', fontsize=16)
ax.set_title('木星の光度進化', fontsize=13)
ax.set_yscale('log')
ax.set_xlim(0, t_dep)
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(fontsize=16)

plt.tight_layout()
plt.savefig('jupiter_luminosity.png', dpi=200)
plt.show()