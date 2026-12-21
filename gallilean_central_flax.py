import numpy as np
import matplotlib.pyplot as plt
import math
import scipy.integrate as integrate
from scipy.optimize import newton, brentq

plt.rcParams['font.family'] = 'IPAexGothic'

# --- 物理定数 ---
G = 6.6743e-8             # 万有引力定数 (cm^3/g/s^2)
sigma_sb = 5.67e-5         # ステファン・ボルツマン定数 (W/cm^2/K^4)
r_gg = 1.27e-7              # 粒子とガスの面密度比
k_B = 1.380649e-16         # ボルツマン定数 (erg/K)
m_g = 3.9e-24              # ガスの平均分子質量 (g)
alpha = 1.0e-4              # 乱流の強さ
M_J = 1.90e30              # 木星質量（g）
t_gap = 1.0e6              # ギャップ形成時の時間（yr）
R_J = 7.15e9               # 木星半径（cm）
x = 0.0026                 # ダストとガスの降着比
C_D = 0.5                  # 抵抗係数 
C_p = 1.4e7               # 比熱 (erg/g/K)
L_sun = 3.828e33          # 太陽光度 (erg/s) ※CGS単位系に合わせました
s_const = 2.0             # zs / Hg の比（円盤表面の高さを決める定数）
gamma = 1.4
au_cm = 1.495978707e13     # 1天文単位 (cm)
a_J = 5.2 * au_cm          # 太陽から木星までの距離 (cm)
L_sun_early = 0.70 * L_sun # 形成初期の太陽光度 (現在の75%)
T_bg = (L_sun_early / (16.0 * np.pi * a_J**2 * sigma_sb))**0.25 # 太陽輻射による木星軌道付近の平衡温度 
rho_ice = 1.4              # 氷の密度 (g/cm^3)
rho_rock = 3.0             # 岩石の密度 (g/cm^3)
rho_int= 1.4e-1                # ダストの内部密度 (g/cm^3)
M_earth = 5.972e27  # 地球質量 [g]
M_sun   = 1.989e33  # 太陽質量 [g]

# ====================
# ======================
# 事前準備：物理量を計算する関数群
# ==========================================

# 時間t[yr]における中心惑星質量 M_cp [M_J] を計算する関数
def calculate_M_cp(t, t_gap):
    M_cp_gap = 0.4                  # t_gap における初期質量 [M_J]
    M_dot_g_gap = 0.2e-6            # ギャップ形成時のガス降着率 [M_J / yr]
    t_dep = 3.0e6                   # ガス枯渇のタイムスケール [yr]

    if t <= t_gap:
        return M_cp_gap
    else:
        M_cp = M_cp_gap + M_dot_g_gap * t_dep * (1 - math.exp(-(t - t_gap) / t_dep))
        return M_cp

# 衛星質量 M_s と 中心惑星質量 M_cp から質量比 mu_s を計算する関数
def calculate_mu_s(M_s, M_cp): 
    return M_s / M_cp

# ガスのフラックス (M_dot_g) を計算する関数
def calculate_mdot_g(t, t_gap):
    M_dot_g_gap = 0.2e-6
    t_dep = 3.0e6
    if t > t_gap:
        M_dot_g = M_dot_g_gap * math.exp(-(t - t_gap) / t_dep)
    else:
        M_dot_g = M_dot_g_gap
    return M_dot_g

# 木星の光度 L_cp [erg/s] を時間発展で計算する関数 (Marley 2007 + 降着光度)
def calculate_L_cp(t, t_gap, return_components=False):
    t_end = 3.0e7
    L_gap = 1.5e-5 * L_sun      # ギャップ形成時の収縮光度 [erg/s]
    L_end = 3.0e-7 * L_sun      # 計算終了時 (t = 30 Myr) の収縮光度 [erg/s]
    r_cav = 5.89 * R_J          # キャビティ内縁半径 [cm]
    sec_yr = 365.25 * 24.0 * 3600.0

    # 1. 収縮光度 L_cont [erg/s]
    if t <= t_gap:
        L_cont = L_gap
    else:
        log_L = math.log10(L_gap) + (t - t_gap) / (t_end - t_gap) * (math.log10(L_end) - math.log10(L_gap))
        L_cont = 10.0**log_L

    # 2. 降着光度 L_acc [erg/s]

    mdot_g_cgs = calculate_mdot_g(t, t_gap) * M_J / sec_yr
    M_cp_cgs = calculate_M_cp(t, t_gap) * M_J
    L_acc = G * M_cp_cgs * mdot_g_cgs * (1.0 / R_J - 1.0 / (2.0 * r_cav))
    L_tot = L_cont + L_acc

    if return_components:
        return L_tot, L_cont, L_acc
    return L_tot
    
    

# 円盤ガスの中面温度（T_d）、面密度を計算する関数
# q_guess: 温度勾配の推定値（放射優勢円盤の標準値 0.5 をデフォルトとする）
def calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r, alpha, r_gg, L_cp, q_guess=0.5, return_components=False):
    # ガス枯渇時の安全装置
    if M_dot_g_kg_s <= 1e-15:
        if return_components:
            return 10.0, 1e-15, 0.0, 0.0, T_bg
        return 10.0, 1e-15

    Omega_K = np.sqrt(G * M_cp_kg / r**3)
    
    # 粘性加熱のエネルギー (Q / 2)
    Q_half = (3.0 * G * M_cp_kg * M_dot_g_kg_s) / (8.0 * np.pi * r**3)
    
    def balance_equation(T_d):
        if T_d <= 0:
            return -1e10
            
        c_s = np.sqrt((k_B * T_d) / m_g)
        H_g = c_s / Omega_K
        
        # 中心星からの輻射エネルギー (F_in)
        derivative_term = 0.5 * s_const * (H_g / r) * (1.0 - q_guess)
        F_in = 0.5 * (L_cp / (4.0 * np.pi * r**2)) * derivative_term

        #  太陽からの輻射エネルギーフラックス (F_sun)
        F_sun = sigma_sb * T_bg**4

        # 面密度とガス圧力の計算
        Sigma_g = (M_dot_g_kg_s * Omega_K) / (3.0 * np.pi * alpha * c_s**2)
        rho_g = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
        P_gas = rho_g * c_s**2

        # --- 追加: クラウジウス・クラペイロン式による動的スノーライン計算 ---
        X_H2O = 1.7e-4  # 水のモル分率 (Oka et al. 2011により参考)
        P_H2O = max(X_H2O * P_gas, 1e-20)  # ゼロ割り防止
        T_snow = 6070.0 / (30.86 - np.log(P_H2O))

        # オパシティ
        if T_d < T_snow:
            kappa = 450.0 * (T_d / T_snow)**2 * r_gg  # 氷が存在する領域
        else:
            kappa = 450.0 * r_gg                      # 岩石のみの領域
            
        tau = kappa * Sigma_g
        tau = max(tau, 1e-10)
        
        # 【修正ポイント】粘性加熱と輻射加熱を分離する
        # 1. 粘性加熱（内部の摩擦熱）には光学厚みの効果(g_visc)がかかる
        g_visc_4 = (3.0 / 8.0) * tau + 1.0 / (4.8 * tau)
        T_visc_4 = (Q_half / sigma_sb) * g_visc_4
        
        # 2. 輻射加熱（外部からの光）は直接足し合わせる
        T_irr_4 = F_in / sigma_sb
        T_sun_4 = F_sun / sigma_sb

        # 3. 両方のエネルギーを足して実際の温度にする
        T_d_calc = (T_visc_4 + T_irr_4 + T_sun_4)**0.25
        
        return T_d - T_d_calc

    # ニュートン法の初期推測値
    T_guess = (Q_half / sigma_sb)**0.25
    if T_guess <= 0:
        T_guess = 10.0
    
    try:
        T_d_solution = newton(balance_equation, x0=T_guess)
    except RuntimeError:
        print(f"警告: ニュートン法が収束しませんでした (r={r/R_J:.2f} R_J)")
        if return_components:
            return np.nan, np.nan, np.nan, np.nan, np.nan
        return np.nan, np.nan
        
    c_s_final = np.sqrt((k_B * T_d_solution) / m_g)
    Sigma_g_final = (M_dot_g_kg_s * Omega_K) / (3.0 * np.pi * alpha * c_s_final**2)

    # ★ 追加: 各加熱成分を返すモード
    if return_components:
        H_g_final = c_s_final / Omega_K
        rho_g_final = Sigma_g_final / (np.sqrt(2.0 * np.pi) * H_g_final)
        P_gas_final = rho_g_final * c_s_final**2
        
        X_H2O = 1.7e-4
        P_H2O_final = max(X_H2O * P_gas_final, 1e-20)
        T_snow_final = 6070.0 / (30.86 - np.log(P_H2O_final))
        
        if T_d_solution < T_snow_final:
            kappa_final = 450.0 * (T_d_solution / T_snow_final)**2 * r_gg
        else:
            kappa_final = 450.0 * r_gg
            
        tau_final = max(kappa_final * Sigma_g_final, 1e-10)
        g_visc_4 = (3.0 / 8.0) * tau_final + 1.0 / (4.8 * tau_final)
        
        # 各成分を温度 [K] に換算
        T_visc = ((Q_half / sigma_sb) * g_visc_4)**0.25
        
        derivative_term = 0.5 * s_const * (H_g_final / r) * (1.0 - q_guess)
        F_in_final = 0.5 * (L_cp / (4.0 * np.pi * r**2)) * derivative_term
        T_irr = (max(F_in_final, 0.0) / sigma_sb)**0.25
        
        T_sun = T_bg
        
        return T_d_solution, Sigma_g_final, T_visc, T_irr, T_sun
    
    return T_d_solution, Sigma_g_final


# 中心差分法を用いて、反復計算で正確なべき指数 p と q を計算する関数
def calculate_p_q(M_cp_kg, M_dot_g_kg_s, r, alpha, r_gg, L_cp):
    global q_total_count, q_non_converge_count  # ★ 必ず def の直下に書く
    q_total_count += 1                          # ★ その次にカウントアップ
    
    dr = r * 1e-3
    r_minus = r - dr
    r_plus  = r + dr
    
    # 最初の推測値
    q_current = 0.5
    p_current = 1.0 # pの初期推測値（今回は計算ループに影響しませんが念のため）
    
    # 最大10回まで反復計算をして、本当の q を探る
    for _ in range(10):
        # 今の q_current を使って少し内側と外側の温度を計算
        T_d_minus, Sigma_g_minus = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r_minus, alpha, r_gg, L_cp, q_guess=q_current)
        T_d_plus, Sigma_g_plus   = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r_plus, alpha, r_gg, L_cp, q_guess=q_current)
        
        # 新しい p と q を計算
        d_ln_Sigma_g = np.log(Sigma_g_plus) - np.log(Sigma_g_minus)
        d_ln_r = np.log(r_plus) - np.log(r_minus)
        p_new = -(d_ln_Sigma_g / d_ln_r)
        
        d_ln_T_d = np.log(T_d_plus) - np.log(T_d_minus)
        q_new = -(d_ln_T_d / d_ln_r)
        
        # 新しい q と古い q の差が 0.001 以下（ほぼ一致）になったらループ終了
        if abs(q_new - q_current) < 1e-3:
            q_current = q_new
            p_current = p_new
            break
            
        # 一致しなかったら、新しい q を次の計算に回す
        q_current = q_new
        p_current = p_new

        # ★ 追加: forループがbreakされずに10回完走してしまった場合のみここを通る
    else:
        q_non_converge_count += 1

    return p_current, q_current

# --- 追加: 円盤ガス総質量を計算する関数 ---
def calculate_disk_mass(M_cp_kg, M_dot_g_kg_s, alpha, r_gg, L_cp):
    r_in = 1.0 * R_J       # 円盤の内縁（木星表面）
    r_out = 150.0 * R_J    # 円盤の外縁（木星半径の150倍を仮定）

    # 内側から外側まで、対数間隔で50個の計算ポイントを作る
    r_array = np.logspace(np.log10(r_in), np.log10(r_out), 50)
    sigma_array = []

    # 各ポイントでの面密度を計算
    for r_val in r_array:
        _, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r_val, alpha, r_gg, L_cp, q_guess=0.5)
        sigma_array.append(Sigma_g)

    sigma_array = np.array(sigma_array)

    # ∫ 2π r Σ_g dr を台形積分で計算
    integrand = 2.0 * np.pi * r_array * sigma_array
    mass_g = np.trapezoid(integrand, r_array)

    # グラム(g)から木星質量(M_J)の単位に変換して返す
    return mass_g / M_J


# ---------------------------------------------------------
# 【変更】ペブルのバトンパス方式に対応したストークス数計算関数
# ---------------------------------------------------------
def calculate_st_p_integrated_relay(M_cp_kg, M_dot_g_kg_s, alpha, r_gg, L_cp, current_M_dot_p, target_r, start_r, start_R_d, rho_int):
    if M_dot_g_kg_s <= 1e-15 or current_M_dot_p <= 1e-15:
        return 1e-10, start_R_d

    # 距離が近い（あるいは追い越している）場合は積分せずそのまま返す
    if target_r >= start_r:
        R_d = start_R_d
    else:
        # 衛星と衛星の間の短い距離だけを積分するので、ステップ数は 10 回
        N_steps = 10 
        r_grid = np.logspace(np.log10(start_r), np.log10(target_r), N_steps)
        R_d = start_R_d
        
        for i in range(N_steps - 1):
            r_curr = r_grid[i]
            r_next = r_grid[i+1]
            dr = r_next - r_curr
            
            # p, q = calculate_p_q(M_cp_kg, M_dot_g_kg_s, r_curr, alpha, r_gg, L_cp)
            T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r_curr, alpha, r_gg, L_cp, q_guess=0.5)
            if np.isnan(T_d): continue
                
            v_K = np.sqrt(G * M_cp_kg / r_curr)
            Omega_K = v_K / r_curr
            c_s = np.sqrt((k_B * T_d) / m_g)
            H_g = c_s / Omega_K
            eta, _ = calculate_eta(M_cp_kg, M_dot_g_kg_s, r_curr, alpha, r_gg, L_cp)
            eta_safe = max(abs(eta), 1e-15)

            # ★ 修正: 積分道中 (r_curr) での局所的なスノーラインを判定
            rho_g_curr = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
            P_gas_curr = rho_g_curr * c_s**2
            X_H2O = 1.7e-4
            P_H2O_curr = max(X_H2O * P_gas_curr, 1e-20)
            T_snow_curr = 6070.0 / (30.86 - np.log(P_H2O_curr))
            
            # 道中の環境が雪線より内側ならフラックスを半分にして成長を計算
            current_M_dot_p_curr = current_M_dot_p * 0.5 if T_d >= T_snow_curr else current_M_dot_p

            term_num = current_M_dot_p_curr * (Sigma_g**0.25)
            term_den = ( (2.0**(39.0/8.0)) * (np.pi**(13.0/8.0)) * (alpha**0.5) * 
                         (rho_int**1.25) * (eta_safe**0.75) * v_K * (H_g**1.25) * (r_curr**0.75) )
            F_r = term_num / term_den
            
            dR_d_54 = - (5.0 / 4.0) * F_r * dr
            R_d_54_next = (R_d**1.25) + dR_d_54
            
            if R_d_54_next > 0:
                R_d = R_d_54_next**(0.8)

    # --- ストークス数の計算 ---
    p, q = calculate_p_q(M_cp_kg, M_dot_g_kg_s, target_r, alpha, r_gg, L_cp)
    T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, target_r, alpha, r_gg, L_cp, q_guess=q)
    v_K = np.sqrt(G * M_cp_kg / target_r)
    Omega_K = v_K / target_r
    c_s = np.sqrt((k_B * T_d) / m_g)
    H_g = c_s / Omega_K
    eta, _ = calculate_eta(M_cp_kg, M_dot_g_kg_s, target_r, alpha, r_gg, L_cp)
    eta_safe = max(abs(eta), 1e-15)
    
    St_sq = (8.0 * np.sqrt(2.0 * np.pi) / 3.0) * (rho_int * H_g * R_d) / (Sigma_g * eta_safe * target_r)
    st_p_drift = np.sqrt(max(St_sq, 1e-20))
    
    rho_g_temp = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
    P_gas_temp = rho_g_temp * c_s**2
    X_H2O = 1.7e-4
    P_H2O = max(X_H2O * P_gas_temp, 1e-20)
    T_snow = 6070.0 / (30.86 - np.log(P_H2O))

    v_cr = 500.0 if T_d >= T_snow else 5000.0
    term_a = -3.0 * alpha * c_s**2
    term_b = np.sqrt(9.0 * alpha**2 * c_s**4 + 4.0 * eta_safe**2 * target_r**2 * Omega_K**2 * v_cr**2)
    term_c = 2.0 * eta_safe**2 * target_r**2 * Omega_K**2
    st_p_frag = (term_a + term_b) / term_c

    st_p = min(st_p_drift, st_p_frag)
    
    # ★ ストークス数と、次の衛星へ渡すための「育ったペブルの半径」の両方を返す
    return st_p, R_d

# 圧力勾配によるずれ（eta）を計算する関数
def calculate_eta(M_cp_kg, M_dot_g_kg_s, r, alpha, r_gg, L_cp):
    def get_pressure(radius):
        T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, radius, alpha, r_gg, L_cp)
        Omega_K = np.sqrt(G * M_cp_kg / radius**3)
        c_s = np.sqrt((k_B * T_d) / m_g)
        H_g = c_s / Omega_K
        rho_g = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
        P = rho_g * c_s**2
        return P, H_g
        
    dr = r * 1e-3 
    r_minus = r - dr
    r_plus  = r + dr
    
    P_minus, _ = get_pressure(r_minus)
    P_plus,  _ = get_pressure(r_plus)
    P_center, H_g_center = get_pressure(r)
    
    d_ln_P = np.log(P_plus) - np.log(P_minus)
    d_ln_r = np.log(r_plus) - np.log(r_minus)
    dlnP_dlnr = d_ln_P / d_ln_r
    
    eta = -0.5 * (H_g_center / r)**2 * dlnP_dlnr
    return eta, H_g_center

# 衛星のストークス数 (St_s) を計算する関数

def calculate_satellite_stokes_number(C_D, rho_s, R_s, rho_g, eta, v_K, Omega_K):
    
    # 8 / 3C_D の部分
    coef = 8.0 / (3.0 * C_D)

    # 密度や半径、速度の項
    fraction = (rho_s * R_s) / (rho_g * eta * v_K)

    # 全てを掛け合わせる
    St_s = coef * fraction * Omega_K
    return St_s


# 空気力学的抵抗による移動速度 (v_ad) を計算する関数
def calculate_v_ad(St_s, eta, v_K):

    # -2 * (St_s / (St_s^2 + 1)) の部分
    fraction = St_s / (St_s**2 + 1.0)

    v_ad = -2.0 * fraction * eta * v_K
    return v_ad


# Type I マイグレーション速度 (v_t1) を計算する関数

def calculate_v_t1(b_t1, M_s, M_cp, Sigma_g, r, v_K, c_s):

    # 3つの括弧の項をそれぞれ計算
    term1 = M_s / M_cp
    term2 = (Sigma_g * r**2) / M_cp
    term3 = (v_K / c_s)**2

    # 全てを掛け合わせる
    v_t1 = b_t1 * term1 * term2 * term3 * v_K
    return v_t1

# ==========================================
# Paardekooper et al. (2011) に由来する関数群
# ==========================================
def F_func(p):
    """
    Eq (23): 飽和(saturation)に関連する減少関数
    """
    return 1.0 / (1.0 + (p / 1.3)**2)

def G_func(p):
    """
    Eq (30): カットオフ(cutoff)に関連する関数
    """
    # 分岐のしきい値を計算
    threshold = math.sqrt(8.0 / (45.0 * math.pi))
    
    if p < threshold:
        return (16.0 / 25.0) * ((45.0 * math.pi / 8.0)**0.75) * (p**1.5)
    else:
        return 1.0 - (9.0 / 25.0) * ((8.0 / (45.0 * math.pi))**(4.0/3.0)) * (p**(-8.0/3.0))

def K_func(p):
    """
    Eq (31): カットオフ(cutoff)に関連する関数
    """
    # 分岐のしきい値を計算
    threshold = math.sqrt(28.0 / (45.0 * math.pi))
    
    if p < threshold:
        return (16.0 / 25.0) * ((45.0 * math.pi / 28.0)**0.75) * (p**1.5)
    else:
        return 1.0 - (9.0 / 25.0) * ((28.0 / (45.0 * math.pi))**(4.0/3.0)) * (p**(-8.0/3.0))

# マイグレーション係数b
def calculate_x_s(gamma, M_s, M_cp, h_gas):
    """
    Eq (16): 無次元化された馬蹄形領域の半幅 x_s 
    """
    return (1.1 / (gamma**0.25)) * np.sqrt((M_s / M_cp) / h_gas)

def calculate_P_nu(Omega_K, r, x_s, nu):
    """
    Eq (14): 粘性パラメータ P_ν を計算
    nu: 動粘性係数 (通常は α * c_s * H_g で計算)
    """
    # 0割り防止
    if nu <= 0: return 1e10
    return (2.0 / 3.0) * np.sqrt((Omega_K * r**2 * x_s**3) / (2.0 * np.pi * nu))

def calculate_P_chi(Omega_K, r, x_s, chi):
    """
    Eq (15): 熱パラメータ P_χ を計算
    chi: 熱拡散係数
    """
    # 0割り防止
    if chi <= 0: return 1e10
    return np.sqrt((Omega_K * r**2 * x_s**3) / (2.0 * np.pi * chi))

def calculate_beta(p, q, gamma, P_nu, P_chi):
    """
    Eqs (10)-(13): マイグレーション係数 β を計算
    """
    # 局所エントロピー勾配 (画像内の定義より)
    xi = q - (gamma - 1.0) * p
    
    # Eq (11): リンドブラッドトルク (Lindblad torque)
    beta_L = (2.0 / gamma) * (-2.5 - 1.7 * q + 0.1 * p)
    
    # Eq (12): コロテーショントルクのバロトロピック部分 (barotropic part)
    term1_baro = F_func(P_nu) * G_func(P_nu) * 1.1 * (1.5 - p)
    term2_baro = (1.0 - K_func(P_nu)) * 0.7 * (1.5 - p)
    beta_c_baro = (2.0 / gamma) * (term1_baro + term2_baro)
    
    # Eq (13): コロテーショントルクのエントロピー関連部分 (entropy-related part)
    # 平方根の中身が負にならないよう絶対値を取る(または max(0, x) を使う)フェイルセーフを追加
    G_prod = max(0.0, G_func(P_nu) * G_func(P_chi))
    K_prod = max(0.0, (1.0 - K_func(P_nu)) * (1.0 - K_func(P_chi)))
    
    term1_ent = F_func(P_nu) * F_func(P_chi) * np.sqrt(G_prod) * 7.9 * (xi / gamma)
    term2_ent = np.sqrt(K_prod) * (2.2 - 1.4 / gamma) * xi
    beta_c_ent = (2.0 / gamma) * (term1_ent + term2_ent)
    
    # Eq (10): 最終的な β の値
    b_t1 = beta_L + beta_c_baro + beta_c_ent
    
    return b_t1

# マイグレーションのタイムスケール (t_mig) を計算する関数: t_mig = r / |v_ad + v_t1|

def calculate_t_mig(r, v_ad, v_t1):

    # 移動速度の絶対値を取る（ゼロ割りを防ぐための微小値も念のため追加）
    total_v = abs(v_ad + v_t1) + 1e-20

    t_mig = r / total_v
    return t_mig

# 衛星とぺブルの相対速度delta_vを計算する関数
def calculate_delta_v(mu_s, eta, st_p, v_K):
    term1 = 0.52 * (mu_s * st_p)**(1/3)
    inner_fraction = mu_s / (eta**3 / st_p)
    term2 = eta * (1 + 5.7 * inner_fraction)**-1
    delta_v_over_v_K = term1 + term2
    delta_v = delta_v_over_v_K * v_K
    return delta_v

# 衛星とペブルの衝突速度 (u_i) を計算する関数

def calculate_u_i(G, M_s, R_s, delta_v, st_p, Omega_K):

    # 衛星表面の重力加速度 (g_s)
    g_s = (G * M_s) / (R_s**2)
    
    # 脱出速度 (v_esc)
    v_esc = np.sqrt(2.0 * G * M_s / R_s)
    
    # ペブルの停止時間 (t_stop)
    t_stop = st_p / Omega_K
    
    # 沈降速度 (v_set)
    v_set = g_s * t_stop
    
    # 衝突速度 (u_i) : min(√(v_esc^2 + Δv^2), v_set)
    u_i = min(np.sqrt(v_esc**2 + delta_v**2), v_set)
    
    return u_i

# P_effを計算する関数
def calculate_P_eff(mu_s, delta_v, v_K, st_p, eta, h_p):
    P_2d = 0.32 * math.sqrt(abs((mu_s * delta_v / v_K) / (st_p * eta**2)))
    P_3d = 0.39 * (mu_s / (eta * h_p))
    P_eff = (P_2d**-2 + P_3d**-2)**-0.5
    return P_eff, P_2d, P_3d

# 衛星が保持する大気質量 (M_atm) を計算する関数
def calculate_atmosphere_mass(M_s, R_s, M_cp_kg, r_orb, c_s, rho_g):
    # ボンディ半径とヒル半径の計算
    R_B = (G * M_s) / (c_s**2)
    R_H = r_orb * (M_s / (3.0 * M_cp_kg))**(1/3)

    # 大気の上端は小さい方を採用
    R_out = min(R_B, R_H)

    # 衛星半径がR_outを上回っている場合は大気は存在できない
    if R_out <= R_s:
        return 0.0, R_out, R_B

    def density_profile(r):
        # 静水圧平衡による指数部の計算
        exponent = (G * M_s / c_s**2) * ((1.0 / r) - (1.0 / R_out))
        # オーバーフロー防止
        if exponent > 700:
            exponent = 700
        return rho_g * np.exp(exponent)

    def integrand(r):
        return 4.0 * np.pi * (r**2) * density_profile(r)

    # R_s から R_out まで数値積分
    mass_atm, _ = integrate.quad(integrand, R_s, R_out)

    return mass_atm, R_out, R_B

# ニュートン法による厳密解
def calculate_Ts_strict(rho_s, C_p, dRs_dt, M_dot_s, u_i, R_s, T_d):
    heating_flux = (M_dot_s * u_i**2) / (8 * np.pi * R_s**2)
    T_s_guess = ((heating_flux / sigma_sb) + T_d**4)**0.25
    
    heat_capacity_term = rho_s * C_p * dRs_dt
    constant_cooling_term = heating_flux + sigma_sb * T_d**4 + heat_capacity_term * T_d
    
    def energy_balance(T_s):
        return sigma_sb * T_s**4 + heat_capacity_term * T_s - constant_cooling_term
    
    T_s_strict = newton(energy_balance, x0=T_s_guess)
    return T_s_strict, T_s_guess

# 2:1　軌道共鳴捕獲の臨界移動時間を計算するコード
def calculate_t_crit(M_in, M_cp, r_in, C_MMR):
    """
    Parameters
    ----------
    M_in  : float  内側の衛星の質量 [g]
    M_cp  : float  中心惑星（木星）の質量 [g]
    r_in  : float  内側の衛星の軌道半径 [cm]
    C_MMR : float  捕獲係数（質量比 M_out/M_in に応じて Table 1 の値を設定）
    """
    if M_in <= 0.0:
        return np.inf

    # 内側の衛星の公転周期 T_in [s]
    T_in = 2.0 * np.pi * np.sqrt(r_in**3 / (G * M_cp))

    # 臨界移動時間 t_crit [s]
    t_crit = C_MMR * (M_in / M_earth)**(-4.0 / 3.0) * (M_cp / M_sun)**(4.0 / 3.0) * T_in
    return t_crit

# ==========================================
# 1. 複数衛星を管理するクラスの定義
# ==========================================
class Satellite:
    def __init__(self, name, t_cap, r_ini):
        self.name = name
        self.t_cap = t_cap        # 捕獲される（計算が始まる）時間
        self.r_orb = r_ini        # 現在の軌道半径
        self.R_s = 3.35e7         # 初期半径 (cm)
        self.rho_s = 1.9       # 密度 (cm/g)
        self.M_s = (4.0/3.0) * np.pi * self.R_s**3 * self.rho_s
        # ★ 追加: 蓄積された氷の総質量（初期の種は氷と岩石半々と仮定）
        self.M_ice = self.M_s * 0.5
        self.M_rock = self.M_s * 0.5  
        self.res_partner = None
        
        # 記録用リスト
        self.history_t, self.history_Rs, self.history_r, self.history_Ts = [], [], [], []
        self.history_b_t1, self.history_T_d, self.history_P_eff, self.history_st_p = [], [], [], []
        self.history_u_i, self.history_q, self.history_P = [], [], []
        self.history_M_cp , self.history_v_ad ,self.history_t_ad = [], [], []
        self.history_R_B = []  # ★ 追加: ボンディ半径の履歴
        self.history_M_atm = []
        self.history_R_out = []
        self.history_R_B = []
        self.history_P_surf = []
        self.history_ice_frac = []
        self.history_M_s = []
        self.history_M_dot_s = []
        self.history_P_2d = []
        self.history_P_3d = []
        

# シミュレーションの初期設定
t_year = 1.0e6             # イオが捕獲される時間からスタート
dt_year = 1000.0            # タイムステップ
t_max_year = 3.0e7         # 3000万年
# ★ 追加: qの計算の収束状況をカウントする変数
q_total_count = 0
q_non_converge_count = 0

# --- 変更: 4大衛星の固定軌道での温度進化を記録するための準備 ---
fixed_orbits = {
    "Io": 5.89 * R_J,
    "Europa": 9.38 * R_J,
    "Ganymede": 14.97 * R_J,
    "Callisto": 26.34 * R_J
}
# 各衛星のデータを保存する辞書を作成
fixed_histories = {
    name: {'t': [], 'Td': [], 'T_snow': [], 'T_visc': [], 'T_irr': [], 'T_sun': []} for name in fixed_orbits.keys()
}

history_disk_mass_t = []
history_disk_mass = []
history_M_cp = []
history_M_dot_g = []
history_L_cont = []
history_L_acc = []
jupiter_dust_mass_g = 0.0

# 4つの衛星（シード）を定義（Shibaike et al. 2019 に基づく時間差）
satellites = [
    Satellite("Io",       1.00e6, 50.0 * R_J),
    Satellite("Europa",   1.25e6, 50.0 * R_J),
    Satellite("Ganymede", 1.50e6, 50.0 * R_J),
    Satellite("Callisto", 1.70e6, 50.0 * R_J)
]

# ==========================================
# 2. 時間発展のループ（メインの計算部分）
# ==========================================
print("シミュレーションを開始します...")

while t_year <= t_max_year:
    M_cp_MJ = calculate_M_cp(t_year, t_gap)
    M_cp_kg = M_cp_MJ * M_J
    M_dot_g_kg_s = calculate_mdot_g(t_year, t_gap) * M_J / (365.25 * 24 * 3600)
    M_dot_p_base = x * M_dot_g_kg_s
    L_cp, L_cont, L_acc = calculate_L_cp(t_year, t_gap, return_components=True)
    current_disk_mass = calculate_disk_mass(M_cp_kg, M_dot_g_kg_s, alpha, r_gg, L_cp)
    history_disk_mass_t.append(t_year)
    history_disk_mass.append(current_disk_mass)
    history_M_cp.append(M_cp_MJ)
    history_M_dot_g.append(M_dot_g_kg_s)
    history_L_cont.append(L_cont / L_sun)
    history_L_acc.append(L_acc / L_sun)

   # --- 変更: 4大衛星の固定軌道における温度成分を計算して記録 ---
    for name, r_fixed in fixed_orbits.items():
        p_fix, q_fix = calculate_p_q(M_cp_kg, M_dot_g_kg_s, r_fixed, alpha, r_gg, L_cp)
        # ★ 変更: return_components=True で各成分を受け取る
        Td_fixed, Sigma_g_fixed, T_visc_fix, T_irr_fix, T_sun_fix = calculate_disk_structure(
            M_cp_kg, M_dot_g_kg_s, r_fixed, alpha, r_gg, L_cp, q_guess=q_fix, return_components=True
        )

        if np.isnan(Td_fixed):
            continue
            
        Omega_K_fixed = np.sqrt(G * M_cp_kg / r_fixed**3)
        c_s_fixed = np.sqrt((k_B * Td_fixed) / m_g)
        H_g_fixed = c_s_fixed / Omega_K_fixed
        rho_g_fixed = Sigma_g_fixed / (np.sqrt(2.0 * np.pi) * H_g_fixed)
        P_gas_cgs = rho_g_fixed * c_s_fixed**2
        
        X_H2O = 1.7e-4
        P_H2O_cgs = max(X_H2O * P_gas_cgs, 1e-20)
        T_snow_val = 6070.0 / (30.86 - np.log(P_H2O_cgs))
        
        # 辞書に記録
        fixed_histories[name]['t'].append(t_year)
        fixed_histories[name]['Td'].append(Td_fixed)
        fixed_histories[name]['T_snow'].append(T_snow_val)
        fixed_histories[name]['T_visc'].append(T_visc_fix)
        fixed_histories[name]['T_irr'].append(T_irr_fix)
        fixed_histories[name]['T_sun'].append(T_sun_fix)

    

    # すでに捕獲済みの衛星を抽出し、軌道が「外側」の順に並び替え
    active_sats = [sat for sat in satellites if t_year >= sat.t_cap]
    active_sats.sort(key=lambda s: s.r_orb, reverse=True)
    
    current_M_dot_p = M_dot_p_base
    
    

    # ★ 追加: ペブルの初期状態（円盤外縁）をセット
    current_pebble_r = 50.0 * R_J
    current_pebble_Rd = 1e-2 #[cm]
    
    # --- ① 物理計算（外側から順番にペブルを横取りしていく） ---
    for sat in active_sats:

        p, q = calculate_p_q(M_cp_kg, M_dot_g_kg_s, sat.r_orb, alpha, r_gg, L_cp)
        T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, sat.r_orb, alpha, r_gg, L_cp, q_guess=q)
        if np.isnan(T_d): continue

        # ★ 追加・修正: 衛星の現在位置における「局所的なスノーライン温度 (T_snow_local)」を計算
        
        v_K = np.sqrt(G * M_cp_kg / sat.r_orb)
        Omega_K = v_K / sat.r_orb
        c_s_local = np.sqrt((k_B * T_d) / m_g)
        H_g_local = c_s_local / Omega_K
        rho_g_local = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g_local)
        P_gas_local = rho_g_local * c_s_local**2
        X_H2O = 1.7e-4
        P_H2O_local = max(X_H2O * P_gas_local, 1e-20)
        T_snow_local = 6070.0 / (30.86 - np.log(P_H2O_local))
       
            
        eta, H_g = calculate_eta(M_cp_kg, M_dot_g_kg_s, sat.r_orb, alpha, r_gg, L_cp)
        
        # ★ 修正: 前の場所(current_pebble_r)から自分の場所(sat.r_orb)までだけ計算してバトンを受け取る
        st_p, new_pebble_Rd = calculate_st_p_integrated_relay(
            M_cp_kg, M_dot_g_kg_s, alpha, r_gg, L_cp, current_M_dot_p,
            target_r=sat.r_orb,
            start_r=current_pebble_r, 
            start_R_d=current_pebble_Rd,
            rho_int=rho_int
        )
        
        # ★ 追加: 次の内側の衛星のためにバトン（現在地とペブル半径）を更新
        current_pebble_r = sat.r_orb
        current_pebble_Rd = new_pebble_Rd

        # （...中略: H_p や P_eff などの計算...）
        H_p = H_g * (1.0 + (st_p / alpha) * (1.0 + 2.0 * st_p) / (1.0 + st_p))**(-0.5)
        h_p = H_p / sat.r_orb

        mu_s = calculate_mu_s(sat.M_s, M_cp_kg)
        delta_v = calculate_delta_v(mu_s, eta, st_p, v_K)
        P_eff, P_2d, P_3d = calculate_P_eff(mu_s, delta_v, v_K, st_p, eta, h_p)

        # ★ 追加必須: 雪線の内側なら、現場のフラックスを半分（岩石のみ）にする！
        local_M_dot_p = current_M_dot_p * 0.5 if T_d >= T_snow_local else current_M_dot_p

        # 現場のフラックスをベースに、捕獲量 M_dot_s を計算する
        M_dot_s = local_M_dot_p * P_eff

        # ★ 修正: 奪われたペブル分を全体の基準フラックス(current_M_dot_p)から引く際の論理
        # 雪線より内側で純粋な岩石を M_dot_s 奪った場合、氷を含めた全体の基準フラックスとしては 2倍 減らすのが物理的に正しい
        if T_d >= T_snow_local:
            current_M_dot_p = current_M_dot_p - (M_dot_s * 2.0)
        else:
            current_M_dot_p = current_M_dot_p - M_dot_s

        

        # 修正: ここでも局所の T_snow_local を使う
        f_ice = 0.5 if T_d < T_snow_local else 0.0
            
        
        dt_sec = dt_year * 365.25 * 24 * 3600
        dM_s_total = M_dot_s * dt_sec
        
        sat.next_M_ice = sat.M_ice + dM_s_total * f_ice
        sat.next_M_rock = sat.M_rock + dM_s_total * (1.0 - f_ice)
        sat.next_M_s = sat.next_M_ice + sat.next_M_rock
        
        # 体積から新しい半径と平均密度を逆算
        V_next = (sat.next_M_ice / rho_ice) + (sat.next_M_rock / rho_rock)
        sat.next_R_s = ((3.0 / (4.0 * np.pi)) * V_next)**(1.0 / 3.0)
        sat.next_rho_s = sat.next_M_s / V_next
        
        # 降着するペブルの密度 (rho_in) を使って半径の成長速度を計算
        rho_in = 1.0 / (f_ice / rho_ice + (1.0 - f_ice) / rho_rock) if f_ice > 0 else rho_rock
        dRs_dt = M_dot_s / (4.0 * np.pi * rho_in * sat.R_s**2)
        
        c_s = np.sqrt((k_B * T_d) / m_g)
        rho_g = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
        P =rho_g * c_s**2
        St_s = calculate_satellite_stokes_number(C_D, sat.rho_s, sat.R_s, rho_g, eta, v_K, Omega_K)

 # --- 追加: 大気質量と半径の計算 ---
        M_atm, R_out, R_B = calculate_atmosphere_mass(sat.M_s, sat.R_s, M_cp_kg, sat.r_orb, c_s, rho_g)
        
        # ★ 追加: 表面大気圧の計算 (P_surf = rho(R_s) * c_s^2)
        if R_out > sat.R_s:
            # 表面での指数部を計算
            exponent = (G * sat.M_s / c_s**2) * ((1.0 / sat.R_s) - (1.0 / R_out))
            exponent = min(exponent, 700) # オーバーフロー防止
            rho_surf = rho_g * np.exp(exponent)
            P_surf_cgs = rho_surf * c_s**2  # 単位は dyn/cm^2
        else:
            P_surf_cgs = 0.0 # ボンディ半径が衛星半径より小さい場合は大気なし
        

        
        # 2. 画像の数式に基づく動粘性係数 ν と 熱拡散係数 χ
        nu = alpha * c_s * H_g
        chi = nu
        
        # 3. Paardekooperらの式に基づく各パラメータの計算
        h_gas = H_g / sat.r_orb
        x_s = calculate_x_s(gamma, sat.M_s, M_cp_kg, h_gas)
        P_nu = calculate_P_nu(Omega_K, sat.r_orb, x_s, nu)
        P_chi = calculate_P_chi(Omega_K, sat.r_orb, x_s, chi)
        
        # 4. 新しいマイグレーション係数 β を計算
        b_t1 = calculate_beta(p, q, gamma, P_nu, P_chi)
        
        # 5. 従来の固定値(b_t1)の代わりに beta を使って v_t1 を計算
        v_t1 = calculate_v_t1(b_t1, sat.M_s, M_cp_kg, Sigma_g, sat.r_orb, v_K, c_s)
        v_ad = calculate_v_ad(st_p, eta, v_K)
        v_ad_sat = calculate_v_ad(St_s, eta, v_K)

        # 最終的な移動速度
        v_mig = v_ad_sat + v_t1
        u_i = calculate_u_i(G, sat.M_s, sat.R_s, delta_v, st_p, Omega_K)
        Ts_strict, _ = calculate_Ts_strict(sat.rho_s, C_p, dRs_dt, M_dot_s, u_i, sat.R_s, T_d)

        
        # 次のステップの値を一時保存
        sat.next_r_orb = sat.r_orb + v_mig * (dt_year * 365.25 * 24 * 3600)
       #sat.next_R_s = sat.R_s + dRs_dt * (dt_year * 365.25 * 24 * 3600)
        sat.next_Ts = Ts_strict
        sat.next_b_t1 = b_t1
        sat.next_T_d = T_d
        sat.next_P_eff = P_eff
        sat.next_P_2d = P_2d
        sat.next_P_3d = P_3d
        sat.next_st_p = st_p
        sat.next_u_i = u_i
        sat.next_q = q
        sat.next_P = P
        sat.next_v_ad = v_ad
        sec_per_year = 365.25 * 24 * 3600
        sat.next_t_ad = abs(sat.r_orb / v_ad) / sec_per_year
        # ★ 追加: ボンディ半径の計算
        sat.next_R_B = (G * sat.M_s) / (c_s**2)
        sat.next_M_atm = M_atm
        sat.next_R_out = R_out
        sat.next_R_B = R_B
        sat.next_P_surf = P_surf_cgs
        sat.next_v_ad_sat = v_ad_sat
        sat.next_v_t1 = v_t1
        sat.next_St_s = St_s
        sat.next_eta = eta
        sat.next_M_dot_s = M_dot_s
        sat.next_H_g = H_g
        sat.next_H_p = H_p

# ★ 修正: 全衛星の捕獲が終わった後、1ステップにつき1回だけ木星への落下量を積算する
    # キャビティ内縁 (5.89 R_J = fixed_orbits["Io"]) の温度で氷の昇華を判定
    Td_cav = fixed_histories["Io"]['Td'][-1]
    T_snow_cav = fixed_histories["Io"]['T_snow'][-1]
    jupiter_solid_fraction = 0.5 if Td_cav >= T_snow_cav else 1.0

    if current_M_dot_p < -1.0e-10:
        raise ValueError(f"木星へ向かうダストフラックスが負になりました (t={t_year:.3e} yr)")
    current_M_dot_p = max(0.0, current_M_dot_p)

    jupiter_dust_mass_g += current_M_dot_p * jupiter_solid_fraction * dt_year * 365.25 * 24.0 * 3600.0


# --- ② 軌道共鳴チェック（内側の衛星から外側へ順番に判定） ---
    active_sats.sort(key=lambda s: s.r_orb)
    dt_sec = dt_year * 365.25 * 24.0 * 3600.0  # 1ステップの時間 [s]

    for i, sat in enumerate(active_sats):
        # イオはキャビティ（空洞の端）で止まる
        if sat.next_r_orb < 5.89 * R_J:
            sat.next_r_orb = 5.89 * R_J

        # 2:1軌道共鳴の判定
        if i > 0:
            inner_sat = active_sats[i-1]

            # 既に特定のパートナーと共鳴中なら、そのパートナーの 2^(2/3) 倍に固定する
            if sat.res_partner is not None:
                sat.next_r_orb = sat.res_partner.next_r_orb * (2.0**(2.0 / 3.0))

            # 共鳴位置を外側から内側へ跨いだ瞬間にのみ捕獲判定を行う
            else:
                prev_res_pos = inner_sat.r_orb * (2.0**(2.0 / 3.0))
                next_res_pos = inner_sat.next_r_orb * (2.0**(2.0 / 3.0))

                if sat.r_orb >= prev_res_pos and sat.next_r_orb < next_res_pos:
                    v_mig = abs(sat.r_orb - sat.next_r_orb) / dt_sec
                    t_mig = sat.r_orb / v_mig if v_mig > 0 else np.inf

                    # Table 1 に基づき、質量比 M_out / M_in に応じて C_MMR を切り替え（2:1共鳴）
                    mass_ratio = sat.M_s / inner_sat.M_s
                    C_MMR = 1.0e7 if mass_ratio <= 0.1 else 1.0e6

                    t_crit = calculate_t_crit(inner_sat.M_s, M_cp_kg, inner_sat.r_orb, C_MMR=C_MMR)

                    # ★ デバッグ出力（単位を年 [yr] にして確認）
                    sec_yr = 365.25 * 24.0 * 3600.0
                    print(f"[central_flax.py] t={t_year:.3e} yr | {sat.name} -> {inner_sat.name} | "
                          f"t_mig={t_mig/sec_yr:.2e} yr, t_crit={t_crit/sec_yr:.2e} yr, ratio={mass_ratio:.2f} | "
                          f"T_d={sat.next_T_d:.1f} K, M_in={inner_sat.M_s/1000:.2e} kg, r_in={inner_sat.r_orb/R_J:.2f} R_J | "
                          f"v_ad={sat.next_v_ad_sat:.2e} cm/s, v_t1={sat.next_v_t1:.2e} cm/s | "
                          f"St_s={sat.next_St_s:.2e}, eta={sat.next_eta:.2e}, H_g={sat.next_H_g/R_J:.3f} R_J, H_p={sat.next_H_p/R_J:.3f} R_J")

                    if t_mig > t_crit:
                        sat.res_partner = inner_sat
                        sat.next_r_orb = next_res_pos

        # 状態を確定し、リストに記録
        sat.r_orb, sat.R_s, sat.M_s = sat.next_r_orb, sat.next_R_s, sat.next_M_s
        sat.M_ice = sat.next_M_ice
        sat.M_rock = sat.next_M_rock       
        sat.rho_s = sat.next_rho_s      

        sat.history_t.append(t_year)
        sat.history_Rs.append(sat.R_s / 100000.0)
        sat.history_r.append(sat.r_orb / R_J)
        sat.history_Ts.append(sat.next_Ts)
        sat.history_b_t1.append(sat.next_b_t1)
        sat.history_T_d.append(sat.next_T_d)
        sat.history_P_eff.append(sat.next_P_eff)
        sat.history_P_2d.append(sat.next_P_2d)
        sat.history_P_3d.append(sat.next_P_3d)
        sat.history_st_p.append(sat.next_st_p)
        sat.history_u_i.append(sat.next_u_i)
        sat.history_q.append(sat.next_q)
        sat.history_P.append(sat.next_P)
        sat.history_v_ad.append(sat.next_v_ad)
        sat.history_t_ad.append(sat.next_t_ad)
        sat.history_R_B.append(sat.next_R_B / 100000.0)
        # --- 追加: 大気関連データの記録 ---
        sat.history_M_atm.append(sat.next_M_atm)
        sat.history_R_out.append(sat.next_R_out / 100000.0)  # km単位に変換
        sat.history_P_surf.append(sat.next_P_surf / 10.0)    # ★ 追加: dyn/cm^2 から Pa に変換
        sat.history_ice_frac.append(sat.M_ice / sat.M_s)
        sat.history_M_s.append(sat.M_s / 1000.0)             # ★ 追加: kg 単位で記録
        sat.history_M_dot_s.append(sat.next_M_dot_s)
        

    t_year += dt_year

# ==========================================
# 3. 計算終了後、結果を出力・グラフ化
# ==========================================
colors = ['tab:orange', 'tab:cyan', 'tab:blue', 'tab:gray', 'tab:magenta']

# ★ 追加: 未収束の割合をターミナルに表示
print("-" * 40)
print(f"qの総計算回数: {q_total_count} 回")
print(f"うち未収束回数: {q_non_converge_count} 回")
if q_total_count > 0:
    print(f"未収束の割合: {(q_non_converge_count / q_total_count) * 100:.2f} %")
print("-" * 40)

# ---------------------------------------------------
# 最終的な質量と氷質量分率の出力・保存
# ---------------------------------------------------
output_text = "=" * 40 + "\n"
output_text += "計算終了時 (3000万年) の衛星の最終パラメータ\n"
output_text += "=" * 40 + "\n"
output_text += (
    f"衛星に集積されず木星へ到達したダスト質量: "
    f"{jupiter_dust_mass_g / M_J:.6e} M_J\n"
)
output_text += "-" * 40 + "\n"

for sat in satellites:
    # 質量を g から kg に変換
    final_mass_kg = sat.M_s / 1000.0
    
    # 氷質量分率の計算 (前回追加した M_ice が実装されているか確認)
    if hasattr(sat, 'M_ice'):
        ice_frac = (sat.M_ice / sat.M_s) * 100.0
        ice_str = f"{ice_frac:.1f} %"
    else:
        ice_str = "未計算 (M_iceの実装が必要です)"
        
    output_text += f"[{sat.name}]\n"
    output_text += f"  最終質量   : {final_mass_kg:.3e} kg \n"
    output_text += f"  氷質量分率 : {ice_str}\n"
    output_text += f"  最終軌道   : {sat.r_orb / R_J:.2f} R_J\n"
    output_text += "-" * 40 + "\n"

# ターミナルに表示
print(output_text)

# テキストファイルとして保存
with open("final_satellite_status_central_flax.txt", "w", encoding="utf-8") as f:
    f.write(output_text)

# --- 1枚目: 軌道進化 (Orbital Evolution) ---
plt.figure(figsize=(8, 5))  # 個別のグラフのサイズを指定
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_r, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('Orbital Radius ($R_J$)')
plt.xlabel('Time (Years)')
plt.title('軌道進化 (Resonance)')
plt.xscale('log')           # 独立したグラフになるのでそれぞれにX軸設定が必要
plt.legend()
plt.tight_layout()
plt.savefig("orbital_evolution_central_flax.png")
plt.close()                 # メモリを解放して次のキャンバスへ

# --- 2枚目: 成長履歴 (Growth History) ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_Rs, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('Satellite Radius (km)')
plt.xlabel('Time (Years)')
plt.title('半径進化')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("growth_history_central_flax.png")
plt.close()

# --- 3枚目: 表面温度 (Thermal Evolution) ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_Rs, sat.history_Ts, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('Surface Temp (K)')
plt.xlabel('衛星半径（km）')
plt.title('表面温度')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("thermal_evolution_central_flax.png")
plt.close()


# --- 4枚目:マイグレーション係数   ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_b_t1, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('Migration Coefficient')
plt.xlabel('Time (Years)')
plt.title('マイグレーション係数')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("migration_coefficient_central_flax.png")
plt.close()

# --- 追加: 円盤ガス温度 (Disk Temperature T_d) ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_T_d, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('Disk Midplane Temp T_d (K)')
plt.xlabel('Time (Years)')
plt.title('各衛星軌道における円盤ガス温度')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("disk_temp_central_flax.png")
plt.close()


# --- 追加: ぺブル集積効率 ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_P_eff, label=sat.name, color=colors[i],  linewidth=2)
plt.ylabel('P_eff')
plt.xlabel('Time (Years)')
plt.title(f'ぺブル集積効率')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("Pebble_effciency_central_flax.png")
plt.close()

# --- 追加: ぺブルのストークス数 ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_T_d, sat.history_st_p, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('St_p')
plt.xlabel('衛星軌道のガス円盤温度（K）')
plt.title('ぺブルのストークス数')
#plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("St_p_central_flax.png")
plt.close()


# --- 追加：ぺブルと衛星の相対速度 ---
plt.figure(figsize=(8, 5))  # 個別のグラフのサイズを指定
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_u_i, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('u_i')
plt.xlabel('Time (Years)')
plt.title('ぺブルと衛星の相対速度')
plt.xscale('log')           # 独立したグラフになるのでそれぞれにX軸設定が必要
plt.legend()
plt.tight_layout()
plt.savefig("u_i_central_flax.png")
plt.close()                 # メモリを解放して次のキャンバスへ
"""
"""
# --- 
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_q, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('q)')
plt.xlabel('Time (Years)')
plt.title('q')
plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("q_central_flax.png")
plt.close()


# --- 追加: ぺブルのストークス数 ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_q, sat.history_st_p, label=sat.name, color=colors[i], linewidth=2)
plt.ylabel('St_p')
plt.xlabel('q')
plt.title('ぺブルのストークス数')
#plt.xscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("St_p_q_centaral_flax.png")
plt.close()

# --- 追加: 円盤ガス温度とガスの圧力の関係 ---
plt.figure(figsize=(8, 5))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        P_pa = [p / 10.0 for p in sat.history_P]
        plt.plot(sat.history_T_d, P_pa, label=sat.name, color=colors[i], linewidth=2)

plt.ylabel('P (Pa)')
plt.xlabel('T_d (K)')
plt.title('各衛星軌道におけるP_gとT_dの関係')
plt.yscale('log')
plt.legend()
plt.tight_layout()
plt.savefig("disk_temp_vs_gas_pressure_central_flax.png")
plt.close()


# --- 追加: 円盤ガス総質量の推移 ---
plt.figure(figsize=(8, 5))
plt.plot(history_disk_mass_t, history_disk_mass, color='tab:purple', linewidth=2)
plt.ylabel('Disk Mass ($M_J$)')
plt.xlabel('Time (Years)')
plt.title('周木星円盤のガス総質量の時間進化')
plt.xscale('log')
plt.yscale('log')  # 質量も大きく変化するため対数スケールが見やすいです
plt.tight_layout()
plt.savefig("disk_mass_evolution_central_flux.png")
plt.close()

# --- 追加: 円盤ガス流入率の推移 ---
plt.figure(figsize=(8, 5))
# kg/s で記録されているものを、M_J/yr に変換したリストを作成
# (1年は約 3.154e7 秒、木星質量は M_J グラム)

sec_per_year = 365.25 * 24 * 3600 *1.0e6
M_dot_g_MJ_yr = [(val * sec_per_year) / M_J for val in history_M_dot_g]

plt.plot(history_disk_mass_t, M_dot_g_MJ_yr, color='tab:purple', linewidth=2)
plt.ylabel('M_dot_g($M_J$/Myr)', fontsize=14)
plt.xlabel('Time (Myr)', fontsize=14)
plt.title('gas flux evolution', fontsize=16)
# ★ 追加: X軸の目盛り（位置とテキスト）を明示的に指定する
ticks_positions = [1e6, 3e6, 1e7, 3e7]
ticks_labels = ['1', '3', '10', '30']
plt.xticks(ticks_positions, ticks_labels, fontsize=12)
plt.tight_layout()
plt.savefig("disk_gas_flux_central_flux.png")
plt.close()

# --- 追加: 木星質量の推移 ---
plt.figure(figsize=(8, 5))
plt.plot(history_disk_mass_t, history_M_cp, color='tab:purple', linewidth=2)
plt.ylabel('Jupiter Mass ($M_J$)', fontsize=14)
plt.xlabel('Time (Myr)', fontsize=14)
plt.title('Jupiter Mass evolution', fontsize=16)
# ★ 追加: X軸の目盛り（位置とテキスト）を明示的に指定する
ticks_positions = [1e6, 3e6, 1e7, 3e7]
ticks_labels = ['1', '3', '10', '30']
plt.xticks(ticks_positions, ticks_labels, fontsize=12)
plt.tight_layout()
plt.savefig("jupiter_mass_evolution_central_flux.png")
plt.close()
"""
# --- 追加: 円盤内の軌道半径に対するぺブル移動時間とストークス数 (空間分布) ---
fig, ax1 = plt.subplots(figsize=(8, 5))
ax2 = ax1.twinx()  # 右側のY軸（St_p用）を作成

snapshot_times = [1.0e6, 2.0e6]
colors_snap = ['tab:blue', 'tab:orange']

# 1 R_J から 50 R_J まで
r_array_RJ = np.logspace(0, np.log10(50), 100)
r_array = r_array_RJ * R_J

for t_snap, col in zip(snapshot_times, colors_snap):
    M_cp_MJ = calculate_M_cp(t_snap, t_gap)
    M_cp_kg = M_cp_MJ * M_J
    M_dot_g_kg_s = calculate_mdot_g(t_snap, t_gap) * M_J / (365.25 * 24 * 3600)
    M_dot_p_base = x * M_dot_g_kg_s


    t_ad_list = []
    st_p_list = []
    valid_r_RJ = []

    for r_val in r_array:
        p, q = calculate_p_q(M_cp_kg, M_dot_g_kg_s, r_val, alpha, r_gg, L_cp)
        T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r_val, alpha, r_gg, L_cp, q_guess=q)

        if np.isnan(T_d):
            continue

        local_M_dot_p = M_dot_p_base * 0.5 if T_d >= 160.0 else M_dot_p_base
        eta, _ = calculate_eta(M_cp_kg, M_dot_g_kg_s, r_val, alpha, r_gg)
        st_p = calculate_st_p(p, q, local_M_dot_p, M_dot_g_kg_s, alpha, T_d, M_cp_kg, r_val, eta, frag_limit=False)
        v_K = np.sqrt(G * M_cp_kg / r_val)
        v_r_p = -2.0 * (st_p / (st_p**2 + 1.0)) * eta * v_K

        if v_r_p == 0:
            continue

        t_ad_sec = abs(r_val / v_r_p)
        t_ad_yr = t_ad_sec / (365.25 * 24 * 3600)

        t_ad_list.append(t_ad_yr)
        st_p_list.append(st_p)
        valid_r_RJ.append(r_val / R_J)

    ax1.plot(valid_r_RJ, t_ad_list, label=f't_ad ({t_snap/1e6:.1f} Myr)', color=col, linewidth=2, linestyle='-')
    ax2.plot(valid_r_RJ, st_p_list, label=f'St_p ({t_snap/1e6:.1f} Myr)', color=col, linewidth=2, linestyle=':')

# ★ 修正: 赤点線（plt.axhline）を削除しました

ax1.set_ylabel('Pebble Migration Timescale (Years)', fontsize=14)
ax2.set_ylabel('St_p', fontsize=14)
ax1.set_xlabel('Orbital Radius ($R_J$)', fontsize=14)
plt.title('Pebble Migration Timescale', fontsize=16)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax2.set_yscale('log')

ax1.set_xticks([1, 2, 5, 10, 20, 50])
ax1.set_xticklabels(['1', '2', '5', '10', '20', '50'], fontsize=12)

lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax2.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, fontsize=10, loc='lower right')

plt.tight_layout()
plt.savefig("pebble_migration_time_vs_r_central_flux.png")
plt.close()
"""
# --- 追加: ボンディ半径と衛星半径の比較 (大気獲得判定) ---
plt.figure(figsize=(10, 6))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        # 衛星半径 R_s を実線でプロット
        plt.plot(sat.history_t, sat.history_Rs, color=colors[i], linestyle='-', linewidth=2, label=f"{sat.name} (R_s)")
        # ボンディ半径 R_B を点線でプロット
        plt.plot(sat.history_t, sat.history_R_B, color=colors[i], linestyle=':', linewidth=2, label=f"{sat.name} (R_B)")

plt.ylabel('Radius (km)', fontsize=14)
plt.xlabel('Time (Years)', fontsize=14)
plt.title('ボンディ半径と衛星半径の進化 (大気獲得条件: R_B > R_s)', fontsize=16)

# 距離の差が大きいため対数スケールに設定
plt.yscale('log')
plt.xscale('log')

# X軸の目盛りを見やすく整理
ticks_positions = [1e6, 3e6, 1e7, 3e7]
ticks_labels = ['1', '3', '10', '30']
plt.xticks(ticks_positions, ticks_labels, fontsize=12)

# 凡例を外側に配置
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.tight_layout()
plt.savefig("radius_comparison_atmosphere_central_flux.png")
plt.close()

# --- 追加: 衛星の大気質量 (M_atm) と質量比の進化 ---
plt.figure(figsize=(10, 6))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        # 大気質量の絶対値 (g) をプロット
        plt.plot(sat.history_t, sat.history_M_atm, color=colors[i], linestyle='-', linewidth=2, label=f"{sat.name} (Mass [g])")

plt.ylabel('Atmosphere Mass (g)', fontsize=14)
plt.xlabel('Time (Years)', fontsize=14)
plt.title('衛星が獲得した大気質量の進化', fontsize=16)
plt.yscale('log')
plt.xscale('log')
plt.xticks(ticks_positions, ticks_labels, fontsize=12)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.tight_layout()
plt.savefig("atmosphere_mass_evolution_central_flux.png")
plt.close()

# --- 追加: 衛星の地表面気圧 (P_surf) の進化 ---
plt.figure(figsize=(10, 6))
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        # 気圧 (Pa) をプロット
        plt.plot(sat.history_t, sat.history_P_surf, color=colors[i], linestyle='-', linewidth=2, label=f"{sat.name}")

plt.ylabel('Surface Pressure (Pa)', fontsize=14)
plt.xlabel('Time (Years)', fontsize=14)
plt.title('衛星の地表面気圧の進化', fontsize=16)

# 気圧の変化が大きいため対数スケールに設定
plt.yscale('log')
plt.xscale('log')

# 目盛りの設定 (既存のticks_positions, ticks_labelsを利用)
plt.xticks(ticks_positions, ticks_labels, fontsize=12)

# 地球の1気圧 (約101325 Pa) に参考線を引く
plt.axhline(y=101325, color='gray', linestyle='--', linewidth=1, label='1 atm (Earth)')

plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
plt.tight_layout()
plt.savefig("surface_pressure_evolution_central_flux.png")
plt.close()

# --- 変更: メインループで記録した履歴 (fixed_histories) を使って描画 ---
plt.figure(figsize=(10, 6))

orbit_colors = {
    "Io": "tab:orange",
    "Europa": "tab:cyan",
    "Ganymede": "tab:blue",
    "Callisto": "tab:gray"
}

for name in fixed_orbits.keys():
    hist = fixed_histories[name]
    col = orbit_colors[name]
    
    if len(hist['t']) > 0:
        # 実線: 円盤温度 T_d
        plt.plot(hist['t'], hist['Td'], color=col, linestyle='-', linewidth=2, label=f"{name} ($T_d$)")
        # 破線: 凝縮温度 T_con
        plt.plot(hist['t'], hist['T_snow'], color=col, linestyle='--', linewidth=2, label=f"{name} ($T_{{con}}$)")

plt.xlabel("Time [years]", fontsize=14)
plt.ylabel("Temperature [K]", fontsize=14)
plt.title("Evolution of Temperatures at Fixed Orbits central.png", fontsize=16)
plt.xscale("log") 

# 凡例を2列にして配置
plt.legend(fontsize=10, ncol=2, loc='lower left')
plt.grid(True, which="both", linestyle=":", alpha=0.7)

plt.tight_layout()
plt.savefig("Evolution_of_Tempreatures_all_satellites_fixed_orbits.png")
plt.close()

# ==========================================
# 追加: ガニメデ軌道における光学厚み tau の時間進化 (r_gg 依存性の比較)
# ==========================================
target_r_tau = 14.97 * R_J  # ガニメデの軌道
t_array_tau = np.logspace(5, 7.5, 50)  # 10万年〜約3000万年

# 現在の r_gg (3.4e-7) を含め、論文(1.7e-7)前後の候補リストを設定
r_gg_candidates = [1.0e-7, 1.7e-7, 3.4e-7, 5.0e-7, 8.0e-7] 

plt.figure(figsize=(9, 6))

for r_gg_test in r_gg_candidates:
    tau_history = []
    t_history_tau = []
    
    for t_yr in t_array_tau:
        # 各時刻の円盤の基本パラメータを計算
        M_cp_MJ_tau = calculate_M_cp(t_yr, t_gap)
        M_cp_kg_tau = M_cp_MJ_tau * M_J
        M_dot_g_kg_s_tau = calculate_mdot_g(t_yr, t_gap) * M_J / (365.25 * 24 * 3600)
        L_cp_tau = calculate_L_cp(t_yr, t_gap)
        
        # ガニメデ軌道での温度と面密度を計算
        T_d_tau, Sigma_g_tau = calculate_disk_structure(M_cp_kg_tau, M_dot_g_kg_s_tau, target_r_tau, alpha, r_gg_test, L_cp_tau, q_guess=0.5)
        
        if np.isnan(T_d_tau):
            continue
            
        # ガス圧と動的スノーラインの計算
        Omega_K_tau = np.sqrt(G * M_cp_kg_tau / target_r_tau**3)
        c_s_tau = np.sqrt((k_B * T_d_tau) / m_g)
        H_g_tau = c_s_tau / Omega_K_tau
        rho_g_tau = Sigma_g_tau / (np.sqrt(2.0 * np.pi) * H_g_tau)
        P_gas_cgs_tau = rho_g_tau * c_s_tau**2
        
        X_H2O = 1.7e-4
        P_H2O_cgs_tau = max(X_H2O * P_gas_cgs_tau, 1e-20)
        T_snow_tau = 6070.0 / (30.86 - np.log(P_H2O_cgs_tau))
        
        # オパシティ kappa と 光学厚み tau の計算
        if T_d_tau < T_snow_tau:
            kappa_tau = 450.0 * (T_d_tau / T_snow_tau)**2 * r_gg_test
        else:
            kappa_tau = 450.0 * r_gg_test
            
        tau_val = kappa_tau * Sigma_g_tau
        tau_history.append(tau_val)
        t_history_tau.append(t_yr)
        
    plt.plot(t_history_tau, tau_history, label=f'$r_{{gg}} = {r_gg_test:.1e}$', linewidth=2)

# 物理的な境界線である tau = 1 に直線を引く
plt.axhline(y=1.0, color='red', linestyle='--', linewidth=2, label=r'$\tau = 1$ (遷移ライン)')

plt.xscale('log')
plt.yscale('log')
plt.xlabel('Time (Years)', fontsize=14)
plt.ylabel(r'Optical Depth $\tau$ at Ganymede Orbit', fontsize=14)
plt.title('ガニメデ軌道 (15 $R_J$) における光学厚み $\tau$ の進化', fontsize=16)
plt.legend(fontsize=12)
plt.grid(True, which="both", linestyle=":", alpha=0.7)
plt.tight_layout()
plt.savefig("tau_evolution_ganymede_comparison.png")
plt.close()



# ==========================================
# 追加: 固定軌道における加熱成分の比較（衛星ごとに個別保存）
# ==========================================
for name in fixed_orbits.keys():
    hist = fixed_histories[name]
    if len(hist['t']) == 0:
        continue

    plt.figure(figsize=(8, 5))
    plt.plot(hist['t'], hist['Td'],     color='black',      linestyle='-',  linewidth=2.2, label='Total ($T_d$)')
    plt.plot(hist['t'], hist['T_visc'], color='tab:red',    linestyle='--', linewidth=1.8, label='Viscous ($T_{visc}$)')
    plt.plot(hist['t'], hist['T_irr'],  color='tab:blue',   linestyle='-.', linewidth=1.8, label='Jupiter Irrad. ($T_{irr}$)')
    plt.plot(hist['t'], hist['T_sun'],  color='tab:orange', linestyle=':',  linewidth=1.8, label='Solar BG ($T_{bg}$)')
    plt.plot(hist['t'], hist['T_snow'], color='tab:cyan',   linestyle=':',  linewidth=1.2, alpha=0.8, label='Snow Line ($T_{snow}$)')

    plt.title(f"Heating Components at {name} Orbit ({fixed_orbits[name]/R_J:.2f} $R_J$)", fontsize=14)
    plt.xlabel('Time [years]', fontsize=12)
    plt.ylabel('Temperature [K]', fontsize=12)
    plt.xscale('log')
    plt.yscale('log')
    plt.xlim(1.0e6, 3.0e7)
    plt.grid(True, which="both", linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, loc='lower left')
    plt.tight_layout()
    plt.savefig(f"heating_components_{name.lower()}.png")
    plt.close()

    # ==========================================
# 追加: スノーライン位置の時間進化 (横軸: 時間, 縦軸: 軌道半径)
# ==========================================
def calculate_snow_line_radius(M_cp_kg, M_dot_g_kg_s, alpha, r_gg, L_cp, r_min=1.0*R_J, r_max=100.0*R_J):
    """ T_d(r) - T_snow(r) = 0 となる軌道半径 r_snow [cm] を求める """
    def temp_diff(r):
        T_d, Sigma_g = calculate_disk_structure(M_cp_kg, M_dot_g_kg_s, r, alpha, r_gg, L_cp, q_guess=0.5)
        if np.isnan(T_d):
            return np.nan
        Omega_K = np.sqrt(G * M_cp_kg / r**3)
        c_s = np.sqrt((k_B * T_d) / m_g)
        H_g = c_s / Omega_K
        rho_g = Sigma_g / (np.sqrt(2.0 * np.pi) * H_g)
        P_gas = rho_g * c_s**2
        P_H2O = max(1.7e-4 * P_gas, 1e-20)
        T_snow = 6070.0 / (30.86 - np.log(P_H2O))
        return T_d - T_snow

    f_min = temp_diff(r_min)
    f_max = temp_diff(r_max)

    # 範囲内にスノーラインが存在しない場合（全域が冷たい、または全域が熱い）
    if np.isnan(f_min) or np.isnan(f_max) or f_min * f_max > 0:
        return np.nan

    return brentq(temp_diff, r_min, r_max, rtol=1e-4)

# 100万年 〜 3000万年を対数間隔で200点サンプリング
t_array_snow = np.logspace(np.log10(1.0e6), np.log10(t_max_year), 200)
r_snow_list = []

for t_yr in t_array_snow:
    M_cp_kg_s = calculate_M_cp(t_yr, t_gap) * M_J
    M_dot_g_s = calculate_mdot_g(t_yr, t_gap) * M_J / (365.25 * 24 * 3600)
    L_cp_s = calculate_L_cp(t_yr, t_gap)
    
    r_snow_cm = calculate_snow_line_radius(M_cp_kg_s, M_dot_g_s, alpha, r_gg, L_cp_s)
    r_snow_list.append(r_snow_cm / R_J)

# --- グラフ描画 ---
plt.figure(figsize=(9, 6))

# スノーラインの位置
plt.plot(t_array_snow, r_snow_list, color='navy', linestyle='--', linewidth=2.5, label='Snow Line ($r_{snow}$)')

# 各衛星の軌道進化を重ねてプロット（不要な場合はこのforループをコメントアウト）
for i, sat in enumerate(satellites):
    if len(sat.history_t) > 0:
        plt.plot(sat.history_t, sat.history_r, label=sat.name, color=colors[i], linewidth=1.8, alpha=0.85)

# 参考: 現在のガリレオ衛星の軌道位置を薄い横線で表示
for name, r_fix in fixed_orbits.items():
    plt.axhline(y=r_fix / R_J, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)

plt.xscale('log')
plt.yscale('log') # 軌道半径を対数にしたい場合（線形が見やすければこの行をコメントアウト）
plt.xlim(1.0e6, t_max_year)
plt.ylim(1.0, 55.0)
plt.xlabel('Time (Years)', fontsize=13)
plt.ylabel('Orbital Radius ($R_J$)', fontsize=13)
plt.title('スノーラインの位置と衛星軌道の時間進化', fontsize=15)
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, which="both", linestyle=":", alpha=0.6)
plt.tight_layout()
plt.savefig("snowline_evolution_central_flax.png")
plt.close()

# ==========================================
# 1. 空間分布の一括計算（4時刻 × 軌道半径を1回だけ計算）
# ==========================================
snapshot_times = [1.0e6, 3.0e6, 1.0e7, 3.0e7]  # 比較する4つの時刻 [yr]
colors_snap = ['tab:purple', 'tab:green', 'tab:cyan', 'tab:orange']

# 外側 (50 R_J) から内側 (1 R_J) へ向かう軌道半径の配列（降順）
# ※ 点数は150〜300程度で調整してください
r_array_RJ_desc = np.logspace(np.log10(50.0), np.log10(1.0), 200)
r_array_desc = r_array_RJ_desc * R_J

# 各時刻の計算結果をまとめて保存する辞書
snapshot_profiles = {}

print("空間分布（4時刻）を一括計算しています...")
for t_snap in snapshot_times:
    M_cp_MJ_s = calculate_M_cp(t_snap, t_gap)
    M_cp_kg_s = M_cp_MJ_s * M_J
    M_dot_g_kg_s_s = calculate_mdot_g(t_snap, t_gap) * M_J / (365.25 * 24 * 3600)
    M_dot_p_s = x * M_dot_g_kg_s_s
    L_cp_s = calculate_L_cp(t_snap, t_gap)

    curr_r = 50.0 * R_J
    curr_Rd = 1e-2  # 外縁での初期半径 [cm]

    data = {
        'r_RJ': [],
        'Rd_eff': [],
        'v_r_ms': [],
        'v_pp_ms': [],
        'st_actual': [],
        'st_drift': [],
        'st_frag': [],
        'is_frag': [],
        'r_snow_RJ': None
    }

    for r_val in r_array_desc:
        st_p_val, next_Rd = calculate_st_p_integrated_relay(
            M_cp_kg_s, M_dot_g_kg_s_s, alpha, r_gg, L_cp_s, M_dot_p_s,
            target_r=r_val,
            start_r=curr_r,
            start_R_d=curr_Rd,
            rho_int=rho_int
        )
        curr_r = r_val
        curr_Rd = next_Rd

        _, q_val = calculate_p_q(M_cp_kg_s, M_dot_g_kg_s_s, r_val, alpha, r_gg, L_cp_s)
        T_d_val, Sigma_g_val = calculate_disk_structure(
            M_cp_kg_s, M_dot_g_kg_s_s, r_val, alpha, r_gg, L_cp_s, q_guess=q_val
        )
        if np.isnan(T_d_val):
            continue

        v_K_val = np.sqrt(G * M_cp_kg_s / r_val)
        Omega_K_val = v_K_val / r_val
        c_s_val = np.sqrt((k_B * T_d_val) / m_g)
        H_g_val = c_s_val / Omega_K_val
        eta_val, _ = calculate_eta(M_cp_kg_s, M_dot_g_kg_s_s, r_val, alpha, r_gg, L_cp_s)
        eta_safe_val = max(abs(eta_val), 1e-15)

        # --- ペブル実効半径 ---
        Rd_eff = (st_p_val**2) * (3.0 * Sigma_g_val * eta_safe_val * r_val) / (
            8.0 * np.sqrt(2.0 * np.pi) * rho_int * H_g_val
        )

        # --- 落下速度・衝突速度 ---
        v_r_cgs = abs(-2.0 * (st_p_val / (st_p_val**2 + 1.0)) * eta_safe_val * v_K_val)
        v_t_cgs = np.sqrt(3.0 * alpha * st_p_val) * c_s_val
        v_pp_cgs = np.sqrt((0.5 * v_r_cgs)**2 + v_t_cgs**2)

        # --- ドリフト限界・破壊限界の St_p ---
        St_sq = (8.0 * np.sqrt(2.0 * np.pi) / 3.0) * (rho_int * H_g_val * next_Rd) / (
            Sigma_g_val * eta_safe_val * r_val
        )
        st_drift = np.sqrt(max(St_sq, 1e-20))

        rho_g_val = Sigma_g_val / (np.sqrt(2.0 * np.pi) * H_g_val)
        P_gas_val = rho_g_val * c_s_val**2
        P_H2O_val = max(1.7e-4 * P_gas_val, 1e-20)
        T_snow_val = 6070.0 / (30.86 - np.log(P_H2O_val))

        if T_d_val >= T_snow_val and data['r_snow_RJ'] is None:
            data['r_snow_RJ'] = r_val / R_J

        v_cr = 500.0 if T_d_val >= T_snow_val else 5000.0
        term_a = -3.0 * alpha * c_s_val**2
        term_b = np.sqrt(9.0 * alpha**2 * c_s_val**4 + 4.0 * eta_safe_val**2 * r_val**2 * Omega_K_val**2 * v_cr**2)
        term_c = 2.0 * eta_safe_val**2 * r_val**2 * Omega_K_val**2
        st_frag = (term_a + term_b) / term_c

        # 結果を格納
        data['r_RJ'].append(r_val / R_J)
        data['Rd_eff'].append(Rd_eff)
        data['v_r_ms'].append(v_r_cgs / 100.0)
        data['v_pp_ms'].append(v_pp_cgs / 100.0)
        data['st_actual'].append(st_p_val)
        data['st_drift'].append(st_drift)
        data['st_frag'].append(st_frag)
        data['is_frag'].append(st_frag < st_drift)

    # 後でマスク処理しやすいように numpy 配列に変換
    for key in ['r_RJ', 'Rd_eff', 'v_r_ms', 'v_pp_ms', 'st_actual', 'st_drift', 'st_frag', 'is_frag']:
        data[key] = np.array(data[key])

    snapshot_profiles[t_snap] = data


# ==========================================
# 2. グラフ描画（保存した snapshot_profiles を再利用）
# ==========================================

# --- グラフA: 軌道半径に対するペブル半径の空間分布 ---
plt.figure(figsize=(9, 6))
for t_snap, col in zip(snapshot_times, colors_snap):
    d = snapshot_profiles[t_snap]
    plt.plot(d['r_RJ'], d['Rd_eff'], label=f't = {t_snap/1e6:.0f} Myr', color=col, linewidth=2)

plt.xscale('log')
plt.yscale('log')
for name, r_fix in fixed_orbits.items():
    plt.axvline(x=r_fix / R_J, color='gray', linestyle=':', alpha=0.6)
    plt.text(r_fix / R_J, plt.ylim()[0], name, rotation=90,
             verticalalignment='bottom', horizontalalignment='right', fontsize=9, color='gray')

plt.xlabel('Orbital Radius ($R_J$)', fontsize=14)
plt.ylabel('Pebble Radius $R_d$ (cm)', fontsize=14)
plt.title('軌道半径に対するペブル半径の進化', fontsize=16)
plt.xticks([1, 2, 5, 10, 20, 50], ['1', '2', '5', '10', '20', '50'], fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, which="both", linestyle=":", alpha=0.7)
plt.tight_layout()
plt.savefig("pebble_radius_vs_r_central_flux.png")
plt.close()


# --- グラフB: 軌道半径に対するダストの落下速度・衝突速度の空間分布 ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 10), sharex=True)
for t_snap, col in zip(snapshot_times, colors_snap):
    d = snapshot_profiles[t_snap]
    label_str = f't = {t_snap/1e6:.0f} Myr'
    ax1.plot(d['r_RJ'], d['v_r_ms'],  label=label_str, color=col, linewidth=2)
    ax2.plot(d['r_RJ'], d['v_pp_ms'], label=label_str, color=col, linewidth=2)

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_ylabel('Radial Drift Speed $|v_r|$ (m/s)', fontsize=13)
ax1.set_title('軌道半径に対するダストの落下速度と衝突速度の進化', fontsize=15)
ax1.legend(fontsize=11, loc='upper right')
ax1.grid(True, which="both", linestyle=":", alpha=0.7)

ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.set_xlabel('Orbital Radius ($R_J$)', fontsize=13)
ax2.set_ylabel('Collision Speed $v_{pp}$ (m/s)', fontsize=13)
ax2.axhline(y=50.0, color='blue', linestyle='--', linewidth=1.2, alpha=0.8, label='$v_{cr}$ = 50 m/s (Ice)')
ax2.axhline(y=5.0,  color='red',  linestyle='--', linewidth=1.2, alpha=0.8, label='$v_{cr}$ = 5 m/s (Rock)')
ax2.set_xticks([1, 2, 5, 10, 20, 50])
ax2.set_xticklabels(['1', '2', '5', '10', '20', '50'], fontsize=12)
ax2.legend(fontsize=10, loc='lower left', ncol=2)
ax2.grid(True, which="both", linestyle=":", alpha=0.7)

for ax in (ax1, ax2):
    y_min = ax.get_ylim()[0]
    for name, r_fix in fixed_orbits.items():
        ax.axvline(x=r_fix / R_J, color='gray', linestyle=':', alpha=0.6)
        ax.text(r_fix / R_J, y_min, name, rotation=90,
                verticalalignment='bottom', horizontalalignment='right', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig("dust_velocities_vs_r_central_flux.png")
plt.close()


# --- グラフC: 軌道半径に対する St_p と衝突破壊制限領域の可視化 ---
fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
axes = axes.flatten()

print("=" * 50)
print("衝突破壊によって St_p が制限されている軌道範囲")
print("=" * 50)

for idx, t_snap in enumerate(snapshot_times):
    ax = axes[idx]
    d = snapshot_profiles[t_snap]

    ax.plot(d['r_RJ'], d['st_drift'],  color='tab:blue', linestyle=':',  linewidth=1.8, label=r'$\mathrm{St}_{\mathrm{drift}}$ ')
    ax.plot(d['r_RJ'], d['st_frag'],   color='tab:red',  linestyle='--', linewidth=1.8, label=r'$\mathrm{St}_{\mathrm{frag}}$ ')
    ax.plot(d['r_RJ'], d['st_actual'], color='black',    linestyle='-',  linewidth=2.5, label=r'$\mathrm{St}_p$')

    if d['r_snow_RJ'] is not None:
        ax.axvline(x=d['r_snow_RJ'], color='deepskyblue', linestyle='-.', linewidth=1.3, label=f"Snow line ({d['r_snow_RJ']:.1f} $R_J$)")

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_title(f't = {t_snap/1e6:.0f} Myr', fontsize=13)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)

    y_min_plot, y_max_plot = 1e-4, 1e1
    ax.set_ylim(y_min_plot, y_max_plot)
    #ax.fill_between(d['r_RJ'], y_min_plot, y_max_plot, where=d['is_frag'],
                    #color='red', alpha=0.12, label='Fragmentation-limited')

    for name, r_fix in fixed_orbits.items():
        ax.axvline(x=r_fix / R_J, color='gray', linestyle=':', alpha=0.5)
        ax.text(r_fix / R_J, y_min_plot * 1.2, name, rotation=90,
                verticalalignment='bottom', horizontalalignment='right', fontsize=8, color='gray')

    ax.legend(fontsize=8.5, loc='lower right')

    if np.any(d['is_frag']):
        r_frag_max = np.max(d['r_RJ'][d['is_frag']])
        r_frag_min = np.min(d['r_RJ'][d['is_frag']])
        snow_str = f"{d['r_snow_RJ']:.2f} R_J" if d['r_snow_RJ'] is not None else "なし (1 R_Jより内側)"
        print(f"[t = {t_snap/1e6:2.0f} Myr] 破壊制限領域: {r_frag_min:.2f} ～ {r_frag_max:.2f} R_J  (スノーライン: {snow_str})")
    else:
        print(f"[t = {t_snap/1e6:2.0f} Myr] 破壊制限領域: なし（全域でドリフト制限）")

print("=" * 50)

for ax in axes[2:]:
    ax.set_xlabel('Orbital Radius ($R_J$)', fontsize=13)
    ax.set_xticks([1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(['1', '2', '5', '10', '20', '50'], fontsize=11)

for ax in (axes[0], axes[2]):
    ax.set_ylabel(r'Stokes Number $\mathrm{St}_p$', fontsize=13)

fig.suptitle('ペブルのストークス数と衝突破壊による制限領域の進化', fontsize=15)
plt.tight_layout()
plt.savefig("stokes_fragmentation_regime_central_flux.png")
plt.close()

# ==========================================
# 追加: イオの質量変化 (1.00e6 ～ 1.428e6 yr) の出力・グラフ化
# ==========================================
model_tag = "central_flax"  # ★ beta.py に入れるときは "beta" に変更

io = satellites[0]
t_arr = np.array(io.history_t)
mask = t_arr <= 1.428e6

t_sub     = t_arr[mask]
M_sub     = np.array(io.history_M_s)[mask]
r_sub     = np.array(io.history_r)[mask]
stp_sub   = np.array(io.history_st_p)[mask]
peff_sub  = np.array(io.history_P_eff)[mask]
mdots_sub = np.array(io.history_M_dot_s)[mask]

# チェックポイント時刻での数値をターミナルに表示
checkpoints = [1.05e6, 1.10e6, 1.15e6, 1.20e6, 1.25e6, 1.30e6, 1.346e6, 1.40e6, 1.428e6]
print(f"\n=== [{model_tag}] Io の質量変化 (～ 1.428 Myr) ===")
print(f"{'Time [Myr]':>10} | {'Mass [kg]':>11} | {'r [R_J]':>7} | {'St_p':>9} | {'P_eff':>9} | {'M_dot_s [g/s]':>13}")
print("-" * 74)
for tc in checkpoints:
    idx = np.argmin(np.abs(t_sub - tc))
    print(f"{t_sub[idx]/1e6:10.3f} | {M_sub[idx]:11.3e} | {r_sub[idx]:7.2f} | "
          f"{stp_sub[idx]:9.2e} | {peff_sub[idx]:9.2e} | {mdots_sub[idx]:13.2e}")
print("=" * 74)

# 質量変化のグラフを保存
plt.figure(figsize=(8, 5))
plt.plot(t_sub / 1e6, M_sub, color='tab:orange', linewidth=2, label=f'Io ({model_tag})')
plt.axvline(1.25, color='gray', linestyle=':', linewidth=1.2, label='Europa 出現 (1.25 Myr)')
plt.xlabel('Time (Myr)')
plt.ylabel('Io Mass (kg)')
plt.title(f'Io の質量変化 (1.00 ～ 1.428 Myr) [{model_tag}]')
plt.yscale('log')
plt.grid(True, which='both', linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(f"io_mass_1.428Myr_{model_tag}.png")
plt.close()

# ==========================================
# 追加: エウロパの質量変化 (1.25e6 ～ 1.700e6 yr) の出力・グラフ化
# ==========================================
model_tag = "central_flax"  # ★ beta.py に入れるときは "beta" に変更

europa = satellites[1]
t_arr = np.array(europa.history_t)
mask = t_arr <= 1.700e6

t_sub     = t_arr[mask]
M_sub     = np.array(europa.history_M_s)[mask]
r_sub     = np.array(europa.history_r)[mask]
stp_sub   = np.array(europa.history_st_p)[mask]
peff_sub  = np.array(europa.history_P_eff)[mask]
mdots_sub = np.array(europa.history_M_dot_s)[mask]
p2d_sub = np.array(europa.history_P_2d)[mask]
p3d_sub = np.array(europa.history_P_3d)[mask]

# チェックポイント時刻での数値をターミナルに表示
checkpoints = [1.25e6, 1.30e6, 1.35e6, 1.40e6, 1.45e6, 1.50e6, 1.55e6, 1.60e6, 1.65e6, 1.70e6]
print(f"\n=== [{model_tag}] Europa の質量変化と集積レジーム (～ 1.700 Myr) ===")
print(
    f"{'Time [Myr]':>10} | {'Mass [kg]':>11} | {'r [R_J]':>7} | {'St_p':>9} | "
    f"{'P_eff':>9} | {'P_2d':>9} | {'P_3d':>9} | {'支配':>4} | {'M_dot_s [g/s]':>13}"
)
print("-" * 107)

for tc in checkpoints:
    idx = np.argmin(np.abs(t_sub - tc))
    dom = "3D" if p3d_sub[idx] < p2d_sub[idx] else "2D"
    print(
        f"{t_sub[idx]/1e6:10.3f} | {M_sub[idx]:11.3e} | {r_sub[idx]:7.2f} | {stp_sub[idx]:9.2e} | "
        f"{peff_sub[idx]:9.2e} | {p2d_sub[idx]:9.2e} | {p3d_sub[idx]:9.2e} | {dom:>4} | {mdots_sub[idx]:13.2e}"
    )

print("=" * 107)

# 質量変化のグラフを保存
plt.figure(figsize=(8, 5))
plt.plot(t_sub / 1e6, M_sub, color='tab:orange', linewidth=2, label=f'Europa ({model_tag})')
plt.axvline(1.50, color='gray', linestyle=':', linewidth=1.2, label='Ganymede 出現 (1.50 Myr)')
plt.xlabel('Time (Myr)')
plt.ylabel('Europa Mass (kg)')
plt.title(f'Europa の質量変化 (1.25 ～ 1.700 Myr) [{model_tag}]')
plt.yscale('log')
plt.grid(True, which='both', linestyle=':', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(f"europa_mass_1.700Myr_{model_tag}.png")
plt.close()

# ==========================================
# 追加: エウロパの集積効率 (P_eff, P_2d, P_3d) の時間推移グラフ
# ==========================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})

t_Myr = t_sub / 1e6

# --- 上段: P_eff, P_2d, P_3d の推移 ---
ax1.plot(t_Myr, p2d_sub,  label=r'$P_{\mathrm{2D}}$', color='tab:blue',   linestyle='--', linewidth=1.8)
ax1.plot(t_Myr, p3d_sub,  label=r'$P_{\mathrm{3D}}$', color='tab:red',    linestyle='--', linewidth=1.8)
ax1.plot(t_Myr, peff_sub, label=r'$P_{\mathrm{eff}}$ (実効)', color='black', linewidth=2.2)

# 支配的な領域を背景色で薄く塗り分け
ax1.fill_between(t_Myr, 1e-10, 1e2, where=(p3d_sub < p2d_sub), color='tab:red',  alpha=0.07, label='3D 支配領域')
ax1.fill_between(t_Myr, 1e-10, 1e2, where=(p2d_sub <= p3d_sub), color='tab:blue', alpha=0.07, label='2D 支配領域')

ax1.set_yscale('log')
ax1.set_ylim(min(peff_sub) * 0.5, max(max(p2d_sub), max(p3d_sub)) * 2.0)
ax1.set_ylabel('Accretion Efficiency')
ax1.set_title(f'Europa の集積効率レジーム推移 [{model_tag}]')
ax1.grid(True, which='both', linestyle=':', alpha=0.6)
ax1.legend(loc='lower right', fontsize=9)

# --- 下段: P_3D / P_2D の比（1.0 未満なら 3D 支配、1.0 超なら 2D 支配） ---
ratio_3d_2d = p3d_sub / p2d_sub
ax2.plot(t_Myr, ratio_3d_2d, color='tab:purple', linewidth=1.8, label=r'$P_{\mathrm{3D}} / P_{\mathrm{2D}}$')
ax2.axhline(1.0, color='black', linestyle=':', linewidth=1.2, label=r'境界 ($P_{\mathrm{3D}} = P_{\mathrm{2D}}$)')
ax2.set_yscale('log')
ax2.set_xlabel('Time (Myr)')
ax2.set_ylabel(r'$P_{\mathrm{3D}} / P_{\mathrm{2D}}$')
ax2.grid(True, which='both', linestyle=':', alpha=0.6)
ax2.legend(loc='upper left', fontsize=9)

# 右軸にエウロパの軌道半径を重ねて、どの軌道で切り替わったか確認
ax2_r = ax2.twinx()
ax2_r.plot(t_Myr, r_sub, color='tab:green', linestyle='-.', alpha=0.7, linewidth=1.5, label=r'$r_{\mathrm{orb}}$ [$R_J$]')
ax2_r.set_ylabel('Orbital Radius [$R_J$]', color='tab:green')
ax2_r.tick_params(axis='y', labelcolor='tab:green')
ax2_r.legend(loc='upper right', fontsize=9)

plt.tight_layout()
plt.savefig(f"europa_peff_regime_{model_tag}.png", dpi=150)
plt.close()
print(f"グラフを europa_peff_regime_{model_tag}.png に保存しました。")

# ==========================================
# 追加: L_accとL_contの時間推移グラフ
# ==========================================
t_myr = np.array(history_disk_mass_t) / 1.0e6
L_cont_arr = np.array(history_L_cont) 
L_acc_arr  = np.array(history_L_acc) 

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_myr, L_cont_arr, label=r'$L_{\mathrm{cont}}$', color='tab:blue',   linewidth=2.0)
ax.plot(t_myr, L_acc_arr,  label=r'$L_{\mathrm{acc}}$',  color='tab:orange', linewidth=2.0)
ax.axvline(t_gap / 1.0e6, color='gray', linestyle='--', linewidth=1.0,
           label=fr'$t_{{\mathrm{{gap}}}} = {t_gap/1.0e6:.1f}\ \mathrm{{Myr}}$')

ax.set_yscale('log')
ax.set_xlabel('Time [Myr]', fontsize=12)
ax.set_ylabel(r'Luminosity [$L_\odot$]', fontsize=12)
ax.grid(True, which='both', linestyle=':', alpha=0.6)
ax.legend(fontsize=12)

plt.tight_layout()
plt.savefig('compare_L_cont_acc.png', dpi=150)
plt.close()