import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve 
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd 

# --- 0. Constantes Físicas ---
G = 6.674e-11   
k_B = 1.3806e-23 
m_u = 1.6605e-27 
m_e = 9.109e-31 
h = 6.626e-34 
gamma = 5/3
a = 7.5657e-16
c = 2.9979e8
sigma = 5.6704e-8

M_sun = 1.989e30
R_sun = 6.957e8
L_sun = 3.828e26

X = 0.70  
Y = 0.28  
Z = 0.02  

mu = 1 / (2 * X + 0.75 * Y + 0.5 * Z)
C_gas = k_B / (mu * m_u) 
mu_e = 2 / (1 + X)    

Mv_sun = 4.83 

# Coeficientes
K_ES = 0.02 * (1 + X) 
K_KR = 1.36e23        
K_H_MINUS = 2.5e-31   
epsilon_pp_0 = 1.5e-15 * 1.1e-9
alpha_pp = 4.0          
epsilon_CNO_0 = 1.0e-17 * 1.1e-9
alpha_CNO = 17.0        

SAFETY_THRESHOLD = 1e-10 

# --- Funciones de Física Estelar (Integración de EDOs) ---

def calculate_P_deg(rho):
    if rho < SAFETY_THRESHOLD: return SAFETY_THRESHOLD 
    Termino_h = h / (m_e * c)
    Termino_n_e = (3.0 * rho) / (8.0 * np.pi * mu_e * m_u)
    x = Termino_h * (Termino_n_e**(1/3))
    
    K1_deg = (h**2 / (20 * m_e)) * (3 / (np.pi * m_u * mu_e))**(2/3) 
    K2_deg = (h * c / 8) * (3 / (np.pi * m_u * mu_e))**(1/3)         

    if x < 0.1: P_deg = K1_deg * (rho**(5/3))
    elif x > 10: P_deg = K2_deg * (rho**(4/3))
    else: P_deg = (K1_deg * (rho**(5/3)) + K2_deg * (rho**(4/3))) / 2 
    return P_deg

def calculate_kappa(rho, T):
    kappa_es = K_ES
    kappa_kramers = K_KR * rho * (T**-3.5)
    
    if T > 2500 and T < 7000: kappa_h_minus = K_H_MINUS * (rho**0.5) * (T**9.0)
    else: kappa_h_minus = 1e-15
        
    kappa = kappa_es + kappa_kramers + kappa_h_minus
    return np.clip(kappa, 1e-4, 1e4)

def run_stellar_model(M_solar_input, initial_guess_rho, initial_guess_T):
    M_star = M_solar_input * M_sun
    R_star_est = R_sun * M_solar_input**0.6 
    L_star_est = L_sun * M_solar_input**3.5 
    T_eff_ref = (L_star_est / (4 * np.pi * R_star_est**2 * sigma))**0.25 
    
    r_start = 1e-10
    r_span = [r_start, R_star_est * 1.5] 
    
    def check_T_boundary(r, Y): return Y[3] - T_eff_ref
    check_T_boundary.terminal = True
    check_T_boundary.direction = -1

    def stellar_structure_eqs(r, Y):
        P_total, m, l, T = Y 
        if r < 1e-9: r = 1e-9
        T_min = T_eff_ref / 2
        P_min = 1e3
        T = np.maximum(T, T_min)
        P_rad = (1/3) * a * T**4
        rho_est = (P_total - P_rad) / (C_gas * T) if T > T_min else 1e-9
        if rho_est < 1e-9: rho_est = 1e-9
        P_deg = calculate_P_deg(rho_est)
        P_gas = P_total - P_rad - P_deg
        if P_gas < P_min * 1e-5: P_gas = P_min * 1e-5
        rho = P_gas / (C_gas * T)
        if rho < 1e-9: rho = 1e-9 
        
        dP_dr = -G * m * rho / r**2
        dm_dr = 4 * np.pi * r**2 * rho
        T_M6 = T / 1e6
        epsilon_pp = epsilon_pp_0 * rho * (X**2) * (T_M6**alpha_pp)
        epsilon_CNO = epsilon_CNO_0 * rho * X * Z * (T_M6**alpha_CNO)
        epsilon_rate = epsilon_pp + epsilon_CNO 
        dl_dr = 4 * np.pi * r**2 * rho * epsilon_rate
        
        dT_dr_ad = (1 - 1/gamma) * (T / P_total) * dP_dr 
        kappa = calculate_kappa(rho, T)
        dT_dr_rad = -3.0 / (4.0 * a * c) * (kappa * rho) / (T**3) * l / (4.0 * np.pi * r**2)
        dT_dr = np.maximum(dT_dr_rad, dT_dr_ad) 
        return [dP_dr, dm_dr, dl_dr, dT_dr]

    def shooting_function_RhoT(X_guess):
        rho_c, T_c = X_guess 
        if rho_c <= 0 or T_c <= 0: return [1e30, 1e30]
        
        P_gas_c = rho_c * C_gas * T_c
        P_rad_c = (1/3) * a * T_c**4
        P_deg_c = calculate_P_deg(rho_c)
        P_c = P_gas_c + P_rad_c + P_deg_c
        
        m_start = 4/3 * np.pi * r_start**3 * rho_c
        
        T_M6_c = T_c / 1e6
        epsilon_pp_c = epsilon_pp_0 * rho_c * (X**2) * (T_M6_c**alpha_pp)
        epsilon_CNO_c = epsilon_CNO_0 * rho_c * X * Z * (T_M6_c**alpha_CNO)
        epsilon_rate_c = epsilon_pp_c + epsilon_CNO_c
        l_start = 4/3 * np.pi * r_start**3 * rho_c * epsilon_rate_c
        
        Y0 = [P_c, m_start, l_start, T_c]
        
        solution = solve_ivp(stellar_structure_eqs, r_span, Y0, method='RK45', rtol=1e-6, atol=1e-8, events=check_T_boundary)
        
        m_final = solution.y[1, -1]
        l_final = solution.y[2, -1]
        
        Error_Masa = (m_final - M_star) / M_star 
        Error_Luminosidad = (l_final - L_star_est) / L_star_est 
        return [Error_Masa, Error_Luminosidad]

    initial_guess = [initial_guess_rho, initial_guess_T] 
    optimal_X_RhoT, _, ier_RhoT, _ = fsolve(shooting_function_RhoT, initial_guess, full_output=True, xtol=1e-3, maxfev=500)

    if ier_RhoT == 1:
        rho_c_opt, T_c_opt = optimal_X_RhoT
    else:
        rho_c_opt, T_c_opt = initial_guess

    P_gas_c_opt = rho_c_opt * C_gas * T_c_opt
    P_rad_c_opt = (1/3) * a * T_c_opt**4
    P_deg_c_opt = calculate_P_deg(rho_c_opt)
    P_c_opt = P_gas_c_opt + P_rad_c_opt + P_deg_c_opt
    
    m_start_opt = 4/3 * np.pi * r_start**3 * rho_c_opt
    T_M6_c_opt = T_c_opt / 1e6
    epsilon_pp_c_opt = epsilon_pp_0 * rho_c_opt * (X**2) * (T_M6_c_opt**alpha_pp)
    epsilon_CNO_c_opt = epsilon_CNO_0 * rho_c_opt * X * Z * (T_M6_c_opt**alpha_CNO)
    epsilon_rate_c_opt = epsilon_pp_c_opt + epsilon_CNO_c_opt
    l_start_opt = 4/3 * np.pi * r_start**3 * rho_c_opt * epsilon_rate_c_opt
    Y0_opt = [P_c_opt, m_start_opt, l_start_opt, T_c_opt]

    solution_opt = solve_ivp(stellar_structure_eqs, r_span, Y0_opt, method='RK45', rtol=1e-6, atol=1e-8, events=check_T_boundary)

    results = {
        'M_solar': M_solar_input,
        'R_calc': solution_opt.t[-1], 
        'L_final': solution_opt.y[2, -1],
    }
    return results

def run_all_models_for_hr():
    masses = np.array([
        0.8, 0.9, 1.0, 1.1, 1.2, 2.0, 3.0, 4.0, 5.0, 7.0, 
        10.0, 12.0, 15.0, 17.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0
    ])

    initial_T_base = 1.45e7
    initial_rho_base = 1.0e5
    M_base = 1.0
    hr_data = []

    print("--- Ejecutando 21 Modelos Estelares (Secuencia Principal) con EDOs ---")

    for M in masses:
        current_T_guess = initial_T_base * (M / M_base)**0.5
        current_rho_guess = initial_rho_base * (M_base / M)**1.5
            
        try:
            result = run_stellar_model(M_solar_input=M, initial_guess_rho=current_rho_guess, initial_guess_T=current_T_guess)
            if result['R_calc'] > SAFETY_THRESHOLD and result['L_final'] > SAFETY_THRESHOLD:
                hr_data.append(result)
            else:
                 print(f"  Advertencia: Resultados extremos o no válidos para M = {M:.1f} M_sol. Omitiendo.")
        except Exception as e:
            print(f"  ❌ Error o no convergencia para M = {M:.1f} M_sol. Omitiendo. Error: {e}")
            pass 
            
    return hr_data

def fetch_canonical_sp_data():
    """Devuelve una tabla de propiedades (T_eff, L) para clases espectrales de la SP (V)."""
    
    # Datos canónicos de la Secuencia Principal (Luminosity Class V)
    sp_data = {
        'T_eff': np.array([50000, 30000, 10000, 7500, 6000, 5000, 3500]), # K
        'L_solar': np.array([800000, 20000, 55, 5, 1.4, 0.35, 0.05]) # L/L_sun
    }
    
    print("\n--- Datos canónicos de la Secuencia Principal cargados (O5, B0, A0, F0, G0, K0, M0) ---")
    
    # Ordenar por temperatura (descendente para el H-R)
    sort_indices = np.argsort(sp_data['T_eff'])[::-1]
    sp_data['T_eff'] = sp_data['T_eff'][sort_indices]
    sp_data['L_solar'] = sp_data['L_solar'][sort_indices]
    
    return sp_data


# ----------------------------------------------------------------------
# --- Generación del Diagrama H-R Final (Semi-logarítmico) ---
# ----------------------------------------------------------------------

def plot_hr_diagram_final(hr_data_model, hr_data_real):
    
    plt.figure(figsize=(12, 8))
    ax = plt.gca()

    # --- 1. Datos del Modelo (Secuencia Principal) ---
    masses = np.array([d['M_solar'] for d in hr_data_model])
    L_final = np.array([d['L_final'] for d in hr_data_model])
    R_calc = np.array([d['R_calc'] for d in hr_data_model])
    
    T_eff_model = (L_final / (4 * np.pi * R_calc**2 * sigma))**0.25
    L_solar_model = L_final / L_sun
    
    # Filtrado y ordenamiento
    valid_model = (T_eff_model > SAFETY_THRESHOLD) & (L_solar_model > SAFETY_THRESHOLD)
    T_eff_model = T_eff_model[valid_model]
    L_solar_model = L_solar_model[valid_model]
    masses = masses[valid_model]
    
    sort_indices = np.argsort(T_eff_model)[::-1]
    T_eff_model = T_eff_model[sort_indices]
    L_solar_model = L_solar_model[sort_indices]
    masses = masses[sort_indices]
    
    # Plot Modelo
    plt.plot(T_eff_model, L_solar_model, 
             color='red', 
             linestyle='-', 
             linewidth=2.0,
             label='Modelo EDOs (Secuencia Principal)')
    
    plt.plot(T_eff_model, L_solar_model, 
             'o', 
             color='red', 
             markersize=6, 
             zorder=3)
    
    # Anotaciones de Masas
    for M, T, L in zip(masses, T_eff_model, L_solar_model):
        if M in [0.8, 1.0, 5.0, 10.0, 20.0, 30.0, 50.0]:
            xytext_offset = (5, -5) if M <= 10 else (5, 5) 
            plt.annotate(f'{M:.1f}'+r' $M_\odot$', (T, L), 
                         textcoords="offset points", xytext=xytext_offset, 
                         ha='left', va='center', fontsize=9, color='red',
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7, ec="none", lw=0))

    # --- 2. Datos Canónicos de Estrellas SP ---
    T_eff_real = hr_data_real['T_eff']
    L_solar_real = hr_data_real['L_solar']

    plt.plot(T_eff_real, L_solar_real, 
             's', 
             color='blue', 
             markersize=8, 
             zorder=4,
             linestyle='--', 
             alpha=0.6,
             label='Datos Canónicos de la Secuencia Principal (SP)')
    
    # --- 3. Configuración del Gráfico (Semi-logarítmico) ---
    plt.title('Diagrama H-R: Modelo Estelar vs. SP Canónica')
    plt.xlabel(r'Temperatura Efectiva $T_{eff}$ (K)')
    plt.ylabel(r'Luminosidad $L/L_{\odot}$')
    
    plt.yscale('log')
    plt.xscale('linear') 
    ax.invert_xaxis() 
    
    # --- Ajuste de Rango Normalizado (Visual) ---
    all_L = np.concatenate([L_solar_model, L_solar_real])
    all_T = np.concatenate([T_eff_model, T_eff_real])
    
    L_min = all_L.min()
    L_max = all_L.max()
    T_min = all_T.min()
    T_max = all_T.max()

    # Límites Y (Luminosidad - Logarítmica)
    ymin_plot = 10**np.floor(np.log10(L_min * 0.1)) 
    ymax_plot = 10**np.ceil(np.log10(L_max * 2))    
    ax.set_ylim(bottom=ymin_plot, top=ymax_plot)
    
    # Límites X (Temperatura - Lineal)
    xmax_plot = np.ceil(T_max / 1000) * 1000 + 5000 
    xmin_plot = np.floor(T_min / 1000) * 1000 - 1000 
    
    ax.set_xlim(left=xmax_plot, right=xmin_plot)

    # --- Configuración de Cuadrícula y Ticks ---
    
    # Ticks Y (Luminosidad - Logarítmica)
    ymin, ymax = ax.get_ylim()
    log_ymin_pow = np.floor(np.log10(ymin))
    log_ymax_pow = np.ceil(np.log10(ymax))
    major_ticks_log_y_powers = np.arange(log_ymin_pow, log_ymax_pow + 1)
    major_ticks_y_locs = 10**major_ticks_log_y_powers
    
    ax.yaxis.set_major_locator(ticker.FixedLocator(major_ticks_y_locs))
    ax.set_yticklabels([f'$10^{{{l:.0f}}}$' for l in major_ticks_log_y_powers])

    # Ticks X (Temperatura - Lineal)
    major_x_step = 5000
    major_ticks_x_locs = np.arange(0, xmax_plot + major_x_step, major_x_step)
    ax.xaxis.set_major_locator(ticker.FixedLocator(major_ticks_x_locs))
    
    # *** MODIFICACIÓN: SOLO CUADRÍCULA PRINCIPAL ***
    ax.grid(which='major', axis='both', linestyle='--', color='gray', alpha=0.7)
    # Se eliminaron las líneas para la cuadrícula secundaria (which='minor')
    
    plt.legend(loc='lower left', framealpha=0.8)
    
    plt.tight_layout()
    plt.savefig('diagrama_hr_sp_semilog_clean.png')
    plt.show()

# --- EJECUCIÓN DEL PROGRAMA ---
# (Este paso integrará las EDOs para cada masa)
data_from_edos = run_all_models_for_hr()
# Carga los datos de la Secuencia Principal estandarizada
data_canonical = fetch_canonical_sp_data()

if data_from_edos:
    plot_hr_diagram_final(data_from_edos, data_canonical)
    print("\n--- ¡El Diagrama H-R Semi-logarítmico con cuadrícula principal limpia ha sido generado! ---")