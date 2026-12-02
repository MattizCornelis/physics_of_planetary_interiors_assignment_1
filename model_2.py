import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import scipy as sp

T_surf = 740.0
T_core = 5300.0

def Tz(z1, z2, T1, T2, z):
    a = (T2 - T1) / (z2 - z1)
    b = T1 - a * z1
    return a * z + b

def kappa(k, rho, Cp):
    return k / (rho * Cp)

def Ra(rho, alpha, g, DT, D, kappa, eta):
    return (rho * alpha * g * DT * D ** 3) / (kappa * eta)

def cond_conv(Ras):
    types = []
    Racrit = 450
    for r_val in Ras:
        if r_val < Racrit:
            types.append("conductive")
        elif r_val < 1e7:
            types.append("convective")
        else:
            types.append("unstable")
    return types

def du(D, Ra_val):
    Racrit = 450
    return D * (Racrit / Ra_val) ** (1 / 3)

def dT_conv(alpha, g, T, Cp):
    return (alpha * g * T) / Cp

def T_profile(q, T_core):
    T_surf = 740.0

    # Ordered from center -> surface for model_1
    t_layers = np.array([3228.0e3, 2091.0e3, 673.0e3, 60.0e3])
    rho_layers = np.array([10600.0, 4900.0, 3378.0, 2950.0])

    n = m1.n
    r_m, m, moi = m1.mass(t_layers, rho_layers, n)
    g = m1.gravity(m, r_m)
    r_p, p = m1.pressure(t_layers, rho_layers, n, g, r_m)

    # Ordered from surface (crust) -> center (core)
    etas = np.array([1e23, 1e21, 3e22, 1e-2])
    alphas = np.array([2.5e-5, 3.0e-5, 3.0e-5, 1.0e-5])
    ks = np.array([3.0, 4.2, 9.5, 80.0])
    Cps = np.array([1200.0, 1200.0, 1200.0, 800.0])

    R = np.sum(t_layers)

    # Flip layer arrays to run surface -> center, and convert radius r_m to depth z_m
    t_layers = t_layers[::-1]
    rho_layers = rho_layers[::-1]
    z_bounds = np.concatenate(([0.0], np.cumsum(t_layers)))

    z_m = (R - r_m)[::-1]
    g_depth = g[::-1]

    g_layers = []
    for i in range(len(t_layers)):
        mask = (z_bounds[i] <= z_m) & (z_m <= z_bounds[i + 1])
        g_layers.append(np.mean(g_depth[mask]))
    g_layers = np.array(g_layers)

    Ts_init = Tz(z_bounds[0], z_bounds[-1], T_surf, T_core, z_bounds)
    DTs_init = Ts_init[1:] - Ts_init[:-1]

    Ras = Ra(rho_layers, alphas, g_layers, DTs_init, t_layers, kappa(ks, rho_layers, Cps), etas)
    types = cond_conv(Ras)

    derivatives = []
    thicknesses = []

    for i, layer_type in enumerate(types):
        T_mid = 0.5 * (Ts_init[i] + Ts_init[i + 1])
        if layer_type == "conductive":
            derivatives.append(q / ks[i])
            thicknesses.append(t_layers[i])
        elif layer_type in ("convective", "unstable"):
            du_curr = du(t_layers[i], Ras[i])
            derivatives.append(q / ks[i])
            thicknesses.append(du_curr)
            derivatives.append(dT_conv(alphas[i], g_layers[i], T_mid, Cps[i]))
            thicknesses.append(t_layers[i] - 2 * du_curr)
            derivatives.append(q / ks[i])
            thicknesses.append(du_curr)

    return np.array(derivatives, dtype=float), np.array(thicknesses, dtype=float)

def Delta(q_arr):
    q = float(q_arr[0])
    derivatives, thicknesses = T_profile(q, T_core)
    T_center_calc = T_surf + np.sum(derivatives * thicknesses)
    return [T_center_calc - T_core]

def eval_T(T_core):
    sol = sp.optimize.fsolve(Delta, [0.05])
    q = float(sol[0])
    print("Surface heat flux q [W/m^2]:", q)

    derivatives, thicknesses = T_profile(q, T_core)
    z = np.concatenate(([0.0], np.cumsum(thicknesses)))
    T = np.concatenate(([T_surf], T_surf + np.cumsum(derivatives * thicknesses)))

    return z, T

def print_plot(T_core, label):

    z, T = eval_T(T_core)

    plt.plot(T, z / 1e3, label=label)


if __name__ == "__main__":
    T_min = 4940 - 70
    T_max = 6100
    T_mean = (T_min + T_max) / 2.0
    T_cores = np.array([T_min, T_mean, T_max])
    labels = ["min", "mean", "max"]
    plt.figure(figsize=(6, 5))
    for i, T_core in enumerate(T_cores):
        print_plot(T_core, labels[i])
    plt.gca().invert_yaxis()
    plt.xlabel("Temperature [K]")
    plt.ylabel("Depth [km]")
    plt.tight_layout()
    plt.show()