import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import scipy as sp

T_surf = 740
T_core = 5300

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
    for Ra in Ras:
        if Ra < Racrit:
            types.append("conductive")
        elif 1e7 > Ra > Racrit:
            types.append("convective")
        else:
            types.append("unstable")
    return types

def du(D, Ra):
    Racrit = 450
    return D * (Racrit / Ra)**(1 / 3)

def dT_conv(alpha, g, T, Cp):
    return (alpha * g * T) / Cp

def Delta(q):
    T_surf = 740
    T_core = 5300
    t_layers = np.array([3228.0e3,
                         2091.0e3,
                         673.0e3,
                         60.0e3])

    rho_layers = np.array([10600,
                           4900,
                           3378,
                           2950])

    n = m1.n

    r_m, m, moi = m1.mass(t_layers, rho_layers, n)
    g = m1.gravity(m, r_m)
    r_p, p = m1.pressure(t_layers, rho_layers, n, g, r_m)

    etas = np.array([1e23,
                     1e21,
                     1e23,
                     1e-2])
    alphas = np.array([1.6e-5,
                       3e-5,
                       3e-5,
                       1e-5])
    ks = np.array([3.0,
                   4.2,
                   9.5,
                   80])
    Cps = np.array([1200,
                    1200,
                    1200,
                    800])

    R = np.sum(t_layers)

    z_bounds = np.cumsum(t_layers[::-1])
    z_bounds = np.concatenate(([0], z_bounds))
    rho_layers = rho_layers[::-1]
    t_layers = t_layers[::-1]
    z_m = r_m[::-1]
    g = g[::-1]
    g_layers = []
    for i in np.arange(t_layers.shape[0]):
        gs = []
        for idx in np.where((z_bounds[i] <= z_m) & (z_m <= z_bounds[i + 1]))[0]:
            gs.append(g[idx])
        g_layers.append(np.mean(gs))

    Ts_init = Tz(z_bounds[0], z_bounds[-1], T_surf, T_core, z_bounds)
    DTs_init = Ts_init[1::] - Ts_init[:-1:]

    Ras = Ra(rho_layers, alphas, g_layers, DTs_init, t_layers, kappa(ks, rho_layers, Cps), etas)
    types = cond_conv(Ras)

    derivatives = []
    thicknesses = []

    for i, type in enumerate(types):
        if type == "conductive":
            derivatives.append(q / ks[i])
            thicknesses.append(t_layers[i])
        if type == "convective":
            du_curr = du(t_layers[i], Ras[i])
            derivatives.append(q / ks[i])
            thicknesses.append(du_curr)
            derivatives.append(dT_conv(alphas[i], g_layers[i], (Ts_init[i] + Ts_init[i+1]) / 2, Cps[i]))
            thicknesses.append(t_layers[i] - 2 * du_curr)
            derivatives.append(q / ks[i])
            thicknesses.append(du_curr)
        if type == "unstable":
            derivatives.append(dT_conv(alphas[i], g_layers[i], (Ts_init[i] + Ts_init[i + 1]) / 2, Cps[i]))
            thicknesses.append(t_layers[i] - 2 * du_curr)

    derivatives = np.array(derivatives)
    thicknesses = np.array(thicknesses)

    DT_tot = T_surf + np.sum(derivatives * thicknesses)

    return DT_tot - T_core

sol = sp.optimize.fsolve(Delta, [0])
print(sol)
