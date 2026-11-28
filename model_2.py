"""To develop a multiple layered radial density structure planet using the equation of state
equation, you will need to develop a temperature model if the interior.
4) For the temperature profile, determine if each interior layer is conductive or convective.
Do this by calculating the Rayleigh number for each spherical shell. Then, construct the 3
possible thermal profiles for your planet using the appropriate thermal models. Use 3
bottom core (r = 0) temperature values from literature (min/mean/max) for your planet
in the assessment of the sensitivity to thermal characteristics of the interior. If convective
make use of the thermal boundary layer model. (Numerical model)
5) Use the thermal profile to calculate the density profile of your planet in accordance
with the equation of state. Select the appropriate bulk modulus and thermal expansivity
factor based on the suspected composition of each layer. Report on the models and
motivate your choice for composition. (Physical model)
6) Construct profiles of the pressure, gravity, density, chosen composition, and
temperature for the three thermal scenarios. Iterate such that model 2 fits to the
observed: Mass, Radius, and Moment of Inertia (Production Run)"""

import numpy as np
import matplotlib.pyplot as plt

import model_1 as m1


def Ra(rho, alpha, g, DT, D, kappa, eta):
    return (rho * alpha * g * DT * D**3) / (kappa * eta)

def kappa(k, rho, Cp):
    return k / (rho * Cp)

def assess_layer(Ra):
    Ra_crit = 1000
    if Ra <= Ra_crit:
        return "conductive"
    else:
        return "convective"

def cond_T(T_0, T_1, r):
    a = (T_1 - T_0) / (r[-1] - r[0])
    b = T_0 - a * r[0]
    return a * r + b

def du(D, Ra):
    Ra_crit = 1000
    return min(D / 2, D * (Ra_crit / Ra) ** (1 / 3))

def dT_dz(alpha, g, T, Cp):
    return (alpha * g * T) / Cp

def conv_T(T_0, T_1, r, du, alpha, g, Cp):
    T_avg = (T_0 + T_1) / 2.0
    r_m0 = r[0] + du
    r_m1 = r[-1] - du

    r_mid_idx = np.where((r <= r_m1) & (r >= r_m0))[0]
    r_mid = r[r_mid_idx[0]:r_mid_idx[-1]+1]
    r_u = r[r_mid_idx[-1]+1:]
    r_l = r[:r_mid_idx[0]]

    a_m = -dT_dz(alpha, g, T_avg, Cp)
    r_avg = (r[0] + r[-1]) / 2
    b_m = T_avg - a_m * r_avg
    T_mid = a_m * r_mid + b_m

    a_u = (T_mid[-1] - T_1) / (r_mid[-1] - r_u[-1])
    b_u = T_1 - a_u * r_u[-1]
    T_u = a_u * r_u + b_u

    a_l = (T_mid[0] - T_0) / (r_mid[0] - r_l[0])
    b_l = T_0 - a_l * r_l[0]
    T_l = a_l * r_l + b_l

    T_conv = np.concatenate((T_l, T_mid, T_u))
    return T_conv

def construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, K_layers, rho_layers, t_layers, n):
    DT_layers = np.zeros_like(t_layers)
    for i in range(DT_layers.shape[0]):
        DT_layers[i] = T_bounds[i] - T_bounds[i + 1]
    r_layers = np.cumsum(t_layers)
    r, M, _ = m1.mass(t_layers, rho_layers, n)
    g = m1.gravity(M, r)
    r = np.array(r)
    g_layers = np.zeros_like(t_layers)
    for i in range(r_layers.shape[0]):
        if i == 0:
            g_ind = np.where((r <= r_layers[i]))[0]
        else:
            g_ind = np.where((r <= r_layers[i]) & (r > r_layers[i - 1]))[0]
        g_layer = g[g_ind[0]:g_ind[-1] + 1]
        g_layers[i] = np.mean(g_layer)
    Ra_layers = Ra(rho_layers, alpha_layers, g_layers, DT_layers, t_layers, kappa(k_layers, rho_layers, Cp_layers), eta_layers)
    T_list = []
    for i in range(t_layers.shape[0]):
        type = assess_layer(Ra_layers[i])
        if i == 0:
            idx = np.where(r <= r_layers[i])[0]
        else:
            idx = np.where((r <= r_layers[i]) & (r > r_layers[i - 1]))[0]
        r_curr = r[idx[0]:idx[-1] + 1]
        if type == "conductive":
            T = cond_T(T_bounds[i], T_bounds[i + 1], r_curr)
        else:
            T = conv_T(T_bounds[i], T_bounds[i + 1], r_curr, du(t_layers[i], Ra_layers[i]), alpha_layers[i], g_layers[i], Cp_layers[i])
        if i == 0:
            T_list.append(T)
        else:
            T_list.append(T)

    T_layers = np.concatenate(T_list)
    return T_layers

if __name__ == "__main__":
    T_bounds = np.array([5400.0, 5050.0, 4000.0, 1200.0, 737.0])
    alpha_layers = np.array([1e-5, 1.3e-5, 2.5e-5, 2.5e-5])
    k_layers = np.array([50.0, 40.0, 4.0, 2.5])
    Cp_layers = np.array([650.0, 780.0, 1200.0, 1000.0])
    eta_layers = np.array([1e20, 1e-2, 1e21, 1e25])
    K_layers = np.array([165e9, 125e9, 210e9, 75e9])
    rho_layers = np.array([12800, 10900, 4500, 2900])
    t_layers = np.array([1200e3, 1950e3, 2851.8e3, 50e3])
    n = 10000

    r, M, _ = m1.mass(t_layers, rho_layers, n)

    T = construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, K_layers, rho_layers, t_layers, n)
    np.save("T.npy", T)
    plt.plot(r, T)
    plt.show()