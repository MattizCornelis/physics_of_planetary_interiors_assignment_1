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

T_bounds = np.array([5160.0, # Aitta
                     3630.0, # Aitta, referenced in Dumoulin
                     1830.0, # Dumoulin, from figure 1
                     920.0, # Dumoulin, gradient from 740
                     740.0]) # Aitta


def Ra(rho, alpha, g, DT, D, kappa, eta):
    return (rho * alpha * g * DT * D**3) / (kappa * eta)

def kappa(k, rho, Cp):
    return k / (rho * Cp)

def assess_layer(Ra):
    Ra_crit = 450
    if Ra <= Ra_crit:
        return "conductive"
    else:
        return "convective"

def du(D, Ra):
    Ra_crit = 450
    Ra_max = 1e8
    if Ra <= Ra_max:
        return min(D / 2, D * (Ra_crit / Ra) ** (1 / 3))
    else:
        return 0

def dT_dz(alpha, g, T, Cp):
    return (alpha * g * T) / Cp

def conv_T(T_0, T_1, r0, r1, du, alpha, g, Cp):
    T_avg = (T_0 + T_1) / 2.0
    if du != 0:
        r_l = r0 + du
        r_u = r1 - du

        a = -dT_dz(alpha, g, T_avg, Cp)
        r_avg = (r0 + r1) / 2
        b = T_avg - a * r_avg
        T_l = a * r_l + b
        #T_l = min(T_0, T_l)
        T_u = a * r_u + b
        #T_u = max(T_1, T_u)
    else:
        T_l = T_0
        T_u = T_1
        r_avg = (r0 + r1) / 2
        r_l = r_avg
        r_u = r_avg

    return T_l, r_l, T_u, r_u

def construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho_layers, t_layers, n):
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
            g_idx = np.where((r <= r_layers[i]))[0]
        else:
            g_idx = np.where((r <= r_layers[i]) & (r > r_layers[i - 1]))[0]
        g_layer = g[g_idx[0]:g_idx[-1] + 1]
        g_layers[i] = np.mean(g_layer)
    Ra_layers = Ra(rho_layers, alpha_layers, g_layers, DT_layers, t_layers, kappa(k_layers, rho_layers, Cp_layers), eta_layers)
    T_list = []
    r_list = []
    for i in range(t_layers.shape[0]):
        type = assess_layer(Ra_layers[i])
        if i == 0:
            r0 = 0
        else:
            r0 = r_layers[i - 1]
        r1 = r_layers[i]

        if i == 0:
            T_list.append(T_bounds[0])
            r_list.append(r0)

        if type == "convective":
            T_l, r_l, T_u, r_u = conv_T(T_bounds[i], T_bounds[i + 1], r0, r1, du(t_layers[i], Ra_layers[i]),
                                        alpha_layers[i], g_layers[i], Cp_layers[i])
            T_list.append(T_l)
            r_list.append(r_l)
            T_list.append(T_u)
            r_list.append(r_u)

        T_list.append(T_bounds[i+1])
        r_list.append(r1)

    T = np.interp(r, r_list, T_list)
    return T, r

def T_cont(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho, r, t_layers):
    DT_layers = np.zeros_like(t_layers)
    for i in range(DT_layers.shape[0]):
        DT_layers[i] = T_bounds[i] - T_bounds[i + 1]
    r_layers = np.cumsum(t_layers)
    m, _ = m1.mass_cont(rho, r)
    g = m1.gravity(m, r)
    g_layers = np.zeros_like(t_layers)
    rho_layers = np.zeros_like(t_layers)
    for i in range(r_layers.shape[0]):
        if i == 0:
            lyr_idx = np.where((r <= r_layers[i]))[0]
        else:
            lyr_idx = np.where((r <= r_layers[i]) & (r > r_layers[i - 1]))[0]
        g_layer = g[lyr_idx[0]:lyr_idx[-1] + 1]
        rho_layer = rho[lyr_idx[0]:lyr_idx[-1] + 1]
        g_layers[i] = np.mean(g_layer)
        rho_layers[i] = np.mean(rho_layer)
    Ra_layers = Ra(rho_layers, alpha_layers, g_layers, DT_layers, t_layers, kappa(k_layers, rho_layers, Cp_layers),
                   eta_layers)
    T_list = []
    r_list = []
    for i in range(t_layers.shape[0]):
        type = assess_layer(Ra_layers[i])
        if i == 0:
            r0 = 0
        else:
            r0 = r_layers[i - 1]
        r1 = r_layers[i]

        if i == 0:
            T_list.append(T_bounds[0])
            r_list.append(r0)

        if type == "convective":
            T_l, r_l, T_u, r_u = conv_T(T_bounds[i], T_bounds[i + 1], r0, r1, du(t_layers[i], Ra_layers[i]),
                                        alpha_layers[i], g_layers[i], Cp_layers[i])
            T_list.append(T_l)
            r_list.append(r_l)
            T_list.append(T_u)
            r_list.append(r_u)

        T_list.append(T_bounds[i + 1])
        r_list.append(r1)

    T = np.interp(r, r_list, T_list)

    return T, r

def eos(rho_0_layers, T_0_layers, p_0_layers, alpha_layers, K_layers, T, p, r, t_layers):
    r_layers = np.cumsum(t_layers)
    rho_list = []

    for i in range(t_layers.shape[0]):
        if i == 0:
            layer_idx = np.where(r <= r_layers[i])[0]
        elif i == t_layers.shape[0] - 1:
            layer_idx = np.where(r > r_layers[i - 1])[0]
        else:
            layer_idx = np.where((r <= r_layers[i]) & (r > r_layers[i-1]))[0]
        T_curr = T[layer_idx[0]:layer_idx[-1] + 1]
        p_curr = p[layer_idx[0]:layer_idx[-1] + 1]
        dT = T_curr - T_0_layers[i]
        dp = p_curr - p_0_layers[i]
        rho = rho_0_layers[i] * (1 - alpha_layers[i] * dT + (1 / K_layers[i]) * dp)
        rho_list.append(rho)
    rho_layers = np.concatenate(rho_list)
    return rho_layers

def iterate(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho, r, t_layers, rho_0_layers, T_0_layers, p_0_layers, K_layers, verbose=False, return_info=False):
    count = 0
    tol = 1e-8
    count_max = 100
    drho = np.inf
    drho_last = np.inf
    converged = False
    diverged = False
    w = 0.3
    while count < count_max:
        T, r = T_cont(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho, r, t_layers)
        m, _ = m1.mass_cont(rho, r)
        g = m1.gravity(m, r)
        p = m1.press_cont(rho, r, g)
        rho_new = eos(rho_0_layers, T_0_layers, p_0_layers, alpha_layers, K_layers, T, p, r, t_layers)
        drho = np.max(np.abs((rho_new - rho) / rho))
        count += 1
        if not np.isfinite(drho) or np.any(~np.isfinite(rho_new)) or np.any(rho_new <= 0):
            diverged = True
            break
        if drho > drho_last:
            diverged = True
            break
        rho = (1 - w) * rho + w * rho_new
        drho_last = drho
        if drho <= tol:
            converged = True
            break

    info = {"converged": converged, "diverged": diverged, "iterations": count, "relative_change": drho}
    if verbose and count >= count_max and not converged:
        print(f"Maximum number of iterations reached, exited with relative difference of {drho}")
    if verbose and converged:
        print(f"Desired tolerance reached after {count} iteration(s) with a relative difference of {drho}")
    if verbose and diverged:
        print(f"Iterations started to diverge: early stop was required after {count} iterations with a relative difference of {drho}")

    if return_info:
        return rho, info
    return rho

def opt_obj(x_0_scaled, x_norm, n, R_ref, m_ref, moi_ref, T_bounds=None):
    if T_bounds is None:
        T_bounds = globals()["T_bounds"]
    x_0 = x_0_scaled * x_norm
    t_layers = x_0[:4]
    fractions = x_0[4:]
    rho_layers = m1.char_comp(fractions, "rho")
    alpha_layers = m1.char_comp(fractions, "alpha")
    k_layers = m1.char_comp(fractions, "k")
    Cp_layers = m1.char_comp(fractions, "Cp")
    eta_layers = m1.char_comp(fractions, "eta")
    T, r = construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho_layers, t_layers, n)
    r_m, m, _ = m1.mass(t_layers, rho_layers, n)
    g = m1.gravity(m, r_m)
    _, p = m1.pressure(t_layers, rho_layers, n, g, r_m)
    rho_0_layers = m1.char_comp(fractions, "rho_0")
    T_0_layers = m1.char_comp(fractions, "T_0")
    p_0_layers = m1.char_comp(fractions, "p_0")
    K_layers = m1.char_comp(fractions, "K")
    rho = eos(rho_0_layers, T_0_layers, p_0_layers, alpha_layers, K_layers, T, p, r, t_layers)
    rho, iteration_info = iterate(
        T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho, r, t_layers,
        rho_0_layers, T_0_layers, p_0_layers, K_layers, return_info=True,
    )
    if not iteration_info["converged"]:
        return 1e3 + min(iteration_info["relative_change"], 1e3)
    m, moi = m1.mass_cont(rho, r)
    R_out, m_out, moi_out = r[-1], m[-1], moi[-1]
    m_err = (m_out - m_ref) / m_ref
    moi_err = (moi_out - moi_ref) / moi_ref
    R_err = (R_out - R_ref) / R_ref
    return m_err**2 + (1e2 * moi_err)**2 + R_err**2

if __name__ == "__main__":
    fractions = np.ones(12)
    t_layers = np.array([3228.0e3,  # From Aitta
                         2091.0e3,  # From Aitta (5319 - 3228)
                         703.0e3,  # From Aitta (6052 - rest)
                         30.0e3])  # Aitta
    rho_layers = m1.char_comp(fractions, "rho")
    alpha_layers = m1.char_comp(fractions, "alpha")
    k_layers = m1.char_comp(fractions, "k")
    Cp_layers = m1.char_comp(fractions, "Cp")
    eta_layers = m1.char_comp(fractions, "eta")
    rho_0_layers = m1.char_comp(fractions, "rho_0")
    T_0_layers = m1.char_comp(fractions, "T_0")
    p_0_layers = m1.char_comp(fractions, "p_0")
    K_layers = m1.char_comp(fractions, "K")
    n = m1.n

    T, r = construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho_layers, t_layers, n)
    r_m, m, _ = m1.mass(t_layers, rho_layers, n)
    g = m1.gravity(m, r_m)
    _, p = m1.pressure(t_layers, rho_layers, n, g, r_m)
    rho = eos(rho_0_layers, T_0_layers, p_0_layers, alpha_layers, K_layers, T, p, r, t_layers)
    plt.plot(r, T)
    plt.xlabel("Radius [m]")
    plt.ylabel("Temperature [K]")
    plt.show()
    plt.plot(r, rho)
    plt.xlabel("Radius [m]")
    plt.ylabel(r"Density [$kg/m^3$]")
    plt.show()
    rho = iterate(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho, r, t_layers, rho_0_layers, T_0_layers, p_0_layers, K_layers)
    plt.plot(r, rho)
    plt.xlabel("Radius [m]")
    plt.ylabel(r"Density [$kg/m^3$]")
    plt.show()
