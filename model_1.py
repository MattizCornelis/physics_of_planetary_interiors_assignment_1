"""
Develop a multiple layered homogenous density structure that uses average densities
from the composition you. Calculate your own internal pressure and gravity profiles.
Check if your model fit with the observed: Mass, Radius and Moment of Inertia. Selected
the least known parameter from literature (layer thickness or composition) and study the
sensitivity of that parameter with respect to Mass and Moment of Inertia. Make 3 models
that fit the observations (min/mean/max)
"""

import numpy as np
import matplotlib.pyplot as plt
import composition as comp

n = 100000

def dM(r, rho):
    return 4 * np.pi * rho * r ** 2

def dp(rho, g):
    return - rho * g

def dmoi(r, rho):
    return 8 * np.pi / 3 * rho * r ** 4

def Euler_M(M_0, r_0, dr, rho, dM):
    r = r_0 + dr
    M = M_0 + dr * dM(r_0, rho)
    return r, M

def Euler_p(p_0, r_0, dr, rho, g, dp):
    r = r_0 - dr
    p = p_0 - dr * dp(rho, g)
    return r, p

def Euler_moi(moi_0, r_0, dr, rho, dmoi):
    r = r_0 + dr
    moi = moi_0 + dr * dmoi(r_0, rho)
    return r, moi

def char_comp(fractions, key):
    minerals = comp.minerals
    layers = 0
    rho_layers = []
    for mineral in minerals:
        if minerals[mineral]["layer"] > layers:
            layers = minerals[mineral]["layer"]
    for layer in range(layers):
        rho_curr = []
        j = 0
        count = 0
        for mineral in minerals:
            if minerals[mineral]["layer"] == layer + 1:
                rho_curr.append(minerals[mineral][key] * fractions[j])
                count += fractions[j]
            j += 1
        rho_layers.append(np.sum(rho_curr) / count)
    return np.array(rho_layers)


def rho(rho_layers, t_layers, r):
    r_layers = np.cumsum(t_layers)
    if r >= r_layers[-1]:
        return rho_layers[-1]
    idx = np.searchsorted(r_layers, r, side="right")
    return rho_layers[idx]

def mass(t_layers, rho_layers, n):
    R = np.sum(t_layers)
    dr = R / n
    r_curr = np.arange(n) * dr
    r_log = r_curr + dr
    boundaries = np.cumsum(t_layers)
    layer_idx = np.minimum(np.searchsorted(boundaries, r_curr, side="right"), len(rho_layers) - 1)
    rho_curr = np.asarray(rho_layers)[layer_idx]

    mass_log = np.cumsum(4 * np.pi * rho_curr * r_curr**2 * dr)
    moi_log = np.cumsum((8 * np.pi / 3) * rho_curr * r_curr**4 * dr)
    moi_log = np.divide(moi_log, mass_log * r_log**2, out=np.zeros_like(moi_log), where=(mass_log * r_log**2) != 0)
    return r_log, mass_log, moi_log

def bulk_mass_moi(t_layers, rho_layers):
    r_outer = np.cumsum(t_layers)
    r_inner = np.r_[0.0, r_outer[:-1]]
    mass = np.sum((4 * np.pi / 3) * rho_layers * (r_outer**3 - r_inner**3))
    inertia = np.sum((8 * np.pi / 15) * rho_layers * (r_outer**5 - r_inner**5))
    moi_factor = inertia / (mass * r_outer[-1]**2)
    return mass, moi_factor

def mass_cont(rho, r):
    r = np.asarray(r)
    rho = np.asarray(rho)
    dr = np.diff(r, append=r[-1] + (r[-1] - r[-2]))
    mass_log = np.cumsum(4 * np.pi * rho * r**2 * dr)
    moi_log = np.cumsum((8 * np.pi / 3) * rho * r**4 * dr)
    moi_log = np.divide(moi_log, mass_log * r**2, out=np.zeros_like(moi_log), where=(mass_log * r**2) != 0)
    return mass_log, moi_log

def gravity(M, r):
    G = 6.674e-11
    return G * np.array(M) / (np.array(r)**2)

def pressure(t_layers, rho_layers, n, g_lst, r_lst):
    R = np.sum(t_layers)
    dr = R / n
    p_current = 0

    pressure_log = [p_current]
    r_log = [R]

    for i in range(n, 1, -1):  # n-1 steps -> n points: R, ..., dr
        r_curr = i * dr
        current_rho = rho(rho_layers, t_layers, r_curr)

        # r_curr follows the same uniform grid as r_lst, in reverse order.
        idx_g = i - 1
        g = g_lst[idx_g]

        r_next, p_next = Euler_p(p_current, r_curr, dr, current_rho, g, dp)

        r_log.append(r_next)
        pressure_log.append(p_next)
        p_current = p_next

    return r_log[::-1], pressure_log[::-1]

def press_cont(rho, r, g_lst):
    dr = r[1] - r[0]
    increments = np.asarray(rho) * np.asarray(g_lst) * dr
    return np.cumsum(increments[::-1])[::-1] - increments

def mass_ana(t_layers, rho_layers, n):
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    m_log = []
    r_log = []
    last_idx = 0
    m_ref = 0
    r_ref = 0
    for i, rs in enumerate(r):
        layer_idx = np.minimum(np.searchsorted(bounds, rs, side="right"), len(rho_layers) - 1)
        rho_curr = rho_layers[layer_idx]
        if layer_idx != last_idx:
            m_ref = m_log[-1]
            r_ref = r_log[-1]
            last_idx = layer_idx
        m_log.append(m_ref + 4 * np.pi / 3 * rho_curr * (rs ** 3 - r_ref ** 3))
        r_log.append(rs)
    return np.array(m_log)

def moi_ana(t_layers, rho_layers, n):
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    moi_log = []
    r_log = []
    last_idx = 0
    moi_ref = 0
    r_ref = 0
    for i, rs in enumerate(r):
        layer_idx = np.minimum(np.searchsorted(bounds, rs, side="right"), len(rho_layers) - 1)
        rho_curr = rho_layers[layer_idx]
        if layer_idx != last_idx:
            moi_ref = moi_log[-1]
            r_ref = r_log[-1]
            last_idx = layer_idx
        moi_log.append(moi_ref + 8 * np.pi / 15 * rho_curr * (rs ** 5 - r_ref ** 5))
        r_log.append(rs)
    return np.array(moi_log)

def pres_ana(t_layers, rho_layers, g, n):
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    p_log = []
    r_log = []
    last_idx = 0
    p_ref = 0
    r_ref = 0
    for i, rs in enumerate(r):
        layer_idx = np.minimum(np.searchsorted(bounds, rs, side="right"), len(rho_layers) - 1)
        rho_curr = rho_layers[layer_idx]
        if layer_idx != last_idx:
            p_ref = p_log[-1]
            r_ref = r_log[-1]
            last_idx = layer_idx
        p_log.append(p_ref + rho_curr * g[i] * (rs - r_ref))
        r_log.append(rs)
    return np.array(p_log)

def analytic(t_layers, rho_layers, n):
    r = np.linspace(0, np.sum(t_layers), n)
    m = mass_ana(t_layers, rho_layers, n)
    moi = moi_ana(t_layers, rho_layers, n) / m[-1] / r[-1]**2
    g = gravity(m, r)
    p = pres_ana(t_layers, rho_layers, g, n)
    return m, moi, p

def opt_obj(x_0_scaled, x_norm, n, R_ref, m_ref, moi_ref):
    x_0 = x_0_scaled * x_norm
    t_layers = x_0[:4]
    fractions = x_0[4:]
    rho_layers = char_comp(fractions, "rho")
    m_out, moi_out = bulk_mass_moi(t_layers, rho_layers)
    R_out = np.sum(t_layers)
    m_err = (m_out - m_ref) / m_ref
    moi_err = (moi_out - moi_ref) / moi_ref
    R_err = (R_out - R_ref) / R_ref
    return m_err**2 + (1e2 * moi_err)**2 + R_err**2

def print_plot(t_layers, rho_layers, n):
    r_M, M, moi = mass(t_layers, rho_layers, n)
    g = gravity(M, r_M)
    r_p, p = pressure(t_layers, rho_layers, n, g, r_M)

    m_ana, c_ana, p_ana = analytic(t_layers, rho_layers, n)

    for i in range(len(r_M)):
        r_M[i] = r_M[i] * 1e-3

    for i in range(len(r_p)):
        r_p[i] = r_p[i] * 1e-3
        p[i] = p[i] * 1e-9
        p_ana[i] = p_ana[i] * 1e-9

    print("--- Model Output Values ---")
    print(f"Total Mass: {M[-1]:.4e} kg")
    print(f"Total Mass Moment of Inertia: {moi[-1]:.4}")
    print(f"Total Radius: {r_M[-1]} km")
    print(f"Total Surface Gravity: {g[-1]:.4} m/s^2")
    print(f"Core pressure: {max(p):.4} GPa")

    print("--- Analytical Results ---")
    print(f"Total Mass: {m_ana[-1]:.4e} kg")
    print(f"Total Mass Moment of Inertia: {c_ana[-1]:.4}")
    print(f"Core pressure: {max(p_ana):.4} Pa")

    plt.plot(r_M, M, label="Numerical")
    plt.plot(r_M, m_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Mass [kg]')
    plt.legend()
    plt.show()

    plt.plot(r_M, moi, label="Numerical")
    plt.plot(r_M, c_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Moment of Inertia [-]')
    plt.show()

    plt.plot(r_M, g)
    plt.xlabel('Radius [km]')
    plt.ylabel(r'Surface Gravity [$\frac{m}{s^2}$]')
    plt.show()

    plt.plot(r_p, p, label="Numerical")
    plt.plot(r_p, p_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Pressure [GPa]')
    plt.show()

if __name__ == '__main__':
    t_layers = np.array([3228.0e3,
                         2091.0e3,
                         673.0e3,
                         60.0e3])
    rho_layers = np.array([10600,
                         4900,
                         3378,
                         2950])

    print_plot(t_layers, rho_layers, n)
