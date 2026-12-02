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
    r = np.asarray(r, dtype=float)
    M = np.asarray(M, dtype=float)
    return np.divide(G * M, r**2, out=np.zeros_like(r), where=r != 0)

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
    t_layers = np.asarray(t_layers, dtype=float)
    rho_layers = np.asarray(rho_layers, dtype=float)
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    r_inner = np.r_[0.0, bounds[:-1]]
    layer_mass = (4 * np.pi / 3) * rho_layers * (bounds**3 - r_inner**3)
    cumulative_inner_mass = np.r_[0.0, np.cumsum(layer_mass)[:-1]]
    layer_idx = np.minimum(np.searchsorted(bounds, r, side="right"), len(rho_layers) - 1)
    return cumulative_inner_mass[layer_idx] + (4 * np.pi / 3) * rho_layers[layer_idx] * (
        r**3 - r_inner[layer_idx]**3
    )

def moi_ana(t_layers, rho_layers, n):
    t_layers = np.asarray(t_layers, dtype=float)
    rho_layers = np.asarray(rho_layers, dtype=float)
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    r_inner = np.r_[0.0, bounds[:-1]]
    layer_inertia = (8 * np.pi / 15) * rho_layers * (bounds**5 - r_inner**5)
    cumulative_inner_inertia = np.r_[0.0, np.cumsum(layer_inertia)[:-1]]
    layer_idx = np.minimum(np.searchsorted(bounds, r, side="right"), len(rho_layers) - 1)
    return cumulative_inner_inertia[layer_idx] + (8 * np.pi / 15) * rho_layers[layer_idx] * (
        r**5 - r_inner[layer_idx]**5
    )

def pres_ana(t_layers, rho_layers, n):
    """Exact hydrostatic pressure for piecewise-constant spherical shells."""
    G = 6.674e-11
    t_layers = np.asarray(t_layers, dtype=float)
    rho_layers = np.asarray(rho_layers, dtype=float)
    r = np.linspace(0, np.sum(t_layers), n)
    bounds = np.cumsum(t_layers)
    r_inner = np.r_[0.0, bounds[:-1]]
    layer_mass = (4 * np.pi / 3) * rho_layers * (bounds**3 - r_inner**3)
    cumulative_inner_mass = np.r_[0.0, np.cumsum(layer_mass)[:-1]]

    # Pressure at each shell's outer boundary, accumulated inward from P(R)=0.
    pressure_outer = np.zeros_like(rho_layers, dtype=float)
    pressure_at_inner = 0.0
    for i in range(len(rho_layers) - 1, -1, -1):
        pressure_outer[i] = pressure_at_inner
        a = r_inner[i]
        b = bounds[i]
        c = cumulative_inner_mass[i] - (4 * np.pi / 3) * rho_layers[i] * a**3
        c_term = 0.0 if a == 0.0 else c * (1.0 / a - 1.0 / b)
        pressure_at_inner += G * rho_layers[i] * (
            c_term + (2 * np.pi / 3) * rho_layers[i] * (b**2 - a**2)
        )

    layer_idx = np.minimum(np.searchsorted(bounds, r, side="right"), len(rho_layers) - 1)
    a = r_inner[layer_idx]
    b = bounds[layer_idx]
    c = cumulative_inner_mass[layer_idx] - (4 * np.pi / 3) * rho_layers[layer_idx] * a**3
    inverse_r = np.divide(1.0, r, out=np.zeros_like(r), where=r != 0)
    c_term = c * (inverse_r - 1.0 / b)
    return pressure_outer[layer_idx] + G * rho_layers[layer_idx] * (
        c_term + (2 * np.pi / 3) * rho_layers[layer_idx] * (b**2 - r**2)
    )

def gravity_ana(t_layers, rho_layers, n):
    """Exact gravity profile from the enclosed mass of the layered sphere."""
    G = 6.674e-11
    r = np.linspace(0, np.sum(t_layers), n)
    m = mass_ana(t_layers, rho_layers, n)
    g = np.divide(G * m, r**2, out=np.zeros_like(r), where=r != 0)
    return r, g

def analytic(t_layers, rho_layers, n):
    r = np.linspace(0, np.sum(t_layers), n)
    m = mass_ana(t_layers, rho_layers, n)
    inertia = moi_ana(t_layers, rho_layers, n)
    moi_factor = np.divide(
        inertia, m * r**2, out=np.full_like(inertia, 2.0 / 5.0), where=(m * r**2) != 0
    )
    g = gravity_ana(t_layers, rho_layers, n)[1]
    p = pres_ana(t_layers, rho_layers, n)
    return r, m, moi_factor, g, p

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

    r_ana, m_ana, c_ana, g_ana, p_ana = analytic(t_layers, rho_layers, n)
    r_M = np.asarray(r_M) * 1e-3
    r_p = np.asarray(r_p) * 1e-3
    r_ana = r_ana * 1e-3
    p_gpa = np.asarray(p) * 1e-9
    p_ana_gpa = p_ana * 1e-9

    print("--- Model Output Values ---")
    print(f"Total Mass: {M[-1]:.4e} kg")
    print(f"Moment of inertia factor: {moi[-1]:.4}")
    print(f"Total Radius: {r_M[-1]} km")
    print(f"Total Surface Gravity: {g[-1]:.4} m/s^2")
    print(f"Core pressure: {np.max(p_gpa):.4} GPa")

    print("--- Analytical Results ---")
    print(f"Total Mass: {m_ana[-1]:.4e} kg")
    print(f"Moment of inertia factor: {c_ana[-1]:.4}")
    print(f"Total Radius: {r_ana[-1]} km")
    print(f"Total Surface Gravity: {g_ana[-1]:.4} m/s^2")
    print(f"Core pressure: {np.max(p_ana_gpa):.4} GPa")

    plt.plot(r_M, M, label="Numerical")
    plt.plot(r_ana, m_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Mass [kg]')
    plt.legend()
    plt.show()

    plt.plot(r_M, moi, label="Numerical")
    plt.plot(r_ana, c_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Moment of Inertia [-]')
    plt.legend()
    plt.show()

    plt.plot(r_M, g, label="Numerical")
    plt.plot(r_ana, g_ana, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel(r'Gravity [$\frac{m}{s^2}$]')
    plt.legend()
    plt.show()

    plt.plot(r_p, p_gpa, label="Numerical")
    plt.plot(r_ana, p_ana_gpa, label="Analytical")
    plt.xlabel('Radius [km]')
    plt.ylabel('Pressure [GPa]')
    plt.legend()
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
