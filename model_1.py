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

n = 10000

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
    idx = np.where(r < r_layers)[0][0]
    return rho_layers[idx]

def mass(t_layers, rho_layers, n):
    R = np.sum(t_layers)
    dr = R / n

    M_curr = 0
    moi_curr = 0

    mass_log = []
    moi_log = []
    r_log = []
    for i in range(n):
        r_curr = i * dr
        current_rho = rho(rho_layers, t_layers, r_curr)

        r_next, M_next = Euler_M(M_curr, r_curr, dr, current_rho, dM)
        _, moi_next = Euler_moi(moi_curr, r_curr, dr, current_rho, dmoi)

        r_log.append(r_next)
        mass_log.append(M_next)
        moi_log.append(moi_next)

        M_curr = M_next
        moi_curr = moi_next

    for i in range(len(moi_log)):
        if r_log[i] != 0.0 and mass_log[i] != 0.0:
            moi_log[i] /= mass_log[i] * r_log[i]**2

    return r_log, mass_log, moi_log

def mass_cont(rho, r):
    M_curr = 0
    moi_curr = 0

    mass_log = []
    moi_log = []

    for rs in r:
        idx = np.where(r == rs)[0][0]
        if rs != r[-1]:
            dr = r[idx + 1] - r[idx]
        else:
            dr = r[idx] - r[idx - 1]
        r_next, M_next = Euler_M(M_curr, rs, dr, rho[idx], dM)
        _, moi_next = Euler_moi(moi_curr, rs, dr, rho[idx], dmoi)

        mass_log.append(M_next)
        moi_log.append(moi_next)

        M_curr = M_next
        moi_curr = moi_next

    for i in range(len(moi_log)):
        if r[i] != 0.0 and mass_log[i] != 0.0:
            moi_log[i] /= mass_log[i] * r[i] ** 2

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

        idx_g = np.argmin(np.abs(np.array(r_lst) - r_curr))
        g = g_lst[idx_g]

        r_next, p_next = Euler_p(p_current, r_curr, dr, current_rho, g, dp)

        r_log.append(r_next)
        pressure_log.append(p_next)
        p_current = p_next

    return r_log[::-1], pressure_log[::-1]

def press_cont(rho, r, g_lst):
    dr = r[1] - r[0]
    p_current = 0

    pressure_log = [p_current]

    for rs in r[-1:0:-1]:
        idx = np.where(rs == r)[0][0]
        current_rho = rho[idx]

        g = g_lst[idx]

        _, p_next = Euler_p(p_current, rs, dr, current_rho, g, dp)

        pressure_log.append(p_next)
        p_current = p_next

    return np.array(pressure_log[::-1])


def opt_obj(x_0_scaled, x_norm, n, R_ref, m_ref, moi_ref):
    x_0 = x_0_scaled * x_norm
    t_layers = x_0[:4]
    fractions = x_0[4:]
    rho_layers = char_comp(fractions, "rho")
    r_M, m, moi = mass(t_layers, rho_layers, n)
    R_out, m_out, moi_out = r_M[-1], m[-1], moi[-1]
    m_err = (m_out - m_ref) / m_ref
    moi_err = (moi_out - moi_ref) / moi_ref
    R_err = (R_out - R_ref) / R_ref
    return m_err**2 + moi_err**2 + R_err**2

def print_plot(t_layers, rho_layers, n):
    r_M, M, moi = mass(t_layers, rho_layers, n)
    g = gravity(M, r_M)
    r_p, p = pressure(t_layers, rho_layers, n, g, r_M)

    for i in range(len(r_M)):
        r_M[i] = r_M[i] * 1e-3

    for i in range(len(r_p)):
        r_p[i] = r_p[i] * 1e-3
        p[i] = p[i] * 1e-9

    print(len(r_M), len(r_p), len(M), len(p))
    print(r_M[0], r_M[-1], r_p[0], r_p[-1])
    print("--- Model Output Values ---")
    print(f"Total Mass: {M[-1]:.4e} kg")
    print(f"Total Mass Moment of Inertia: {moi[-1]:.4}")
    print(f"Total Radius: {r_M[-1]} km")
    print(f"Total Surface Gravity: {g[-1]:.4} m/s^2")
    print(f"Core pressure: {max(p):.4} Pa")

    plt.plot(r_M, M)
    plt.xlabel('Radius [km]')
    plt.ylabel('Mass [kg]')
    plt.show()

    plt.plot(r_M, moi)
    plt.xlabel('Radius [km]')
    plt.ylabel('Moment of Inertia [-]')
    plt.show()

    plt.plot(r_M, g)
    plt.xlabel('Radius [km]')
    plt.ylabel(r'Surface Gravity [$\frac{m}{s^2}$]')
    plt.show()

    plt.plot(r_p, p)
    plt.xlabel('Radius [km]')
    plt.ylabel('Pressure [GPa]')
    plt.show()

if __name__ == '__main__':
    t_layers = np.array([3228.0e3,  # From Aitta
                         2091.0e3,  # From Aitta (5319 - 3228)
                         703.0e3,  # From Aitta (6052 - rest)
                         30.0e3])  # Aitta
    fractions = np.ones(12)
    rho_layers = char_comp(fractions, "rho") # [kg/m^3]

    print_plot(t_layers, rho_layers, n)