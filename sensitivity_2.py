import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import model_2 as m2

T_0_l = 4610 # taken such that core temperature from Aitta is T_mean
T_0_h = 5710 # Shah 2022
T_0_m = (T_0_l + T_0_h) / 2
core_Ts = [T_0_l, T_0_m, T_0_h]
n = m1.n
r_lst = []
T_lst = []

for T_core in core_Ts:
    T_bounds = m2.T_bounds.copy()
    T_bounds[0] = T_core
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
    T, r = m2.construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho_layers,
                                      t_layers, n)
    r_lst.append(r * 1e-3)
    T_lst.append(T)
plt.plot(r_lst[0], T_lst[0], label="Low")
plt.plot(r_lst[1], T_lst[1], label="Mean")
plt.plot(r_lst[2], T_lst[2], label="High")
plt.xlabel("Radius [km]")
plt.ylabel("Core Temperature [K]")
plt.legend()
plt.show()