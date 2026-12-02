import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import model_2 as m2
import scipy as sp


T_min = 4940.0 - 70.0
T_max = 6100.0
T_mean = 0.5 * (T_min + T_max)

Ts = np.array([T_min, T_mean, T_max])

m_obs_min = 4.8669e24
m_obs_max = 4.8680e24
m_obs = (m_obs_min + m_obs_max) / 2.0
moi_obs_min = 0.329
moi_obs_max = 0.341
moi_obs = (moi_obs_min + moi_obs_max) / 2.0

t_layers = np.array([3228.0e3, 2091.0e3, 673.0e3, 60.0e3])
rho_layers = np.array([10600.0, 4900.0, 3378.0, 2950.0])


def make_obj(Tc):
    def obj(x):
        T_means, p_means = m2.simple_T(T_mean, n=m1.n)

        t = t_layers.copy()
        t[0] = x[0] * 1e6

        res = m2.coupled_interior_model(Tc, T_means, p_means, t, n=m1.n)

        m, moi = m1.mass_cont(res["rho"], res["r"])

        return ((m[-1] - m_obs) / m_obs) ** 2 + ((moi[-1] - moi_obs) / moi_obs) ** 2
    return obj

for T_c in Ts:
    sol = sp.optimize.minimize(lambda x: 1e6 * make_obj(T_c)(x), x0=[t_layers[0] / 1e6],
                   method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
    ts = t_layers.copy()
    ts[0] = sol.x[0] * 1e6
    _, m, moi = m1.mass(ts, rho_layers, m1.n)
    print("---RESULTS---")
    print(f"core radius = {sol.x[0]*1e3:.1f} km, cost = {sol.fun:.3e}, mass error = {(m[-1] - m_obs) / m_obs:.3e}, moi error = {(moi[-1] - moi_obs) / moi_obs:.3e}")
