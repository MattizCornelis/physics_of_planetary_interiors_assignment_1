import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import scipy as sp

t_layers = np.array([3228.0e3,
                         2091.0e3,
                         673.0e3,
                         60.0e3])

rho_layers = np.array([10600,
                         4900,
                         3378,
                         2950])



n = m1.n

m_obs_min = 4.8669e24
m_obs_max = 4.8680e24
m_obs_mean = (m_obs_min + m_obs_max) / 2.0
moi_obs_min = 0.329
moi_obs_max = 0.341
moi_obs_mean = (moi_obs_min + moi_obs_max) / 2.0

m_obs = [m_obs_min, m_obs_mean, m_obs_max]
moi_obs = [moi_obs_min, moi_obs_mean, moi_obs_max]

def make_obj(m_t, moi_t):
    def obj(x):
        t = t_layers.copy()
        t[0] = x[0] * 1e6
        _, m, moi = m1.mass(t, rho_layers, n)
        return ((m[-1] - m_t) / m_t)**2 + ((moi[-1] - moi_t) / moi_t)**2
    return obj

for m_t, moi_t in zip(m_obs, moi_obs):
    sol = sp.optimize.minimize(lambda x: 1e6 * make_obj(m_t, moi_t)(x), x0=[t_layers[0] / 1e6],
                   method="L-BFGS-B", options={"ftol": 1e-15, "gtol": 1e-12})
    ts = t_layers.copy()
    ts[0] = sol.x[0] * 1e6
    _, m, moi = m1.mass(ts, rho_layers, n)
    print(f"core radius = {sol.x[0]*1e3:.1f} km, cost = {sol.fun:.3e}, mass error = {(m[-1] - m_t) / m_t:.3e}, moi error = {(moi[-1] - moi_t) / moi_t:.3e}")
