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
moi_obs_min = 0.327
moi_obs_max = 0.342
moi_obs_mean = (m_obs_min + m_obs_max) / 2.0

m_obs = [m_obs_min, m_obs_mean, m_obs_max]
moi_obs = [moi_obs_min, moi_obs_mean, moi_obs_max]

rcs = []
rc_log = []

for i in range(len(moi_obs)):
    def obj(rc):
        t_layers[0] = rc
        r_m, m, moi = m1.mass(t_layers, rho_layers, n)
        m_err = (m[-1] - m_obs[i]) / m_obs[i]
        moi_err = (moi[-1] - moi_obs[i]) / moi_obs[i]
        cost = m_err ** 2 + moi_err ** 2
        return cost
    sol = sp.optimize.minimize(obj, t_layers[0], method="SLSQP")
    print(sol.x)