"""
Select the least known parameter from literature (layer thickness or composition)
and study the sensitivity of that parameter with respect to Mass and Moment of Inertia
"""

import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1

change = 50 #[%]
n = m1.n

labels = ["low_moi", "mean_moi", "high_moi"]

moi_lst = []
m_lst = []
t_lst = []
items = []
count = 0

for label in labels:
    fractions = np.load(f"fractions_{label}.npy")
    rho_layers = m1.char_comp(fractions, "rho")
    t_layers = np.load(f"t_layers_{label}.npy")

    for t in np.linspace(t_layers[-1] * (1 - change*1e-2), t_layers[-1] * (1 + change*1e-2), 10):
        t_layers_change = np.copy(t_layers)
        t_layers_change[-1] = t
        _, m, moi = m1.mass(t_layers_change, rho_layers, n)
        moi_lst.append(moi[-1])
        m_lst.append(m[-1])
        t_lst.append(t * 1e-3)
        count += 1
    items.append(count)

plt.plot(t_lst[:items[0]], m_lst[:items[0]], label="Low")
plt.plot(t_lst[items[0]: items[1]], m_lst[items[0]: items[1]], label="Mean")
plt.plot(t_lst[items[1]: items[2]], m_lst[items[1]: items[2]], label="High")
plt.xlabel("Crust thickness [km]")
plt.ylabel("Mass [kg]")
plt.legend()
plt.show()
plt.plot(t_lst[:items[0]], moi_lst[:items[0]], label="Low")
plt.plot(t_lst[items[0]: items[1]], moi_lst[items[0]: items[1]], label="Mean")
plt.plot(t_lst[items[1]: items[2]], moi_lst[items[1]: items[2]], label="High")
plt.xlabel("Crust thickness [km]")
plt.ylabel("Mass [kg]")
plt.legend()
plt.show()