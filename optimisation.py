import numpy as np
import matplotlib.pyplot as plt
import model_1 as m1
import model_2 as m2
import composition as comp
import scipy as sp

def opt_1(m_ref, moi_ref, R_ref, t_layers, fractions, n, maxiter=200):

    x_0 = np.concatenate([t_layers, fractions])
    x_norms = 10**(np.floor(np.log10(x_0)))
    x_0_scaled = x_0 / x_norms
    x_l = x_0_scaled * 0.9
    x_u = x_0_scaled * 1.1
    A = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]])
    A_scaled = A * x_norms[np.newaxis, :]
    radius_row = np.r_[x_norms[:4] / R_ref, np.zeros(12)]
    A_scaled = np.vstack([A_scaled, radius_row])
    linear_constraint = sp.optimize.LinearConstraint(A_scaled, np.ones(5), np.ones(5))
    x_bounds = sp.optimize.Bounds(x_l, x_u)
    def obj(x_0_scaled):
        return m1.opt_obj(x_0_scaled, x_norms, n, R_ref, m_ref, moi_ref)
    sol = sp.optimize.minimize(
        obj, x_0_scaled, method="SLSQP", bounds=x_bounds,
        constraints=[linear_constraint], options={"maxiter": maxiter, "ftol": 1e-8},
    )
    if not sol.success:
        print(f"Model 1 optimizer warning: {sol.message}")

    return sol.x * x_norms

def opt_2(t_layers, fractions, m_ref, R_ref, moi_ref, n, T_bounds=None, n_opt=1000, maxiter=200):
    """Fit Model 2 cheaply, then let the caller evaluate at production resolution."""
    if T_bounds is None:
        T_bounds = m2.T_bounds
    x_0 = np.concatenate([t_layers, fractions])
    x_norms = 10 ** (np.floor(np.log10(x_0)))
    x_0_scaled = x_0 / x_norms
    x_l = x_0_scaled * 0.9
    x_u = x_0_scaled * 1.1
    A = np.array([[0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1]])
    A_scaled = A * x_norms[np.newaxis, :]
    radius_row = np.r_[x_norms[:4] / R_ref, np.zeros(12)]
    A_scaled = np.vstack([A_scaled, radius_row])
    linear_constraint = sp.optimize.LinearConstraint(A_scaled, np.ones(5), np.ones(5))
    x_bounds = sp.optimize.Bounds(x_l, x_u)
    n_fit = min(n, n_opt)

    def obj(x_0_scaled):
        return m2.opt_obj(x_0_scaled, x_norms, n_fit, R_ref, m_ref, moi_ref, T_bounds)

    sol = sp.optimize.minimize(
        obj, x_0_scaled, method="SLSQP", bounds=x_bounds,
        constraints=[linear_constraint], options={"maxiter": maxiter, "ftol": 1e-8},
    )
    if not sol.success:
        print(f"Model 2 optimizer warning: {sol.message}")

    return sol.x * x_norms

if __name__ == "__main__":
    # Reference values
    m_ref = 4.8685e24  # [kg]
    moi_ref_l = 0.313
    moi_ref_h = 0.361
    moi_ref_m = (moi_ref_l + moi_ref_h) / 2
    R_ref = 6052e3  # [m]
    T_0_l = 4610
    T_0_h = 5710
    T_0_m = (T_0_l + T_0_h) / 2

    t_init = np.array([3228.0e3,  # From Aitta
                         2091.0e3,  # From Aitta (5319 - 3228)
                         703.0e3,  # From Aitta (6052 - rest)
                         30.0e3])  # Aitta       # [m]
    fractions_init = np.ones(12)
    fractions_init[0:5] *= 0.2
    fractions_init[5:7] *= 0.5
    fractions_init[7:9] *= 0.5
    fractions_init[9:] /= 3
    t_base = t_init.copy()
    fractions_base = fractions_init.copy()

    T_bounds_base = m2.T_bounds.copy()
    n = m1.n
    core_temperatures = np.array([T_0_l, T_0_m, T_0_h])

    mois_ref = np.array([moi_ref_l, moi_ref_m, moi_ref_h])
    model1_labels = ["low_moi", "mean_moi", "high_moi"]
    model1_solutions = {}

    for moi_target, label in zip(mois_ref, model1_labels):
        x_opt_1 = opt_1(m_ref, moi_target, R_ref, t_base, fractions_base, n)
        t_opt_1 = x_opt_1[:4]
        fractions_opt_1 = x_opt_1[4:]
        rho_opt_1 = m1.char_comp(fractions_opt_1, "rho")
        r_m_1, m_1, moi_1 = m1.mass(t_opt_1, rho_opt_1, n)
        model1_solutions[label] = x_opt_1

        print(f"=== Model 1: {label} (target MoI = {moi_target:.3f}) ===")
        print(f"t_layers [km]: {np.round(t_opt_1 * 1e-3, 2)} (R_out = {r_m_1[-1] / 1e3:.2f} km)")
        print(f"rho_layers [kg/m3]: {np.round(rho_opt_1, 1)}")
        print(
            f"Relative errors -> M: {(m_1[-1]-m_ref)/m_ref:.2e}, "
            f"MoI: {(moi_1[-1]-moi_target)/moi_target:.2e}, "
            f"R: {(r_m_1[-1]-R_ref)/R_ref:.2e}\n"
        )
        np.save(f"t_layers_{label}_1", t_opt_1)
        np.save(f"rho_layers_{label}_1", rho_opt_1)

    model2_baseline = model1_solutions["mean_moi"]
    t_model2_base = model2_baseline[:4]
    fractions_model2_base = model2_baseline[4:]
    thermal_labels = ["low_Tcore", "mean_Tcore", "high_Tcore"]

    for core_temperature, label in zip(core_temperatures, thermal_labels):
        T_bounds = T_bounds_base.copy()
        T_bounds[0] = core_temperature
        x_opt_2 = opt_2(
            t_model2_base, fractions_model2_base, m_ref, R_ref, moi_ref_m, n, T_bounds,
        )
        t_opt_2 = x_opt_2[:4]
        fractions_opt_2 = x_opt_2[4:]
        rho_opt_2_layers = m1.char_comp(fractions_opt_2, "rho")
        alpha_layers = m1.char_comp(fractions_opt_2, "alpha")
        k_layers = m1.char_comp(fractions_opt_2, "k")
        Cp_layers = m1.char_comp(fractions_opt_2, "Cp")
        eta_layers = m1.char_comp(fractions_opt_2, "eta")
        T_opt_2, r_opt_2 = m2.construct_T(T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers, rho_opt_2_layers, t_opt_2, n)
        r_m_2, m_2, _ = m1.mass(t_opt_2, rho_opt_2_layers, n)
        g = m1.gravity(m_2, r_m_2)
        _, p_opt_2 = m1.pressure(t_opt_2, rho_opt_2_layers, n, g, r_m_2)
        rho_0_layers = m1.char_comp(fractions_opt_2, "rho_0")
        T_0_layers = m1.char_comp(fractions_opt_2, "T_0")
        p_0_layers = m1.char_comp(fractions_opt_2, "p_0")
        K_layers = m1.char_comp(fractions_opt_2, "K")
        rho_opt_20 = m2.eos(rho_0_layers, T_0_layers, p_0_layers, alpha_layers, K_layers, T_opt_2, p_opt_2, r_opt_2, t_opt_2)
        rho_opt_2, density_info = m2.iterate(
            T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers,
            rho_opt_20, r_opt_2, t_opt_2, rho_0_layers, T_0_layers,
            p_0_layers, K_layers, verbose=True, return_info=True,
        )
        if not density_info["converged"]:
            print("Model 2 profile is not converged; do not treat its fit errors as valid.")
        T_opt_2, r_opt_2 = m2.T_cont(
            T_bounds, alpha_layers, k_layers, Cp_layers, eta_layers,
            rho_opt_2, r_opt_2, t_opt_2,
        )
        m_2, moi_2 = m1.mass_cont(rho_opt_2, r_opt_2)
        g_opt_2 = m1.gravity(m_2, r_opt_2)
        p_opt_2_profile = m1.press_cont(rho_opt_2, r_opt_2, g_opt_2)
        layer_index = np.searchsorted(np.cumsum(t_opt_2), r_opt_2, side="left")
        R_out, m_out, moi_out = r_opt_2[-1], m_2[-1], moi_2[-1]
        print(f"=== Model 2: {label} (T_core = {core_temperature:.0f} K, target MoI = {moi_ref_m:.3f}) ===")
        print(f"t_layers [km]: {np.round(t_opt_2 * 1e-3, 2)} (R_out = {np.sum(t_opt_2) / 1e3:.2f} km)")
        print(f"rho_layers (model 2) [kg/m3]: {np.round(rho_opt_2, 1)}")
        print(
            f"Rel errors (model 2) -> M: {(m_2[-1] - m_ref) / m_ref:.2e}, "
            f"MoI: {(moi_2[-1] - moi_ref_m) / moi_ref_m:.2e}, "
            f"R: {(r_opt_2[-1] - R_ref) / R_ref:.2e}\n"
        )
        np.save(f"t_layers_{label}_2", t_opt_2)
        np.save(f"rho_layers_{label}_2", rho_opt_2)
        np.savez(
            f"profile_{label}_2.npz",
            radius_m=r_opt_2, pressure_Pa=p_opt_2_profile, gravity_m_s2=g_opt_2,
            density_kg_m3=rho_opt_2, temperature_K=T_opt_2,
            layer_thickness_m=t_opt_2, layer_index=layer_index,
            mineral_fractions=fractions_opt_2,
            mineral_names=np.array(list(comp.minerals.keys())),
        )
