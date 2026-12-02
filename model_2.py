import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize as opt
import model_1 as m1

T_surf = 740.0


def Tz(z1, z2, T1, T2, z):
    a = (T2 - T1) / (z2 - z1)
    b = T1 - a * z1
    return a * z + b


def kappa(k, rho, Cp):
    return k / (rho * Cp)


def Ra(rho, alpha, g, DT, D, kappa_val, eta):
    return (rho * alpha * g * DT * D ** 3) / (kappa_val * eta)


def cond_conv(Ras):
    types = []
    Racrit = 450.0
    for r_val in Ras:
        if r_val < Racrit:
            types.append("conductive")
        elif r_val < 1e7:
            types.append("convective")
        else:
            types.append("unstable")
    return types


def du(D, Ra_val):
    Racrit = 450.0
    return D * (Racrit / Ra_val) ** (1.0 / 3.0)


def dT_conv(alpha, g, T, Cp):
    return (alpha * g * T) / Cp


def compute_T_profile_step(q, T_core, t_layers_surf, rho_layers_surf, z_grid, g_grid,
                           etas, alphas, ks, Cps):
    """
    Computes piecewise temperature derivatives and layer thicknesses for a given
    surface heat flux q and gravity profile g(z). Tracks the actual top-of-layer
    temperature sequentially so convective adiabats use realistic interior temperatures.
    """
    z_bounds = np.concatenate(([0.0], np.cumsum(t_layers_surf)))

    g_layers = np.array([
        np.mean(g_grid[(z_bounds[i] <= z_grid) & (z_grid <= z_bounds[i + 1])])
        for i in range(len(t_layers_surf))
    ])

    # Initial linear estimate only used to get initial DT for Rayleigh number
    Ts_init = Tz(z_bounds[0], z_bounds[-1], T_surf, T_core, z_bounds)
    DTs_init = Ts_init[1:] - Ts_init[:-1]

    Ras = Ra(rho_layers_surf, alphas, g_layers, DTs_init, t_layers_surf,
             kappa(ks, rho_layers_surf, Cps), etas)
    types = cond_conv(Ras)

    derivatives = []
    thicknesses = []
    T_curr = T_surf

    for i, layer_type in enumerate(types):
        if layer_type == "conductive":
            dT_dz = q / ks[i]
            derivatives.append(dT_dz)
            thicknesses.append(t_layers_surf[i])
            T_curr += dT_dz * t_layers_surf[i]
        elif layer_type in ("convective", "unstable"):
            du_curr = du(t_layers_surf[i], Ras[i])
            # Top conductive boundary layer
            dT_dz_cond = q / ks[i]
            derivatives.append(dT_dz_cond)
            thicknesses.append(du_curr)
            T_top_conv = T_curr + dT_dz_cond * du_curr

            # Convective interior using midpoint temperature estimate of the convecting region
            d_conv = t_layers_surf[i] - 2.0 * du_curr
            # Two-step predictor-corrector for midpoint adiabatic temperature
            dT_dz_ad0 = dT_conv(alphas[i], g_layers[i], T_top_conv, Cps[i])
            T_mid_conv = T_top_conv + 0.5 * dT_dz_ad0 * d_conv
            dT_dz_ad = dT_conv(alphas[i], g_layers[i], T_mid_conv, Cps[i])

            derivatives.append(dT_dz_ad)
            thicknesses.append(d_conv)

            # Bottom conductive boundary layer
            derivatives.append(dT_dz_cond)
            thicknesses.append(du_curr)

            T_curr = T_top_conv + dT_dz_ad * d_conv + dT_dz_cond * du_curr

    return np.array(derivatives, dtype=float), np.array(thicknesses, dtype=float)


def solve_temperature_on_grid(T_core, t_layers_surf, rho_layers_surf, r_grid, g_r,
                              etas, alphas, ks, Cps, q_guess=0.05):
    """Finds surface heat flux q matching T_core and interpolates T onto r_grid."""
    R = r_grid[-1]
    z_grid = (R - r_grid)[::-1]
    g_z = g_r[::-1]

    def delta_q(q_arr):
        q = float(q_arr[0])
        derivs, thicks = compute_T_profile_step(
            q, T_core, t_layers_surf, rho_layers_surf, z_grid, g_z, etas, alphas, ks, Cps
        )
        return [T_surf + np.sum(derivs * thicks) - T_core]

    sol = opt.fsolve(delta_q, [q_guess])
    q_sol = float(sol[0])

    derivs, thicks = compute_T_profile_step(
        q_sol, T_core, t_layers_surf, rho_layers_surf, z_grid, g_z, etas, alphas, ks, Cps
    )
    z_nodes = np.concatenate(([0.0], np.cumsum(thicks)))
    T_nodes = np.concatenate(([T_surf], T_surf + np.cumsum(derivs * thicks)))

    T_z = np.interp(z_grid, z_nodes, T_nodes)
    T_r = T_z[::-1]
    return T_r, q_sol


def eos_density(rho_0, alpha_T, K, dT, dp):
    """Linear equation of state: rho = rho_0 * (1 - alpha_T * dT + dP / K)."""
    return rho_0 * (1.0 - alpha_T * dT + dp / K)


def coupled_interior_model(T_core, T_means, p_means, n=10000, tol=1e-3, max_iter=50, relax=0.5):
    """
    Iteratively solves the coupled mass-gravity-pressure-temperature-density system.
    Uses a shared per-layer reference state (T_means, p_means) and guards against divergence.
    """
    # Layer definitions ordered center -> surface (Core, Lower Mantle, Upper Mantle, Crust)
    t_layers = np.array([3228.0e3, 2091.0e3, 673.0e3, 60.0e3])
    rho0_layers = np.array([10600.0, 4900.0, 3378.0, 2950.0])
    alpha_layers = np.array([1.0e-5, 3.0e-5, 3.0e-5, 2.5e-5])
    K_layers = np.array([350e9, 200e9, 160e9, 150e9])
    eta_layers = np.array([1e-2, 3e22, 1e21, 1e23])
    k_layers = np.array([80.0, 9.5, 4.2, 3.0])
    Cp_layers = np.array([800.0, 1200.0, 1200.0, 1200.0])

    # Surface -> center ordering for thermal boundary layer analysis
    t_layers_surf = t_layers[::-1]
    etas_surf = eta_layers[::-1]
    alphas_surf = alpha_layers[::-1]
    ks_surf = k_layers[::-1]
    Cps_surf = Cp_layers[::-1]

    # Uniform radial grid from center (0) to surface (R)
    R = np.sum(t_layers)
    r_grid = np.linspace(0.0, R, n)
    bounds = np.cumsum(t_layers)
    layer_idx = np.minimum(np.searchsorted(bounds, r_grid, side="right"), len(t_layers) - 1)

    # Map layer properties and shared reference state onto the radial grid
    rho_0 = rho0_layers[layer_idx]
    alpha_r = alpha_layers[layer_idx]
    K_r = K_layers[layer_idx]
    T_ref = T_means[layer_idx]
    p_ref = p_means[layer_idx]

    # 1. Start with constant-density model and compute initial valid profiles
    rho_curr = rho_0.copy()
    q_curr = 0.05

    M_r, moi_r = m1.mass_cont(rho_curr, r_grid)
    g_r = m1.gravity(M_r, r_grid)
    p_r = m1.press_cont(rho_curr, r_grid, g_r)
    rho_layers_surf = np.array([
        np.mean(rho_curr[layer_idx == idx]) for idx in range(len(t_layers))
    ])[::-1]
    T_r, q_curr = solve_temperature_on_grid(
        T_core, t_layers_surf, rho_layers_surf, r_grid, g_r,
        etas_surf, alphas_surf, ks_surf, Cps_surf, q_guess=q_curr
    )

    last_valid = {
        "r": r_grid,
        "z": R - r_grid,
        "rho": rho_curr.copy(),
        "M": M_r.copy(),
        "moi": moi_r[-1],
        "g": g_r.copy(),
        "p": p_r.copy(),
        "T": T_r.copy(),
        "q": q_curr,
    }

    prev_diff = np.inf

    for iteration in range(1, max_iter + 1):
        # Compute candidate density update relative to fixed shared reference state
        dT = T_r - T_ref
        dp = p_r - p_ref
        rho_target = eos_density(rho_0, alpha_r, K_r, dT, dp)
        rho_next = (1.0 - relax) * rho_curr + relax * rho_target

        # Guard against NaNs/Infs or unphysical density values
        if not np.all(np.isfinite(rho_next)) or np.any(rho_next <= 0.0) or np.any(rho_next > 1e5):
            print(f"T_core={T_core:.0f} K: density overflow/unphysical at iter {iteration}; "
                  f"stopping and using last valid profile.")
            return last_valid

        max_diff = np.max(np.abs(rho_next - rho_curr))

        # Guard against divergence (growing residual)
        if iteration > 1 and max_diff > prev_diff:
            print(f"T_core={T_core:.0f} K: density began diverging at iter {iteration} "
                  f"(diff {prev_diff:.3e} -> {max_diff:.3e}); using last valid profile.")
            return last_valid

        # Advance state and integrate upward/downward/temperature
        rho_curr = rho_next
        prev_diff = max_diff

        M_r, moi_r = m1.mass_cont(rho_curr, r_grid)
        g_r = m1.gravity(M_r, r_grid)
        p_r = m1.press_cont(rho_curr, r_grid, g_r)

        rho_layers_surf = np.array([
            np.mean(rho_curr[layer_idx == idx]) for idx in range(len(t_layers))
        ])[::-1]

        T_r, q_curr = solve_temperature_on_grid(
            T_core, t_layers_surf, rho_layers_surf, r_grid, g_r,
            etas_surf, alphas_surf, ks_surf, Cps_surf, q_guess=q_curr
        )

        if not (np.all(np.isfinite(p_r)) and np.all(np.isfinite(T_r)) and np.all(np.isfinite(g_r))):
            print(f"T_core={T_core:.0f} K: numerical overflow in P/T/g at iter {iteration}; "
                  f"using last valid profile.")
            return last_valid

        last_valid = {
            "r": r_grid,
            "z": R - r_grid,
            "rho": rho_curr.copy(),
            "M": M_r.copy(),
            "moi": moi_r[-1],
            "g": g_r.copy(),
            "p": p_r.copy(),
            "T": T_r.copy(),
            "q": q_curr,
        }

        if max_diff < tol:
            print(f"T_core={T_core:.0f} K converged in {iteration} iterations (q={q_curr:.4f} W/m^2)")
            return last_valid

    print(f"Warning: T_core={T_core:.0f} K reached max_iter ({max_iter}) with max_diff={prev_diff:.3e} kg/m^3")
    return last_valid


def simple_T(T_core, n=None):
    """Computes average temperature and pressure per layer (center -> surface) from the constant-density baseline."""
    if n is None:
        n = m1.n

    t_layers = np.array([3228.0e3, 2091.0e3, 673.0e3, 60.0e3])
    rho0_layers = np.array([10600.0, 4900.0, 3378.0, 2950.0])
    alpha_layers = np.array([1.0e-5, 3.0e-5, 3.0e-5, 2.5e-5])
    eta_layers = np.array([1e-2, 3e22, 1e21, 1e23])
    k_layers = np.array([80.0, 9.5, 4.2, 3.0])
    Cp_layers = np.array([800.0, 1200.0, 1200.0, 1200.0])

    t_layers_surf = t_layers[::-1]
    etas_surf = eta_layers[::-1]
    alphas_surf = alpha_layers[::-1]
    ks_surf = k_layers[::-1]
    Cps_surf = Cp_layers[::-1]

    R = np.sum(t_layers)
    r_grid = np.linspace(0.0, R, n)
    bounds = np.cumsum(t_layers)
    layer_idx = np.minimum(np.searchsorted(bounds, r_grid, side="right"), len(t_layers) - 1)

    rho_curr = rho0_layers[layer_idx].copy()
    M_r, _ = m1.mass_cont(rho_curr, r_grid)
    g_r = m1.gravity(M_r, r_grid)
    p_r = m1.press_cont(rho_curr, r_grid, g_r)

    rho_layers_surf = np.array([
        np.mean(rho_curr[layer_idx == idx]) for idx in range(len(t_layers))
    ])[::-1]

    T_r, _ = solve_temperature_on_grid(
        T_core, t_layers_surf, rho_layers_surf, r_grid, g_r,
        etas_surf, alphas_surf, ks_surf, Cps_surf, q_guess=0.05
    )

    T_avg_layers = np.array([np.mean(T_r[layer_idx == idx]) for idx in range(len(t_layers))])
    p_avg_layers = np.array([np.mean(p_r[layer_idx == idx]) for idx in range(len(t_layers))])

    return T_avg_layers, p_avg_layers


if __name__ == "__main__":
    T_min = 4940.0 - 70.0
    T_max = 6100.0
    T_mean = 0.5 * (T_min + T_max)

    # Compute fixed reference T and p ONCE from the mean model
    T_means, p_means = simple_T(T_mean, n=m1.n)

    models = [
        ("min", T_min),
        ("mean", T_mean),
        ("max", T_max),
    ]

    results = {}
    for label, Tc in models:
        res = coupled_interior_model(Tc, T_means, p_means, n=m1.n)
        results[label] = res
        print(f"[{label}] Mass: {res['M'][-1]:.4e} kg | MOI: {res['moi']:.4f} | "
              f"P_center: {res['p'][0]*1e-9:.1f} GPa")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharex=True)

    for label, Tc in models:
        res = results[label]
        z_km = res["z"] * 1e-3

        axes[0].plot(z_km, res["T"], label=f"{label} ({Tc:.0f} K)")
        axes[1].plot(z_km, res["p"] * 1e-9, label=label)
        axes[2].plot(z_km, res["rho"], label=label)

    for ax in axes:
        ax.set_xlabel("Depth [km]")

    axes[0].set_ylabel("Temperature [K]")
    axes[0].legend()
    axes[1].set_ylabel("Pressure [GPa]")
    axes[2].set_ylabel(r"Density [$\mathrm{kg/m^3}$]")

    plt.tight_layout()
    plt.show()