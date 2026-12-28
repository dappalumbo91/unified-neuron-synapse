"""Independent high-accuracy SciPy reference solver (DOP853 non-stiff; Radau/BDF stiff)."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from ..config import NeuronConfig


def _nmda_block_np(v: np.ndarray, mg_mM: float) -> np.ndarray:
    if mg_mM == 0.0:
        return np.ones_like(v)
    return 1.0 / (1.0 + (mg_mM / 3.57) * np.exp(np.clip(-0.062 * v, -40.0, 40.0)))


def solve_neuron_reference(
    cfg: NeuronConfig,
    t_span_ms: Tuple[float, float],
    t_eval_ms: np.ndarray,
    i_ext_fn: Callable[[float], np.ndarray],
    g_ampa_fn: Optional[Callable[[float], np.ndarray]] = None,
    g_nmda_fn: Optional[Callable[[float], np.ndarray]] = None,
    g_gaba_fn: Optional[Callable[[float], np.ndarray]] = None,
    adex_enabled: bool = False,
    method: str = "DOP853",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    v_init_mV: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the continuous subthreshold/passive/AdEx neuron ODE with SciPy solve_ivp.

    Returns (V_traj [T, N_comp], w_traj [T]).
    """
    N = cfg.num_compartments
    if cfg.point_neuron:
        C = np.array([cfg.c_soma_pF], dtype=np.float64)
        g_L = np.array([cfg.g_leak_soma_nS], dtype=np.float64)
        G_ax = np.zeros((1, 1), dtype=np.float64)
        idx_a = 0
    else:
        C = np.array([cfg.c_dend_pF] * cfg.num_dendrites + [cfg.c_soma_pF, cfg.c_ais_pF], dtype=np.float64)
        g_L = np.array([cfg.g_leak_dend_nS] * cfg.num_dendrites + [cfg.g_leak_soma_nS, cfg.g_leak_ais_nS], dtype=np.float64)
        G_ax = np.zeros((N, N), dtype=np.float64)
        s = N - 2
        a = N - 1
        for k in range(cfg.num_dendrites):
            G_ax[k, s] = cfg.g_axial_dend_soma_nS
            G_ax[s, k] = cfg.g_axial_dend_soma_nS
        G_ax[s, a] = cfg.g_axial_soma_ais_nS
        G_ax[a, s] = cfg.g_axial_soma_ais_nS
        for i in range(N):
            G_ax[i, i] = -np.sum(G_ax[i, :])
        idx_a = a

    E_L = np.full(N, cfg.e_leak_mV, dtype=np.float64)
    zeros = np.zeros(N, dtype=np.float64)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        v = y[:N]
        w = y[N]
        i_ext = i_ext_fn(t)
        g_a = zeros if g_ampa_fn is None else g_ampa_fn(t)
        g_n = zeros if g_nmda_fn is None else g_nmda_fn(t) * _nmda_block_np(v, cfg.mg_mM)
        g_g = zeros if g_gaba_fn is None else g_gaba_fn(t)

        i_syn = g_a * (v - cfg.e_ampa_mV) + g_n * (v - cfg.e_nmda_mV) + g_g * (v - cfg.e_gaba_a_mV)
        dv = (-g_L * (v - E_L) + (G_ax @ v) - i_syn + i_ext) / C
        if adex_enabled:
            arg = np.clip((v[idx_a] - cfg.v_thresh_ais_mV) / cfg.delta_t_ais_mV, -40.0, 20.0)
            dv[idx_a] += (g_L[idx_a] * cfg.delta_t_ais_mV * np.exp(arg) - w) / C[idx_a]
        dw = (cfg.a_ais_nS * (v[idx_a] - cfg.e_leak_mV) - w) / cfg.tau_w_ais_ms
        return np.concatenate([dv, [dw]])

    v0 = cfg.e_leak_mV if v_init_mV is None else float(v_init_mV)
    y0 = np.concatenate([np.full(N, v0, dtype=np.float64), [0.0]])
    sol = solve_ivp(rhs, t_span_ms, y0, method=method, t_eval=t_eval_ms, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"SciPy {method} failed: {sol.message}")
    return sol.y[:N, :].T, sol.y[N, :]
