"""Audit tests for the nonlinear frame solver ``frame_nltha_reference`` (findings F1/F2 of the filippo audit).

Independent truths used here:
  * closed-form concentrated-plasticity solutions for a single member;
  * the exact (first-order-hold state-space) solution of the condensed linear system M, C_L, K_L - K_G;
  * OpenSees 3.8 results of the concentrated-plasticity twin (frame_check/os_side.py, hinge stiffness
    n_h = 20, Newmark dt/10, 12 s free vibration), stored in ``test_audit_frame_opensees_reference.npz``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from cvar_psha.eq_jepa import seisgno as sg

REF = Path(__file__).with_name("test_audit_frame_opensees_reference.npz")


@pytest.fixture(scope="module")
def g3():
    return sg.build_rc_frame_graph(n_stories=3, n_bays=2)


@pytest.fixture(scope="module")
def ref():
    return np.load(REF)


def _drifts(u, h):
    d = np.diff(np.concatenate([np.zeros(u.shape[:-1] + (1,)), u], axis=-1), axis=-1)
    return d / h


# --------------------------------------------------------------------------------------------- single member
def test_single_member_far_end_moment_matches_closed_form(g3):
    """End 1 rotated (monotonic to 6 kappa_y, then reversed to -6 kappa_y), end 2 held (kappa_2 = 0).

    Closed form (rigid-plastic hinge, linear kinematic hardening H = a/(1-a) 6EI/L): while end 1 yields with
    sign sigma, theta_p = (k11 kappa_1 - sigma My)/(k11 + H); s = k (kappa - [theta_p, 0]).  The far end stays
    elastic, M2 = k21 (kappa_1 - theta_p) ~ 0.45 My (the old end-by-end clipping gave ~0.97 My).
    """
    m = [i for i, mm in enumerate(g3.members) if mm.member_type == 1][0]
    mem = g3.members[m]
    EI, L, My, a = mem.ei_nm2, mem.length_m, mem.my_nm, mem.post_yield_ratio
    k11, k21 = 4 * EI / L, 2 * EI / L
    H = a / (1 - a) * 6 * EI / L
    ky = My / k11
    mdl = sg._HingedFrame(g3)
    path = np.concatenate([np.linspace(0, 6, 601)[1:], np.linspace(6, -6, 1201)[1:]]) * ky
    kap = np.zeros((1, mdl.n_mem, 2))
    thp = np.zeros((1, mdl.n_mem, 2))
    th_ref, err, m2_at_peak = 0.0, 0.0, None
    for i, k1 in enumerate(path):
        kap[0, m, 0] = k1
        s, _, thp, n_bad = mdl.return_map(kap, thp)
        assert n_bad == 0
        # closed form: elastic trial against the yield surface |s1 - H th| <= My
        xi = k11 * (k1 - th_ref) - H * th_ref
        if abs(xi) > My:
            th_ref = (k11 * k1 - np.sign(xi) * My) / (k11 + H)
        m1, m2 = k11 * (k1 - th_ref), k21 * (k1 - th_ref)
        err = max(err, abs(s[0, m, 0] - m1) / My, abs(s[0, m, 1] - m2) / My)
        if i == 599:
            m2_at_peak = s[0, m, 1] / My
    assert err < 1e-9                 # target 0.02 My; exact up to round-off
    # far-end moment at kappa_1 = 6 kappa_y: closed form 0.424 My (frame_check report table), old law 0.96 My
    assert m2_at_peak == pytest.approx(0.424, abs=0.005)


def test_member_post_yield_ratio_in_double_curvature(g3):
    """Both ends rotated equally (double curvature): M = a 6EI/L c + (1 - a) My after yield (closed form)."""
    mdl = sg._HingedFrame(g3)
    for m in (0, len(g3.members) - 1):
        mem = g3.members[m]
        K6 = 6 * mem.ei_nm2 / mem.length_m
        cy = mem.my_nm / K6
        thp = np.zeros((1, mdl.n_mem, 2))
        for c in np.linspace(0, 8 * cy, 161)[1:]:
            kap = np.zeros((1, mdl.n_mem, 2))
            kap[0, m] = c
            s, _, thp, _ = mdl.return_map(kap, thp)
            M_ref = K6 * c if c <= cy else mem.post_yield_ratio * K6 * c + (1 - mem.post_yield_ratio) * mem.my_nm
            assert s[0, m, 0] == pytest.approx(M_ref, rel=1e-9, abs=1e-9 * mem.my_nm)
            assert s[0, m, 1] == pytest.approx(M_ref, rel=1e-9, abs=1e-9 * mem.my_nm)


# --------------------------------------------------------------------------------------------- elastic
@pytest.mark.parametrize("ns", [3, 6])
def test_elastic_response_matches_exact_linear_solution(ns):
    """Small motion: the solver must reproduce the exact solution of M u'' + C_L u' + (K_L - K_G) u = -M 1 a_g
    (state space, first-order-hold input = exact for the piecewise-linear record) within 1 % on the peaks."""
    g = sg.build_rc_frame_graph(n_stories=ns, n_bays=2)
    dt = 0.02
    ag = sg.generate_synthetic_ground_motions(2, duration_s=10.0, dt=dt, pga_range_g=(0.03, 0.03), seed=11)
    out = sg.frame_nltha_reference(g, ag, dt)
    assert np.all(out["E_H"] == 0.0)                      # no hinge yielded: the test is in the elastic range
    N = ns
    Minv = 1.0 / np.diag(g.M_L)
    K = g.K_L - g.K_G
    A = np.block([[np.zeros((N, N)), np.eye(N)], [-Minv[:, None] * K, -Minv[:, None] * g.C_L]])
    Bm = np.concatenate([np.zeros(N), -np.ones(N)])[:, None]
    sysd = signal.StateSpace(A, Bm, np.hstack([np.eye(N), np.zeros((N, N))]), np.zeros((N, 1)))
    t = np.arange(ag.shape[1]) * dt
    for r in range(ag.shape[0]):
        _, u_ex, _ = signal.lsim(sysd, ag[r], t, interp=True)
        u = out["u"][r]
        assert np.max(np.abs(u[:, -1])) == pytest.approx(np.max(np.abs(u_ex[:, -1])), rel=0.01)
        idr, idr_ex = np.abs(_drifts(u, g.story_heights_arr)).max(0), np.abs(_drifts(u_ex, g.story_heights_arr)).max(0)
        np.testing.assert_allclose(idr, idr_ex, rtol=0.01)
        assert np.sqrt(np.mean((u[:, -1] - u_ex[:, -1]) ** 2)) < 0.02 * np.sqrt(np.mean(u_ex[:, -1] ** 2))


# --------------------------------------------------------------------------------------------- OpenSees
def _run_padded(g, acc, dt, pad_s, **kw):
    acc_p = np.concatenate([acc, np.zeros((acc.shape[0], int(round(pad_s / dt))))], axis=1)
    out = sg._frame_nltha_core(g, acc_p, dt, **kw)
    n = acc.shape[1]
    d = _drifts(out["u"], g.story_heights_arr)
    return out, np.abs(d[:, :n]).max(axis=1), d[:, -50:].mean(axis=1)


@pytest.mark.parametrize("lev", ["moderate", "high"])
def test_time_histories_match_opensees_twin(g3, ref, lev):
    """3-story frame, R = 2.0 (4 records) and R = 3.5 (3 records, one collapse), vs OpenSees n_h = 20.

    Like for like (same hinge stiffness n_h = 20): per-story peak IDR within 2 %, residual drift within
    0.02 % (absolute), identical collapse flags.  Production model (rigid-plastic hinges = n_h -> inf):
    per-story peak IDR within 5 % and median within 3 % of the same OpenSees results.
    """
    dt, pad = float(ref["dt"]), float(ref["pad_s"])
    acc = ref[f"{lev}_acc"]
    os_idr, os_res, os_coll = ref[f"{lev}_os_idr"], ref[f"{lev}_os_res"], ref[f"{lev}_os_coll"]
    out, idr, res = _run_padded(g3, acc, dt, pad, hinge_stiffness_factor=20.0, diagnostics=True)
    np.testing.assert_array_equal(out["collapsed"], os_coll)
    ok = ~os_coll
    np.testing.assert_allclose(idr[ok], os_idr[ok], rtol=0.02)
    np.testing.assert_allclose(res[ok], os_res[ok], atol=2e-4)
    assert int(out["nan_collapse_count"][0]) == 0
    out_p, idr_p, _ = _run_padded(g3, acc, dt, pad)
    np.testing.assert_array_equal(out_p["collapsed"], os_coll)
    ratio = idr_p[ok] / os_idr[ok]
    assert np.max(np.abs(ratio - 1.0)) < 0.05
    assert abs(np.median(ratio) - 1.0) < 0.03


def _story_push(g, U, nh=None):
    mdl = sg._HingedFrame(g, True, nh)
    N, n = mdl.N, mdl.n
    W = g.m_tot_kg * sg.G_ACCEL
    tol = mdl.tolerances(W)
    free = np.r_[np.zeros(N, bool), np.ones(n - N, bool)]
    x = np.zeros((1, n))
    thp = np.zeros((1, mdl.n_mem, 2))
    V = np.zeros((len(U), N))
    jres = 0.0
    for k, u in enumerate(U):
        x[0, :N] = u
        x, _, thp, ok = mdl.static_solve(x, thp, np.zeros((1, n)), free, tol)
        assert ok[0]
        f = mdl.internal(x, thp)[0][0]
        V[k] = np.cumsum(f[:N][::-1])[::-1] / W
        jres = max(jres, float(np.max(np.abs(f[N:]) / mdl.my_joint)))
    return V, jres


def test_story_push_matches_opensees_twin(g3, ref):
    """Single-story monotonic pushes to 4 % drift (floors prescribed, joints in equilibrium): story shear within
    2 % of the OpenSees peak at every point, joint moment residual at solver tolerance.  The old solver was
    13-42 % too strong on these pushes (frame_check report, single-story push table)."""
    for s in range(3):
        V, jres = _story_push(g3, ref[f"story{s + 1}_U"], 20.0)
        o = ref[f"story{s + 1}_os_V"]
        assert np.max(np.abs(V[:, s] - o)) < 0.02 * np.max(o)
        assert jres < 1e-8
        Vr, _ = _story_push(g3, ref[f"story{s + 1}_U"])          # production rigid-plastic hinge
        assert np.max(np.abs(Vr[:, s] - o)) < 0.02 * np.max(o)


def test_cyclic_push_matches_opensees_twin(g3, ref):
    """First-mode cyclic protocol (+-0.5, 1, 2, 3 % roof drift): base shear within 5 % of the OpenSees peak."""
    V, jres = _story_push(g3, ref["cyc_U"], 20.0)
    o = ref["cyc_os_Vb"]
    assert np.max(np.abs(V[:, 0] - o)) < 0.05 * np.max(np.abs(o))
    assert jres < 1e-8


# --------------------------------------------------------------------------------------------- invariants
def test_joint_equilibrium_and_energy_balance(g3, ref):
    """Joint moment balance (incl. the small joint rotational inertia) at solver tolerance during the run; at rest
    after free vibration the member-end moments, recomputed here from the end state with an independently
    written incidence, sum to ~0 at every joint.  Energy: E_I = E_K + E_D + E_S + E_H + E_G."""
    dt, pad = float(ref["dt"]), float(ref["pad_s"])
    out, _, _ = _run_padded(g3, ref["moderate_acc"][:2], dt, pad, diagnostics=True)
    assert np.max(out["_joint_residual_max"]) < 1e-8
    # independent recomputation of the joint moment sums at the end (structure at rest)
    N, ncl = g3.n_stories, g3.n_bays + 1
    x, thp = out["_x_end"], out["_thp_end"]
    msum = np.zeros((x.shape[0], N * ncl))
    for mi, mem in enumerate(g3.members):
        zi, zj = g3.node_story[mem.node_i], g3.node_story[mem.node_j]
        ui = x[:, zi - 1] if zi > 0 else 0.0
        uj = x[:, zj - 1]
        th_i = x[:, N + (zi - 1) * ncl + mem.node_i % ncl] if zi > 0 else 0.0
        th_j = x[:, N + (zj - 1) * ncl + mem.node_j % ncl]
        psi = (uj - ui) / mem.length_m if mem.member_type == 0 else 0.0
        kap = np.stack([th_i - psi, th_j - psi], axis=1) - thp[:, mi]
        s = kap @ (mem.ei_nm2 / mem.length_m * np.array([[4.0, 2.0], [2.0, 4.0]]))
        if zi > 0:
            msum[:, (zi - 1) * ncl + mem.node_i % ncl] += s[:, 0]
        msum[:, (zj - 1) * ncl + mem.node_j % ncl] += s[:, 1]
    # dynamic joint balance with the joint rotational inertia J = m_joint (0.1 m)^2
    J = np.asarray(g3.node_masses_kg) * 0.1 ** 2
    assert np.max(np.abs(msum + J[None] * out["_a_end"][:, N:])) < 1e-6 * np.max(g3.my_mem)
    # the inertial joint moment itself is small (undamped rotational modes, as in the OpenSees twin)
    assert np.max(np.abs(msum)) < 0.02 * np.max(g3.my_mem)
    E = out
    gap = E["E_I"] - (E["E_K"] + E["E_D"] + E["E_S"] + E["E_H"] + E["E_G"])
    assert np.max(np.abs(gap)) < 1e-6 * np.max(np.abs(E["E_I"]))
    assert np.all(E["E_H"][:, -1] > 0.0) and np.all(E["E_D"][:, -1] > 0.0)


def test_collapse_flag_and_returned_keys(g3, ref):
    """collapsed <=> some story IDR reached the cap during the record; residual = cap for collapsed records;
    public keys and shapes unchanged; single-record input returns scalars."""
    acc = ref["high_acc"]
    out = sg.frame_nltha_reference(g3, acc, float(ref["dt"]))
    keys = {"u", "v", "acc_tot", "E_I", "E_K", "E_D", "E_S", "E_H", "E_G", "story_idr", "max_idr", "mu_d",
            "collapsed", "peak_floor_accel_g", "base_shear_ratio", "residual_idr", "hysteretic_energy_ratio",
            "nan_collapse_count"}
    assert set(out) == keys
    np.testing.assert_array_equal(out["collapsed"], out["max_idr"] >= 0.08)
    assert np.all(out["residual_idr"][out["collapsed"]] == 0.08)
    assert out["u"].shape == (acc.shape[0], acc.shape[1], 3)
    one = sg.frame_nltha_reference(g3, acc[0], float(ref["dt"]))
    assert isinstance(one["mu_d"], float) and isinstance(one["collapsed"], bool)
    np.testing.assert_allclose(one["u"], out["u"][0], rtol=1e-9, atol=1e-12)
