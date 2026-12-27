#!/usr/bin/env python3
"""
Generate a high-precision Chebyshev polynomial eigenfunction witness for
Wirsing's positive operator V on [0, 1], targeting >700 certified decimal digits
for the Wirsing constant C_83a = |lambda_2| of the Gauss-Kuzmin-Wirsing operator.

Uses progressive degree continuation + float64 preconditioned defect correction
in python-flint (Arb) to find the degree-d Chebyshev witness h(x) = sum a_m T_m(2x-1),
then rounds to exact dyadic rationals a_m = A_m / 2^B_bits and mu_0 = M_0 / 2^B_bits.
"""
import json
import os
import time
import numpy as np
import flint
from flint import arb, arb_mat, arb_poly, ctx


def build_float64_preconditioner(d, K_sum=400):
    """Build (d+1)x(d+1) float64 Chebyshev collocation matrix M of V and its Newton Jacobian inverse."""
    n = d + 1
    ys = np.cos(np.pi * (2 * np.arange(n) + 1) / (2 * n))
    xs = 0.5 * (1.0 + ys)
    ks = np.arange(1, K_sum + 1, dtype=np.float64)

    def eval_T_and_int(u, m_max):
        y = 2.0 * u - 1.0
        T = np.zeros((m_max + 2,) + y.shape, dtype=np.float64)
        T[0] = 1.0
        T[1] = y
        for m in range(1, m_max + 1):
            T[m + 1] = 2.0 * y * T[m] - T[m - 1]
        IT = np.zeros((m_max + 1,) + y.shape, dtype=np.float64)
        IT[0] = 0.5 * y
        IT[1] = 0.25 * y * y
        for m in range(2, m_max + 1):
            IT[m] = 0.25 * (T[m + 1] / (m + 1) - T[m - 1] / (m - 1))
        return T[:m_max + 1], IT

    vals_M = np.zeros((n, n), dtype=np.float64)
    # Tail correction for k > K_sum:
    # For large k, u = 1/(x+k) is tiny (~ 1/K_sum), so T_m(2u-1) ~ (-1)^m (1 - 2 m^2 u + ...).
    # Even simpler: the dominant term of V(T_m) for k > K_sum is
    #   int_{1/(x+k+1)}^{1/(x+k)} T_m(2t-1) dt ~ (-1)^m / ((x+k)(x+k+1)),
    #   multiplied by k/(x+k+1)^2 ~ 1/(x+k)^3, plus (1+x)/((x+k)^3(x+k+1)) * (-1)^m ~ (1+x)/(x+k)^4.
    # Summing k/(x+k+1)^2 * 1/((x+k)(x+k+1)) for k > K_sum ~ 1 / (2 * (x + K_sum + 0.5)^2) ...
    # Actually let's use K_sum = 400 and include 2-term tail for m=0..d:
    alt = np.array([1.0 if (m % 2 == 0) else -1.0 for m in range(n)], dtype=np.float64)
    for i, x in enumerate(xs):
        u1 = 1.0 / (x + ks)
        u2 = 1.0 / (x + ks + 1.0)
        T1, IT1 = eval_T_and_int(u1, d)
        _, IT2 = eval_T_and_int(u2, d)
        w1 = ks / ((x + ks + 1.0) ** 2)
        w2 = (1.0 + x) / (((x + ks) ** 3) * (x + ks + 1.0))
        vals_M[i, :] = (IT1 - IT2) @ w1 + T1 @ w2
        # Leading asymptotic tail for k >= K_sum + 1:
        # term(k) ~ (-1)^m * [ k / ((x+k)(x+k+1)^3) + (1+x) / ((x+k)^3(x+k+1)) ]
        #         ~ (-1)^m * [ 1/(x+k+1)^3 + (1+x)/(x+k)^4 ]
        # integral_{K_sum + 0.5}^inf = 1/(2*(x+K_sum+1.5)^2) + (1+x)/(3*(x+K_sum+0.5)^3)
        tail = 0.5 / ((x + K_sum + 1.5) ** 2) + (1.0 + x) / (3.0 * ((x + K_sum + 0.5) ** 3))
        vals_M[i, :] += tail * alt

    cos_f = np.cos(np.pi * np.outer(np.arange(n), 2 * np.arange(n) + 1) / (2 * n))
    M = (2.0 / n) * (cos_f @ vals_M)
    M[0, :] *= 0.5

    m_init = min(40, n)
    evals, evecs = np.linalg.eig(M[:m_init, :m_init])
    idx = np.argmax(np.real(evals))
    lam_f = float(np.real(evals[idx]))
    v0_f = np.zeros(n, dtype=np.float64)
    v0_f[:m_init] = np.real(evecs[:, idx]) / np.real(evecs[0, idx])

    J = np.zeros((n, n), dtype=np.float64)
    J[:, 0] = -v0_f
    J[:, 1:] = M[:, 1:] - lam_f * np.eye(n)[:, 1:]
    J_inv = np.linalg.inv(J)
    return lam_f, v0_f, J_inv


def run_stage(d, R, bits, n_iters, a_init=None, lam_init=None, target_tol=None):
    t0 = time.time()
    ctx.prec = bits
    n = d + 1
    max_s = d + R + 3
    half3 = arb(3) / 2

    z32 = [arb(0)] * (max_s + 1)
    for s in range(2, max_s + 1):
        z32[s] = arb.zeta(arb(s), half3).mid()
    t_zeta = time.time() - t0

    fact = [arb(1)] * (max_s + 1)
    for k in range(1, max_s + 1):
        fact[k] = (fact[k - 1] * k).mid()
    inv_fact = [(arb(1) / fact[k]).mid() for k in range(max_s + 1)]
    Z_poly = arb_poly([(fact[s - 1] * z32[s]).mid() for s in range(2, max_s + 1)])

    y_poly = arb_poly([arb(-1), arb(2)])

    def cheb_to_mono(a):
        b_next = arb_poly([arb(0)])
        b_curr = arb_poly([arb(0)])
        for k in range(d, 0, -1):
            b_new = arb_poly([a[k]]) + 2 * y_poly * b_curr - b_next
            b_next = b_curr
            b_curr = b_new
        res = arb_poly([a[0]]) + y_poly * b_curr - b_next
        return [res[m].mid() for m in range(d + 1)]

    pi = arb.pi().mid()
    ys = [(pi * (2 * i + 1) / (2 * n)).cos().mid() for i in range(n)]
    ts = [(y / 2).mid() for y in ys]

    # Build C-level arb_mat for DCT-II!
    scale = (arb(2) / n).mid()
    cos_rows = []
    for m in range(n):
        sc = (scale / 2).mid() if m == 0 else scale
        cos_rows.append([((pi * m * (2 * i + 1) / (2 * n)).cos() * sc).mid() for i in range(n)])
    cos_mat = arb_mat(cos_rows)
    t_setup = time.time() - t0

    def apply_V_cheb(a):
        c = cheb_to_mono(a)
        e = [(c[m] / (m + 1)).mid() for m in range(d + 1)]
        B = [arb(0)] * (d + 4)
        D = [arb(0)] * (d + 4)
        suf_e = [arb(0)] * (d + 2)
        suf_me = [arb(0)] * (d + 2)
        suf_c = [arb(0)] * (d + 2)
        for m in range(d, -1, -1):
            sgn = 1 if (m % 2 == 0) else -1
            suf_e[m] = (suf_e[m + 1] + sgn * e[m]).mid()
            suf_me[m] = (suf_me[m + 1] + sgn * (m + 1) * e[m]).mid()
            suf_c[m] = (suf_c[m + 1] + sgn * c[m]).mid()
        for j in range(2, d + 2):
            sgn = 1 if ((1 - j) % 2 == 0) else -1
            B[j] = (B[j] + sgn * suf_e[j - 1]).mid()
            s = (suf_me[j - 1] + (1 - j) * suf_e[j - 1]).mid()
            D[j] = (D[j] - sgn * s).mid()
        D[2] = (D[2] + suf_e[0]).mid()
        for m in range(d + 1):
            B[m + 2] = (B[m + 2] - e[m]).mid()
            D[m + 3] = (D[m + 3] + e[m]).mid()
        for j in range(2, d + 4):
            m0 = max(0, j - 3)
            sgn = 1 if ((3 - j) % 2 == 0) else -1
            D[j] = (D[j] + sgn * suf_c[m0]).mid()
        U = [(B[j] + half3 * D[j]).mid() for j in range(d + 4)]
        Au = arb_poly([(U[d + 3 - k] * inv_fact[d + 2 - k]).mid() for k in range(d + 2)])
        Av = arb_poly([(D[d + 3 - k] * inv_fact[d + 2 - k]).mid() for k in range(d + 2)])
        Pu = Au * Z_poly
        Pv = Av * Z_poly
        w = [arb(0)] * (R + 1)
        for r in range(R + 1):
            sgn = 1 if (r % 2 == 0) else -1
            val = Pu[d + 1 + r]
            if r >= 1:
                val = val - r * Pv[d + r]
            w[r] = (sgn * inv_fact[r] * val).mid()
        w_poly = arb_poly(w)
        vals_col = arb_mat([[w_poly(t).mid()] for t in ts])
        out_col = cos_mat * vals_col
        out = [out_col[m, 0].mid() for m in range(n)]
        return out, c, w

    t_p0 = time.time()
    lam_f, v0_f, J_inv = build_float64_preconditioner(d, K_sum=400)
    t_prec = time.time() - t_p0

    if a_init is None:
        a = [arb(float(v0_f[m])).mid() for m in range(n)]
        lam = arb(lam_f).mid()
    else:
        a = [a_init[m].mid() if m < len(a_init) else arb(0) for m in range(n)]
        lam = lam_init.mid()

    print(f"\n=== Stage d={d}, R={R}, bits={bits} (zeta={t_zeta:.2f}s, setup={t_setup:.2f}s, prec={t_prec:.2f}s) ===", flush=True)
    for it in range(1, n_iters + 1):
        ti = time.time()
        va, c, w = apply_V_cheb(a)
        r = [(va[m] - lam * a[m]).mid() for m in range(n)]
        rmax = max(abs(x) for x in r)
        if it == 1 or it % 5 == 0 or it == n_iters or (target_tol is not None and rmax < target_tol):
            print(f"  it={it:2d} ({time.time()-ti:.2f}s): max|r|={rmax.str(4)}, max|c|={max(abs(x) for x in c).str(4)}, |a[d]|={abs(a[d]).str(4)}", flush=True)
        if target_tol is not None and rmax < target_tol:
            break
        if rmax == 0:
            break
        rf = np.array([float(r[m] / rmax) for m in range(n)], dtype=np.float64)
        delta = J_inv @ (-rf)
        lam = (lam + arb(float(delta[0])) * rmax).mid()
        for m in range(1, n):
            a[m] = (a[m] + arb(float(delta[m])) * rmax).mid()

    return a, lam


def main():
    t_all = time.time()
    # Progressive continuation up to d = 880 (~715 certified decimal digits!)
    a, lam = run_stage(d=160, R=460, bits=1200, n_iters=25, target_tol=arb("1e-135"))
    a, lam = run_stage(d=440, R=1250, bits=2000, n_iters=45, a_init=a, lam_init=lam, target_tol=arb("1e-365"))
    a, lam = run_stage(d=880, R=2420, bits=3200, n_iters=70, a_init=a, lam_init=lam, target_tol=arb("1e-725"))

    # Round to exact dyadic rationals over 2^B_bits (B_bits = 2460 -> ~740 decimal digits)
    B_bits = 2460
    ctx.prec = 3200
    scale = arb(2) ** B_bits
    def arb_to_nearest_int(val_scaled):
        mid_fl = val_scaled.mid().floor()
        iv = int(mid_fl.unique_fmpz())
        if abs(val_scaled - arb(iv + 1)) < abs(val_scaled - arb(iv)):
            iv += 1
        return iv

    A_ints = [arb_to_nearest_int(val * scale) for val in a]
    mu0_int = arb_to_nearest_int(lam * scale)

    cert = {
        "constant": "C_83a",
        "description": "Unconditional two-sided Collatz-Wielandt spectral enclosure for the Wirsing constant C_83a = |lambda_2| via Wirsing's positive operator V",
        "degree": 880,
        "taylor_order": 2420,
        "dyadic_bits": B_bits,
        "mu0_int": str(mu0_int),
        "cheb_a_ints": [str(x) for x in A_ints],
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cert_c83a_710d.json")
    with open(out_path, "w") as f:
        json.dump(cert, f, indent=2)
    print(f"\nWrote {out_path} ({os.path.getsize(out_path):,} bytes) in {time.time() - t_all:.2f}s", flush=True)
    print(f"lam (first 60 digits): {lam.str(60)}", flush=True)


if __name__ == "__main__":
    main()
