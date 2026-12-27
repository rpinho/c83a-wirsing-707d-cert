#!/usr/bin/env python3
"""
Verifier 1 (python-flint Arb) for the Wirsing constant C_83a two-sided enclosure.

Zero assert statements (ast.Assert == 0), strict JSON parsing (rejects floats,
NaN, Infinity, and duplicate keys), exact integer polynomial conversion via
fmpz_poly, and rigorous 4200-bit Arb ball arithmetic for Hurwitz zeta values,
Taylor expansion of (Vh)(1/2 + t), elementary Cauchy tail 17 * M_h * 2^-R on
|t| = 1, 128-subinterval Horner positivity of h on [0, 1], and Collatz-Wielandt
bracketing.
"""
import json
import os
import sys
import time
import flint
from flint import arb, arb_poly, ctx, fmpz, fmpz_poly


class VerificationError(ValueError):
    """Raised whenever any certificate check or invariant fails."""


def _reject_float(s):
    raise VerificationError(f"Float literal forbidden in certificate JSON: {s!r}")


def _reject_const(s):
    raise VerificationError(f"Non-finite JSON constant forbidden: {s!r}")


def _strict_object_pairs(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise VerificationError(f"Duplicate JSON key: {k!r}")
        obj[k] = v
    return obj


def load_strict_json(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()
    return parse_strict_json_text(raw)


def parse_strict_json_text(raw):
    data = json.loads(
        raw,
        parse_float=_reject_float,
        parse_constant=_reject_const,
        object_pairs_hook=_strict_object_pairs,
    )
    if not isinstance(data, dict):
        raise VerificationError("Top-level JSON must be an object")
    return data


def _require_int(val, name):
    if isinstance(val, bool) or not isinstance(val, int):
        raise VerificationError(f"Field {name!r} must be an integer")
    return val


def _require_int_str(val, name):
    if not isinstance(val, str) or len(val) == 0:
        raise VerificationError(f"Field {name!r} must be a non-empty integer string")
    s = val[1:] if val[0] == "-" else val
    if len(s) == 0 or not s.isdigit():
        raise VerificationError(f"Field {name!r} is not a base-10 integer string: {val[:30]!r}")
    return int(val)


def exact_cheb_to_mono_x(a_ints):
    """Exact integer conversion of sum_{m=0}^d A_m T_m(2x - 1) to sum_{m=0}^d C_m x^m."""
    d = len(a_ints) - 1
    y_poly = fmpz_poly([-1, 2])
    b_next = fmpz_poly([0])
    b_curr = fmpz_poly([0])
    for k in range(d, 0, -1):
        b_new = fmpz_poly([a_ints[k]]) + 2 * y_poly * b_curr - b_next
        b_next = b_curr
        b_curr = b_new
    res = fmpz_poly([a_ints[0]]) + y_poly * b_curr - b_next
    return [int(res[m]) for m in range(d + 1)]


def exact_cheb_to_mono_t(a_ints):
    """Exact integer conversion of sum_{m=0}^d A_m T_m(2t) to sum_{m=0}^d Ctilde_m t^m."""
    d = len(a_ints) - 1
    y_poly = fmpz_poly([0, 2])
    b_next = fmpz_poly([0])
    b_curr = fmpz_poly([0])
    for k in range(d, 0, -1):
        b_new = fmpz_poly([a_ints[k]]) + 2 * y_poly * b_curr - b_next
        b_next = b_curr
        b_curr = b_new
    res = fmpz_poly([a_ints[0]]) + y_poly * b_curr - b_next
    return [int(res[m]) for m in range(d + 1)]


def verify_certificate_dict(cert, work_bits=4200, pos_subintervals=128):
    t0 = time.time()
    if cert.get("constant") != "C_83a":
        raise VerificationError(f"Unexpected constant: {cert.get('constant')!r}")

    d = _require_int(cert.get("degree"), "degree")
    R = _require_int(cert.get("taylor_order"), "taylor_order")
    B_bits = _require_int(cert.get("dyadic_bits"), "dyadic_bits")
    if d < 1 or R < d + 10 or B_bits < 64:
        raise VerificationError(f"Invalid parameters: d={d}, R={R}, B_bits={B_bits}")

    mu0_int = _require_int_str(cert.get("mu0_int"), "mu0_int")
    raw_a = cert.get("cheb_a_ints")
    if not isinstance(raw_a, list) or len(raw_a) != d + 1:
        raise VerificationError(f"cheb_a_ints must be a list of length {d + 1}")
    a_ints = [_require_int_str(raw_a[m], f"cheb_a_ints[{m}]") for m in range(d + 1)]

    # Optional claimed bounds check
    claimed_lo_str = cert.get("claimed_lower_decimal")
    claimed_hi_str = cert.get("claimed_upper_decimal")

    ctx.prec = work_bits
    scale_inv = arb(2) ** (-B_bits)
    mu0 = arb(mu0_int) * scale_inv

    # 1. Exact integer conversions
    c_ints = exact_cheb_to_mono_x(a_ints)
    ctilde_ints = exact_cheb_to_mono_t(a_ints)

    # 2. Exact rational/ball coefficients B_j, D_j for (Vh)(x) = sum (B_j + (1+x) D_j) zeta(j, x+1)
    c_arb = [arb(c_ints[m]) * scale_inv for m in range(d + 1)]
    e_arb = [c_arb[m] / arb(m + 1) for m in range(d + 1)]

    suf_e = [arb(0)] * (d + 2)
    suf_me = [arb(0)] * (d + 2)
    suf_c = [arb(0)] * (d + 2)
    for m in range(d, -1, -1):
        if m % 2 == 0:
            suf_e[m] = suf_e[m + 1] + e_arb[m]
            suf_me[m] = suf_me[m + 1] + arb(m + 1) * e_arb[m]
            suf_c[m] = suf_c[m + 1] + c_arb[m]
        else:
            suf_e[m] = suf_e[m + 1] - e_arb[m]
            suf_me[m] = suf_me[m + 1] - arb(m + 1) * e_arb[m]
            suf_c[m] = suf_c[m + 1] - c_arb[m]

    B_arr = [arb(0)] * (d + 4)
    D_arr = [arb(0)] * (d + 4)
    for j in range(2, d + 2):
        s_term = suf_me[j - 1] + arb(1 - j) * suf_e[j - 1]
        if (1 - j) % 2 == 0:
            B_arr[j] = B_arr[j] + suf_e[j - 1]
            D_arr[j] = D_arr[j] - s_term
        else:
            B_arr[j] = B_arr[j] - suf_e[j - 1]
            D_arr[j] = D_arr[j] + s_term
    D_arr[2] = D_arr[2] + suf_e[0]
    for m in range(d + 1):
        B_arr[m + 2] = B_arr[m + 2] - e_arb[m]
        D_arr[m + 3] = D_arr[m + 3] + e_arb[m]
    for j in range(2, d + 4):
        m0 = 0 if j < 3 else j - 3
        if (3 - j) % 2 == 0:
            D_arr[j] = D_arr[j] + suf_c[m0]
        else:
            D_arr[j] = D_arr[j] - suf_c[m0]

    half3 = arb(3) / arb(2)
    U_arr = [B_arr[j] + half3 * D_arr[j] for j in range(d + 4)]

    # 3. Hurwitz zeta(s, 3/2) for s = 2 .. d + R + 3 in rigorous Arb ball arithmetic
    max_s = d + R + 3
    z32 = [arb(0)] * (max_s + 1)
    for s in range(2, max_s + 1):
        z32[s] = arb.zeta(arb(s), half3)

    fact = [arb(1)] * (max_s + 1)
    for k in range(1, max_s + 1):
        fact[k] = fact[k - 1] * arb(k)
    inv_fact = [arb(1) / fact[k] for k in range(max_s + 1)]

    Z_poly = arb_poly([fact[s - 1] * z32[s] for s in range(2, max_s + 1)])
    Au = arb_poly([U_arr[d + 3 - k] * inv_fact[d + 2 - k] for k in range(d + 2)])
    Av = arb_poly([D_arr[d + 3 - k] * inv_fact[d + 2 - k] for k in range(d + 2)])
    Pu = Au * Z_poly
    Pv = Av * Z_poly

    # 4. Convert Taylor poly sum_{r=0}^R w_r t^r = sum_{r=0}^R (w_r 2^-r) y^r (y = 2t)
    #    to Chebyshev basis sum_{m=0}^R chat_m T_m(y) via exact shift-only Horner,
    #    then bound sup_{x in [0,1]} |Vh - mu0*h| <= sum |chat_m - mu0*a_m| + tail.
    half = arb(1) / arb(2)
    w_tilde = [arb(0)] * (R + 1)
    pow2_inv = arb(1)
    for r in range(R + 1):
        val = Pu[d + 1 + r]
        if r >= 1:
            val = val - arb(r) * Pv[d + r]
        w_r = inv_fact[r] * val
        if r % 2 == 1:
            w_r = -w_r
        w_tilde[r] = w_r * pow2_inv
        pow2_inv = pow2_inv * half

    chat = [w_tilde[R]]
    for r in range(R - 1, -1, -1):
        L = len(chat)
        nxt = [arb(0)] * (L + 1)
        if L >= 2:
            nxt[0] = chat[1] * half
        nxt[1] = chat[0] + (chat[2] * half if L >= 3 else arb(0))
        for m in range(2, L + 1):
            v_lo = chat[m - 1]
            v_hi = chat[m + 1] if m + 1 < L else arb(0)
            nxt[m] = (v_lo + v_hi) * half
        nxt[0] = nxt[0] + w_tilde[r]
        chat = nxt

    res_sum = arb(0)
    for m in range(R + 1):
        if m <= d:
            diff_m = chat[m] - mu0 * (arb(a_ints[m]) * scale_inv)
        else:
            diff_m = chat[m]
        res_sum = res_sum + abs(diff_m)

    # 5. Elementary Cauchy tail bound on |t| = 1: 17 * M_h * 2^-R, M_h = sum |a_m| * 6^m
    M_h_int = 0
    pow6 = 1
    for m in range(d + 1):
        M_h_int += abs(a_ints[m]) * pow6
        pow6 *= 6
    M_h = arb(M_h_int) * scale_inv
    tail_bound = arb(17) * M_h * (arb(2) ** (-R))
    eps_ball = res_sum + tail_bound
    eps_hi = eps_ball.upper()

    # 6. Positivity of h(1/2 + t) on t in [-1/2, 1/2] via 128 dyadic subintervals
    ctilde_arb = [arb(ctilde_ints[m]) * scale_inv for m in range(d + 1)]
    h_min_lo = None
    step = arb(1) / arb(pos_subintervals)
    for idx in range(pos_subintervals):
        t_lo = -half + arb(idx) * step
        t_hi = -half + arb(idx + 1) * step
        t_iv = arb((t_lo + t_hi) * half, (t_hi - t_lo) * half)
        acc = ctilde_arb[d]
        for m in range(d - 1, -1, -1):
            acc = acc * t_iv + ctilde_arb[m]
        lo_val = acc.lower()
        if not (lo_val > arb(0)):
            raise VerificationError(
                f"Positivity failed on subinterval {idx}: lower bound {lo_val}"
            )
        if h_min_lo is None or lo_val < h_min_lo:
            h_min_lo = lo_val

    if h_min_lo is None or not (h_min_lo > arb(0)):
        raise VerificationError("Failed to certify h_min > 0")

    # 7. Collatz-Wielandt bracket
    delta_hi = (arb(eps_hi) / arb(h_min_lo)).upper()
    c_lo_ball = mu0 - arb(delta_hi)
    c_hi_ball = mu0 + arb(delta_hi)
    c_lo = c_lo_ball.lower()
    c_hi = c_hi_ball.upper()

    if not (c_lo > arb(0) and c_hi < arb(1) and c_lo < c_hi):
        raise VerificationError(f"Invalid Collatz-Wielandt bracket: [{c_lo}, {c_hi}]")

    # Convert endpoints to rigorous outward-rounded decimal strings at 750 places
    dec_places = 750
    ten_pow = fmpz(10) ** dec_places
    lo_scaled = (arb(c_lo) * arb(ten_pow)).lower()
    hi_scaled = (arb(c_hi) * arb(ten_pow)).upper()
    # Conservative integer floor/ceil using Arb exact unique_fmpz
    lo_int = int(arb(lo_scaled).mid().floor().unique_fmpz())
    hi_int = int(arb(hi_scaled).mid().ceil().unique_fmpz())
    # Rigorously verify lo_int / 10^dec_places <= c_lo and c_hi <= hi_int / 10^dec_places
    while not (arb(lo_int) / arb(ten_pow) <= arb(c_lo)):
        lo_int -= 1
    while not (arb(c_hi) <= arb(hi_int) / arb(ten_pow)):
        hi_int += 1

    lo_dec = f"0.{lo_int:0{dec_places}d}"
    hi_dec = f"0.{hi_int:0{dec_places}d}"

    # Check optional claimed bounds if present in cert (strict 0.<digits> decimal format)
    if claimed_lo_str is not None:
        if not isinstance(claimed_lo_str, str) or not claimed_lo_str.startswith("0.") or not claimed_lo_str[2:].isdigit():
            raise VerificationError("claimed_lower_decimal must be a '0.<digits>' string")
        frac_lo = claimed_lo_str[2:]
        claimed_lo = arb(fmpz(int(frac_lo))) / arb(fmpz(10) ** len(frac_lo))
        if not (claimed_lo <= arb(c_lo)):
            raise VerificationError(
                f"Claimed lower bound {claimed_lo_str[:40]}... exceeds certified c_lo"
            )
    if claimed_hi_str is not None:
        if not isinstance(claimed_hi_str, str) or not claimed_hi_str.startswith("0.") or not claimed_hi_str[2:].isdigit():
            raise VerificationError("claimed_upper_decimal must be a '0.<digits>' string")
        frac_hi = claimed_hi_str[2:]
        claimed_hi = arb(fmpz(int(frac_hi))) / arb(fmpz(10) ** len(frac_hi))
        if not (arb(c_hi) <= claimed_hi):
            raise VerificationError(
                f"Certified c_hi exceeds claimed upper bound {claimed_hi_str[:40]}..."
            )

    # Count shared decimal digits after "0."
    shared = 0
    for ch1, ch2 in zip(lo_dec[2:], hi_dec[2:]):
        if ch1 == ch2:
            shared += 1
        else:
            break

    elapsed = time.time() - t0
    return {
        "status": "PASS",
        "verifier": "verify_c83a_arb.py (python-flint Arb)",
        "degree": d,
        "taylor_order": R,
        "work_bits": work_bits,
        "h_min_lo": str(h_min_lo.str(12)),
        "M_h_hi": str(M_h.upper().str(12)),
        "tail_bound_hi": str(tail_bound.upper().str(12)),
        "eps_hi": str(eps_hi.str(12)),
        "delta_hi": str(delta_hi.str(12)),
        "shared_decimal_digits": shared,
        "c_lo_750": lo_dec,
        "c_hi_750": hi_dec,
        "width_750_units": hi_int - lo_int,
        "elapsed_sec": round(elapsed, 3),
    }


def run_negative_controls(cert_path):
    """Run 14 planted-error adversarial negative controls; every single one must fail."""
    with open(cert_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    base = parse_strict_json_text(raw_text)

    # First verify the real certificate to obtain true c_lo/c_hi for tightening tests
    res = verify_certificate_dict(base)
    true_lo_750 = res["c_lo_750"]
    true_hi_750 = res["c_hi_750"]

    controls = []

    # 1. Float in JSON
    controls.append(("float_in_json", lambda: parse_strict_json_text('{"x": 1.5}')))
    # 2. NaN in JSON
    controls.append(("nan_in_json", lambda: parse_strict_json_text('{"x": NaN}')))
    # 3. Duplicate JSON key
    controls.append(("duplicate_key", lambda: parse_strict_json_text('{"a": 1, "a": 2}')))
    # 4. Wrong constant ID
    c4 = dict(base, constant="C_83b")
    controls.append(("wrong_constant", lambda: verify_certificate_dict(c4)))
    # 5. Degree mismatch
    c5 = dict(base, degree=base["degree"] + 1)
    controls.append(("degree_mismatch", lambda: verify_certificate_dict(c5)))
    # 6. Insufficient taylor_order
    c6 = dict(base, taylor_order=base["degree"])
    controls.append(("small_taylor_order", lambda: verify_certificate_dict(c6)))
    # 7. Negated polynomial h -> positivity failure
    c7 = dict(base, cheb_a_ints=[str(-int(x)) for x in base["cheb_a_ints"]])
    controls.append(("negated_h", lambda: verify_certificate_dict(c7)))
    # 8. Zero polynomial h -> positivity failure
    c8 = dict(base, cheb_a_ints=["0"] * len(base["cheb_a_ints"]))
    controls.append(("zero_h", lambda: verify_certificate_dict(c8)))
    # 9. Non-integer string in cheb_a_ints
    a9 = list(base["cheb_a_ints"])
    a9[0] = "123.45"
    c9 = dict(base, cheb_a_ints=a9)
    controls.append(("non_int_coeff", lambda: verify_certificate_dict(c9)))
    # 10. Claimed lower bound strictly above true c_lo (by 10^-600)
    bad_lo = "0." + str(int(true_hi_750[2:]) + 10**150).zfill(750)
    c10 = dict(base, claimed_lower_decimal=bad_lo)
    controls.append(("too_high_lower_bound", lambda: verify_certificate_dict(c10)))
    # 11. Claimed upper bound strictly below true c_hi (by 10^-600)
    bad_hi = "0." + str(int(true_lo_750[2:]) - 10**150).zfill(750)
    c11 = dict(base, claimed_upper_decimal=bad_hi)
    controls.append(("too_low_upper_bound", lambda: verify_certificate_dict(c11)))
    # 12. Perturbed mu0_int (shifted by +2^-10) fails claimed_upper_decimal
    c12 = dict(
        base,
        mu0_int=str(int(base["mu0_int"]) + (1 << (base["dyadic_bits"] - 10))),
        claimed_upper_decimal=true_hi_750,
    )
    controls.append(("perturbed_mu0", lambda: verify_certificate_dict(c12)))
    # 13. Perturbed a_10 fails claimed_lower_decimal
    a13 = list(base["cheb_a_ints"])
    a13[10] = str(int(a13[10]) + (1 << (base["dyadic_bits"] - 20)))
    c13 = dict(base, cheb_a_ints=a13, claimed_lower_decimal=true_lo_750)
    controls.append(("perturbed_a10", lambda: verify_certificate_dict(c13)))
    # 14. Perturbed tail coefficient a_d blows up M_h / residual and fails claimed_upper_decimal
    a14 = list(base["cheb_a_ints"])
    a14[-1] = str(int(a14[-1]) + (1 << (base["dyadic_bits"] - 100)))
    c14 = dict(base, cheb_a_ints=a14, claimed_upper_decimal=true_hi_750)
    controls.append(("perturbed_ad", lambda: verify_certificate_dict(c14)))

    rejected = 0
    for name, fn in controls:
        try:
            fn()
        except VerificationError as exc:
            rejected += 1
            print(f"  [REJECTED OK] {name}: {exc}")
        else:
            raise VerificationError(f"Negative control {name!r} unexpectedly PASSED!")
    print(f"Negative controls rejected: {rejected}/{len(controls)}")
    return rejected, len(controls)


def main():
    args = sys.argv[1:]
    self_test = False
    if "--self-test" in args:
        self_test = True
        args = [a for a in args if a != "--self-test"]
    cert_path = args[0] if args else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "cert_c83a_710d.json"
    )
    cert = load_strict_json(cert_path)
    result = verify_certificate_dict(cert)
    print(json.dumps(result, indent=2))
    if self_test:
        print("\nRunning 14 adversarial negative controls...")
        run_negative_controls(cert_path)


if __name__ == "__main__":
    main()
