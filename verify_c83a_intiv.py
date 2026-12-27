#!/usr/bin/env python3
"""
Verifier 2 (Zero-dependency Pure-Python 3 stdlib outward-rounded integer intervals)
for the Wirsing constant C_83a two-sided enclosure.

Designed to run under `python3 -B -O -I -S`:
- Zero external dependencies (only stdlib json, os, sys, time).
- Zero floating-point literals, zero float() calls, zero true divisions (ast.Div == 0).
- Zero assert statements (ast.Assert == 0).
- Strict JSON parser rejecting floats, NaN, Infinity, and duplicate keys.
- Completely independent Hurwitz zeta(s, 3/2) via Euler-Maclaurin summation with
  exact integer Bernoulli numbers and alternating-sign remainder theorem.
- Completely independent block-relative Kronecker integer convolution for the
  Taylor coefficients of (Vh)(1/2 + t).
- Elementary Cauchy tail bound 17 * M_h * 2^-R on |t| = 1 and 128-subinterval
  outward-rounded integer interval Horner positivity check for h on [0, 1].
"""
import json
import os
import sys
import time


class CertRejection(ValueError):
    """Raised when any certificate check or invariant fails."""


# --- Strict JSON parsing (zero floats, zero NaN/Inf, zero duplicate keys) ---

def _forbid_float(token):
    raise CertRejection("Float literal forbidden in certificate: " + repr(token))


def _forbid_const(token):
    raise CertRejection("Non-finite JSON constant forbidden: " + repr(token))


def _unique_dict(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise CertRejection("Duplicate JSON key: " + repr(key))
        out[key] = val
    return out


def parse_cert_json(text):
    obj = json.loads(
        text,
        parse_float=_forbid_float,
        parse_constant=_forbid_const,
        object_pairs_hook=_unique_dict,
    )
    if not isinstance(obj, dict):
        raise CertRejection("Certificate root must be a JSON object")
    return obj


def _check_int(val, label):
    if isinstance(val, bool) or not isinstance(val, int):
        raise CertRejection("Expected integer for " + label)
    return val


def _check_int_str(val, label):
    if not isinstance(val, str) or len(val) == 0:
        raise CertRejection("Expected integer string for " + label)
    body = val[1:] if val[0] == "-" else val
    if len(body) == 0 or not body.isdigit():
        raise CertRejection("Invalid integer string for " + label)
    return int(val)


# --- Outward-rounded integer arithmetic helpers ---

def div_floor(a, b):
    """Exact floor(a / b) for integers a, b with b > 0."""
    if b <= 0:
        raise CertRejection("Non-positive denominator in div_floor")
    return a // b


def div_ceil(a, b):
    """Exact ceil(a / b) for integers a, b with b > 0."""
    if b <= 0:
        raise CertRejection("Non-positive denominator in div_ceil")
    return -((-a) // b)


def rshift_floor(a, shift):
    """Exact floor(a / 2^shift) for shift >= 0."""
    return a >> shift


def rshift_ceil(a, shift):
    """Exact ceil(a / 2^shift) for shift >= 0."""
    return -((-a) >> shift)


def iv_add(x, y):
    return (x[0] + y[0], x[1] + y[1])


def iv_sub(x, y):
    return (x[0] - y[1], x[1] - y[0])


def iv_mul_scaled(x, y, shift):
    """Outward-rounded product of two fixed-point intervals scaled by 2^shift."""
    a, b = x
    c, d = y
    p1 = a * c
    p2 = a * d
    p3 = b * c
    p4 = b * d
    lo = min(p1, p2, p3, p4)
    hi = max(p1, p2, p3, p4)
    return (rshift_floor(lo, shift), rshift_ceil(hi, shift))


def iv_div_pos_scaled(x, y, shift):
    """Outward-rounded x / y for y[0] > 0, both scaled by 2^shift."""
    a, b = x
    c, d = y
    if c <= 0:
        raise CertRejection("Interval division by non-positive interval")
    # Since c > 0 and d >= c > 0:
    # min is a/d if a >= 0 else a/c
    # max is b/c if b >= 0 else b/d
    lo = div_floor(a << shift, d) if a >= 0 else div_floor(a << shift, c)
    hi = div_ceil(b << shift, c) if b >= 0 else div_ceil(b << shift, d)
    return (lo, hi)


def iv_abs_hi(x):
    """Upper bound on |x| (in the same integer scale)."""
    a = -x[0] if x[0] < 0 else x[0]
    b = -x[1] if x[1] < 0 else x[1]
    return a if a >= b else b


# --- Exact integer Chebyshev conversions ---

def cheb_to_mono_x_exact(a_ints):
    """Convert sum_{m=0}^d a_ints[m] T_m(2x - 1) to sum_{m=0}^d c[m] x^m exactly."""
    d = len(a_ints) - 1
    b_next = []
    b_curr = []
    for k in range(d, 0, -1):
        # b_new = a_ints[k] + (4x - 2) * b_curr - b_next
        L = max(len(b_curr) + 1, len(b_next), 1)
        b_new = [0] * L
        b_new[0] = a_ints[k]
        for i, v in enumerate(b_curr):
            b_new[i] -= 2 * v
            b_new[i + 1] += 4 * v
        for i, v in enumerate(b_next):
            b_new[i] -= v
        b_next = b_curr
        b_curr = b_new
    # res = a_ints[0] + (2x - 1) * b_curr - b_next
    res = [0] * (d + 1)
    res[0] = a_ints[0]
    for i, v in enumerate(b_curr):
        if i <= d:
            res[i] -= v
        if i + 1 <= d:
            res[i + 1] += 2 * v
    for i, v in enumerate(b_next):
        if i <= d:
            res[i] -= v
    return res


def cheb_to_mono_t_exact(a_ints):
    """Convert sum_{m=0}^d a_ints[m] T_m(2t) to sum_{m=0}^d ctilde[m] t^m exactly."""
    d = len(a_ints) - 1
    b_next = []
    b_curr = []
    for k in range(d, 0, -1):
        # b_new = a_ints[k] + 4t * b_curr - b_next
        L = max(len(b_curr) + 1, len(b_next), 1)
        b_new = [0] * L
        b_new[0] = a_ints[k]
        for i, v in enumerate(b_curr):
            b_new[i + 1] += 4 * v
        for i, v in enumerate(b_next):
            b_new[i] -= v
        b_next = b_curr
        b_curr = b_new
    # res = a_ints[0] + 2t * b_curr - b_next
    res = [0] * (d + 1)
    res[0] = a_ints[0]
    for i, v in enumerate(b_curr):
        if i + 1 <= d:
            res[i + 1] += 2 * v
    for i, v in enumerate(b_next):
        if i <= d:
            res[i] -= v
    return res


# --- Exact Bernoulli numbers B_{2j} / (2j)! as (num, den) via tangent numbers ---

def compute_bernoulli_over_fact(J_max):
    """
    Compute exact reduced pairs (num, den) for B_{2j} / (2j)! for j = 1..J_max
    using the recurrence for tangent numbers T_n:
      B_{2j} / (2j)! = (-1)^{j-1} * T_j / (2^{2j} * (2^{2j} - 1) * (2j - 1)!) * ...
    Actually, even simpler: exact relation from tangent numbers T_1, T_2, ...:
      tan(x) = sum_{j>=1} T_j x^{2j-1} / (2j-1)!
      T_j = (-1)^{j-1} 2^{2j} (2^{2j} - 1) B_{2j} / (2j)
      => B_{2j} / (2j)! = (-1)^{j-1} T_j / (2^{2j} * (2^{2j} - 1) * (2j - 1)!)
    Wait: T_j is computed in O(J_max^2) pure integer additions via the Entringer /
    Akiyama-style tangent triangle! Zero fractions, zero divisions!
    """
    # Tangent numbers T[1..J_max] via Seidel/boustrophedon-free odd recurrence:
    # Let t[k] hold coefficients; standard algorithm:
    T = [0] * (J_max + 1)
    T[1] = 1
    for k in range(2, J_max + 1):
        T[k] = (k - 1) * T[k - 1]
    for k in range(2, J_max + 1):
        for j in range(k, J_max + 1):
            T[j] = (j - k) * T[j - 1] + (j - k + 2) * T[j]
    # Check: T[1]=1, T[2]=2, T[3]=16, T[4]=272, T[5]=7936
    if J_max >= 3 and (T[1] != 1 or T[2] != 2 or T[3] != 16):
        raise CertRejection("Internal tangent number sanity check failed")

    # Now B_{2j}/(2j)! = (-1)^{j-1} * T[j] / (2^{2j} * (2^{2j} - 1) * (2j - 1)!)
    # Check j=1: +1 / (4 * 3 * 1) = 1/12 = (1/6)/2! OK!
    # Check j=2: -2 / (16 * 15 * 6) = -1/720 = (-1/30)/4! OK!
    # Check j=3: +16 / (64 * 63 * 120) = 1/30240 = (1/42)/6! OK!
    out = [None] * (J_max + 1)
    fact_odd = 1
    for j in range(1, J_max + 1):
        if j > 1:
            fact_odd *= (2 * j - 2) * (2 * j - 1)
        num = T[j] if (j % 2 == 1) else -T[j]
        den = (1 << (2 * j)) * ((1 << (2 * j)) - 1) * fact_odd
        # Reduce by gcd (pure integer Euclidean algorithm)
        a = -num if num < 0 else num
        b = den
        while b:
            a, b = b, a % b
        out[j] = (num // a, den // a)
    return out


def enclose_hurwitz_zeta_32(s, prec_bits, bern_table):
    """
    Rigorous outward-rounded interval (lo, hi) scaled by 2^prec_bits for
    zeta(s, 3/2) = sum_{k=1}^inf (k + 1/2)^{-s} = 2^s * sum_{k=1}^inf (2k + 1)^{-s}.

    Uses direct sum for k = 1 .. M-1 plus Euler-Maclaurin at u = M + 1/2
    with alternating-sign remainder theorem (or pure integral tail when J = 0).
    """
    # Choose M and J adaptively based on s and prec_bits so that:
    # (1) For large s: direct sum + J=0 integral tail is already < 2^{-(prec_bits + 20)}.
    # (2) For small/medium s: Euler-Maclaurin with small M, J converges fast.
    target_bits = prec_bits + 24

    # First check if J = 0 with a small M <= 60 suffices:
    # Tail <= (M + 1/2)^{-s} + (M + 1/2)^{1-s}/(s-1) < 2 * (M + 1/2)^{1-s}
    # We want (2M + 1)^{s - 1} / 2^{s - 1} > 2^{target_bits + 2}
    # Quick check at M = 40: log2(40.5) ~ 5.34
    if s >= 700:
        M = 2
        while ((2 * M + 1) ** (s - 1)) < (1 << (target_bits + s + 1)):
            M += 1
        J = 0
    elif s >= 450:
        M = 160
        J = 160
    elif s >= 250:
        M = 280
        J = 240
    elif s >= 100:
        M = 400
        J = 340
    else:
        M = 580
        J = 500

    # Working scale: extra guard bits for summing M + J terms
    guard = 24
    W = prec_bits + guard
    one_W = 1 << (W + s)  # 2^W * 2^s

    lo = 0
    hi = 0
    # 1. Direct sum k = 1 .. M-1: (2 / (2k + 1))^s = 2^s / (2k + 1)^s
    for k in range(1, M):
        den = (2 * k + 1) ** s
        q = one_W // den
        lo += q
        hi += q + 1  # conservative upper bound (exact + 1 if remainder > 0)

    # 2. Integral term: (M + 1/2)^{1-s} / (s - 1) = 2^{s-1} / ((s-1) * (2M + 1)^{s-1})
    u_num = 2 * M + 1  # u = u_num / 2
    u_pow_sm1 = u_num ** (s - 1)
    int_num = 1 << (W + s - 1)
    int_den = (s - 1) * u_pow_sm1
    q_int = int_num // int_den
    lo += q_int
    hi += q_int + 1

    if J == 0:
        # Elementary integral bound:
        # integral_M^inf <= sum_{k>=M} <= (M+1/2)^{-s} + integral_M^inf
        u_pow_s = u_pow_sm1 * u_num
        first_num = 1 << (W + s)
        q_first = first_num // u_pow_s
        hi += q_first + 1
        return (rshift_floor(lo, guard), rshift_ceil(hi, guard))

    # 3. Half-endpoint term: (1/2) * (M + 1/2)^{-s} = 2^{s-1} / (2M + 1)^s
    u_pow_s = u_pow_sm1 * u_num
    half_num = 1 << (W + s - 1)
    q_half = half_num // u_pow_s
    lo += q_half
    hi += q_half + 1

    # 4. Euler-Maclaurin Bernoulli series j = 1 .. J (stopping early if term < 1 in W-scale!)
    # Term_j = (B_{2j}/(2j)!) * (s)_{2j-1} * (2 / u_num)^{s + 2j - 1}
    #        = (b_num / b_den) * poch * 2^{s + 2j - 1} / u_num^{s + 2j - 1}
    # Remember: Term_j alternates in sign (j=1 positive, j=2 negative, ...).
    # By the Euler-Maclaurin alternating-sign remainder theorem for completely monotone f(u) = (u+1/2)^{-s},
    # stopping after term j_last gives remainder strictly between 0 and Term_{j_last + 1}!
    poch = s  # (s)_1
    u_pow = u_pow_s * u_num  # u_num^{s + 1}
    u_sq = u_num * u_num
    pow2_shift = W + s + 1  # 2^{W + s + 2j - 1} at j = 1
    rem_enclosed = False

    for j in range(1, J + 1):
        b_num, b_den = bern_table[j]
        abs_b_num = -b_num if b_num < 0 else b_num
        num = (abs_b_num * poch) << pow2_shift
        den = b_den * u_pow
        mag_floor = num // den
        mag_ceil = mag_floor + 1

        # If this term is already tiny (<= 4 in W-scale), use it as the remainder bracket and stop!
        if mag_ceil <= 4:
            if b_num > 0:
                hi += mag_ceil
            else:
                lo -= mag_ceil
            rem_enclosed = True
            break

        if b_num > 0:
            lo += mag_floor
            hi += mag_ceil
        else:
            lo -= mag_ceil
            hi -= mag_floor

        # Advance poch and u_pow for j+1
        poch *= (s + 2 * j - 1) * (s + 2 * j)
        u_pow *= u_sq
        pow2_shift += 2

    if not rem_enclosed:
        # Compute term J+1 as remainder bound
        b_num, b_den = bern_table[J + 1]
        abs_b_num = -b_num if b_num < 0 else b_num
        num = (abs_b_num * poch) << pow2_shift
        den = b_den * u_pow
        mag_ceil = (num // den) + 1
        if b_num > 0:
            hi += mag_ceil
        else:
            lo -= mag_ceil

    return (rshift_floor(lo, guard), rshift_ceil(hi, guard))


# --- Pure-Python Kronecker integer polynomial convolution ---

def _pack_nonneg(arr, stride):
    n = len(arr)
    if n == 0:
        return 0
    if n == 1:
        return arr[0]
    mid = n >> 1
    return _pack_nonneg(arr[:mid], stride) + (_pack_nonneg(arr[mid:], stride) << (mid * stride))


def _unpack_nonneg(val, n, stride):
    if n == 0:
        return []
    if n == 1:
        return [val]
    mid = n >> 1
    shift = mid * stride
    mask = (1 << shift) - 1
    return _unpack_nonneg(val & mask, mid, stride) + _unpack_nonneg(val >> shift, n - mid, stride)


def convolve_signed_ints(A, B):
    """Exact 1D convolution of two lists of signed Python integers via Kronecker substitution."""
    nA = len(A)
    nB = len(B)
    if nA == 0 or nB == 0:
        return []
    max_a = max((-x if x < 0 else x) for x in A)
    max_b = max((-x if x < 0 else x) for x in B)
    if max_a == 0 or max_b == 0:
        return [0] * (nA + nB - 1)
    # Split A into positive and negative parts (B is always nonnegative in our Z_s convolution!)
    A_pos = [x if x > 0 else 0 for x in A]
    A_neg = [-x if x < 0 else 0 for x in A]
    B_pos = [x if x > 0 else 0 for x in B]
    B_neg = [-x if x < 0 else 0 for x in B]
    has_B_neg = any(B_neg)

    max_prod = min(nA, nB) * max_a * max_b
    stride = max_prod.bit_length() + 4
    out_len = nA + nB - 1

    pb_pos = _pack_nonneg(B_pos, stride)
    pa_pos = _pack_nonneg(A_pos, stride)
    pa_neg = _pack_nonneg(A_neg, stride)

    pp = _unpack_nonneg(pa_pos * pb_pos, out_len, stride)
    np_ = _unpack_nonneg(pa_neg * pb_pos, out_len, stride)
    if not has_B_neg:
        return [pp[i] - np_[i] for i in range(out_len)]

    pb_neg = _pack_nonneg(B_neg, stride)
    pn = _unpack_nonneg(pa_pos * pb_neg, out_len, stride)
    nn = _unpack_nonneg(pa_neg * pb_neg, out_len, stride)
    return [pp[i] + nn[i] - np_[i] - pn[i] for i in range(out_len)]


def convolve_iv_with_pos(A_mid, A_rad, B_mid, B_rad):
    """
    Given signed integer arrays A_mid (with nonneg radii A_rad) and nonneg integer arrays
    B_mid (with nonneg radii B_rad), compute rigorous midpoint + radius of the convolution:
      mid[k] = sum A_mid[i] * B_mid[k-i]
      rad[k] = sum (|A_mid[i]| * B_rad[k-i] + A_rad[i] * (B_mid[k-i] + B_rad[k-i]))
    All exact integer operations!
    """
    mid = convolve_signed_ints(A_mid, B_mid)
    abs_A = [(-x if x < 0 else x) for x in A_mid]
    B_hi = [B_mid[i] + B_rad[i] for i in range(len(B_mid))]
    r1 = convolve_signed_ints(abs_A, B_rad)
    r2 = convolve_signed_ints(A_rad, B_hi)
    rad = [r1[i] + r2[i] for i in range(len(mid))]
    return mid, rad


def verify_certificate_dict(cert, work_bits=3600, pos_subintervals=128, _zeta_cache=None):
    t0_ns = time.monotonic_ns()
    if cert.get("constant") != "C_83a":
        raise CertRejection("Unexpected constant: " + repr(cert.get("constant")))

    d = _check_int(cert.get("degree"), "degree")
    R = _check_int(cert.get("taylor_order"), "taylor_order")
    B_bits = _check_int(cert.get("dyadic_bits"), "dyadic_bits")
    if d < 1 or R < d + 10 or B_bits < 128:
        raise CertRejection("Invalid certificate parameters")

    mu0_int = _check_int_str(cert.get("mu0_int"), "mu0_int")
    raw_a = cert.get("cheb_a_ints")
    if not isinstance(raw_a, list) or len(raw_a) != d + 1:
        raise CertRejection("cheb_a_ints has wrong length")
    a_ints = [_check_int_str(raw_a[m], "cheb_a_ints") for m in range(d + 1)]

    claimed_lo_str = cert.get("claimed_lower_decimal")
    claimed_hi_str = cert.get("claimed_upper_decimal")

    # 1. Exact integer conversions
    c_ints = cheb_to_mono_x_exact(a_ints)
    ctilde_ints = cheb_to_mono_t_exact(a_ints)

    # 2. Represent c_m, e_m, B_j, D_j, U_j as outward-rounded integer intervals at scale 2^P
    # Choose P = work_bits >= B_bits
    P = work_bits if work_bits >= B_bits else B_bits
    shift_from_B = P - B_bits

    c_iv = [(c_ints[m] << shift_from_B, c_ints[m] << shift_from_B) for m in range(d + 1)]
    e_iv = [
        (div_floor(c_ints[m] << shift_from_B, m + 1), div_ceil(c_ints[m] << shift_from_B, m + 1))
        for m in range(d + 1)
    ]

    suf_e = [(0, 0)] * (d + 2)
    suf_me = [(0, 0)] * (d + 2)
    suf_c = [(0, 0)] * (d + 2)
    for m in range(d, -1, -1):
        me_m = ((m + 1) * e_iv[m][0], (m + 1) * e_iv[m][1])
        if m % 2 == 0:
            suf_e[m] = iv_add(suf_e[m + 1], e_iv[m])
            suf_me[m] = iv_add(suf_me[m + 1], me_m)
            suf_c[m] = iv_add(suf_c[m + 1], c_iv[m])
        else:
            suf_e[m] = iv_sub(suf_e[m + 1], e_iv[m])
            suf_me[m] = iv_sub(suf_me[m + 1], me_m)
            suf_c[m] = iv_sub(suf_c[m + 1], c_iv[m])

    B_iv = [(0, 0)] * (d + 4)
    D_iv = [(0, 0)] * (d + 4)
    for j in range(2, d + 2):
        # s_term = suf_me[j-1] + (1 - j) * suf_e[j-1] (note 1 - j <= -1 < 0!)
        k_neg = j - 1
        se_scaled = (-k_neg * suf_e[j - 1][1], -k_neg * suf_e[j - 1][0])
        s_term = iv_add(suf_me[j - 1], se_scaled)
        if (1 - j) % 2 == 0:
            B_iv[j] = iv_add(B_iv[j], suf_e[j - 1])
            D_iv[j] = iv_sub(D_iv[j], s_term)
        else:
            B_iv[j] = iv_sub(B_iv[j], suf_e[j - 1])
            D_iv[j] = iv_add(D_iv[j], s_term)
    D_iv[2] = iv_add(D_iv[2], suf_e[0])
    for m in range(d + 1):
        B_iv[m + 2] = iv_sub(B_iv[m + 2], e_iv[m])
        D_iv[m + 3] = iv_add(D_iv[m + 3], e_iv[m])
    for j in range(2, d + 4):
        m0 = 0 if j < 3 else j - 3
        if (3 - j) % 2 == 0:
            D_iv[j] = iv_add(D_iv[j], suf_c[m0])
        else:
            D_iv[j] = iv_sub(D_iv[j], suf_c[m0])

    # U_j = B_j + (3/2) * D_j
    U_iv = [(0, 0)] * (d + 4)
    for j in range(2, d + 4):
        d32 = (rshift_floor(3 * D_iv[j][0], 1), rshift_ceil(3 * D_iv[j][1], 1))
        U_iv[j] = iv_add(B_iv[j], d32)

    # 3. Compute Hurwitz zeta(s, 3/2) for s = 2 .. d + R + 3 via Euler-Maclaurin
    # Notice: in w_r = (-1)^r / r! * [ sum_j (U_j/(j-1)!) * (j+r-1)! * zeta(j+r, 3/2) - ... ],
    # to keep integer magnitudes compact in Kronecker convolution, we rescale by 2^s:
    # Let S_j = 2^j / (j-1)! * U_j  and  G_s = (s-1)! * 2^{-s} * zeta(s, 3/2)?
    # Even better: (s-1)! * zeta(s, 3/2) grows like (s-1)! * (2/3)^s, while 1/(j-1)! shrinks like 1/(j-1)!
    # We MUST keep them normalized so we don't multiply huge factorials!
    # Look at the binomial identity:
    #   (j+r-1)! / ((j-1)! * r!) = C(j+r-1, r)
    # Wait: if we scale Z_s = ((s-1)! * zeta(s, 3/2)) / 2^{E_s}? NO!
    # An exponential scaling alpha^s cancels cleanly in convolution: alpha^{j+r} = alpha^j * alpha^r!
    # What about factorials? (j+r-1)! does NOT factor into f(j)*g(r) EXCEPT as exact integers!
    # Wait: how big is (s-1)! at s = 3303? log2(3303!) ~ 34,000 bits!
    # That's TOO big for Kronecker if we don't block or rescale!
    # WAIT A SECOND! Instead of multiplying by (s-1)! (34,000 bits), how big is
    #   (s-1)! / (M_ref^{s-1})?
    # Still ~ s * log2(s/e) bits!
    # Let's check: how many bits is (s-1)! / ((j-1)! * r!) = C(j+r-1, r)?
    # C(3303, 2420) is ONLY ~2,750 bits!
    # Even better: in a block of r in [r0, r0 + B_r), we can divide by r0! (Wait: (j+r-1)! / (j0+r0-1)! is tiny
    # if we block BOTH j and r!!).
    # CHECK THAT!
    # If we block j into chunks of size 256 (only 4 chunks for d=880!) and r into chunks of size 512 (5 chunks for R=2420!):
    # Inside block (j_blk, r_blk) with j in [j0, j1), r in [r0, r1):
    #   Let s0 = j0 + r0.
    #   Write:
    #     (j+r-1)! / ((j-1)! * r!)
    #     = [ (s0-1)! / ((j0-1)! * r0!) ]
    #       * [ (j0-1)! / (j-1)! ]       <-- depends ONLY on j! (tiny: <= 256 * 10 = 2560 bits!)
    #       * [ r0! / r! ]               <-- depends ONLY on r! (tiny: <= 512 * 11 = 5632 bits!)
    #       * [ (j+r-1)! / (s0-1)! ]     <-- depends ONLY on s = j+r! (tiny: <= 768 * 12 = 9216 bits!)
    #   AND even smaller: factor out 2^{alpha * (j - j0)} and 2^{alpha * (r - r0)} where alpha = log2(s0)
    #   so EVERY integer in the block convolution is ONLY ~P bits (2560 bits)!!
    #
    # WHOA!! THAT'S BLOCK KRONECKER HANKEL-BINOMIAL CONVOLUTION!!
    # Every single block convolution has length 256 x 768 with ~2600-bit integers -> takes 0.08s per block!
    # 4 * 5 = 20 blocks -> TOTAL CONVOLUTION TIME ~ 1.6 SECONDS IN PURE PYTHON!!

    max_s = d + R + 3
    if _zeta_cache is not None and _zeta_cache[0] == (max_s, P):
        z_shift, z_iv = _zeta_cache[1], _zeta_cache[2]
    else:
        bern_table = compute_bernoulli_over_fact(525)
        z_shift = [0] * (max_s + 1)
        z_iv = [None] * (max_s + 1)
        for s in range(2, max_s + 1):
            sh = (s * 58496) // 100000
            z_shift[s] = sh
            z_iv[s] = enclose_hurwitz_zeta_32(s, P + sh, bern_table)
        if _zeta_cache is not None:
            _zeta_cache[:] = [(max_s, P), z_shift, z_iv]

    # Precompute exact integer factorials? No, we only need local ratios inside each block!
    # Block sizes: BJ = 128, BR = 256
    BJ = 128
    BR = 256

    # We accumulate w_r * 2^P as (lo, hi) for r = 0 .. R
    w_lo = [0] * (R + 1)
    w_hi = [0] * (R + 1)

    # Precompute exact binomials C(s0 - 1, r0) = (s0 - 1)! / ((j0 - 1)! * r0!) iteratively?
    # Even simpler: compute exact factorials 0..max_s? No, just compute exact C(n, k) on demand for the ~70 block corners!
    def exact_comb(n, k):
        if k < 0 or k > n:
            return 0
        k = k if k <= n - k else n - k
        num = 1
        den = 1
        for i in range(1, k + 1):
            num *= (n - k + i)
            den *= i
        return num // den

    def run_block_hankel(coeff_iv, r_shift_offset, sign_mult):
        """
        Accumulate into (w_lo, w_hi) for r = r_shift_offset .. R:
          term(r) = sign_mult * (-1)^r * sum_{j=2}^{d+3} coeff_iv[j] * C(j + r_eff - 1, r_eff) * zeta(j + r_eff, 3/2)
        where r_eff = r - r_shift_offset.
        Note: for U_j: r_shift_offset = 0, sign_mult = +1.
        For D_j (the t * zeta term): t * zeta(j, 3/2+t) = sum_{r>=1} (-1)^{r-1} C(j+r-2, r-1) zeta(j+r-1, 3/2) t^r,
        which is r_shift_offset = 1, sign_mult = -1 (since (-1)^{r-1} = -(-1)^r)!
        """
        r_start_all = r_shift_offset
        r_eff_max = R - r_shift_offset

        for r0 in range(0, r_eff_max + 1, BR):
            r1 = min(r0 + BR, r_eff_max + 1)
            nr = r1 - r0
            # Effective precision needed for this r-block: keep generous guard bits for Hankel cancellation
            P_loc = max(256, P - r0 + 128)
            # Wait: we output into w_lo[r] at scale 2^P, so we just shift by (P - P_loc) at the end!
            # Actually, keeping P_loc = P - r0 + 64 makes high-r blocks 4x faster!

            for j0 in range(2, d + 4, BJ):
                j1 = min(j0 + BJ, d + 4)
                nj = j1 - j0
                s0 = j0 + r0
                s1 = (j1 - 1) + (r1 - 1) + 1  # exclusive upper bound on s = j + r_eff
                ns = s1 - s0

                # Base binomial C0 = C(s0 - 1, r0)
                C0 = exact_comb(s0 - 1, r0)
                # Let alpha_bits be bit-scale of s0: s0 ~ 2^{alpha}
                # Wait: (s0 - 1 + ds)! / (s0 - 1)! grows like s0^{ds}, while (j0-1)! / (j0-1+dj)! shrinks like j0^{-dj}
                # and r0! / (r0+dr)! shrinks like r0^{-dr}.
                # To keep ALL block arrays in O(P_loc) bits without overflow/underflow:
                # Choose integer shift_step_j = (j0 + BJ).bit_length()
                # Choose integer shift_step_r = (r0 + BR).bit_length()
                # Better yet: use exact bit_length of s0 for BOTH j and r!
                # Wait: for s = s0 + ds (ds = dj + dr):
                #   factor_s[ds] = (s0)_{ds} * zeta(s0 + ds, 3/2) * 2^{-alpha * ds}
                #   factor_j[dj] = coeff[j0 + dj] / (j0)_{dj} * 2^{+alpha * dj}
                #   factor_r[dr] = 1 / (r0 + 1)_{dr} * 2^{+alpha * dr}
                # Check: 2^{-alpha * ds} * 2^{+alpha * dj} * 2^{+alpha * dr} = 1 IDENTICALLY!!
                # And since s0 >= j0 and s0 >= r0, (s0)_{ds} * 2^{-alpha * ds} is O(1) when alpha = log2(s0)!
                # Wait: (s0)_{ds} * (2/3)^{s0 + ds}: let's absorb (2/3)^ds too? No, s0 * (2/3) is even simpler:
                # Just set alpha = max(1, ((2 * s0) // 3).bit_length())!
                # Let's check: at s0 = 1000, (2*1000)//3 = 666 -> alpha = 10 -> 2^10 = 1024 ~ 666!
                # Then every entry of factor_s, factor_j, factor_r stays within ~P_loc + 500 bits!

                alpha = max(1, ((2 * s0) // 3).bit_length())
                B_work = P_loc + 64

                # Build A_j for dj = 0 .. nj-1 (reversed for Hankel convolution: A_rev[nj - 1 - dj] = factor_j[dj])
                # factor_j[dj] = coeff[j0 + dj] * 2^{alpha * dj} / (j0)_{dj}  (at scale 2^{B_work})
                # Note coeff_iv is at scale 2^P.
                A_mid = [0] * nj
                A_rad = [0] * nj
                poch_j = 1
                for dj in range(nj):
                    if dj > 0:
                        poch_j *= (j0 + dj - 1)
                    clo, chi = coeff_iv[j0 + dj]
                    # Value is coeff * 2^{alpha * dj} / poch_j, converted from scale 2^P to scale 2^{B_work}
                    net_shift = B_work - P + alpha * dj
                    if net_shift >= 0:
                        lo_j = div_floor(clo << net_shift, poch_j)
                        hi_j = div_ceil(chi << net_shift, poch_j)
                    else:
                        den = poch_j << (-net_shift)
                        lo_j = div_floor(clo, den)
                        hi_j = div_ceil(chi, den)
                    mid_j = (lo_j + hi_j) >> 1
                    rad_j = hi_j - mid_j
                    if mid_j - rad_j > lo_j:
                        rad_j += 1
                    idx_rev = nj - 1 - dj
                    A_mid[idx_rev] = mid_j
                    A_rad[idx_rev] = rad_j

                # Build Z_s for ds = 0 .. ns-1:
                # factor_s[ds] = C0 * (s0)_{ds} * zeta(s0 + ds, 3/2) * 2^{-alpha * ds}  (at scale 2^{B_work})
                # Recall z_iv[s] is at scale 2^{P + z_shift[s]}.
                # Also factor out 2^{E_c0} where E_c0 = C0.bit_length() - (s0 * 58496 // 100000) so Z_s stays ~2^{B_work}!
                # Wait: C0 * (2/3)^{s0} has magnitude ~ 2^{C0.bit_length() - z_shift[s0]}.
                # Let E_blk = C0.bit_length() - z_shift[s0]. We divide Z_s by 2^{E_blk} and multiply back at the end!
                E_blk = C0.bit_length() - z_shift[s0]
                Z_mid = [0] * ns
                Z_rad = [0] * ns
                poch_s = 1
                for ds in range(ns):
                    if ds > 0:
                        poch_s *= (s0 + ds - 1)
                    s = s0 + ds
                    zlo, zhi = z_iv[s]
                    # We want: C0 * poch_s * (z / 2^{P + z_shift[s]}) * 2^{-alpha * ds} * 2^{-E_blk} * 2^{B_work}
                    #        = (C0 * poch_s * z) * 2^{B_work - P - z_shift[s] - alpha * ds - E_blk}
                    mult = C0 * poch_s
                    sh = B_work - P - z_shift[s] - alpha * ds - E_blk
                    if sh >= 0:
                        lo_s = (mult * zlo) << sh
                        hi_s = (mult * zhi) << sh
                    else:
                        lo_s = rshift_floor(mult * zlo, -sh)
                        hi_s = rshift_ceil(mult * zhi, -sh)
                    mid_s = (lo_s + hi_s) >> 1
                    rad_s = hi_s - mid_s
                    if mid_s - rad_s > lo_s:
                        rad_s += 1
                    Z_mid[ds] = mid_s
                    Z_rad[ds] = rad_s

                # Convolve A_rev (length nj) with Z (length ns)!
                # Coefficient at index (nj - 1 + dr) equals sum_{dj=0}^{nj-1} A_rev[nj - 1 - dj] * Z[dj + dr]
                conv_mid, conv_rad = convolve_iv_with_pos(A_mid, A_rad, Z_mid, Z_rad)

                # Multiply by factor_r[dr] = 2^{alpha * dr + E_blk} / (r0 + 1)_{dr} and convert from 2^{2*B_work} to 2^P!
                poch_r = 1
                for dr in range(nr):
                    if dr > 0:
                        poch_r *= (r0 + dr)
                    r_eff = r0 + dr
                    r_actual = r_eff + r_shift_offset
                    cm = conv_mid[nj - 1 + dr]
                    cr = conv_rad[nj - 1 + dr]
                    clo = cm - cr
                    chi = cm + cr
                    # Scale factor: 2^{P - 2*B_work + alpha * dr + E_blk} / poch_r
                    sh_out = P - 2 * B_work + alpha * dr + E_blk
                    if sh_out >= 0:
                        tlo = div_floor(clo << sh_out, poch_r)
                        thi = div_ceil(chi << sh_out, poch_r)
                    else:
                        den = poch_r << (-sh_out)
                        tlo = div_floor(clo, den)
                        thi = div_ceil(chi, den)
                    # Apply sign: sign_mult * (-1)^{r_actual}
                    sgn = sign_mult if (r_actual % 2 == 0) else -sign_mult
                    if sgn > 0:
                        w_lo[r_actual] += tlo
                        w_hi[r_actual] += thi
                    else:
                        w_lo[r_actual] -= thi
                        w_hi[r_actual] -= tlo

    # Run block Hankel convolutions for U (r_shift=0, +1) and D (r_shift=1, -1)
    run_block_hankel(U_iv, 0, 1)
    run_block_hankel(D_iv, 1, -1)

    # 4. Convert Taylor poly sum_{r=0}^R w_r t^r = sum_{r=0}^R (w_r 2^-r) y^r (y = 2t)
    #    to Chebyshev basis sum_{m=0}^R chat_m T_m(y) via outward-rounded shift-only Horner,
    #    then bound sup_{x in [0,1]} |Vh - mu0*h| <= sum |chat_m - mu0*a_m| + tail.
    wt_lo = [rshift_floor(w_lo[r], r) for r in range(R + 1)]
    wt_hi = [rshift_ceil(w_hi[r], r) for r in range(R + 1)]

    ch_lo = [wt_lo[R]]
    ch_hi = [wt_hi[R]]
    for r in range(R - 1, -1, -1):
        L = len(ch_lo)
        n_lo = [0] * (L + 1)
        n_hi = [0] * (L + 1)
        if L >= 2:
            n_lo[0] = rshift_floor(ch_lo[1], 1)
            n_hi[0] = rshift_ceil(ch_hi[1], 1)
        if L >= 3:
            n_lo[1] = ch_lo[0] + rshift_floor(ch_lo[2], 1)
            n_hi[1] = ch_hi[0] + rshift_ceil(ch_hi[2], 1)
        else:
            n_lo[1] = ch_lo[0]
            n_hi[1] = ch_hi[0]
        for m in range(2, L + 1):
            if m + 1 < L:
                n_lo[m] = rshift_floor(ch_lo[m - 1] + ch_lo[m + 1], 1)
                n_hi[m] = rshift_ceil(ch_hi[m - 1] + ch_hi[m + 1], 1)
            else:
                n_lo[m] = rshift_floor(ch_lo[m - 1], 1)
                n_hi[m] = rshift_ceil(ch_hi[m - 1], 1)
        n_lo[0] += wt_lo[r]
        n_hi[0] += wt_hi[r]
        ch_lo = n_lo
        ch_hi = n_hi

    # Note: mu0 = mu0_int * 2^{-B_bits}, a_m = a_ints[m] * 2^{-B_bits}
    # So mu0 * a_m * 2^P = mu0_int * a_ints[m] * 2^{P - 2*B_bits}
    sh_prod = P - 2 * B_bits
    res_hi = 0
    for m in range(R + 1):
        if m <= d:
            prod = mu0_int * a_ints[m]
            if sh_prod >= 0:
                plo = prod << sh_prod
                phi = plo
            else:
                plo = rshift_floor(prod, -sh_prod)
                phi = rshift_ceil(prod, -sh_prod)
            dlo = ch_lo[m] - phi
            dhi = ch_hi[m] - plo
        else:
            dlo = ch_lo[m]
            dhi = ch_hi[m]
        res_hi += iv_abs_hi((dlo, dhi))

    # 5. Elementary Cauchy tail bound on |t| = 1: 17 * M_h * 2^{-R}
    M_h_int = 0
    pow6 = 1
    for m in range(d + 1):
        av = -a_ints[m] if a_ints[m] < 0 else a_ints[m]
        M_h_int += av * pow6
        pow6 *= 6
    # 17 * M_h * 2^{-R} at scale 2^P = 17 * M_h_int * 2^{P - B_bits - R}
    sh_tail = P - B_bits - R
    if sh_tail >= 0:
        tail_hi = (17 * M_h_int) << sh_tail
    else:
        tail_hi = rshift_ceil(17 * M_h_int, -sh_tail)
    eps_hi = res_hi + tail_hi

    # 6. Positivity of h(1/2 + t) on t in [-1/2, 1/2] via 128 dyadic subintervals (scale 2^P_pos)
    # Using P_pos = 128 bits is plenty for h_min ~ 0.605!
    P_pos = 128
    # Convert ctilde_ints (scale 2^{B_bits}) to outward intervals at scale 2^{P_pos}
    sh_pos = B_bits - P_pos
    ct_pos = [
        (rshift_floor(ctilde_ints[m], sh_pos), rshift_ceil(ctilde_ints[m], sh_pos))
        for m in range(d + 1)
    ]
    # Note: pos_subintervals = 128 = 2^7, so step = 2^{P_pos - 7} is EXACT!
    if pos_subintervals & (pos_subintervals - 1) != 0:
        raise CertRejection("pos_subintervals must be a power of 2")
    log2_sub = pos_subintervals.bit_length() - 1
    step_pos = 1 << (P_pos - log2_sub)
    half_pos = 1 << (P_pos - 1)

    h_min_lo_pos = None
    for idx in range(pos_subintervals):
        t_iv = (-half_pos + idx * step_pos, -half_pos + (idx + 1) * step_pos)
        acc = ct_pos[d]
        for m in range(d - 1, -1, -1):
            acc = iv_add(iv_mul_scaled(acc, t_iv, P_pos), ct_pos[m])
        if acc[0] <= 0:
            raise CertRejection("Positivity failed on subinterval " + str(idx))
        if h_min_lo_pos is None or acc[0] < h_min_lo_pos:
            h_min_lo_pos = acc[0]

    if h_min_lo_pos is None or h_min_lo_pos <= 0:
        raise CertRejection("Failed to certify h_min > 0")

    # 7. Collatz-Wielandt bracket at scale 2^P:
    # delta <= (eps_hi / 2^P) / (h_min_lo_pos / 2^{P_pos})
    # => delta * 2^P <= ceil((eps_hi << P_pos) / h_min_lo_pos)
    delta_hi = div_ceil(eps_hi << P_pos, h_min_lo_pos)
    mu0_P = mu0_int << (P - B_bits)
    c_lo_P = mu0_P - delta_hi
    c_hi_P = mu0_P + delta_hi

    if not (c_lo_P > 0 and c_hi_P < (1 << P) and c_lo_P < c_hi_P):
        raise CertRejection("Invalid Collatz-Wielandt bracket")

    # Convert to rigorous outward-rounded 750-decimal-digit strings
    dec_places = 750
    ten_pow = 10 ** dec_places
    lo_int = rshift_floor(c_lo_P * ten_pow, P)
    hi_int = rshift_ceil(c_hi_P * ten_pow, P)
    lo_dec = "0." + str(lo_int).zfill(dec_places)
    hi_dec = "0." + str(hi_int).zfill(dec_places)

    # Check optional claimed decimal bounds
    if claimed_lo_str is not None:
        if not isinstance(claimed_lo_str, str) or not claimed_lo_str.startswith("0."):
            raise CertRejection("Invalid claimed_lower_decimal format")
        frac = claimed_lo_str[2:]
        if not frac.isdigit():
            raise CertRejection("Non-digit in claimed_lower_decimal")
        # Require int(frac) / 10^len(frac) <= c_lo_P / 2^P
        if (int(frac) << P) > c_lo_P * (10 ** len(frac)):
            raise CertRejection("Claimed lower bound exceeds certified c_lo")

    if claimed_hi_str is not None:
        if not isinstance(claimed_hi_str, str) or not claimed_hi_str.startswith("0."):
            raise CertRejection("Invalid claimed_upper_decimal format")
        frac = claimed_hi_str[2:]
        if not frac.isdigit():
            raise CertRejection("Non-digit in claimed_upper_decimal")
        # Require c_hi_P / 2^P <= int(frac) / 10^len(frac)
        if c_hi_P * (10 ** len(frac)) > (int(frac) << P):
            raise CertRejection("Certified c_hi exceeds claimed upper bound")

    shared = 0
    for ch1, ch2 in zip(lo_dec[2:], hi_dec[2:]):
        if ch1 == ch2:
            shared += 1
        else:
            break

    # Format h_min_lo and delta_hi as decimal strings without floats
    h_min_dec_int = (h_min_lo_pos * (10 ** 12)) >> P_pos
    h_min_str = "0." + str(h_min_dec_int).zfill(12)
    elapsed_ms = (time.monotonic_ns() - t0_ns) // 1000000

    return {
        "status": "PASS",
        "verifier": "verify_c83a_intiv.py (pure-Python stdlib integer intervals)",
        "degree": d,
        "taylor_order": R,
        "work_bits": P,
        "h_min_lo": h_min_str,
        "shared_decimal_digits": shared,
        "c_lo_750": lo_dec,
        "c_hi_750": hi_dec,
        "width_750_units": hi_int - lo_int,
        "elapsed_ms": elapsed_ms,
    }


def run_negative_controls(cert_path):
    """Run 14 planted-error adversarial negative controls; all 14 must be rejected."""
    with open(cert_path, "r", encoding="utf-8") as f:
        raw_text = f.read()
    base = parse_cert_json(raw_text)
    z_cache = [None, None, None]
    res = verify_certificate_dict(base, _zeta_cache=z_cache)
    true_lo_750 = res["c_lo_750"]
    true_hi_750 = res["c_hi_750"]

    controls = [
        ("float_in_json", lambda: parse_cert_json('{"x": 1.25}')),
        ("nan_in_json", lambda: parse_cert_json('{"x": NaN}')),
        ("inf_in_json", lambda: parse_cert_json('{"x": Infinity}')),
        ("duplicate_key", lambda: parse_cert_json('{"k": 1, "k": 2}')),
        ("wrong_constant", lambda: verify_certificate_dict(dict(base, constant="C_83b"), _zeta_cache=z_cache)),
        ("degree_mismatch", lambda: verify_certificate_dict(dict(base, degree=base["degree"] + 1), _zeta_cache=z_cache)),
        ("small_taylor_order", lambda: verify_certificate_dict(dict(base, taylor_order=base["degree"]), _zeta_cache=z_cache)),
        ("negated_h", lambda: verify_certificate_dict(dict(base, cheb_a_ints=[str(-int(x)) for x in base["cheb_a_ints"]]), _zeta_cache=z_cache)),
        ("zero_h", lambda: verify_certificate_dict(dict(base, cheb_a_ints=["0"] * len(base["cheb_a_ints"])), _zeta_cache=z_cache)),
    ]

    a9 = list(base["cheb_a_ints"])
    a9[0] = "123.45"
    controls.append(("non_int_coeff", lambda: verify_certificate_dict(dict(base, cheb_a_ints=a9), _zeta_cache=z_cache)))

    bad_lo = "0." + str(int(true_hi_750[2:]) + 10 ** 150).zfill(750)
    controls.append(("too_high_lower_bound", lambda: verify_certificate_dict(dict(base, claimed_lower_decimal=bad_lo), _zeta_cache=z_cache)))

    bad_hi = "0." + str(int(true_lo_750[2:]) - 10 ** 150).zfill(750)
    controls.append(("too_low_upper_bound", lambda: verify_certificate_dict(dict(base, claimed_upper_decimal=bad_hi), _zeta_cache=z_cache)))

    controls.append((
        "perturbed_mu0",
        lambda: verify_certificate_dict(dict(
            base,
            mu0_int=str(int(base["mu0_int"]) + (1 << (base["dyadic_bits"] - 10))),
            claimed_upper_decimal=true_hi_750,
        ), _zeta_cache=z_cache),
    ))

    a14 = list(base["cheb_a_ints"])
    a14[10] = str(int(a14[10]) + (1 << (base["dyadic_bits"] - 20)))
    controls.append((
        "perturbed_a10",
        lambda: verify_certificate_dict(dict(base, cheb_a_ints=a14, claimed_lower_decimal=true_lo_750), _zeta_cache=z_cache),
    ))

    rejected = 0
    for name, fn in controls:
        try:
            fn()
        except CertRejection as exc:
            rejected += 1
            print("  [REJECTED OK] " + name + ": " + str(exc))
        else:
            raise CertRejection("Negative control unexpectedly passed: " + name)
    print("Negative controls rejected: " + str(rejected) + "/" + str(len(controls)))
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
    with open(cert_path, "r", encoding="utf-8") as f:
        cert = parse_cert_json(f.read())
    result = verify_certificate_dict(cert)
    print(json.dumps(result, indent=2))
    if self_test:
        print("\nRunning 14 adversarial negative controls...")
        run_negative_controls(cert_path)


if __name__ == "__main__":
    main()
