# Certified 707-Decimal-Digit Two-Sided Enclosure for the Wirsing Constant ($C_{83a}$)

This repository contains an unconditional, computer-assisted two-sided spectral enclosure for the **Wirsing constant** $C_{83a} = |\lambda_2|$ of the Gauss-Kuzmin-Wirsing transfer operator, certifying **707 shared decimal digits** (714 decimal places per endpoint, width $807796 \cdot 10^{-714} < 8.078 \times 10^{-709}$).

This strictly improves on the previous best recorded enclosure `[Tir2026-83a-v2]` (604 shared certified decimal digits, width $159039 \cdot 10^{-610}$) by **+103 certified decimal digits** (a width reduction of more than $1.968 \times 10^{103}\times$), strictly nested inside `[Tir2026-83a-v2]` on both endpoints.

## Certified Enclosure

$$0.30366300289873265859\ldots 52328256690906493412 \;\le\; C_{83a} \;\le\; 0.30366300289873265859\ldots 52328256690907301208$$

- **Shared certified decimal digits:** 707
- **Enclosure width:** $807796 \cdot 10^{-714} \approx 8.07796 \times 10^{-709}$
- **Witness:** Degree-$880$ dyadic Chebyshev polynomial $h(x) = \sum_{m=0}^{880} a_m T_m(2x-1)$ ($B = 2460$ bits) and dyadic center $\mu_0$ for Wirsing's positive operator $V$ on $[0, 1]$, certified via Collatz-Wielandt bracketing.
- **Residual and tail bounds:**
  - $\min_{x \in [0, 1]} h(x) \ge 0.549795293293 > 0$ (128 dyadic subintervals via interval Horner)
  - Bernstein-Cauchy tail on $|t| = 1$ at Taylor order $R = 2420$: $17 M_h \cdot 2^{-2420} \le 1.712 \times 10^{-726}$
  - Chebyshev-basis residual sup-norm: $\sup_{x \in [0, 1]} |(Vh)(x) - \mu_0 h(x)| \le 2.221 \times 10^{-709}$
  - Collatz-Wielandt half-width: $\varepsilon / h_{\min} \le 4.039 \times 10^{-709}$

## Independent Verifiers

Both verifiers use completely independent arithmetic engines and algorithms, read `cert_c83a_710d.json` with strict JSON parsing (rejecting float literals, `NaN`, `Infinity`, and duplicate keys), contain zero `assert` statements (`ast.Assert == 0`), and reject **14/14** planted adversarial negative controls:

1. **`verify_c83a_arb.py`** (`python-flint` Arb, 4200-bit ball arithmetic, exact `fmpz_poly` conversions, `arb.zeta` Hurwitz zeta, `arb_poly` convolution):
   ```bash
   python3 -O verify_c83a_arb.py --self-test cert_c83a_710d.json
   ```
2. **`verify_c83a_intiv.py`** (clean-room zero-dependency pure-Python 3 stdlib under `-B -O -I -S`, `ast.Div == 0`, `0` float literals, `0` `float()` calls, `ast.Assert == 0`, independent Euler-Maclaurin Hurwitz zeta with exact integer Bernoulli numbers and alternating-sign remainder theorem, independent block-relative Kronecker integer convolution, 3600-bit outward-rounded integer intervals):
   ```bash
   python3 -B -O -I -S verify_c83a_intiv.py --self-test cert_c83a_710d.json
   ```

## Files

- `cert_c83a_710d.json`: Exact dyadic Chebyshev polynomial witness, center $\mu_0$, and claimed 714-decimal endpoints.
- `PROOF.md`: Complete self-contained mathematical proof (Wirsing's positive operator $V$, unconditional Collatz-Wielandt spectral identification, exact Hurwitz-zeta polynomial identity, elementary Cauchy tail bound on $|t| = 1$, Chebyshev-basis residual bound, and Euler-Maclaurin alternating-sign remainder).
- `verify_c83a_arb.py`: Independent `python-flint` Arb verifier + 14 negative controls.
- `verify_c83a_intiv.py`: Independent zero-dep pure-Python 3 stdlib integer-interval verifier + 14 negative controls.
- `generate_c83a_cert.py`: Progressive degree-continuation + preconditioned defect-correction generator script.
- `run_logs.txt`: Recorded execution logs, AST audit, and SHA-256 checksums.
- `LICENSE`: CC-BY-4.0.

## Author & AI Disclosure

Prepared by Ricardo Pinho (ORCID `0009-0006-2744-2599`) with AI assistance (search, dual zero-shared-code verifier implementation, mathematical write-up, and blind clean-room AI referee audit). Licensed under CC-BY-4.0.
