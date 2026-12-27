# Proof of the Certified Two-Sided Enclosure for the Wirsing Constant $C_{83a}$

## 1. Statement of the Theorem

Let $\mathcal{L}$ be the Gauss-Kuzmin-Wirsing (GKW) transfer operator acting on $C^1([0,1])$ (and on Hardy spaces $H^\infty(D(1, r))$ for $3/2 \le r < (1+\sqrt{5})/2$ and $H^2(D(1,1))$) by

$$(\mathcal{L} g)(x) = \sum_{k=1}^{\infty} \frac{1}{(x+k)^2} g\!\left(\frac{1}{x+k}\right).$$

The dominant eigenvalue of $\mathcal{L}$ is $\lambda_1 = 1$ (simple, with eigenfunction proportional to the Gauss density $(1+x)^{-1}$), and the subdominant eigenvalue $\lambda_2$ is real and negative. The Wirsing constant is $C_{83a} = |\lambda_2| = -\lambda_2$.

We certify an explicit degree-$d$ ($d = 880$) dyadic Chebyshev polynomial $h(x) = \sum_{m=0}^{d} a_m T_m(2x-1)$ and dyadic center $\mu_0$ such that on $[0, 1]$:

1. $h(x) \ge h_{\min} > 0$ for all $x \in [0, 1]$, and
2. $\sup_{x \in [0, 1]} |(Vh)(x) - \mu_0 h(x)| \le \varepsilon$,

where $V$ is Wirsing's positive operator defined below. By Collatz-Wielandt bracketing,

$$c_- := \mu_0 - \frac{\varepsilon}{h_{\min}} \;\le\; C_{83a} \;\le\; \mu_0 + \frac{\varepsilon}{h_{\min}} =: c_+.$$

Both endpoints are certified independently by two algorithmically distinct verifiers (`verify_c83a_arb.py` using 4200-bit `python-flint` Arb ball arithmetic, and `verify_c83a_intiv.py` using pure-Python 3 stdlib outward-rounded integer intervals under `python3 -B -O -I -S` with zero floats and zero `assert` statements).

---

## 2. Derivation of Wirsing's Positive Operator $V$

For $g \in C^1([0, 1])$, define $u(x) = (1+x)g(x)$ and $h(x) = -u'(x)$. Since

$$(1+x)(\mathcal{L}g)(x) = \sum_{k=1}^{\infty} \frac{1+x}{(x+k)^2} \frac{u\!\left(\frac{1}{x+k}\right)}{1 + \frac{1}{x+k}} = \sum_{k=1}^{\infty} \left(\frac{1+x}{x+k} - \frac{1+x}{x+k+1}\right) u\!\left(\frac{1}{x+k}\right),$$

summation by parts (valid because $u$ is continuous on $[0,1]$ and $(1+x)/(x+N+1) \to 0$) gives

$$(1+x)(\mathcal{L}g)(x) = u\!\left(\frac{1}{x+1}\right) - \sum_{k=1}^{\infty} \frac{1+x}{x+k+1}\left(u\!\left(\frac{1}{x+k}\right) - u\!\left(\frac{1}{x+k+1}\right)\right).$$

Differentiating termwise with respect to $x$ (justified by uniform convergence of the differentiated series on $[0,1]$), the $u'(\frac{1}{x+k})$ terms telescope:

- For $k = 1$: $-\frac{1}{(x+1)^2} + \frac{1+x}{(x+2)(x+1)^2} = -\frac{1+x}{(x+1)^3(x+2)}$.
- For $k \ge 2$: $-\frac{1+x}{(x+k)^3} + \frac{1+x}{(x+k+1)(x+k)^2} = -\frac{1+x}{(x+k)^3(x+k+1)}$.

Substituting $u'(t) = -h(t)$ and $u(\frac{1}{x+k}) - u(\frac{1}{x+k+1}) = -\int_{1/(x+k+1)}^{1/(x+k)} h(t)\,dt$ yields

$$\frac{d}{dx}\Big((1+x)(\mathcal{L}g)(x)\Big) = (Vh)(x),$$

where Wirsing's operator $V : C([0,1]) \to C([0,1])$ is defined by

$$(Vh)(x) := \sum_{k=1}^{\infty} \left[ \frac{k}{(x+k+1)^2} \int_{1/(x+k+1)}^{1/(x+k)} h(t)\,dt + \frac{1+x}{(x+k)^3(x+k+1)} h\!\left(\frac{1}{x+k}\right) \right].$$

Observe that for every $x \in [0,1]$ and every $k \ge 1$, both $\frac{k}{(x+k+1)^2} > 0$ and $\frac{1+x}{(x+k)^3(x+k+1)} > 0$, and $\frac{1}{x+k+1} < \frac{1}{x+k}$. Thus $V$ is a positive bounded linear operator on $C([0,1])$: if $h \ge 0$ on $[0,1]$, then $(Vh)(x) \ge 0$ on $[0,1]$.

Moreover, if $\mathcal{L}g = \lambda g$, then $Vh = \frac{d}{dx}((1+x)\lambda g) = \lambda u' = -\lambda h$.

---

## 3. Unconditional Collatz-Wielandt Spectral Bracketing on $H^\infty(D(1, 3/2))$

Let $D := D(1, 3/2) = \{z \in \mathbb{C} : |z - 1| < 3/2\}$, which contains $[0, 1]$ and satisfies $\operatorname{dist}(-1, \overline{D}) = 1/2 > 0$. We work on the Banach space $H^\infty(D)$ of bounded holomorphic functions on $D$ (and note that the same nonzero spectrum holds on $H^\infty(D(1, r))$ for $3/2 \le r < (1+\sqrt{5})/2$ and on $H^2(D(1, 1))$ by analyticity bootstrapping).

1. **Compactness of $V$ and $\mathcal{L}$ on $H^\infty(D)$.**
   For every $z \in \overline{D}$ and $k \ge 1$, write $\phi_k(z) = 1/(z+k)$.
   - For $k = 1$: $w = z + 1$ lies in the closed disk $|w - 2| \le 3/2$ (diameter $[1/2, 7/2]$), so $\phi_1(z) = 1/w$ lies in the closed disk with diameter $[2/7, 2]$, hence $|\phi_1(z) - 1| \le \max(5/7, 1) = 1$.
   - For $k \ge 2$: $\operatorname{Re}(z + k) \ge -1/2 + 2 = 3/2 > 1/2$, so
     $$|\phi_k(z) - 1|^2 = \left|\frac{1 - (z + k)}{z + k}\right|^2 = 1 + \frac{1 - 2\operatorname{Re}(z + k)}{|z + k|^2} \le 1,$$
     giving $|\phi_k(z) - 1| \le 1$.
   Thus $\phi_k(\overline{D}) \subset \overline{D(1, 1)} \Subset D$ for all $k \ge 1$, and by convexity of $\overline{D(1, 1)}$ the line segment $[\phi_{k+1}(z), \phi_k(z)]$ also lies in $\overline{D(1, 1)}$. Moreover, on $\overline{D}$ we have $|z + k| \ge k - 1/2$, $|z + k + 1| \ge k + 1/2$, and $|1 + z| \le 7/2$, so the series defining $V$ and $\mathcal{L}$ converge uniformly on $\overline{D}$ with
   $$\|Vh\|_{H^\infty(D)} \le C_V \|h\|_{H^\infty(D(1, 1))}, \qquad \|\mathcal{L}g\|_{H^\infty(D)} \le C_{\mathcal{L}} \|g\|_{H^\infty(D(1, 1))}.$$
   By Montel's theorem, the restriction map $H^\infty(D) \to H^\infty(D(1, 1))$ is compact; hence both $V$ and $\mathcal{L}$ are compact linear operators on $H^\infty(D)$.

2. **Two-sided enclosure for $\rho_{H^\infty(D)}(V)$.**
   Our witness $h$ is a polynomial, so $h \in H^\infty(D)$, and we certify $h(x) \ge h_{\min} > 0$ and $c_- h(x) \le (Vh)(x) \le c_+ h(x)$ for all $x \in [0, 1]$, with $0 < c_- \le c_+ < 1$. By induction and positivity of $V$ on $C([0, 1])$,
   $$c_-^n h(x) \le (V^n h)(x) \le c_+^n h(x) \qquad \forall n \ge 1,\; x \in [0, 1].$$
   - *Lower bound:* Since $c_-^n h_{\min} \le \|V^n h\|_{C([0,1])} \le \|V^n h\|_{H^\infty(D)} \le \|V^n\|_{H^\infty(D)} \|h\|_{H^\infty(D)}$, taking $n$-th roots and letting $n \to \infty$ gives $\rho_{H^\infty(D)}(V) \ge c_-$ by Gelfand's spectral radius formula.
   - *Upper bound:* Let $\mu \in \sigma_{H^\infty(D)}(V) \setminus \{0\}$. Since $V$ is compact on $H^\infty(D)$, $\mu$ is an eigenvalue with some nonzero eigenfunction $f \in H^\infty(D)$. By the identity theorem, $\|f\|_{C([0,1])} > 0$. Setting $M := \|f\|_{C([0,1])} / h_{\min} > 0$, we have $|f(x)| \le M h(x)$ on $[0, 1]$. By positivity of $V$ on $C([0,1])$, $|\mu|^n |f(x)| = |(V^n f)(x)| \le (V^n |f|)(x) \le M (V^n h)(x) \le M c_+^n h(x)$ for all $x \in [0, 1]$ and $n \ge 1$. Taking suprema over $[0,1]$, $n$-th roots, and $n \to \infty$ gives $|\mu| \le c_+$. Thus $\rho_{H^\infty(D)}(V) \le c_+$.

3. **Unconditional existence of the positive eigenpair via Krein-Rutman.**
   Let $X := \{f \in H^\infty(D) : f([0, 1]) \subset \mathbb{R}\}$ be the real Banach space of real-on-$[0,1]$ functions in $H^\infty(D)$, and let $K := \{f \in X : f(x) \ge 0 \text{ for all } x \in [0, 1]\}$. Then $K$ is a closed convex cone in $X$ (pointwise evaluation on $[0,1]$ is continuous on $H^\infty(D)$), $K \cap (-K) = \{0\}$ (by the identity theorem), and $K$ is generating ($K - K = X$), because every $f \in X$ decomposes as $f = (f + M) - M$ with $M = \|f\|_{C([0,1])}$ and $f + M, M \in K$. Since $V : X \to X$ is compact, maps $K$ into $K$, and has spectral radius $\mu_* := \rho_X(V) = \rho_{H^\infty(D)}(V) \ge c_- > 0$, the Krein-Rutman theorem (for a compact positive operator on a real Banach space with a generating cone and positive spectral radius; see e.g. Deimling, *Nonlinear Functional Analysis*, Theorem 19.2) guarantees that $\mu_* \in [c_-, c_+]$ is an eigenvalue of $V$ with an eigenfunction $h_* \in K \setminus \{0\}$.

4. **Spectral equivalence with $\mathcal{L}$ and identification $C_{83a} = \mu_* \in [c_-, c_+]$.**
   - *From $V$ to $\mathcal{L}$:* Given $h_* \in H^\infty(D) \setminus \{0\}$ with $Vh_* = \mu_* h_*$, define $u_*(z) = c_0 - \int_0^z h_*(w)\,dw \in H^\infty(D)$ and $g_*(z) = u_*(z)/(1+z)$. Because $-1 \notin \overline{D}$, $1/(1+z)$ is bounded and holomorphic on $D$, so $g_* \in H^\infty(D)$. Since $\int_0^1 (1+t)^{-1}\,dt = \log 2 \ne 0$, there is a unique constant $c_0$ such that $\int_0^1 g_*(t)\,dt = 0$. Note $g_* \not\equiv 0$ since $u_*' = -h_* \not\equiv 0$. By Section 2 and analytic continuation from $[0,1]$ to $D$, $\frac{d}{dz}((1+z)(\mathcal{L}g_*)(z)) = (Vh_*)(z) = -\mu_* u_*'(z)$, so $(1+z)(\mathcal{L}g_*)(z) = -\mu_* u_*(z) + C$ on $D$. Dividing by $1+z$ and integrating over $[0,1]$ using $\int_0^1 \mathcal{L}g_* = \int_0^1 g_* = 0$ forces $C = 0$, hence $\mathcal{L}g_* = -\mu_* g_*$.
   - *From $\mathcal{L}$ to $V$:* Conversely, let $g \in H^\infty(D) \setminus \{0\}$ satisfy $\mathcal{L}g = \lambda g$ with $\lambda \ne 1$. If $\lambda = 0$, then $|\lambda| = 0 < \mu_*$ trivially. Assume $\lambda \ne 0$. Integrating $\mathcal{L}g = \lambda g$ over $[0,1]$ gives $\int_0^1 g = \lambda \int_0^1 g$, so $\int_0^1 g = 0$. For any $r \in [3/2, (1+\sqrt{5})/2)$ and $z \in \overline{D(1, r)}$, $w = z + 1$ lies in the closed disk with diameter $[2-r, 2+r]$, so $\phi_1(z) = 1/w$ lies in the closed disk with diameter $[1/(2+r), 1/(2-r)]$ and satisfies $|\phi_1(z) - 1| \le (r - 1)/(2 - r) < r$ (equivalently $r^2 - r - 1 < 0$), while for $k \ge 2$, $\operatorname{Re}(z + k) \ge 1 - r + 2 > 1/2$ gives $|\phi_k(z) - 1| \le 1 < r$. In particular, choosing $r_1 = 1.55 \in (3/2, (1+\sqrt{5})/2)$, we have $(r_1 - 1)/(2 - r_1) = 11/9 < 3/2$, so $\phi_k(\overline{D(1, r_1)}) \subset \overline{D(1, 11/9)} \Subset D(1, 3/2)$ for all $k \ge 1$. Hence the series $\lambda^{-1} \mathcal{L}g$ extends $g$ to a bounded holomorphic function on $D(1, r_1)$. By Cauchy's derivative estimate on $D \Subset D(1, r_1)$, $h(z) := -\frac{d}{dz}((1+z)g(z))$ belongs to $H^\infty(D)$. Moreover $h \not\equiv 0$ (otherwise $g(z) = c/(1+z)$, contradicting $\int_0^1 g = 0$ for $g \not\equiv 0$), and $Vh = -\lambda h$, which forces $|\lambda| \le \rho_{H^\infty(D)}(V) = \mu_*$.
   - *Simplicity of $\lambda_1 = 1$:* If $\mathcal{L}g = g$ with $g \in H^\infty(D)$ and $\int_0^1 g = 0$, then $h = -((1+z)g)' \in H^\infty(D)$ satisfies $Vh = -h$, forcing $h \equiv 0$ (since $\rho_{H^\infty(D)}(V) \le c_+ < 1$) and thus $g \equiv 0$. Similarly, if $(\mathcal{L} - I)^2 g = 0$ with $\int_0^1 g = 0$, then $(\mathcal{L} - I)g = c/(1+z)$ has integral $0$, forcing $c = 0$ and hence $g \equiv 0$.
   - *Hardy-space invariance:* For every $r \in [3/2, (1+\sqrt{5})/2)$, the disk contraction $r' = \max(1, (r-1)/(2-r)) < r$ above shows that $\mathcal{L}$ is compact on $H^\infty(D(1, r))$, maps $H^\infty(D(1, r'))$ boundedly into $H^\infty(D(1, r))$, and satisfies $H^\infty(D(1, r)) \subset H^\infty(D)$. Starting from any nonzero eigenfunction $g \in H^\infty(D)$ and iterating $r_{j+1} = (2r_j + 1)/(r_j + 1) \uparrow (1+\sqrt{5})/2$ via $g = \lambda^{-1}\mathcal{L}g$ shows $g \in H^\infty(D(1, r))$ for every $r < (1+\sqrt{5})/2$; hence the nonzero spectra of $\mathcal{L}$ on $H^\infty(D(1, r))$ coincide for all $3/2 \le r < (1+\sqrt{5})/2$. For the Hilbert-space realization $H^2(D(1, 1))$, [GKW2026, Proposition 4.4 and Proposition 4.7] (see also [MR1987]) establish mapping and compactness of $\mathcal{L}$ on $H^2(D(1, 1))$, and bootstrapping through intermediate disks yields coincidence of its nonzero spectrum with the analytic Hardy-space realization (since $H^\infty(D) \hookrightarrow H^2(D(1, 1))$ continuously and eigenfunctions in $H^2(D(1,1))$ extend holomorphically to $D(1, r)$). Therefore $\lambda_1 = 1$ is simple, $\lambda_2 = -\mu_*$ is the subdominant eigenvalue of $\mathcal{L}$, and unconditionally
   $$C_{83a} = |\lambda_2| = \mu_* \in [c_-, c_+].$$

---

## 4. Exact Hurwitz-Zeta Identity for Polynomials

Let $h(t) = \sum_{m=0}^{d} c_m t^m$ be any polynomial of degree $d$, and set $e_m = c_m / (m+1)$. For each $m \ge 0$, substituting $A = x+k$ and $k = (A+1) - (1+x)$ into $V(t^m)(x)$ gives

$$c_m V(t^m)(x) = e_m \Big(S_1(m+1, x) - \zeta(m+2, x+2)\Big) - (1+x) e_m \Big(S_2(m+1, x) - \zeta(m+3, x+2)\Big) + (1+x) c_m S_1(m+3, x),$$

where $\zeta(s, a) = \sum_{k=0}^\infty (a+k)^{-s}$ is the Hurwitz zeta function (so $\zeta(s, x+2) = \zeta(s, x+1) - (x+1)^{-s}$), and

$$S_1(p, x) := \sum_{k=1}^{\infty} \frac{1}{(x+k)^p (x+k+1)}, \qquad S_2(p, x) := \sum_{k=1}^{\infty} \frac{1}{(x+k)^p (x+k+1)^2}.$$

Using the exact partial fraction identities

$$\frac{1}{A^p(A+1)} = \sum_{j=1}^{p} \frac{(-1)^{p-j}}{A^j} + \frac{(-1)^p}{A+1},$$
$$\frac{1}{A^p(A+1)^2} = \sum_{j=1}^{p} \frac{(-1)^{p-j}(p-j+1)}{A^j} + (-1)^p \left(\frac{p}{A+1} + \frac{1}{(A+1)^2}\right),$$

and telescoping the $j = 1$ terms against $(A+1)^{-1}$, we obtain for every integer $p \ge 1$:

$$S_1(p, x) = \frac{(-1)^{p-1}}{x+1} + \sum_{j=2}^{p} (-1)^{p-j} \zeta(j, x+1),$$
$$S_2(p, x) = \frac{(-1)^{p-1} p}{x+1} - \frac{(-1)^p}{(x+1)^2} + (-1)^p \zeta(2, x+1) + \sum_{j=2}^{p} (-1)^{p-j}(p-j+1) \zeta(j, x+1).$$

Substituting these into $\sum_{m=0}^d c_m V(t^m)(x)$ and collecting powers of $(x+1)^{-1}$ (using $(1+x)(x+1)^{-q} = (x+1)^{-(q-1)}$):

- Coefficient of $(x+1)^0$: $-\sum_{m=0}^d (-1)^m (m+1) e_m + \sum_{m=0}^d (-1)^m c_m = 0$.
- Coefficient of $(x+1)^{-1}$: $\sum_{m=0}^d (-1)^m e_m + \sum_{m=0}^d (-1)^{m+1} e_m = 0$.
- Coefficient of $(x+1)^{-(m+2)}$: $e_m - e_m = 0$.

Every $(x+1)^{-q}$ term cancels identically! Thus, for every polynomial $h(t) = \sum_{m=0}^d c_m t^m$:

$$(Vh)(x) = \sum_{j=2}^{d+3} \big(B_j + (1+x) D_j\big) \zeta(j, x+1),$$

where $B_j, D_j$ are computed in $O(d)$ arithmetic operations from the suffix sums $S_e[k] = \sum_{m=k}^d (-1)^m e_m$, $S_{me}[k] = \sum_{m=k}^d (-1)^m (m+1) e_m$, and $S_c[k] = \sum_{m=k}^d (-1)^m c_m$:

- $B_j = (-1)^{1-j} S_e[j-1] \cdot \mathbf{1}_{j \le d+1} - e_{j-2} \cdot \mathbf{1}_{2 \le j \le d+2}$,
- $D_j = S_e[0] \cdot \mathbf{1}_{j=2} - (-1)^{1-j} (S_{me}[j-1] + (1-j) S_e[j-1]) \cdot \mathbf{1}_{j \le d+1} + e_{j-3} \cdot \mathbf{1}_{3 \le j \le d+3} + (-1)^{3-j} S_c[\max(0, j-3)]$.

---

## 5. Taylor Series at $x = 1/2$ and Elementary Cauchy Tail Bound

Set $x = \frac{1}{2} + t$ with $t \in [-\frac{1}{2}, \frac{1}{2}]$, so $1 + x = \frac{3}{2} + t$. Defining $U_j = B_j + \frac{3}{2} D_j$, we have

$$(Vh)\!\left(\tfrac{1}{2} + t\right) = \sum_{j=2}^{d+3} (U_j + t D_j) \zeta\!\left(j, \tfrac{3}{2} + t\right) = \sum_{r=0}^{\infty} w_r t^r,$$

where, from $\zeta(j, \frac{3}{2} + t) = \sum_{r=0}^\infty (-1)^r \binom{j+r-1}{r} \zeta(j+r, \frac{3}{2}) t^r$,

$$w_r = \frac{(-1)^r}{r!} \left[ \sum_{j=2}^{d+3} \frac{U_j}{(j-1)!} \cdot (j+r-1)! \zeta\!\left(j+r, \tfrac{3}{2}\right) - \mathbf{1}_{r \ge 1}\, r \sum_{j=2}^{d+3} \frac{D_j}{(j-1)!} \cdot (j+r-2)! \zeta\!\left(j+r-1, \tfrac{3}{2}\right) \right].$$

### Cauchy Tail Bound on $|t| = 1$

Let $t \in \mathbb{C}$ with $|t| = 1$, and set $x = \frac{1}{2} + t$. Then for every $k \ge 1$:

- $|x + k| = |k + \frac{1}{2} + t| \ge k - \frac{1}{2}$,
- $|x + k + 1| = |k + \frac{3}{2} + t| \ge k + \frac{1}{2}$,
- $|1 + x| = |\frac{3}{2} + t| \le \frac{5}{2}$.

Consider the Chebyshev variable $y = 2u - 1$ for $u = \frac{1}{x+k}$:

- For $k = 1$: $x + 1 = \frac{3}{2} + t$ lies on $|z - \frac{3}{2}| = 1$, so $u = \frac{1}{3/2 + t}$ lies on the circle with diameter $[\frac{2}{5}, 2]$, and $y = 2u - 1$ lies on the circle $|y - \frac{7}{5}| = \frac{8}{5}$. By the triangle inequality,
  $$|y + 1| + |y - 1| \le \left(\tfrac{8}{5} + \tfrac{12}{5}\right) + \left(\tfrac{8}{5} + \tfrac{2}{5}\right) = 6.$$
- For $k \ge 2$: $|u| \le \frac{1}{k - 1/2} \le \frac{2}{3}$, so $|y + 1| + |y - 1| = 2|u| + 2|u - 1| \le \frac{4}{3} + \frac{10}{3} = \frac{14}{3} < 6$.

Hence for every $k \ge 1$, both endpoints $y_k = \frac{2}{x+k} - 1$ and $y_{k+1} = \frac{2}{x+k+1} - 1$ lie in the closed convex Bernstein ellipse $\mathcal{E}_{\rho_0} = \{y \in \mathbb{C} : |y + 1| + |y - 1| \le 6\}$, whose parameter satisfies $\frac{\rho_0 + \rho_0^{-1}}{2} = 3$, i.e., $\rho_0 = 3 + 2\sqrt{2} < 6$. By convexity, the entire segment $[y_{k+1}, y_k]$ lies in $\mathcal{E}_{\rho_0}$. Since $|T_m(y)| = \frac{1}{2}|w^m + w^{-m}| \le \rho_0^m \le 6^m$ on $\mathcal{E}_{\rho_0}$ (with equality $1 = 1$ at $m = 0$, where $y = \frac{1}{2}(w + w^{-1})$ with $1 \le |w| \le \rho_0$), we have for all $k \ge 1$ and all $u$ on the segment from $\frac{1}{x+k+1}$ to $\frac{1}{x+k}$:

$$|h(u)| \le \sum_{m=0}^{d} |a_m| \cdot 6^m =: M_h.$$

Therefore, on $|t| = 1$:

$$\left|(Vh)\!\left(\tfrac{1}{2} + t\right)\right| \le M_h \sum_{k=1}^{\infty} \left[ \frac{k}{(k-\frac{1}{2})(k+\frac{1}{2})^3} + \frac{5/2}{(k-\frac{1}{2})^3(k+\frac{1}{2})} \right].$$

Bounding the two convergent series:

1. For $k = 1$: $\frac{1}{(1/2)(3/2)^3} = \frac{16}{27} < 0.6$. For $k \ge 2$: $\frac{k}{(k-1/2)(k+1/2)^3} \le \frac{4/3}{(k+1/2)^3}$, and $\sum_{k=2}^\infty \frac{4/3}{(k+1/2)^3} \le \frac{4}{3} \int_{3/2}^\infty u^{-3}\,du = \frac{8}{27} < 0.3$. Total $< 1$.
2. For $k = 1$: $\frac{5/2}{(1/2)^3(3/2)} = \frac{40}{3} < 13.34$. For $k \ge 2$: $\frac{5/2}{(k-1/2)^3(k+1/2)} \le \frac{5/2}{(k-1/2)^4} \le \frac{40}{81} + \frac{5}{2} \int_{3/2}^\infty u^{-4}\,du = \frac{40}{81} + \frac{20}{81} = \frac{60}{81} < 0.75$. Total $< 14.1$.

Summing both bounds gives $\max_{|t|=1} |(Vh)(\frac{1}{2} + t)| \le 16 M_h < 17 M_h$. By Cauchy's integral formula on $|t| = 1$, $|w_r| \le 17 M_h$ for all $r \ge 0$. Consequently, for all $t \in [-\frac{1}{2}, \frac{1}{2}]$:

$$\left|\sum_{r=R+1}^{\infty} w_r t^r\right| \le 17 M_h \sum_{r=R+1}^{\infty} 2^{-r} = 17 M_h \cdot 2^{-R}.$$

---

## 6. Chebyshev-Basis Residual Sup-Norm and Positivity Certification

Setting $y = 2t = 2x - 1 \in [-1, 1]$, we rewrite the truncated Taylor polynomial as $\sum_{r=0}^R w_r t^r = \sum_{r=0}^R (w_r 2^{-r}) y^r$ and convert it exactly into the Chebyshev basis $\sum_{m=0}^R \hat{w}_m T_m(y)$ via shift-only Chebyshev Horner iteration using the identities $y T_0(y) = T_1(y)$ and $y T_m(y) = \frac{1}{2}(T_{m-1}(y) + T_{m+1}(y))$ for $m \ge 1$. Since $|T_m(y)| \le 1$ on $[-1, 1]$ and $h(x) = \sum_{m=0}^d a_m T_m(y)$, we obtain for all $x \in [0, 1]$:

$$|(Vh)(x) - \mu_0 h(x)| \le \sum_{m=0}^{d} |\hat{w}_m - \mu_0 a_m| + \sum_{m=d+1}^{R} |\hat{w}_m| + 17 M_h \cdot 2^{-R} =: \varepsilon.$$

Positivity $h(x) \ge h_{\min} > 0$ on $[0, 1]$ is certified by partitioning $[0, 1]$ into $M_{\mathrm{pos}} = 128$ equal dyadic subintervals $[i/128, (i+1)/128]$ and evaluating $h(\frac{1}{2} + t)$ on each subinterval via outward-rounded interval Horner evaluation, taking $h_{\min}$ as the minimum lower endpoint across all 128 subintervals.

---

## 7. Euler-Maclaurin Enclosure of $\zeta(s, 3/2)$ (Stdlib Verifier)

For the pure-Python stdlib verifier (`verify_c83a_intiv.py`), $\zeta(s, \frac{3}{2}) = \sum_{k=1}^\infty (k + \frac{1}{2})^{-s}$ is enclosed rigorously for every $s \in \{2, \dots, d + R + 3\}$ using the Euler-Maclaurin summation formula for $f(u) = (u + \frac{1}{2})^{-s}$:

$$\zeta(s, \tfrac{3}{2}) = \sum_{k=1}^{M-1} \left(k + \tfrac{1}{2}\right)^{-s} + \frac{(M + \frac{1}{2})^{1-s}}{s-1} + \frac{1}{2}\left(M + \tfrac{1}{2}\right)^{-s} + \sum_{j=1}^{J} \frac{B_{2j}}{(2j)!} (s)_{2j-1} \left(M + \tfrac{1}{2}\right)^{-(s+2j-1)} + R_{s,M,J},$$

where $(s)_n = s(s+1)\cdots(s+n-1)$ and $B_{2j}$ are the Bernoulli numbers. Because $f(u) = (u + \frac{1}{2})^{-s}$ is completely monotone on $(0, \infty)$ (every derivative $f^{(2j+1)}(u) < 0$ has constant sign), the classical Euler-Maclaurin remainder theorem guarantees that $R_{s, M, J}$ has the same sign as the first omitted term $T_{J+1} = \frac{B_{2J+2}}{(2J+2)!} (s)_{2J+1} (M + \frac{1}{2})^{-(s+2J+1)}$ and satisfies $|R_{s, M, J}| \le |T_{J+1}|$. Thus $\zeta(s, \frac{3}{2})$ is rigorously enclosed between the $J$-term and $(J+1)$-term partial sums. For large $s$ where the integral tail $\frac{(M+1/2)^{1-s}}{s-1}$ is already smaller than the target working precision, the verifier uses $J = 0$ and the elementary integral enclosure

$$\frac{(M + \frac{1}{2})^{1-s}}{s-1} \le \sum_{k=M}^{\infty} \left(k + \tfrac{1}{2}\right)^{-s} \le \left(M + \tfrac{1}{2}\right)^{-s} + \frac{(M + \frac{1}{2})^{1-s}}{s-1}.$$

---

## References

- [Wirsing1974] E. Wirsing, *On the theorem of Gauss-Kuzmin-Levy and a Frobenius-type theorem for function spaces*, Acta Arith. 24 (1974), 507-528.
- [MR1987] D. Mayer and G. Roepstorff, *On the relaxation time of Gauss's continued-fraction map. I. The Hilbert space approach (Koopmanism)*, J. Statist. Phys. 47 (1987), 149-171.
- [GKW2026] I. Nisoli, *Certified spectral approximation of transfer operators and the Gauss map*, arXiv:2602.19435 (2026).
- [GuptaC832026] M. Gupta, *An unconditional 344-digit enclosure of the Wirsing constant*, Dec 2026.
- [Tir2026-83a-v2] N. Tiruviluamala, *Exact rational/integer certificate for $C_{83a}$*, Dec 2026.
