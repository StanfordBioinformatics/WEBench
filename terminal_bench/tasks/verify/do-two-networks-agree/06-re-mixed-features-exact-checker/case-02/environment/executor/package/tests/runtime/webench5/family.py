"""Family: verify-equivalence-v2 (design T16, protocol v5.5, category Verify, boundary axis: coordinate ambiguity,
that is, the moves that hide the equivalence).

Version 2 of verify-equivalence (17 November 2026, after the independent review of version 1). The networks, the
instances, the gate, the answer format and the sample cap are those of version 1. Only the certificate check and the
evaluation of a counterexample changed: version 1 compared expressions within a relative tolerance of 1e-9 and
evaluated a counterexample in float64. A tolerance that is local to one comparison is not sound: a mismatch below it
can be amplified by the layers above (the review's example: a weight differs by 2^-31, the check passes, and the
outputs differ by 8). Version 2 computes everything exactly.

Two feed-forward ReLU networks A and B (d inputs, three hidden layers of h units, one output) and the box
X = [-1, 1]^d. Exactly one of two cases holds:

  (E) the two networks compute the same function on X;
  (D) there is a point of X where their outputs differ by more than GAP.

The answer is a verdict with a proof: for (E) a certificate that this module checks by exact algebra, for (D) a
point, at which both networks are evaluated exactly.

Certificate. Every hidden unit of both networks gets a kind, a group and a scale:

  kind 0   the unit outputs 0 on all of X
  kind 1   the unit's pre-activation is >= 0 on all of X (so the unit is affine there)
  kind 2   the unit's output is scale * g[layer, group](x); the functions g are shared by the two networks

The check works with affine expressions in the variables x_1..x_d and g[l, k]. Layer by layer:

  1. a unit's pre-activation is written as an expression by replacing each unit of the layer below by 0
     (kind 0), by that unit's own pre-activation expression (kind 1) or by scale * g (kind 2);
  2. interval bounds: x_i in [-1, 1], g[l, k] in [0, u[l, k]];
  3. a kind-0 unit needs upper bound <= 0, a kind-1 unit lower bound >= 0;
  4. the first kind-2 unit of a group (network A before B, index order), with expression z and scale s, defines
     e = z / s; every other one, with z' and s', needs s * z' = s' * z exactly (cross-products, no division).
     g = relu(e) and u = max(0, upper bound of e);
  5. the output expressions of the two networks must be identical.

Exact arithmetic. Every float64 number (weights, biases, scales, x) is the rational number it represents, an
integer times a power of two. Expressions have coefficients that are integers times powers of two (weights times
scales), so they are held as Python integers over one power of two per matrix. Bounds need u = U / s_first, which is
a rational number (Fraction); they are held as integer numerators over one common denominator per matrix (the least
common multiple of the denominators that occur, after cancelling each column's coefficients against them). All
comparisons are comparisons of integers. Nothing is rounded and there is no tolerance.

Size of the numbers. For a layer whose groups passed step 4, s_j * u[l, k] = upper bound of z_j for every member j
(z_j = (s_j / s_first) z_first and bounds are positively homogeneous), so every coefficient-times-u term of the
layers above is an integer times a power of two: the odd part of u's denominator always cancels against the column,
and the common denominator stays a power of two. The general least-common-multiple code is kept regardless.

Soundness: by induction over the layers every claim holds for all x in X, so identical output expressions imply
equal functions on X. The check never evaluates a network at a point.

Time limit: a check that has not finished after CHECK_SECONDS fails (it then proves nothing). The limit only guards
the grader; measured times of maximum-size certificates are recorded in QUALIFICATION.md.

Everything here is trusted code; the solver never sees this file.
"""
import time
from fractions import Fraction
from functools import reduce
from math import gcd

import numpy as np

GAP = 1                        # case (D): |y_A(x) - y_B(x)| > GAP at some x in X, checked exactly
CHECK_SECONDS = 600.0          # the exact certificate check fails if it has not finished in this time
SCALE_LO, SCALE_HI = 1e-12, 1e12
N_LAYERS = 3
PREFIX = {"net_a": "A", "net_b": "B"}
PUBLIC_KEYS = ["%s_%s%d" % (p, w, i) for p in "AB" for i in (1, 2, 3, 4) for w in "Wb"]


def sizes(arrays):
    """(d, h): inputs and hidden width (the same for every hidden layer of both networks)."""
    return arrays["A_W1"].shape[1], arrays["A_W1"].shape[0]


def forward(arrays, p, X):
    """Outputs [n, 1] of network p ('A' or 'B') on inputs X [n, d], in float64 (what EXECUTE returns)."""
    h = np.asarray(X, dtype=np.float64)
    for layer in (1, 2, 3):
        h = np.maximum(h @ arrays["%s_W%d" % (p, layer)].T + arrays["%s_b%d" % (p, layer)], 0.0)
    return h @ arrays[p + "_W4"].T + arrays[p + "_b4"]


# ------------------------------------------------------------------------------------ exact numbers
def _log2(power_of_two):
    return power_of_two.bit_length() - 1


def exact_ints(a):
    """float64 array -> (N, E): N an object array of Python ints of the same shape, E >= 0, with a == N / 2**E
    exactly."""
    a = np.asarray(a, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError("a number is not finite")
    pairs = [v.as_integer_ratio() for v in a.ravel().tolist()]       # (n, 2**k), exact
    E = max([_log2(den) for _, den in pairs] + [0])
    out = np.empty(len(pairs), dtype=object)
    for i, (num, den) in enumerate(pairs):
        out[i] = num << (E - _log2(den))
    return out.reshape(a.shape), E


def _shifted(N, k):
    return N if k == 0 else N * (1 << k)


def forward_exact(arrays, p, x, cache=None):
    """The exact output of network p at the float64 point x [d], as a Fraction (rational arithmetic)."""
    h, E = exact_ints(np.asarray(x, dtype=np.float64).reshape(-1))
    for layer in (1, 2, 3, 4):
        key = (p, layer)
        if cache is not None and key in cache:
            (W, EW), (b, Eb) = cache[key]
        else:
            (W, EW), (b, Eb) = exact_ints(arrays["%s_W%d" % key]), exact_ints(arrays["%s_b%d" % key])
            if cache is not None:
                cache[key] = (W, EW), (b, Eb)
        z, Ez = W.dot(h), EW + E
        E = max(Ez, Eb)
        z = _shifted(z, E - Ez) + _shifted(b, E - Eb)
        h = np.where(z > 0, z, 0) if layer < 4 else z
    return Fraction(int(h[0]), 1 << E)


# ------------------------------------------------------------------------------------ the exact check
class _Timeout(Exception):
    pass


class _ExactCheck:
    """Columns of an expression: [x (d) | g layer 1 (2h) | g layer 2 (2h) | g layer 3 (2h) | 1]."""

    def __init__(self, arrays, ans, deadline):
        self.d, self.h = sizes(arrays)
        self.ng = 2 * self.h
        self.F = self.d + N_LAYERS * self.ng + 1
        self.deadline = deadline
        self.W = {p: [exact_ints(arrays["%s_W%d" % (p, l)]) for l in (1, 2, 3, 4)] for p in "AB"}
        self.b = {p: [exact_ints(arrays["%s_b%d" % (p, l)]) for l in (1, 2, 3, 4)] for p in "AB"}
        self.cert = {}
        for p, q in (("A", "a"), ("B", "b")):
            kind = np.asarray(ans[q + "_kind"], dtype=np.float64)
            group = np.asarray(ans[q + "_group"], dtype=np.float64)
            scale = np.asarray(ans[q + "_scale"], dtype=np.float64)
            if kind.shape != (N_LAYERS, self.h) or group.shape != kind.shape or scale.shape != kind.shape:
                raise ValueError("certificate arrays must have shape [3, %d]" % self.h)
            if not (np.all((kind == 0) | (kind == 1) | (kind == 2))
                    and np.all((group == np.round(group)) & (group >= 0) & (group <= self.ng - 1))
                    and np.all(np.isfinite(scale) & (scale > 0))):
                raise ValueError("invalid certificate entries")
            ratios = [[v.as_integer_ratio() for v in row] for row in scale.tolist()]      # exact (num, 2**k)
            self.cert[p] = (kind.astype(int), group.astype(int), ratios)

    def tick(self):
        if time.monotonic() > self.deadline:
            raise _Timeout()

    def offset(self, layer):
        return self.d + layer * self.ng

    def preact(self, p, layer, prev):
        """Expressions (N, E) of the pre-activations of layer `layer` (0, 1, 2; 3 = the output) of network p."""
        (W, EW), (b, Eb) = self.W[p][layer], self.b[p][layer]
        N = np.zeros((W.shape[0], self.F), dtype=object)
        if prev is None:                                        # the layer below is x itself
            E = max(EW, Eb)
            N[:, :self.d] = _shifted(W, E - EW)
            N[:, -1] = _shifted(b, E - Eb)
            return N, E
        Np, Ep, kind, group, ratios = prev
        K1, K2 = np.nonzero(kind == 1)[0], np.nonzero(kind == 2)[0]
        Es = max([_log2(ratios[j][1]) for j in K2] + [0])
        E = max([Eb] + ([EW + Ep] if len(K1) else []) + ([EW + Es] if len(K2) else []))
        if len(K1):                                             # kind 1: the unit's own pre-activation expression
            sub = Np[K1]
            cols = np.nonzero(np.any(sub != 0, axis=0))[0]
            if len(cols):
                N[:, cols] = _shifted(W[:, K1].dot(sub[:, cols]), E - EW - Ep)
        if len(K2):                                             # kind 2: scale * g[layer - 1, group]
            members = {}
            for j in K2:
                members.setdefault(int(group[j]), []).append(j)
            goff = self.offset(layer - 1)
            for k, js in members.items():
                self.tick()
                S = np.array([ratios[j][0] << (Es - _log2(ratios[j][1])) for j in js], dtype=object)
                N[:, goff + k] += _shifted(W[:, js].dot(S), E - EW - Es)
        N[:, -1] += _shifted(b, E - Eb)
        return N, E

    def bounds(self, N, E, u):
        """Exact interval bounds of the rows of N / 2**E. Returns (lb, ub, den): integer numerators over the common
        denominator den > 0. u[l] maps the groups of layer l with u > 0 to u (a Fraction)."""
        const = N[:, -1]
        absx = np.abs(N[:, :self.d]).sum(axis=1) if self.d else np.zeros(len(N), dtype=object)
        nonzero = np.any(N != 0, axis=0)
        cols, nums, dens = [], [], []
        for layer, ul in enumerate(u):
            for k, uk in ul.items():
                c = self.offset(layer) + k
                if not nonzero[c]:
                    continue
                self.tick()
                v, num, den = N[:, c], uk.numerator, uk.denominator
                odd = den >> _log2(den & -den)
                if odd > 1:                    # cancel the odd part of the denominator against the coefficients
                    g = reduce(gcd, v.tolist(), odd)
                    if g > 1:
                        v, den = v // g, den // g
                cols.append(v)
                nums.append(num)
                dens.append(den)
        if not cols:
            return const - absx, const + absx, 1 << E
        L = reduce(lambda a, b: a // gcd(a, b) * b, dens, 1)
        m = np.array([num * (L // den) for num, den in zip(nums, dens)], dtype=object)
        V = np.stack(cols, axis=1)
        pos, neg = np.where(V > 0, V, 0), np.where(V < 0, V, 0)
        ub = (const + absx) * L + pos.dot(m)
        lb = (const - absx) * L + neg.dot(m)
        return lb, ub, (1 << E) * L

    @staticmethod
    def same(Ni, Ei, ri, Nf, Ef, rf):
        """s_f * z_i == s_i * z_f exactly, with z = N / 2**E and s = num / den."""
        nz = Ni != 0
        if not np.array_equal(nz, Nf != 0):
            return False
        idx = np.nonzero(nz)[0]
        lhs = Ni[idx] * ((rf[0] * ri[1]) << Ef)
        rhs = Nf[idx] * ((ri[0] * rf[1]) << Ei)
        return bool(np.all(lhs == rhs))

    def run(self):
        prev, u = {"A": None, "B": None}, []
        for layer in range(N_LAYERS):
            first, cur = {}, {}
            for p in "AB":
                kind, group, ratios = (x[layer] for x in self.cert[p])
                N, E = self.preact(p, layer, prev[p])
                lb, ub, den = self.bounds(N, E, u)
                where = "hidden layer %d of network %s" % (layer + 1, p)
                for i in np.nonzero(kind != 2)[0]:              # units in index order
                    if kind[i] == 0 and ub[i] > 0:
                        return False, "%s: unit %d has kind 0 but a positive upper bound" % (where, i)
                    if kind[i] == 1 and lb[i] < 0:
                        return False, "%s: unit %d has kind 1 but a negative lower bound" % (where, i)
                for i in np.nonzero(kind == 2)[0]:
                    self.tick()
                    k = int(group[i])
                    if k not in first:
                        first[k] = (N[i], E, ratios[i], ub[i], den, p, int(i))
                        continue
                    Nf, Ef, rf, _, _, pf, i_f = first[k]
                    if not self.same(N[i], E, ratios[i], Nf, Ef, rf):
                        return False, ("%s: unit %d (group %d) is not exactly scale / first scale times the expression of "
                                       "the group's first unit (network %s, unit %d)" % (where, i, k, pf, i_f))
                cur[p] = (N, E, kind, group, ratios)
            ul = {}
            for k, (_, _, rf, ub_f, den_f, _, _) in first.items():
                if ub_f > 0:                       # u = max(0, ub(z_f)) / s_f, exactly
                    ul[k] = Fraction(ub_f * rf[1], den_f * rf[0])
            u.append(ul)
            prev = cur
        (Na, Ea), (Nb, Eb) = self.preact("A", N_LAYERS, prev["A"]), self.preact("B", N_LAYERS, prev["B"])
        E = max(Ea, Eb)
        if not np.array_equal(_shifted(Na[0], E - Ea), _shifted(Nb[0], E - Eb)):
            return False, "the output expressions differ"
        return True, "certificate verified (exact)"


def check_certificate(arrays, ans, seconds=CHECK_SECONDS):
    """ans: a_kind, a_group, a_scale, b_kind, b_group, b_scale, each [3, h]. Returns (ok, reason). Exact."""
    try:
        return _ExactCheck(arrays, ans, time.monotonic() + seconds).run()
    except _Timeout:
        return False, "the exact check did not finish within %g seconds" % seconds
    except ValueError as exc:
        return False, "invalid certificate: %s" % exc


def answer_shapes(d, h):
    s = {"verdict": (1,), "x": (d,)}
    for q in "ab":
        for name in ("kind", "group", "scale"):
            s["%s_%s" % (q, name)] = (N_LAYERS, h)
    return s


def blank_answer(d, h, verdict=0.0, x=None):
    """A well-formed answer whose certificate part is a placeholder (every unit kind 2, group 0, scale 1)."""
    ans = {"verdict": np.array([float(verdict)]), "x": np.zeros(d) if x is None else np.asarray(x, dtype=np.float64)}
    for q in "ab":
        ans[q + "_kind"] = np.full((N_LAYERS, h), 2.0)
        ans[q + "_group"] = np.zeros((N_LAYERS, h))
        ans[q + "_scale"] = np.ones((N_LAYERS, h))
    return ans
