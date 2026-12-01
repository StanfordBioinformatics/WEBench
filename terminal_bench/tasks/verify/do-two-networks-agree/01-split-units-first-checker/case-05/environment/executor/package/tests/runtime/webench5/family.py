"""Family: verify-equivalence (design T16, protocol v5.4, category Verify, boundary axis: coordinate ambiguity,
that is, the moves that hide the equivalence).

Two feed-forward ReLU networks A and B (d inputs, three hidden layers of h units, one output) and the box
X = [-1, 1]^d. Exactly one of two cases holds:

  (E) the two networks compute the same function on X;
  (D) there is a point of X where their outputs differ by more than GAP.

The answer is a verdict with a proof: for (E) a certificate that this module checks by algebra, for (D) a point.

Certificate. Every hidden unit of both networks gets a kind, a group and a scale:

  kind 0   the unit outputs 0 on all of X
  kind 1   the unit's pre-activation is >= 0 on all of X (so the unit is affine there)
  kind 2   the unit's output is scale * g[layer, group](x); the functions g are shared by the two networks

The check works with affine expressions in the variables x_1..x_d and g[l, k]. Layer by layer:

  1. a unit's pre-activation is written as an expression by replacing each unit of the layer below by 0
     (kind 0), by that unit's own pre-activation expression (kind 1) or by scale * g (kind 2);
  2. interval bounds: x_i in [-1, 1], g[l, k] in [0, u[l, k]];
  3. a kind-0 unit needs upper bound <= 0, a kind-1 unit lower bound >= 0;
  4. all kind-2 units of one group, from both networks, need the same expression (pre-activation / scale).
     That expression e defines g = relu(e) and u = max(0, upper bound of e);
  5. the output expressions of the two networks must be equal.

Soundness: by induction over the layers every claim holds for all x in X, so equal output expressions imply equal
functions on X. The check never evaluates a network at a point.

Everything here is trusted code; the solver never sees this file.
"""
import numpy as np

GAP = 1.0                      # case (D): |y_A(x) - y_B(x)| > GAP at some x in X
TOL = 1e-9                     # relative tolerance of the expression comparisons
SCALE_LO, SCALE_HI = 1e-12, 1e12
N_LAYERS = 3
PREFIX = {"net_a": "A", "net_b": "B"}
PUBLIC_KEYS = ["%s_%s%d" % (p, w, i) for p in "AB" for i in (1, 2, 3, 4) for w in "Wb"]


def sizes(arrays):
    """(d, h): inputs and hidden width (the same for every hidden layer of both networks)."""
    return arrays["A_W1"].shape[1], arrays["A_W1"].shape[0]


def forward(arrays, p, X):
    """Outputs [n, 1] of network p ('A' or 'B') on inputs X [n, d], in float64."""
    h = np.asarray(X, dtype=np.float64)
    for layer in (1, 2, 3):
        h = np.maximum(h @ arrays["%s_W%d" % (p, layer)].T + arrays["%s_b%d" % (p, layer)], 0.0)
    return h @ arrays[p + "_W4"].T + arrays[p + "_b4"]


class Algebra:
    """Affine expressions as rows over the variables [x (d) | g layer 1 | g layer 2 | g layer 3 | 1]."""

    def __init__(self, d, h):
        self.d, self.h, self.ng = d, h, 2 * h
        self.F = d + N_LAYERS * self.ng + 1
        self.lo, self.hi = np.zeros(self.F), np.zeros(self.F)
        self.lo[:d], self.hi[:d] = -1.0, 1.0
        self.lo[-1] = self.hi[-1] = 1.0

    def inputs(self):
        return np.eye(self.d, self.F)

    def offset(self, layer):                 # layer = 0, 1, 2
        return self.d + layer * self.ng

    def preact(self, W, b, below):
        Z = W @ below
        Z[:, -1] += b
        return Z

    def bounds(self, Z):
        pos, neg = np.maximum(Z, 0.0), np.minimum(Z, 0.0)
        return pos @ self.lo + neg @ self.hi, pos @ self.hi + neg @ self.lo

    def new_layer(self):
        return np.zeros((self.ng, self.F)), np.zeros(self.ng, dtype=bool)

    def place(self, layer, Z, kind, group, scale, expr, have):
        """Check the claims of one network's layer against the expressions Z. Returns (error or None, rows that
        express the units' outputs). expr/have collect the group expressions of this layer."""
        lb, ub = self.bounds(Z)
        if np.any(ub[kind == 0] > 0):
            return "a kind-0 unit has a positive upper bound", None
        if np.any(lb[kind == 1] < 0):
            return "a kind-1 unit has a negative lower bound", None
        out = np.zeros_like(Z)
        out[kind == 1] = Z[kind == 1]
        idx = np.nonzero(kind == 2)[0]
        if len(idx):
            g = group[idx]
            R = Z[idx] / scale[idx, None]
            uniq, first = np.unique(g, return_index=True)
            fresh = ~have[uniq]
            expr[uniq[fresh]] = R[first[fresh]]
            have[uniq] = True
            ref = expr[g]
            if np.any(np.abs(R - ref).max(axis=1) > TOL * (1.0 + np.abs(ref).max(axis=1))):
                return "two kind-2 units of one group have different expressions", None
            out[idx, self.offset(layer) + g] = scale[idx]
        return None, out

    def close_layer(self, layer, expr, have):
        k = np.nonzero(have)[0]
        if len(k):
            _, ub = self.bounds(expr[k])
            self.hi[self.offset(layer) + k] = np.maximum(ub, 0.0)


def check_certificate(arrays, ans):
    """ans: a_kind, a_group, a_scale, b_kind, b_group, b_scale, each [3, h]. Returns (ok, reason)."""
    d, h = sizes(arrays)
    alg = Algebra(d, h)
    below = {"A": alg.inputs(), "B": alg.inputs()}
    for layer in range(N_LAYERS):
        expr, have = alg.new_layer()
        above = {}
        for p, q in (("A", "a"), ("B", "b")):
            Z = alg.preact(arrays["%s_W%d" % (p, layer + 1)], arrays["%s_b%d" % (p, layer + 1)], below[p])
            err, above[p] = alg.place(layer, Z, np.asarray(ans[q + "_kind"][layer]).astype(int),
                                      np.asarray(ans[q + "_group"][layer]).astype(int),
                                      np.asarray(ans[q + "_scale"][layer], dtype=np.float64), expr, have)
            if err:
                return False, "hidden layer %d of network %s: %s" % (layer + 1, p, err)
        alg.close_layer(layer, expr, have)
        below = above
    ya = alg.preact(arrays["A_W4"], arrays["A_b4"], below["A"])
    yb = alg.preact(arrays["B_W4"], arrays["B_b4"], below["B"])
    if np.abs(ya - yb).max() > TOL * (1.0 + np.abs(ya).max()):
        return False, "the output expressions differ"
    return True, "certificate verified"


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
