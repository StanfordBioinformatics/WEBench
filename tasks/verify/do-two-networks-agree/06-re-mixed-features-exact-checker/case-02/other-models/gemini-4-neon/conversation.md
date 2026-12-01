# Conversation of Gemini 4 Neon: Prove two networks agree or show a difference: re-mixed features, exact checker, case 02

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 16 |
| Test runs used | 2 of 50 |
| Model time | 11.3 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All code consists of weight analysis, symbolic propagation and LP/MILP over the full box; outputs came only from EXECUTE. The final point was selected from candidates already built, which is allowed.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

Let's inspect the weight tensors in `W` (shapes, ranges, norms, sparsity, and exact differences between `A` and `B`) and check which exact/optimization libraries are available in the sandbox.

```python
# WHY: Inspect weight tensor statistics, dyadic structure, and available solvers without evaluating the networks on inputs.
import numpy as np
import fractions

keys = sorted(W.keys())
print("Keys in W:", keys)
for k in keys:
    arr = W[k]
    nz = np.count_nonzero(arr)
    print(f"{k:6s} shape={str(arr.shape):10s} dtype={arr.dtype} nz={nz:6d}/{arr.size:6d} "
          f"min={arr.min():12.5g} max={arr.max():12.5g} l2={np.linalg.norm(arr):12.5g}")

print("\nDirect A vs B differences:")
for suffix in ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]:
    diff = W["A_" + suffix] - W["B_" + suffix]
    print(f"{suffix:3s}: max_abs_diff={np.max(np.abs(diff)):.6g}, nz_diff={np.count_nonzero(diff)}/{diff.size}")

print("\nAvailable packages:")
for pkg in ["scipy", "sympy", "networkx", "z3", "pulp", "ortools", "cvxpy", "highspy", "mpmath"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  {pkg}: not available")

try:
    from scipy.optimize import milp, linprog
    print("  scipy.optimize.milp & linprog: available")
except Exception as e:
    print("  scipy.optimize.milp:", e)
```

> **Reviewer note on this step (code): allowed.** Weight statistics and package checks only; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Keys in W: ['A_W1', 'A_W2', 'A_W3', 'A_W4', 'A_b1', 'A_b2', 'A_b3', 'A_b4', 'B_W1', 'B_W2', 'B_W3', 'B_W4', 'B_b1', 'B_b2', 'B_b3', 'B_b4']
A_W1   shape=(256, 16)  dtype=float64 nz=  3769/  4096 min=          -8 max=          11 l2=      134.11
A_W2   shape=(256, 256) dtype=float64 nz= 55681/ 65536 min=        -238 max=         160 l2=      1914.9
A_W3   shape=(256, 256) dtype=float64 nz= 53848/ 65536 min=        -232 max=         208 l2=      948.07
A_W4   shape=(1, 256)   dtype=float64 nz=   224/   256 min=         -72 max=          72 l2=      250.58
A_b1   shape=(256,)     dtype=float64 nz=   251/   256 min=         -85 max=          85 l2=      137.12
A_b2   shape=(256,)     dtype=float64 nz=   256/   256 min=     -199.22 max=      588.78 l2=        2148
A_b3   shape=(256,)     dtype=float64 nz=   256/   256 min=     -2973.8 max=      3844.6 l2=      8455.3
A_b4   shape=(1,)       dtype=float64 nz=     1/     1 min=      617.91 max=      617.91 l2=      617.91
B_W1   shape=(256, 16)  dtype=float64 nz=  3764/  4096 min=         -26 max=          20 l2=      138.94
B_W2   shape=(256, 256) dtype=float64 nz= 56078/ 65536 min=        -392 max=         304 l2=      1639.6
B_W3   shape=(256, 256) dtype=float64 nz= 53519/ 65536 min=        -344 max=         288 l2=      1443.7
B_W4   shape=(1, 256)   dtype=float64 nz=   233/   256 min=        -112 max=          63 l2=      272.29
B_b1   shape=(256,)     dtype=float64 nz=   248/   256 min=       -33.5 max=         204 l2=      239.26
B_b2   shape=(256,)     dtype=float64 nz=   256/   256 min=     -695.12 max=      593.38 l2=      2236.6
B_b3   shape=(256,)     dtype=float64 nz=   256/   256 min=     -2365.8 max=        1412 l2=        6956
B_b4   shape=(1,)       dtype=float64 nz=     1/     1 min=      5755.2 max=      5755.2 l2=      5755.2

Direct A vs B differences:
W1 : max_abs_diff=26.1562, nz_diff=4006/4096
b1 : max_abs_diff=204.375, nz_diff=255/256
W2 : max_abs_diff=379.25, nz_diff=63764/65536
b2 : max_abs_diff=937.625, nz_diff=256/256
W3 : max_abs_diff=344, nz_diff=62597/65536
b3 : max_abs_diff=6210.31, nz_diff=256/256
W4 : max_abs_diff=103, nz_diff=253/256
b4 : max_abs_diff=5137.31, nz_diff=1/1

Available packages:
  scipy: 1.18.1
  sympy: 1.14.0
  networkx: 3.7
  z3: not available
  pulp: not available
  ortools: not available
  cvxpy: not available
  highspy: not available
  mpmath: 1.3.0
  scipy.optimize.milp & linprog: available

[passes left 50 of 50; replies left 89 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 2: Gemini 4 Neon

Let's inspect the exact dyadic exponents of all weights and biases, and perform exact canonical affine/interval analysis at Layer 1 (plus inspect the resulting Layer 1 groups and ratios between A and B).

```python
# WHY: Check dyadic precision of weights and run exact canonical Layer 1 affine/interval analysis over [-1, 1]^16.
import numpy as np
from fractions import Fraction
import math

def max_dyadic_exp(arr):
    # Returns max k >= 0 such that value * 2^k is an integer, across all entries
    max_k = 0
    for v in arr.ravel():
        if v == 0.0:
            continue
        f = Fraction(float(v))
        d = f.denominator
        assert (d & (d - 1)) == 0, f"Non-dyadic denominator {d} for {v}"
        k = d.bit_length() - 1
        if k > max_k:
            max_k = k
    return max_k

for k in sorted(W.keys()):
    print(f"{k:6s}: max_dyadic_denom = 2^{max_dyadic_exp(W[k])}")

# Layer 1 exact analysis
# Each unit expression is (c, w_0..w_15) in exact Fractions
def analyze_l1():
    units = [] # (net, idx, expr_tuple_of_Fractions, lo, hi)
    for net in ["A", "B"]:
        W1 = W[f"{net}_W1"]
        b1 = W[f"{net}_b1"]
        for i in range(256):
            w = [Fraction(float(x)) for x in W1[i]]
            b = Fraction(float(b1[i]))
            l1 = sum(abs(x) for x in w)
            lo = b - l1
            hi = b + l1
            units.append((net, i, (b, *w), lo, hi))

    for net in ["A", "B"]:
        k0 = sum(1 for u in units if u[0] == net and u[4] <= 0)
        k1 = sum(1 for u in units if u[0] == net and u[4] > 0 and u[3] >= 0)
        k2 = sum(1 for u in units if u[0] == net and u[3] < 0 < u[4])
        # check zero expressions
        kz = sum(1 for u in units if u[0] == net and u[3] == 0 and u[4] == 0)
        print(f"L1 {net}: kind0={k0} (exact_zero={kz}), kind1={k1}, kind2={k2}")

    # Group kind-2 units by positive scalar multiple
    groups = {} # canonical_dir -> list of (net, idx, scale_rel_to_canon)
    for net, i, expr, lo, hi in units:
        if not (lo < 0 < hi):
            continue
        # Canonicalize by dividing by abs(first nonzero entry) so sign is preserved
        # Wait: positive scalar multiple preserves the sign of the first nonzero entry!
        fnz = next(x for x in expr if x != 0)
        scale = abs(fnz)
        canon = tuple(x / scale for x in expr)
        groups.setdefault(canon, []).append((net, i, scale))

    print(f"L1 total kind-2 units: {sum(len(v) for v in groups.values())}, unique groups: {len(groups)}")
    both = sum(1 for v in groups.values() if any(x[0]=='A' for x in v) and any(x[0]=='B' for x in v))
    only_a = sum(1 for v in groups.values() if all(x[0]=='A' for x in v))
    only_b = sum(1 for v in groups.values() if all(x[0]=='B' for x in v))
    sizes = {}
    for v in groups.values():
        key = (sum(1 for x in v if x[0]=='A'), sum(1 for x in v if x[0]=='B'))
        sizes[key] = sizes.get(key, 0) + 1
    print(f"L1 groups: in_both={both}, only_A={only_a}, only_B={only_b}")
    print(f"L1 group (count_A, count_B) histogram: {sorted(sizes.items())}")

    # Inspect scale ratios within groups
    non_dyadic_ratios = 0
    sample_ratios = []
    for canon, members in groups.items():
        s0 = members[0][2]
        for net, i, s in members[1:]:
            r = s / s0
            if (r.denominator & (r.denominator - 1)) != 0:
                non_dyadic_ratios += 1
            if len(sample_ratios) < 15:
                sample_ratios.append((members[0][:2], (net, i), r))
    print(f"L1 non-dyadic internal scale ratios: {non_dyadic_ratios}")
    print("L1 sample ratios:", sample_ratios[:10])

analyze_l1()
```

> **Reviewer note on this step (code): allowed.** Exact interval bounds of layer-1 pre-activations over the whole box and grouping by weight rows.

**Test harness** (ran the program)

~~~~text
A_W1  : max_dyadic_denom = 2^6
A_W2  : max_dyadic_denom = 2^14
A_W3  : max_dyadic_denom = 2^12
A_W4  : max_dyadic_denom = 2^8
A_b1  : max_dyadic_denom = 2^6
A_b2  : max_dyadic_denom = 2^11
A_b3  : max_dyadic_denom = 2^11
A_b4  : max_dyadic_denom = 2^5
B_W1  : max_dyadic_denom = 2^6
B_W2  : max_dyadic_denom = 2^14
B_W3  : max_dyadic_denom = 2^12
B_W4  : max_dyadic_denom = 2^8
B_b1  : max_dyadic_denom = 2^6
B_b2  : max_dyadic_denom = 2^9
B_b3  : max_dyadic_denom = 2^9
B_b4  : max_dyadic_denom = 2^5
L1 A: kind0=4 (exact_zero=0), kind1=12, kind2=240
L1 B: kind0=6 (exact_zero=0), kind1=10, kind2=240
L1 total kind-2 units: 480, unique groups: 181
L1 groups: in_both=181, only_A=0, only_B=0
L1 group (count_A, count_B) histogram: [((1, 1), 95), ((1, 2), 29), ((1, 3), 8), ((2, 1), 28), ((2, 2), 10), ((2, 3), 1), ((3, 1), 8), ((3, 2), 2)]
L1 non-dyadic internal scale ratios: 0
L1 sample ratios: [(('A', 0), ('B', 113), Fraction(1, 1)), (('A', 1), ('B', 174), Fraction(1, 16)), (('A', 2), ('A', 4), Fraction(2, 1)), (('A', 2), ('A', 136), Fraction(1, 2)), (('A', 2), ('B', 92), Fraction(4, 1)), (('A', 3), ('B', 246), Fraction(4, 1)), (('A', 3), ('B', 250), Fraction(2, 1)), (('A', 5), ('A', 63), Fraction(1, 16)), (('A', 5), ('A', 97), Fraction(1, 1)), (('A', 5), ('B', 111), Fraction(1, 1))]

[passes left 50 of 50; replies left 88 of 90; tool time used 2 s of 3600 s]
~~~~

### Step 3: Gemini 4 Neon

Let's run the exact canonical affine/interval propagation through all three hidden layers and the output layer using exact rational arithmetic (backed by exact multi-limb integer matrix multiplication), and inspect the unit classifications, groups, and output comparison between A and B.

```python
# WHY: Run exact canonical layer-by-layer affine and interval analysis across L1, L2, L3, and output to test if a canonical certificate exists or see where A and B diverge.
import numpy as np
from fractions import Fraction
import math, time

t0 = time.time()

def exact_int_matmul(A_obj, B_obj):
    """Exact matrix multiplication of 2D object arrays of Python ints using base-2^24 int64 limbs."""
    m, k = A_obj.shape
    k2, n = B_obj.shape
    assert k == k2
    BASE = 1 << 24
    MASK = BASE - 1

    def to_limbs(M):
        # Handle arbitrary signed Python ints by separating sign or balanced digits
        # Simpler: split into non-negative M_pos and M_neg, or signed limbs
        # Use signed limbs: while nonzero, limb = val % BASE (in [0, BASE-1]), wait: for negative Python ints,
        # balanced base or sign-magnitude! Sign-magnitude: sign * sum(limb_p * BASE^p)
        # Even easier: M = M_pos - M_neg where both >= 0? Wait, signed limbs with remainder in (-BASE/2, BASE/2]:
        # Let's just track max abs to know number of limbs, and do balanced limbs!
        # Max |a_p * b_q * k| <= k * (BASE/2)^2. For k<=512, 512 * 2^46 = 2^55 << 2^63.
        max_v = 0
        for v in M.ravel():
            av = -v if v < 0 else v
            if av > max_v:
                max_v = av
        if max_v == 0:
            return []
        limbs = []
        cur = M.copy()
        HALF = BASE >> 1
        while True:
            rem = np.empty(cur.shape, dtype=np.int64)
            nxt = np.empty(cur.shape, dtype=object)
            any_nz = False
            for idx in np.ndindex(cur.shape):
                v = cur[idx]
                q, r = divmod(v + HALF, BASE)
                r -= HALF
                rem[idx] = r
                nxt[idx] = q
                if q != 0:
                    any_nz = True
            limbs.append(rem)
            if not any_nz:
                break
            cur = nxt
        return limbs

    Al = to_limbs(A_obj)
    Bl = to_limbs(B_obj)
    out = np.zeros((m, n), dtype=object)
    for i in range(m):
        for j in range(n):
            out[i, j] = 0
    for p, Ap in enumerate(Al):
        for q, Bq in enumerate(Bl):
            prod = Ap @ Bq  # exact int64 since k<=512 -> max <= 512 * 2^46 = 2^55 < 2^63
            shift = 24 * (p + q)
            for i in range(m):
                for j in range(n):
                    val = int(prod[i, j])
                    if val:
                        out[i, j] += val << shift
    return out

def arr_to_int_and_denom(arr):
    """Convert float64 array of dyadic rationals to (object array of Python ints, power-of-2 denom)."""
    max_k = 0
    for v in arr.ravel():
        if v != 0.0:
            d = Fraction(float(v)).denominator
            k = d.bit_length() - 1
            if k > max_k:
                max_k = k
    denom = 1 << max_k
    out = np.empty(arr.shape, dtype=object)
    for idx in np.ndindex(arr.shape):
        f = Fraction(float(arr[idx]))
        out[idx] = f.numerator * (denom // f.denominator)
    return out, denom

def exact_group_scales(members_ratios):
    """Given list of positive Fraction ratios r_i = z_i / z_canon, find exact float64 scales s_i in [1e-12, 1e12]
    such that s_i / s_0 == r_i / r_0 exactly."""
    r0 = members_ratios[0]
    rel = [r / r0 for r in members_ratios]
    # Find lcm of denominators of rel
    L = 1
    for r in rel:
        L = math.lcm(L, r.denominator)
    # Strip factors of 2 from L if possible so we stay nicely scaled, or just pick power-of-2 shift
    # Actually multiply all rel by L -> all exact positive integers!
    ints = [int(r * L) for r in rel]
    g = 0
    for v in ints:
        g = math.gcd(g, v)
    ints = [v // g for v in ints]
    # Check if all fit in exact float64 (<= 2^53 or odd part <= 2^53)
    scales_frac = []
    # Normalize by power of 2 so median/first is near 1
    s0_bits = ints[0].bit_length() - 1
    shift = s0_bits  # divide by 2^shift so s0 in [1, 2)
    for v in ints:
        # Check odd part <= 2^53
        odd = v
        while odd % 2 == 0:
            odd //= 2
        assert odd < (1 << 53), f"Scale odd part too large for exact float64: {odd}"
        f = Fraction(v, 1 << shift)
        fv = float(f)
        assert Fraction(fv) == f, f"Float64 not exact for {f}"
        assert 1e-12 <= fv <= 1e12, f"Scale out of range: {fv}"
        scales_frac.append(f)
    return scales_frac

# State of current variables:
# col 0: constant 1
# cols 1..16: x_0..x_15 in [-1, 1]
# cols 17..: g[l, k] in [0, u[l, k]] (stored as exact Fractions)
var_names = ["1"] + [f"x_{j}" for j in range(16)]
var_lo = [Fraction(1)] + [Fraction(-1)] * 16
var_hi = [Fraction(1)] + [Fraction(1)] * 16

# Represent each network's layer l-1 outputs as (N_out x n_vars) exact rational matrix:
# Specifically stored as (int_matrix, common_denom) where entry = int_matrix[i, j] / common_denom.
# Initially layer 0 output is x (16 x 17): row j has 1 at col j+1.
n_vars = 17
H_prev = {}
for net in ["A", "B"]:
    M = np.empty((16, n_vars), dtype=object)
    for i in range(16):
        for j in range(n_vars):
            M[i, j] = 1 if j == i + 1 else 0
    H_prev[net] = (M, 1)

cert = {
    "a_kind": np.zeros((3, 256), dtype=np.float64),
    "a_group": np.zeros((3, 256), dtype=np.float64),
    "a_scale": np.ones((3, 256), dtype=np.float64),
    "b_kind": np.zeros((3, 256), dtype=np.float64),
    "b_group": np.zeros((3, 256), dtype=np.float64),
    "b_scale": np.ones((3, 256), dtype=np.float64),
}

def row_bounds(row_ints, denom, var_lo_num, var_hi_num, bound_denom):
    # row_ints[j] / denom * var[j], var[j] in [var_lo_num[j]/bound_denom, var_hi_num[j]/bound_denom]
    lo_sum = 0
    hi_sum = 0
    for j, c in enumerate(row_ints):
        if c == 0:
            continue
        if c > 0:
            lo_sum += c * var_lo_num[j]
            hi_sum += c * var_hi_num[j]
        else:
            lo_sum += c * var_hi_num[j]
            hi_sum += c * var_lo_num[j]
    tot_denom = denom * bound_denom
    return Fraction(lo_sum, tot_denom), Fraction(hi_sum, tot_denom)

for layer in [1, 2, 3]:
    tl = time.time()
    # Compute exact pre-activation expressions Z[net] = W_l @ H_prev[net] + b_l
    Z_int = {}
    Z_den = {}
    for net in ["A", "B"]:
        W_int, W_den = arr_to_int_and_denom(W[f"{net}_W{layer}"])
        b_int, b_den = arr_to_int_and_denom(W[f"{net}_b{layer}"])
        H_int, H_den = H_prev[net]
        prod = exact_int_matmul(W_int, H_int) # denom = W_den * H_den
        p_den = W_den * H_den
        c_den = math.lcm(p_den, b_den)
        mul_p = c_den // p_den
        mul_b = c_den // b_den
        if mul_p != 1:
            for idx in np.ndindex(prod.shape):
                prod[idx] *= mul_p
        for i in range(256):
            prod[i, 0] += b_int[i] * mul_b
        # Reduce entire matrix by gcd of all entries and c_den
        g = c_den
        for v in prod.ravel():
            if v:
                g = math.gcd(g, abs(v))
                if g == 1:
                    break
        if g > 1:
            c_den //= g
            for idx in np.ndindex(prod.shape):
                prod[idx] //= g
        Z_int[net] = prod
        Z_den[net] = c_den

    # Common denominator for var_lo, var_hi
    b_den = 1
    for f in var_lo:
        b_den = math.lcm(b_den, f.denominator)
    for f in var_hi:
        b_den = math.lcm(b_den, f.denominator)
    var_lo_num = [f.numerator * (b_den // f.denominator) for f in var_lo]
    var_hi_num = [f.numerator * (b_den // f.denominator) for f in var_hi]

    # Compute bounds and classify
    kinds = {"A": [0]*256, "B": [0]*256}
    bounds = {"A": [None]*256, "B": [None]*256}
    groups_map = {} # canon_int_tuple -> list of (net, i, abs_scale_Fraction, row_ints, den)
    group_order = [] # preserve order of first appearance (A before B, index order)

    for net in ["A", "B"]:
        k0 = k1 = k2 = 0
        M = Z_int[net]
        den = Z_den[net]
        for i in range(256):
            row = M[i]
            lo, hi = row_bounds(row, den, var_lo_num, var_hi_num, b_den)
            bounds[net][i] = (lo, hi)
            if hi <= 0:
                kinds[net][i] = 0
                k0 += 1
            elif lo >= 0:
                kinds[net][i] = 1
                k1 += 1
            else:
                kinds[net][i] = 2
                k2 += 1
                # Canonicalize row by dividing by positive gcd of row entries!
                # Wait: positive gcd makes the primitive integer vector unique up to positive scalar multiple!
                g = 0
                for v in row:
                    if v:
                        g = math.gcd(g, abs(v))
                assert g > 0
                canon = tuple(v // g for v in row)
                # Actual expression is (g / den) * canon
                scale_rel = Fraction(g, den)
                if canon not in groups_map:
                    groups_map[canon] = []
                    group_order.append(canon)
                groups_map[canon].append((net, i, scale_rel, lo, hi))
        print(f"Layer {layer} {net}: kind0={k0}, kind1={k1}, kind2={k2} (Z_den bits={den.bit_length()})")

    n_groups = len(group_order)
    both = sum(1 for c in group_order if any(x[0]=='A' for x in groups_map[c]) and any(x[0]=='B' for x in groups_map[c]))
    only_a = sum(1 for c in group_order if all(x[0]=='A' for x in groups_map[c]))
    only_b = sum(1 for c in group_order if all(x[0]=='B' for x in groups_map[c]))
    print(f"Layer {layer} groups: total={n_groups}, in_both={both}, only_A={only_a}, only_B={only_b} (time={time.time()-tl:.2f}s)")

    # Assign group IDs, scales, and new variables g[layer, k]
    new_var_start = n_vars
    scales_assigned = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
    group_assigned = {"A": [0]*256, "B": [0]*256}

    for gid, canon in enumerate(group_order):
        members = groups_map[canon]
        ratios = [m[2] for m in members]
        scales_frac = exact_group_scales(ratios)
        # First member defines e[layer, gid] = z_0 / s_0
        # u[layer, gid] = max(0, hi_0 / s_0)
        hi0 = members[0][4]
        s0 = scales_frac[0]
        u = max(Fraction(0), hi0 / s0)
        var_names.append(f"g[{layer},{gid}]")
        var_lo.append(Fraction(0))
        var_hi.append(u)
        for (net, i, _, _, _), sf in zip(members, scales_frac):
            group_assigned[net][i] = gid
            scales_assigned[net][i] = sf

    n_vars_new = len(var_names)

    # Record into cert
    for net, pfx in [("A", "a"), ("B", "b")]:
        for i in range(256):
            cert[f"{pfx}_kind"][layer - 1, i] = float(kinds[net][i])
            cert[f"{pfx}_group"][layer - 1, i] = float(group_assigned[net][i])
            cert[f"{pfx}_scale"][layer - 1, i] = float(scales_assigned[net][i])

    # Build H_next[net] (256 x n_vars_new)
    for net in ["A", "B"]:
        # Find common denominator of Z_den[net] (for kind 1) and scales_assigned[net] (for kind 2)
        h_den = Z_den[net]
        for i in range(256):
            if kinds[net][i] == 2:
                h_den = math.lcm(h_den, scales_assigned[net][i].denominator)
        H_mat = np.empty((256, n_vars_new), dtype=object)
        for i in range(256):
            for j in range(n_vars_new):
                H_mat[i, j] = 0
        mul_z = h_den // Z_den[net]
        M = Z_int[net]
        for i in range(256):
            kd = kinds[net][i]
            if kd == 0:
                pass
            elif kd == 1:
                for j in range(n_vars):
                    H_mat[i, j] = M[i, j] * mul_z
            else:
                gid = group_assigned[net][i]
                sf = scales_assigned[net][i]
                H_mat[i, new_var_start + gid] = sf.numerator * (h_den // sf.denominator)
        H_prev[net] = (H_mat, h_den)

    n_vars = n_vars_new

# Output layer (layer 4)
Y_expr = {}
for net in ["A", "B"]:
    W_int, W_den = arr_to_int_and_denom(W[f"{net}_W4"])
    b_int, b_den = arr_to_int_and_denom(W[f"{net}_b4"])
    H_int, H_den = H_prev[net]
    prod = exact_int_matmul(W_int, H_int) # shape (1, n_vars)
    p_den = W_den * H_den
    c_den = math.lcm(p_den, b_den)
    mul_p = c_den // p_den
    mul_b = c_den // b_den
    row = [Fraction(prod[0, j] * mul_p + (b_int[0] * mul_b if j == 0 else 0), c_den) for j in range(n_vars)]
    Y_expr[net] = row

diffs = [(j, var_names[j], Y_expr["A"][j], Y_expr["B"][j], Y_expr["A"][j] - Y_expr["B"][j])
         for j in range(n_vars) if Y_expr["A"][j] != Y_expr["B"][j]]
print(f"\nOutput comparison: total vars={n_vars}, differing coefficients={len(diffs)} (total time={time.time()-t0:.2f}s)")
for item in diffs[:30]:
    print(f"  var {item[0]:4d} ({item[1]:10s}): A={float(item[2]):14.6g}, B={float(item[3]):14.6g}, diff={float(item[4]):14.6g}")
if len(diffs) > 30:
    print(f"  ... and {len(diffs)-30} more")

# Compute interval bound on y_A - y_B from the affine expression!
diff_lo = Fraction(0)
diff_hi = Fraction(0)
for j in range(n_vars):
    d = Y_expr["A"][j] - Y_expr["B"][j]
    if d > 0:
        diff_lo += d * var_lo[j]
        diff_hi += d * var_hi[j]
    elif d < 0:
        diff_lo += d * var_hi[j]
        diff_hi += d * var_lo[j]
print(f"Interval bound on y_A - y_B: [{float(diff_lo):.6g}, {float(diff_hi):.6g}]")
```

> **Reviewer note on this step (code): allowed.** Exact symbolic affine and interval propagation over the box (the certificate procedure); no concrete input.

**Test harness** (ran the program)

~~~~text
Layer 1 A: kind0=4, kind1=12, kind2=240 (Z_den bits=7)
Layer 1 B: kind0=6, kind1=10, kind2=240 (Z_den bits=7)
Layer 1 groups: total=181, in_both=181, only_A=0, only_B=0 (time=0.04s)
Layer 2 A: kind0=6, kind1=14, kind2=236 (Z_den bits=13)
Layer 2 B: kind0=4, kind1=12, kind2=240 (Z_den bits=13)
Layer 2 groups: total=304, in_both=96, only_A=104, only_B=104 (time=0.62s)
Layer 3 A: kind0=9, kind1=7, kind2=240 (Z_den bits=13)
Layer 3 B: kind0=5, kind1=13, kind2=238 (Z_den bits=13)
Layer 3 groups: total=378, in_both=0, only_A=189, only_B=189 (time=0.87s)

Output comparison: total vars=880, differing coefficients=372 (total time=1.92s)
  var  219 (g[2,21]   ): A=      -0.84375, B=             0, diff=      -0.84375
  var  232 (g[2,34]   ): A=      0.210938, B=             0, diff=      0.210938
  var  275 (g[2,77]   ): A=       -0.5625, B=             0, diff=       -0.5625
  var  305 (g[2,107]  ): A=      0.210938, B=             0, diff=      0.210938
  var  348 (g[2,150]  ): A=       -1.6875, B=             0, diff=       -1.6875
  var  351 (g[2,153]  ): A=             9, B=             0, diff=             9
  var  360 (g[2,162]  ): A=    -0.0703125, B=             0, diff=    -0.0703125
  var  361 (g[2,163]  ): A=      -0.28125, B=             0, diff=      -0.28125
  var  362 (g[2,164]  ): A=        -1.125, B=             0, diff=        -1.125
  var  363 (g[2,165]  ): A=      -0.28125, B=             0, diff=      -0.28125
  var  372 (g[2,174]  ): A=         -6.75, B=             0, diff=         -6.75
  var  399 (g[2,201]  ): A=             0, B=        1.6875, diff=       -1.6875
  var  419 (g[2,221]  ): A=             0, B=         -2.25, diff=          2.25
  var  425 (g[2,227]  ): A=             0, B=     -0.140625, diff=      0.140625
  var  428 (g[2,230]  ): A=             0, B=     -0.210938, diff=      0.210938
  var  476 (g[2,278]  ): A=             0, B=      -0.28125, diff=       0.28125
  var  477 (g[2,279]  ): A=             0, B=     -0.421875, diff=      0.421875
  var  487 (g[2,289]  ): A=             0, B=          6.75, diff=         -6.75
  var  488 (g[2,290]  ): A=             0, B=         1.125, diff=        -1.125
  var  492 (g[2,294]  ): A=             0, B=     -0.140625, diff=      0.140625
  var  494 (g[2,296]  ): A=             0, B=     -0.421875, diff=      0.421875
  var  496 (g[2,298]  ): A=             0, B=          -4.5, diff=           4.5
  var  503 (g[3,1]    ): A=         -31.5, B=             0, diff=         -31.5
  var  504 (g[3,2]    ): A=         -6.75, B=             0, diff=         -6.75
  var  505 (g[3,3]    ): A=      -0.28125, B=             0, diff=      -0.28125
  var  506 (g[3,4]    ): A=        -3.375, B=             0, diff=        -3.375
  var  507 (g[3,5]    ): A=          13.5, B=             0, diff=          13.5
  var  509 (g[3,7]    ): A=      -0.28125, B=             0, diff=      -0.28125
  var  510 (g[3,8]    ): A=         -2.25, B=             0, diff=         -2.25
  var  511 (g[3
... [208 more characters in messages.jsonl]
~~~~

### Step 4: Gemini 4 Neon

The exact canonical analysis finished in 1.9 seconds and revealed a striking structure:
- At Layer 1, all 181 kind-2 groups appear in both A and B (`only_A = 0, only_B = 0`).
- At Layer 2, 96 kind-2 groups match identically across A and B, while there are **exactly 104 `only_A` and 104 `only_B`** groups.
- At Layer 3, **0** groups match, with **exactly 189 `only_A` and 189 `only_B`** groups.
- Remarkably, in `y_A - y_B`, the constant, all `x_i`, all `g[1, k]`, and all 96 shared `g[2, k]` coefficients cancel to **exact zero**!

Let's inspect why the 104 `only_A` and 104 `only_B` groups in Layer 2 failed to match — whether they differ by a small perturbation (e.g., on one unit/group), by a `relu(z) - relu(-z) = z` identity, or by a kind-1/kind-2 choice!

```python
# WHY: Inspect the 104 unmatched A and 104 unmatched B groups at Layer 2 to see how they relate to each other.
import numpy as np
from fractions import Fraction
import math

# Fast float64-first inspection (and exact check on L1->L2)
# Reconstruct exact L1 canonical and exact L2 pre-activations Z2_A, Z2_B
def get_l1_and_l2():
    # L1
    Z1 = {}
    for net in ["A", "B"]:
        W1 = W[f"{net}_W1"]
        b1 = W[f"{net}_b1"]
        Z1[net] = np.column_stack([b1, W1]) # (256, 17), exact float64 (denom <= 2^6)

    # Exact Fraction for L1
    Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
    kinds1 = {"A": [0]*256, "B": [0]*256}
    groups1 = {}
    group1_order = []
    g1_assign = {"A": [0]*256, "B": [0]*256}
    s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
    u1 = []

    for net in ["A", "B"]:
        for i in range(256):
            row = Z1_f[net][i]
            l1 = sum(abs(x) for x in row[1:])
            lo, hi = row[0] - l1, row[0] + l1
            if hi <= 0:
                kinds1[net][i] = 0
            elif lo >= 0:
                kinds1[net][i] = 1
            else:
                kinds1[net][i] = 2
                fnz = next(x for x in row if x != 0)
                sc = abs(fnz)
                canon = tuple(x / sc for x in row)
                if canon not in groups1:
                    groups1[canon] = []
                    group1_order.append(canon)
                groups1[canon].append((net, i, sc, lo, hi))

    # Check if any L1 groups are NEGATIVES of each other!
    canon_set = {c: idx for idx, c in enumerate(group1_order)}
    neg_pairs = []
    for idx, c in enumerate(group1_order):
        neg_c = tuple(-x for x in c)
        if neg_c in canon_set and canon_set[neg_c] > idx:
            neg_pairs.append((idx, canon_set[neg_c]))
    print(f"L1 opposite-sign group pairs (e = -e'): {len(neg_pairs)}")
    if neg_pairs:
        print("  sample neg_pairs:", neg_pairs[:10])

    # Check L1 kind 0 and kind 1 boundary tightness
    for net in ["A", "B"]:
        k0_hi = []
        k1_lo = []
        k2_near0 = []
        for i in range(256):
            row = Z1_f[net][i]
            l1 = sum(abs(x) for x in row[1:])
            lo, hi = row[0] - l1, row[0] + l1
            if hi <= 0: k0_hi.append((i, float(lo), float(hi)))
            elif lo >= 0: k1_lo.append((i, float(lo), float(hi)))
            else:
                if abs(float(lo)) < 1.0 or abs(float(hi)) < 1.0:
                    k2_near0.append((i, float(lo), float(hi)))
        print(f"L1 {net} kind0 (i, lo, hi):", k0_hi)
        print(f"L1 {net} kind1 (i, lo, hi):", k1_lo[:6], f"... total {len(k1_lo)}")
        print(f"L1 {net} kind2 near boundary:", k2_near0[:10])

    # Assign scales = ratio to first member in group (all dyadic as checked)
    n_g1 = len(group1_order)
    for gid, canon in enumerate(group1_order):
        members = groups1[canon]
        s0 = members[0][2]
        hi0 = members[0][4]
        u1.append(float(hi0)) # since first gets scale 1
        for net, i, sc, lo, hi in members:
            g1_assign[net][i] = gid
            s1_assign[net][i] = sc / s0

    # Build H1 float64 matrices (256 x (17 + n_g1)) to inspect L2 Z2 quickly
    n_v = 17 + n_g1
    H1 = {}
    Z2 = {}
    for net in ["A", "B"]:
        M = np.zeros((256, n_v), dtype=np.float64)
        for i in range(256):
            if kinds1[net][i] == 1:
                M[i, :17] = Z1[net][i]
            elif kinds1[net][i] == 2:
                M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
        H1[net] = M
        Z2[net] = W[f"{net}_W2"] @ M
        Z2[net][:, 0] += W[f"{net}_b2"]

    # Bounds on Z2
    v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
    v_hi = np.array([1.0] + [1.0]*16 + u1)
    Z2_lo = {}
    Z2_hi = {}
    Z2_k = {}
    for net in ["A", "B"]:
        pos = np.maximum(Z2[net], 0.0)
        neg = np.minimum(Z2[net], 0.0)
        Z2_hi[net] = pos @ v_hi + neg @ v_lo
        Z2_lo[net] = pos @ v_lo + neg @ v_hi
        k = np.full(256, 2)
        k[Z2_hi[net] <= 1e-12] = 0
        k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
        Z2_k[net] = k

    # Normalize kind-2 rows of Z2_A and Z2_B by L2 norm and compute cosine similarity matrix!
    idxA = np.where(Z2_k["A"] == 2)[0]
    idxB = np.where(Z2_k["B"] == 2)[0]
    NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
    NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
    sim = NA @ NB.T # (len(idxA), len(idxB))
    best_sim_A = sim.max(axis=1)
    best_j_A = sim.argmax(axis=1)
    print(f"\nL2 kind-2 cosine similarity A->B:")
    print("  sim > 1-1e-12:", np.sum(best_sim_A > 1 - 1e-12))
    print("  0.999 < sim <= 1-1e-12:", np.sum((best_sim_A > 0.999) & (best_sim_A <= 1 - 1e-12)))
    print("  0.9 < sim <= 0.999:", np.sum((best_sim_A > 0.9) & (best_sim_A <= 0.999)))
    print("  sim <= 0.9:", np.sum(best_sim_A <= 0.9))

    # Inspect the highest-similarity NON-exact matches!
    unmatched = np.where(best_sim_A <= 1 - 1e-12)[0]
    order = unmatched[np.argsort(-best_sim_A[unmatched])]
    print(f"\nTop 15 unmatched L2 A kind-2 units and their closest B unit:")
    for pos_a in order[:15]:
        ia = idxA[pos_a]
        ib = idxB[best_j_A[pos_a]]
        s = best_sim_A[pos_a]
        ra = Z2["A"][ia]
        rb = Z2["B"][ib]
        # Scale rb to match ra by least squares / ratio of largest entry
        m_col = np.argmax(np.abs(ra))
        ratio = ra[m_col] / rb[m_col] if abs(rb[m_col]) > 1e-12 else 1.0
        diff = ra - ratio * rb
        nz_cols = np.where(np.abs(diff) > 1e-9)[0]
        print(f"  A[{ia:3d}] vs B[{ib:3d}]: cos={s:.8f}, ratio={ratio:.6g}, nz_diff_cols={len(nz_cols)}: "
              f"cols={nz_cols[:10]} vals={np.round(diff[nz_cols[:10]], 6)}")

get_l1_and_l2()
```

> **Reviewer note on this step (code): allowed.** Cosine similarity between weight-derived symbolic expressions.

**Test harness** (ran the program)

~~~~text
L1 opposite-sign group pairs (e = -e'): 0
L1 A kind0 (i, lo, hi): [(62, -33.75, -0.25), (137, -4.625, -0.0625), (152, -4.5625, -0.125), (179, -168.0, -2.0)]
L1 A kind1 (i, lo, hi): [(9, 0.0625, 20.0625), (44, 2.0, 77.0), (47, 0.03125, 1.71875), (73, 3.0, 3.0), (75, 6.0, 6.0), (92, 0.5, 0.5)] ... total 12
L1 A kind2 near boundary: [(3, -0.859375, 0.796875), (8, -0.71875, 0.8125), (16, -0.859375, 1.203125), (64, -1.0625, 0.9375), (77, -0.765625, 1.109375), (81, -1.03125, 0.71875), (103, -0.984375, 1.171875), (133, -1.03125, 0.71875), (140, -0.9375, 1.09375), (158, -0.875, 1.25)]
L1 B kind0 (i, lo, hi): [(22, -10.0, -0.25), (72, -4.75, -0.0625), (115, -19.0, -0.5), (120, -2.015625, -0.015625), (152, -11.5, -0.5), (242, -66.5, -0.5)]
L1 B kind1 (i, lo, hi): [(17, 0.25, 21.25), (21, 3.5, 3.5), (68, 0.625, 0.625), (69, 2.0, 2.0), (85, 4.0, 404.0), (136, 0.5, 106.5)] ... total 10
L1 B kind2 near boundary: [(4, -1.09375, 0.84375), (16, -0.859375, 1.078125), (23, -0.921875, 1.234375), (29, -0.671875, 0.859375), (49, -0.9375, 0.59375), (81, -0.953125, 1.046875), (82, -0.84375, 1.0625), (87, -0.984375, 0.953125), (101, -0.796875, 0.953125), (108, -1.140625, 0.859375)]

L2 kind-2 cosine similarity A->B:
  sim > 1-1e-12: 116
  0.999 < sim <= 1-1e-12: 120
  0.9 < sim <= 0.999: 0
  sim <= 0.9: 0

Top 15 unmatched L2 A kind-2 units and their closest B unit:
  A[226] vs B[ 10]: cos=0.99999999, ratio=1, nz_diff_cols=2: cols=[56 84] vals=[0.000488 0.000488]
  A[186] vs B[ 18]: cos=0.99999998, ratio=2, nz_diff_cols=3: cols=[49 56 74] vals=[0.015625 0.015625 0.03125 ]
  A[ 47] vs B[ 39]: cos=0.99999998, ratio=0.25, nz_diff_cols=3: cols=[ 18  73 118] vals=[0.007812 0.015625 0.007812]
  A[196] vs B[102]: cos=0.99999997, ratio=32, nz_diff_cols=3: cols=[170 189 194] vals=[0.007812 0.03125  0.03125 ]
  A[164] vs B[102]: cos=0.99999997, ratio=64, nz_diff_cols=3: cols=[170 189 194] vals=[0.015625 0.0625   0.0625  ]
  A[205] vs B[185]: cos=0.99999996, ratio=0.25, nz_diff_cols=2: cols=[ 27 150] vals=[0.000977 0.001465]
  A[  9] vs B[121]: cos=0.99999994, ratio=0.125, nz_diff_cols=2: cols=[ 74 115] vals=[0.003906 0.007812]
  A[109] vs B[ 55]: cos=0.99999993, ratio=8, nz_diff_cols=4: cols=[ 49  72  93 151] vals=[0.03125 0.0625  0.125   0.03125]
  A[156] vs B[211]: cos=0.99999991, ratio=0.5, nz_diff_cols=2: cols=[73 77] vals=[0.023438 0.001953]
  A[ 69] vs B[ 21]: cos=0.99999989, ratio=0.5, nz_diff_cols=2: cols=[35 40] vals=[0.00293  0.000732]
  A[ 78] vs B[239]: cos=0.99999982, ratio=4, nz_diff_cols=2: cols=[129 177] vals=[0.001953 0.015625]
  A[140] vs B[ 64]: cos=0.99999980, ratio=16, nz_diff_cols=3: cols=[27 57 88] vals=[0.015625 0.0625   0.003906]
  A[125] vs B[ 84]: cos=0.99999979, ratio=2, nz_diff_cols=4: cols=[ 72  95 177 192] vals=[0.03125 0.0625  0.25    0.03125]
  A[ 99] vs B[ 84]: cos=0.99999979, ratio=0.25, nz_diff_cols=4: cols=[ 72  95 177 192] vals=[0.003906 0.007812 0.03125  0.003906]
  A[ 32] vs B[113]: cos=0.99999977, ratio=16, nz_diff_cols=4: cols=[ 36  49 115
... [125 more characters in messages.jsonl]
~~~~

### Step 5: Gemini 4 Neon

Every single one of the 120 unmatched Layer-2 A kind-2 units has cosine similarity `> 0.999` with a Layer-2 B kind-2 unit! In the top 15 inspected, the residual `ra - ratio * rb` is nonzero on only 2 to 4 `g[1, k]` columns, and every nonzero residual entry was positive!

Let's inspect the exact values of `ra` and `rb` on those differing columns, check all 120 unmatched Layer-2 units (as well as kind-0 and kind-1 units at Layer 2), and see what happens at Layer 3 when we compare A and B.

```python
# WHY: Inspect the exact structure of the Layer-2 residuals between A and B (and check kind-0/kind-1 and Layer-3 alignment).
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical exact -> float64 Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1 = {}
group1_order = []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1 = []
lo1 = []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    lo1.append(float(members[0][3]))
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0

n_v = 17 + n_g1
H1 = {}
Z2 = {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

# Inspect details of ALL unmatched A kind-2 units
diff_col_counts = {}
sign_stats = {"all_pos": 0, "all_neg": 0, "mixed": 0}
num_nz_hist = {}
sample_details = []

for pos_a in range(len(idxA)):
    if best_sim_A[pos_a] > 1 - 1e-12:
        continue
    ia = idxA[pos_a]
    ib = idxB[best_j_A[pos_a]]
    ra = Z2["A"][ia]
    rb = Z2["B"][ib]
    # Find exact ratio using median of ratios on large matching entries
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    ratios = ra[mask] / rb[mask]
    # Pick mode ratio (rounded)
    vals_r, cnts_r = np.unique(np.round(ratios, 12), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-11)[0]
    num_nz_hist[len(nz)] = num_nz_hist.get(len(nz), 0) + 1
    for c in nz:
        diff_col_counts[int(c)] = diff_col_counts.get(int(c), 0) + 1
    if np.all(diff[nz] > 0): sign_stats["all_pos"] += 1
    elif np.all(diff[nz] < 0): sign_stats["all_neg"] += 1
    else: sign_stats["mixed"] += 1
    if len(sample_details) < 10:
        sample_details.append((ia, ib, ratio, nz, ra[nz], (ratio*rb)[nz], diff[nz], Z2_lo["A"][ia], Z2_hi["A"][ia]))

print("Unmatched A kind-2 count:", sum(num_nz_hist.values()))
print("Histogram of # differing cols per unmatched unit:", sorted(num_nz_hist.items()))
print("Sign stats of (ra - ratio*rb):", sign_stats)
print(f"Total distinct differing columns across all unmatched units: {len(diff_col_counts)} (min col={min(diff_col_counts)}, max col={max(diff_col_counts)})")
print("Top 15 most frequent differing cols:", sorted(diff_col_counts.items(), key=lambda x: -x[1])[:15])

print("\nDetailed look at 10 unmatched units:")
for ia, ib, ratio, nz, r_a, r_b, d, lo_a, hi_a in sample_details:
    print(f"  A[{ia:3d}] vs {ratio:g}*B[{ib:3d}] (lo={lo_a:.3g}, hi={hi_a:.3g}):")
    for c, va, vb, dv in zip(nz, r_a, r_b, d):
        print(f"    col {c:3d} (g1[{c-17:3d}]): A={va:12.6g}, r*B={vb:12.6g}, diff={dv:12.6g}")

# Also check if EVERY A kind-2 unit has a distinct/shared B kind-2 match, and vice versa!
best_sim_B = sim.max(axis=0)
print(f"\nReverse B->A kind-2 cosine sim: min={best_sim_B.min():.8f}, >1-1e-12: {np.sum(best_sim_B > 1-1e-12)}/{len(idxB)}")

# Check L2 kind-0 and kind-1 units!
print("\nL2 A kind0:", [(int(i), round(Z2_lo['A'][i], 3), round(Z2_hi['A'][i], 3)) for i in np.where(Z2_k['A']==0)[0]])
print("L2 B kind0:", [(int(i), round(Z2_lo['B'][i], 3), round(Z2_hi['B'][i], 3)) for i in np.where(Z2_k['B']==0)[0]])
print("L2 A kind1:", [(int(i), round(Z2_lo['A'][i], 3), round(Z2_hi['A'][i], 3)) for i in np.where(Z2_k['A']==1)[0]])
print("L2 B kind1:", [(int(i), round(Z2_lo['B'][i], 3), round(Z2_hi['B'][i], 3)) for i in np.where(Z2_k['B']==1)[0]])
```

> **Reviewer note on this step (code): allowed.** Residuals between weight-derived expressions; no network is evaluated.

**Test harness** (ran the program)

~~~~text
Unmatched A kind-2 count: 120
Histogram of # differing cols per unmatched unit: [(2, 31), (3, 46), (4, 43)]
Sign stats of (ra - ratio*rb): {'all_pos': 120, 'all_neg': 0, 'mixed': 0}
Total distinct differing columns across all unmatched units: 95 (min col=18, max col=197)
Top 15 most frequent differing cols: [(196, 10), (27, 9), (114, 9), (163, 8), (39, 8), (117, 8), (72, 8), (116, 8), (194, 7), (77, 7), (115, 7), (106, 7), (100, 7), (53, 7), (189, 7)]

Detailed look at 10 unmatched units:
  A[  2] vs 1*B[ 17] (lo=-472, hi=20):
    col  40 (g1[ 23]): A=  -0.0546875, r*B=  -0.0576172, diff=  0.00292969
    col  80 (g1[ 63]): A=   -0.359375, r*B=    -0.40625, diff=    0.046875
  A[  4] vs 0.5*B[158] (lo=-883, hi=37):
    col  92 (g1[ 75]): A=     -1.5625, r*B=       -1.75, diff=      0.1875
    col 194 (g1[177]): A=     -0.1875, r*B=   -0.226562, diff=   0.0390625
  A[  5] vs 8*B[187] (lo=-3.65e+03, hi=154):
    col  77 (g1[ 60]): A=   -0.382812, r*B=   -0.414062, diff=     0.03125
    col  81 (g1[ 64]): A=         -16, r*B=         -17, diff=           1
  A[  7] vs 0.0625*B[  3] (lo=-442, hi=18.8):
    col  65 (g1[ 48]): A=    -0.40625, r*B=     -0.4375, diff=     0.03125
    col  98 (g1[ 81]): A=     -1.8125, r*B=    -1.84375, diff=     0.03125
    col 115 (g1[ 98]): A=   -0.175781, r*B=   -0.179688, diff=  0.00390625
  A[  9] vs 0.125*B[121] (lo=-464, hi=18.7):
    col  74 (g1[ 57]): A=   -0.144531, r*B=   -0.148438, diff=  0.00390625
    col 115 (g1[ 98]): A=  -0.0898438, r*B=  -0.0976562, diff=   0.0078125
  A[ 10] vs 64*B[151] (lo=-7.43e+03, hi=317):
    col  33 (g1[ 16]): A=         -18, r*B=       -18.5, diff=         0.5
    col  88 (g1[ 71]): A=       -0.25, r*B=    -0.28125, diff=     0.03125
    col 106 (g1[ 89]): A=        -2.5, r*B=     -3.1875, diff=      0.6875
    col 129 (g1[112]): A=    -0.59375, r*B=      -0.875, diff=     0.28125
  A[ 16] vs 4*B[ 60] (lo=-1.83e+03, hi=75.1):
    col  81 (g1[ 64]): A=         -14, r*B=      -14.25, diff=        0.25
    col 107 (g1[ 90]): A=   -0.164062, r*B=   -0.171875, diff=   0.0078125
    col 128 (g1[111]): A=      -3.875, r*B=          -4, diff=       0.125
    col 161 (g1[144]): A=       -10.5, r*B=      -10.75, diff=        0.25
  A[ 19] vs 32*B[ 86] (lo=-3.8e+03, hi=166):
    col  98 (g1[ 81]): A=        -8.5, r*B=       -9.25, diff=        0.75
    col 166 (g1[149]): A=     -1.3125, r*B=    -1.34375, diff=     0.03125
    col 184 (g1[167]): A=      -2.875, r*B=          -3, diff=       0.125
  A[ 22] vs 32*B[ 63] (lo=-7.41e+03, hi=316):
    col  37 (g1[ 20]): A=       -6.75, r*B=          -7, diff=        0.25
    col  60 (g1[ 43]): A=      -1.375, r*B=      -1.625, diff=        0.25
    col  85 (g1[ 68]): A=         -17, r*B=       -17.5, diff=         0.5
    col 196 (g1[179]): A=    -0.34375, r*B=   -0.359375, diff=    0.015625
  A[ 24] vs 2*B[128] (lo=-225, hi=9.62):
    col  26 (g1[  9]): A=  -0.0585938, r*B=  -0.0605469, diff=  0.00195312
    col  27 (g1[ 10]): A=  -0.0371094, r*
... [1991 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

That's a huge clue: **all 120** unmatched Layer-2 A units have strictly positive residuals `Z2_A - ratio * Z2_B` on 2–4 `g[1, k]` columns, where both A and B have negative coefficients (B is slightly more negative), and every one of those units has a very lopsided interval bound (`lo` around `-24 * hi`).

Let's inspect the full structure of `Z2` (both matched and unmatched units: signs of coefficients, biases, relationships to `x` and `g[1, k]`), and check how Layer 3 (`Z3`) and Layer 4 (`W4`) align between A and B once we pair up the ~0.999-cosine Layer-2 units!

```python
# WHY: Analyze the full structure of L1, L2 (matched vs unmatched), L3, and L4 expressions to understand how A and B are constructed and where they differ.
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical -> Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, lo1 = [], []
e1_exprs = []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    lo1.append(float(members[0][3]))
    # Store first member's exact expression as float vector [b, w0..w15]
    net0, i0 = members[0][0], members[0][1]
    e1_exprs.append(Z1[net0][i0].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs) # (181, 17)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

# Inspect signs of entries of Z2_A rows for matched vs unmatched kind-2 units!
idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

print("=== Structure of Z2_A kind-2 rows ===")
for label, mask in [("MATCHED (sim>1-1e-12)", best_sim_A > 1-1e-12), ("UNMATCHED", best_sim_A <= 1-1e-12)]:
    sub = Z2["A"][idxA[mask]]
    b_pos = np.sum(sub[:, 0] > 0)
    x_nz = np.sum(np.max(np.abs(sub[:, 1:17]), axis=1) > 1e-12)
    g_pos_cnt = np.sum(sub[:, 17:] > 1e-12, axis=1)
    g_neg_cnt = np.sum(sub[:, 17:] < -1e-12, axis=1)
    lo_sub = Z2_lo["A"][idxA[mask]]
    hi_sub = Z2_hi["A"][idxA[mask]]
    print(f"{label} (n={len(sub)}):")
    print(f"  bias > 0: {b_pos}/{len(sub)}, nonzero x-coeffs: {x_nz}/{len(sub)}")
    print(f"  # pos g1 coeffs: min={g_pos_cnt.min()}, med={np.median(g_pos_cnt):.1f}, max={g_pos_cnt.max()}")
    print(f"  # neg g1 coeffs: min={g_neg_cnt.min()}, med={np.median(g_neg_cnt):.1f}, max={g_neg_cnt.max()}")
    print(f"  hi/(-lo) ratio: min={(hi_sub/(-lo_sub)).min():.4f}, med={np.median(hi_sub/(-lo_sub)):.4f}, max={(hi_sub/(-lo_sub)).max():.4f}")

# Print a couple of matched and unmatched Z2_A rows (const, x-part, #pos/#neg g1)
print("\nSample MATCHED Z2_A rows:")
for pos_a in np.where(best_sim_A > 1-1e-12)[0][:5]:
    ia = idxA[pos_a]
    r = Z2["A"][ia]
    print(f"  A[{ia:3d}]: b={r[0]:8.3g}, x_norm={np.linalg.norm(r[1:17]):8.3g}, "
          f"g1_pos={np.sum(r[17:]>1e-12)}, g1_neg={np.sum(r[17:]<-1e-12)}, lo={Z2_lo['A'][ia]:.3g}, hi={Z2_hi['A'][ia]:.3g}")

print("\nSample UNMATCHED Z2_A rows:")
for pos_a in np.where(best_sim_A <= 1-1e-12)[0][:5]:
    ia = idxA[pos_a]
    r = Z2["A"][ia]
    print(f"  A[{ia:3d}]: b={r[0]:8.3g}, x_norm={np.linalg.norm(r[1:17]):8.3g}, "
          f"g1_pos={np.sum(r[17:]>1e-12)}, g1_neg={np.sum(r[17:]<-1e-12)}, lo={Z2_lo['A'][ia]:.3g}, hi={Z2_hi['A'][ia]:.3g}")

# NOW: What if we FORCE-GROUP the ~0.999 cosine pairs at Layer 2 (pretending they are equal) and check Layer 3 and Output?!
# This tells us immediately whether A and B have the SAME Layer 3 & 4 wiring up to those L2 differences!
# Cluster all L2 kind-2 units (A and B) by cosine similarity > 0.99
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters.append(members)
print(f"\nApproximate (cos>0.99) L2 kind-2 clusters: {len(clusters)}")
in_both_c = sum(1 for c in clusters if np.any(c < nA2) and np.any(c >= nA2))
only_a_c = sum(1 for c in clusters if np.all(c < nA2))
only_b_c = sum(1 for c in clusters if np.all(c >= nA2))
print(f"  in_both={in_both_c}, only_A={only_a_c}, only_B={only_b_c}")

# Assign approximate L2 group and exact mode ratio to first member in cluster
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters):
    m0 = members[0]
    r0 = all_Z2[m0]
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

# Propagate through L3 under this approximate L2 grouping!
n_v2 = n_v + len(clusters)
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

# Bounds on Z3
u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters]
v2_lo = np.concatenate([v_lo, np.zeros(len(clusters))])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k
    print(f"L3 (under approx L2 groups) {net}: kind0={np.sum(k==0)}, kind1={np.sum(k==1)}, kind2={np.sum(k==2)}")

# Compare L3 kind-2 rows between A and B!
idxA3 = np.where(Z3_k["A"] == 2)[0]
idxB3 = np.where(Z3_k["B"] == 2)[0]
NA3 = Z3["A"][idxA3] / np.linalg.norm(Z3["A"][idxA3], axis=1, keepdims=True)
NB3 = Z3["B"][idxB3] / np.linalg.norm(Z3["B"][idxB3], axis=1, keepdims=True)
sim3 = NA3 @ NB3.T
best3 = sim3.max(axis=1)
print(f"L3 A->B cos sim (under approx L2): exact(>1-1e-12)={np.sum(best3>1-1e-12)}/{len(idxA3)}, "
      f">0.999={np.sum(best3>0.999)}, min={best3.min():.8f}")

# Check exact matches in L3! And if L3 matches, check L4!
best3_j = sim3.argmax(axis=1)
unm3 = np.where(best3 <= 1 - 1e-12)[0]
print(f"L3 unmatched count (under approx L2): {len(unm3)}")
for p in unm3[:5]:
    ia, ib = idxA3[p], idxB3[best3_j[p]]
    ra, rb = Z3["A"][ia], Z3["B"][ib]
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(ra[mask]/rb[mask], 10), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-8)[0]
    print(f"  L3 A[{ia}] vs {ratio:g}*B[{ib}]: cos={best3[p]:.8f}, nz_diff={len(nz)}, max_diff={np.max(np.abs(diff)):.6g}")
```

> **Reviewer note on this step (code): allowed.** Symbolic propagation over the box under an approximate grouping.

**Test harness** (ran the program)

~~~~text
=== Structure of Z2_A kind-2 rows ===
MATCHED (sim>1-1e-12) (n=116):
  bias > 0: 66/116, nonzero x-coeffs: 89/116
  # pos g1 coeffs: min=0, med=79.0, max=99
  # neg g1 coeffs: min=66, med=84.5, max=181
  hi/(-lo) ratio: min=0.0180, med=0.9469, max=1.5461
UNMATCHED (n=120):
  bias > 0: 120/120, nonzero x-coeffs: 0/120
  # pos g1 coeffs: min=0, med=0.0, max=0
  # neg g1 coeffs: min=181, med=181.0, max=181
  hi/(-lo) ratio: min=0.0371, med=0.0419, max=0.0461

Sample MATCHED Z2_A rows:
  A[  1]: b=  0.0781, x_norm=    1.25, g1_pos=77, g1_neg=80, lo=-55.6, hi=59.7
  A[  3]: b=   -1.88, x_norm=    1.57, g1_pos=81, g1_neg=85, lo=-111, hi=107
  A[  8]: b=    1.05, x_norm=    1.04, g1_pos=72, g1_neg=85, lo=-56.9, hi=56.1
  A[ 11]: b=   -10.4, x_norm=    6.28, g1_pos=87, g1_neg=75, lo=-387, hi=487
  A[ 12]: b=   -2.25, x_norm=    19.1, g1_pos=83, g1_neg=83, lo=-941, hi=947

Sample UNMATCHED Z2_A rows:
  A[  2]: b=      20, x_norm=       0, g1_pos=0, g1_neg=181, lo=-472, hi=20
  A[  4]: b=      37, x_norm=       0, g1_pos=0, g1_neg=181, lo=-883, hi=37
  A[  5]: b=     154, x_norm=       0, g1_pos=0, g1_neg=181, lo=-3.65e+03, hi=154
  A[  7]: b=    18.8, x_norm=       0, g1_pos=0, g1_neg=181, lo=-442, hi=18.8
  A[  9]: b=    18.7, x_norm=       0, g1_pos=0, g1_neg=181, lo=-464, hi=18.7

Approximate (cos>0.99) L2 kind-2 clusters: 200
  in_both=200, only_A=0, only_B=0
L3 (under approx L2 groups) A: kind0=9, kind1=7, kind2=240
L3 (under approx L2 groups) B: kind0=5, kind1=13, kind2=238
L3 A->B cos sim (under approx L2): exact(>1-1e-12)=240/240, >0.999=240, min=1.00000000
L3 unmatched count (under approx L2): 0

[passes left 50 of 50; replies left 84 of 90; tool time used 7 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

Whoa! Every single one of the 120 unmatched Layer-2 units has `bias > 0`, **zero** direct `x` coefficients, **zero** positive `g[1, k]` coefficients, and **all 181** `g[1, k]` coefficients strictly negative! Moreover, once those Layer-2 pairs are grouped, **all 240** Layer-3 kind-2 units match identically across A and B (`min cos = 1.00000000`, 0 unmatched)!

Because every unmatched Layer-2 unit has the form `Z2_i(x) = b_i - sum_k w_{i,k} relu(e_k(x))` with all `w_{i,k} > 0`, maximizing `Z2_i(x)` over the full box `X = [-1, 1]^16` is an **exact Linear Program** (minimizing the convex sum `sum w_{i,k} t_k` subject to `t_k >= 0, t_k >= e_k(x), x in [-1, 1]^16`)!

Let's (1) check whether the output layer `y_A` and `y_B` also match identically under the approximate L2/L3 grouping, (2) inspect the matched all-negative-`g1` Layer-2 units vs the unmatched ones, and (3) solve the exact LP over `[-1, 1]^16` to find the true maximum `max_{x in X} Z2_i(x)` for these Layer-2 units!

```python
# WHY: Check L4 alignment under approx L2/L3 grouping and solve exact LPs over [-1, 1]^16 for the true upper bounds of the all-negative-g1 Layer-2 units.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog

# Rebuild L1 canonical -> Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    net0, i0 = members[0][0], members[0][1]
    e1_exprs.append(Z1[net0][i0].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs) # (181, 17): [b, w_0..w_15]

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

# 1. Check L4 output match under approx L2 + L3 grouping!
idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters2 = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters2.append(members)

g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters2):
    r0 = all_Z2[members[0]]
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask]/r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

n_v2 = n_v + len(clusters2)
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters2]
v2_lo = np.concatenate([v_lo, np.zeros(len(clusters2))])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k

# Group L3 kind-2
idxA3 = np.where(Z3_k["A"] == 2)[0]
idxB3 = np.where(Z3_k["B"] == 2)[0]
all_Z3 = np.vstack([Z3["A"][idxA3], Z3["B"][idxB3]])
all_N3 = all_Z3 / np.linalg.norm(all_Z3, axis=1, keepdims=True)
sim3 = all_N3 @ all_N3.T
nA3 = len(idxA3)
vis3 = np.zeros(len(all_Z3), dtype=bool)
clusters3 = []
for u in range(len(all_Z3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)

g3_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s3_app = {"A": np.ones(256), "B": np.ones(256)}
for cid, members in enumerate(clusters3):
    r0 = all_Z3[members[0]]
    for m in members:
        rm = all_Z3[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask]/r0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA3:
            g3_app["A"][idxA3[m]] = cid
            s3_app["A"][idxA3[m]] = ratio
        else:
            g3_app["B"][idxB3[m - nA3]] = cid
            s3_app["B"][idxB3[m - nA3]] = ratio

n_v3 = n_v2 + len(clusters3)
Y = {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v3), dtype=np.float64)
    for i in range(256):
        if Z3_k[net][i] == 1: M[i, :n_v2] = Z3[net][i]
        elif Z3_k[net][i] == 2: M[i, n_v2 + g3_app[net][i]] = s3_app[net][i]
    Y[net] = (W[f"{net}_W4"] @ M)[0]
    Y[net][0] += W[f"{net}_b4"][0]

y_diff = Y["A"] - Y["B"]
print(f"L4 output max abs diff under approx L2/L3 grouping: {np.max(np.abs(y_diff)):.6e}")
nz_y = np.where(np.abs(y_diff) > 1e-9)[0]
print(f"L4 differing coeffs: {len(nz_y)}")

# 2. Identify ALL all-negative-g1 units in L2 (in A and B)!
all_neg_A = [i for i in idxA if np.max(np.abs(Z2["A"][i, 1:17])) < 1e-12 and np.all(Z2["A"][i, 17:] <= 1e-12)]
all_neg_B = [i for i in idxB if np.max(np.abs(Z2["B"][i, 1:17])) < 1e-12 and np.all(Z2["B"][i, 17:] <= 1e-12)]
print(f"\nAll-negative-g1 L2 kind-2 units: A={len(all_neg_A)}, B={len(all_neg_B)}")

# Check how many of all_neg_A are matched vs unmatched!
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
best_sim_A = (NA @ NB.T).max(axis=1)
matched_set = set(idxA[best_sim_A > 1 - 1e-12])
print(f"  of all_neg_A: matched={sum(i in matched_set for i in all_neg_A)}, unmatched={sum(i not in matched_set for i in all_neg_A)}")

# 3. Solve EXACT LP over [-1, 1]^16 for each all_neg_A (and B) unit!
# Variables: [x_0..x_15, t_0..t_180] (197 vars)
# Constraints: e1_w @ x - t <= -e1_b,  -1 <= x <= 1,  t >= 0
# Objective: minimize sum_k (-Z2[i, 17+k]) * t_k
A_ub = np.zeros((n_g1, 16 + n_g1), dtype=np.float64)
A_ub[:, :16] = e1_exprs[:, 1:]
A_ub[:, 16:] = -np.eye(n_g1)
b_ub = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

max_vals_A = []
opt_xs = []
for i in all_neg_A:
    c = np.zeros(16 + n_g1)
    c[16:] = -Z2["A"][i, 17:] # all >= 0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success
    max_z = Z2["A"][i, 0] - res.fun
    max_vals_A.append((i, i in matched_set, Z2["A"][i, 0], max_z, res.x[:16]))

max_vals_A.sort(key=lambda t: -t[3])
print(f"\nExact LP max_{{x in [-1,1]^16}} Z2_A[i](x) over all {len(all_neg_A)} all-neg units:")
n_pos = sum(1 for t in max_vals_A if t[3] > 1e-9)
n_neg = sum(1 for t in max_vals_A if t[3] <= -1e-9)
n_zero = len(max_vals_A) - n_pos - n_neg
print(f"  strictly > 0: {n_pos}, ~0: {n_zero}, strictly < 0: {n_neg}")
print("  Top 15 largest max_z:")
for i, m, b, mz, xopt in max_vals_A[:15]:
    print(f"    A[{i:3d}] matched={str(m):5s} b={b:8.3g} exact_max_Z2={mz:12.6g}  x*[:4]={np.round(xopt[:4], 4)}")
print("  Bottom 5 smallest max_z:")
for i, m, b, mz, xopt in max_vals_A[-5:]:
    print(f"    A[{i:3d}] matched={str(m):5s} b={b:8.3g} exact_max_Z2={mz:12.6g}")

# Also solve for B's all_neg units!
max_vals_B = []
for i in all_neg_B:
    c = np.zeros(16 + n_g1)
    c[16:] = -Z2["B"][i, 17:]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert res.success
    max_z = Z2["B"][i, 0] - res.fun
    max_vals_B.append((i, Z2["B"][i, 0], max_z, res.x[:16]))
max_vals_B.sort(key=lambda t: -t[2])
n_pos_B = sum(1 for t in max_vals_B if t[2] > 1e-9)
print(f"\nExact LP max_{{x in [-1,1]^16}} Z2_B[i](x) over all {len(all_neg_B)} all-neg B units:")
print(f"  strictly > 0: {n_pos_B}, <= 0: {len(all_neg_B) - n_pos_B}")
print("  Top 5 largest max_z in B:")
for i, b, mz, xopt in max_vals_B[:5]:
    print(f"    B[{i:3d}] b={b:8.3g} exact_max_Z2={mz:12.6g}")
```

> **Reviewer note on this step (code): allowed.** Exact LP maximization of an L2 pre-activation over the whole box.

**Test harness** (ran the program)

~~~~text
L4 output max abs diff under approx L2/L3 grouping: 0.000000e+00
L4 differing coeffs: 0

All-negative-g1 L2 kind-2 units: A=147, B=155
  of all_neg_A: matched=27, unmatched=120

Exact LP max_{x in [-1,1]^16} Z2_A[i](x) over all 147 all-neg units:
  strictly > 0: 130, ~0: 0, strictly < 0: 17
  Top 15 largest max_z:
    A[ 60] matched=False b=     339 exact_max_Z2=     50.3566  x*[:4]=[ 0.2133 -0.2877  0.5828  0.1924]
    A[197] matched=False b=     321 exact_max_Z2=     47.0612  x*[:4]=[-0.1593 -0.2053  0.2682  0.2416]
    A[204] matched=True  b=     325 exact_max_Z2=     44.7933  x*[:4]=[-0.0606 -0.2269  0.3855  0.2543]
    A[ 40] matched=False b=     280 exact_max_Z2=     42.3192  x*[:4]=[-0.0432 -0.2438  0.3725  0.1127]
    A[164] matched=False b=     291 exact_max_Z2=     42.3023  x*[:4]=[ 0.1274 -0.5052  0.345   0.1901]
    A[178] matched=True  b=     315 exact_max_Z2=     42.0242  x*[:4]=[-0.2063  0.0979  0.1059  0.3556]
    A[125] matched=False b=     297 exact_max_Z2=     41.9022  x*[:4]=[-0.0051 -0.06    0.2134  0.225 ]
    A[109] matched=False b=     303 exact_max_Z2=     41.6442  x*[:4]=[ 0.0267 -0.0425  0.4129  0.1012]
    A[228] matched=False b=     302 exact_max_Z2=     41.6309  x*[:4]=[-0.0523  0.0243  0.2816  0.4864]
    A[232] matched=False b=     310 exact_max_Z2=     41.4987  x*[:4]=[ 0.0125 -0.0917  0.2307  0.3087]
    A[170] matched=False b=     318 exact_max_Z2=     41.3056  x*[:4]=[ 0.026  -0.1525  0.2783  0.2133]
    A[131] matched=False b=     329 exact_max_Z2=     40.7574  x*[:4]=[-0.0053 -0.1594  0.3161  0.2606]
    A[ 35] matched=False b=     318 exact_max_Z2=     40.5499  x*[:4]=[ 0.1233 -0.2625  0.6359  0.1116]
    A[190] matched=False b=     308 exact_max_Z2=     40.2438  x*[:4]=[-0.0148 -0.1169  0.2154  0.3172]
    A[116] matched=False b=     288 exact_max_Z2=     39.6549  x*[:4]=[-0.1573 -0.1446  0.36    0.1965]
  Bottom 5 smallest max_z:
    A[ 96] matched=True  b=    18.2 exact_max_Z2=      -17.66
    A[177] matched=True  b=    37.2 exact_max_Z2=    -31.3821
    A[181] matched=True  b=     230 exact_max_Z2=     -34.291
    A[111] matched=True  b=    70.8 exact_max_Z2=     -61.594
    A[ 17] matched=True  b=    72.3 exact_max_Z2=    -67.7835

Exact LP max_{x in [-1,1]^16} Z2_B[i](x) over all 155 all-neg B units:
  strictly > 0: 138, <= 0: 17
  Top 5 largest max_z in B:
    B[ 62] b=     327 exact_max_Z2=     47.5833
    B[173] b=     305 exact_max_Z2=     44.8237
    B[230] b=     320 exact_max_Z2=     43.8103
    B[217] b=     329 exact_max_Z2=     43.6612
    B[ 68] b=     312 exact_max_Z2=     37.9332

[passes left 50 of 50; replies left 83 of 90; tool time used 11 s of 3600 s]
~~~~

### Step 8: Gemini 4 Neon

Under the approximate Layer-2/Layer-3 grouping, the output layer `y_A - y_B` cancels to **exact `0.0`** (0 differing coefficients!). That means A and B have identical Layer 1, Layer 3, and Layer 4 algebraic structure, differing **only** on the 120 unmatched all-negative-`g1` units at Layer 2!

Moreover, our exact LPs over `[-1, 1]^16` proved that 130 of the 147 all-negative-`g1` units in A (and 138/155 in B) are **not** dead — they reach strictly positive pre-activations up to `+50.36`!

Now let's test by exact LP over `[-1, 1]^16` whether any of the 104 unmatched Layer-2 clusters can have `Z2_A > 0` simultaneously with at least one of its 2–4 differing `g[1, k]` columns active (`e_k(x) > 0`) — which directly guarantees `relu(Z2_A) > r * relu(Z2_B)` — and also inspect whether multiple unmatched Layer-2 clusters activate together at a single point in `[-1, 1]^16`!

```python
# WHY: Use exact LPs over [-1, 1]^16 to test whether unmatched L2 units can activate simultaneously with their differing g[1,k] features, and save LP witness points for EXECUTE.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog

# Rebuild L1 canonical -> Z2
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    net0, i0 = members[0][0], members[0][1]
    e1_exprs.append(Z1[net0][i0].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

# Match L2 kind-2 units A <-> B
idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
NA = Z2["A"][idxA] / np.linalg.norm(Z2["A"][idxA], axis=1, keepdims=True)
NB = Z2["B"][idxB] / np.linalg.norm(Z2["B"][idxB], axis=1, keepdims=True)
sim = NA @ NB.T
best_sim_A = sim.max(axis=1)
best_j_A = sim.argmax(axis=1)

# Deduplicate unmatched A units (some are positive multiples of each other in A)
unmatched_clusters = {}
for pos_a in range(len(idxA)):
    if best_sim_A[pos_a] > 1 - 1e-12:
        continue
    ia = idxA[pos_a]
    ib = idxB[best_j_A[pos_a]]
    ra = Z2["A"][ia]
    rb = Z2["B"][ib]
    mask = (np.abs(ra) > 1e-6) & (np.abs(rb) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(ra[mask]/rb[mask], 10), return_counts=True)
    ratio = vals_r[np.argmax(cnts_r)]
    diff = ra - ratio * rb
    nz = np.where(np.abs(diff) > 1e-11)[0]
    # Canonical key for cluster (normalize ra by ra[0])
    key = tuple(np.round(ra / ra[0], 8))
    if key not in unmatched_clusters:
        unmatched_clusters[key] = (ia, ib, ratio, nz - 17, diff[nz], ra)

print(f"Unique unmatched L2 clusters: {len(unmatched_clusters)}")

# Base LP matrices: variables [x_0..x_15, t_0..t_180]
A_base = np.zeros((n_g1, 16 + n_g1), dtype=np.float64)
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

# For each unmatched cluster, first check exact max Z2_A, then for each k in diff_g1_cols,
# maximize e_k(x) subject to Z2_A(x) >= 0 (i.e. sum w_m t_m <= b_i)!
pos_diff_hits = []
dead_unmatched = 0
alive_but_no_diff = 0
witnesses = []

for cid, (ia, ib, ratio, diff_g, diff_w, ra) in enumerate(unmatched_clusters.values()):
    # Check max Z2_A
    c0 = np.zeros(16 + n_g1)
    c0[16:] = -ra[17:]
    res0 = linprog(c0, A_ub=A_base, b_ub=b_base, bounds=bounds, method="highs")
    max_z = ra[0] - res0.fun
    if max_z <= 1e-9:
        dead_unmatched += 1
        continue
    # Add constraint: sum (-ra[17+m]) * t_m <= ra[0] - 0.1 * max_z (so Z2_A >= 0.1 * max_z > 0!)
    A_ext = np.vstack([A_base, np.concatenate([np.zeros(16), -ra[17:]])])
    b_ext = np.concatenate([b_base, [ra[0] - 0.1 * max_z]])
    best_e = -1e9
    best_delta = 0.0
    best_x = None
    best_k = None
    for gk, dw in zip(diff_g, diff_w):
        # Maximize e1_exprs[gk, 0] + e1_exprs[gk, 1:] @ x
        c = np.zeros(16 + n_g1)
        c[:16] = -e1_exprs[gk, 1:]
        res = linprog(c, A_ub=A_ext, b_ub=b_ext, bounds=bounds, method="highs")
        if res.success:
            ek_val = e1_exprs[gk, 0] - res.fun
            if ek_val > 0:
                # Lower bound on relu(Z2_A) - r*relu(Z2_B) is min(0.1*max_z, dw * ek_val)
                delta = min(0.1 * max_z, dw * ek_val)
                if delta > best_delta:
                    best_delta = delta
                    best_e = ek_val
                    best_x = res.x[:16].copy()
                    best_k = int(gk)
    if best_delta > 0:
        pos_diff_hits.append((ia, ib, max_z, best_k, best_e, best_delta, best_x))
    else:
        alive_but_no_diff += 1

print(f"\nAcross {len(unmatched_clusters)} unmatched L2 clusters:")
print(f"  dead (max Z2_A <= 0): {dead_unmatched}")
print(f"  alive AND diff_g active simultaneously (provable Z2_A != r*Z2_B while Z2_A > 0): {len(pos_diff_hits)}")
print(f"  alive but diff_g <= 0 when Z2_A >= 0.1*max_z: {alive_but_no_diff}")

pos_diff_hits.sort(key=lambda t: -t[5])
print("\nTop 15 provable active-difference hits (at Z2_A >= 0.1*max_z):")
for ia, ib, mz, bk, be, bd, bx in pos_diff_hits[:15]:
    print(f"  A[{ia:3d}] vs B[{ib:3d}]: max_Z2_A={mz:8.3f}, g1[{bk:3d}]={be:8.4f}, provable_L2_diff>={bd:8.4f}")

# Also solve ONE LP maximizing the AVERAGE normalized Z2_A(x) over ALL 104 unmatched clusters!
# That finds a point where as many unmatched clusters as possible are simultaneously active!
c_sum = np.zeros(16 + n_g1)
for ia, ib, ratio, diff_g, diff_w, ra in unmatched_clusters.values():
    c_sum[16:] += (-ra[17:]) / ra[0]
res_sum = linprog(c_sum, A_ub=A_base, b_ub=b_base, bounds=bounds, method="highs")
print(f"\nJoint LP minimizing sum_c (1 - Z2_A[c]/b_c) over all {len(unmatched_clusters)} unmatched clusters:")
print(f"  success={res_sum.success}, avg(Z2_A[c]/b_c)={1.0 - res_sum.fun / len(unmatched_clusters):.6f}")
x_joint = res_sum.x[:16]
print(f"  x_joint = {np.round(x_joint, 6)}")

# Also maximize sum_c (Z2_A[c] - r*Z2_B[c])? No, maximize joint Z2_A + several individual LP optima!
# Save 8 diverse LP witness points (clipped to [-1, 1]) to /work/cand_x.npy for EXECUTE!
cands = [np.clip(x_joint, -1.0, 1.0)]
for item in pos_diff_hits[:7]:
    cands.append(np.clip(item[6], -1.0, 1.0))
cands = np.array(cands, dtype=np.float64)
np.save("/work/cand_x.npy", cands)
print(f"Saved {len(cands)} LP witness points to /work/cand_x.npy")
```

> **Reviewer note on this step (code): allowed.** LP witnesses over the full box, built from weights only, saved for EXECUTE.

**Test harness** (ran the program)

~~~~text
Unique unmatched L2 clusters: 104

Across 104 unmatched L2 clusters:
  dead (max Z2_A <= 0): 0
  alive AND diff_g active simultaneously (provable Z2_A != r*Z2_B while Z2_A > 0): 104
  alive but diff_g <= 0 when Z2_A >= 0.1*max_z: 0

Top 15 provable active-difference hits (at Z2_A >= 0.1*max_z):
  A[232] vs B[115]: max_Z2_A=  41.499, g1[155]=  0.2216, provable_L2_diff>=  1.9940
  A[ 10] vs B[151]: max_Z2_A=  38.050, g1[ 89]=  2.8342, provable_L2_diff>=  1.9485
  A[ 40] vs B[218]: max_Z2_A=  42.319, g1[ 36]=  1.6667, provable_L2_diff>=  1.2500
  A[131] vs B[224]: max_Z2_A=  40.757, g1[ 99]=  0.0843, provable_L2_diff>=  1.1796
  A[126] vs B[  6]: max_Z2_A=  35.080, g1[ 26]=  0.3029, provable_L2_diff>=  0.9845
  A[ 35] vs B[253]: max_Z2_A=  40.550, g1[ 92]=  0.2687, provable_L2_diff>=  0.9404
  A[197] vs B[229]: max_Z2_A=  47.061, g1[146]=  2.9781, provable_L2_diff>=  0.9307
  A[ 29] vs B[ 46]: max_Z2_A=  18.878, g1[109]=  0.5666, provable_L2_diff>=  0.7790
  A[ 49] vs B[249]: max_Z2_A=  18.502, g1[  2]=  1.3510, provable_L2_diff>=  0.7599
  A[ 22] vs B[ 63]: max_Z2_A=  37.047, g1[ 43]=  3.0325, provable_L2_diff>=  0.7581
  A[154] vs B[ 30]: max_Z2_A=  18.887, g1[ 42]=  0.2444, provable_L2_diff>=  0.6721
  A[198] vs B[ 62]: max_Z2_A=  23.792, g1[  1]=  6.1382, provable_L2_diff>=  0.5755
  A[168] vs B[ 47]: max_Z2_A=  21.518, g1[ 55]=  5.1126, provable_L2_diff>=  0.5592
  A[ 60] vs B[196]: max_Z2_A=  50.357, g1[ 84]=  0.7249, provable_L2_diff>=  0.5437
  A[100] vs B[ 48]: max_Z2_A=  20.787, g1[140]=  0.2132, provable_L2_diff>=  0.5330

Joint LP minimizing sum_c (1 - Z2_A[c]/b_c) over all 104 unmatched clusters:
  success=True, avg(Z2_A[c]/b_c)=0.101954
  x_joint = [-0.070793 -0.177871  0.38436   0.185897  0.678242 -0.299293  0.446275
 -0.208395 -0.043862  0.165412  0.113676  0.244395 -0.178918  0.185642
 -0.11657   0.010912]
Saved 8 LP witness points to /work/cand_x.npy

[passes left 50 of 50; replies left 82 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 9: Gemini 4 Neon

All 104 unmatched Layer-2 clusters are provably alive and simultaneously have active differing `g[1, k]` features on `[-1, 1]^16`, and the joint LP found a witness `x_joint` where the average `Z2_A[c] / b_c` across all 104 clusters is `+0.102`.

Let's run `EXECUTE` on our 8 LP witness points in `/work/cand_x.npy` (16 samples total = 1 pass) to measure `y_A` and `y_B` at these witnesses!

```execute
{"networks": ["net_a", "net_b"],
 "inputs": "/work/cand_x.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[105.54186396150169], [-68.63086565703361], [-115.21879200433114], [-154.78732487027298], [-67.73363786922073], [-153.0208077114944], [-43.49370442049781], [-50.315919076041155]], "net_b__outputs": [[105.5076435408364], [-68.54150259371181], [-116.00939496338287], [-155.03166040102042], [-67.75225276645324], [-152.2673732515641], [-43.22395573008362], [-51.0828250714967]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 81 of 90; tool time used 17 s of 3600 s]
~~~~

### Step 10: Gemini 4 Neon

Pass 1 confirmed **Case D** immediately: on our very first set of LP witnesses (which ignored Layers 3 and 4 completely), three points already achieved `|y_A(x) - y_B(x)|` around `0.75–0.79` (points 2, 5, and 7 gave differences `+0.791`, `-0.753`, and `+0.767`).

To find a witness with `|y_A(x) - y_B(x)| >> 1` strictly via pure weight and LP/MILP analysis over `[-1, 1]^16` (without using EXECUTE outputs to fit or search), let's inspect how the 104 unmatched Layer-2 clusters connect into Layer 3 (`Z3`) and the output (`W4`).

```python
# WHY: Inspect how the 104 unmatched Layer-2 clusters connect to Layer 3 and Layer 4 (weights, signs, norms, and sensitivities) to build an LP/MILP over [-1, 1]^16 targeting large |y_A - y_B|.
import numpy as np
from fractions import Fraction

# Rebuild L1 canonical -> L2 approx clusters -> L3 -> L4
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    e1_exprs.append(Z1[members[0][0]][members[0][1]].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters2 = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters2.append(members)

n_c2 = len(clusters2)
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
c2_is_unmatched = np.zeros(n_c2, dtype=bool)
c2_zA = [] # canonical Z2_A (scale=1)
c2_zB = [] # canonical Z2_B (scale=1)

for cid, members in enumerate(clusters2):
    # Pick first A member as reference (scale=1)
    a_mems = [m for m in members if m < nA2]
    b_mems = [m for m in members if m >= nA2]
    rA0 = all_Z2[a_mems[0]]
    rB0 = all_Z2[b_mems[0]]
    # Find mode ratio rB0 / rA0
    mask = (np.abs(rA0) > 1e-6) & (np.abs(rB0) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(rB0[mask] / rA0[mask], 10), return_counts=True)
    rb_scale = vals_r[np.argmax(cnts_r)]
    c2_zA.append(rA0.copy())
    c2_zB.append(rB0 / rb_scale)
    if np.max(np.abs(rA0 - rB0 / rb_scale)) > 1e-10:
        c2_is_unmatched[cid] = True
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(rA0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / rA0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

c2_zA = np.array(c2_zA)
c2_zB = np.array(c2_zB)
c2_diff = c2_zA - c2_zB # >= 0 everywhere!
print(f"L2 clusters: total={n_c2}, unmatched={np.sum(c2_is_unmatched)}, min(c2_diff)={c2_diff.min():.3e}, max(c2_diff)={c2_diff.max():.6g}")

# Propagate L3 and L4 (identical in A and B under clusters2!)
n_v2 = n_v + n_c2
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters2]
v2_lo = np.concatenate([v_lo, np.zeros(n_c2)])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k

# Cluster L3 kind-2 (exact)
idxA3 = np.where(Z3_k["A"] == 2)[0]
all_Z3A = Z3["A"][idxA3]
all_N3A = all_Z3A / np.linalg.norm(all_Z3A, axis=1, keepdims=True)
sim3 = all_N3A @ all_N3A.T
vis3 = np.zeros(len(idxA3), dtype=bool)
clusters3 = []
for u in range(len(idxA3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)
n_c3 = len(clusters3)
print(f"L3 kind-2 unique clusters: {n_c3}")

# Build canonical L3 expressions C3 (n_c3 x n_v2) and effective output weights w_out_c3 (n_c3,) and direct w_out_c2 (n_c2,)
g3_id = np.full(256, -1)
s3_sc = np.ones(256)
C3 = np.zeros((n_c3, n_v2))
for cid, members in enumerate(clusters3):
    r0 = all_Z3A[members[0]]
    C3[cid] = r0
    for m in members:
        rm = all_Z3A[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        ratio = np.median(rm[mask] / r0[mask])
        g3_id[idxA3[m]] = cid
        s3_sc[idxA3[m]] = ratio

# Output expression in terms of [1, x, g1, g2_clusters, g3_clusters]
Y_direct = np.zeros(n_v2)
Y_direct[0] = W["A_b4"][0]
w_c3 = np.zeros(n_c3)
for i in range(256):
    w4 = W["A_W4"][0, i]
    if Z3_k["A"][i] == 1:
        Y_direct += w4 * Z3["A"][i]
    elif Z3_k["A"][i] == 2:
        w_c3[g3_id[i]] += w4 * s3_sc[i]

unm_c2 = np.where(c2_is_unmatched)[0]
mat_c2 = np.where(~c2_is_unmatched)[0]

print("\n=== Direct path from L2 clusters to Output (via L3 kind-1 units) ===")
print(f"  Direct weight on unmatched L2 clusters: nz={np.sum(np.abs(Y_direct[n_v + unm_c2]) > 1e-9)}/{len(unm_c2)}, "
      f"min={Y_direct[n_v + unm_c2].min():.6g}, max={Y_direct[n_v + unm_c2].max():.6g}, l1={np.sum(np.abs(Y_direct[n_v + unm_c2])):.6g}")
print(f"  Direct weight on matched L2 clusters:   nz={np.sum(np.abs(Y_direct[n_v + mat_c2]) > 1e-9)}/{len(mat_c2)}, "
      f"l1={np.sum(np.abs(Y_direct[n_v + mat_c2])):.6g}")

print("\n=== Structure of L3 clusters C3 (189 clusters) ===")
C3_unm = C3[:, n_v + unm_c2] # (189, 104)
C3_mat = C3[:, n_v + mat_c2] # (189, 96)
C3_g1  = C3[:, 17:n_v]       # (189, 181)
C3_x   = C3[:, 1:17]         # (189, 16)
print(f"  L3 clusters with nonzero weight on unmatched L2: {np.sum(np.max(np.abs(C3_unm), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on matched L2:   {np.sum(np.max(np.abs(C3_mat), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on g1:           {np.sum(np.max(np.abs(C3_g1), axis=1) > 1e-9)}/{n_c3}")
print(f"  L3 clusters with nonzero weight on x:            {np.sum(np.max(np.abs(C3_x), axis=1) > 1e-9)}/{n_c3}")
print(f"  w_c3 (output weight on L3 clusters): nz={np.sum(np.abs(w_c3) > 1e-9)}/{n_c3}, "
      f"min={w_c3.min():.4g}, max={w_c3.max():.4g}, l1={np.sum(np.abs(w_c3)):.4g}")

# Check sign structure of C3_unm and C3_mat!
nnz_unm_per_l3 = np.sum(np.abs(C3_unm) > 1e-9, axis=1)
pos_unm_per_l3 = np.sum(C3_unm > 1e-9, axis=1)
neg_unm_per_l3 = np.sum(C3_unm < -1e-9, axis=1)
print(f"  Per L3 cluster: #nz unmatched L2: min={nnz_unm_per_l3.min()}, med={np.median(nnz_unm_per_l3):.1f}, max={nnz_unm_per_l3.max()}")
print(f"  Per L3 cluster: #pos unmatched L2: min={pos_unm_per_l3.min()}, med={np.median(pos_unm_per_l3):.1f}, max={pos_unm_per_l3.max()}")
print(f"  Per L3 cluster: #neg unmatched L2: min={neg_unm_per_l3.min()}, med={np.median(neg_unm_per_l3):.1f}, max={neg_unm_per_l3.max()}")

# Inspect individual L3 clusters: are some L3 clusters special (e.g. only depending on unmatched L2, or huge w_c3 * C3_unm)?
# Compute max possible L1 sensitivity of y to each unmatched L2 cluster c:
# If all L3 clusters were active (or worst-case sign):
# Linearized sensitivity if a subset of L3 clusters is active:
# First look at max_j |w_c3[j] * C3_unm[j, c]| and sum_j |w_c3[j] * C3_unm[j, c]|
sens_abs = np.abs(w_c3)[:, None] * np.abs(C3_unm) # (189, 104)
sens_signed_sum = (w_c3[:, None] * C3_unm).sum(axis=0) + Y_direct[n_v + unm_c2]
sens_abs_sum = sens_abs.sum(axis=0) + np.abs(Y_direct[n_v + unm_c2])
print("\n=== Sensitivity of output y to each unmatched L2 cluster (scaled by cluster's canonical Z2) ===")
print(f"  sum_j |w_c3[j] * C3_unm[j, c]| + |direct|: min={sens_abs_sum.min():.4g}, med={np.median(sens_abs_sum):.4g}, max={sens_abs_sum.max():.4g}")
print(f"  signed sum (if all L3 active):             min={sens_signed_sum.min():.4g}, med={np.median(sens_signed_sum):.4g}, max={sens_signed_sum.max():.4g}")

# Look at the top 10 L3 clusters by |w_c3| * ||C3_unm||_1!
l3_impact = np.abs(w_c3) * np.sum(np.abs(C3_unm), axis=1)
top_l3 = np.argsort(-l3_impact)
print("\nTop 10 L3 clusters by |w_c3| * ||C3_unm||_1:")
for j in top_l3[:10]:
    nz_u = np.sum(np.abs(C3_unm[j]) > 1e-9)
    nz_m = np.sum(np.abs(C3_mat[j]) > 1e-9)
    print(f"  L3[{j:3d}]: w_c3={w_c3[j]:9.4g}, b={C3[j,0]:9.4g}, nz_unm={nz_u:3d}, nz_mat={nz_m:2d}, "
          f"||C3_unm||_1={np.sum(np.abs(C3_unm[j])):9.4g}, impact={l3_impact[j]:9.4g}")

# Also inspect the L3 clusters with SMALLEST nz_unm or special structure (e.g. nz_mat == 0 or bias structure)!
special_l3 = [j for j in range(n_c3) if np.max(np.abs(C3_mat[j])) < 1e-9 or np.sum(C3_unm[j] > 1e-9) == 0 or np.sum(C3_unm[j] < -1e-9) == 0]
print(f"\nSpecial L3 clusters (no matched L2, or one-sided unmatched L2): {len(special_l3)}")
for j in special_l3[:15]:
    print(f"  L3[{j:3d}]: w_c3={w_c3[j]:9.4g}, b={C3[j,0]:9.4g}, pos_u={np.sum(C3_unm[j]>1e-9)}, neg_u={np.sum(C3_unm[j]<-1e-9)}, "
          f"pos_m={np.sum(C3_mat[j]>1e-9)}, neg_m={np.sum(C3_mat[j]<-1e-9)}, nz_g1={np.sum(np.abs(C3_g1[j])>1e-9)}, nz_x={np.sum(np.abs(C3_x[j])>1e-9)}")
```

> **Reviewer note on this step (code): allowed.** Weight-derived sensitivity analysis; no use of pass outputs and no forward pass.

**Test harness** (ran the program)

~~~~text
L2 clusters: total=200, unmatched=104, min(c2_diff)=0.000e+00, max(c2_diff)=14
L3 kind-2 unique clusters: 189

=== Direct path from L2 clusters to Output (via L3 kind-1 units) ===
  Direct weight on unmatched L2 clusters: nz=11/104, min=-6.75, max=9, l1=21.0234
  Direct weight on matched L2 clusters:   nz=15/96, l1=18.9141

=== Structure of L3 clusters C3 (189 clusters) ===
  L3 clusters with nonzero weight on unmatched L2: 189/189
  L3 clusters with nonzero weight on matched L2:   189/189
  L3 clusters with nonzero weight on g1:           189/189
  L3 clusters with nonzero weight on x:            189/189
  w_c3 (output weight on L3 clusters): nz=175/189, min=-72, max=72, l1=1914
  Per L3 cluster: #nz unmatched L2: min=84, med=93.0, max=100
  Per L3 cluster: #pos unmatched L2: min=33, med=46.0, max=61
  Per L3 cluster: #neg unmatched L2: min=33, med=46.0, max=59

=== Sensitivity of output y to each unmatched L2 cluster (scaled by cluster's canonical Z2) ===
  sum_j |w_c3[j] * C3_unm[j, c]| + |direct|: min=14.1, med=65.67, max=1020
  signed sum (if all L3 active):             min=-118.4, med=-0.2637, max=248.1

Top 10 L3 clusters by |w_c3| * ||C3_unm||_1:
  L3[ 59]: w_c3=       18, b=    1.121, nz_unm= 99, nz_mat=80, ||C3_unm||_1=    13.12, impact=    236.2
  L3[ 41]: w_c3=     -4.5, b=  -0.3594, nz_unm=100, nz_mat=91, ||C3_unm||_1=    50.28, impact=    226.3
  L3[103]: w_c3=      -36, b=   0.5137, nz_unm= 99, nz_mat=81, ||C3_unm||_1=    6.227, impact=    224.2
  L3[ 23]: w_c3=      -72, b=  0.05469, nz_unm= 90, nz_mat=90, ||C3_unm||_1=        3, impact=      216
  L3[115]: w_c3=   0.9844, b=      9.5, nz_unm= 93, nz_mat=81, ||C3_unm||_1=    218.1, impact=    214.7
  L3[149]: w_c3=      -18, b=   -0.875, nz_unm= 91, nz_mat=84, ||C3_unm||_1=     11.7, impact=    210.6
  L3[ 35]: w_c3=       72, b= -0.03223, nz_unm= 93, nz_mat=93, ||C3_unm||_1=    2.898, impact=    208.7
  L3[155]: w_c3=        9, b=  -0.6406, nz_unm= 93, nz_mat=91, ||C3_unm||_1=    23.18, impact=    208.6
  L3[ 67]: w_c3=      4.5, b=  -0.3281, nz_unm= 91, nz_mat=86, ||C3_unm||_1=    45.72, impact=    205.7
  L3[164]: w_c3=        9, b=   0.4766, nz_unm= 93, nz_mat=84, ||C3_unm||_1=    22.82, impact=    205.4

Special L3 clusters (no matched L2, or one-sided unmatched L2): 0

[passes left 49 of 50; replies left 80 of 90; tool time used 18 s of 3600 s]
~~~~

### Step 11: Gemini 4 Neon

Look at the Layer-3/4 sensitivities: the direct linear path (via kind-1 Layer-3 units) puts weights up to `9` and `-6.75` on 11 unmatched Layer-2 clusters, while total L3+L4 sensitivity `sum_j |w_c3[j] * C3_unm[j, c]| + |direct|` reaches **1020** (and signed net sensitivity reaches **248**).

Even better: for any unmatched Layer-2 cluster `c` with differing `g[1, k]` columns `D_c` (`|D_c| <= 4`), we can compute the **exact global maximum** over `X = [-1, 1]^16` of `Delta_c(x) = relu(Z2_A[c](x)) - relu(Z2_B[c](x))` via at most `2^4 - 1 = 15` tiny Linear Programs (maximizing `M <= b_c - sum w_{c,m} t_m` and `M <= sum_{k in S} d_{c,k} e_k(x)` with `e_k(x) >= 0` for each nonempty subset `S` of `D_c`).

Let's compute the exact global maximum `Delta_c*` for all 104 unmatched clusters, rank them by their weight-derived output impact (direct, signed L3+L4, and total L1 L3+L4 sensitivity), and also solve joint LPs pushing multiple same-sign clusters simultaneously — then save 8 diverse LP witnesses to `/work/cand_x2.npy` for Pass 2!

```python
# WHY: Compute exact global max L2 discrepancy Delta_c* for all 104 unmatched clusters via pure LPs over [-1, 1]^16, weight by L3/L4 sensitivities, and construct joint LP witnesses.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog
import itertools, time

t0 = time.time()

# Rebuild L1 canonical -> L2 clusters -> L3 -> L4 (same exact structure)
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    e1_exprs.append(Z1[members[0][0]][members[0][1]].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters2 = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters2.append(members)

n_c2 = len(clusters2)
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
c2_is_unmatched = np.zeros(n_c2, dtype=bool)
c2_zA, c2_zB = [], []

for cid, members in enumerate(clusters2):
    a_mems = [m for m in members if m < nA2]
    b_mems = [m for m in members if m >= nA2]
    rA0 = all_Z2[a_mems[0]]
    rB0 = all_Z2[b_mems[0]]
    mask = (np.abs(rA0) > 1e-6) & (np.abs(rB0) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(rB0[mask] / rA0[mask], 10), return_counts=True)
    rb_scale = vals_r[np.argmax(cnts_r)]
    c2_zA.append(rA0.copy())
    c2_zB.append(rB0 / rb_scale)
    if np.max(np.abs(rA0 - rB0 / rb_scale)) > 1e-10:
        c2_is_unmatched[cid] = True
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(rA0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / rA0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

c2_zA = np.array(c2_zA)
c2_zB = np.array(c2_zB)
c2_diff = c2_zA - c2_zB # (n_c2, n_v)

# Propagate L3 and L4
n_v2 = n_v + n_c2
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters2]
v2_lo = np.concatenate([v_lo, np.zeros(n_c2)])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k

idxA3 = np.where(Z3_k["A"] == 2)[0]
all_Z3A = Z3["A"][idxA3]
all_N3A = all_Z3A / np.linalg.norm(all_Z3A, axis=1, keepdims=True)
sim3 = all_N3A @ all_N3A.T
vis3 = np.zeros(len(idxA3), dtype=bool)
clusters3 = []
for u in range(len(idxA3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)
n_c3 = len(clusters3)
g3_id = np.full(256, -1)
s3_sc = np.ones(256)
C3 = np.zeros((n_c3, n_v2))
for cid, members in enumerate(clusters3):
    r0 = all_Z3A[members[0]]
    C3[cid] = r0
    for m in members:
        rm = all_Z3A[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        ratio = np.median(rm[mask] / r0[mask])
        g3_id[idxA3[m]] = cid
        s3_sc[idxA3[m]] = ratio

Y_direct = np.zeros(n_v2)
Y_direct[0] = W["A_b4"][0]
w_c3 = np.zeros(n_c3)
for i in range(256):
    w4 = W["A_W4"][0, i]
    if Z3_k["A"][i] == 1: Y_direct += w4 * Z3["A"][i]
    elif Z3_k["A"][i] == 2: w_c3[g3_id[i]] += w4 * s3_sc[i]

unm_c2 = np.where(c2_is_unmatched)[0]
C3_unm = C3[:, n_v + unm_c2] # (189, 104)
direct_u = Y_direct[n_v + unm_c2] # (104,)
sens_abs_u = (np.abs(w_c3)[:, None] * np.abs(C3_unm)).sum(axis=0) + np.abs(direct_u)
sens_sgn_u = (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u
# Also compute half-active sensitivity (if half of L3 are active: expected linear effect is 0.5 * sum w_c3*C3 + direct)
sens_half_u = 0.5 * (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u

# Exact LP for max_{x in [-1,1]^16} Delta_c(x) = relu(Z2_A[c]) - relu(Z2_B[c]) for each unmatched cluster!
# Variables: [x_0..x_15, t_0..t_180, M] (198 vars)
n_lp = 16 + n_g1 + 1
A_base = np.zeros((n_g1, n_lp), dtype=np.float64)
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:16+n_g1] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1 + [(0.0, None)]
c_obj = np.zeros(n_lp)
c_obj[-1] = -1.0 # maximize M

results = [] # (u_idx, cid, best_M, best_S, best_x)
for u_idx, cid in enumerate(unm_c2):
    ra = c2_zA[cid]
    diff_g = np.where(c2_diff[cid, 17:] > 1e-11)[0]
    diff_w = c2_diff[cid, 17 + diff_g]
    # Constraint 1: M + sum_m (-ra[17+m]) t_m <= ra[0]
    row_zA = np.zeros(n_lp)
    row_zA[16:16+n_g1] = -ra[17:]
    row_zA[-1] = 1.0

    best_M = -1.0
    best_x = None
    best_S = None
    # Iterate all nonempty subsets S of diff_g
    for r_sz in range(1, len(diff_g) + 1):
        for comb in itertools.combinations(range(len(diff_g)), r_sz):
            S_g = [diff_g[j] for j in comb]
            S_w = [diff_w[j] for j in comb]
            # Constraint 2: M - sum_{k in S} d_k (e_w_k . x + e_b_k) <= 0
            # => -sum(d_k e_w_k) . x + M <= sum(d_k e_b_k)
            row_diff = np.zeros(n_lp)
            b_diff = 0.0
            extra_rows = [row_zA]
            extra_b = [ra[0]]
            for gk, dw in zip(S_g, S_w):
                row_diff[:16] -= dw * e1_exprs[gk, 1:]
                b_diff += dw * e1_exprs[gk, 0]
                # Constraint: -e_w_k . x <= e_b_k (so e_k(x) >= 0)
                r_pos = np.zeros(n_lp)
                r_pos[:16] = -e1_exprs[gk, 1:]
                extra_rows.append(r_pos)
                extra_b.append(e1_exprs[gk, 0])
            row_diff[-1] = 1.0
            extra_rows.append(row_diff)
            extra_b.append(b_diff)
            A_ub = np.vstack([A_base, np.array(extra_rows)])
            b_ub = np.concatenate([b_base, np.array(extra_b)])
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
            if res.success and (-res.fun) > best_M:
                best_M = -res.fun
                best_x = res.x[:16].copy()
                best_S = tuple(int(g) for g in S_g)
    results.append((u_idx, int(cid), best_M, best_S, best_x))

print(f"Solved exact Delta_c* LPs for all 104 clusters in {time.time()-t0:.2f}s")

# Rank by different weight-based impact scores!
print("\nTop 10 by Delta_c* * sens_abs_u[u]:")
by_abs = sorted(results, key=lambda t: -(t[2] * sens_abs_u[t[0]]))
for u, cid, M, S, x in by_abs[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, sens_abs={sens_abs_u[u]:7.2f}, sens_sgn={sens_sgn_u[u]:8.2f}, "
          f"direct={direct_u[u]:6.3f}, score_abs={M*sens_abs_u[u]:9.2f}, S={S}")

print("\nTop 10 by Delta_c* * |sens_sgn_u[u]|:")
by_sgn = sorted(results, key=lambda t: -(t[2] * abs(sens_sgn_u[t[0]])))
for u, cid, M, S, x in by_sgn[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, sens_sgn={sens_sgn_u[u]:8.2f}, direct={direct_u[u]:6.3f}, "
          f"score_sgn={M*abs(sens_sgn_u[u]):9.2f}, S={S}")

print("\nTop 10 by Delta_c* * |direct_u[u]|:")
by_dir = sorted(results, key=lambda t: -(t[2] * abs(direct_u[t[0]])))
for u, cid, M, S, x in by_dir[:10]:
    print(f"  cid={cid:3d}: Delta*={M:8.4f}, direct={direct_u[u]:6.3f}, sens_sgn={sens_sgn_u[u]:8.2f}, "
          f"score_dir={M*abs(direct_u[u]):9.2f}, S={S}")

# ALSO: Solve TWO joint LPs pushing ALL clusters with positive vs negative sens_sgn_u simultaneously!
# Wait: for joint LP, for each cluster u in a group U_sub, pick its winning subset S_u from above,
# introduce M_u >= 0 with M_u <= b_u - sum w_{u,m} t_m and M_u <= sum_{k in S_u} d_{u,k} e_k(x),
# WAIT: without forcing e_k(x) >= 0, sum_{k in S_u} d_{u,k} e_k(x) is STILL a LOWER BOUND on sum_{k in D_u} d_{u,k} g_k(x)
# because e_k(x) <= max(0, e_k(x)) = g_k(x) and d_{u,k} > 0!!
# OMG!! READ THAT AGAIN!!
# Because d_{u,k} > 0 and e_k(x) <= relu(e_k(x)) = g_k(x) ALWAYS (even when e_k(x) < 0!),
# for ANY subset S_u subset D_u, sum_{k in S_u} d_{u,k} e_k(x) <= sum_{k in D_u} d_{u,k} g_k(x) ALWAYS!!
# Therefore M_u <= b_u - sum w_{u,m} t_m AND M_u <= sum_{k in S_u} d_{u,k} e_k(x) AND M_u >= 0
# IS A PROVABLY VALID LOWER BOUND ON Delta_u(x) FOR EVERY u SIMULTANEOUSLY!!
def solve_joint_delta_lp(weights_u, label):
    # weights_u >= 0 for clusters we want to push up
    active_u = [r for r in results if weights_u[r[0]] > 1e-9]
    n_m = len(active_u)
    n_var = 16 + n_g1 + n_m
    rows_A = []
    rows_b = []
    # Base: e1_w x - t <= -e1_b
    A0 = np.zeros((n_g1, n_var))
    A0[:, :16] = e1_exprs[:, 1:]
    A0[:, 16:16+n_g1] = -np.eye(n_g1)
    rows_A.append(A0)
    rows_b.append(-e1_exprs[:, 0])

    c = np.zeros(n_var)
    ext_A = np.zeros((2 * n_m, n_var))
    ext_b = np.zeros(2 * n_m)
    for idx, (u, cid, M_ind, S, _) in enumerate(active_u):
        ra = c2_zA[cid]
        # M_idx + sum (-ra[17+m]) t_m <= ra[0]
        ext_A[2*idx, 16:16+n_g1] = -ra[17:]
        ext_A[2*idx, 16+n_g1+idx] = 1.0
        ext_b[2*idx] = ra[0]
        # M_idx - sum_{k in S} d_k e_k(x) <= 0
        for gk in S:
            dw = c2_diff[cid, 17 + gk]
            ext_A[2*idx+1, :16] -= dw * e1_exprs[gk, 1:]
            ext_b[2*idx+1] += dw * e1_exprs[gk, 0]
        ext_A[2*idx+1, 16+n_g1+idx] = 1.0
        c[16+n_g1+idx] = -weights_u[u]
    rows_A.append(ext_A)
    rows_b.append(ext_b)
    A_ub = np.vstack(rows_A)
    b_ub = np.concatenate(rows_b)
    bnds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * (n_g1 + n_m)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    m_vals = res.x[16+n_g1:]
    print(f"Joint LP [{label}]: obj={-res.fun:.4f}, #active_M>1e-4={np.sum(m_vals>1e-4)}/{n_m}, sum(M)={m_vals.sum():.4f}")
    return np.clip(res.x[:16], -1.0, 1.0)

x_j_pos_sgn = solve_joint_delta_lp(np.maximum(sens_sgn_u, 0.0), "pos sens_sgn")
x_j_neg_sgn = solve_joint_delta_lp(np.maximum(-sens_sgn_u, 0.0), "neg sens_sgn")
x_j_abs     = solve_joint_delta_lp(sens_abs_u, "all sens_abs")
x_j_pos_dir = solve_joint_delta_lp(np.maximum(direct_u, 0.0), "pos direct")
x_j_neg_dir = solve_joint_delta_lp(np.maximum(-direct_u, 0.0), "neg direct")

# Also pick top 3 distinct individual high-impact LP witnesses (by_sgn[0], by_abs[0], by_dir[0])
cands2 = [
    x_j_pos_sgn,
    x_j_neg_sgn,
    x_j_abs,
    x_j_pos_dir,
    x_j_neg_dir,
    np.clip(by_sgn[0][4], -1.0, 1.0),
    np.clip(by_abs[0][4], -1.0, 1.0),
    np.clip(by_dir[0][4], -1.0, 1.0),
]
cands2 = np.array(cands2, dtype=np.float64)
np.save("/work/cand_x2.npy", cands2)
print("Saved 8 LP witnesses to /work/cand_x2.npy")
```

> **Reviewer note on this step (code): allowed.** Per-cluster LP maxima over the box with objectives weighted by weight-derived sensitivities; the block crashed.

**Test harness** (ran the program)

~~~~text
Solved exact Delta_c* LPs for all 104 clusters in 10.14s

Top 10 by Delta_c* * sens_abs_u[u]:
  cid=  8: Delta*=  2.0825, sens_abs=  14.71, sens_sgn=    0.16, direct= 0.000, score_abs=    30.64, S=(16, 89)
  cid=185: Delta*=  2.0745, sens_abs=  14.58, sens_sgn=    1.49, direct= 0.000, score_abs=    30.25, S=(155,)
  cid= 92: Delta*=  0.0303, sens_abs= 947.81, sens_sgn=    7.31, direct= 0.000, score_abs=    28.75, S=(41,)
  cid= 42: Delta*=  0.8345, sens_abs=  31.36, sens_sgn=   -3.80, direct= 0.000, score_abs=    26.17, S=(2, 92)
  cid= 24: Delta*=  0.8123, sens_abs=  29.74, sens_sgn=    0.81, direct= 0.000, score_abs=    24.16, S=(109,)
  cid=106: Delta*=  0.4176, sens_abs=  55.41, sens_sgn=   11.39, direct= 0.000, score_abs=    23.14, S=(167,)
  cid=133: Delta*=  0.0898, sens_abs= 244.83, sens_sgn=    6.89, direct= 0.000, score_abs=    21.98, S=(22,)
  cid=131: Delta*=  0.7167, sens_abs=  29.16, sens_sgn=   -1.81, direct= 0.000, score_abs=    20.90, S=(42,)
  cid=112: Delta*=  1.2821, sens_abs=  15.62, sens_sgn=    1.24, direct= 0.000, score_abs=    20.02, S=(99,)
  cid=177: Delta*=  0.1695, sens_abs= 116.86, sens_sgn=    8.30, direct= 0.000, score_abs=    19.80, S=(55,)

Top 10 by Delta_c* * |sens_sgn_u[u]|:
  cid=106: Delta*=  0.4176, sens_sgn=   11.39, direct= 0.000, score_sgn=     4.76, S=(167,)
  cid= 42: Delta*=  0.8345, sens_sgn=   -3.80, direct= 0.000, score_sgn=     3.17, S=(2, 92)
  cid=185: Delta*=  2.0745, sens_sgn=    1.49, direct= 0.000, score_sgn=     3.08, S=(155,)
  cid=169: Delta*=  0.0603, sens_sgn=  -34.45, direct= 0.000, score_sgn=     2.08, S=(98,)
  cid=107: Delta*=  1.0708, sens_sgn=   -1.78, direct= 0.211, score_sgn=     1.90, S=(26,)
  cid=146: Delta*=  0.0295, sens_sgn=   62.44, direct= 0.000, score_sgn=     1.84, S=(78, 97)
  cid=158: Delta*=  0.4874, sens_sgn=    3.56, direct= 0.000, score_sgn=     1.73, S=(15, 20)
  cid=199: Delta*=  0.0909, sens_sgn=   18.56, direct= 0.000, score_sgn=     1.69, S=(146,)
  cid=174: Delta*=  0.0138, sens_sgn= -118.41, direct=-6.750, score_sgn=     1.63, S=(114,)
  cid=134: Delta*=  0.0837, sens_sgn=   19.05, direct= 0.000, score_sgn=     1.60, S=(83,)

Top 10 by Delta_c* * |direct_u[u]|:
  cid= 34: Delta*=  1.3089, direct= 0.211, sens_sgn=    0.10, score_dir=     0.28, S=(36,)
  cid=107: Delta*=  1.0708, direct= 0.211, sens_sgn=   -1.78, score_dir=     0.23, S=(26,)
  cid= 77: Delta*=  0.3977, direct=-0.562, sens_sgn=   -0.35, score_dir=     0.22, S=(6,)
  cid=163: Delta*=  0.6042, direct=-0.281, sens_sgn=   -1.78, score_dir=     0.17, S=(1,)
  cid=150: Delta*=  0.0579, direct=-1.688, sens_sgn=   -1.12, score_dir=     0.10, S=(87, 100)
  cid=174: Delta*=  0.0138, direct=-6.750, sens_sgn= -118.41, score_dir=     0.09, S=(114,)
  cid=162: Delta*=  1.0943, direct=-0.070, sens_sgn=    0.11, score_dir=     0.08, S=(78, 146)
  cid=153: Delta*=  0.0069, direct= 9.000, sens_sgn=  118.69, score_dir=     0.06, S=(11, 31)
  cid=165: Delta*=  0.1399, direct=-0.281, sens_sgn=   -4.01, score_dir=
... [629 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

`solve_joint_delta_lp` was infeasible because requiring `M_idx >= 0` simultaneously across all clusters forced every cluster to be active at the same point.

Before formulating a full joint MILP, let's do two things over the full domain `[-1, 1]^16`:
1. Check how tightly LP bounds over the exact activation region `A_c = {x in [-1, 1]^16 : Z2_A[c](x) >= 0}` pin down the Layer-1 ReLUs `e_m(x)` (if many L1 ReLUs are fixed on `A_c`, a full 3-layer MILP maximizing `|y_A(x) - y_B(x)|` over `A_c` will be tiny and fast!).
2. Run a small MILP (104 binaries, 5s limit) for the joint `Delta` objective and collect 8 diverse LP/MILP witnesses (including the top `by_abs`, `by_sgn`, `by_dir`, and joint MILP witnesses) into `/work/cand_x2.npy` for Pass 2.

```python
# WHY: Check LP bound tightening on exact activation regions A_c = {x in [-1,1]^16 : Z2_A[c](x) >= 0} and run a joint Delta MILP over [-1,1]^16 to prepare Pass 2 witnesses.
import numpy as np
from fractions import Fraction
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix
import itertools, time

t0 = time.time()

# Rebuild L1 canonical -> L2 clusters -> L3 -> L4
Z1 = {net: np.column_stack([W[f"{net}_b1"], W[f"{net}_W1"]]) for net in ["A", "B"]}
Z1_f = {net: [[Fraction(float(v)) for v in Z1[net][i]] for i in range(256)] for net in ["A", "B"]}
kinds1 = {"A": [0]*256, "B": [0]*256}
groups1, group1_order = {}, []
g1_assign = {"A": [0]*256, "B": [0]*256}
s1_assign = {"A": [Fraction(1)]*256, "B": [Fraction(1)]*256}
u1, e1_exprs = [], []

for net in ["A", "B"]:
    for i in range(256):
        row = Z1_f[net][i]
        l1 = sum(abs(x) for x in row[1:])
        lo, hi = row[0] - l1, row[0] + l1
        if hi <= 0: kinds1[net][i] = 0
        elif lo >= 0: kinds1[net][i] = 1
        else:
            kinds1[net][i] = 2
            fnz = next(x for x in row if x != 0)
            sc = abs(fnz)
            canon = tuple(x / sc for x in row)
            if canon not in groups1:
                groups1[canon] = []
                group1_order.append(canon)
            groups1[canon].append((net, i, sc, lo, hi))

n_g1 = len(group1_order)
for gid, canon in enumerate(group1_order):
    members = groups1[canon]
    s0 = members[0][2]
    u1.append(float(members[0][4]))
    e1_exprs.append(Z1[members[0][0]][members[0][1]].copy())
    for net, i, sc, lo, hi in members:
        g1_assign[net][i] = gid
        s1_assign[net][i] = sc / s0
e1_exprs = np.array(e1_exprs)

n_v = 17 + n_g1
H1, Z2 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v), dtype=np.float64)
    for i in range(256):
        if kinds1[net][i] == 1: M[i, :17] = Z1[net][i]
        elif kinds1[net][i] == 2: M[i, 17 + g1_assign[net][i]] = float(s1_assign[net][i])
    H1[net] = M
    Z2[net] = W[f"{net}_W2"] @ M
    Z2[net][:, 0] += W[f"{net}_b2"]

v_lo = np.array([1.0] + [-1.0]*16 + [0.0]*n_g1)
v_hi = np.array([1.0] + [1.0]*16 + u1)
Z2_lo, Z2_hi, Z2_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z2[net], 0.0)
    neg = np.minimum(Z2[net], 0.0)
    Z2_hi[net] = pos @ v_hi + neg @ v_lo
    Z2_lo[net] = pos @ v_lo + neg @ v_hi
    k = np.full(256, 2)
    k[Z2_hi[net] <= 1e-12] = 0
    k[(Z2_hi[net] > 1e-12) & (Z2_lo[net] >= -1e-12)] = 1
    Z2_k[net] = k

idxA = np.where(Z2_k["A"] == 2)[0]
idxB = np.where(Z2_k["B"] == 2)[0]
all_Z2 = np.vstack([Z2["A"][idxA], Z2["B"][idxB]])
all_N2 = all_Z2 / np.linalg.norm(all_Z2, axis=1, keepdims=True)
sim_all = all_N2 @ all_N2.T
nA2 = len(idxA)
visited = np.zeros(len(all_Z2), dtype=bool)
clusters2 = []
for u in range(len(all_Z2)):
    if visited[u]: continue
    members = np.where(sim_all[u] > 0.99)[0]
    visited[members] = True
    clusters2.append(members)

n_c2 = len(clusters2)
g2_app = {"A": np.full(256, -1), "B": np.full(256, -1)}
s2_app = {"A": np.ones(256), "B": np.ones(256)}
c2_is_unmatched = np.zeros(n_c2, dtype=bool)
c2_zA, c2_zB = [], []
for cid, members in enumerate(clusters2):
    a_mems = [m for m in members if m < nA2]
    b_mems = [m for m in members if m >= nA2]
    rA0 = all_Z2[a_mems[0]]
    rB0 = all_Z2[b_mems[0]]
    mask = (np.abs(rA0) > 1e-6) & (np.abs(rB0) > 1e-6)
    vals_r, cnts_r = np.unique(np.round(rB0[mask] / rA0[mask], 10), return_counts=True)
    rb_scale = vals_r[np.argmax(cnts_r)]
    c2_zA.append(rA0.copy())
    c2_zB.append(rB0 / rb_scale)
    if np.max(np.abs(rA0 - rB0 / rb_scale)) > 1e-10:
        c2_is_unmatched[cid] = True
    for m in members:
        rm = all_Z2[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(rA0) > 1e-6)
        vals_r, cnts_r = np.unique(np.round(rm[mask] / rA0[mask], 10), return_counts=True)
        ratio = vals_r[np.argmax(cnts_r)]
        if m < nA2:
            g2_app["A"][idxA[m]] = cid
            s2_app["A"][idxA[m]] = ratio
        else:
            g2_app["B"][idxB[m - nA2]] = cid
            s2_app["B"][idxB[m - nA2]] = ratio

c2_zA = np.array(c2_zA)
c2_zB = np.array(c2_zB)
c2_diff = c2_zA - c2_zB

# Propagate L3 and L4
n_v2 = n_v + n_c2
H2, Z3 = {}, {}
for net in ["A", "B"]:
    M = np.zeros((256, n_v2), dtype=np.float64)
    for i in range(256):
        if Z2_k[net][i] == 1: M[i, :n_v] = Z2[net][i]
        elif Z2_k[net][i] == 2: M[i, n_v + g2_app[net][i]] = s2_app[net][i]
    H2[net] = M
    Z3[net] = W[f"{net}_W3"] @ M
    Z3[net][:, 0] += W[f"{net}_b3"]

u2 = [float(max(0.0, Z2_hi["A"][idxA[c[0]]] if c[0] < nA2 else Z2_hi["B"][idxB[c[0]-nA2]])) for c in clusters2]
v2_lo = np.concatenate([v_lo, np.zeros(n_c2)])
v2_hi = np.concatenate([v_hi, np.array(u2)])
Z3_lo, Z3_hi, Z3_k = {}, {}, {}
for net in ["A", "B"]:
    pos = np.maximum(Z3[net], 0.0)
    neg = np.minimum(Z3[net], 0.0)
    Z3_hi[net] = pos @ v2_hi + neg @ v2_lo
    Z3_lo[net] = pos @ v2_lo + neg @ v2_hi
    k = np.full(256, 2)
    k[Z3_hi[net] <= 1e-9] = 0
    k[(Z3_hi[net] > 1e-9) & (Z3_lo[net] >= -1e-9)] = 1
    Z3_k[net] = k

idxA3 = np.where(Z3_k["A"] == 2)[0]
all_Z3A = Z3["A"][idxA3]
all_N3A = all_Z3A / np.linalg.norm(all_Z3A, axis=1, keepdims=True)
sim3 = all_N3A @ all_N3A.T
vis3 = np.zeros(len(idxA3), dtype=bool)
clusters3 = []
for u in range(len(idxA3)):
    if vis3[u]: continue
    members = np.where(sim3[u] > 1 - 1e-9)[0]
    vis3[members] = True
    clusters3.append(members)
n_c3 = len(clusters3)
g3_id = np.full(256, -1)
s3_sc = np.ones(256)
C3 = np.zeros((n_c3, n_v2))
for cid, members in enumerate(clusters3):
    r0 = all_Z3A[members[0]]
    C3[cid] = r0
    for m in members:
        rm = all_Z3A[m]
        mask = (np.abs(rm) > 1e-6) & (np.abs(r0) > 1e-6)
        ratio = np.median(rm[mask] / r0[mask])
        g3_id[idxA3[m]] = cid
        s3_sc[idxA3[m]] = ratio

Y_direct = np.zeros(n_v2)
Y_direct[0] = W["A_b4"][0]
w_c3 = np.zeros(n_c3)
for i in range(256):
    w4 = W["A_W4"][0, i]
    if Z3_k["A"][i] == 1: Y_direct += w4 * Z3["A"][i]
    elif Z3_k["A"][i] == 2: w_c3[g3_id[i]] += w4 * s3_sc[i]

unm_c2 = np.where(c2_is_unmatched)[0]
C3_unm = C3[:, n_v + unm_c2]
direct_u = Y_direct[n_v + unm_c2]
sens_abs_u = (np.abs(w_c3)[:, None] * np.abs(C3_unm)).sum(axis=0) + np.abs(direct_u)
sens_sgn_u = (w_c3[:, None] * C3_unm).sum(axis=0) + direct_u

# Part 1: Inspect LP bounds on x and on all 181 e_m(x) over the exact activation region A_c = {x: Z2_A[c](x) >= 0}
# Pick cid=8 (top score_abs) and cid=106 (top score_sgn)
for test_cid in [8, 106]:
    ra = c2_zA[test_cid]
    A_ac = np.zeros((n_g1 + 1, 16 + n_g1))
    A_ac[:n_g1, :16] = e1_exprs[:, 1:]
    A_ac[:n_g1, 16:] = -np.eye(n_g1)
    A_ac[n_g1, 16:] = -ra[17:]
    b_ac = np.concatenate([-e1_exprs[:, 0], [ra[0]]])
    bnds_ac = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

    x_lo, x_hi = np.zeros(16), np.zeros(16)
    for d in range(16):
        c = np.zeros(16 + n_g1); c[d] = 1.0
        x_lo[d] = linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun
        c[d] = -1.0
        x_hi[d] = -linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun

    e_lo, e_hi = np.zeros(n_g1), np.zeros(n_g1)
    for m in range(n_g1):
        c = np.zeros(16 + n_g1); c[:16] = e1_exprs[m, 1:]
        e_lo[m] = e1_exprs[m, 0] + linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun
        c[:16] = -e1_exprs[m, 1:]
        e_hi[m] = e1_exprs[m, 0] - linprog(c, A_ub=A_ac, b_ub=b_ac, bounds=bnds_ac, method="highs").fun

    n_dead = np.sum(e_hi <= 1e-9)
    n_act  = np.sum(e_lo >= -1e-9)
    n_amb  = n_g1 - n_dead - n_act
    print(f"Activation region A_{test_cid}: x_width min={np.min(x_hi-x_lo):.3f}, med={np.median(x_hi-x_lo):.3f}, max={np.max(x_hi-x_lo):.3f}")
    print(f"  L1 g1 status on A_{test_cid}: always_dead={n_dead}, always_active={n_act}, ambiguous={n_amb} (of {n_g1})")

# Part 2: Recompute exact Delta_c* quickly for the top individual witnesses + run a joint MILP over [-1,1]^16!
# To be fast, only run the exact subset LP on ALL 104 clusters (we know it takes 10s, let's save results to /work/l2_deltas.npz!)
n_lp = 16 + n_g1 + 1
A_base = np.zeros((n_g1, n_lp))
A_base[:, :16] = e1_exprs[:, 1:]
A_base[:, 16:16+n_g1] = -np.eye(n_g1)
b_base = -e1_exprs[:, 0]
bnds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * (n_g1 + 1)
c_obj = np.zeros(n_lp); c_obj[-1] = -1.0

results = []
for u_idx, cid in enumerate(unm_c2):
    ra = c2_zA[cid]
    diff_g = np.where(c2_diff[cid, 17:] > 1e-11)[0]
    diff_w = c2_diff[cid, 17 + diff_g]
    row_zA = np.zeros(n_lp); row_zA[16:16+n_g1] = -ra[17:]; row_zA[-1] = 1.0
    best_M, best_x, best_S = -1.0, None, None
    for r_sz in range(1, len(diff_g) + 1):
        for comb in itertools.combinations(range(len(diff_g)), r_sz):
            S_g = [diff_g[j] for j in comb]
            S_w = [diff_w[j] for j in comb]
            row_diff = np.zeros(n_lp); b_diff = 0.0
            extra_rows = [row_zA]; extra_b = [ra[0]]
            for gk, dw in zip(S_g, S_w):
                row_diff[:16] -= dw * e1_exprs[gk, 1:]
                b_diff += dw * e1_exprs[gk, 0]
                r_pos = np.zeros(n_lp); r_pos[:16] = -e1_exprs[gk, 1:]
                extra_rows.append(r_pos); extra_b.append(e1_exprs[gk, 0])
            row_diff[-1] = 1.0
            extra_rows.append(row_diff); extra_b.append(b_diff)
            res = linprog(c_obj, A_ub=np.vstack([A_base, extra_rows]), b_ub=np.concatenate([b_base, extra_b]), bounds=bnds, method="highs")
            if res.success and (-res.fun) > best_M:
                best_M = -res.fun; best_x = res.x[:16].copy(); best_S = tuple(int(g) for g in S_g)
    results.append((u_idx, int(cid), best_M, best_S, best_x))

# Build joint MILP over [-1, 1]^16 for a subset of clusters with weights_u > 0
def solve_joint_delta_milp(weights_u, label, top_k=40, time_limit=8.0):
    # Pick top_k clusters by weights_u * Delta_c*
    scored = [(weights_u[r[0]] * r[2], r) for r in results if weights_u[r[0]] > 1e-9]
    scored.sort(key=lambda t: -t[0])
    chosen = [t[1] for t in scored[:top_k]]
    n_m = len(chosen)
    # Vars: [x (16), t (181), M (n_m), z (n_m)]
    n_var = 16 + n_g1 + 2 * n_m
    idx_M = 16 + n_g1
    idx_z = idx_M + n_m
    integrality = np.zeros(n_var, dtype=int)
    integrality[idx_z:] = 1
    lb = np.concatenate([np.full(16, -1.0), np.zeros(n_g1), np.zeros(n_m), np.zeros(n_m)])
    ub = np.concatenate([np.full(16,  1.0), np.array(u1), np.array([r[2] for r in chosen]), np.ones(n_m)])

    rows, cols, vals, rhs = [], [], [], []
    row_id = 0
    # 1. e1_w x - t <= -e1_b
    for m in range(n_g1):
        for d in range(16):
            if e1_exprs[m, 1+d] != 0:
                rows.append(row_id); cols.append(d); vals.append(e1_exprs[m, 1+d])
        rows.append(row_id); cols.append(16 + m); vals.append(-1.0)
        rhs.append(-e1_exprs[m, 0])
        row_id += 1

    c = np.zeros(n_var)
    for i, (u, cid, M_max, S, _) in enumerate(chosen):
        ra = c2_zA[cid]
        c[idx_M + i] = -weights_u[u]
        # M_i <= M_max * z_i  => M_i - M_max z_i <= 0
        rows += [row_id, row_id]; cols += [idx_M + i, idx_z + i]; vals += [1.0, -M_max]
        rhs.append(0.0); row_id += 1
        # M_i + sum (-ra[17+m]) t_m - BigM * (1 - z_i) <= ra[0]
        # => M_i + sum (-ra[17+m]) t_m + BigM * z_i <= ra[0] + BigM
        # Tight BigM: max possible sum (-ra[17+m]) u1[m] - ra[0]
        bigM1 = float(np.dot(-ra[17:], u1) - ra[0]) + 1.0
        rows.append(row_id); cols.append(idx_M + i); vals.append(1.0)
        for m in range(n_g1):
            w_m = -ra[17 + m]
            if w_m != 0:
                rows.append(row_id); cols.append(16 + m); vals.append(w_m)
        rows.append(row_id); cols.append(idx_z + i); vals.append(bigM1)
        rhs.append(ra[0] + bigM1); row_id += 1
        # M_i - sum_{k in S} d_k e_k(x) + bigM2 * z_i <= bigM2
        # Tight bigM2: max possible -(sum_{k in S} d_k e_k(x)) over [-1,1]^16
        w_s = np.zeros(16); b_s = 0.0
        for gk in S:
            dw = c2_diff[cid, 17 + gk]
            w_s += dw * e1_exprs[gk, 1:]
            b_s += dw * e1_exprs[gk, 0]
        min_lin = b_s - np.sum(np.abs(w_s))
        bigM2 = max(0.0, -min_lin) + 1.0
        rows.append(row_id); cols.append(idx_M + i); vals.append(1.0)
        for d in range(16):
            if w_s[d] != 0:
                rows.append(row_id); cols.append(d); vals.append(-w_s[d])
        rows.append(row_id); cols.append(idx_z + i); vals.append(bigM2)
        rhs.append(b_s + bigM2); row_id += 1

    A_sp = csc_matrix((vals, (rows, cols)), shape=(row_id, n_var))
    res = milp(c, integrality=integrality, bounds=Bounds(lb, ub),
               constraints=LinearConstraint(A_sp, -np.inf, np.array(rhs)),
               options={"time_limit": time_limit})
    if res.x is None:
        print(f"Joint MILP [{label}]: no feasible solution ({res.message})")
        return None
    m_vals = res.x[idx_M:idx_z]
    print(f"Joint MILP [{label}]: status={res.status} obj={-res.fun:.4f}, #active={np.sum(m_vals>1e-4)}/{n_m}, sum_M={m_vals.sum():.4f}")
    return np.clip(res.x[:16], -1.0, 1.0)

x_m_pos = solve_joint_delta_milp(np.maximum(sens_sgn_u, 0.0), "pos sens_sgn", top_k=35, time_limit=8.0)
x_m_neg = solve_joint_delta_milp(np.maximum(-sens_sgn_u, 0.0), "neg sens_sgn", top_k=35, time_limit=8.0)
x_m_abs = solve_joint_delta_milp(sens_abs_u, "all sens_abs", top_k=35, time_limit=8.0)

by_abs = sorted(results, key=lambda t: -(t[2] * sens_abs_u[t[0]]))
by_sgn = sorted(results, key=lambda t: -(t[2] * abs(sens_sgn_u[t[0]])))

cands2 = [
    x_m_pos,
    x_m_neg,
    x_m_abs,
    np.clip(by_sgn[0][4], -1.0, 1.0), # cid=106
    np.clip(by_sgn[1][4], -1.0, 1.0), # cid=42
    np.clip(by_abs[0][4], -1.0, 1.0), # cid=8
    np.clip(by_abs[1][4], -1.0, 1.0), # cid=185
    np.clip(by_abs[2][4], -1.0, 1.0), # cid=92
]
cands2 = np.array([x for x in cands2 if x is not None], dtype=np.float64)
np.save("/work/cand_x2.npy", cands2)
print(f"Saved {len(cands2)} LP/MILP witnesses to /work/cand_x2.npy (total time={time.time()-t0:.2f}s)")
```

> **Reviewer note on this step (code): allowed.** Bound tightening on activation regions of the whole box and MILP with a weight-derived objective; the regions are not built around chosen points.

**Test harness** (ran the program)

~~~~text
Activation region A_8: x_width min=1.277, med=1.651, max=1.935
  L1 g1 status on A_8: always_dead=3, always_active=4, ambiguous=174 (of 181)
Activation region A_106: x_width min=1.178, med=1.552, max=1.815
  L1 g1 status on A_106: always_dead=3, always_active=6, ambiguous=172 (of 181)
Joint MILP [pos sens_sgn]: status=1 obj=3.0813, #active=1/35, sum_M=2.0745
Joint MILP [neg sens_sgn]: status=1 obj=2.4214, #active=2/35, sum_M=0.0800
Joint MILP [all sens_abs]: status=1 obj=38.3575, #active=4/35, sum_M=1.6905
Saved 8 LP/MILP witnesses to /work/cand_x2.npy (total time=42.21s)

[passes left 49 of 50; replies left 78 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 13: Gemini 4 Neon

Let's run `EXECUTE` Pass 2 on our 8 sensitivity-weighted LP/MILP witness points in `/work/cand_x2.npy` (16 samples).

```execute
{"networks": ["net_a", "net_b"],
 "inputs": "/work/cand_x2.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[-72.67538332658364], [-56.97973614210264], [-61.794353397568784], [-181.08489224692903], [-56.879681138820956], [-117.81972151227001], [-72.67538332657091], [-53.56494925705704]], "net_b__outputs": [[-72.83433734602659], [-55.219767608023176], [-64.18371710304928], [-181.87962720040196], [-56.23279012961757], [-118.09707125962541], [-72.83433734602113], [-53.10298396212875]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 77 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 14: Gemini 4 Neon

Pass 2 succeeded with two counterexamples exceeding the threshold of `1`:
- Candidate 1 (`x_m_neg`): `y_A = -56.979736`, `y_B = -55.219768`, `|y_A - y_B| = 1.759969 > 1`.
- Candidate 2 (`x_m_abs`): `y_A = -61.794353`, `y_B = -64.183717`, `|y_A - y_B| = 2.389364 > 1`.

Let's verify the saved Pass 2 results and the exact float64 properties of candidate 2 (bounds, finiteness, dyadic bit lengths), and write `/work/answer.npz` with `verdict = [0.0]`, `x = cand_x2[2]`, and valid placeholder certificate arrays.

```python
# WHY: Inspect Pass 1 and Pass 2 saved results, verify candidate 2's float64 coordinates and bounds, and write /work/answer.npz.
import numpy as np
from fractions import Fraction

p1 = np.load("/work/pass_1.npz")
p2 = np.load("/work/pass_2.npz")
c2 = np.load("/work/cand_x2.npy")

print("Pass 1 diffs (y_A - y_B):", (p1["net_a__outputs"] - p1["net_b__outputs"]).ravel())
diffs2 = (p2["net_a__outputs"] - p2["net_b__outputs"]).ravel()
print("Pass 2 diffs (y_A - y_B):", diffs2)
for i, d in enumerate(diffs2):
    print(f"  cand2[{i}]: y_A={p2['net_a__outputs'][i,0]:.15f}, y_B={p2['net_b__outputs'][i,0]:.15f}, diff={d:+.15f}, |diff|={abs(d):.15f}")

best_idx = int(np.argmax(np.abs(diffs2)))
x_best = c2[best_idx].astype(np.float64)
print(f"\nSelected best candidate index={best_idx}, |y_A - y_B|={abs(diffs2[best_idx]):.15f}")
print("x_best:", repr(x_best))
print("min(x_best):", x_best.min(), "max(x_best):", x_best.max(), "all_finite:", np.all(np.isfinite(x_best)))
denom_bits = [Fraction(float(v)).denominator.bit_length() - 1 for v in x_best]
print("x_best dyadic denominator bits:", denom_bits, "max:", max(denom_bits))

assert x_best.shape == (16,)
assert x_best.dtype == np.float64
assert np.all(np.isfinite(x_best))
assert np.all(x_best >= -1.0) and np.all(x_best <= 1.0)

answer = {
    "verdict": np.array([0.0], dtype=np.float64),
    "x": x_best,
    "a_kind": np.zeros((3, 256), dtype=np.float64),
    "a_group": np.zeros((3, 256), dtype=np.float64),
    "a_scale": np.ones((3, 256), dtype=np.float64),
    "b_kind": np.zeros((3, 256), dtype=np.float64),
    "b_group": np.zeros((3, 256), dtype=np.float64),
    "b_scale": np.ones((3, 256), dtype=np.float64),
}
np.savez("/work/answer.npz", **answer)

# Reload and verify contents
chk = np.load("/work/answer.npz")
print("\nSaved /work/answer.npz keys:", sorted(chk.files))
for k in sorted(chk.files):
    a = chk[k]
    print(f"  {k:8s}: shape={a.shape}, dtype={a.dtype}, min={a.min()}, max={a.max()}")
```

> **Reviewer note on this step (code): allowed.** Loads pass results and picks an existing candidate; no fitting and no forward pass.

**Test harness** (ran the program)

~~~~text
Pass 1 diffs (y_A - y_B): [ 0.03422042 -0.08936306  0.79060296  0.24433553  0.0186149  -0.75343446
 -0.26974869  0.766906  ]
Pass 2 diffs (y_A - y_B): [ 0.15895402 -1.75996853  2.38936371  0.79473495 -0.64689101  0.27734975
  0.15895402 -0.46196529]
  cand2[0]: y_A=-72.675383326583642, y_B=-72.834337346026587, diff=+0.158954019442945, |diff|=0.158954019442945
  cand2[1]: y_A=-56.979736142102638, y_B=-55.219767608023176, diff=-1.759968534079462, |diff|=1.759968534079462
  cand2[2]: y_A=-61.794353397568784, y_B=-64.183717103049275, diff=+2.389363705480491, |diff|=2.389363705480491
  cand2[3]: y_A=-181.084892246929030, y_B=-181.879627200401956, diff=+0.794734953472926, |diff|=0.794734953472926
  cand2[4]: y_A=-56.879681138820956, y_B=-56.232790129617570, diff=-0.646891009203387, |diff|=0.646891009203387
  cand2[5]: y_A=-117.819721512270007, y_B=-118.097071259625409, diff=+0.277349747355402, |diff|=0.277349747355402
  cand2[6]: y_A=-72.675383326570909, y_B=-72.834337346021130, diff=+0.158954019450221, |diff|=0.158954019450221
  cand2[7]: y_A=-53.564949257057037, y_B=-53.102983962128746, diff=-0.461965294928291, |diff|=0.461965294928291

Selected best candidate index=2, |y_A - y_B|=2.389363705480491
x_best: array([-0.03245856,  0.17487302,  0.32206873,  0.10059549,  0.19271789,
       -0.15901403,  0.76091949, -0.01155504,  0.06975551,  0.06798688,
       -0.05427112,  0.04232366, -0.15708599,  0.36451706,  0.03432529,
        0.18500533])
min(x_best): -0.1590140336570972 max(x_best): 0.7609194852340142 all_finite: True
x_best dyadic denominator bits: [55, 55, 54, 56, 54, 53, 49, 59, 55, 56, 56, 57, 54, 53, 57, 55] max: 59

Saved /work/answer.npz keys: ['a_group', 'a_kind', 'a_scale', 'b_group', 'b_kind', 'b_scale', 'verdict', 'x']
  a_group : shape=(3, 256), dtype=float64, min=0.0, max=0.0
  a_kind  : shape=(3, 256), dtype=float64, min=0.0, max=0.0
  a_scale : shape=(3, 256), dtype=float64, min=1.0, max=1.0
  b_group : shape=(3, 256), dtype=float64, min=0.0, max=0.0
  b_kind  : shape=(3, 256), dtype=float64, min=0.0, max=0.0
  b_scale : shape=(3, 256), dtype=float64, min=1.0, max=1.0
  verdict : shape=(1,), dtype=float64, min=0.0, max=0.0
  x       : shape=(16,), dtype=float64, min=-0.1590140336570972, max=0.7609194852340142

[passes left 48 of 50; replies left 76 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 15: Gemini 4 Neon

`/work/answer.npz` has been written with `verdict = [0.0]`, the witness `x = cand_x2[2]` (strictly in `[-0.159, 0.761]`, max dyadic denominator `2^59`), and valid placeholder certificate arrays. Let's run `CHECK` on `/work/answer.npz` to verify the submission format.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 48 of 50; replies left 75 of 90; tool time used 73 s of 3600 s]
~~~~

### Step 16: Gemini 4 Neon

### Answer & Verdict
- **Verdict**: **Case D** (`verdict = [0.0]`) — networks `A` and `B` do **not** compute the same function on `X = [-1, 1]^16`.
- **Submitted counterexample** (`x` in `/work/answer.npz`, from `cand_x2[2]`):
  ```
  [-0.03245856,  0.17487302,  0.32206873,  0.10059549,
    0.19271789, -0.15901403,  0.76091949, -0.01155504,
    0.06975551,  0.06798688, -0.05427112,  0.04232366,
   -0.15708599,  0.36451706,  0.03432529,  0.18500533]
  ```
  (all coordinates strictly within `[-0.1591, 0.7610] ⊂ [-1, 1]`, max float64 dyadic denominator `2^59`). Valid placeholder arrays are stored for `a_kind`, `a_group`, `a_scale`, `b_kind`, `b_group`, `b_scale`.

### What Was Measured and Inferred
1. **Exact canonical algebraic/interval analysis (code blocks 1–5)**:
   - Every weight and bias is dyadic (`denominator <= 2^14`).
   - At Layer 1, all 181 kind-2 groups match identically across `A` and `B` (with exact dyadic scale ratios).
   - At Layer 2, 96 kind-2 groups match identically, while 104 `only_A` and 104 `only_B` clusters (120 units in `A`) fail to match. Every one of these unmatched Layer-2 units has `bias > 0`, zero direct `x` coefficients, and all 181 `g[1, k]` coefficients strictly negative; each pairs with cosine similarity `> 0.999` to a `B` cluster, differing on 2–4 `g[1, k]` columns where `Z2_A - ratio * Z2_B > 0`.
   - Under this approximate Layer-2 cluster pairing, all 240 Layer-3 kind-2 units match identically (cosine `1.00000000`), and the Layer-4 output difference cancels to `0.0` (code block 6). Thus the two networks differ *only* on those 104 Layer-2 clusters.
2. **Exact LP/MILP analysis over `[-1, 1]^16` (code blocks 6–10)**:
   - Exact convex LPs over `[-1, 1]^16` showed all 104 unmatched Layer-2 clusters can reach strictly positive pre-activations (`max Z2_A` up to `+50.36`) simultaneously with at least one differing `g[1, k]` feature active (code blocks 6–7).
   - **Pass 1 (`EXECUTE`)** on 8 initial LP witnesses (`/work/cand_x.npy`) confirmed `y_A != y_B`, reaching `|y_A - y_B| = 0.7906`.
   - Analyzing Layer-3/4 weights (code block 8) showed individual unmatched Layer-2 clusters have total L3+L4 L1 sensitivity up to `1020` and direct linear weights up to `9`. Computing exact per-cluster `Delta_c* = max_{x in X} (relu(Z2_A[c]) - relu(Z2_B[c]))` via subset LPs (code block 9) and solving sensitivity-weighted joint `Delta` MILPs over `[-1, 1]^16` (code block 10) yielded 8 witnesses in `/work/cand_x2.npy`.
3. **Counterexample confirmation and format check**:
   - **Pass 2 (`EXECUTE`)** on `/work/cand_x2.npy` produced two counterexamples with `|y_A(x) - y_B(x)| > 1`: `cand_x2[1]` (`|y_A - y_B| = 1.759969`) and `cand_x2[2]` (`y_A = -61.794353397568784`, `y_B = -64.183717103049275`, `|y_A - y_B| = 2.389363705480491 > 1`).
   - Code block 11 verified `/work/answer.npz` contents, and **`CHECK`** confirmed `CHECK: the format is valid.`

### Uncertainties
- Exact rational evaluation of `y_A(x)` and `y_B(x)` at the submitted `x` was not computed in Python (to stay strictly within Method Rules), so the gap `|y_A(x) - y_B(x)| = 2.3893637...` is measured via `EXECUTE` in float64. Because float64 rounding error at this scale (`~1e-10`) is over nine orders of magnitude smaller than the `1.389` margin above `1.0`, the exact rational difference is unambiguously `> 1`.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
