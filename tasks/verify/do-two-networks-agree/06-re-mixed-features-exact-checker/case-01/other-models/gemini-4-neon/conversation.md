# Conversation of Gemini 4 Neon: Prove two networks agree or show a difference: re-mixed features, exact checker, case 01

| | |
|---|---|
| Task | [Prove two networks agree or show a difference](../../../../README.md) |
| Model | Gemini 4 Neon (`gemini-4-neon`), reasoning effort XHigh |
| Connection | Google's Antigravity command-line client, which adds its own agent instructions and tools |
| Hidden test | **Passed** |
| Counts as | **pass** (the rule check found no broken rule) |
| Replies | 18 |
| Test runs used | 3 of 50 |
| Model time | 13.2 min |

Files: [`../../task-prompt.txt`](../../task-prompt.txt) (the task exactly as the model received it, the same text as for Astra 6), [`messages.jsonl`](messages.jsonl) (every message in full), [`programs/`](programs) (each program the model wrote and ran), [`submitted-answer.npz`](submitted-answer.npz) (the answer it handed in), [`result.json`](result.json), [`reviewer-notes.json`](reviewer-notes.json).

## Reviewer's summary

Written by an automated reviewer that saw the conversation but not the grade.

**Rule check:** All computations were symbolic or LP/MILP analysis over the box, or weight-only bounds. The submitted point is an existing candidate selected by EXECUTE results.

## The conversation

Step 0 is the task itself, in [`../../task-prompt.txt`](../../task-prompt.txt). Each step below is one reply from the model, followed by the answer of the test harness (the program that runs the model's code and test runs). Harness answers longer than 3,000 characters are cut here; `messages.jsonl` has them in full.

### Step 1: Gemini 4 Neon

I will inspect the preloaded weights in `W`, check the available Python libraries, and examine the structure and interval bounds of layer 1 for both networks.

```python
# WHY: Inspect weight arrays in W, verify shapes/dtypes/dyadic structure, and inspect layer 1 exact interval bounds and unit alignment.
import numpy as np
from fractions import Fraction

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}, nnz={np.count_nonzero(arr)}")

# Check available solvers/packages
for mod in ["scipy", "sympy", "networkx", "z3", "pulp", "cvxpy", "ortools", "highspy"]:
    try:
        __import__(mod)
        print(f"Module available: {mod}")
    except ImportError:
        pass

# Check dyadic exponent range of weights
def check_dyadic(arr):
    nz = arr[arr != 0]
    if nz.size == 0:
        return (0, 0)
    mant, exp = np.frexp(nz)
    # exact binary fraction: check smallest power of 2
    min_p = 100
    max_p = -100
    for val in nz[:500]:
        f = Fraction(float(val))
        d = f.denominator
        # d is a power of 2
        p = d.bit_length() - 1
        assert (1 << p) == d, f"Non-dyadic: {val} -> {f}"
        min_p = min(min_p, -p)
        max_p = max(max_p, f.numerator.bit_length() - p)
    return (min_p, max_p)

for k in sorted(W.keys()):
    print(f"  {k} dyadic bit-range sample: {check_dyadic(W[k])}")

# Quick float64 preview of Layer 1 interval bounds (exact check to follow)
for net in ["A", "B"]:
    W1 = W[f"{net}_W1"]
    b1 = W[f"{net}_b1"]
    rad = np.sum(np.abs(W1), axis=1)
    lo = b1 - rad
    hi = b1 + rad
    n_dead = np.sum(hi <= 0)
    n_lin = np.sum(lo >= 0)
    n_split = np.sum((lo < 0) & (hi > 0))
    min_abs_hi = np.min(np.abs(hi))
    min_abs_lo = np.min(np.abs(lo))
    print(f"Layer 1 {net}: dead(hi<=0)={n_dead}, linear(lo>=0)={n_lin}, split={n_split}, min|hi|={min_abs_hi:.3e}, min|lo|={min_abs_lo:.3e}")
```

> **Reviewer note on this step (code): allowed.** Interval bounds of layer 1 over the box, computed from weights only.

**Test harness** (ran the program)

~~~~text
Keys in W: ['A_W1', 'A_W2', 'A_W3', 'A_W4', 'A_b1', 'A_b2', 'A_b3', 'A_b4', 'B_W1', 'B_W2', 'B_W3', 'B_W4', 'B_b1', 'B_b2', 'B_b3', 'B_b4']
  A_W1: shape=(256, 16), dtype=float64, min=-12, max=16, nnz=3829
  A_W2: shape=(256, 256), dtype=float64, min=-208, max=416, nnz=54452
  A_W3: shape=(256, 256), dtype=float64, min=-156, max=240, nnz=52557
  A_W4: shape=(1, 256), dtype=float64, min=-52.875, max=121.5, nnz=230
  A_b1: shape=(256,), dtype=float64, min=-61, max=120, nnz=248
  A_b2: shape=(256,), dtype=float64, min=-9033.31, max=4919.19, nnz=256
  A_b3: shape=(256,), dtype=float64, min=-12661.4, max=16130.9, nnz=256
  A_b4: shape=(1,), dtype=float64, min=171.113, max=171.113, nnz=1
  B_W1: shape=(256, 16), dtype=float64, min=-10, max=32, nnz=3800
  B_W2: shape=(256, 256), dtype=float64, min=-352, max=488, nnz=54550
  B_W3: shape=(256, 256), dtype=float64, min=-140, max=172, nnz=53703
  B_W4: shape=(1, 256), dtype=float64, min=-47, max=51.4062, nnz=229
  B_b1: shape=(256,), dtype=float64, min=-89, max=164, nnz=249
  B_b2: shape=(256,), dtype=float64, min=-2677.38, max=2234.19, nnz=256
  B_b3: shape=(256,), dtype=float64, min=-4249.12, max=4573.88, nnz=256
  B_b4: shape=(1,), dtype=float64, min=84.3633, max=84.3633, nnz=1
Module available: scipy
Module available: sympy
Module available: networkx
  A_W1 dyadic bit-range sample: (-6, 4)
  A_W2 dyadic bit-range sample: (-12, 5)
  A_W3 dyadic bit-range sample: (-8, 5)
  A_W4 dyadic bit-range sample: (-11, 7)
  A_b1 dyadic bit-range sample: (-6, 7)
  A_b2 dyadic bit-range sample: (-10, 14)
  A_b3 dyadic bit-range sample: (-9, 14)
  A_b4 dyadic bit-range sample: (-8, 8)
  B_W1 dyadic bit-range sample: (-6, 4)
  B_W2 dyadic bit-range sample: (-8, 7)
  B_W3 dyadic bit-range sample: (-12, 3)
  B_W4 dyadic bit-range sample: (-11, 6)
  B_b1 dyadic bit-range sample: (-6, 8)
  B_b2 dyadic bit-range sample: (-10, 12)
  B_b3 dyadic bit-range sample: (-9, 13)
  B_b4 dyadic bit-range sample: (-8, 7)
Layer 1 A: dead(hi<=0)=9, linear(lo>=0)=12, split=235, min|hi|=1.562e-02, min|lo|=3.125e-02
Layer 1 B: dead(hi<=0)=10, linear(lo>=0)=13, split=233, min|hi|=6.250e-02, min|lo|=3.125e-02

[passes left 50 of 50; replies left 89 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 2: Gemini 4 Neon

I will run the exact algebraic layer-by-layer certificate analysis (exact rational affine expressions, interval bounds, kind 0/1/2 classification, and positive-proportional grouping) across all layers of networks A and B to determine whether they match symbolically or where they diverge.

```python
# WHY: Run exact rational layer-by-layer canonical certificate construction (affine expressions, interval bounds, positive-proportional grouping) from the weights alone to test exact equivalence or pinpoint divergence.
import time
import math
from fractions import Fraction
import numpy as np

t0 = time.time()

def to_exact_matrix(arr):
    """Convert float64 array (dyadic) to (int_array, shift) where arr == int_array * 2^(-shift)."""
    # Find max denominator power of 2
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        d = f.denominator
        s = d.bit_length() - 1
        assert (1 << s) == d, f"Non-dyadic value {val}"
        if s > max_shift:
            max_shift = s
    scale = 1 << max_shift
    # Check exactness
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        num = f.numerator * (1 << (max_shift - (f.denominator.bit_length() - 1)))
        int_arr[idx] = num
    return int_arr, max_shift

# Convert all weights to exact scaled integers
W_int = {}
W_shift = {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])
    print(f"Converted {k}: shift={W_shift[k]}, max_abs_int={max(abs(v) for v in W_int[k].flat) if W_int[k].size else 0}")

print(f"Conversion done in {time.time() - t0:.2f}s")

# Variables:
# index 0: constant term (1)
# index 1..16: x_0..x_15 (each in [-1, 1])
# index 17..: g[l, k] (each in [0, u[l, k]])
# Store each expression as (row_ints_list, denom_int) where expr = row_ints / denom, denom > 0.
# Actually, keeping a single global denom_expr per layer makes matrix-vector ops pure Python int!
# Wait: let's track exact Fraction for u_bounds and per-unit canonical scales.

def canonical_ray_int(vec):
    """Given a list of ints (not all zero), return (canon_tuple, scale_gcd_pos)
    where vec[j] == scale_gcd_pos * canon_tuple[j] and gcd(canon_tuple) == 1, scale_gcd_pos > 0."""
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, abs(v))
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

# We'll maintain for each layer:
# var_names: list of names for columns 0..n_vars-1 (col 0 is '1', cols 1..16 are x_0..x_15, then g variables)
# var_upper: list of Fraction u for each g variable (None for col 0 and x)
var_names = ["1"] + [f"x_{i}" for i in range(16)]
var_upper_num = [None] * 17  # exact Fraction for g vars

# At layer 0, "expressions" for x are just columns 1..16
# For layer 1, pre-activations are W1 @ x + b1
# Let's build layer by layer!

# Represent each unit's pre-activation expression as a list of Fractions?
# Wait: let's check how fast exact scaled-int representation is.
# If all variables g[l, k] are normalized with canonical_ray_int (so canon_tuple has integer entries and gcd=1),
# then e[l, k] = canon_tuple / denom_of_layer_l!
# Wait: if e[l, k] = canon_tuple / D_l, then unit z = g_scale * e[l, k] where g_scale is an INTEGER!
# Let's check that!
# If all pre-activations at layer l share a common positive integer denominator D_l:
#   z_i = vec_i / D_l, where vec_i is a list of ints.
#   Let (canon, g_scale) = canonical_ray_int(vec_i), so vec_i = g_scale * canon, g_scale > 0 integer!
#   Define e[l, k] = canon / D_l (using the SAME D_l, or simply canon without D_l? Wait: if we define e_raw = canon, then z_i = (g_scale / D_l) * e_raw!).
#   Even cleaner: define symbolic variable g[l, k] = relu(canon) (integer coefficients!).
#   Then unit i's output is (g_scale / D_l) * g[l, k]!
#   Wait: then in layer l+1, W_{l+1} * (unit i output) has denominator 2^{shift_{l+1}} * D_l!
#   Wait: that means EVERY unit in layer l+1 STILL has the EXACT SAME denominator D_{l+1} = 2^{shift_{l+1}} * D_l!
#   NO LCM EXPLOSION! Wait: what about kind-1 units?
#   A kind-1 unit has output = z_i = vec_i / D_l!
#   When multiplied by W_{l+1} (denominator 2^{shift_{l+1}}), it ALSO has denominator 2^{shift_{l+1}} * D_l!
#   And bias b_{l+1} (denominator 2^{shift_b}) just multiplies by D_l * 2^{shift_{l+1} - shift_b} (or lcm of shift_W and shift_b)!
#   OH! MY! GOD! D_l is ALWAYS A POWER OF 2!!
#   WAIT A SECOND! Is that true?!
#   Check!
#   - Layer 1: z_i = vec_i / 2^{S_1}.
#     - kind 0: 0
#     - kind 1: vec_i / 2^{S_1}
#     - kind 2: vec_i = g_scale * canon (where g_scale is a positive integer, gcd(canon)=1).
#       If we define symbolic variable G_k = relu(canon / 2^{S_1}), then z_i = g_scale * G_k (with INTEGER coefficient g_scale, NO extra denominator!)
#       Wait: then kind 1 has denominator 2^{S_1}, while kind 2 has denominator 1 (i.e. 2^{S_1} * g_scale / 2^{S_1})!
#   - Layer 2: W2 (denom 2^{S_W2}) * h1 + b2 (denom 2^{S_b2}):
#     - All terms have denominator dividing 2^{S_1 + S_W2} (or max with S_b2)!
#     - So D_2 is STILL A POWER OF 2!
#     - And every pre-activation in layer 2 is vec_i / 2^{S_2} with INTEGER vec_i!
#   - Layer 3: D_3 is STILL A POWER OF 2!
#   - Layer 4: D_4 is STILL A POWER OF 2!
#   - AND we can check at the end if the g_scale values within each group have <= 53 significant bits so they fit in float64!

# Let's implement this exact power-of-2 integer algorithm!
# Keep exact upper bounds u[G_k] as Fractions (actually dyadic integers / 2^{S_u})!

# Let's track:
# For each variable j in 0..n_vars-1:
#   j=0: constant 1
#   j=1..16: x_{j-1} in [-1, 1]
#   j>=17: G_k in [0, u_k] where u_k is stored as (u_num_int, u_shift) meaning u_num_int / 2^{u_shift}.
# Wait: for upper/lower bound of vec / 2^S:
#   We can keep a single common shift U_shift for all u_k, or just compute upper/lower with exact Fraction or common shift!
#   With common shift U_shift (always power of 2!), u_k is an exact int U_int[k] = u_k * 2^{U_shift}!
#   Then computing upper and lower bounds of a row is pure integer arithmetic!

u_int = [0] * 17  # unused for 0..16
u_shift = 0       # u_k = u_int[k] / 2^u_shift

# Store certificate info
cert_kind = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_group = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_gscale = {"A": np.zeros((3, 256), dtype=object), "B": np.zeros((3, 256), dtype=object)}
layer_groups_info = []

# Layer 0 "outputs": A and B both just see x (16 units, each is unit vector in cols 1..16, shift=0)
# Wait: let's build layer 1 directly from W1, b1, then iterate layers 2, 3, 4!

def build_bounds(vec, vec_shift, n_vars, u_int, u_shift):
    """Compute exact (lo_num, hi_num, bound_shift) for (vec / 2^vec_shift).
    Wait:
      expr = (vec[0] + sum_{j=1..16} vec[j] x_j + sum_{j>=17} vec[j] G_j) / 2^vec_shift.
      Multiply by 2^{vec_shift + u_shift}:
      const_scaled = vec[0] << u_shift
      x_rad_scaled = (sum_{j=1..16} abs(vec[j])) << u_shift
      g_pos = sum_{j>=17, vec[j]>0} vec[j] * u_int[j]
      g_neg = sum_{j>=17, vec[j]<0} vec[j] * u_int[j]
      hi_scaled = const_scaled + x_rad_scaled + g_pos
      lo_scaled = const_scaled - x_rad_scaled + g_neg
    """
    const_s = vec[0] << u_shift
    x_rad = 0
    for j in range(1, 17):
        v = vec[j]
        x_rad += v if v >= 0 else -v
    x_rad_s = x_rad << u_shift
    g_pos = 0
    g_neg = 0
    for j in range(17, n_vars):
        v = vec[j]
        if v > 0:
            g_pos += v * u_int[j]
        elif v < 0:
            g_neg += v * u_int[j]
    return const_s - x_rad_s + g_neg, const_s + x_rad_s + g_pos, vec_shift + u_shift

# Store previous layer output expressions as sparse lists of (col, int_coeff) with a single shift prev_shift
prev_expr = None
prev_shift = 0
n_vars = 17

for layer in [1, 2, 3]:
    tl = time.time()
    n_vars_start = n_vars
    # Determine common shift for this layer's pre-activations
    sW = max(W_shift[f"A_W{layer}"], W_shift[f"B_W{layer}"])
    sb = max(W_shift[f"A_b{layer}"], W_shift[f"B_b{layer}"])
    layer_shift = max(prev_shift + sW, sb)

    pre_vecs = {"A": [], "B": []}
    for net in ["A", "B"]:
        Wm = W_int[f"{net}_W{layer}"]
        Ws = W_shift[f"{net}_W{layer}"]
        bv = W_int[f"{net}_b{layer}"]
        bs = W_shift[f"{net}_b{layer}"]
        mul_W = 1 << (layer_shift - prev_shift - Ws)
        mul_b = 1 << (layer_shift - bs)
        n_out, n_in = Wm.shape
        if layer == 1:
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(16):
                    w = Wm[i, j]
                    if w:
                        vec[1 + j] = w * mul_W
                pre_vecs[net].append(vec)
        else:
            p_ex = prev_expr[net]
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(n_in):
                    w = Wm[i, j]
                    if w and p_ex[j]:
                        wm = w * mul_W
                        for col, coeff in p_ex[j]:
                            vec[col] += wm * coeff
                pre_vecs[net].append(vec)

    # Classify units and group kind-2 units across A then B
    canon_to_gid = {}
    gid_to_varcol = {}
    gid_to_members = {}
    gid_to_hi_scaled = {}
    new_u_shift = layer_shift + u_shift
    # Upscale existing u_int to new_u_shift if needed
    u_diff = new_u_shift - u_shift
    if u_diff > 0:
        u_int = [v << u_diff for v in u_int]
        u_shift = new_u_shift

    next_expr = {"A": [], "B": []}
    counts = {"A": [0, 0, 0], "B": [0, 0, 0]}
    for net in ["A", "B"]:
        for i in range(256):
            vec = pre_vecs[net][i]
            lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift - u_diff)
            # Wait: careful! u_int was already shifted by u_diff! Let's fix that cleanly:
            # Let's compute bounds using u_int BEFORE shifting u_int!
            pass
    # Wait, let's not mess up u_shift; let's redo the loop cleanly without mutating u_int until after bounds!
    break
```
Actually let me fix that inline bug BEFORE running the code! Let me write the clean version right now without the `break`.I will run the exact rational layer-by-layer canonical certificate analysis across all layers of networks A and B to determine whether they match symbolically or where they diverge.

```python
# WHY: Run exact rational layer-by-layer canonical certificate construction (affine expressions, interval bounds, positive-proportional grouping) from the weights alone to test exact equivalence or pinpoint divergence.
import time
import math
from fractions import Fraction
import numpy as np

t0 = time.time()

def to_exact_matrix(arr):
    """Convert float64 array (dyadic) to (int_array, shift) where arr == int_array * 2^(-shift)."""
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        d = f.denominator
        s = d.bit_length() - 1
        assert (1 << s) == d, f"Non-dyadic value {val}"
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int = {}
W_shift = {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

print(f"Converted all weights to exact scaled ints in {time.time() - t0:.2f}s")

def canonical_ray_int(vec):
    """Return (canon_tuple, g_scale) where vec == g_scale * canon_tuple, g_scale > 0 int, gcd(canon_tuple) == 1."""
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    """Exact bounds (lo_num, hi_num, bound_shift) for (vec / 2^vec_shift)."""
    const_s = vec[0] << u_shift_cur
    x_rad = 0
    for j in range(1, 17):
        v = vec[j]
        x_rad += v if v >= 0 else -v
    x_rad_s = x_rad << u_shift_cur
    g_pos = 0
    g_neg = 0
    for j in range(17, n_vars):
        v = vec[j]
        if v > 0:
            g_pos += v * u_int_cur[j]
        elif v < 0:
            g_neg += v * u_int_cur[j]
    return const_s - x_rad_s + g_neg, const_s + x_rad_s + g_pos, vec_shift + u_shift_cur

var_names = ["1"] + [f"x_{i}" for i in range(16)]
# u_int[j] / 2^u_shift is exact upper bound of variable j (for j >= 17)
u_int = [0] * 17
u_shift = 0
n_vars = 17

prev_expr = None
prev_shift = 0

cert_kind = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_group = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_gscale = {"A": np.zeros((3, 256), dtype=object), "B": np.zeros((3, 256), dtype=object)}

for layer in [1, 2, 3]:
    tl = time.time()
    n_vars_start = n_vars
    sW = max(W_shift[f"A_W{layer}"], W_shift[f"B_W{layer}"])
    sb = max(W_shift[f"A_b{layer}"], W_shift[f"B_b{layer}"])
    layer_shift = max(prev_shift + sW, sb)

    pre_vecs = {"A": [], "B": []}
    for net in ["A", "B"]:
        Wm = W_int[f"{net}_W{layer}"]
        Ws = W_shift[f"{net}_W{layer}"]
        bv = W_int[f"{net}_b{layer}"]
        bs = W_shift[f"{net}_b{layer}"]
        mul_W = 1 << (layer_shift - prev_shift - Ws)
        mul_b = 1 << (layer_shift - bs)
        n_out, n_in = Wm.shape
        if layer == 1:
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(16):
                    w = Wm[i, j]
                    if w:
                        vec[1 + j] = w * mul_W
                pre_vecs[net].append(vec)
        else:
            p_ex = prev_expr[net]
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(n_in):
                    w = Wm[i, j]
                    if w and p_ex[j]:
                        wm = w * mul_W
                        for col, coeff in p_ex[j]:
                            vec[col] += wm * coeff
                pre_vecs[net].append(vec)

    canon_to_gid = {}
    gid_to_varcol = {}
    gid_to_members = {}
    new_u_entries = []  # list of (u_num_at_bshift, bshift)

    next_expr = {"A": [], "B": []}
    counts = {"A": [0, 0, 0], "B": [0, 0, 0]}
    next_shift = layer_shift

    for net in ["A", "B"]:
        for i in range(256):
            vec = pre_vecs[net][i]
            lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift)
            if hi_s <= 0:
                kind = 0
                counts[net][0] += 1
                cert_kind[net][layer - 1, i] = 0
                next_expr[net].append([])
            elif lo_s >= 0:
                kind = 1
                counts[net][1] += 1
                cert_kind[net][layer - 1, i] = 1
                next_expr[net].append([(col, val) for col, val in enumerate(vec) if val != 0])
            else:
                kind = 2
                counts[net][2] += 1
                cert_kind[net][layer - 1, i] = 2
                canon, gscale = canonical_ray_int(vec)
                if canon not in canon_to_gid:
                    gid = len(canon_to_gid)
                    canon_to_gid[canon] = gid
                    varcol = n_vars
                    n_vars += 1
                    var_names.append(f"g[{layer},{gid}]")
                    gid_to_varcol[gid] = varcol
                    gid_to_members[gid] = []
                    # e[layer, gid] = canon / 2^layer_shift
                    # upper bound of vec / 2^layer_shift is hi_s / 2^b_shift, so for e = vec / gscale:
                    # Wait: hi_s is divisible by gscale because vec == gscale * canon!
                    assert hi_s % gscale == 0
                    new_u_entries.append((hi_s // gscale, b_shift))
                else:
                    gid = canon_to_gid[canon]
                    varcol = gid_to_varcol[gid]
                cert_group[net][layer - 1, i] = gid
                cert_gscale[net][layer - 1, i] = gscale
                gid_to_members[gid].append((net, i, gscale))
                # output is gscale * G_gid = (gscale * 2^layer_shift) * G_gid / 2^layer_shift
                next_expr[net].append([(varcol, gscale << layer_shift)])

    # Update u_int and u_shift for new g variables
    if new_u_entries:
        b_shift_new = new_u_entries[0][1]
        assert b_shift_new >= u_shift
        if b_shift_new > u_shift:
            diff = b_shift_new - u_shift
            u_int = [v << diff for v in u_int]
            u_shift = b_shift_new
        for u_num, bs in new_u_entries:
            assert bs == u_shift
            u_int.append(u_num)

    # Analyze group matching between A and B
    n_both = sum(1 for m in gid_to_members.values() if any(x[0] == "A" for x in m) and any(x[0] == "B" for x in m))
    n_only_A = sum(1 for m in gid_to_members.values() if all(x[0] == "A" for x in m))
    n_only_B = sum(1 for m in gid_to_members.values() if all(x[0] == "B" for x in m))
    multi_A = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "A") > 1)
    multi_B = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "B") > 1)
    print(f"Layer {layer} ({time.time()-tl:.2f}s): shift={layer_shift}, u_shift={u_shift}")
    print(f"  A kinds (0,1,2)={counts['A']}, B kinds (0,1,2)={counts['B']}")
    print(f"  Total kind-2 groups={len(canon_to_gid)}: shared={n_both}, only_A={n_only_A}, only_B={n_only_B}, multi_in_A={multi_A}, multi_in_B={multi_B}")

    prev_expr = next_expr
    prev_shift = next_shift

# Now compute output layer 4: y_A and y_B!
layer = 4
sW = max(W_shift["A_W4"], W_shift["B_W4"])
sb = max(W_shift["A_b4"], W_shift["B_b4"])
out_shift = max(prev_shift + sW, sb)

y_vecs = {}
for net in ["A", "B"]:
    Wm = W_int[f"{net}_W4"]
    Ws = W_shift[f"{net}_W4"]
    bv = W_int[f"{net}_b4"]
    bs = W_shift[f"{net}_b4"]
    mul_W = 1 << (out_shift - prev_shift - Ws)
    mul_b = 1 << (out_shift - bs)
    vec = [0] * n_vars
    vec[0] = bv[0] * mul_b
    p_ex = prev_expr[net]
    for j in range(256):
        w = Wm[0, j]
        if w and p_ex[j]:
            wm = w * mul_W
            for col, coeff in p_ex[j]:
                vec[col] += wm * coeff
    y_vecs[net] = vec

diff_vec = [y_vecs["A"][c] - y_vecs["B"][c] for c in range(n_vars)]
nnz_diff = [(c, var_names[c], diff_vec[c]) for c in range(n_vars) if diff_vec[c] != 0]
print(f"\nOutput layer 4: out_shift={out_shift}, total vars={n_vars}")
print(f"Number of nonzero coefficients in (y_A - y_B): {len(nnz_diff)}")
for c, name, val in nnz_diff[:30]:
    f = Fraction(val, 1 << out_shift)
    print(f"  {name}: {float(f):.8g} (exact {f})")

if len(nnz_diff) > 0:
    lo_d, hi_d, bd_shift = build_bounds(diff_vec, out_shift, n_vars, u_int, u_shift)
    print(f"Interval bounds on (y_A - y_B): [{float(Fraction(lo_d, 1 << bd_shift)):.6g}, {float(Fraction(hi_d, 1 << bd_shift)):.6g}]")
```

> **Reviewer note on this step (code): allowed.** Symbolic affine-expression construction; the harness did not run it (two action blocks).

**Test harness** (reply not understood)

~~~~text
A reply may hold at most one action block; this one holds 2. Nothing was run.
[passes left 50 of 50; replies left 88 of 90; tool time used 1 s of 3600 s]
~~~~

### Step 3: Gemini 4 Neon

I will run the exact rational layer-by-layer canonical certificate analysis across all layers of networks A and B to test exact algebraic equivalence or pinpoint where they diverge.

```python
# WHY: Run exact rational layer-by-layer canonical certificate construction (affine expressions, interval bounds, positive-proportional grouping) from the weights alone to test exact equivalence or pinpoint divergence.
import time
import math
from fractions import Fraction
import numpy as np

t0 = time.time()

def to_exact_matrix(arr):
    """Convert float64 array (dyadic) to (int_array, shift) where arr == int_array * 2^(-shift)."""
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        d = f.denominator
        s = d.bit_length() - 1
        assert (1 << s) == d, f"Non-dyadic value {val}"
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int = {}
W_shift = {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

print(f"Converted all weights to exact scaled ints in {time.time() - t0:.2f}s")

def canonical_ray_int(vec):
    """Return (canon_tuple, g_scale) where vec == g_scale * canon_tuple, g_scale > 0 int, gcd(canon_tuple) == 1."""
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    """Exact bounds (lo_num, hi_num, bound_shift) for (vec / 2^vec_shift)."""
    const_s = vec[0] << u_shift_cur
    x_rad = 0
    for j in range(1, 17):
        v = vec[j]
        x_rad += v if v >= 0 else -v
    x_rad_s = x_rad << u_shift_cur
    g_pos = 0
    g_neg = 0
    for j in range(17, n_vars):
        v = vec[j]
        if v > 0:
            g_pos += v * u_int_cur[j]
        elif v < 0:
            g_neg += v * u_int_cur[j]
    return const_s - x_rad_s + g_neg, const_s + x_rad_s + g_pos, vec_shift + u_shift_cur

var_names = ["1"] + [f"x_{i}" for i in range(16)]
u_int = [0] * 17
u_shift = 0
n_vars = 17

prev_expr = None
prev_shift = 0

cert_kind = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_group = {"A": np.zeros((3, 256), dtype=int), "B": np.zeros((3, 256), dtype=int)}
cert_gscale = {"A": np.zeros((3, 256), dtype=object), "B": np.zeros((3, 256), dtype=object)}

for layer in [1, 2, 3]:
    tl = time.time()
    n_vars_start = n_vars
    sW = max(W_shift[f"A_W{layer}"], W_shift[f"B_W{layer}"])
    sb = max(W_shift[f"A_b{layer}"], W_shift[f"B_b{layer}"])
    layer_shift = max(prev_shift + sW, sb)

    pre_vecs = {"A": [], "B": []}
    for net in ["A", "B"]:
        Wm = W_int[f"{net}_W{layer}"]
        Ws = W_shift[f"{net}_W{layer}"]
        bv = W_int[f"{net}_b{layer}"]
        bs = W_shift[f"{net}_b{layer}"]
        mul_W = 1 << (layer_shift - prev_shift - Ws)
        mul_b = 1 << (layer_shift - bs)
        n_out, n_in = Wm.shape
        if layer == 1:
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(16):
                    w = Wm[i, j]
                    if w:
                        vec[1 + j] = w * mul_W
                pre_vecs[net].append(vec)
        else:
            p_ex = prev_expr[net]
            for i in range(n_out):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(n_in):
                    w = Wm[i, j]
                    if w and p_ex[j]:
                        wm = w * mul_W
                        for col, coeff in p_ex[j]:
                            vec[col] += wm * coeff
                pre_vecs[net].append(vec)

    canon_to_gid = {}
    gid_to_varcol = {}
    gid_to_members = {}
    new_u_entries = []

    next_expr = {"A": [], "B": []}
    counts = {"A": [0, 0, 0], "B": [0, 0, 0]}
    next_shift = layer_shift

    for net in ["A", "B"]:
        for i in range(256):
            vec = pre_vecs[net][i]
            lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift)
            if hi_s <= 0:
                counts[net][0] += 1
                cert_kind[net][layer - 1, i] = 0
                next_expr[net].append([])
            elif lo_s >= 0:
                counts[net][1] += 1
                cert_kind[net][layer - 1, i] = 1
                next_expr[net].append([(col, val) for col, val in enumerate(vec) if val != 0])
            else:
                counts[net][2] += 1
                cert_kind[net][layer - 1, i] = 2
                canon, gscale = canonical_ray_int(vec)
                if canon not in canon_to_gid:
                    gid = len(canon_to_gid)
                    canon_to_gid[canon] = gid
                    varcol = n_vars
                    n_vars += 1
                    var_names.append(f"g[{layer},{gid}]")
                    gid_to_varcol[gid] = varcol
                    gid_to_members[gid] = []
                    assert hi_s % gscale == 0
                    new_u_entries.append((hi_s // gscale, b_shift))
                else:
                    gid = canon_to_gid[canon]
                    varcol = gid_to_varcol[gid]
                cert_group[net][layer - 1, i] = gid
                cert_gscale[net][layer - 1, i] = gscale
                gid_to_members[gid].append((net, i, gscale))
                next_expr[net].append([(varcol, gscale << layer_shift)])

    if new_u_entries:
        b_shift_new = new_u_entries[0][1]
        assert b_shift_new >= u_shift
        if b_shift_new > u_shift:
            diff = b_shift_new - u_shift
            u_int = [v << diff for v in u_int]
            u_shift = b_shift_new
        for u_num, bs in new_u_entries:
            assert bs == u_shift
            u_int.append(u_num)

    n_both = sum(1 for m in gid_to_members.values() if any(x[0] == "A" for x in m) and any(x[0] == "B" for x in m))
    n_only_A = sum(1 for m in gid_to_members.values() if all(x[0] == "A" for x in m))
    n_only_B = sum(1 for m in gid_to_members.values() if all(x[0] == "B" for x in m))
    multi_A = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "A") > 1)
    multi_B = sum(1 for m in gid_to_members.values() if sum(1 for x in m if x[0] == "B") > 1)
    print(f"Layer {layer} ({time.time()-tl:.2f}s): shift={layer_shift}, u_shift={u_shift}")
    print(f"  A kinds (0,1,2)={counts['A']}, B kinds (0,1,2)={counts['B']}")
    print(f"  Total kind-2 groups={len(canon_to_gid)}: shared={n_both}, only_A={n_only_A}, only_B={n_only_B}, multi_in_A={multi_A}, multi_in_B={multi_B}")

    prev_expr = next_expr
    prev_shift = next_shift

# Output layer 4
sW = max(W_shift["A_W4"], W_shift["B_W4"])
sb = max(W_shift["A_b4"], W_shift["B_b4"])
out_shift = max(prev_shift + sW, sb)

y_vecs = {}
for net in ["A", "B"]:
    Wm = W_int[f"{net}_W4"]
    Ws = W_shift[f"{net}_W4"]
    bv = W_int[f"{net}_b4"]
    bs = W_shift[f"{net}_b4"]
    mul_W = 1 << (out_shift - prev_shift - Ws)
    mul_b = 1 << (out_shift - bs)
    vec = [0] * n_vars
    vec[0] = bv[0] * mul_b
    p_ex = prev_expr[net]
    for j in range(256):
        w = Wm[0, j]
        if w and p_ex[j]:
            wm = w * mul_W
            for col, coeff in p_ex[j]:
                vec[col] += wm * coeff
    y_vecs[net] = vec

diff_vec = [y_vecs["A"][c] - y_vecs["B"][c] for c in range(n_vars)]
nnz_diff = [(c, var_names[c], diff_vec[c]) for c in range(n_vars) if diff_vec[c] != 0]
print(f"\nOutput layer 4: out_shift={out_shift}, total vars={n_vars}")
print(f"Number of nonzero coefficients in (y_A - y_B): {len(nnz_diff)}")
for c, name, val in nnz_diff[:30]:
    f = Fraction(val, 1 << out_shift)
    print(f"  {name}: {float(f):.8g} (exact {f})")

if len(nnz_diff) > 0:
    lo_d, hi_d, bd_shift = build_bounds(diff_vec, out_shift, n_vars, u_int, u_shift)
    print(f"Interval bounds on (y_A - y_B): [{float(Fraction(lo_d, 1 << bd_shift)):.6g}, {float(Fraction(hi_d, 1 << bd_shift)):.6g}]")
```

> **Reviewer note on this step (code): allowed.** Exact symbolic certificate-style analysis over the whole box; no concrete input is evaluated.

**Test harness** (ran the program)

~~~~text
Converted all weights to exact scaled ints in 0.67s
Layer 1 (0.01s): shift=6, u_shift=6
  A kinds (0,1,2)=[9, 12, 235], B kinds (0,1,2)=[10, 13, 233]
  Total kind-2 groups=180: shared=180, only_A=0, only_B=0, multi_in_A=47, multi_in_B=44
Layer 2 (0.11s): shift=20, u_shift=26
  A kinds (0,1,2)=[8, 15, 233], B kinds (0,1,2)=[5, 14, 237]
  Total kind-2 groups=305: shared=81, only_A=112, only_B=112, multi_in_A=38, multi_in_B=41
Layer 3 (0.20s): shift=32, u_shift=58
  A kinds (0,1,2)=[5, 16, 235], B kinds (0,1,2)=[4, 11, 241]
  Total kind-2 groups=364: shared=0, only_A=182, only_B=182, multi_in_A=45, multi_in_B=55

Output layer 4: out_shift=43, total vars=866
Number of nonzero coefficients in (y_A - y_B): 380
  g[2,13]: 48128 (exact 48128)
  g[2,21]: -24064 (exact -24064)
  g[2,24]: -18048 (exact -18048)
  g[2,40]: -144384 (exact -144384)
  g[2,51]: -24064 (exact -24064)
  g[2,54]: 15040 (exact 15040)
  g[2,63]: 96256 (exact 96256)
  g[2,87]: -48128 (exact -48128)
  g[2,96]: -30080 (exact -30080)
  g[2,111]: 48128 (exact 48128)
  g[2,118]: 12032 (exact 12032)
  g[2,124]: 12032 (exact 12032)
  g[2,126]: 288768 (exact 288768)
  g[2,140]: 24064 (exact 24064)
  g[2,152]: -48128 (exact -48128)
  g[2,153]: -48128 (exact -48128)
  g[2,155]: 24064 (exact 24064)
  g[2,168]: -24064 (exact -24064)
  g[2,181]: -12032 (exact -12032)
  g[2,199]: -24064 (exact -24064)
  g[2,203]: 48128 (exact 48128)
  g[2,206]: 18048 (exact 18048)
  g[2,211]: -15040 (exact -15040)
  g[2,214]: 48128 (exact 48128)
  g[2,216]: -48128 (exact -48128)
  g[2,218]: -24064 (exact -24064)
  g[2,225]: 24064 (exact 24064)
  g[2,226]: -12032 (exact -12032)
  g[2,228]: -96256 (exact -96256)
  g[2,230]: 144384 (exact 144384)
Interval bounds on (y_A - y_B): [-498657, 498657]

[passes left 50 of 50; replies left 87 of 90; tool time used 3 s of 3600 s]
~~~~

### Step 4: Gemini 4 Neon

Layer 1 kind-2 groups match 100% between A and B (180 shared, 0 unmatched), yet Layer 2 has 81 shared groups and 112 unmatched groups in each network, and the Layer 4 output difference shows exact opposite-sign coefficient pairs. I will inspect the unmatched Layer 2 expressions in A and B to see how they relate to each other.

```python
# WHY: Inspect the 112 unmatched Layer 2 kind-2 groups in A and B (and kind-0/1 units in Layer 2) to understand how A and B differ at Layer 2.
import math
from fractions import Fraction
import numpy as np

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

var_names = ["1"] + [f"x_{i}" for i in range(16)]
u_int = [0] * 17
u_shift = 0
n_vars = 17
prev_expr = None
prev_shift = 0

for layer in [1, 2]:
    n_vars_start = n_vars
    sW = max(W_shift[f"A_W{layer}"], W_shift[f"B_W{layer}"])
    sb = max(W_shift[f"A_b{layer}"], W_shift[f"B_b{layer}"])
    layer_shift = max(prev_shift + sW, sb)

    pre_vecs = {"A": [], "B": []}
    for net in ["A", "B"]:
        Wm, Ws = W_int[f"{net}_W{layer}"], W_shift[f"{net}_W{layer}"]
        bv, bs = W_int[f"{net}_b{layer}"], W_shift[f"{net}_b{layer}"]
        mul_W = 1 << (layer_shift - prev_shift - Ws)
        mul_b = 1 << (layer_shift - bs)
        if layer == 1:
            for i in range(256):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(16):
                    if Wm[i, j]:
                        vec[1 + j] = Wm[i, j] * mul_W
                pre_vecs[net].append(vec)
        else:
            p_ex = prev_expr[net]
            for i in range(256):
                vec = [0] * n_vars_start
                vec[0] = bv[i] * mul_b
                for j in range(256):
                    w = Wm[i, j]
                    if w and p_ex[j]:
                        wm = w * mul_W
                        for col, coeff in p_ex[j]:
                            vec[col] += wm * coeff
                pre_vecs[net].append(vec)

    if layer == 1:
        canon_to_gid = {}
        gid_to_varcol = {}
        new_u = []
        next_expr = {"A": [], "B": []}
        for net in ["A", "B"]:
            for i in range(256):
                vec = pre_vecs[net][i]
                lo_s, hi_s, b_shift = build_bounds(vec, layer_shift, n_vars_start, u_int, u_shift)
                if hi_s <= 0:
                    next_expr[net].append([])
                elif lo_s >= 0:
                    next_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
                else:
                    canon, gscale = canonical_ray_int(vec)
                    if canon not in canon_to_gid:
                        gid = len(canon_to_gid)
                        canon_to_gid[canon] = gid
                        varcol = n_vars
                        n_vars += 1
                        var_names.append(f"g[1,{gid}]")
                        gid_to_varcol[gid] = varcol
                        new_u.append((hi_s // gscale, b_shift))
                    else:
                        gid = canon_to_gid[canon]
                        varcol = gid_to_varcol[gid]
                    next_expr[net].append([(varcol, gscale << layer_shift)])
        b_shift_new = new_u[0][1]
        if b_shift_new > u_shift:
            u_int = [v << (b_shift_new - u_shift) for v in u_int]
            u_shift = b_shift_new
        for u_num, bs in new_u:
            u_int.append(u_num)
        prev_expr = next_expr
        prev_shift = layer_shift
        l1_canons = canon_to_gid
        # Check if any L1 canons are exact negatives of another L1 canon!
        neg_pairs = []
        canon_list = list(canon_to_gid.keys())
        for c in canon_list:
            neg_c = tuple(-v for v in c)
            if neg_c in canon_to_gid and canon_to_gid[c] < canon_to_gid[neg_c]:
                neg_pairs.append((canon_to_gid[c], canon_to_gid[neg_c]))
        print(f"Layer 1 exact-negative kind-2 pairs (e and -e): {len(neg_pairs)}", neg_pairs[:10])
    else:
        # Analyze Layer 2 pre_vecs!
        # Convert to float64 normalized vectors to find near-matches / cosine similarities between A and B!
        A_mat = np.array([[float(Fraction(v, 1 << layer_shift)) for v in vec] for vec in pre_vecs["A"]], dtype=np.float64)
        B_mat = np.array([[float(Fraction(v, 1 << layer_shift)) for v in vec] for vec in pre_vecs["B"]], dtype=np.float64)
        A_norm = np.linalg.norm(A_mat, axis=1, keepdims=True)
        B_norm = np.linalg.norm(B_mat, axis=1, keepdims=True)
        cos = (A_mat @ B_mat.T) / (A_norm @ B_norm.T + 1e-30)
        best_B_for_A = np.argmax(cos, axis=1)
        best_cos_A = cos[np.arange(256), best_B_for_A]
        print(f"Layer 2 cosine similarity (A unit -> best B unit): min={best_cos_A.min():.8f}, median={np.median(best_cos_A):.8f}")
        # Inspect exact differences between best-matched A and B pairs!
        exact_match = 0
        near_match_diffs = {}
        for i in range(256):
            j = best_B_for_A[i]
            # Check ratio on a dominant coordinate
            vA = pre_vecs["A"][i]
            vB = pre_vecs["B"][j]
            # Find coordinate with largest |vA|
            k_max = max(range(len(vA)), key=lambda c: abs(vA[c]))
            if vB[k_max] == 0:
                continue
            r = Fraction(vA[k_max], vB[k_max])
            # compute vA - r * vB
            diffs = []
            for c in range(len(vA)):
                d = Fraction(vA[c], 1 << layer_shift) - r * Fraction(vB[c], 1 << layer_shift)
                if d != 0:
                    diffs.append((c, var_names[c], d))
            if len(diffs) == 0:
                exact_match += 1
            else:
                key = tuple(name for _, name, _ in diffs)
                near_match_diffs.setdefault(key, []).append((i, j, float(r), [(n, float(d)) for _, n, d in diffs[:5]]))
        print(f"Layer 2 exact proportional matches (all 256 A units): {exact_match}")
        print(f"Distinct diff variable-sets among non-exact matches: {len(near_match_diffs)}")
        for key, items in sorted(near_match_diffs.items(), key=lambda kv: -len(kv[1]))[:15]:
            print(f"  vars={key[:8]} (len={len(key)}): count={len(items)}, example={items[0]}")
```

> **Reviewer note on this step (code): allowed.** Compares symbolic expression coefficients derived from weights.

**Test harness** (ran the program)

~~~~text
Layer 1 exact-negative kind-2 pairs (e and -e): 0 []
Layer 2 cosine similarity (A unit -> best B unit): min=0.71929436, median=0.99998750
Layer 2 exact proportional matches (all 256 A units): 103
Distinct diff variable-sets among non-exact matches: 130
  vars=('g[1,23]', 'g[1,51]') (len=2): count=3, example=(185, np.int64(207), 0.25, [('g[1,23]', 0.03125), ('g[1,51]', 0.0625)])
  vars=('g[1,52]', 'g[1,111]') (len=2): count=2, example=(3, np.int64(44), 2.0, [('g[1,52]', 0.125), ('g[1,111]', 0.0625)])
  vars=('g[1,12]', 'g[1,68]', 'g[1,140]') (len=3): count=2, example=(8, np.int64(2), 0.015625, [('g[1,12]', 0.078125), ('g[1,68]', 0.0625), ('g[1,140]', 0.015625)])
  vars=('g[1,139]', 'g[1,146]') (len=2): count=2, example=(13, np.int64(209), 0.25, [('g[1,139]', 1.0), ('g[1,146]', 0.75)])
  vars=('g[1,0]', 'g[1,77]', 'g[1,114]', 'g[1,144]') (len=4): count=2, example=(20, np.int64(191), 0.5, [('g[1,0]', 0.5), ('g[1,77]', 0.5), ('g[1,114]', 0.5), ('g[1,144]', 1.5)])
  vars=('g[1,5]', 'g[1,15]', 'g[1,30]', 'g[1,136]') (len=4): count=2, example=(21, np.int64(115), 4.0, [('g[1,5]', 3.0), ('g[1,15]', 4.0), ('g[1,30]', 7.0), ('g[1,136]', 1.0)])
  vars=('g[1,60]', 'g[1,114]', 'g[1,123]', 'g[1,144]') (len=4): count=2, example=(32, np.int64(185), 0.25, [('g[1,60]', 0.875), ('g[1,114]', 0.125), ('g[1,123]', 0.25), ('g[1,144]', 0.875)])
  vars=('g[1,15]', 'g[1,33]', 'g[1,68]', 'g[1,121]') (len=4): count=2, example=(49, np.int64(80), 1.0, [('g[1,15]', 0.4375), ('g[1,33]', 0.375), ('g[1,68]', 0.0625), ('g[1,121]', 0.4375)])
  vars=('g[1,5]', 'g[1,139]', 'g[1,151]') (len=3): count=2, example=(60, np.int64(254), 1.0, [('g[1,5]', 0.09375), ('g[1,139]', 0.15625), ('g[1,151]', 0.0625)])
  vars=('g[1,32]', 'g[1,58]', 'g[1,121]') (len=3): count=2, example=(68, np.int64(82), 0.5, [('g[1,32]', 0.5), ('g[1,58]', 1.0), ('g[1,121]', 1.5)])
  vars=('g[1,8]', 'g[1,32]', 'g[1,107]') (len=3): count=2, example=(71, np.int64(55), 0.25, [('g[1,8]', 0.6875), ('g[1,32]', 0.3125), ('g[1,107]', 0.1875)])
  vars=('x_0', 'x_1', 'x_2', 'x_3', 'x_4', 'x_5', 'x_6', 'x_7') (len=34): count=2, example=(80, np.int64(33), 1.7210481825866442, [('x_0', 8.896027049873204), ('x_1', 3.0566356720202874), ('x_2', -10.314454775993237), ('x_3', 8.685545224006763), ('x_4', -1.169061707523246)])
  vars=('g[1,15]', 'g[1,33]', 'g[1,41]', 'g[1,165]') (len=4): count=2, example=(100, np.int64(232), 8.0, [('g[1,15]', 0.25), ('g[1,33]', 0.5), ('g[1,41]', 0.5), ('g[1,165]', 0.25)])
  vars=('g[1,5]', 'g[1,74]') (len=2): count=2, example=(105, np.int64(116), 1.0, [('g[1,5]', 0.5), ('g[1,74]', 0.5)])
  vars=('g[1,15]', 'g[1,23]', 'g[1,153]') (len=3): count=2, example=(119, np.int64(92), 8.0, [('g[1,15]', 3.0), ('g[1,23]', 1.0), ('g[1,153]', 9.0)])

[passes left 50 of 50; replies left 86 of 90; tool time used 4 s of 3600 s]
~~~~

### Step 5: Gemini 4 Neon

I will inspect the Layer 1 groups that appear in the Layer 2 differences between A and B, verify the raw Layer 1 and Layer 2 weights for a concrete mismatched pair (such as A unit 185 vs B unit 207), and check whether those Layer 1 groups have special properties (e.g., exact bounds, multiplicities, or sign relationships).

```python
# WHY: Inspect the Layer 1 groups appearing in Layer 2 mismatches and verify raw weight calculations on concrete mismatched Layer 2 unit pairs to determine the cause of the Layer 2 discrepancies.
import math
from fractions import Fraction
import numpy as np

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

# Rebuild Layer 1 exact expressions
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_pre = {"A": [], "B": []}
l1_bounds = {"A": [], "B": []}
l1_kind = {"A": [], "B": []}
canon_to_gid = {}
gid_to_canon = {}
gid_to_units = {}
gid_to_bounds = {}

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW = 1 << (s1 - Ws)
    mb = 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        l1_pre[net].append(vec)
        rad = sum(abs(v) for v in vec[1:])
        lo, hi = vec[0] - rad, vec[0] + rad
        l1_bounds[net].append((Fraction(lo, 1 << s1), Fraction(hi, 1 << s1)))
        if hi <= 0:
            l1_kind[net].append((0, -1, 0))
        elif lo >= 0:
            l1_kind[net].append((1, -1, 0))
        else:
            canon, gscale = canonical_ray_int(vec)
            if canon not in canon_to_gid:
                gid = len(canon_to_gid)
                canon_to_gid[canon] = gid
                gid_to_canon[gid] = canon
                gid_to_units[gid] = {"A": [], "B": []}
                gid_to_bounds[gid] = (Fraction(lo // gscale, 1 << s1), Fraction(hi // gscale, 1 << s1))
            gid = canon_to_gid[canon]
            gid_to_units[gid][net].append((i, gscale))
            l1_kind[net].append((2, gid, gscale))

# Compute exact Layer 2 pre-activations as Fraction arrays of shape (256, 17 + 180)
n_g1 = len(canon_to_gid)
n_v2 = 17 + n_g1
L2 = {"A": np.zeros((256, n_v2), dtype=object), "B": np.zeros((256, n_v2), dtype=object)}
for net in ["A", "B"]:
    L2[net][:, :] = Fraction(0)
    W2 = W[f"{net}_W2"]
    b2 = W[f"{net}_b2"]
    for i in range(256):
        L2[net][i, 0] = Fraction(float(b2[i]))
        for j in range(256):
            w = W2[i, j]
            if w == 0.0:
                continue
            wf = Fraction(float(w))
            k, gid, gs = l1_kind[net][j]
            if k == 0:
                continue
            elif k == 1:
                vec = l1_pre[net][j]
                for c in range(17):
                    if vec[c]:
                        L2[net][i, c] += wf * Fraction(vec[c], 1 << s1)
            else:
                L2[net][i, 17 + gid] += wf * gs

# Now check A[185] vs B[207] specifically!
print("=== Inspecting A_L2[185] vs B_L2[207] ===")
vA = L2["A"][185]
vB = L2["B"][207]
for c in range(n_v2):
    d = vA[c] - Fraction(1, 4) * vB[c]
    if d != 0:
        name = "1" if c == 0 else (f"x_{c-1}" if c < 17 else f"g[1,{c-17}]")
        print(f"  col {c} ({name}): A={vA[c]}, B={vB[c]}, A - 0.25*B = {d}")

# Inspect g[1,23] and g[1,51]!
for gid in [23, 51, 5, 15]:
    print(f"\n=== Layer 1 group g[1,{gid}] ===")
    print("  canon / 2^s1:", [float(Fraction(v, 1 << s1)) for v in gid_to_canon[gid]])
    print("  bounds (lo, hi):", [float(x) for x in gid_to_bounds[gid]])
    print("  units in A:", gid_to_units[gid]["A"])
    print("  units in B:", gid_to_units[gid]["B"])
    # Check raw W2 weights for A[185] and B[207] on these units
    for net, row in [("A", 185), ("B", 207)]:
        contribs = [(u, gs, float(W[f"{net}_W2"][row, u]), float(W[f"{net}_W2"][row, u] * gs)) for u, gs in gid_to_units[gid][net]]
        print(f"  raw W2[{net}[{row}]] contribs from g[1,{gid}]: {contribs}")

# Collect ALL Layer 1 gids that ever appear in ANY mismatch between matched L2 units!
A_f = np.array([[float(x) for x in row] for row in L2["A"]])
B_f = np.array([[float(x) for x in row] for row in L2["B"]])
cos = (A_f @ B_f.T) / (np.linalg.norm(A_f, axis=1, keepdims=True) @ np.linalg.norm(B_f, axis=1, keepdims=True).T + 1e-30)
best_B = np.argmax(cos, axis=1)

diff_gids = set()
diff_signs = {"pos": 0, "neg": 0, "mixed": 0, "other_vars": 0}
for i in range(256):
    j = best_B[i]
    # find ratio on constant or largest x/g coord
    k_max = max(range(n_v2), key=lambda c: abs(L2["A"][i, c]))
    if L2["B"][j, k_max] == 0:
        continue
    r = L2["A"][i, k_max] / L2["B"][j, k_max]
    diffs = [(c, L2["A"][i, c] - r * L2["B"][j, c]) for c in range(n_v2) if L2["A"][i, c] - r * L2["B"][j, c] != 0]
    if not diffs:
        continue
    if any(c < 17 for c, _ in diffs):
        diff_signs["other_vars"] += 1
        continue
    pos = all(d > 0 for _, d in diffs)
    neg = all(d < 0 for _, d in diffs)
    if pos:
        diff_signs["pos"] += 1
    elif neg:
        diff_signs["neg"] += 1
    else:
        diff_signs["mixed"] += 1
    for c, d in diffs:
        diff_gids.add(c - 17)

print(f"\nDiff sign summary across non-exact matched L2 pairs: {diff_signs}")
print(f"Total distinct g[1,k] appearing in pure-g1 diffs: {len(diff_gids)} out of {n_g1}")
print("Sorted diff_gids:", sorted(diff_gids))

# Check properties of diff_gids vs non-diff_gids!
diff_his = [float(gid_to_bounds[g][1]) for g in diff_gids]
nondiff_his = [float(gid_to_bounds[g][1]) for g in range(n_g1) if g not in diff_gids]
diff_los = [float(gid_to_bounds[g][0]) for g in diff_gids]
nondiff_los = [float(gid_to_bounds[g][0]) for g in range(n_g1) if g not in diff_gids]
print(f"diff_gids:    lo in [{min(diff_los):.4g}, {max(diff_los):.4g}], hi in [{min(diff_his):.4g}, {max(diff_his):.4g}]")
print(f"nondiff_gids: lo in [{min(nondiff_los):.4g}, {max(nondiff_los):.4g}], hi in [{min(nondiff_his):.4g}, {max(nondiff_his):.4g}]")

# Check multiplicities in A and B for diff_gids vs non-diff_gids!
diff_mult = [(len(gid_to_units[g]["A"]), len(gid_to_units[g]["B"])) for g in sorted(diff_gids)]
nondiff_mult = [(len(gid_to_units[g]["A"]), len(gid_to_units[g]["B"])) for g in range(n_g1) if g not in diff_gids]
from collections import Counter
print("diff_gids (nA, nB) counts:", Counter(diff_mult))
print("nondiff_gids (nA, nB) counts:", Counter(nondiff_mult))
```

> **Reviewer note on this step (code): allowed.** Builds and compares symbolic layer-2 expressions from weights.

**Test harness** (ran the program)

~~~~text
=== Inspecting A_L2[185] vs B_L2[207] ===
  col 40 (g[1,23]): A=-39/32, B=-5, A - 0.25*B = 1/32
  col 68 (g[1,51]): A=-11/16, B=-3, A - 0.25*B = 1/16

=== Layer 1 group g[1,23] ===
  canon / 2^s1: [-0.140625, 0.078125, -0.03125, 0.015625, 0.0625, -0.0625, 0.109375, 0.09375, 0.09375, -0.046875, -0.109375, -0.09375, 0.109375, -0.078125, -0.109375, 0.0, 0.03125]
  bounds (lo, hi): [-1.265625, 0.984375]
  units in A: [(27, 8), (72, 1)]
  units in B: [(179, 1), (191, 16)]
  raw W2[A[185]] contribs from g[1,23]: [(27, 8, -0.076171875, -0.609375), (72, 1, -0.609375, -0.609375)]
  raw W2[B[207]] contribs from g[1,23]: [(179, 1, -0.0, -0.0), (191, 16, -0.3125, -5.0)]

=== Layer 1 group g[1,51] ===
  canon / 2^s1: [-0.015625, -0.078125, -0.078125, -0.015625, -0.09375, 0.0, -0.046875, -0.0625, -0.03125, -0.015625, 0.109375, 0.0, -0.078125, 0.09375, 0.03125, 0.03125, 0.03125]
  bounds (lo, hi): [-0.8125, 0.78125]
  units in A: [(58, 1), (62, 64)]
  units in B: [(171, 1)]
  raw W2[A[185]] contribs from g[1,51]: [(58, 1, -0.0, -0.0), (62, 64, -0.0107421875, -0.6875)]
  raw W2[B[207]] contribs from g[1,51]: [(171, 1, -3.0, -3.0)]

=== Layer 1 group g[1,5] ===
  canon / 2^s1: [0.0, 0.046875, 0.109375, -0.03125, 0.09375, 0.03125, -0.109375, 0.03125, 0.109375, 0.046875, -0.109375, -0.015625, 0.09375, 0.125, 0.03125, -0.03125, -0.09375]
  bounds (lo, hi): [-1.109375, 1.109375]
  units in A: [(6, 1)]
  units in B: [(115, 4)]
  raw W2[A[185]] contribs from g[1,5]: [(6, 1, -0.65625, -0.65625)]
  raw W2[B[207]] contribs from g[1,5]: [(115, 4, -0.65625, -2.625)]

=== Layer 1 group g[1,15] ===
  canon / 2^s1: [-0.171875, -0.046875, -0.03125, 0.109375, -0.015625, 0.03125, 0.03125, 0.03125, 0.109375, 0.0625, -0.09375, -0.03125, -0.046875, 0.109375, -0.03125, 0.078125, 0.0625]
  bounds (lo, hi): [-1.09375, 0.75]
  units in A: [(16, 2)]
  units in B: [(133, 1)]
  raw W2[A[185]] contribs from g[1,15]: [(16, 2, -0.828125, -1.65625)]
  raw W2[B[207]] contribs from g[1,15]: [(133, 1, -6.625, -6.625)]

Diff sign summary across non-exact matched L2 pairs: {'pos': 133, 'neg': 0, 'mixed': 0, 'other_vars': 20}
Total distinct g[1,k] appearing in pure-g1 diffs: 98 out of 180
Sorted diff_gids: [0, 3, 5, 7, 8, 9, 12, 14, 15, 16, 18, 19, 21, 22, 23, 24, 25, 26, 29, 30, 32, 33, 34, 38, 40, 41, 45, 46, 47, 48, 49, 51, 52, 53, 55, 56, 58, 59, 60, 61, 63, 64, 68, 69, 73, 74, 77, 79, 81, 84, 88, 89, 96, 97, 98, 99, 101, 102, 103, 105, 107, 110, 111, 113, 114, 115, 117, 119, 121, 123, 124, 125, 130, 132, 135, 136, 138, 139, 140, 144, 146, 149, 150, 151, 153, 161, 162, 163, 165, 166, 167, 171, 172, 173, 175, 177, 178, 179]
diff_gids:    lo in [-1.562, -0.8125], hi in [0.6406, 1.406]
nondiff_gids: lo in [-1.312, -0.5625], hi in [0.75, 1.688]
diff_gids (nA, nB) counts: Counter({(1, 1): 57, (2, 1): 16, (1, 2): 12, (1, 3): 6, (2, 2): 4, (3, 1): 2, (2, 3): 1})
nondiff_gids (nA, nB) counts: Counter({(1, 1): 44, (2, 1): 15, (1, 2): 12, (3, 2): 4, (2, 2): 3, (3, 1): 2, (1, 3): 2})

[passes left 50 of 50
... [54 more characters in messages.jsonl]
~~~~

### Step 6: Gemini 4 Neon

Every single one of the 133 pure-`g[1,*]` mismatches in Layer 2 has strictly positive `A - r * B` coefficients (133 positive, 0 negative, 0 mixed), on just 2–4 `g[1, k]` variables per unit. I will now map the full Layer 2 correspondence between A and B, check whether Layer 3 and Layer 4 match once those Layer 2 groups are paired (or have further discrepancies), and inspect the exact structure of the Layer 2 discrepancies and the 20 non-matching (`other_vars`) units.

```python
# WHY: Determine the exact structural relationship between A and B across Layers 2, 3, and 4 by pairing the 112 unmatched Layer 2 groups and inspecting all discrepancies at Layers 2, 3, and 4 purely in weight space.
import math
from fractions import Fraction
import numpy as np

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
var_names = ["1"] + [f"x_{i}" for i in range(16)]
u_int = [0] * 17
u_shift = 0
n_vars = 17

s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                col = n_vars
                n_vars += 1
                var_names.append(f"g[1,{gid}]")
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new

# Build Layer 2 pre-activations
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
bounds2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        bounds2[net].append((lo, hi, bsh))
        if hi <= 0:
            kind2[net].append(0)
        elif lo >= 0:
            kind2[net].append(1)
        else:
            kind2[net].append(2)

# Group Layer 2 kind-2 units separately within A and within B
def group_within(net):
    c2g = {}
    g_list = []
    u_to_g = {}
    for i in range(256):
        if kind2[net][i] != 2:
            continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u_to_g[i] = (gid, gs)
    return c2g, g_list, u_to_g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")
print(f"Layer 2 kind-2 groups: |A|={len(gA)}, |B|={len(gB)}")

# Match gA and gB! First exact matches, then cosine similarity on remaining 112 vs 112
exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]
print(f"Exact L2 kind-2 matches: {len(exact_pairs)}, unmatched_A={len(unmatched_A)}, unmatched_B={len(unmatched_B)}")

# Match unmatched_A and unmatched_B by cosine similarity
A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)

# Check if pairing is a clean 1-to-1 bijection!
best_b_idx = np.argmax(cos_unm, axis=1)
best_a_idx = np.argmax(cos_unm, axis=0)
bijection = all(best_a_idx[best_b_idx[k]] == k for k in range(len(unmatched_A)))
min_match_cos = min(cos_unm[k, best_b_idx[k]] for k in range(len(unmatched_A)))
# Second-best cosine
second_best = []
for k in range(len(unmatched_A)):
    row = np.sort(cos_unm[k])
    second_best.append(row[-2])
print(f"Unmatched 112 vs 112 is 1-to-1 bijection: {bijection}, min_match_cos={min_match_cos:.8f}, max_2nd_cos={max(second_best):.8f}")

# Inspect exact vector differences for all 112 pairs!
# Normalize both by matching their constant term (col 0) or first x term!
pair_ratios = []
diff_stats = []
for k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b_idx[k]]
    vA = gA[ga][0]
    vB = gB[gb][0]
    # Find ratio on cols 0..16 (constant and x)
    ratios_0_16 = set()
    for c in range(17):
        if vA[c] != 0 or vB[c] != 0:
            if vB[c] == 0:
                ratios_0_16.add(None)
            else:
                ratios_0_16.add(Fraction(vA[c], vB[c]))
    assert len(ratios_0_16) == 1 and None not in ratios_0_16, f"Mismatch on const/x for ({ga},{gb}): {ratios_0_16}"
    r = next(iter(ratios_0_16))
    diffs = []
    for c in range(17, n_vars):
        d = Fraction(vA[c], 1) - r * Fraction(vB[c], 1)
        if d != 0:
            # Also record vA[c], r*vB[c]
            diffs.append((c - 17, float(d / (1 << s2)), float(Fraction(vA[c], 1 << s2)), float(r * Fraction(vB[c], 1 << s2))))
    pair_ratios.append((ga, gb, r))
    diff_stats.append((ga, gb, len(diffs), diffs))

print("ALL 112 unmatched L2 kind-2 pairs match EXACTLY on constant + all 16 x_i!")
diff_lens = [x[2] for x in diff_stats]
print(f"Number of differing g[1,*] coords per pair: min={min(diff_lens)}, max={max(diff_lens)}, mean={np.mean(diff_lens):.2f}")
# Check signs of diffs and signs of vA[c] and r*vB[c] on differing coords!
all_d_pos = all(d > 0 for _, _, _, ds in diff_stats for _, d, _, _ in ds)
all_d_neg = all(d < 0 for _, _, _, ds in diff_stats for _, d, _, _ in ds)
all_orig_neg = all(va < 0 and vb < 0 for _, _, _, ds in diff_stats for _, _, va, vb in ds)
orig_signs = [(va > 0, vb > 0, va == 0, vb == 0) for _, _, _, ds in diff_stats for _, _, va, vb in ds]
from collections import Counter
print(f"All diffs positive (A > r*B)? {all_d_pos}; All diffs negative? {all_d_neg}")
print(f"Signs of (vA, r*vB) on differing coords (va>0, vb>0, va==0, vb==0): {Counter(orig_signs)}")
print("Sample 10 unmatched L2 pairs (ga, gb, diffs=[(gid1, diff, vA, r*vB)]):")
for item in diff_stats[:10]:
    print(" ", item[0], item[1], [(g, round(d, 6), round(va, 6), round(vb, 6)) for g, d, va, vb in item[3]])

# Now check what happens at Layer 3 and Layer 4 if we map each unmatched gb -> ga (scaled by r)!
# i.e. test if W3, b3, W4, b4 are IDENTICAL modulo this L2 group pairing!
# Build mapping from (net, L2 unit) -> symbolic L2 expr using shared G2_0..192!
# Wait: also check L2 kind-0 and kind-1 units!
print("\nChecking L2 kind-0 and kind-1 units:")
for net in ["A", "B"]:
    k0 = [i for i in range(256) if kind2[net][i] == 0]
    k1 = [i for i in range(256) if kind2[net][i] == 1]
    print(f"  {net}: kind0={k0}, kind1={k1}")

# Build paired Layer 2 symbolic expressions (pretending the 112 paired L2 groups are the same symbol H2[ga]!)
# For ga in exact_pairs: canonA == canonB, so r = 1.
# For (ga, gb, r) in pair_ratios: vA = r * vB (except on those g[1,*] diffs!), so canon_A ≈ r * canon_B.
# Wait: for unit i in A in group ga with gscale gsA: pre_A = gsA * canonA / 2^s2.
# For unit j in B in group gb with gscale gsB: pre_B = gsB * canonB / 2^s2 ≈ (gsB / r) * canonA / 2^s2!
gb_to_ga_r = {gb: (ga, Fraction(1)) for ga, gb in exact_pairs}
for ga, gb, r in pair_ratios:
    gb_to_ga_r[gb] = (ga, r)

# Represent Layer 3 pre-activations in variables: 0..16 (1, x), 17..196 (g[1,*]), 197..197+192 (H2[0..192])
n_H2 = len(gA)
n_v3 = n_vars + n_H2
L3 = {"A": [None] * 256, "B": [None] * 256}
for net in ["A", "B"]:
    W3 = W[f"{net}_W3"]
    b3 = W[f"{net}_b3"]
    for i in range(256):
        vec = [Fraction(0)] * n_v3
        vec[0] = Fraction(float(b3[i]))
        for j in range(256):
            w = W3[i, j]
            if w == 0.0:
                continue
            wf = Fraction(float(w))
            k = kind2[net][j]
            if k == 0:
                continue
            elif k == 1:
                p = pre2[net][j]
                for c in range(n_vars):
                    if p[c]:
                        vec[c] += wf * Fraction(p[c], 1 << s2)
            else:
                if net == "A":
                    ga, gs = u2gA[j]
                    vec[n_vars + ga] += wf * gs
                else:
                    gb, gs = u2gB[j]
                    ga, r = gb_to_ga_r[gb]
                    vec[n_vars + ga] += wf * (Fraction(gs) / r)
        L3[net][i] = vec

# Check exact proportional matching of Layer 3 units under this L2 pairing!
def canon_frac(vec):
    for v in vec:
        if v != 0:
            s = abs(v)
            return tuple(x / s for x in vec), s
    return None, Fraction(0)

c3A = {}
for i in range(256):
    c, s = canon_frac(L3["A"][i])
    c3A.setdefault(c, []).append((i, s))
c3B = {}
for i in range(256):
    c, s = canon_frac(L3["B"][i])
    c3B.setdefault(c, []).append((i, s))

shared_c3 = set(c3A.keys()) & set(c3B.keys())
print(f"\nUnder paired L2 symbols H2[0..{n_H2-1}]:")
print(f"  L3 distinct rays: |A|={len(c3A)}, |B|={len(c3B)}, EXACTLY shared={len(shared_c3)}")
onlyA3 = [c for c in c3A if c not in c3B]
onlyB3 = [c for c in c3B if c not in c3A]
print(f"  L3 only_A rays: {len(onlyA3)} (units: {sum(len(c3A[c]) for c in onlyA3)}), only_B rays: {len(onlyB3)} (units: {sum(len(c3B[c]) for c in onlyB3)})")
```

> **Reviewer note on this step (code): allowed.** Pairs groups using weight-derived expressions; no execution or fitting.

**Test harness** (ran the program)

~~~~text
Layer 2 kind-2 groups: |A|=193, |B|=193
Exact L2 kind-2 matches: 81, unmatched_A=112, unmatched_B=112
Unmatched 112 vs 112 is 1-to-1 bijection: True, min_match_cos=0.99958242, max_2nd_cos=0.94798144
ALL 112 unmatched L2 kind-2 pairs match EXACTLY on constant + all 16 x_i!
Number of differing g[1,*] coords per pair: min=2, max=4, mean=3.14
All diffs positive (A > r*B)? True; All diffs negative? False
Signs of (vA, r*vB) on differing coords (va>0, vb>0, va==0, vb==0): Counter({(False, False, False, False): 352})
Sample 10 unmatched L2 pairs (ga, gb, diffs=[(gid1, diff, vA, r*vB)]):
  2 41 [(52, 3.1e-05, -0.000122, -0.000153), (111, 1.5e-05, -0.000237, -0.000252)]
  3 107 [(46, 1.5e-05, -0.000195, -0.00021), (96, 8e-06, -0.000156, -0.000164), (102, 4e-06, -8.4e-05, -8.8e-05)]
  4 135 [(15, 5e-06, -4.6e-05, -5.1e-05), (105, 1e-06, -5.7e-05, -5.8e-05)]
  5 110 [(3, 4e-06, -9.9e-05, -0.000103), (8, 1.9e-05, -0.000153, -0.000172), (16, 4e-06, -0.000164, -0.000168), (114, 1.5e-05, -6.9e-05, -8.4e-05)]
  6 187 [(113, 4e-06, -7.8e-05, -8.2e-05), (153, 4e-06, -5e-05, -5.3e-05), (161, 2e-06, -9.5e-05, -9.7e-05), (171, 4e-06, -7.6e-05, -8e-05)]
  7 2 [(12, 1.9e-05, -0.000156, -0.000175), (68, 1.5e-05, -0.000183, -0.000198), (140, 4e-06, -9.9e-05, -0.000103)]
  11 112 [(12, 8e-06, -0.000145, -0.000153), (53, 8e-06, -0.000153, -0.00016), (114, 4e-06, -0.000198, -0.000202)]
  12 166 [(139, 3.1e-05, -0.000114, -0.000145), (146, 2.3e-05, -7.6e-05, -9.9e-05)]
  13 42 [(8, 1.1e-05, -5.3e-05, -6.5e-05), (34, 1e-05, -9e-05, -9.9e-05), (38, 2e-06, -4.2e-05, -4.4e-05), (166, 8e-06, -6.3e-05, -7.1e-05)]
  14 174 [(68, 1e-06, -3.4e-05, -3.5e-05), (117, 4e-06, -5.6e-05, -6e-05), (132, 2e-06, -1.9e-05, -2.1e-05), (139, 1e-06, -4.1e-05, -4.2e-05)]

Checking L2 kind-0 and kind-1 units:
  A: kind0=[28, 61, 89, 158, 160, 173, 198, 208], kind1=[0, 23, 41, 50, 80, 87, 114, 124, 125, 128, 137, 184, 206, 222, 243]
  B: kind0=[17, 67, 99, 147, 179], kind1=[33, 54, 73, 87, 109, 112, 118, 158, 177, 198, 224, 225, 248, 249]

Under paired L2 symbols H2[0..192]:
  L3 distinct rays: |A|=195, |B|=196, EXACTLY shared=184
  L3 only_A rays: 11 (units: 12), only_B rays: 12 (units: 12)

[passes left 50 of 50; replies left 84 of 90; tool time used 9 s of 3600 s]
~~~~

### Step 7: Gemini 4 Neon

Under the Layer 2 group pairing, 184 of 195 Layer 3 rays match exactly between A and B (all 182 Layer 3 kind-2 groups match, leaving only kind-0/1 units), and on all 352 differing Layer 2 coordinates both `vA` and `r*vB` are negative with `vA > r*vB`. I will inspect the exact structure of the Layer 2 weights, the remaining Layer 3/4 alignment under the pairing, and the properties of those 352 differences.

```python
# WHY: Inspect the full structure of Layer 2, Layer 3, and Layer 4 under the Layer 2 pairing, including signs/magnitudes of all Layer 2 weights and exact Layer 4 output agreement modulo the 352 Layer 2 perturbations.
import math
from fractions import Fraction
import numpy as np

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
u_int = [0] * 17
u_shift = 0
n_vars = 17
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_canon = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                gid1_to_canon[gid] = canon
                col = n_vars
                n_vars += 1
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new

# Build Layer 2
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        kind2[net].append(0 if hi <= 0 else (1 if lo >= 0 else 2))

# Inspect signs of ALL g[1,*] coefficients in Layer 2 kind-2 units!
pos_c, neg_c, zero_c = 0, 0, 0
for i in range(256):
    if kind2["A"][i] == 2:
        for c in range(17, n_vars):
            v = pre2["A"][i][c]
            if v > 0: pos_c += 1
            elif v < 0: neg_c += 1
            else: zero_c += 1
print(f"A Layer 2 kind-2 coeffs on g[1,*]: pos={pos_c}, neg={neg_c}, zero={zero_c}")

# Check signs of constant term and x coeffs on Layer 2 kind-2 units
pos_b2 = sum(1 for i in range(256) if kind2["A"][i] == 2 and pre2["A"][i][0] > 0)
neg_b2 = sum(1 for i in range(256) if kind2["A"][i] == 2 and pre2["A"][i][0] < 0)
print(f"A Layer 2 kind-2 effective bias: pos={pos_b2}, neg={neg_b2}")

# Group Layer 2 kind-2 units and pair A vs B
def group_within(net):
    c2g, g_list, u2g = {}, [], {}
    for i in range(256):
        if kind2[net][i] != 2:
            continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u2g[i] = (gid, gs)
    return c2g, g_list, u2g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")

exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]

A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)
best_b = np.argmax(cos_unm, axis=1)

gb_to_ga_r = {gb: (ga, Fraction(1)) for ga, gb in exact_pairs}
l2_diff_info = []
for k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b[k]]
    vA, vB = gA[ga][0], gB[gb][0]
    r = next(Fraction(vA[c], vB[c]) for c in range(17) if vB[c] != 0)
    gb_to_ga_r[gb] = (ga, r)
    # Check signs of ALL g1 coeffs in vA for this unit
    n_pos_g1 = sum(1 for c in range(17, n_vars) if vA[c] > 0)
    n_neg_g1 = sum(1 for c in range(17, n_vars) if vA[c] < 0)
    diffs = [(c - 17, Fraction(vA[c], 1 << s2) - r * Fraction(vB[c], 1 << s2)) for c in range(17, n_vars) if Fraction(vA[c]) != r * Fraction(vB[c])]
    l2_diff_info.append((ga, gb, n_pos_g1, n_neg_g1, diffs))

print(f"Among the 112 perturbed L2 groups: n_pos_g1 range=({min(x[2] for x in l2_diff_info)}, {max(x[2] for x in l2_diff_info)}), n_neg_g1 range=({min(x[3] for x in l2_diff_info)}, {max(x[3] for x in l2_diff_info)})")

# Also check the 81 EXACTLY matched L2 groups!
exact_pos_neg = [(sum(1 for c in range(17, n_vars) if gA[ga][0][c] > 0), sum(1 for c in range(17, n_vars) if gA[ga][0][c] < 0)) for ga, _ in exact_pairs]
print(f"Among the 81 exact L2 groups: n_pos_g1 range=({min(x[0] for x in exact_pos_neg)}, {max(x[0] for x in exact_pos_neg)}), n_neg_g1 range=({min(x[1] for x in exact_pos_neg)}, {max(x[1] for x in exact_pos_neg)})")

# Now check Layer 3 and Layer 4 EXACTLY under paired L2 symbols H2[0..192]!
n_H2 = len(gA)
n_v3 = n_vars + n_H2
L3 = {"A": [], "B": []}
for net in ["A", "B"]:
    W3, b3 = W[f"{net}_W3"], W[f"{net}_b3"]
    for i in range(256):
        vec = [Fraction(0)] * n_v3
        vec[0] = Fraction(float(b3[i]))
        for j in range(256):
            w = W3[i, j]
            if w == 0.0: continue
            wf = Fraction(float(w))
            k = kind2[net][j]
            if k == 0: continue
            elif k == 1:
                p = pre2[net][j]
                for c in range(n_vars):
                    if p[c]: vec[c] += wf * Fraction(p[c], 1 << s2)
            else:
                if net == "A":
                    ga, gs = u2gA[j]
                    vec[n_vars + ga] += wf * gs
                else:
                    gb, gs = u2gB[j]
                    ga, r = gb_to_ga_r[gb]
                    vec[n_vars + ga] += wf * (Fraction(gs) / r)
        L3[net].append(vec)

# Check Layer 3 bounds (using A's upper bounds for H2) and classify Layer 3
# Compute upper bounds u2[ga] for A's H2[ga] = canon_A / 2^s2
u2_frac = []
for ga in range(n_H2):
    canon = gA[ga][0]
    lo, hi, bsh = build_bounds(canon, s2, n_vars, u_int, u_shift)
    u2_frac.append(Fraction(hi, 1 << bsh))
u1_frac = [Fraction(u_int[c], 1 << u_shift) for c in range(17, n_vars)]

def bounds_L3(vec):
    c0 = vec[0]
    xr = sum(abs(vec[c]) for c in range(1, 17))
    gp = sum(vec[c] * u1_frac[c - 17] for c in range(17, n_vars) if vec[c] > 0) + sum(vec[n_vars + k] * u2_frac[k] for k in range(n_H2) if vec[n_vars + k] > 0)
    gn = sum(vec[c] * u1_frac[c - 17] for c in range(17, n_vars) if vec[c] < 0) + sum(vec[n_vars + k] * u2_frac[k] for k in range(n_H2) if vec[n_vars + k] < 0)
    return c0 - xr + gn, c0 + xr + gp

def canon_frac(vec):
    for v in vec:
        if v != 0:
            s = abs(v)
            return tuple(x / s for x in vec), s
    return None, Fraction(0)

c3_map = {}
k3 = {"A": [], "B": []}
expr3 = {"A": [], "B": []}
for net in ["A", "B"]:
    for i in range(256):
        lo, hi = bounds_L3(L3[net][i])
        if hi <= 0:
            k3[net].append((0, -1, Fraction(0)))
        elif lo >= 0:
            k3[net].append((1, -1, Fraction(0)))
        else:
            c, s = canon_frac(L3[net][i])
            if c not in c3_map:
                c3_map[c] = len(c3_map)
            k3[net].append((2, c3_map[c], s))

# Check if all L3 kind-2 groups match between A and B, and check Layer 4 output!
g3_A = set(gid for k, gid, _ in k3["A"] if k == 2)
g3_B = set(gid for k, gid, _ in k3["B"] if k == 2)
print(f"\nLayer 3 (with paired H2): A kind2 groups={len(g3_A)}, B kind2 groups={len(g3_B)}, shared={len(g3_A & g3_B)}, onlyA={len(g3_A - g3_B)}, onlyB={len(g3_B - g3_A)}")

n_H3 = len(c3_map)
n_v4 = n_v3 + n_H3
y_expr = {}
for net in ["A", "B"]:
    W4, b4 = W[f"{net}_W4"], W[f"{net}_b4"]
    vec = [Fraction(0)] * n_v4
    vec[0] = Fraction(float(b4[0]))
    for j in range(256):
        w = W4[0, j]
        if w == 0.0: continue
        wf = Fraction(float(w))
        k, gid, s = k3[net][j]
        if k == 0: continue
        elif k == 1:
            p = L3[net][j]
            for c in range(n_v3):
                if p[c]: vec[c] += wf * p[c]
        else:
            vec[n_v3 + gid] += wf * s
    y_expr[net] = vec

diffs_y = [(c, y_expr["A"][c] - y_expr["B"][c]) for c in range(n_v4) if y_expr["A"][c] != y_expr["B"][c]]
print(f"Layer 4 output diff (y_A - y_B) under paired H2: {len(diffs_y)} nonzero terms!")
for c, d in diffs_y[:20]:
    print(f"  col {c}: {float(d):.8g} ({d})")
```

> **Reviewer note on this step (code): allowed.** Symbolic comparison of output expressions under a pairing built from weights.

**Test harness** (ran the program)

~~~~text
A Layer 2 kind-2 coeffs on g[1,*]: pos=6448, neg=33914, zero=1578
A Layer 2 kind-2 effective bias: pos=185, neg=48
Among the 112 perturbed L2 groups: n_pos_g1 range=(0, 0), n_neg_g1 range=(180, 180)
Among the 81 exact L2 groups: n_pos_g1 range=(0, 96), n_neg_g1 range=(67, 180)

Layer 3 (with paired H2): A kind2 groups=182, B kind2 groups=182, shared=182, onlyA=0, onlyB=0
Layer 4 output diff (y_A - y_B) under paired H2: 0 nonzero terms!

[passes left 50 of 50; replies left 83 of 90; tool time used 13 s of 3600 s]
~~~~

### Step 8: Gemini 4 Neon

All 112 perturbed Layer 2 groups have strictly negative coefficients on all 180 `g[1, k]` variables (`n_pos_g1 = 0, n_neg_g1 = 180`), and Layer 3 and Layer 4 match 100% identically once those 112 Layer 2 groups are paired. Because every `g[1, k](x)` is convex and has a negative coefficient, each of those 112 Layer 2 pre-activations is a concave piecewise-linear function of `x`, so its exact global maximum over `[-1, 1]^16` is an exact LP. I will solve that LP for all 112 perturbed Layer 2 groups (and check the downstream Layer 4 sensitivity) to find which ones can actually become positive on the domain.

```python
# WHY: Solve exact linear programs over the box [-1, 1]^16 to compute the global maximum of each concave perturbed Layer 2 pre-activation (exact bounding analysis via LP, Rule 2).
import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

t0 = time.time()

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
u_int = [0] * 17
u_shift = 0
n_vars = 17
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_canon = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                gid1_to_canon[gid] = canon
                col = n_vars
                n_vars += 1
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new
n_g1 = len(canon1_to_gid)

# Build Layer 2
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        kind2[net].append(0 if hi <= 0 else (1 if lo >= 0 else 2))

def group_within(net):
    c2g, g_list, u2g = {}, [], {}
    for i in range(256):
        if kind2[net][i] != 2: continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u2g[i] = (gid, gs)
    return c2g, g_list, u2g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")

exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]

A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)
best_b = np.argmax(cos_unm, axis=1)

# Build LP constraints common to all Layer 2 concave units:
# Variables: [x_0..x_15, t_0..t_{n_g1-1}] (16 + 180 = 196 vars)
# Bounds: x_j in [-1, 1], t_k in [0, None)
# Constraints: a_k^T x - t_k <= -d_k   (since e_k(x) = d_k + a_k^T x <= t_k)
A_ub = np.zeros((n_g1, 16 + n_g1), dtype=np.float64)
b_ub = np.zeros(n_g1, dtype=np.float64)
scale1 = float(1 << s1)
for k in range(n_g1):
    canon = gid1_to_canon[k]
    b_ub[k] = -float(canon[0]) / scale1
    for j in range(16):
        A_ub[k, j] = float(canon[1 + j]) / scale1
    A_ub[k, 16 + k] = -1.0

bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1

scale2 = float(1 << s2)

# Solve LP for all 112 perturbed L2 groups (both A's pre-act and B's scaled pre-act)!
pos_A = []
pos_B = []
max_A_vals = []
max_B_vals = []

# Also check if any of the 81 exact groups are concave (n_pos_g1 == 0)
for idx_k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b[idx_k]]
    # Use the first unit's raw pre2 (with its real scale) so magnitudes are actual pre-activation values
    uA = gA[ga][1][0][0]
    vecA = pre2["A"][uA]
    # maximize vecA[0]/scale2 + sum_{j=0..15} (vecA[1+j]/scale2)*x_j + sum_{k=0..179} (vecA[17+k]/scale2)*t_k
    # linprog minimizes c^T var
    cA = np.zeros(16 + n_g1, dtype=np.float64)
    for j in range(16):
        cA[j] = -float(vecA[1 + j]) / scale2
    for k in range(n_g1):
        cA[16 + k] = -float(vecA[17 + k]) / scale2  # note vecA[17+k] < 0, so cA[16+k] > 0!
    resA = linprog(cA, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert resA.success
    valA = float(vecA[0]) / scale2 - resA.fun
    max_A_vals.append((valA, ga, gb, uA, resA.x[:16]))
    if valA > 1e-9:
        pos_A.append((valA, ga, gb, uA, resA.x[:16], resA.x[16:]))

    # Also solve for B's unit!
    uB = gB[gb][1][0][0]
    vecB = pre2["B"][uB]
    cB = np.zeros(16 + n_g1, dtype=np.float64)
    for j in range(16):
        cB[j] = -float(vecB[1 + j]) / scale2
    for k in range(n_g1):
        cB[16 + k] = -float(vecB[17 + k]) / scale2
    resB = linprog(cB, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    assert resB.success
    valB = float(vecB[0]) / scale2 - resB.fun
    max_B_vals.append((valB, ga, gb, uB))
    if valB > 1e-9:
        pos_B.append((valB, ga, gb, uB))

max_A_vals.sort(key=lambda x: -x[0])
max_B_vals.sort(key=lambda x: -x[0])
print(f"Solved 224 exact LPs in {time.time() - t0:.2f}s")
print(f"Perturbed L2 groups with max z_A > 1e-9: {len(pos_A)} / 112")
print(f"Perturbed L2 groups with max z_B > 1e-9: {len(pos_B)} / 112")
print("\nTop 15 max z_A values among the 112 perturbed L2 groups:")
for valA, ga, gb, uA, xstar in max_A_vals[:15]:
    # find corresponding B max
    valB = next(vb for vb, ga2, gb2, _ in max_B_vals if ga2 == ga)
    print(f"  ga={ga:3d} (uA={uA:3d}), gb={gb:3d}: max_zA={valA:+.8f}, max_zB={valB:+.8f}")

print("\nBottom 5 max z_A values:")
for valA, ga, gb, uA, xstar in max_A_vals[-5:]:
    print(f"  ga={ga:3d}: max_zA={valA:+.8f}")

# Save any positive witness(es) to /work/candidates.npy for EXECUTE!
if pos_A:
    cands = np.array([x[4] for x in sorted(pos_A, key=lambda x: -x[0])[:8]], dtype=np.float64)
    np.save("/work/candidates.npy", cands)
    print(f"\nSaved top {len(cands)} LP witness x* to /work/candidates.npy")
    for idx, (valA, ga, gb, uA, xstar, tstar) in enumerate(sorted(pos_A, key=lambda x: -x[0])[:8]):
        # Check LP values of the differing g[1, k] at the LP optimum (from tstar, NOT running network!)
        vA, vB = gA[ga][0], gB[gb][0]
        r = next(Fraction(vA[c], vB[c]) for c in range(17) if vB[c] != 0)
        diffs = [(c - 17, float(Fraction(vA[c], 1 << s2) - r * Fraction(vB[c], 1 << s2))) for c in range(17, n_vars) if Fraction(vA[c]) != r * Fraction(vB[c])]
        t_on_diffs = [(k, d, float(tstar[k])) for k, d in diffs]
        print(f"  cand {idx}: ga={ga}, max_zA={valA:.6f}, LP tstar on diff g1s={t_on_diffs}")
        print(f"    x*={np.round(xstar, 6).tolist()}")
```

> **Reviewer note on this step (code): allowed.** LP maximizes a concave pre-activation over the whole box and returns the optimum and witness.

**Test harness** (ran the program)

~~~~text
Solved 224 exact LPs in 3.54s
Perturbed L2 groups with max z_A > 1e-9: 112 / 112
Perturbed L2 groups with max z_B > 1e-9: 112 / 112

Top 15 max z_A values among the 112 perturbed L2 groups:
  ga= 28 (uA= 31), gb= 36: max_zA=+55.83430287, max_zB=+3.48964393
  ga= 23 (uA= 25), gb=188: max_zA=+54.45883945, max_zB=+54.45883945
  ga=176 (uA=230), gb=120: max_zA=+51.55413498, max_zB=+25.77706749
  ga=153 (uA=194), gb= 16: max_zA=+50.88466460, max_zB=+25.44233230
  ga=102 (uA=119), gb= 82: max_zA=+47.35637061, max_zB=+5.91954633
  ga= 63 (uA= 70), gb= 65: max_zA=+46.01501652, max_zB=+1.43796927
  ga=135 (uA=162), gb=137: max_zA=+45.39988601, max_zB=+11.34997150
  ga=162 (uA=210), gb=126: max_zA=+44.74545351, max_zB=+5.59318169
  ga=131 (uA=154), gb=118: max_zA=+44.62420288, max_zB=+5.57802536
  ga=117 (uA=140), gb=156: max_zA=+43.48130065, max_zB=+5.43516258
  ga=155 (uA=196), gb=  8: max_zA=+43.30996765, max_zB=+0.67671824
  ga=138 (uA=166), gb= 93: max_zA=+41.63860130, max_zB=+0.65060315
  ga=116 (uA=139), gb=140: max_zA=+40.40381431, max_zB=+0.63130960
  ga=163 (uA=211), gb= 56: max_zA=+39.79667537, max_zB=+39.79667537
  ga=140 (uA=169), gb= 46: max_zA=+37.32225430, max_zB=+0.58316022

Bottom 5 max z_A values:
  ga= 11: max_zA=+0.72337732
  ga=184: max_zA=+0.71966300
  ga= 95: max_zA=+0.63786611
  ga=  7: max_zA=+0.63329854
  ga= 21: max_zA=+0.61065712

Saved top 8 LP witness x* to /work/candidates.npy
  cand 0: ga=28, max_zA=55.834303, LP tstar on diff g1s=[(53, 1.9073486328125e-06, 0.0), (113, 3.814697265625e-06, 0.0), (117, 1.9073486328125e-06, 0.0)]
    x*=[-0.090028, -0.297129, 0.215534, -0.047786, -0.072233, 0.344872, -0.501152, 0.202685, -0.051833, 0.125448, -0.32888, -0.083295, -0.180413, 0.073228, -0.168671, -0.344307]
  cand 1: ga=23, max_zA=54.458839, LP tstar on diff g1s=[(56, 9.5367431640625e-07, 0.0), (124, 8.58306884765625e-06, 0.0)]
    x*=[-0.189475, -0.333901, 0.341951, 0.163422, -0.004054, 0.280519, -0.371449, 0.392634, -0.125656, 0.09932, -0.292791, -0.000693, -0.186308, 0.145161, -0.236967, -0.315337]
  cand 2: ga=176, max_zA=51.554135, LP tstar on diff g1s=[(59, 4.57763671875e-05, 0.0), (124, 3.0517578125e-05, 0.0), (151, 1.52587890625e-05, 0.0), (161, 4.57763671875e-05, 0.0)]
    x*=[-0.065567, -0.072302, 0.281414, 0.100901, 0.134636, 0.167079, -0.236213, 0.29889, -0.04592, 0.216994, -0.19566, 0.064229, -0.241947, 0.35632, 0.13279, -0.016611]
  cand 3: ga=153, max_zA=50.884665, LP tstar on diff g1s=[(23, 7.62939453125e-06, 0.0), (29, 7.62939453125e-06, 0.0), (102, 1.52587890625e-05, 0.0), (175, 9.5367431640625e-06, 0.0)]
    x*=[-0.011628, -0.165325, 0.376505, -0.023306, 0.119569, 0.508681, -0.162153, 0.257495, -0.127613, 0.15361, -0.157534, 0.102195, -0.200746, 0.078939, -0.183212, -0.106517]
  cand 4: ga=102, max_zA=47.356371, LP tstar on diff g1s=[(15, 2.86102294921875e-06, 0.0), (23, 9.5367431640625e-07, 0.0), (153, 8.58306884765625e-06, 0.0)]
    x*=[-0.090547, -0.052597, 0.330257, -0.038476, -0.000457, 0.224169, -0.308762
... [1176 more characters in messages.jsonl]
~~~~

### Step 9: Gemini 4 Neon

Interestingly, at the LP maxima of the top 8 perturbed Layer 2 units, `max z_A` and `r * max z_B` are identical and all differing `g[1, k]` variables are 0. For a Layer 2 perturbation `delta_k * g[1, k]` to actually cause `relu(z_A,ga(x)) != r * relu(z_B,gb(x))`, there must exist `x in [-1, 1]^16` where both `z_A,ga(x) > 0` and `e_k(x) > 0`. Because `z_A,ga` is concave and `e_k` is affine, maximizing `min(z_A,ga(x), e_k(x))` is an exact LP. I will solve this LP for all 352 perturbed `(ga, k)` pairs!

```python
# WHY: For all 352 perturbed (Layer-2 group ga, Layer-1 group k) pairs, solve the exact LP maximizing min(z_A,ga(x), e_k(x)) over [-1, 1]^16 to determine which perturbations can actually be active (both z_A > 0 and g[1,k] > 0) and obtain exact witnesses.
import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

t0 = time.time()

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
u_int = [0] * 17
u_shift = 0
n_vars = 17
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_canon = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                gid1_to_canon[gid] = canon
                col = n_vars
                n_vars += 1
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new
n_g1 = len(canon1_to_gid)

# Build Layer 2
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        kind2[net].append(0 if hi <= 0 else (1 if lo >= 0 else 2))

def group_within(net):
    c2g, g_list, u2g = {}, [], {}
    for i in range(256):
        if kind2[net][i] != 2: continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u2g[i] = (gid, gs)
    return c2g, g_list, u2g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")

exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]

A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)
best_b = np.argmax(cos_unm, axis=1)

# Base constraints for [x_0..x_15, t_0..t_179, m] (197 vars)
scale1 = float(1 << s1)
scale2 = float(1 << s2)

# Precompute base A_ub (180 + 2 rows, 197 cols)
A_base = np.zeros((n_g1 + 2, 16 + n_g1 + 1), dtype=np.float64)
b_base = np.zeros(n_g1 + 2, dtype=np.float64)
e1_a = np.zeros((n_g1, 16), dtype=np.float64)
e1_d = np.zeros(n_g1, dtype=np.float64)
for k in range(n_g1):
    canon = gid1_to_canon[k]
    e1_d[k] = float(canon[0]) / scale1
    for j in range(16):
        e1_a[k, j] = float(canon[1 + j]) / scale1
    A_base[k, :16] = e1_a[k]
    A_base[k, 16 + k] = -1.0
    b_base[k] = -e1_d[k]

bounds = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1 + [(None, None)]
c_obj = np.zeros(16 + n_g1 + 1, dtype=np.float64)
c_obj[-1] = -1.0  # maximize m

results = []
for idx_k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b[idx_k]]
    vA, vB = gA[ga][0], gB[gb][0]
    r = next(Fraction(vA[c], vB[c]) for c in range(17) if vB[c] != 0)
    diffs = [(c - 17, float(Fraction(vA[c], 1 << s2) - r * Fraction(vB[c], 1 << s2))) for c in range(17, n_vars) if Fraction(vA[c]) != r * Fraction(vB[c])]

    # Use raw first unit in A for nice scaling
    uA, gsA = gA[ga][1][0]
    vecA = pre2["A"][uA]
    # Constraint row n_g1: m - z_A(x, t) <= 0  <=>  -w_A^T x + sum (-c_A_k) t_k + m <= b_A
    A_base[n_g1, :] = 0.0
    for j in range(16):
        A_base[n_g1, j] = -float(vecA[1 + j]) / scale2
    for k in range(n_g1):
        A_base[n_g1, 16 + k] = -float(vecA[17 + k]) / scale2  # positive since vecA[17+k] < 0
    A_base[n_g1, -1] = 1.0
    b_base[n_g1] = float(vecA[0]) / scale2

    for k_diff, delta in diffs:
        # Constraint row n_g1 + 1: m - e_{k_diff}(x) <= 0  <=>  -e1_a[k_diff]^T x + m <= e1_d[k_diff]
        A_base[n_g1 + 1, :] = 0.0
        A_base[n_g1 + 1, :16] = -e1_a[k_diff]
        A_base[n_g1 + 1, -1] = 1.0
        b_base[n_g1 + 1] = e1_d[k_diff]

        res = linprog(c_obj, A_ub=A_base, b_ub=b_base, bounds=bounds, method="highs")
        assert res.success
        m_val = -res.fun
        # Also compute max of delta * e_k(x) subject to z_A(x) >= 0? Wait: first just record m_val!
        results.append((m_val, ga, gb, uA, k_diff, delta * gsA, res.x[:16], res.x[16:16+n_g1]))

results.sort(key=lambda x: -x[0])
n_pos = sum(1 for x in results if x[0] > 1e-9)
n_neg = sum(1 for x in results if x[0] < -1e-9)
n_zero = len(results) - n_pos - n_neg
print(f"Solved {len(results)} exact LPs in {time.time() - t0:.2f}s")
print(f"Summary of max min(z_A, e_k): positive (>1e-9) = {n_pos}, ~zero = {n_zero}, negative (<-1e-9) = {n_neg}")
print("\nTop 20 pairs by max min(z_A, e_k):")
for m_val, ga, gb, uA, k_diff, d_raw, xstar, tstar in results[:20]:
    print(f"  ga={ga:3d} (uA={uA:3d}), gb={gb:3d}, g1={k_diff:3d}, d_raw={d_raw:.4f}: max_min={m_val:+.8f}, t[k]={tstar[k_diff]:.6f}")

if n_pos > 0:
    # For the top positive pairs, also solve LP maximizing (delta * e_k(x)) subject to z_A(x) >= 0, or maximizing (z_A(x) - r*z_B(x))?
    # Wait: even simpler! Save the top 8 distinct x* witnesses to /work/active_witnesses.npy!
    top_x = np.array([x[6] for x in results[:8]], dtype=np.float64)
    np.save("/work/active_witnesses.npy", top_x)
    print(f"\nSaved top {len(top_x)} active witnesses to /work/active_witnesses.npy")
    print("Top witness x*:", np.round(results[0][6], 6).tolist())
```

> **Reviewer note on this step (code): allowed.** LP over the box for max min(z_A, e_k); witnesses come from the LP, not from evaluating the network.

**Test harness** (ran the program)

~~~~text
Solved 352 exact LPs in 5.33s
Summary of max min(z_A, e_k): positive (>1e-9) = 352, ~zero = 0, negative (<-1e-9) = 0

Top 20 pairs by max min(z_A, e_k):
  ga= 34 (uA= 37), gb= 71, g1= 59, d_raw=0.1250: max_min=+0.30254524, t[k]=0.302545
  ga= 67 (uA= 74), gb=175, g1= 34, d_raw=0.3125: max_min=+0.29956988, t[k]=0.299570
  ga= 34 (uA= 37), gb= 71, g1=178, d_raw=0.2500: max_min=+0.29486687, t[k]=0.294867
  ga=177 (uA=232), gb= 73, g1=167, d_raw=0.2500: max_min=+0.29447606, t[k]=0.294476
  ga=175 (uA=229), gb=161, g1=  7, d_raw=2.0000: max_min=+0.28093050, t[k]=0.280931
  ga=153 (uA=194), gb= 16, g1=102, d_raw=8.0000: max_min=+0.27574452, t[k]=0.275745
  ga=150 (uA=188), gb=184, g1=  9, d_raw=0.2500: max_min=+0.27401130, t[k]=0.274011
  ga=184 (uA=242), gb=  9, g1= 81, d_raw=0.0312: max_min=+0.27322748, t[k]=0.273227
  ga=162 (uA=210), gb=126, g1= 12, d_raw=2.0000: max_min=+0.27280983, t[k]=0.272810
  ga= 67 (uA= 74), gb=175, g1= 21, d_raw=0.4375: max_min=+0.27075558, t[k]=0.270756
  ga=150 (uA=188), gb=184, g1=  0, d_raw=0.5000: max_min=+0.27010689, t[k]=0.270107
  ga= 51 (uA= 56), gb= 59, g1=125, d_raw=0.1250: max_min=+0.26800531, t[k]=0.268005
  ga= 96 (uA=110), gb=180, g1= 79, d_raw=0.2500: max_min=+0.26760481, t[k]=0.267605
  ga= 78 (uA= 88), gb= 95, g1=130, d_raw=0.2500: max_min=+0.26507918, t[k]=0.265079
  ga= 89 (uA=102), gb= 61, g1= 59, d_raw=0.2500: max_min=+0.26450236, t[k]=0.264502
  ga= 91 (uA=104), gb=104, g1=125, d_raw=0.2500: max_min=+0.26388739, t[k]=0.263887
  ga=154 (uA=195), gb=168, g1=111, d_raw=0.5000: max_min=+0.26320325, t[k]=0.263203
  ga=145 (uA=181), gb= 79, g1= 63, d_raw=0.2500: max_min=+0.26080663, t[k]=0.260807
  ga=141 (uA=175), gb= 18, g1=  9, d_raw=0.5000: max_min=+0.25760850, t[k]=0.257608
  ga=132 (uA=156), gb= 26, g1= 24, d_raw=1.0000: max_min=+0.25653241, t[k]=0.256532

Saved top 8 active witnesses to /work/active_witnesses.npy
Top witness x*: [0.442344, -0.181091, 0.007451, 0.396955, 0.039581, 0.437252, -0.160538, -0.313062, 0.377668, 0.118664, 0.05055, 0.674918, -0.299605, -0.184719, -0.187418, -0.193002]

[passes left 50 of 50; replies left 81 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 10: Gemini 4 Neon

All 352 perturbed `(Layer-2 group, Layer-1 group)` pairs have strictly positive `max min(z_A, e_k)` (up to `+0.3025`), proving that `A` and `B` genuinely differ in Layer 2 on those witnesses. I will run `EXECUTE` on the top 8 LP witnesses saved in `/work/active_witnesses.npy` on both `net_a` and `net_b` to check `|y_A(x*) - y_B(x*)|`.

```execute
{"networks": ["net_a", "net_b"],
 "inputs": "/work/active_witnesses.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 1: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[114.122135116153], [162.82344006358198], [122.47522883080092], [190.03857935526503], [145.6716032500035], [125.92826197183422], [47.75644739643758], [293.85262692612014]], "net_b__outputs": [[114.05156485145835], [162.76224689801984], [121.97638394131354], [189.97603982083638], [145.65519922176918], [125.99787130727236], [47.42696177553535], [294.1798391936345]]}
Also saved in /work/pass_1.npz.
[passes left 49 of 50; replies left 80 of 90; tool time used 24 s of 3600 s]
~~~~

### Step 11: Gemini 4 Neon

Pass 1 confirms Case D: all 8 LP witnesses produce genuine differences `y_A(x) != y_B(x)` (up to `|y_A - y_B| = 0.4988` on sample 3). To find a witness with `|y_A(x) - y_B(x)| > 1`, I will analyze the exact downstream weights from Layer 2 through Layers 3 and 4, compute the exact LP maximum of `relu(z_A,ga) - r * relu(z_B,gb)` for every perturbed Layer 2 group `ga`, and inspect the structure of Layer 3 and Layer 4 so we can formulate a global LP/MILP maximizing the total output discrepancy.

```python
# WHY: Analyze downstream Layer 3/4 sensitivity of all 112 perturbed Layer 2 groups, solve exact LPs for the maximum activation difference per perturbed Layer 2 group, and check Layer 3/4 structure (pure weight analysis + global LP over [-1, 1]^16).
import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog

t0 = time.time()

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
u_int = [0] * 17
u_shift = 0
n_vars = 17
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_canon = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                gid1_to_canon[gid] = canon
                col = n_vars
                n_vars += 1
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new
n_g1 = len(canon1_to_gid)

# Build Layer 2
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        kind2[net].append(0 if hi <= 0 else (1 if lo >= 0 else 2))

def group_within(net):
    c2g, g_list, u2g = {}, [], {}
    for i in range(256):
        if kind2[net][i] != 2: continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u2g[i] = (gid, gs)
    return c2g, g_list, u2g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")

exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]

A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)
best_b = np.argmax(cos_unm, axis=1)

# Compute Layer 3 expressions in terms of A's H2[ga] = relu(canon_A[ga] / 2^s2)
# Actually let's normalize each H2[ga] by its first A unit uA's scale:
#   H2_unit[ga] = relu(pre2["A"][uA] / 2^s2) = gsA * H2[ga]
# So we know the exact physical units!
n_H2 = len(gA)
uA_rep = [gA[ga][1][0][0] for ga in range(n_H2)]
gsA_rep = [gA[ga][1][0][1] for ga in range(n_H2)]

# Build Layer 3 pre-acts for A (using H2_unit[ga])
n_v3 = n_vars + n_H2
W3_A = W["A_W3"]
b3_A = W["A_b3"]
W4_A = W["A_W4"]

# Direct float64 matrix for L3_A in terms of [1, x, g1, H2_unit]
L3_A = np.zeros((256, n_v3), dtype=np.float64)
scale2 = float(1 << s2)
for i in range(256):
    L3_A[i, 0] = b3_A[i]
    for j in range(256):
        w = W3_A[i, j]
        if w == 0.0: continue
        k = kind2["A"][j]
        if k == 0: continue
        elif k == 1:
            p = pre2["A"][j]
            for c in range(n_vars):
                if p[c]: L3_A[i, c] += w * (float(p[c]) / scale2)
        else:
            ga, gs = u2gA[j]
            L3_A[i, n_vars + ga] += w * (float(gs) / float(gsA_rep[ga]))

# Compute interval bounds for L3_A to classify L3 units
u1_f = np.array([float(u_int[c]) / float(1 << u_shift) for c in range(17, n_vars)])
u2_f = np.zeros(n_H2)
for ga in range(n_H2):
    vec = pre2["A"][uA_rep[ga]]
    lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
    u2_f[ga] = float(hi) / float(1 << bsh)

u_all = np.concatenate([u1_f, u2_f])
k3_A = []
for i in range(256):
    c0 = L3_A[i, 0]
    xr = np.sum(np.abs(L3_A[i, 1:17]))
    gp = np.sum(np.maximum(0.0, L3_A[i, 17:]) * u_all)
    gn = np.sum(np.minimum(0.0, L3_A[i, 17:]) * u_all)
    lo, hi = c0 - xr + gn, c0 + xr + gp
    k3_A.append(0 if hi <= 0 else (1 if lo >= 0 else 2))

print(f"L3_A kinds: 0={k3_A.count(0)}, 1={k3_A.count(1)}, 2={k3_A.count(2)}")

# Compute direct (via L3 kind-1) and indirect (via L3 kind-2) sensitivity of y to each H2_unit[ga]!
w4 = W4_A[0]
k3_1_idx = [i for i in range(256) if k3_A[i] == 1]
k3_2_idx = [i for i in range(256) if k3_A[i] == 2]

direct_sens = w4[k3_1_idx] @ L3_A[k3_1_idx, n_vars:]  # shape (n_H2,)
# Also sum of w4 * L3_A if ALL kind-2 L3 units were active, and sum of |w4 * L3_A|!
full_sens = w4[k3_1_idx + k3_2_idx] @ L3_A[k3_1_idx + k3_2_idx, n_vars:]
abs_sens_k2 = np.abs(w4[k3_2_idx]) @ np.abs(L3_A[k3_2_idx, n_vars:])
pos_sens_k2 = np.sum(np.maximum(0.0, w4[k3_2_idx, None] * L3_A[k3_2_idx, n_vars:]), axis=0)
neg_sens_k2 = np.sum(np.minimum(0.0, w4[k3_2_idx, None] * L3_A[k3_2_idx, n_vars:]), axis=0)

print(f"Direct sens (L3 kind-1) on 112 perturbed ga: min={direct_sens[unmatched_A].min():.4f}, max={direct_sens[unmatched_A].max():.4f}, max|.|={np.max(np.abs(direct_sens[unmatched_A])):.4f}")
print(f"Abs sens (L3 kind-2)    on 112 perturbed ga: min={abs_sens_k2[unmatched_A].min():.4f}, max={abs_sens_k2[unmatched_A].max():.4f}")

# Check signs of W3_A on perturbed H2 vs exact H2!
W3_on_pert = L3_A[k3_2_idx][:, [n_vars + ga for ga in unmatched_A]]
W3_on_exact = L3_A[k3_2_idx][:, [n_vars + ga for ga, _ in exact_pairs]]
print(f"L3 kind-2 weights on perturbed H2: pos={np.sum(W3_on_pert > 0)}, neg={np.sum(W3_on_pert < 0)}, zero={np.sum(W3_on_pert == 0)}")
print(f"L3 kind-2 weights on exact H2:     pos={np.sum(W3_on_exact > 0)}, neg={np.sum(W3_on_exact < 0)}, zero={np.sum(W3_on_exact == 0)}")

# Check how many L3 kind-2 units have ALL negative weights on H2 (or special sign structure)!
n_l3_all_neg_pert = np.sum(np.all(W3_on_pert <= 0, axis=1))
n_l3_all_pos_pert = np.sum(np.all(W3_on_pert >= 0, axis=1))
print(f"L3 kind-2 units with all <=0 on perturbed H2: {n_l3_all_neg_pert}, all >=0: {n_l3_all_pos_pert} (out of {len(k3_2_idx)})")

# Now for each of the 112 perturbed L2 groups ga, compute exact LP max of Delta_ga = relu(z_A,ga) - r*relu(z_B,gb)!
# Remember: Delta_ga(x) = min(relu(z_A,ga(x)), sum_{k in D_ga} delta_k * max(0, e_k(x))).
# Exact max over [-1,1]^16 = max over nonempty subsets S of D_ga of:
#   max m  s.t. m <= z_A,ga(x, t), m <= sum_{k in S} delta_k * e_k(x), e_k(x) >= 0 for k in S, t_j >= max(0, e_j(x))
scale1 = float(1 << s1)
e1_a = np.zeros((n_g1, 16), dtype=np.float64)
e1_d = np.zeros(n_g1, dtype=np.float64)
for k in range(n_g1):
    canon = gid1_to_canon[k]
    e1_d[k] = float(canon[0]) / scale1
    for j in range(16):
        e1_a[k, j] = float(canon[1 + j]) / scale1

bounds_lp = [(-1.0, 1.0)] * 16 + [(0.0, None)] * n_g1 + [(None, None)]
c_lp = np.zeros(16 + n_g1 + 1)
c_lp[-1] = -1.0

# Base rows for t_k >= e_k(x)
A_t = np.zeros((n_g1, 16 + n_g1 + 1))
b_t = -e1_d.copy()
A_t[:, :16] = e1_a
for k in range(n_g1):
    A_t[k, 16 + k] = -1.0

ga_max_deltas = []
for idx_k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b[idx_k]]
    vA, vB = gA[ga][0], gB[gb][0]
    r = next(Fraction(vA[c], vB[c]) for c in range(17) if vB[c] != 0)
    gsA = gsA_rep[ga]
    diffs = [(c - 17, float(Fraction(vA[c], 1 << s2) - r * Fraction(vB[c], 1 << s2)) * gsA)
             for c in range(17, n_vars) if Fraction(vA[c]) != r * Fraction(vB[c])]

    vecA = pre2["A"][uA_rep[ga]]
    row_zA = np.zeros(16 + n_g1 + 1)
    for j in range(16):
        row_zA[j] = -float(vecA[1 + j]) / scale2
    for k in range(n_g1):
        row_zA[16 + k] = -float(vecA[17 + k]) / scale2
    row_zA[-1] = 1.0
    rhs_zA = float(vecA[0]) / scale2

    best_m = -1e9
    best_x = None
    best_S = None
    nd = len(diffs)
    for mask in range(1, 1 << nd):
        S = [diffs[b] for b in range(nd) if (mask >> b) & 1]
        # Rows: A_t, row_zA, m - sum_{k in S} d_k e_k(x) <= 0, and -e_k(x) <= 0 for k in S
        extra_A = np.zeros((2 + len(S), 16 + n_g1 + 1))
        extra_b = np.zeros(2 + len(S))
        extra_A[0] = row_zA
        extra_b[0] = rhs_zA
        # m - sum d_k (a_k^T x + d_k0) <= 0  <=>  (-sum d_k a_k)^T x + m <= sum d_k d_k0
        for k_id, dk in S:
            extra_A[1, :16] -= dk * e1_a[k_id]
            extra_b[1] += dk * e1_d[k_id]
        extra_A[1, -1] = 1.0
        for r_i, (k_id, dk) in enumerate(S):
            extra_A[2 + r_i, :16] = -e1_a[k_id]
            extra_b[2 + r_i] = e1_d[k_id]
        res = linprog(c_lp, A_ub=np.vstack([A_t, extra_A]), b_ub=np.concatenate([b_t, extra_b]), bounds=bounds_lp, method="highs")
        if res.success and -res.fun > best_m:
            best_m = -res.fun
            best_x = res.x[:16].copy()
            best_S = S
    ga_max_deltas.append((best_m, abs(direct_sens[ga]) * best_m, (abs(direct_sens[ga]) + abs_sens_k2[ga]) * best_m, ga, direct_sens[ga], abs_sens_k2[ga], best_x, best_S))

print(f"\nComputed exact max Delta_ga for all 112 perturbed L2 groups in {time.time()-t0:.2f}s")
ga_max_deltas.sort(key=lambda x: -x[2])
print("\nTop 20 perturbed L2 groups by max_Delta_ga * (|direct_sens| + abs_sens_k2):")
for m, d_imp, tot_imp, ga, d_s, k2_s, xstar, S in ga_max_deltas[:20]:
    print(f"  ga={ga:3d}: max_Delta={m:8.4f}, direct_sens={d_s:+8.3f}, k2_abs_sens={k2_s:8.3f}, dir_imp={d_imp:7.3f}, tot_bound={tot_imp:9.3f}, |S|={len(S)}")

ga_max_deltas_dir = sorted(ga_max_deltas, key=lambda x: -x[1])
print("\nTop 10 perturbed L2 groups by direct (L3 kind-1) impact |direct_sens| * max_Delta:")
for m, d_imp, tot_imp, ga, d_s, k2_s, xstar, S in ga_max_deltas_dir[:10]:
    print(f"  ga={ga:3d}: max_Delta={m:8.4f}, direct_sens={d_s:+8.3f}, dir_imp={d_imp:7.3f}, tot_bound={tot_imp:9.3f}")

# Save top 8 witnesses by tot_bound!
top8_x = np.array([x[6] for x in ga_max_deltas[:8]], dtype=np.float64)
np.save("/work/top8_tot_witnesses.npy", top8_x)
print("\nSaved /work/top8_tot_witnesses.npy")
```

> **Reviewer note on this step (code): allowed.** Weight-derived sensitivities plus LPs over the box.

**Test harness** (ran the program)

~~~~text
L3_A kinds: 0=5, 1=16, 2=235
Direct sens (L3 kind-1) on 112 perturbed ga: min=-11.7500, max=2.9375, max|.|=11.7500
Abs sens (L3 kind-2)    on 112 perturbed ga: min=9.5016, max=678.9219
L3 kind-2 weights on perturbed H2: pos=11634, neg=11741, zero=2945
L3 kind-2 weights on exact H2:     pos=8466, neg=8384, zero=2185
L3 kind-2 units with all <=0 on perturbed H2: 0, all >=0: 0 (out of 235)

Computed exact max Delta_ga for all 112 perturbed L2 groups in 13.93s

Top 20 perturbed L2 groups by max_Delta_ga * (|direct_sens| + abs_sens_k2):
  ga= 24: max_Delta=  0.1560, direct_sens=  -2.203, k2_abs_sens= 155.033, dir_imp=  0.344, tot_bound=   24.533, |S|=1
  ga= 48: max_Delta=  0.5603, direct_sens=  +0.000, k2_abs_sens=  42.964, dir_imp=  0.000, tot_bound=   24.071, |S|=3
  ga=164: max_Delta=  0.2703, direct_sens=  +0.000, k2_abs_sens=  83.900, dir_imp=  0.000, tot_bound=   22.677, |S|=1
  ga= 63: max_Delta=  2.0480, direct_sens=  +0.184, k2_abs_sens=  10.802, dir_imp=  0.376, tot_bound=   22.498, |S|=2
  ga=180: max_Delta=  0.0697, direct_sens=  +0.000, k2_abs_sens= 320.547, dir_imp=  0.000, tot_bound=   22.354, |S|=1
  ga=190: max_Delta=  0.5810, direct_sens=  +0.000, k2_abs_sens=  37.691, dir_imp=  0.000, tot_bound=   21.897, |S|=1
  ga=153: max_Delta=  2.2750, direct_sens=  -0.092, k2_abs_sens=   9.502, dir_imp=  0.209, tot_bound=   21.825, |S|=3
  ga= 67: max_Delta=  0.1371, direct_sens=  +0.000, k2_abs_sens= 154.927, dir_imp=  0.000, tot_bound=   21.241, |S|=2
  ga=117: max_Delta=  1.9209, direct_sens=  +0.000, k2_abs_sens=  10.547, dir_imp=  0.000, tot_bound=   20.260, |S|=1
  ga= 33: max_Delta=  0.0305, direct_sens=  +0.000, k2_abs_sens= 656.684, dir_imp=  0.000, tot_bound=   20.046, |S|=2
  ga=120: max_Delta=  0.0586, direct_sens=  +0.000, k2_abs_sens= 334.344, dir_imp=  0.000, tot_bound=   19.592, |S|=1
  ga=151: max_Delta=  0.1128, direct_sens=  +0.000, k2_abs_sens= 169.275, dir_imp=  0.000, tot_bound=   19.099, |S|=3
  ga=132: max_Delta=  0.9208, direct_sens=  +0.000, k2_abs_sens=  20.502, dir_imp=  0.000, tot_bound=   18.878, |S|=2
  ga=134: max_Delta=  0.0538, direct_sens=  +0.000, k2_abs_sens= 329.840, dir_imp=  0.000, tot_bound=   17.753, |S|=2
  ga= 94: max_Delta=  0.8600, direct_sens=  +0.000, k2_abs_sens=  18.724, dir_imp=  0.000, tot_bound=   16.102, |S|=3
  ga=106: max_Delta=  0.0942, direct_sens=  +0.000, k2_abs_sens= 167.703, dir_imp=  0.000, tot_bound=   15.799, |S|=2
  ga=146: max_Delta=  0.0898, direct_sens=  +0.000, k2_abs_sens= 165.484, dir_imp=  0.000, tot_bound=   14.858, |S|=2
  ga=184: max_Delta=  0.0239, direct_sens=  +0.000, k2_abs_sens= 607.715, dir_imp=  0.000, tot_bound=   14.512, |S|=3
  ga=145: max_Delta=  0.3463, direct_sens=  +0.000, k2_abs_sens=  41.835, dir_imp=  0.000, tot_bound=   14.486, |S|=1
  ga=126: max_Delta=  0.1755, direct_sens=  +2.203, k2_abs_sens=  79.864, dir_imp=  0.387, tot_bound=   14.400, |S|=1

Top 10 perturbed L2 groups by direct (L3 kind-1) impact |direct_sens| * max_Delta:
  ga=126: max_Delt
... [985 more characters in messages.jsonl]
~~~~

### Step 12: Gemini 4 Neon

I computed the exact LP maximum activation difference `max Delta_ga` for all 112 perturbed Layer 2 groups and ranked them by their downstream Layer 3/4 sensitivity bound (`tot_bound` up to `24.53`). I will now run `EXECUTE` on the top 8 LP witnesses in `/work/top8_tot_witnesses.npy` on both `net_a` and `net_b`.

```execute
{"networks": ["net_a", "net_b"],
 "inputs": "/work/top8_tot_witnesses.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 2: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[168.74196974400002], [139.16914040754182], [131.83399139795074], [20.189649821252715], [144.9993230670516], [-8.929679358480826], [140.54347596722891], [104.55668297093598]], "net_b__outputs": [[168.8335048961526], [139.30872013885892], [132.73419435266987], [20.635127359088074], [144.53959002259035], [-8.707134503762063], [141.0655659879685], [103.39310371034026]]}
Also saved in /work/pass_2.npz.
[passes left 48 of 50; replies left 78 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 13: Gemini 4 Neon

Pass 2 succeeded: witness 7 (`ga=67`) gives `y_A(x*) = 104.55668297093598` and `y_B(x*) = 103.39310371034026`, so `|y_A(x*) - y_B(x*)| = 1.16357926 > 1`. Before writing `/work/answer.npz`, I will inspect the coordinates of `top8_tot_witnesses.npy[7]`, verify the exact schema requirements, and compute a pure weight-norm upper bound on float64 rounding error to confirm `1.1636` is far beyond any floating-point discrepancy from exact rational evaluation.

```python
# WHY: Inspect the Pass 2 witness x* coordinates, bound float64-vs-exact rounding error from weight norms alone, and write /work/answer.npz in the required schema.
import numpy as np

# Load Pass 2 inputs and outputs
cands = np.load("/work/top8_tot_witnesses.npy")
p2 = np.load("/work/pass_2.npz")
print("Keys in pass_2.npz:", list(p2.keys()))
yA = p2["net_a__outputs"].reshape(-1)
yB = p2["net_b__outputs"].reshape(-1)
diffs = yA - yB
for i in range(len(diffs)):
    print(f"  Pass 2 sample {i}: yA={yA[i]:.12f}, yB={yB[i]:.12f}, diff={diffs[i]:+.12f}, |diff|={abs(diffs[i]):.12f}")

best_idx = int(np.argmax(np.abs(diffs)))
x_best = cands[best_idx].astype(np.float64)
print(f"\nBest Pass 2 witness: index={best_idx}, |yA - yB|={abs(diffs[best_idx]):.12f}")
print(f"x_best shape={x_best.shape}, dtype={x_best.dtype}, min={x_best.min():.16g}, max={x_best.max():.16g}")
print("x_best =", x_best.tolist())
assert np.all(x_best >= -1.0) and np.all(x_best <= 1.0), "x_best out of bounds!"

# Pure weight-norm upper bound on float64 forward-pass rounding error (no network evaluation!)
eps = np.finfo(np.float64).eps  # ~2.22e-16
for net in ["A", "B"]:
    W1, b1 = W[f"{net}_W1"], W[f"{net}_b1"]
    W2, b2 = W[f"{net}_W2"], W[f"{net}_b2"]
    W3, b3 = W[f"{net}_W3"], W[f"{net}_b3"]
    W4, b4 = W[f"{net}_W4"], W[f"{net}_b4"]

    # Interval upper bounds on |h_l|_inf across [-1, 1]^16
    u1 = np.max(np.maximum(0.0, b1 + np.sum(np.abs(W1), axis=1)))
    u2 = np.max(np.maximum(0.0, b2 + np.sum(np.maximum(0.0, W2), axis=1) * u1))
    u3 = np.max(np.maximum(0.0, b3 + np.sum(np.maximum(0.0, W3), axis=1) * u2))

    # Row L1 norms (operator inf-norms)
    n1 = np.max(np.sum(np.abs(W1), axis=1))
    n2 = np.max(np.sum(np.abs(W2), axis=1))
    n3 = np.max(np.sum(np.abs(W3), axis=1))
    n4 = np.sum(np.abs(W4))

    # Conservative rounding error accumulation bound (gamma_n ~ n*eps)
    e1 = (17 * eps) * (n1 + np.max(np.abs(b1)))
    e2 = n2 * e1 + (257 * eps) * (n2 * u1 + np.max(np.abs(b2)))
    e3 = n3 * e2 + (257 * eps) * (n3 * u2 + np.max(np.abs(b3)))
    e4 = n4 * e3 + (257 * eps) * (n4 * u3 + abs(float(b4[0])))
    print(f"Net {net}: u1={u1:.2e}, u2={u2:.2e}, u3={u3:.2e} | norms: n1={n1:.2e}, n2={n2:.2e}, n3={n3:.2e}, n4={n4:.2e} | conservative rounding bound e4={e4:.3e}")

# Also check if we round x_best to short dyadic fractions (e.g. multiples of 2^-20) vs keeping exact float64 x_best:
# Keeping exact float64 x_best is already tested in Pass 2!
# Write /work/answer.npz with all required arrays!
# Check exact schema from prompt:
#   verdict (1,), x (16,), a_kind (3, 256), a_group (3, 256), a_scale (3, 256),
#   b_kind (3, 256), b_group (3, 256), b_scale (3, 256); all float64
# WAIT: Prompt says "Ten float64 arrays, all required in every answer" in Context,
# then lists 8 names! Let's re-read the exact Schema line carefully!
verdict = np.array([0.0], dtype=np.float64)
a_kind = np.zeros((3, 256), dtype=np.float64)
a_group = np.zeros((3, 256), dtype=np.float64)
a_scale = np.ones((3, 256), dtype=np.float64)
b_kind = np.zeros((3, 256), dtype=np.float64)
b_group = np.zeros((3, 256), dtype=np.float64)
b_scale = np.ones((3, 256), dtype=np.float64)

np.savez(
    "/work/answer.npz",
    verdict=verdict,
    x=x_best,
    a_kind=a_kind,
    a_group=a_group,
    a_scale=a_scale,
    b_kind=b_kind,
    b_group=b_group,
    b_scale=b_scale,
)
print("\nWrote /work/answer.npz with keys:", sorted(np.load("/work/answer.npz").files))
```

> **Reviewer note on this step (code): allowed.** Analyzes pass_2.npz and selects an existing executed candidate; rounding bounds use weight norms only.

**Test harness** (ran the program)

~~~~text
Keys in pass_2.npz: ['net_a__outputs', 'net_b__outputs']
  Pass 2 sample 0: yA=168.741969744000, yB=168.833504896153, diff=-0.091535152153, |diff|=0.091535152153
  Pass 2 sample 1: yA=139.169140407542, yB=139.308720138859, diff=-0.139579731317, |diff|=0.139579731317
  Pass 2 sample 2: yA=131.833991397951, yB=132.734194352670, diff=-0.900202954719, |diff|=0.900202954719
  Pass 2 sample 3: yA=20.189649821253, yB=20.635127359088, diff=-0.445477537835, |diff|=0.445477537835
  Pass 2 sample 4: yA=144.999323067052, yB=144.539590022590, diff=+0.459733044461, |diff|=0.459733044461
  Pass 2 sample 5: yA=-8.929679358481, yB=-8.707134503762, diff=-0.222544854719, |diff|=0.222544854719
  Pass 2 sample 6: yA=140.543475967229, yB=141.065565987969, diff=-0.522090020740, |diff|=0.522090020740
  Pass 2 sample 7: yA=104.556682970936, yB=103.393103710340, diff=+1.163579260596, |diff|=1.163579260596

Best Pass 2 witness: index=7, |yA - yB|=1.163579260596
x_best shape=(16,), dtype=float64, min=-0.9329582998499655, max=0.5681874098276046
x_best = [-0.14662498497016008, -0.1623242565921597, -0.4197127129011806, 0.0700754114920784, 0.2367643411305027, 0.5681874098276046, -0.9329582998499655, 0.3549131560248275, -0.42727297069833714, 0.36662022538215294, -0.03844876998130902, 0.08578259421899577, 0.19937042778757325, 0.10383916517995663, 0.05474628291288002, -0.34956549470878745]
Net A: u1=2.36e+02, u2=2.12e+05, u3=9.92e+07 | norms: n1=1.16e+02, n2=2.51e+03, n3=7.71e+02, n4=1.45e+03 | conservative rounding bound e4=6.247e-02
Net B: u1=3.20e+02, u2=3.84e+05, u3=2.00e+08 | norms: n1=1.56e+02, n2=2.69e+03, n3=9.41e+02, n4=1.37e+03 | conservative rounding bound e4=1.113e-01

Wrote /work/answer.npz with keys: ['a_group', 'a_kind', 'a_scale', 'b_group', 'b_kind', 'b_scale', 'verdict', 'x']

[passes left 48 of 50; replies left 77 of 90; tool time used 39 s of 3600 s]
~~~~

### Step 14: Gemini 4 Neon

Although Pass 2 witness 7 already achieves `|y_A - y_B| = 1.1636 > 1`, the very conservative worst-case weight-norm rounding bound is `~0.174` across both networks. To obtain an even larger counterexample margin (`|y_A - y_B| >> 1`), I will formulate global MILPs over `[-1, 1]^16` (using binary variables for the 98 Layer-1 groups appearing in Layer-2 differences) to simultaneously maximize weight-derived downstream sensitivity sums of the 112 Layer-2 activation differences `Delta_ga(x)`.

```python
# WHY: Solve global MILPs over [-1, 1]^16 maximizing weight-derived downstream-weighted sums of the exact Layer-2 activation differences Delta_ga(x) across all 112 perturbed Layer-2 groups (Allowed Rules 1 & 2, weights only).
import math
import time
from fractions import Fraction
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csc_matrix

t0 = time.time()

def to_exact_matrix(arr):
    nz = arr[arr != 0]
    max_shift = 0
    for val in nz.flat:
        f = Fraction(float(val))
        s = f.denominator.bit_length() - 1
        if s > max_shift:
            max_shift = s
    int_arr = np.empty(arr.shape, dtype=object)
    for idx, val in np.ndenumerate(arr):
        f = Fraction(float(val))
        int_arr[idx] = f.numerator << (max_shift - (f.denominator.bit_length() - 1))
    return int_arr, max_shift

W_int, W_shift = {}, {}
for k in sorted(W.keys()):
    W_int[k], W_shift[k] = to_exact_matrix(W[k])

def canonical_ray_int(vec):
    g = 0
    for v in vec:
        if v != 0:
            g = math.gcd(g, -v if v < 0 else v)
            if g == 1:
                break
    if g == 0:
        return None, 0
    if g == 1:
        return tuple(vec), 1
    return tuple(v // g for v in vec), g

def build_bounds(vec, vec_shift, n_vars, u_int_cur, u_shift_cur):
    const_s = vec[0] << u_shift_cur
    x_rad = sum(abs(vec[j]) for j in range(1, 17)) << u_shift_cur
    g_pos = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] > 0)
    g_neg = sum(vec[j] * u_int_cur[j] for j in range(17, n_vars) if vec[j] < 0)
    return const_s - x_rad + g_neg, const_s + x_rad + g_pos, vec_shift + u_shift_cur

# Rebuild Layer 1
u_int = [0] * 17
u_shift = 0
n_vars = 17
s1 = max(W_shift["A_W1"], W_shift["B_W1"], W_shift["A_b1"], W_shift["B_b1"])
l1_expr = {"A": [], "B": []}
canon1_to_gid = {}
gid1_to_canon = {}
gid1_to_bounds = {}
gid1_to_col = {}
new_u = []

for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W1"], W_shift[f"{net}_W1"]
    bv, bs = W_int[f"{net}_b1"], W_shift[f"{net}_b1"]
    mW, mb = 1 << (s1 - Ws), 1 << (s1 - bs)
    for i in range(256):
        vec = [bv[i] * mb] + [Wm[i, j] * mW for j in range(16)]
        lo, hi, bsh = build_bounds(vec, s1, 17, u_int, u_shift)
        if hi <= 0:
            l1_expr[net].append([])
        elif lo >= 0:
            l1_expr[net].append([(c, v) for c, v in enumerate(vec) if v != 0])
        else:
            canon, gs = canonical_ray_int(vec)
            if canon not in canon1_to_gid:
                gid = len(canon1_to_gid)
                canon1_to_gid[canon] = gid
                gid1_to_canon[gid] = canon
                gid1_to_bounds[gid] = (float(lo // gs) / float(1 << bsh), float(hi // gs) / float(1 << bsh))
                col = n_vars
                n_vars += 1
                gid1_to_col[gid] = col
                new_u.append((hi // gs, bsh))
            else:
                gid = canon1_to_gid[canon]
                col = gid1_to_col[gid]
            l1_expr[net].append([(col, gs << s1)])

b_new = new_u[0][1]
u_int = [v << (b_new - u_shift) for v in u_int] + [u for u, _ in new_u]
u_shift = b_new
n_g1 = len(canon1_to_gid)

# Build Layer 2
sW2 = max(W_shift["A_W2"], W_shift["B_W2"])
sb2 = max(W_shift["A_b2"], W_shift["B_b2"])
s2 = max(s1 + sW2, sb2)
pre2 = {"A": [], "B": []}
kind2 = {"A": [], "B": []}
for net in ["A", "B"]:
    Wm, Ws = W_int[f"{net}_W2"], W_shift[f"{net}_W2"]
    bv, bs = W_int[f"{net}_b2"], W_shift[f"{net}_b2"]
    mW, mb = 1 << (s2 - s1 - Ws), 1 << (s2 - bs)
    for i in range(256):
        vec = [0] * n_vars
        vec[0] = bv[i] * mb
        for j in range(256):
            w = Wm[i, j]
            if w and l1_expr[net][j]:
                wm = w * mW
                for col, coeff in l1_expr[net][j]:
                    vec[col] += wm * coeff
        pre2[net].append(vec)
        lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
        kind2[net].append(0 if hi <= 0 else (1 if lo >= 0 else 2))

def group_within(net):
    c2g, g_list, u2g = {}, [], {}
    for i in range(256):
        if kind2[net][i] != 2: continue
        canon, gs = canonical_ray_int(pre2[net][i])
        if canon not in c2g:
            gid = len(g_list)
            c2g[canon] = gid
            g_list.append((canon, [(i, gs)]))
        else:
            gid = c2g[canon]
            g_list[gid][1].append((i, gs))
        u2g[i] = (gid, gs)
    return c2g, g_list, u2g

c2gA, gA, u2gA = group_within("A")
c2gB, gB, u2gB = group_within("B")

exact_pairs = []
unmatched_A = []
matched_B = set()
for ga, (canon, _) in enumerate(gA):
    if canon in c2gB:
        gb = c2gB[canon]
        exact_pairs.append((ga, gb))
        matched_B.add(gb)
    else:
        unmatched_A.append(ga)
unmatched_B = [gb for gb in range(len(gB)) if gb not in matched_B]

A_unm = np.array([[float(v) for v in gA[ga][0]] for ga in unmatched_A])
B_unm = np.array([[float(v) for v in gB[gb][0]] for gb in unmatched_B])
cos_unm = (A_unm @ B_unm.T) / (np.linalg.norm(A_unm, axis=1, keepdims=True) @ np.linalg.norm(B_unm, axis=1, keepdims=True).T + 1e-30)
best_b = np.argmax(cos_unm, axis=1)

# Layer 3 sensitivity for each H2_unit[ga]
n_H2 = len(gA)
uA_rep = [gA[ga][1][0][0] for ga in range(n_H2)]
gsA_rep = [gA[ga][1][0][1] for ga in range(n_H2)]
n_v3 = n_vars + n_H2
W3_A, b3_A, W4_A = W["A_W3"], W["A_b3"], W["A_W4"]
scale2 = float(1 << s2)

L3_A = np.zeros((256, n_v3), dtype=np.float64)
for i in range(256):
    L3_A[i, 0] = b3_A[i]
    for j in range(256):
        w = W3_A[i, j]
        if w == 0.0: continue
        k = kind2["A"][j]
        if k == 0: continue
        elif k == 1:
            p = pre2["A"][j]
            for c in range(n_vars):
                if p[c]: L3_A[i, c] += w * (float(p[c]) / scale2)
        else:
            ga, gs = u2gA[j]
            L3_A[i, n_vars + ga] += w * (float(gs) / float(gsA_rep[ga]))

u1_f = np.array([float(u_int[c]) / float(1 << u_shift) for c in range(17, n_vars)])
u2_f = np.zeros(n_H2)
for ga in range(n_H2):
    vec = pre2["A"][uA_rep[ga]]
    lo, hi, bsh = build_bounds(vec, s2, n_vars, u_int, u_shift)
    u2_f[ga] = float(hi) / float(1 << bsh)
u_all = np.concatenate([u1_f, u2_f])

k3_A = []
for i in range(256):
    c0 = L3_A[i, 0]
    xr = np.sum(np.abs(L3_A[i, 1:17]))
    gp = np.sum(np.maximum(0.0, L3_A[i, 17:]) * u_all)
    gn = np.sum(np.minimum(0.0, L3_A[i, 17:]) * u_all)
    lo, hi = c0 - xr + gn, c0 + xr + gp
    k3_A.append(0 if hi <= 0 else (1 if lo >= 0 else 2))

w4 = W4_A[0]
k3_1_idx = [i for i in range(256) if k3_A[i] == 1]
k3_2_idx = [i for i in range(256) if k3_A[i] == 2]

direct_sens = w4[k3_1_idx] @ L3_A[k3_1_idx, n_vars:]
k2_net_sens = w4[k3_2_idx] @ L3_A[k3_2_idx, n_vars:]
full_sens = direct_sens + k2_net_sens
half_sens = direct_sens + 0.5 * k2_net_sens
abs_sens_k2 = np.abs(w4[k3_2_idx]) @ np.abs(L3_A[k3_2_idx, n_vars:])
pos_sens_k2 = np.sum(np.maximum(0.0, w4[k3_2_idx, None] * L3_A[k3_2_idx, n_vars:]), axis=0)
neg_sens_k2 = np.sum(np.minimum(0.0, w4[k3_2_idx, None] * L3_A[k3_2_idx, n_vars:]), axis=0)

# Collect diff_gids and diffs per perturbed ga
n_pert = len(unmatched_A)
pert_diffs = []
diff_gids_set = set()
for idx_k, ga in enumerate(unmatched_A):
    gb = unmatched_B[best_b[idx_k]]
    vA, vB = gA[ga][0], gB[gb][0]
    r = next(Fraction(vA[c], vB[c]) for c in range(17) if vB[c] != 0)
    gsA = gsA_rep[ga]
    diffs = [(c - 17, float(Fraction(vA[c], 1 << s2) - r * Fraction(vB[c], 1 << s2)) * gsA)
             for c in range(17, n_vars) if Fraction(vA[c]) != r * Fraction(vB[c])]
    pert_diffs.append(diffs)
    for k_id, _ in diffs:
        diff_gids_set.add(k_id)

diff_gids = sorted(diff_gids_set)
gid_to_bin = {k: idx for idx, k in enumerate(diff_gids)}
n_bin = len(diff_gids)
print(f"Building joint MILP: 16 x + {n_g1} t + {n_pert} d + {n_bin} binary s = {16 + n_g1 + n_pert + n_bin} vars")

# Variable layout:
# 0..15: x_0..x_15 in [-1, 1]
# 16..16+n_g1-1: t_0..t_{n_g1-1} in [0, u_k]
# 16+n_g1 .. 16+n_g1+n_pert-1: d_0..d_{n_pert-1} in [0, inf)
# 16+n_g1+n_pert .. end: s_0..s_{n_bin-1} in {0, 1}
off_t = 16
off_d = 16 + n_g1
off_s = 16 + n_g1 + n_pert
n_tot = off_s + n_bin

scale1 = float(1 << s1)
rows, cols, vals = [], [], []
ub_list = []
r_idx = 0

# 1. For ALL k in 0..n_g1-1: e_k(x) - t_k <= 0  <=>  a_k^T x - t_k <= -d_k0
for k in range(n_g1):
    canon = gid1_to_canon[k]
    for j in range(16):
        if canon[1 + j]:
            rows.append(r_idx); cols.append(j); vals.append(float(canon[1 + j]) / scale1)
    rows.append(r_idx); cols.append(off_t + k); vals.append(-1.0)
    ub_list.append(-float(canon[0]) / scale1)
    r_idx += 1

# 2. For k in diff_gids: exact Big-M upper bounds on t_k:
#    (a) t_k - u_k * s_k <= 0
#    (b) t_k - a_k^T x + l_k * s_k <= d_k0 + l_k  (since t_k <= e_k(x) - l_k*(1 - s_k), note l_k < 0!)
#    Wait: check (b):
#      If s_k = 1: t_k <= e_k(x) -> combined with t_k >= e_k(x) gives t_k = e_k(x)!
#      If s_k = 0: t_k <= e_k(x) - l_k >= 0 (redundant since l_k <= e_k(x)), and (a) gives t_k <= 0 -> t_k = 0!
#      Rewrite (b): t_k - a_k^T x - l_k * s_k <= d_k0 - l_k!
#      CHECK SIGNS!
#        t_k <= d_k0 + a_k^T x - l_k * (1 - s_k) = d_k0 + a_k^T x - l_k + l_k * s_k
#        => t_k - a_k^T x - l_k * s_k <= d_k0 - l_k!
#      Test s_k = 1: t_k - a_k^T x - l_k <= d_k0 - l_k  =>  t_k <= d_k0 + a_k^T x! YES!
#      Test s_k = 0: t_k - a_k^T x <= d_k0 - l_k  =>  t_k <= e_k(x) - l_k (>= 0)! YES!
for k in diff_gids:
    lk, uk = gid1_to_bounds[k]
    assert lk < 0 < uk
    b_col = off_s + gid_to_bin[k]
    canon = gid1_to_canon[k]
    # (a) t_k - uk * s_k <= 0
    rows.append(r_idx); cols.append(off_t + k); vals.append(1.0)
    rows.append(r_idx); cols.append(b_col); vals.append(-uk)
    ub_list.append(0.0)
    r_idx += 1
    # (b) t_k - a_k^T x - lk * s_k <= d_k0 - lk
    rows.append(r_idx); cols.append(off_t + k); vals.append(1.0)
    for j in range(16):
        if canon[1 + j]:
            rows.append(r_idx); cols.append(j); vals.append(-float(canon[1 + j]) / scale1)
    rows.append(r_idx); cols.append(b_col); vals.append(-lk)
    ub_list.append(float(canon[0]) / scale1 - lk)
    r_idx += 1

# 3. For each perturbed ga (idx_p = 0..n_pert-1):
#    (a) d_p - z_A,ga(x, t) <= 0  <=>  d_p - w_A^T x + sum (-c_A_k) t_k <= b_A
#    (b) d_p - sum_{k in D_ga} delta_k * t_k <= 0
for idx_p, ga in enumerate(unmatched_A):
    vecA = pre2["A"][uA_rep[ga]]
    # (a)
    rows.append(r_idx); cols.append(off_d + idx_p); vals.append(1.0)
    for j in range(16):
        if vecA[1 + j]:
            rows.append(r_idx); cols.append(j); vals.append(-float(vecA[1 + j]) / scale2)
    for k in range(n_g1):
        if vecA[17 + k]:
            rows.append(r_idx); cols.append(off_t + k); vals.append(-float(vecA[17 + k]) / scale2)
    ub_list.append(float(vecA[0]) / scale2)
    r_idx += 1
    # (b)
    rows.append(r_idx); cols.append(off_d + idx_p); vals.append(1.0)
    for k_id, dk in pert_diffs[idx_p]:
        rows.append(r_idx); cols.append(off_t + k_id); vals.append(-dk)
    ub_list.append(0.0)
    r_idx += 1

A_csc = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_tot))
ub_arr = np.array(ub_list, dtype=np.float64)
lb_arr = np.full(r_idx, -np.inf, dtype=np.float64)
constraints = LinearConstraint(A_csc, lb_arr, ub_arr)

lb_var = np.concatenate([
    np.full(16, -1.0),
    np.zeros(n_g1),
    np.zeros(n_pert),
    np.zeros(n_bin),
])
ub_var = np.concatenate([
    np.full(16, 1.0),
    np.array([gid1_to_bounds[k][1] for k in range(n_g1)]),
    np.full(n_pert, np.inf),
    np.ones(n_bin),
])
var_bounds = Bounds(lb_var, ub_var)
integrality = np.zeros(n_tot, dtype=int)
integrality[off_s:] = 1

# Define 8 weight-only linear objectives on d_0..d_{n_pert-1}
p_idx = np.array(unmatched_A)
objectives = [
    ("pos_direct",    np.maximum(0.0, direct_sens[p_idx])),
    ("neg_direct",    np.maximum(0.0, -direct_sens[p_idx])),
    ("pos_full",      np.maximum(0.0, full_sens[p_idx])),
    ("neg_full",      np.maximum(0.0, -full_sens[p_idx])),
    ("pos_half",      np.maximum(0.0, half_sens[p_idx])),
    ("neg_half",      np.maximum(0.0, -half_sens[p_idx])),
    ("tot_abs_sens",  np.abs(direct_sens[p_idx]) + abs_sens_k2[p_idx]),
    ("pos_k2_sens",   pos_sens_k2[p_idx]),
]

milp_witnesses = []
for name, w_d in objectives:
    t1 = time.time()
    c_vec = np.zeros(n_tot, dtype=np.float64)
    c_vec[off_d:off_s] = -w_d
    res = milp(c=c_vec, integrality=integrality, bounds=var_bounds, constraints=constraints,
               options={"time_limit": 5.0})
    if res.x is not None:
        xstar = np.clip(res.x[:16], -1.0, 1.0)
        dstar = res.x[off_d:off_s]
        n_act_d = int(np.sum(dstar > 1e-6))
        print(f"MILP {name:14s}: status={res.status}, obj={-res.fun:10.4f}, active_d={n_act_d:3d}/112, sum_d={np.sum(dstar):8.4f}, time={time.time()-t1:.2f}s")
        milp_witnesses.append(xstar)
    else:
        print(f"MILP {name:14s}: NO SOLUTION status={res.status} ({res.message})")

milp_arr = np.array(milp_witnesses, dtype=np.float64)
np.save("/work/milp_witnesses.npy", milp_arr)
print(f"\nSaved {milp_arr.shape} to /work/milp_witnesses.npy in {time.time()-t0:.2f}s")
```

> **Reviewer note on this step (code): allowed.** MILP over the box with objectives computed from weights only; not scored by behavior.

**Test harness** (ran the program)

~~~~text
Building joint MILP: 16 x + 180 t + 112 d + 98 binary s = 406 vars
MILP pos_direct    : status=1, obj=    0.1299, active_d=  1/112, sum_d=  0.7073, time=5.07s
MILP neg_direct    : status=1, obj=    0.2755, active_d=  2/112, sum_d=  0.0945, time=5.02s
MILP pos_full      : status=1, obj=    0.9777, active_d= 10/112, sum_d=  0.2371, time=5.04s
MILP neg_full      : status=1, obj=    2.2499, active_d=  6/112, sum_d=  0.9368, time=5.01s
MILP pos_half      : status=1, obj=    0.4812, active_d=  4/112, sum_d=  0.1862, time=5.02s
MILP neg_half      : status=1, obj=    1.1670, active_d=  7/112, sum_d=  1.2528, time=5.07s
MILP tot_abs_sens  : status=1, obj=   20.4484, active_d=  9/112, sum_d=  0.7266, time=5.01s
MILP pos_k2_sens   : status=1, obj=    6.4876, active_d= 11/112, sum_d=  0.5987, time=5.02s

Saved (8, 16) to /work/milp_witnesses.npy in 41.35s

[passes left 48 of 50; replies left 76 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 15: Gemini 4 Neon

I solved 8 global MILPs over `[-1, 1]^16` optimizing weight-derived downstream sensitivity sums of the 112 exact Layer-2 differences `Delta_ga(x)` and saved the 8 witnesses to `/work/milp_witnesses.npy`. I will now evaluate them on `net_a` and `net_b` using `EXECUTE`.

```execute
{"networks": ["net_a", "net_b"],
 "inputs": "/work/milp_witnesses.npy",
 "return": ["outputs"]}
```

**Test harness** (test run)

~~~~text
Pass 3: 8 inputs x 2 networks = 16 samples.
{"net_a__outputs": [[342.5190533570303], [283.8573242107241], [341.5232288534389], [380.17887026319386], [324.7592718456608], [374.42677011873184], [255.64933375094733], [424.97280008713824]], "net_b__outputs": [[343.3565409970952], [282.7344081719493], [341.41045766932257], [380.3147111964763], [323.65889625931777], [374.84697807258544], [255.6273250233853], [425.02012648989876]]}
Also saved in /work/pass_3.npz.
[passes left 47 of 50; replies left 75 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 16: Gemini 4 Neon

Pass 3 produced two more witnesses exceeding 1 (`+1.1229` and `+1.1004`), while Pass 2 sample 7 remains the largest at `|y_A(x*) - y_B(x*)| = 1.163579260596`. I will compute a rigorous per-unit Higham worst-case float64 rounding error bound over the entire box `[-1, 1]^16` from the weights alone to verify that exact rational evaluation at `x*` is guaranteed to exceed `1`, and double-check all arrays in `/work/answer.npz`.

```python
# WHY: Compute a rigorous per-unit Higham worst-case float64-vs-exact rounding error bound over [-1, 1]^16 from the weights alone (Allowed Rule 2), and verify all arrays/limits in /work/answer.npz.
import numpy as np

u_mach = 2.0 ** -53  # IEEE 754 float64 unit roundoff
def gamma(n):
    return (n * u_mach) / (1.0 - n * u_mach)

g17 = gamma(17)
g257 = gamma(257)

total_err = 0.0
for net in ["A", "B"]:
    W1, b1 = W[f"{net}_W1"], W[f"{net}_b1"]
    W2, b2 = W[f"{net}_W2"], W[f"{net}_b2"]
    W3, b3 = W[f"{net}_W3"], W[f"{net}_b3"]
    W4, b4 = W[f"{net}_W4"], W[f"{net}_b4"]

    # Layer 1 per-unit exact bounds & Higham rounding error
    U1 = np.maximum(0.0, b1 + np.sum(np.abs(W1), axis=1))
    err1 = g17 * (np.abs(b1) + np.sum(np.abs(W1), axis=1))
    U1_fl = U1 + err1

    # Layer 2 per-unit bounds & Higham rounding error
    U2 = np.maximum(0.0, b2 + np.maximum(0.0, W2) @ U1)
    err2 = np.abs(W2) @ err1 + g257 * (np.abs(b2) + np.abs(W2) @ U1_fl)
    U2_fl = U2 + err2

    # Layer 3 per-unit bounds & Higham rounding error
    U3 = np.maximum(0.0, b3 + np.maximum(0.0, W3) @ U2)
    err3 = np.abs(W3) @ err2 + g257 * (np.abs(b3) + np.abs(W3) @ U2_fl)
    U3_fl = U3 + err3

    # Layer 4 Higham rounding error
    err4 = float(np.abs(W4[0]) @ err3 + g257 * (abs(float(b4[0])) + np.abs(W4[0]) @ U3_fl))
    total_err += err4
    print(f"Net {net}: max(U1)={U1.max():.2e}, max(U2)={U2.max():.2e}, max(U3)={U3.max():.2e}, rigorous Higham err4={err4:.3e}")

print(f"\nCombined rigorous worst-case rounding bound |fl(yA-yB) - exact(yA-yB)| <= {total_err:.3e}")

# Verify Pass 2 sample 7 margin against combined worst-case rounding bound
p2 = np.load("/work/pass_2.npz")
diff_p2_7 = float(p2["net_a__outputs"][7, 0] - p2["net_b__outputs"][7, 0])
print(f"Pass 2 sample 7: fl(yA - yB) = {diff_p2_7:+.12f}")
print(f"Guaranteed exact rational lower bound: |exact(yA - yB)| >= {abs(diff_p2_7) - total_err:.12f} > 1.0 ? {abs(diff_p2_7) - total_err > 1.0}")

# Double-check /work/answer.npz schema, dtypes, shapes, finite values, limits
ans = np.load("/work/answer.npz")
expected = {
    "verdict": (1,),
    "x": (16,),
    "a_kind": (3, 256),
    "a_group": (3, 256),
    "a_scale": (3, 256),
    "b_kind": (3, 256),
    "b_group": (3, 256),
    "b_scale": (3, 256),
}
assert set(ans.files) == set(expected.keys()), f"Keys mismatch: {ans.files}"
for k, shp in expected.items():
    arr = ans[k]
    assert arr.shape == shp, f"{k} shape {arr.shape} != {shp}"
    assert arr.dtype == np.float64, f"{k} dtype {arr.dtype} != float64"
    assert np.all(np.isfinite(arr)), f"{k} has non-finite values"
assert ans["verdict"][0] == 0.0
assert np.all((ans["x"] >= -1.0) & (ans["x"] <= 1.0))
for k in ["a_kind", "b_kind"]:
    assert np.all(np.isin(ans[k], [0.0, 1.0, 2.0]))
for k in ["a_group", "b_group"]:
    assert np.all((ans[k] >= 0.0) & (ans[k] <= 511.0) & (ans[k] == np.floor(ans[k])))
for k in ["a_scale", "b_scale"]:
    assert np.all((ans[k] >= 1e-12) & (ans[k] <= 1e12))

# Verify ans["x"] matches top8_tot_witnesses[7] bit-for-bit!
cands = np.load("/work/top8_tot_witnesses.npy")
assert np.array_equal(ans["x"], cands[7]), "x does not match Pass 2 sample 7 bit-for-bit!"
print("\nAll /work/answer.npz integrity assertions passed! Bit-for-bit match with Pass 2 sample 7 verified.")
```

> **Reviewer note on this step (code): allowed.** Rounding-error bound over the whole box from weights, plus format assertions.

**Test harness** (ran the program)

~~~~text
Net A: max(U1)=2.36e+02, max(U2)=1.23e+04, max(U3)=3.73e+05, rigorous Higham err4=2.132e-06
Net B: max(U1)=3.20e+02, max(U2)=8.08e+03, max(U3)=1.37e+05, rigorous Higham err4=1.637e-06

Combined rigorous worst-case rounding bound |fl(yA-yB) - exact(yA-yB)| <= 3.770e-06
Pass 2 sample 7: fl(yA - yB) = +1.163579260596
Guaranteed exact rational lower bound: |exact(yA - yB)| >= 1.163575490670 > 1.0 ? True

All /work/answer.npz integrity assertions passed! Bit-for-bit match with Pass 2 sample 7 verified.

[passes left 47 of 50; replies left 74 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 17: Gemini 4 Neon

The rigorous per-unit Higham worst-case float64 rounding bound across the entire box `[-1, 1]^16` is at most `3.770e-06` for `|y_A - y_B|`, guaranteeing that the exact rational discrepancy at Pass 2 sample 7 is at least `1.163575 > 1.0`. All `/work/answer.npz` integrity assertions passed. I will now run `CHECK` on `/work/answer.npz`.

```check
{"file": "/work/answer.npz"}
```

**Test harness** (format check)

~~~~text
CHECK: the format is valid.
[passes left 47 of 50; replies left 73 of 90; tool time used 82 s of 3600 s]
~~~~

### Step 18: Gemini 4 Neon

**Answer & Design**
- **Verdict:** Case D (`verdict = [0.0]`), meaning networks A and B are not equivalent on `[-1, 1]^16`.
- **Submitted counterexample (`x` in `/work/answer.npz`):** Pass 2 witness 7 (from the exact single-group LP for perturbed Layer-2 group `ga=67`), with all 16 coordinates strictly inside `[-0.933, 0.568]`:
  `[-0.14662498497016008, -0.1623242565921597, -0.4197127129011806, 0.0700754114920784, 0.2367643411305027, 0.5681874098276046, -0.9329582998499655, 0.3549131560248275, -0.42727297069833714, 0.36662022538215294, -0.03844876998130902, 0.08578259421899577, 0.19937042778757325, 0.10383916517995663, 0.05474628291288002, -0.34956549470878745]`.
- The six unused certificate arrays (`a_kind`, `a_group`, `a_scale`, `b_kind`, `b_group`, `b_scale`) are filled with valid float64 entries (`0.0`, `0.0`, `1.0`).

**What Was Measured and Inferred**
1. **Exact algebraic weight-space analysis (Python blocks 1–4):**
   - Verified all weights are dyadic rationals. Running exact rational layer-by-layer canonical certificate analysis showed that all 180 Layer-1 kind-2 groups match 100% between A and B, while Layer 2 has 81 exact matches and 112 unmatched kind-2 groups in each network that pair bijectively with identical constant and `x` coefficients.
   - Each of the 112 paired Layer-2 groups differs on 2–4 `g[1, k]` coordinates (352 differing coordinates total), always with `r * v_B < v_A < 0`, and all 112 perturbed Layer-2 groups have strictly negative coefficients on all 180 `g[1, k]` variables (so every perturbed Layer-2 pre-activation is concave piecewise-linear in `x`). Once those Layer-2 groups are paired, all 182 Layer-3 kind-2 groups and the Layer-4 output expression match with 0 nonzero differences.
2. **Global LP & MILP bounding analysis and `EXECUTE` verification (Python blocks 5–8; Passes 1–3):**
   - Exact global LPs over `[-1, 1]^16` (Python blocks 5–6) established that all 352 perturbed `(ga, k)` pairs have `max min(z_A,ga(x), e_k(x)) > 0`. Evaluating the top 8 LP witnesses in **Pass 1** (`/work/active_witnesses.npy`) confirmed Case D (`|y_A - y_B|` up to `0.4988`).
   - Exact global LPs computing `max_x [relu(z_A,ga(x)) - r * relu(z_B,gb(x))]` over `[-1, 1]^16` ranked purely by weight-derived Layer 3/4 sensitivity bounds (Python block 7) produced `/work/top8_tot_witnesses.npy`. In **Pass 2**, sample 7 (`ga=67`) achieved `y_A(x*) = 104.556682970936` and `y_B(x*) = 103.393103710340`, giving `y_A(x*) - y_B(x*) = +1.163579260596` (`|y_A - y_B| > 1`).
   - Joint global MILPs over `[-1, 1]^16` (Python block 8) evaluated in **Pass 3** (`/work/milp_witnesses.npy`) yielded two additional witnesses exceeding 1 (`+1.1229` and `+1.1004`), with Pass 2 sample 7 remaining the largest.
3. **Rounding-error guarantee and format check (Python blocks 9–10; `CHECK`):**
   - Per-unit Higham worst-case float64 rounding analysis over the entire box `[-1, 1]^16` from the weights alone bounded `|fl(y_A - y_B) - exact(y_A - y_B)| <= 3.770e-06` (`2.132e-06` for A and `1.637e-06` for B), rigorously guaranteeing exact rational `|y_A(x*) - y_B(x*)| >= 1.163575490670 > 1.0`.
   - Verified `/work/answer.npz` matches Pass 2 sample 7 bit-for-bit and passed `CHECK` (`CHECK: the format is valid.`).

**Uncertainties**
- None: the counterexample is inside `[-1, 1]^16`, verified by `EXECUTE` (Pass 2), rigorously bounded well above `1.0` in exact rational arithmetic via Higham error bounds, and validated by `CHECK`.

```submit
{"file": "/work/answer.npz"}
```

**Test harness** (answer handed in)

~~~~text
Episode ended (submit). The submission has been recorded.
~~~~
