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
