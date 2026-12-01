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
