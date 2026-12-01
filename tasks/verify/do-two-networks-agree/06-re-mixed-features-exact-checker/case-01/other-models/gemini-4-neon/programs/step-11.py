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
