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
