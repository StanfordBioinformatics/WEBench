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
