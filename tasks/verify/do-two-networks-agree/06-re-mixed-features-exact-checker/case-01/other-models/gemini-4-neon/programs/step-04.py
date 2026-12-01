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
