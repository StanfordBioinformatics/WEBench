# WHY: Compare the 102 only_A and 102 only_B Layer-2 canonical expressions (and Layer-1 opposite/related pairs) to diagnose why Layer 2 partially mismatched.
import numpy as np
from fractions import Fraction
from collections import defaultdict
import math

def to_frac_mat(arr):
    if arr.ndim == 1:
        return [Fraction(float(v)) for v in arr]
    return [[Fraction(float(v)) for v in row] for row in arr]

def expr_bounds(expr, var_bounds):
    lo = Fraction(0)
    hi = Fraction(0)
    for v, c in expr.items():
        if c == 0: continue
        if v == 0:
            lo += c; hi += c
        else:
            vlo, vhi = var_bounds[v]
            if c > 0: lo += c * vlo; hi += c * vhi
            else: lo += c * vhi; hi += c * vlo
    return lo, hi

def canonicalize(expr):
    items = sorted((v, c) for v, c in expr.items() if c != 0)
    if not items: return (), Fraction(0)
    v0, c0 = items[0]
    s = abs(c0)
    return tuple((v, c / s) for v, c in items), s

def choose_float_scales(scales):
    L = 1
    for s in scales: L = math.lcm(L, s.denominator)
    ints = [s.numerator * (L // s.denominator) for s in scales]
    G = 0
    for x in ints: G = math.gcd(G, x)
    ints = [x // G for x in ints]
    shift = max(ints).bit_length() - 1
    return [float(Fraction(x, 1 << shift)) for x in ints]

var_bounds = {i: (Fraction(-1), Fraction(1)) for i in range(1, 17)}
next_var_id = 17
prev_exprs = {
    "A": [{i + 1: Fraction(1)} for i in range(16)],
    "B": [{i + 1: Fraction(1)} for i in range(16)],
}

l1_groups_info = {} # vid -> (key, u_lk)

for l in [1, 2]:
    pre_exprs = {"A": [], "B": []}
    bounds = {"A": [], "B": []}
    kinds = {"A": [], "B": []}
    groups_map = defaultdict(list)

    for N in ["A", "B"]:
        Wl = to_frac_mat(W[f"{N}_W{l}"])
        bl = to_frac_mat(W[f"{N}_b{l}"])
        p_exprs = prev_exprs[N]
        for i in range(256):
            expr = defaultdict(Fraction)
            if bl[i] != 0: expr[0] += bl[i]
            for j, w in enumerate(Wl[i]):
                if w == 0: continue
                for v, c in p_exprs[j].items():
                    expr[v] += w * c
            expr = {v: c for v, c in expr.items() if c != 0}
            lo, hi = expr_bounds(expr, var_bounds)
            pre_exprs[N].append(expr)
            bounds[N].append((lo, hi))
            if hi <= 0: kinds[N].append(0)
            elif lo >= 0: kinds[N].append(1)
            else:
                kinds[N].append(2)
                key, s = canonicalize(expr)
                groups_map[key].append((N, i, s))

    if l == 1:
        # Check for opposite pairs in L1
        keys_set = set(groups_map.keys())
        opp_pairs = []
        for k in keys_set:
            neg_k = tuple((v, -c) for v, c in k)
            if neg_k in keys_set and k < neg_k:
                opp_pairs.append((k, neg_k))
        print(f"L1 opposite pairs (z and -z): {len(opp_pairs)}")

        # Also check L1 kind0 and kind1 units
        for N in ["A", "B"]:
            print(f"L1 Net {N} kind0 bounds:", [(i, float(bounds[N][i][0]), float(bounds[N][i][1])) for i in range(256) if kinds[N][i]==0])
            print(f"L1 Net {N} kind1 bounds:", [(i, float(bounds[N][i][0]), float(bounds[N][i][1])) for i in range(256) if kinds[N][i]==1])

        new_prev_exprs = {"A": [None]*256, "B": [None]*256}
        for N in ["A", "B"]:
            for i in range(256):
                if kinds[N][i] == 0: new_prev_exprs[N][i] = {}
                elif kinds[N][i] == 1: new_prev_exprs[N][i] = pre_exprs[N][i]

        for g_idx, (key, members) in enumerate(groups_map.items()):
            fscales = choose_float_scales([m[2] for m in members])
            N0, i0, _ = members[0]
            s0 = Fraction(fscales[0])
            u_lk = max(Fraction(0), bounds[N0][i0][1] / s0)
            vid = next_var_id; next_var_id += 1
            var_bounds[vid] = (Fraction(0), u_lk)
            l1_groups_info[vid] = (dict(key), u_lk, members)
            for (N, i, _), flt_s in zip(members, fscales):
                new_prev_exprs[N][i] = {vid: Fraction(flt_s)}
        prev_exprs = new_prev_exprs

    if l == 2:
        # Compare only_A and only_B groups in L2!
        only_A = []
        only_B = []
        shared = []
        for key, members in groups_map.items():
            d = dict(key)
            has_A = any(m[0]=="A" for m in members)
            has_B = any(m[0]=="B" for m in members)
            if has_A and has_B:
                shared.append((d, members))
            elif has_A:
                only_A.append((d, members))
            else:
                only_B.append((d, members))

        print(f"\nL2: shared={len(shared)}, only_A={len(only_A)}, only_B={len(only_B)}")
        # Check pairwise similarity between only_A and only_B (e.g., matching on vars 1..16 or 17..206)
        # Try normalizing by a common variable or computing cosine / exact ratio on overlapping vars
        # Build vectors over vars 0..206
        all_vars = list(range(207))
        def to_vec(d):
            v = np.zeros(207, dtype=np.float64)
            for k, val in d.items():
                v[k] = float(val)
            return v
        VA = np.array([to_vec(d) for d, _ in only_A])
        VB = np.array([to_vec(d) for d, _ in only_B])
        # Cosine similarity on L1 variables (17..206) and on all vars (0..206)
        nA = np.linalg.norm(VA, axis=1, keepdims=True)
        nB = np.linalg.norm(VB, axis=1, keepdims=True)
        cos = (VA @ VB.T) / (nA @ nB.T + 1e-30)
        best_j = np.argmax(cos, axis=1)
        best_c = cos[np.arange(len(only_A)), best_j]
        print("Cosine sim of best match in only_B for each only_A (quantiles):", np.quantile(best_c, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1]))
        print("Number of unique best_j:", len(set(best_j)))

        # Inspect top 10 pairs: what variables differ?
        diff_var_counts = defaultdict(int)
        for idx_a in range(len(only_A)):
            idx_b = best_j[idx_a]
            dA, mA = only_A[idx_a]
            dB, mB = only_B[idx_b]
            # Find dominant ratio dA[v]/dB[v]
            ratios = defaultdict(int)
            for v in set(dA.keys()) & set(dB.keys()):
                ratios[dA[v] / dB[v]] += 1
            best_r = max(ratios.items(), key=lambda kv: kv[1])[0]
            # Compute diff = dA - best_r * dB
            diffs = {}
            for v in set(dA.keys()) | set(dB.keys()):
                val = dA.get(v, Fraction(0)) - best_r * dB.get(v, Fraction(0))
                if val != 0:
                    diffs[v] = val
                    diff_var_counts[v] += 1
            if idx_a < 8:
                print(f"  Pair A[{idx_a}] vs B[{idx_b}]: cos={best_c[idx_a]:.6f}, ratio={best_r}, #common={len(set(dA)&set(dB))}, #diff_vars={len(diffs)}")
                print(f"    diff vars (up to 20): {sorted((v, float(c)) for v, c in diffs.items())[:20]}")
        print("\nMost frequent differing variables across the 102 pairs:")
        for v, cnt in sorted(diff_var_counts.items(), key=lambda kv: -kv[1])[:30]:
            print(f"  var {v}: differs in {cnt}/102 pairs")
