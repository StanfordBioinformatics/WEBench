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
