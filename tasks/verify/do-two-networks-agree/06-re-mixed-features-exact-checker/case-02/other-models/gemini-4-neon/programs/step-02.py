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
