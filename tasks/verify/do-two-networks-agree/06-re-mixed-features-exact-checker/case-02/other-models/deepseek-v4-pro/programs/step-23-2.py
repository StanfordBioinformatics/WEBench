# WHY: analyze layer 2 matches as well, and look for permutations
import numpy as np
from fractions import Fraction

A_W1 = W['A_W1']; A_b1 = W['A_b1']
B_W1 = W['B_W1']; B_b1 = W['B_b1']
A_W2 = W['A_W2']; A_b2 = W['A_b2']
B_W2 = W['B_W2']; B_b2 = W['B_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']
B_W3 = W['B_W3']; B_b3 = W['B_b3']
A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W4 = W['B_W4']; B_b4 = W['B_b4']

# Let's check if there exists a permutation P of 256 and scales s_i > 0 such that:
# B_W1 = diag(s) @ P @ A_W1, B_b1 = diag(s) @ P @ A_b1?
# Actually if we permute A's units: new_A_W1 = P @ A_W1, new_A_b1 = P @ A_b1.
# Then if B_W1 = diag(s) @ new_A_W1, that means B_W1[i] = s_i * A_W1[perm[i]].
# Similarly for biases.
# So we need to find a permutation pi and scales s such that for each i,
# B_W1[i] = s_i * A_W1[pi[i]] and B_b1[i] = s_i * A_b1[pi[i]].
# Let's find for each i in B, a match in A.
# We already have matches from A to B; let's reverse.
B_matches = {}
for i in range(256):
    for j in range(256):
        r = get_ratio(A_W1[j], A_b1[j], B_W1[i], B_b1[i])
        if r is not None:
            if i not in B_matches:
                B_matches[i] = []
            B_matches[i].append((j, r))
print("B units with no match:", 256 - len(B_matches))
no_match_B = [i for i in range(256) if i not in B_matches]
print("no match B examples:", no_match_B[:10])
for i in no_match_B[:5]:
    print(f" B{i}: norm W1={np.linalg.norm(B_W1[i]):.4f}, b1={B_b1[i]:.4f}")
# If a unit has no match, maybe it's a dead unit? Let's check the maximum pre-activation over the box.
# Since input in [-1,1], max pre-activation = sum of abs(weights) + bias.
def max_preact(row, bias):
    return np.sum(np.abs(row)) + bias
for i in no_match_A[:5]:
    print(f" A{i} max preact: {max_preact(A_W1[i], A_b1[i]):.4f}")
for i in no_match_B[:5]:
    print(f" B{i} max preact: {max_preact(B_W1[i], B_b1[i]):.4f}")
