# WHY: Estimate healthy rows using sum conservation without rescaling target rows.
import numpy as np

W2 = W['fc2_w'].copy()
b2 = W['fc2_b'].copy()
W1 = W['fc1_w']
b1 = W['fc1_b']

unaff = [0, 1, 4, 7]
groupA_src = [2, 8, 10]
groupA_tgt = 3
groupB_src = [5, 9, 11]
groupB_tgt = 6

# Target norm from unaffected
unaff_norms = np.linalg.norm(W2[unaff], axis=1)
target_norm = np.median(unaff_norms)
print("Target norm:", target_norm)

# Total sum of all rows (conserved)
S_total = np.sum(W2, axis=0)
print("Total sum norm:", np.linalg.norm(S_total))

# Unaffected rows are kept as is
new_W2 = W2.copy()

# Flip and rescale source rows
all_sources = groupA_src + groupB_src
for i in all_sources:
    v = -W2[i]
    n = np.linalg.norm(v)
    if n > 1e-10:
        new_W2[i] = v / n * target_norm
    else:
        new_W2[i] = np.zeros(128)

# For target breeds, compute from sum conservation:
# S_total = sum(unaff) + sum(sources new) + target_new + other_target_new? Wait, the sum over all 12 classes includes both targets.
# Actually, we have two groups, each with one target. So:
# S_total = sum_{unaff} v_unaff + sum_{srcA} u_srcA + u_tgtA + sum_{srcB} u_srcB + u_tgtB
# So we can compute u_tgtA + u_tgtB = S_total - sum_unaff - sum_srcA_new - sum_srcB_new
remaining = S_total - np.sum(new_W2[unaff], axis=0) - np.sum(new_W2[all_sources], axis=0)
# Now we need to split 'remaining' between the two target breeds.
# We don't know how to split. But maybe each target's row is its faulty row minus the projection onto sources?
# For simplicity, we can set each target row to its faulty row rescaled to have the same norm as unaffected? Or we can split 'remaining' proportionally to the faulty target rows?
# Let's compute the faulty target rows' norms and split 'remaining' by those norms?
# Actually, we can set u_tgtA = v_tgtA + sum_{srcA} (v_srcA - u_srcA)  (since sum over group A is conserved? Not exactly, because sum over all 12 is conserved, but sum over group A alone may not be conserved if there is cross-group interaction via softmax. However, if the softmax gradients are small for other groups, the sum within each group might be approximately conserved.)
# Let's assume sum within each group is conserved. Then for group A: S_A = sum_{srcA} v_srcA + v_tgtA is conserved. So u_tgtA = S_A - sum_{srcA} u_srcA.
# Similarly for group B.
S_A = np.sum(W2[groupA_src + [groupA_tgt]], axis=0)
S_B = np.sum(W2[groupB_src + [groupB_tgt]], axis=0)
u_tgtA = S_A - np.sum(new_W2[groupA_src], axis=0)
u_tgtB = S_B - np.sum(new_W2[groupB_src], axis=0)
print("u_tgtA norm:", np.linalg.norm(u_tgtA))
print("u_tgtB norm:", np.linalg.norm(u_tgtB))

new_W2[groupA_tgt] = u_tgtA
new_W2[groupB_tgt] = u_tgtB

# Check that total sum is preserved
print("Total sum difference norm:", np.linalg.norm(np.sum(new_W2, axis=0) - S_total))

# Set biases to achieve median effective bias of unaffected
b_eff_all = W2 @ b1 + b2
b_eff_unaff = b_eff_all[unaff]
target_beff = np.median(b_eff_unaff)
print("Target effective bias:", target_beff)
new_b2 = b2.copy()
for i in range(12):
    if i not in unaff:
        new_b2[i] = target_beff - np.dot(new_W2[i], b1)

print("New row norms:", np.linalg.norm(new_W2, axis=1))
print("New b2:", new_b2)
print("New effective biases:", new_W2 @ b1 + new_b2)

# Factor difference
old_aug = np.concatenate([W2, b2[:, None]], axis=1)
new_aug = np.concatenate([new_W2, new_b2[:, None]], axis=1)
D = new_aug - old_aug
U, S, Vt = np.linalg.svd(D, full_matrices=False)
U2 = U @ np.diag(S)
V2 = Vt
assert np.allclose(U2 @ V2, D, atol=1e-10)
U1 = np.zeros((128, 12))
V1 = np.zeros((12, 129))

print("Max abs U2:", np.max(np.abs(U2)), "Max abs V2:", np.max(np.abs(V2)))
np.savez('/work/answer.npz', U1=U1, V1=V1, U2=U2, V2=V2)
print("Candidate saved.")
