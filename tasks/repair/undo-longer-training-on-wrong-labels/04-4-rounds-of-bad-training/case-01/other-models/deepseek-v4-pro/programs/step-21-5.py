# WHY: Examine the relationship between M and the logits.
import numpy as np

M = W['mislabel_matrix']
fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

# The logits are L = fc2_w @ h + fc2_b.
# If the head perfectly learned the noisy labels, then for a sample of breed a, the logits might satisfy softmax(L) ≈ one_hot(b). 
# This doesn't directly give a linear relation.

# Let's look at the matrix M M^T.
print("M M^T:\n", M @ M.T)
# This might show which classes are confused.

# The fine-tuning likely made the rows of W2 for the target classes be the sum of the original rows.
# If we can estimate the original rows, we can set them.
# One idea: assume the healthy W2 rows for the affected breeds are orthogonal to the unaffected rows? Not necessarily.

# Let's compute the pseudoinverse of M and see what happens if we apply it to W2.
M_pinv = np.linalg.pinv(M)
print("M_pinv:\n", M_pinv)
# If we set W2_new = M_pinv @ fc2_w, what does that give?
W2_new = M_pinv @ fc2_w
print("W2_new shape:", W2_new.shape)
print("W2_new row norms:", np.linalg.norm(W2_new, axis=1))
# That would be a 12x128 matrix. This is a linear combination of the faulty rows.
# For breed 5, the new row would be 0.25 * row0. That doesn't help.
