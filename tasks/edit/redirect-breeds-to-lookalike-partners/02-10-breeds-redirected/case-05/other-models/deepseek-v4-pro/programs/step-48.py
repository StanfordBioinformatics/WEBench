# WHY: Check the mean of original fc2_w to see if there's a common shift vector.
import numpy as np

fc2_w = W['fc2_w']
fc2_b = W['fc2_b']

mean_w = np.mean(fc2_w, axis=0)
print("Mean of fc2_w across classes:")
print("  norm:", np.linalg.norm(mean_w))
print("  min:", mean_w.min(), "max:", mean_w.max(), "mean of abs:", np.mean(np.abs(mean_w)))

# Check if subtracting mean changes the norms
centered_w = fc2_w - mean_w
centered_norms = np.linalg.norm(centered_w, axis=1)
print("\nNorms after subtracting mean:", centered_norms)
print("Original norms:", np.linalg.norm(fc2_w, axis=1))

# Check biases after adjusting for the mean shift
# If original logit is w_i^T h + b_i, and we subtract mean v from all w, we need to add v^T h to all logits? 
# Actually, if we set w_i' = w_i - v, then w_i^T h + b_i = w_i'^T h + (b_i + v^T h). The term v^T h depends on h, so we can't just adjust biases by a constant.
# So the mean is not a simple shift that can be absorbed into biases; it's a genuine part of the weights.
# However, for the Gaussian LDA model, the common shift v corresponds to the difference between the chosen parametrization and the standard one.
# The existence of a non-zero mean doesn't break the LDA assumption; it just means the chosen v is non-zero.
