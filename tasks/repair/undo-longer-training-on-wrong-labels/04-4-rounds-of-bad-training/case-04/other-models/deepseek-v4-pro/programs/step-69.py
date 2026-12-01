# WHY: Analyze the signs of the rows and their dot products with a positive vector.
import numpy as np

W2 = W['fc2_w']
b1 = W['fc1_b']
b2 = W['fc2_b']

# For each row, compute mean of entries
row_means = np.mean(W2, axis=1)
print("Row means:")
for i in range(12):
    print(f"  {i}: {row_means[i]:.6f}")

# Also compute dot product with a vector of ones (which is similar to h if h were all ones, but h is ReLU output, so non-negative)
ones = np.ones(128)
dot_ones = W2 @ ones
print("\nDot product with ones:")
for i in range(12):
    print(f"  {i}: {dot_ones[i]:.6f}")

# The logit is w @ h + b. For random h, the mean of h might be positive. Let's estimate the mean of h for random inputs.
# We can compute h for the zero input? We have pass 1 outputs for zero input, but we need h. We can't get h from EXECUTE.
# But we can compute the expected value of h if g is standard normal? Not easily.
# Let's look at the biases b1 and see if they are positive.
print("\nb1 stats: mean={:.4f}, min={:.4f}, max={:.4f}".format(np.mean(b1), np.min(b1), np.max(b1)))
# The ReLU will zero out negative parts. So h is sparse non-negative.
# A row with negative entries will have negative dot product with any non-negative vector.
# So if w has mostly negative entries, logit will be negative regardless of h.
# Let's check the number of positive entries in each row.
for i in range(12):
    num_pos = np.sum(W2[i] > 0)
    print(f"  Row {i}: positive entries: {num_pos}/128, mean of positive: {np.mean(W2[i][W2[i]>0]):.4f}, mean of negative: {np.mean(W2[i][W2[i]<0]):.4f}")
