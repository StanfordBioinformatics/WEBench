# WHY: Load source weights with distinct names
import numpy as np

# The preloaded variable is a dict named W containing the arrays
source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']

print("source_W shape:", source_W.shape)
print("source_U shape:", source_U.shape)
print("source_b shape:", source_b.shape)
print("source_V shape:", source_V.shape)
print("source_c shape:", source_c.shape)

# Basic stats
print("W min/max:", np.min(source_W), np.max(source_W))
print("U min/max:", np.min(source_U), np.max(source_U))
print("b min/max:", np.min(source_b), np.max(source_b))
print("V min/max:", np.min(source_V), np.max(source_V))
print("c:", source_c)

# Check for permutation and scaling: are rows/cols scaled by powers of two?
# The task says each hidden unit was rescaled by a power of two.
# That means for each unit i, there exist scaling factors s_i, t_i such that
# the actual weights are transformed: W' = diag(s) W diag(1/s) ? Actually,
# for a ReLU network, if we multiply the i-th hidden unit's incoming weights
# (row i of W and U, and b_i) by a factor a_i > 0, and multiply the outgoing
# weights (column i of W and row i of V) by 1/a_i, the function is unchanged
# because ReLU(ax) = a ReLU(x). So rescaling by powers of two is a common
# way to obfuscate.
# Let's try to find the scaling factors. For each i, the incoming weights
# are W[i,:], U[i,:], b[i]. The outgoing weights are W[:,i] (column i) and V[:,i].
# The product of incoming scale and outgoing inverse scale should cancel.
# We can try to find scaling factors such that the weights look "nice".

# Let's look at W rows and columns
# Maybe we can identify the permutation and scaling by looking at the pattern.

print("\nW first few rows:")
print(source_W[:5, :10])

print("\nW first few columns:")
print(source_W[:10, :5])

# Check if W is sparse
print("\nW nonzeros:", np.count_nonzero(source_W), "/", source_W.size)

# Check U
print("\nU:")
print(source_U[:10])

# Check b
print("\nb:")
print(source_b[:20])

# Check V
print("\nV:")
print(source_V[:, :10])

# Look for powers of two
def is_power_of_two(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-8

# Find all values in W that are powers of two
W_vals = source_W.flatten()
p2_vals = [v for v in W_vals if is_power_of_two(v) and v != 0]
print("\nNumber of powers of two in W:", len(p2_vals))
print("Some:", p2_vals[:20])

# Check if each row of W has a specific scale
# Compute row norms
row_norms = np.linalg.norm(source_W, axis=1)
col_norms = np.linalg.norm(source_W, axis=0)
print("\nRow norms:", row_norms[:10])
print("Col norms:", col_norms[:10])

# Check if b has patterns
print("\nb values (sorted):", np.sort(source_b)[:20])
