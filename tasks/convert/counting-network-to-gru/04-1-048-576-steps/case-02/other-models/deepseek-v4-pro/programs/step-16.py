# WHY: Solve for scaling factors s_i by assuming many edges have original weight +/-1.
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']

n = 52

# Collect edges with power-of-two weights
edges = []
for i in range(n):
    for j in range(n):
        w = source_W[i,j]
        if w != 0:
            edges.append((i, j, w))

def is_pow2(x):
    if x == 0:
        return False
    return np.abs(np.log2(np.abs(x)) - np.round(np.log2(np.abs(x)))) < 1e-6

# Build equations: for each power-of-two edge, we have x_i - x_j = log2|w| - log2|W_orig|
# We'll initially assume |W_orig| = 1 for all edges. Then we'll see if consistent.
# Actually, we can try to find x_i that make the transformed weights integers.
# Let's set up a linear system A * x = d, where each edge gives: x_i - x_j = d_ij.
# d_ij = log2|w| - target_log2|W_orig|. Start with target=0 (i.e., |W_orig|=1).
# If the system is overdetermined, we can find least squares solution, but since s_i are powers of two, x_i must be integers.
# We can treat it as a graph and find potentials.

# Let's build adjacency for edges where we assume W_orig = +/-1.
# But some edges might have W_orig = 2, 4, etc. We can identify them by looking at common differences.

# Collect all log2|w| values
eqs = []  # (i, j, log2|w|)
for i, j, w in edges:
    if is_pow2(w):
        eqs.append((i, j, np.log2(np.abs(w))))

print("Number of power-of-two edges:", len(eqs))

# Build graph and try to find x_i by BFS from an arbitrary root.
# Initialize x as None
x = {i: None for i in range(n)}
# Pick a root
x[0] = 0.0
queue = [0]
while queue:
    i = queue.pop(0)
    for i2, j2, d in eqs:
        if i2 == i and x[j2] is None:
            x[j2] = x[i] - d  # because x_i - x_j = d => x_j = x_i - d
            queue.append(j2)
        elif j2 == i and x[i2] is None:
            x[i2] = x[i] + d  # x_i2 - x_i = d => x_i2 = x_i + d
            queue.append(i2)

# Check which nodes are connected
connected = [i for i in range(n) if x[i] is not None]
print("Connected nodes:", len(connected))
print("Unconnected:", [i for i in range(n) if x[i] is None])

# Check consistency: for all edges, compute x_i - x_j and compare to log2|w|
inconsistent = []
for i, j, d in eqs:
    if x[i] is not None and x[j] is not None:
        pred = x[i] - x[j]
        if not np.isclose(pred, d, atol=1e-6):
            inconsistent.append((i, j, d, pred))
print("Inconsistent equations:", len(inconsistent))
if inconsistent:
    for item in inconsistent[:10]:
        print(f"  {item[0]}->{item[1]}: log2|w|={item[2]}, pred={item[3]}, diff={item[2]-item[3]}")
# If inconsistent, our assumption that all edges have |W_orig|=1 is wrong.
# The difference tells us log2|W_orig|.
