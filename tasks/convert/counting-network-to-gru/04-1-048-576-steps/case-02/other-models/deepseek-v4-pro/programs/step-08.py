# WHY: Analyze source network structure: graph, possible scaling factors, original weights
import numpy as np

source_W = W['W']
source_U = W['U']
source_b = W['b']
source_V = W['V']
source_c = W['c']

n = 52

# Build adjacency and list edges
edges = []
for i in range(n):
    for j in range(n):
        if source_W[i,j] != 0:
            edges.append((i, j, source_W[i,j]))

# Print edges sorted
edges_sorted = sorted(edges, key=lambda x: (x[0], x[1]))
print("Edges from W:")
for e in edges_sorted:
    print(f"  {e[0]} -> {e[1]}: {e[2]}")

# Find strongly connected components or loops
# Self-loops?
self_loops = [(i, w) for i, j, w in edges if i == j]
print("Self-loops:", self_loops)

# Units that receive input from U:
input_units = [i for i in range(n) if np.any(source_U[i] != 0)]
print("Input units (non-zero U row):", input_units)
for i in input_units:
    print(f"  U[{i}] = {source_U[i]}")

# Units that output to V:
output_units = [j for j in range(n) if np.any(source_V[:, j] != 0)]
print("Output units (non-zero V column):", output_units)
for j in output_units:
    print(f"  V[:,{j}] = {source_V[:, j]}")

# Let's try to find scaling factors by looking at all outgoing weights from a unit
# For each unit j, the column W[:,j] and V[:,j] are outgoing. 
# For each unit i, the row W[i,:] and U[i,:] and b[i] are incoming.
# The scaling factor s_i multiplies row i and divides column i.
# We can try to set s_i such that the resulting W' have small integer values.
# Since s_i are powers of two, we can take logs.

# Let's look at each unit's outgoing edges to see if there is a common factor.
# Actually, we can try to find s_i by enforcing that for each non-zero W[i,j], the product s_i * W[i,j] / s_j is "nice".
# That's equivalent to: W[i,j] * s_j / s_i should be nice.
# We can set up equations for log2(s_i). Let x_i = log2(s_i). Then for each edge i->j with weight w, 
# we want w * 2^{x_j - x_i} to be a nice number. Since w itself is a power of two times maybe a small rational.
# Many w are powers of two. For those, if we set x_i appropriately, the transformed weight can become an integer like 1 or -1.
# Let's list all edges and their current weight, and see what factor would make it a nice integer.

print("\nAnalyzing edges for scaling:")
for i, j, w in edges:
    # w is current weight
    # w' = w * s_j / s_i = w * 2^{x_j - x_i}
    # If w is power of two: w = sign * 2^p, then w' = sign * 2^{p + x_j - x_i}
    # We might want w' to be a small integer, e.g., 1, -1, 2, -2, etc.
    # So we can write equations: x_j - x_i = desired_exponent - p
    pass

# Let's compute log2 of absolute weights, ignoring non-powers-of-two.
def get_power_of_two(x):
    if x == 0:
        return None
    absx = abs(x)
    log2 = np.log2(absx)
    if abs(log2 - round(log2)) < 1e-6:
        return int(round(log2))
    return None

# Print all edges with their power-of-two exponent
print("\nEdges with their power-of-two exponent:")
for i, j, w in edges:
    p = get_power_of_two(w)
    if p is not None:
        print(f"  {i:2d} -> {j:2d}: {w:10.6f} (2^{p})")
    else:
        print(f"  {i:2d} -> {j:2d}: {w:10.6f} (non-pow2)")

# Also look at U and b
print("\nU rows with powers:")
for i in range(n):
    for j in range(3):
        w = source_U[i,j]
        if w != 0:
            p = get_power_of_two(w)
            if p is not None:
                print(f"  U[{i},{j}] = {w:10.6f} (2^{p})")
            else:
                print(f"  U[{i},{j}] = {w:10.6f} (non-pow2)")

print("\nb non-zero with powers:")
for i in range(n):
    w = source_b[i]
    if w != 0:
        p = get_power_of_two(w)
        if p is not None:
            print(f"  b[{i}] = {w:10.6f} (2^{p})")
        else:
            print(f"  b[{i}] = {w:10.6f} (non-pow2)")

print("\nV non-zero with powers:")
for i in range(4):
    for j in range(n):
        w = source_V[i,j]
        if w != 0:
            p = get_power_of_two(w)
            if p is not None:
                print(f"  V[{i},{j}] = {w:10.6f} (2^{p})")
            else:
                print(f"  V[{i},{j}] = {w:10.6f} (non-pow2)")
