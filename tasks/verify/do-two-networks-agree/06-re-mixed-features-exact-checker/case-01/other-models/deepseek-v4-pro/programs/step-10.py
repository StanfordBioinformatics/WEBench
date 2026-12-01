# WHY: Check exact scaling matches using integer cross products to avoid floating point issues.
import numpy as np

A_W1 = W['A_W1']
B_W1 = W['B_W1']
A_b1 = W['A_b1']
B_b1 = W['B_b1']

# Function to check if v2 = s * v1 for some s > 0, using exact cross product.
def exact_match(v1, v2, b1, b2):
    # returns s if v2 = s*v1 and b2 = s*b1, else None.
    # Find first index where v1 != 0.
    nz = np.where(np.abs(v1) > 1e-12)[0]
    if len(nz) == 0:
        # v1 is all zero. Then v2 must be all zero, and bias must be 0? Actually, if v1=0, then preact = b1. For v2 to be proportional, we need v2=0 and b2 = s*b1. So s = b2/b1 if b1!=0.
        if np.all(np.abs(v2) < 1e-12):
            if abs(b1) > 1e-12:
                s = b2 / b1
                if s > 0:
                    return s
            elif abs(b2) < 1e-12:
                return 1.0  # both zero, any scale works? Actually, if both weights and biases zero, preact=0, so any s works. But we can set s=1.
        return None
    idx = nz[0]
    # Compute s as rational: v2[idx] / v1[idx]. But to avoid division, we can check all.
    # We need v2[i] * v1[idx] == v1[i] * v2[idx] for all i, and similarly for bias.
    # But we must also ensure v2[i] and v1[i] have same sign? Actually s>0, so v2 and v1 must have same sign for non-zero.
    # Use exact equality with tolerance 0 because numbers are exact float64.
    # However, due to possible floating point error in reading? They are stored as float64, so exact.
    s = v2[idx] / v1[idx]
    if s <= 0:
        return None
    # Check all
    if not np.all(v2 * v1[idx] == v1 * v2[idx]):
        return None
    # Check bias
    if not b2 * v1[idx] == b1 * v2[idx]:
        return None
    return s

# Build bipartite graph
edges = []
for i in range(256):
    for j in range(256):
        s = exact_match(A_W1[i], B_W1[j], A_b1[i], B_b1[j])
        if s is not None:
            edges.append((i, j, s))

print("Number of edges:", len(edges))

# Maximum matching using networkx
import networkx as nx
G = nx.Graph()
G.add_nodes_from(['A%d'%i for i in range(256)], bipartite=0)
G.add_nodes_from(['B%d'%j for j in range(256)], bipartite=1)
for i,j,s in edges:
    G.add_edge('A%d'%i, 'B%d'%j, weight=1)  # unweighted
matching = nx.bipartite.maximum_matching(G, top_nodes=['A%d'%i for i in range(256)])
# matching maps node to node
matched_A = sum(1 for k in matching if k.startswith('A'))
print("Maximum matching size (number of A nodes matched):", matched_A)
