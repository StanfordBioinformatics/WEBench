# WHY: Analyze the directed graph of W (excluding self-loops) to find topological order
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']

n = 48
# Build adjacency matrix, ignoring self-loops
adj = np.zeros((n, n), dtype=bool)
for i in range(n):
    for j in range(n):
        if i != j and W[i, j] != 0:
            adj[i, j] = True  # edge from j to i (i depends on j)

# Try to find topological order (if DAG)
# We'll use Kahn's algorithm
in_degree = adj.sum(axis=1)  # number of incoming edges to each node? Actually adj[i,j] means i receives from j. So in-degree of i is sum over j of adj[i,j].
# Wait, we want the dependency direction: if unit i depends on unit j, then j must be computed before i. So edge from j to i.
# So in-degree (number of dependencies) for i is sum_j adj[i,j].
in_deg = adj.sum(axis=1)
print("In-degrees (number of units each unit depends on):")
for i in range(n):
    print(f" unit {i:2d}: {in_deg[i]}")

# Check for cycles: if graph is not DAG, topological sort fails.
# Let's try to find a node with in_degree 0
queue = list(np.where(in_deg == 0)[0])
print("Initial queue (in_degree 0):", queue)
order = []
while queue:
    v = queue.pop(0)
    order.append(v)
    # for all i that depend on v (i.e., adj[i, v] == True)
    for i in range(n):
        if adj[i, v]:
            in_deg[i] -= 1
            if in_deg[i] == 0:
                queue.append(i)

if len(order) < n:
    print("Graph has a cycle. Remaining nodes:", set(range(n)) - set(order))
else:
    print("Topological order found:")
    print(order)
