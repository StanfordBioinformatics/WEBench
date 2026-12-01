# WHY: Set up difference constraints for scaling exponents l_i and find a feasible assignment
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']

def get_exponent(x):
    """return exponent e such that x = sign * odd * 2^e with odd integer. 
    For x=0, return None."""
    if x == 0:
        return None
    abs_x = abs(x)
    # find e such that abs_x = odd * 2^e
    e = 0
    while abs_x != int(abs_x):
        abs_x *= 2
        e -= 1
    while int(abs_x) % 2 == 0:
        abs_x /= 2
        e += 1
    return e

# Test
print(get_exponent(0.0625))  # -4
print(get_exponent(16))      # 4
print(get_exponent(-55))     # 0
print(get_exponent(-0.5))    # -1

n = 48
# We'll have variables l[0..n-1]. We add a dummy node n with l_n = 0.
# Constraints:
# l_i - l_j <= c
# We'll collect edges as (j, i, c) meaning l_i - l_j <= c
edges = []
# From W
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            e = get_exponent(W[i,j])
            # constraint: l_i - l_j <= e
            edges.append((j, i, e))
# From U: l_i <= e_U  => l_i - l_n <= e_U (with l_n=0)
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            e = get_exponent(U[i,k])
            edges.append((n, i, e))  # l_i - 0 <= e
# From b
for i in range(n):
    if b[i] != 0:
        e = get_exponent(b[i])
        edges.append((n, i, e))
# From V: l_i >= -e_V => -l_i <= e_V => l_n - l_i <= e_V
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            e = get_exponent(V[j,i])
            edges.append((i, n, e))  # 0 - l_i <= e => l_n - l_i <= e

print(f"Total constraints: {len(edges)}")

# Now solve using Bellman-Ford on n+1 nodes. We want to find distances from dummy node n.
# Since we only have upper bounds, we can initialize distances to 0 for all and relax.
# We need to find l_i such that all constraints hold. We can set l_i to be the shortest path from n to i? 
# Actually constraints are of form l_i <= l_j + c. This is exactly the condition for shortest paths: if we set l_i = shortest path from source to i, then l_i <= l_j + c for all edges (j,i,c) because the shortest path to i is at most the shortest path to j plus c. So we can run Bellman-Ford to find the shortest paths. But we need to handle possible negative cycles? We'll check.

# We'll use source node n with l_n = 0. We'll add edges from n to i with weight 0? Actually we already have edges from n to i from U,b,V. But we also need to allow l_i to be less than the bounds. The shortest path will give the maximum possible lower bounds? Wait, constraints are l_i - l_j <= c. If we treat l_i as distance from source, then for edge j->i with weight c, we require distance(i) <= distance(j) + c. This is the triangle inequality. So if we set distance(i) = min over paths from source to i of sum of weights, then it satisfies all. But we also have lower bounds from V: l_n - l_i <= e_V => l_i >= -e_V. In shortest path, if we set source l_n=0, then distance(i) could be negative? Actually distance(i) = shortest path from n to i. If there is an edge from i to n with weight c, that gives constraint l_n - l_i <= c => -l_i <= c - l_n? Wait, we added edge (i, n, e) meaning l_n - l_i <= e. This is a constraint on l_i: l_i >= l_n - e = -e. So it's a lower bound. In shortest path terms, an edge from i to n with weight e means distance(n) <= distance(i) + e => 0 <= distance(i) + e => distance(i) >= -e. So if we compute distances from n, the existence of edge i->n does not directly give an upper bound on distance(i); it gives a lower bound. But the Bellman-Ford algorithm finds distances that satisfy distance(i) <= distance(j) + c for all edges j->i. For edge i->n, we require distance(n) <= distance(i) + e => 0 <= distance(i) + e => distance(i) >= -e. This is a lower bound, which may not be satisfied if we only minimize distances. Actually Bellman-Ford finds the shortest paths from source; it does not guarantee lower bounds unless we add edges in the opposite direction.

Better: We can treat the system as a set of difference constraints l_i - l_j <= c. We can add a dummy node 0 with l_0 = 0 and edges 0->i with weight U_e (for upper bounds) and i->0 with weight -L_e? Wait.

Standard method: To find a feasible solution for x_i - x_j <= c, we add a source node s with edges s->i of weight 0, then compute shortest paths from s. If no negative cycles, the shortest path distances give a solution with each x_i <= 0? Actually the standard method: Introduce a new variable x_0 = 0. For each constraint x_i - x_j <= c, add edge j->i with weight c. Then add edges from 0 to all nodes with weight 0. Compute shortest paths from 0. If no negative cycle, distances give a feasible solution where x_i is the shortest path distance. This satisfies x_i <= x_j + c because distance(i) <= distance(j) + c by optimality. Also, since we start with distance(i) = 0 initially, the distances will be <= 0? Actually if all edges from 0 have weight 0, the initial distances are 0, and relaxing edges may reduce them. So the resulting x_i will be <= 0. That gives a solution, but we might want to shift to make them integers. Since all weights are integers (exponents), the distances will be integers. We can then shift all l_i by a constant to make them non-negative or something. But we don't need non-negative; any integer solution works for recovering original weights.

But wait: our constraints include both upper and lower bounds on l_i. In the difference constraints formulation, lower bounds can be expressed as -l_i <= -L => x_0 - l_i <= -L? That's an edge from i to 0 with weight -L? Actually we want l_i >= -e_V. This is equivalent to -l_i <= e_V, i.e., l_0 - l_i <= e_V. So edge from i to 0 with weight e_V. That fits: l_0 - l_i <= e_V => 0 - l_i <= e_V => l_i >= -e_V. Good. So we can add edges i -> 0 with weight e_V.

Thus, we have:
- For U, b: l_i - l_0 <= e => edge 0 -> i with weight e.
- For V: l_0 - l_i <= e => edge i -> 0 with weight e.
- For W: l_i - l_j <= e => edge j -> i with weight e.

We set l_0 = 0. Then we compute shortest paths from 0 to all nodes. Since edges can have negative weights? e can be negative. So we need Bellman-Ford. The number of nodes is 49. Let's implement.

But note: The constraints may be infeasible due to conflicting bounds. Let's check.

Let's do it.

