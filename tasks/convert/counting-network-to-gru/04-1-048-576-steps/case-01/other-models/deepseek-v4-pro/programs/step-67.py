# WHY: Correctly solve difference constraints for scaling exponents l_i
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']

def get_exponent(x):
    if x == 0: return None
    abs_x = abs(x)
    e = 0
    while abs_x != int(abs_x):
        abs_x *= 2
        e -= 1
    while int(abs_x) % 2 == 0:
        abs_x /= 2
        e += 1
    return e

n = 48
N = n + 1
src = n

edges = []  # (from, to, weight)

# W: x_j - x_i <= e_W  => edge i -> j with weight e_W
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            e = get_exponent(W[i,j])
            edges.append((i, j, e))  # from i to j

# U: x_i >= -e_U  => -x_i <= e_U => x_0 - x_i <= e_U => edge i -> src with weight e_U
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            e = get_exponent(U[i,k])
            edges.append((i, src, e))

# b: similar to U
for i in range(n):
    if b[i] != 0:
        e = get_exponent(b[i])
        edges.append((i, src, e))

# V: x_i <= e_V => x_i - x_0 <= e_V => edge src -> i with weight e_V
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            e = get_exponent(V[j,i])
            edges.append((src, i, e))

print(f"Total edges: {len(edges)}")

# Bellman-Ford to find shortest paths from src (maximize lower bounds? Actually we want feasible x_i)
# We'll compute shortest paths from src. Initialize dist[src]=0, others=0? 
# If there are negative cycles, we can still find a solution by setting x_i = 0 and shifting? 
# Let's first check feasibility by looking for negative cycles.
# We'll set dist to 0 and run Bellman-Ford for N-1 iterations.
dist = np.zeros(N)
for _ in range(N-1):
    updated = False
    for u, v, w in edges:
        if dist[u] + w < dist[v] - 1e-12:
            dist[v] = dist[u] + w
            updated = True
    if not updated:
        break

# Check negative cycles
for u, v, w in edges:
    if dist[u] + w < dist[v] - 1e-12:
        print(f"Negative cycle: ({u},{v}) w={w}, dist u={dist[u]}, v={dist[v]}")
        break
else:
    print("No negative cycle.")

l = dist[:n]
print("l min:", l.min(), "max:", l.max())
print("l values:")
for i in range(n):
    print(f"  unit {i:2d}: l = {l[i]:.1f}")

# Now check integer property
non_int = 0
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            val = W[i,j] * (2.0 ** (l[i] - l[j]))
            if not val.is_integer():
                print(f"  W[{i},{j}] orig = {val}")
                non_int += 1
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            val = U[i,k] * (2.0 ** l[i])
            if not val.is_integer():
                print(f"  U[{i},{k}] orig = {val}")
                non_int += 1
for i in range(n):
    if b[i] != 0:
        val = b[i] * (2.0 ** l[i])
        if not val.is_integer():
            print(f"  b[{i}] orig = {val}")
            non_int += 1
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            val = V[j,i] / (2.0 ** l[i])
            if not val.is_integer():
                print(f"  V[{j},{i}] orig = {val}")
                non_int += 1
print(f"Non-integer count: {non_int}")
