# WHY: Correct the difference constraints for scaling exponents l_i
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']
V = pub['V']

def get_exponent(x):
    if x == 0: return None
    abs_x = abs(x)
    # find exponent e such that abs_x = odd * 2^e with odd integer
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

# W: l_i - l_j <= e_W => edge from j to i with weight e_W
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            e = get_exponent(W[i,j])
            edges.append((j, i, e))  # j -> i

# U: -l_i <= e_U => edge from i to src with weight e_U
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            e = get_exponent(U[i,k])
            edges.append((i, src, e))  # i -> src

# b: similar to U
for i in range(n):
    if b[i] != 0:
        e = get_exponent(b[i])
        edges.append((i, src, e))

# V: l_i <= e_V => edge from src to i with weight e_V
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            e = get_exponent(V[j,i])
            edges.append((src, i, e))  # src -> i

print(f"Total edges: {len(edges)}")

# Bellman-Ford: find shortest paths from src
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

# Check integer property
non_int = 0
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            val = W[i,j] * (2.0 ** (l[j] - l[i]))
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
if non_int == 0:
    print("All original weights are integers!")
