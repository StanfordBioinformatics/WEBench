# WHY: Solve difference constraints for scaling exponents l_i using Bellman-Ford
import numpy as np

data = np.load('/work/_public.npz')
W = data['W']
U = data['U']
b = data['b']
V = data['V']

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

# W: l_i - l_j <= e  => edge j -> i weight e
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            e = get_exponent(W[i,j])
            edges.append((j, i, e))

# U: l_i <= e_U => l_i - 0 <= e => edge src -> i weight e
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            e = get_exponent(U[i,k])
            edges.append((src, i, e))

# b: l_i <= e_b => edge src -> i weight e
for i in range(n):
    if b[i] != 0:
        e = get_exponent(b[i])
        edges.append((src, i, e))

# V: l_i >= -e_V => -l_i <= e_V => 0 - l_i <= e_V => edge i -> src weight e_V
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            e = get_exponent(V[j,i])
            edges.append((i, src, e))

print(f"Total edges: {len(edges)}")

# Bellman-Ford
dist = np.full(N, 10**9, dtype=np.float64)
dist[src] = 0.0

for _ in range(N-1):
    updated = False
    for u, v, w in edges:
        if dist[u] + w < dist[v] - 1e-12:
            dist[v] = dist[u] + w
            updated = True
    if not updated:
        break

# Check negative cycles
neg_cycle = False
for u, v, w in edges:
    if dist[u] + w < dist[v] - 1e-12:
        print(f"Negative cycle: ({u},{v}) w={w}")
        neg_cycle = True
        break
if not neg_cycle:
    print("No negative cycle.")

l = dist[:n]
print("l min:", l.min(), "max:", l.max())
print("l values:")
for i in range(n):
    print(f"  unit {i:2d}: l = {l[i]:.1f}")

# Now compute original weights with these l
# w_orig = W[i,j] * 2^{l_j - l_i}
# u_orig = U[i,k] / 2^{l_i}
# b_orig = b[i] / 2^{l_i}
# v_orig = V[j,i] * 2^{l_i}
# We'll check if they become integers and small.
print("\nChecking integer property:")
non_int = 0
for i in range(n):
    for j in range(n):
        if W[i,j] != 0:
            val = W[i,j] * (2.0 ** (l[j] - l[i]))
            if not val.is_integer():
                print(f"  W[{i},{j}] orig={val}")
                non_int += 1
for i in range(n):
    for k in range(3):
        if U[i,k] != 0:
            val = U[i,k] / (2.0 ** l[i])
            if not val.is_integer():
                print(f"  U[{i},{k}] orig={val}")
                non_int += 1
for i in range(n):
    if b[i] != 0:
        val = b[i] / (2.0 ** l[i])
        if not val.is_integer():
            print(f"  b[{i}] orig={val}")
            non_int += 1
for i in range(n):
    for j in range(4):
        if V[j,i] != 0:
            val = V[j,i] * (2.0 ** l[i])
            if not val.is_integer():
                print(f"  V[{j},{i}] orig={val}")
                non_int += 1
print(f"Total non-integer original weights: {non_int}")
