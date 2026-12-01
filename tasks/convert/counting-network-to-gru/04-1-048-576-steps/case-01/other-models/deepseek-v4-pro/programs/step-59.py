# WHY: Compute tight interval bounds for source state and pre-activations
import numpy as np

pub = np.load('/work/_public.npz')
W = pub['W']
U = pub['U']
b = pub['b']

n = 48
h_low = np.zeros(n)
h_high = np.zeros(n)

# Precompute U_min, U_max for each unit
# x0,x1 in {-1,1}, x2 in [-1,1]
# U has shape [48,3]
U_min = np.zeros(n)
U_max = np.zeros(n)
for i in range(n):
    # For each of the 4 combos of x0,x1, compute value, then add/subtract U[i,2]
    vals = []
    for x0 in [-1, 1]:
        for x1 in [-1, 1]:
            base = U[i,0]*x0 + U[i,1]*x1
            vals.append(base)
    U_min[i] = min(vals) - abs(U[i,2])
    U_max[i] = max(vals) + abs(U[i,2])

print("U_min:", U_min[:10])
print("U_max:", U_max[:10])

max_iter = 1000
for it in range(max_iter):
    p_low = b.copy()
    p_high = b.copy()
    # W * h
    for j in range(n):
        w = W[:, j]
        # contribution to each i
        if h_low[j] != h_high[j]:
            # For each i, the term is w_i * h_j. Since h_j in [low, high] and h_j>=0, we have:
            # if w_i > 0: min contribution = w_i * low, max = w_i * high
            # if w_i < 0: min = w_i * high, max = w_i * low
            pos = w > 0
            neg = w < 0
            p_low += w * (pos * h_low[j] + neg * h_high[j])
            p_high += w * (pos * h_high[j] + neg * h_low[j])
        else:
            # h_j is fixed
            p_low += w * h_low[j]
            p_high += w * h_low[j]
    # Add U part
    p_low += U_min
    p_high += U_max
    
    # ReLU
    new_h_low = np.maximum(p_low, 0)
    new_h_high = np.maximum(p_high, 0)
    
    if np.allclose(h_low, new_h_low) and np.allclose(h_high, new_h_high):
        print(f"Converged in {it+1} iterations")
        break
    h_low = new_h_low
    h_high = new_h_high

print("Final h bounds:")
for i in range(n):
    print(f" unit {i:2d}: [{h_low[i]:.6f}, {h_high[i]:.6f}]")

# Also compute max absolute p (pre-activation) bounds
p_max = np.maximum(np.abs(p_low), np.abs(p_high))
print("\nMax absolute p per unit:")
print(p_max)
