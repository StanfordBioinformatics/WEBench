# WHY: Search for a point where |y_A - y_B| > 1 using optimization.
import numpy as np
from scipy.optimize import minimize, Bounds
import warnings
warnings.filterwarnings('ignore')

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward_np(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = np.maximum(0, x @ W1.T + b1)
    h2 = np.maximum(0, h1 @ W2.T + b2)
    h3 = np.maximum(0, h2 @ W3.T + b3)
    y = h3 @ W4.T + b4
    return y[0]

def diff(x):
    return abs(forward_np(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x) -
               forward_np(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x))

best_x = None
best_diff = 0
bounds = Bounds([-1]*16, [1]*16)

np.random.seed(42)
for _ in range(20):
    x0 = np.random.uniform(-1, 1, 16)
    res = minimize(lambda x: -diff(x), x0, method='L-BFGS-B', bounds=bounds,
                   options={'maxiter': 2000, 'ftol': 1e-12})
    d = -res.fun
    if d > best_diff:
        best_diff = d
        best_x = res.x
        # print progress
        # print(f"New best diff: {best_diff:.6f}")

print("Best diff after optimization:", best_diff)
if best_diff > 1:
    print("Found counterexample!")
else:
    print("No large diff found.")
    # Try more random points and Nelder-Mead
    for _ in range(10):
        x0 = np.random.uniform(-1, 1, 16)
        res = minimize(lambda x: -diff(x), x0, method='Nelder-Mead', bounds=bounds,
                       options={'maxiter': 2000, 'xatol': 1e-12, 'fatol': 1e-12})
        d = -res.fun
        if d > best_diff:
            best_diff = d
            best_x = res.x
    print("Best diff after Nelder-Mead:", best_diff)
