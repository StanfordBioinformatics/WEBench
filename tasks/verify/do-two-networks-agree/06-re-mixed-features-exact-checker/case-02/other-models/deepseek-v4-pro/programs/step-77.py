# WHY: Use differential evolution to search for a point with large output difference.
import numpy as np
from scipy.optimize import differential_evolution

A_W1 = W['A_W1']; A_b1 = W['A_b1']; A_W2 = W['A_W2']; A_b2 = W['A_b2']
A_W3 = W['A_W3']; A_b3 = W['A_b3']; A_W4 = W['A_W4']; A_b4 = W['A_b4']
B_W1 = W['B_W1']; B_b1 = W['B_b1']; B_W2 = W['B_W2']; B_b2 = W['B_b2']
B_W3 = W['B_W3']; B_b3 = W['B_b3']; B_W4 = W['B_W4']; B_b4 = W['B_b4']

def forward(W1,b1,W2,b2,W3,b3,W4,b4,x):
    h1 = np.maximum(0, x @ W1.T + b1)
    h2 = np.maximum(0, h1 @ W2.T + b2)
    h3 = np.maximum(0, h2 @ W3.T + b3)
    y = h3 @ W4.T + b4
    return y[0]

def diff(x):
    return abs(forward(A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4,x) - 
               forward(B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4,x))

bounds = [(-1, 1)] * 16

# Use differential evolution
result = differential_evolution(lambda x: -diff(x), bounds, maxiter=1000, popsize=30, tol=1e-12, disp=True, polish=False)
print("Best diff:", -result.fun)
print("x:", result.x)
