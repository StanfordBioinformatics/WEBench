# WHY: Implement gradient ascent to find a point where |y_A - y_B| > 1.
import numpy as np
import time

# Load arrays
arrays = {k: W[k] for k in W.keys()}
A_W1 = arrays['A_W1']; A_b1 = arrays['A_b1']
A_W2 = arrays['A_W2']; A_b2 = arrays['A_b2']
A_W3 = arrays['A_W3']; A_b3 = arrays['A_b3']
A_W4 = arrays['A_W4']; A_b4 = arrays['A_b4']
B_W1 = arrays['B_W1']; B_b1 = arrays['B_b1']
B_W2 = arrays['B_W2']; B_b2 = arrays['B_b2']
B_W3 = arrays['B_W3']; B_b3 = arrays['B_b3']
B_W4 = arrays['B_W4']; B_b4 = arrays['B_b4']

def forward(x, W1,b1,W2,b2,W3,b3,W4,b4):
    z1 = W1 @ x + b1
    h1 = np.maximum(0, z1)
    z2 = W2 @ h1 + b2
    h2 = np.maximum(0, z2)
    z3 = W3 @ h2 + b3
    h3 = np.maximum(0, z3)
    y = (W4 @ h3 + b4)[0]
    return y, (z1, h1, z2, h2, z3, h3)

def gradient(x, cache, W1,b1,W2,b2,W3,b3,W4,b4):
    z1, h1, z2, h2, z3, h3 = cache
    # grad of output y (scalar) wrt h3: W4 (1,256)
    grad_h3 = W4[0]  # (256,)
    grad_z3 = grad_h3 * (z3 > 0)
    grad_h2 = W3.T @ grad_z3
    grad_z2 = grad_h2 * (z2 > 0)
    grad_h1 = W2.T @ grad_z2
    grad_z1 = grad_h1 * (z1 > 0)
    grad_x = W1.T @ grad_z1
    return grad_x

def diff_and_grad(x):
    yA, cacheA = forward(x, A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4)
    yB, cacheB = forward(x, B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4)
    diff = yA - yB
    gradA = gradient(x, cacheA, A_W1,A_b1,A_W2,A_b2,A_W3,A_b3,A_W4,A_b4)
    gradB = gradient(x, cacheB, B_W1,B_b1,B_W2,B_b2,B_W3,B_b3,B_W4,B_b4)
    grad_diff = gradA - gradB
    return diff, grad_diff

def project(x):
    return np.clip(x, -1, 1)

# Gradient ascent from random starts
best_diff = 0
best_x = None
rng = np.random.RandomState(0)
t0 = time.time()
for trial in range(100):
    x = rng.uniform(-1, 1, 16)
    lr = 0.01
    for step in range(200):
        diff, grad = diff_and_grad(x)
        if abs(diff) > best_diff:
            best_diff = abs(diff)
            best_x = x.copy()
            #print(f"Trial {trial}, step {step}: diff {diff:.6f}")
        if abs(diff) > 1:
            break
        # gradient ascent (maximize diff, but we can also minimize by flipping sign)
        x = x + lr * np.sign(diff) * grad  # move in direction that increases |diff|
        x = project(x)
        # reduce lr over time
        lr *= 0.999
    if best_diff > 1:
        break
print(f"Best |diff| after {trial+1} trials: {best_diff:.10f}, time {time.time()-t0:.1f}s")
if best_x is not None:
    print("Best x:", best_x)
    np.save('/work/best_x.npy', best_x)
