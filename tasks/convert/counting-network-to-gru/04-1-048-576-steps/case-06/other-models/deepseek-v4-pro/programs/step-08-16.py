# WHY: Compute interval bounds for the source network states
import numpy as np

# Get true arrays
W_arr = W['W']
U_arr = W['U']
b_arr = W['b']

# We'll compute an upper bound on each state by assuming all states can be as large as possible.
# Since h >= 0, the worst-case for pre-activation is when x and h maximize the expression.
# x0, x1 in {-1,1}, x2 in [-1,1]. So we can compute the maximum possible pre-activation for each unit
# given a bound on h. We'll iterate to find a fixed point.

# Initial bound: h in [0, 0]
h_lower = np.zeros(42)
h_upper = np.zeros(42)

# To find an invariant upper bound, we can relax the ReLU (just identity) and solve a linear system?
# Actually, we want h such that h >= relu(W h + U x + b) for all x.
# Since relu is monotonic, the maximum pre-activation is achieved by taking the maximum over x and using the upper bound for h (since W has both positive and negative entries, we need to consider signs).

# Let's compute the maximum possible pre-activation for each unit given h_upper and h_lower.
# For a given unit i, pre_act = sum_j W[i,j] h_j + U[i,0] x0 + U[i,1] x1 + U[i,2] x2 + b[i].
# Since h_j is in [0, H_j], the maximum of sum W[i,j] h_j is sum_{j: W[i,j]>0} W[i,j] * H_j + sum_{j: W[i,j]<0} W[i,j] * 0 (since h_j >=0, the worst for negative weight is h_j=0).
# The maximum of U x over x: for each channel, if U[i,c] > 0, max is U[i,c] * max(x_c); if negative, max is U[i,c] * min(x_c).
# x0,x1 in {-1,1} so max is |U[i,c]|? Actually if U[i,c]>0, max is U[i,c]*1; if negative, max is U[i,c]*(-1) = -U[i,c] (positive). So max U x = |U[i,0]| + |U[i,1]| + U[i,2] if U[i,2]>0 else U[i,2]*(-1)? Actually x2 in [-1,1], so max is |U[i,2]|.

def max_pre_act(h_upper):
    # h_upper is array of current upper bounds (>=0)
    # returns array of max possible pre-activation for each unit
    max_pre = np.zeros(42)
    for i in range(42):
        # W part
        w_sum = 0.0
        for j in range(42):
            if W_arr[i,j] > 0:
                w_sum += W_arr[i,j] * h_upper[j]
            else:
                # negative weight: worst case is h_j = 0 (since h >=0)
                # but if h_j could be negative? No, ReLU outputs are >=0, so lower bound is 0.
                pass
        # U part
        u_sum = 0.0
        for c in range(3):
            if c < 2:
                # x in {-1,1}
                u_sum += abs(U_arr[i,c])
            else:
                # x2 in [-1,1]
                u_sum += abs(U_arr[i,c])
        max_pre[i] = w_sum + u_sum + b_arr[i]
    return max_pre

# Start with h_upper = 0, iterate to find fixed point
h_upper = np.zeros(42)
for _ in range(100):
    pre = max_pre_act(h_upper)
    new_h = np.maximum(0, pre)
    if np.allclose(new_h, h_upper):
        break
    h_upper = new_h
    # also we can add some margin
print("Converged?", _)
print("h_upper max:", h_upper.max())
print("h_upper:", h_upper)
