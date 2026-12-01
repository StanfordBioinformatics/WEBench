# WHY: Analyze the known scalar camera curves and first-layer weight sums, without evaluating a network.
import numpy as np
D = np.load("/work/source_arrays.npz")
M = D["cam_gain"][0] * D["cam_mix"]
gam = D["cam_gamma"]
s = M.sum(axis=1)
lo = (1-s)/2
hi = (1+s)/2
ylo = .5*(2*lo)**gam
yhi = .5*(2*hi)**gam
print("camera linear matrix:\n", M)
print("row sums:", s, "condition:", np.linalg.cond(M))
print("u bounds:", lo, hi)
print("y bounds:", ylo, yhi)
print("midgrey tangent inverse:\n", np.linalg.inv(M) @ np.diag(1/gam))
# Secant of the inverse u(y); shift down by half its maximal convexity gap
# gives the degree-one minimax approximation on the full physical range.
alpha = (hi-lo)/(yhi-ylo)
turn_y = .5*(alpha*gam)**(gam/(1-gam))
turn_u = .5*(2*turn_y)**(1/gam)
beta_sec = lo-alpha*ylo
gap = alpha*turn_y+beta_sec-turn_u
beta_minimax = beta_sec-gap/2
print("inverse secant slopes:", alpha)
print("inverse minimax intercepts:", beta_minimax)
print("inverse maximal errors in u:", gap/2)
print("minimax standardized offset pre-unmix:", 4*(.5*alpha+beta_minimax-.5))
dc = D["conv1_w"].sum(axis=(2,3))
norm = np.linalg.norm(D["conv1_w"].reshape(32,-1), axis=1)
print("conv1 DC channel sums, bias, kernel norm:")
print(np.column_stack([dc, D["conv1_b"], norm]))
# Contrast a zero-at-midgrey tangent with the analytic full-range minimax inverse.
t = np.linspace(0,1,11)
u = .5+(t[:,None]-.5)*s
y = .5*(2*u)**gam
p_tan = .5+(y-.5) @ (np.linalg.inv(M) @ np.diag(1/gam)).T
p_min = .5+(alpha*y+beta_minimax-.5) @ np.linalg.inv(M).T
print("Grey ramp t / tangent inverse errors RGB / minimax inverse errors RGB:")
print(np.column_stack([t, p_tan-t[:,None], p_min-t[:,None]]))
