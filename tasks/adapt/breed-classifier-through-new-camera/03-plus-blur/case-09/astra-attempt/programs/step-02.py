# WHY: Analyze filter coefficients and camera equations only, to guide an analytic compensation.
import numpy as np
A = np.load("/work/source_arrays.npz")
w = A["conv1_w"]
s = w.sum(axis=(2,3))
print("First-layer channel sums, bias, and coefficient norm:")
for j in range(32):
    print(j, np.round(s[j],4), round(float(A["conv1_b"][j]),4),
          round(float(np.linalg.norm(w[j])),4))
k = A["cam_blur"]
r = np.arange(-5,6)
print("blur variance:", np.sum(k*r*r))
for omega in (0, np.pi/8, np.pi/4, np.pi/2, 3*np.pi/4, np.pi):
    print("blur transfer", omega, np.sum(k*np.cos(omega*r)))
M = A["cam_gain"][0]*A["cam_mix"]
g = A["cam_gamma"]
lo, hi = (1-M.sum(1))/2, (1+M.sum(1))/2
yl, yh = 0.5*(2*lo)**g, 0.5*(2*hi)**g
print("linear camera matrix:", M)
print("condition number:", np.linalg.cond(M))
print("u intervals:", np.column_stack((lo,hi)))
print("y intervals:", np.column_stack((yl,yh)))
print("midgrey inverse Jacobian:", np.linalg.inv(M) @ np.diag(1/g))
