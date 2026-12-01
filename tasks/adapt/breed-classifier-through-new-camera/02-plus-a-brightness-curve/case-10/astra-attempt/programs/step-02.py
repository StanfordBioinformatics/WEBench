# WHY: Analyze the camera equations alone, including certified scalar affine-approximation errors.
import numpy as np
from scipy.optimize import brentq
S = np.load("/work/source_arrays.npz")
A = S["cam_gain"][0] * S["cam_mix"]
gamma = S["cam_gamma"]
r = A.sum(axis=1)
lo = 2*((1-r)**gamma-1)
hi = 2*((1+r)**gamma-1)
inv = lambda t: 2*((1+t/2)**(1/gamma)-1)
deriv = lambda t: (1/gamma)*(1+t/2)**(1/gamma-1)
secant = 2*r/(hi-lo)
sec_b = -2*r - secant*lo
tstar = 2*((secant*gamma)**(gamma/(1-gamma))-1)
gap = secant*tstar + sec_b - inv(tstar)
mini_b = sec_b-gap/2
print("standardized camera bounds:", np.column_stack((lo,hi)))
print("inverse response derivative at grey:", 1/gamma)
print("full-domain secant slopes:", secant)
print("full-domain minimax intercepts:", mini_b)
print("full-domain scalar minimax absolute errors:", gap/2)
print("raw RGB standardized error bound:", np.abs(np.linalg.inv(A)) @ (gap/2))
print("raw RGB intercept:", np.linalg.inv(A) @ mini_b)
for radius in (0.4,0.6,0.8,1.0):
    rr = r*radius
    l = 2*((1-rr)**gamma-1)
    h = 2*((1+rr)**gamma-1)
    m = 2*rr/(h-l)
    b = -2*rr-m*l
    ts = 2*((m*gamma)**(gamma/(1-gamma))-1)
    gap_r = m*ts + b-inv(ts)
    b -= gap_r/2
    print("domain radius", radius, "slope",m, "intercept",b,
          "raw intercept",np.linalg.inv(A)@b, "mixed max error",gap_r/2)
C = S["conv1_w"]
print("conv1 spatial sums by channel:")
print(np.round(C.sum(axis=(2,3)),4))
print("conv1 bias:", S["conv1_b"])
print("conv1 DC vs full norm:", np.linalg.norm(C.sum(axis=(2,3)),axis=1) /
      (np.sqrt(15)*np.linalg.norm(C,axis=(1,2,3))))
