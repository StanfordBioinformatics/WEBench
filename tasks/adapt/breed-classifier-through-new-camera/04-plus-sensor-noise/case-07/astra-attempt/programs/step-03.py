# WHY: Integrate the scalar camera response equation and inspect analytic affine approximations; no network is run.
import numpy as np
from scipy.special import roots_jacobi
D = np.load("/work/source_arrays.npz")
A = D["cam_gain"][0]*D["cam_mix"]
r = A.sum(axis=1)
g = D["cam_gamma"]
print("Per-channel physical input intervals:")
print(np.stack([.5-.5*r,.5+.5*r],axis=1))
# Symmetric beta brightness densities on [0,1]; parameter 1 is uniform,
# parameter 1.5 has pixel variance 1/16 (standardised variance one).
for beta in [1., 1.5, 2., 3.]:
    z, w = roots_jacobi(128,beta-1,beta-1)
    w = w/w.sum()
    xu = 2*r[:,None]*z[None,:]
    xy = 2*((1+r[:,None]*z[None,:])**g[:,None]-1)
    my = xy@w
    vx = (xu*xu)@w
    vy = (xy*xy)@w-my*my
    cross = (xu*xy)@w
    slope_forward = cross/vx
    slope_inverse = cross/vy
    offset_inverse = -slope_inverse*my
    print("beta",beta)
    print(" forward slopes",slope_forward,"offset",my)
    print(" inverse slopes",slope_inverse,"offset",offset_inverse)
    print(" inverse scalar RMSE",np.sqrt(np.maximum(0,vx-cross*cross/vy)))
print("Taylor inverse curvature coefficients (x_u = x_y/g + c*x_y^2 + ...):",
      (1-g)/(4*g*g))
