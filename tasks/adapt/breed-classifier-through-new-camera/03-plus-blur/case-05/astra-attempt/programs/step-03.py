# WHY: Derive affine inverse-response formulas and error bounds from the camera equations alone; no network is evaluated.
import numpy as np
S = np.load("/work/source_arrays.npz")
M = S["cam_gain"][0]*S["cam_mix"]
g = S["cam_gamma"]
lo = .5-.5*M.sum(1)
hi = .5+.5*M.sum(1)
yl = .5*(2*lo)**g
yh = .5*(2*hi)**g
# The inverse response is convex. Its secant, shifted by half its maximum gap,
# is its minimax affine approximation over this interval.
a = (hi-lo)/(yh-yl)
yc = .5*(a*g)**(g/(1-g))
uc = .5*(2*yc)**(1/g)
sec_b = lo-a*yl
gap = a*yc+sec_b-uc
b = sec_b-gap/2
print("Response-domain bounds:", yl, yh)
print("Tangent inverse slopes at mid-grey:", 1/g)
print("Minimax inverse slopes:", a)
print("Minimax inverse intercepts:", b)
print("Per-channel inverse-response max error:", gap/2)
print("Standardised offset at mid-grey:", 4*(.5*a+b-.5))
print("Offset in recovered RGB:", np.linalg.solve(M, 4*(.5*a+b-.5)))
print("Minimax affine formula u = a*y + b")
# Camera-equation diagnostics at grayscale levels; not network outputs or activations.
for t in (0., .1, .25, .4, .5, .6, .75, .9, 1.):
    u = .5+M@np.full(3,t-.5)
    y = .5*(2*u)**g
    recovered = .5+np.linalg.solve(M,a*y+b-.5)
    print("gray",t,"recovered",np.round(recovered,4))
np.savez("/work/response_bounds.npz", a=a, b=b, gap=gap, lo=lo, hi=hi)
