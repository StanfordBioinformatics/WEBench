# WHY: Decompose existing weight tensors and analyze camera Taylor coefficients; no inputs are run through a network.
import numpy as np
D = np.load("/work/source_arrays.npz")
w = D["conv1_w"]
dc = w.sum(axis=(2,3))
b = D["conv1_b"]
X = np.column_stack([-dc, np.ones(32)])
coef, _, _, _ = np.linalg.lstsq(X, b, rcond=None)
res = b-X@coef
print("DC/bias decomposition: standardized RGB component, common bias:", coef)
print("Corresponding RGB reference:", .5+.25*coef[:3])
print("Bias residual RMS:", np.sqrt(np.mean(res**2)), "original RMS:", np.sqrt(np.mean(b*b)))
print("Singular values of DC weights:", np.linalg.svd(dc, compute_uv=False))
print("DC bias-component energy fraction:", 1-(res@res)/(b@b))
M = D["cam_gain"][0]*D["cam_mix"]
gam = D["cam_gamma"]
p0 = .5+.25*coef[:3]
u0 = .5+M@(p0-.5)
y0 = .5*(2*u0)**gam
dydu = gam*(2*u0)**(gam-1)
d2ydu2 = 2*gam*(gam-1)*(2*u0)**(gam-2)
A = np.linalg.inv(M) @ np.diag(1/dydu)
c = 4*(p0-.5)-A@(4*(y0-.5))
print("Reference u,y:",u0,y0)
print("Inverse Jacobian:\n",A)
print("Standardized affine constant:",c)
print("Forward first/second derivatives:",dydu,d2ydu2)
# Analyze inverse-curve approximation bounds on central grey-equivalent ranges.
s=M.sum(axis=1)
for radius in (.25,.35,.4,.5):
    lo=.5-radius*s
    hi=.5+radius*s
    yl=.5*(2*lo)**gam
    yh=.5*(2*hi)**gam
    alpha=(hi-lo)/(yh-yl)
    yt=.5*(alpha*gam)**(gam/(1-gam))
    gap=alpha*yt+(lo-alpha*yl)-.5*(2*yt)**(1/gam)
    beta=lo-alpha*yl-gap/2
    off=np.linalg.inv(M)@(alpha*.5+beta-.5)
    print("radius",radius,"inverse slopes",alpha,"p offset at grey",off,
          "scalar u error bounds",gap/2)
