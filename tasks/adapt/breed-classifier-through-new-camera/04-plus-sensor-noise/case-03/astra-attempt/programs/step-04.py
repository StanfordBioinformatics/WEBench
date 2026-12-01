# WHY: Perform a least-squares decomposition between supplied weight tensors, and summarize fixed analytic smoothness metrics.
import numpy as np
D=np.load("/work/source_weights.npz")
K=D["conv1_w"]
S=K.sum((2,3))
# Constant-colour weight directions plus a shared folded-normalization offset.
Q=np.column_stack([S, np.ones(32)])
coef=np.linalg.lstsq(Q, -D["conv1_b"],rcond=None)[0]
print("bias decomposition coefficients [RGB, shared offset]:",coef)
print("implied RGB reference in pixel units:",.5+.25*coef[:3])
print("coefficient sensitivity (singular values):",np.linalg.svd(Q,compute_uv=False))
# Fixed multiscale analytic metric: equal mass per octave of Gaussian smoothness.
scales=2.0**np.linspace(-1,5,25)
weights=np.ones(25); weights[[0,-1]]=.5; weights/=weights.sum()
for d in (0,1,np.sqrt(2),2,3,5,10):
    print("spatial metric correlation",d, np.sum(weights*np.exp(-d*d/(2*scales*scales))))
h=D["cam_blur"]
offsets=np.arange(-5,6)
v=0.
for ell,w in zip(scales,weights):
    R=np.exp(-(offsets[:,None]-offsets[None,:])**2/(2*ell*ell))
    v+=w*(h@R@h)**2
print("blurred/initial metric point energy:",v)
np.savez("/work/design_reference.npz", mean=coef[:3], scales=scales, scale_weights=weights)
