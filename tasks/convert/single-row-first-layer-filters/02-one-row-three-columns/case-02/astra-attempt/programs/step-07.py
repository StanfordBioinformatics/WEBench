# WHY: Regress supplied conv2 biases against directions derived solely from
# weight norms and conv1 biases. No input image or network activation is used.
import numpy as np
from scipy.optimize import least_squares
z=np.load("/work/original_weights.npz")
m=np.load("/work/final_metric.npz")
w=z["conv1_w"]; b=z["conv1_b"]
S=z["conv2_w"].sum(axis=(2,3))
b2=z["conv2_b"]
sigma=m["source_norms"]
center=b+w.sum(axis=(2,3))@m["centering"][:3]
# First-order folded-bias balance:
# b2 + S @ (kappa * coefficient_norm + eta * centered_bias) ~ common offset.
X=np.column_stack([S@sigma,S@center,-np.ones(64)])
def fun(p):
    return np.r_[b2+X@p, .4*(p[0]-.375), .25*(p[1]-.5)]
r=least_squares(fun,[.375,.5,-.1],
                bounds=([.2,.25,-1.],[.55,.75,1.]),
                loss="soft_l1",f_scale=.15,
                ftol=1e-12,xtol=1e-12,gtol=1e-12)
print("bias-balance [norm coefficient, bias coefficient, common offset]:",r.x)
print("bias-balance residual RMS",np.sqrt(np.mean((b2+X@r.x)**2)))
print("conv2 bias RMS",np.sqrt(np.mean(b2*b2)))
print("centered conv1 bias estimates",np.round(center,4))
np.savez("/work/bias_balance_diagnostic.npz",params=r.x,center=center)
