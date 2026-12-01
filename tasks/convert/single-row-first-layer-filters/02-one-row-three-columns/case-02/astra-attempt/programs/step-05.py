# WHY: Refine a coefficient-space metric using only first- and second-layer
# weight norms, with a fixed luminance/red-blue/green-opponent basis.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares
z=np.load("/work/original_weights.npz")
w=z["conv1_w"]; v=z["conv2_w"]
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
d2=cdist(pos,pos,"sqeuclidean")
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
U/=np.linalg.norm(U,axis=1)[:,None]
wu=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
target=np.sqrt((v*v).sum(axis=(0,2,3)))
def calculate(p):
    lmin,rb,go,scale=p
    ls=lmin*2.**np.arange(6)
    C=.1+.9*np.exp(-d2[:,:,None]/(2*ls**2)).mean(axis=2)
    mode_e=np.einsum("oki,ij,okj->ok",wu,C,wu)
    eig=np.array([2.86,rb,go])
    norms=np.sqrt(mode_e@eig)
    rgb=U.T@np.diag(eig)@U
    return norms,C,rgb
def residual(p):
    norms,_,_=calculate(p)
    return np.r_[np.log(norms/(p[3]*target)),
                 .7*np.log(p[0]/1.0),
                 .15*np.log(p[1]/.11), .15*np.log(p[2]/.05)]
r=least_squares(residual,[1.1,.11,.05,1.],bounds=([.6,.025,.01,.3],[1.6,.3,.15,3]),
                loss="soft_l1",f_scale=.15,xtol=1e-12,ftol=1e-12,gtol=1e-12)
norms,C,rgb=calculate(r.x)
print("metric parameters [minimum length, red-blue, green-opponent, scale]:",r.x)
print("RGB metric:\n",np.round(rgb,5))
print("norm ratios",np.round(norms/(r.x[3]*target),3))
print("log norm correlation",np.corrcoef(np.log(norms),np.log(target))[0,1])
print("source metric norms",np.round(norms,4))
# Save diagnostics, not a submission.
np.savez("/work/refined_metric.npz",params=r.x,U=U,rgb=rgb,C=C,source_norms=norms)
