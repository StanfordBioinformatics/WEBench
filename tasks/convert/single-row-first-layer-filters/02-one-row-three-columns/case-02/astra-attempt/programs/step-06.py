# WHY: Use coefficient-norm balance and folded-bias algebra to define the final
# analytic projection metric. All regression targets here are supplied weights/biases.
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import least_squares
z=np.load("/work/original_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]; v=z["conv2_w"]
pos=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]],float)
d2=cdist(pos,pos,"sqeuclidean")
U=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
U/=np.linalg.norm(U,axis=1)[:,None]
wu=np.einsum("kc,ocij->okij",U,w).reshape(32,3,15)
target=np.sqrt((v*v).sum(axis=(0,2,3)))
def make_cov(length):
    ls=length*2.**np.arange(6)
    return .1+.9*np.exp(-d2[:,:,None]/(2*ls**2)).mean(axis=2)
def calculate(p):
    luma_length,chroma_ratio,rb,go,scale=p
    Cs=np.stack([make_cov(luma_length),make_cov(luma_length*chroma_ratio),
                 make_cov(luma_length*chroma_ratio)])
    ee=np.einsum("oki,kij,okj->ok",wu,Cs,wu)
    eig=np.array([2.86,rb,go])
    return np.sqrt(ee@eig),Cs,eig
def residual(p):
    norms,_,_=calculate(p)
    return np.r_[np.log(norms/(p[4]*target)),
                 .7*np.log(p[0]/1.0), .3*np.log(p[1]/1.25),
                 .15*np.log(p[2]/.11), .15*np.log(p[3]/.05)]
r=least_squares(residual,[1.1,1.25,.18,.05,1.],
                bounds=([.6,1.,.025,.01,.3],[1.6,2.5,.3,.15,3.]),
                loss="soft_l1",f_scale=.15,xtol=1e-12,ftol=1e-12,gtol=1e-12)
norms,Cs,eig=calculate(r.x)
dc=w.sum(axis=(2,3))
# Model b = beta_offset - DC @ mean_offset, with robust regularization.
def center_res(p):
    return np.r_[b+dc@p[:3]-p[3], .08*(p[:3]-np.array([-.1,-.25,-.4]))]
cr=least_squares(center_res,[-.1,-.25,-.4,-.15],
                 bounds=([-1.,-1.,-1.,-.5],[.5,.5,.5,.3]),
                 loss="soft_l1",f_scale=.08,
                 xtol=1e-12,ftol=1e-12,gtol=1e-12)
print("spectral metric parameters [luma length, chroma ratio, RB, GO, scale]:",r.x)
print("log norm correlation",np.corrcoef(np.log(norms),np.log(target))[0,1])
print("norm ratios",np.round(norms/(r.x[4]*target),3))
print("folded-bias centering parameters [R,G,B,beta offset]:",cr.x)
print("folded-bias residuals",np.round(b+dc@cr.x[:3]-cr.x[3],3))
np.savez("/work/final_metric.npz",params=r.x,U=U,Cs=Cs,eig=eig,
         source_norms=norms,centering=cr.x)
