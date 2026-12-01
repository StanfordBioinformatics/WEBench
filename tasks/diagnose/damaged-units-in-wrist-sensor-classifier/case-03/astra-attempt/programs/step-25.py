# WHY: Analyze downstream update geometry and random-initialization projections as weight-only reconstruction evidence.
import numpy as np
from scipy.linalg import block_diag
D=np.load("/work/source.npz"); I=np.load("/work/initial.npz")
B=D["W2"];B0=I["W2"];db=D["b2"]-I["b2"]
A=D["W1"]; good=np.setdiff1d(np.arange(12),[0,2,9])
R=np.linalg.lstsq(B0,B,rcond=None)[0]
RB=np.linalg.lstsq(np.c_[B0,I["b2"]],np.c_[B,D["b2"]],rcond=None)[0]
np.set_printoptions(precision=4,suppress=True,linewidth=190)
print("Initial-instrument affine estimate",-np.linalg.lstsq(B0,db,rcond=None)[0])
print("B0->B symmetric eig",np.linalg.eigvalsh((R+R.T)/2))
print("B0->B transform\n",R)
Ms={"Rneg":-(R+R.T)/2,"Bdiffneg":-(B.T@B-B0.T@B0),
    "dBgram":(B-B0).T@(B-B0),"B0dBneg":-(B0.T@(B-B0)+(B-B0).T@B0)/2}
ix=np.ix_(good,good); off=~np.eye(9,dtype=bool)
for rho in [0,.5,.9,.98,1]:
    T=rho**np.abs(np.arange(48)[:,None]-np.arange(48)[None,:])
    G=A@block_diag(T,T)@A.T
    print("rho",rho,[(n,round(np.corrcoef(G[ix][off],M[ix][off])[0,1],3)) for n,M in Ms.items()])
step=A[:,48:].sum(1); hr=A[:,:48].sum(1)
for name,v in [("step",step),("hr",hr),("combined",step+hr)]:
    G=np.outer(v,v)
    print("outer",name,[(n,round(np.corrcoef(G[ix][off],M[ix][off])[0,1],3)) for n,M in Ms.items()])
np.savez("/work/update_geometry.npz",R=R,RB=RB,**Ms)
