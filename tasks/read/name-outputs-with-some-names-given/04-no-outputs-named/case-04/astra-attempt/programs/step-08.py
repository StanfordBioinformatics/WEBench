# WHY: Fit algebraic bias-kernel relations between supplied weight tensors.
# The resulting vectors are weight-derived scale estimates, not measured activations.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.linalg import block_diag
D=np.load("/work/weights_copy.npz")
A=[D[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)]
A[3]=block_diag(*[A[3][i*24:(i+1)*24] for i in range(4)])
scales={}
for l in range(2,7):
    a=A[l-1]; b=D[f"conv{l}_b"]
    n=a.shape[1]
    prior=1.0 if l in [4,5] else .4
    reg=.1*np.trace(a.T@a)/n
    aa=np.vstack([a,np.sqrt(reg)*np.eye(n)])
    bb=np.r_[-b,np.full(n,prior*np.sqrt(reg))]
    v=lsq_linear(aa,bb,bounds=(.02,3.)).x
    scales[f"m{l-1}"]=v
    print("layer",l,"input scale percentiles",np.round(np.quantile(v,[0,.25,.5,.75,1]),3),
          "relative bias residual",round(np.linalg.norm(a@v+b)/np.linalg.norm(b),3))
print("first-layer scales",np.round(scales["m1"],3))
M=[D["fc1_w"],A[5],A[4],np.eye(96)+A[3],A[2],A[1]]
vlist=[np.ones(128),scales["m5"],scales["m4"],scales["m3"],scales["m2"],scales["m1"]]
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
C=D["conv1_w"].sum(axis=(2,3))
out={}
for typ in ["scaled","scaleclip","scaledcentre","excitation"]:
    r=F.copy()
    for a,v in zip(M,vlist):
        if typ=="excitation":
            a=np.maximum(a,0)*v[None,:]
            a/=np.maximum(a.sum(axis=1,keepdims=True),1e-12)
        else:
            a=a*v[None,:]
            a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
        if typ in ["scaleclip","scaledcentre"]: r=np.maximum(r,0)
        r=r@a
        if typ in ["scaledcentre","excitation"]:
            r-=r.mean(axis=0,keepdims=True)
        r/=np.maximum(np.linalg.norm(r,axis=1,keepdims=True),1e-12)
    out[typ]=r
    z=r-r.mean(axis=0,keepdims=True)
    z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
    print(typ,"RGB",np.round(z@C@np.linalg.inv(C.T@C),3))
    print("top channels",np.argsort(z,axis=1)[:,-5:])
np.savez("/work/bias_directions.npz",**scales,**out)
