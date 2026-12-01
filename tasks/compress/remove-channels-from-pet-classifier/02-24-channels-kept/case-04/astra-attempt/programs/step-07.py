# WHY: Select the final decomposition solely by its weight-tensor objective, then write and freeze the submission; generate independent diagnostic inputs without evaluating a network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter
import refine_weight_tensors as R
import factorize_weights as B
rng=np.random.default_rng(73391)
best_name=str(np.load("/work/tensor24_model.npz")["best_name"])
best=dict(np.load(f"/work/tensor24_{best_name}.npz"))
bestval=float(best["value"])
bounds=[(None,None)]*(24*128)+[(-.5,1.5)]*24
records=[]
for j in range(32):
    if j<20:
        C=B.kmeans(31+j)
        t=np.full(24,B.tc)
    else:
        C=best["C"]+.025*rng.standard_normal((24,128))
        t=np.clip(best["t"]+.08*rng.standard_normal(24),-.5,1.5)
    p=np.r_[C.ravel(),t]
    res=minimize(R.evaluate,p,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":1000,"ftol":2e-12,"gtol":1e-8,"maxcor":25})
    val,C,D,t,parts=R.evaluate(res.x,details=True)
    records.append((j,val,res.nit))
    if val<bestval:
        bestval=val
        best=dict(C=C,D=D,t=t,value=val,parts=parts,parameters=res.x)
        print("improved weight objective",j,val,flush=True)
np.savez("/work/final_weight_factorization.npz",**best)
print("restart objectives",records)
M=np.load("/work/tensor_model.npz")
Z=np.load("/work/folded.npz")
F,b,A,a=[Z[k] for k in ("F","b","A","a")]
sigma=M["sigma"]; beta=M["beta"]
C=best["C"]; D=best["D"]; tnew=best["t"]
mix=np.linalg.solve(M["X"].T,C.T).T
Fnew=mix@(F/sigma[:,None])
bnew=mix@((b-beta)/sigma)+tnew
phi=lambda t:np.exp(-np.asarray(t)**2/2)/np.sqrt(2*np.pi)
told=beta/sigma
bias=a+A@(sigma*(phi(told)+told*ndtr(told)))-D@(phi(tnew)+tnew*ndtr(tnew))
arrays=dict(conv6_w=np.asarray(Fnew.reshape(24,128,7,1),dtype=np.float64),
            conv6_b=np.asarray(bnew,dtype=np.float64),
            fc1_w=np.asarray(D,dtype=np.float64),
            fc1_b=np.asarray(bias,dtype=np.float64))
np.savez("/work/answer.npz",**arrays)
import hashlib
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("FINAL tensor residual",bestval)
print("FINAL threshold range",tnew.min(),tnew.max())
print("FINAL tensor residual parts",best["parts"])
print("FINAL arrays",[(k,v.shape,str(v.dtype),float(np.max(np.abs(v)))) for k,v in arrays.items()])
print("Frozen SHA256",digest)
# Eight fixed, procedurally generated diagnostic images; these are not photographs or training examples.
r=np.random.default_rng(41027)
images=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
for i in range(8):
    noise=r.standard_normal((3,64,64))
    smooth=gaussian_filter(noise,sigma=(0,2.0+0.7*i,2.0+0.7*i))
    smooth/=np.maximum(smooth.std(axis=(1,2),keepdims=True),1e-8)
    texture=.18*r.standard_normal((3,64,64))
    gradient=r.uniform(-.7,.7,(3,1,1))*xx+r.uniform(-.7,.7,(3,1,1))*yy
    rgb=np.clip(.65*smooth+texture+gradient+r.uniform(-.4,.4,(3,1,1)),-2,2)
    images.append(rgb)
np.save("/work/diagnostic_inputs.npy",np.asarray(images,dtype=np.float32))
