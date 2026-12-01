# WHY: Factor the pooled weight tensors under the fixed downstream weight metric.
# Candidate selection is by this weight-only objective, not by network behavior.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,time
sys.path.insert(0,"/work")
import numpy as np
from scipy.optimize import minimize
from pooled_compress import PooledTensorFactor
D=np.load("/work/folded.npz"); M=np.load("/work/weight_metric.npz"); G=np.load("/work/pooled_geometry.npz")
DM=np.load("/work/downstream_metric.npz"); old=np.load("/work/pooled_factor.npz")
A=D["A"]; gam=M["gamma"]; beta=M["beta"]; delta=G["delta"]; Q=DM["Q"]
within=np.maximum(.25,1-np.mean(delta**2,axis=0))
Rtu=G["Rtu"]*np.sqrt(within)[None,None,:,None]*np.sqrt(within)[None,None,None,:]
obj=PooledTensorFactor(Rtu,delta,(Q@A)*gam[None,:],beta/gam,d=64,P=8,pweights=G["pweights"])
oldobj=PooledTensorFactor(Rtu,delta,old["q"][:,None]*A*gam[None,:],beta/gam,d=48,P=8,pweights=G["pweights"])
_,Vold,told,_,_,_=oldobj.fun(old["x"],True)
Lold=Vold@oldobj.invU
V0=Lold@obj.U; scale=np.linalg.norm(V0,axis=1); V0/=scale[:,None]
xold=np.r_[V0.ravel(),told/scale]
print("Weighted source tensor energies",obj.source_parts,"total",obj.constant)
print("Previous directions, re-factored outgoing weights: loss",obj.fun(xold)[0])
ev,E=np.linalg.eigh(obj.Cpool)
Cis=(E/np.sqrt(np.maximum(ev,1e-8))[None,:])@E.T
_,ss,Vt=np.linalg.svd(obj.Tlinear@Cis,full_matrices=False)
Vlin=Vt[:12]@Cis
Vlin/=np.linalg.norm(Vlin,axis=1)[:,None]
rng=np.random.default_rng(9911)
starts=[xold,np.r_[Vlin.ravel(),np.ones(12)]]
for it in range(6):
    O,_=np.linalg.qr(rng.normal(size=(12,12)))
    V=O@Vlin
    V/=np.linalg.norm(V,axis=1)[:,None]
    starts.append(np.r_[V.ravel(),np.full(12,[.5,.8,1.,1.5,2.,3.][it])])
bounds=[(None,None)]*(12*obj.d)+[(-1.5,6.)]*12
best=None; records=[]; tic=time.time()
for i,x in enumerate(starts):
    x[-12:]=np.clip(x[-12:],-1.5,6.)
    res=minimize(obj.fun,x,jac=True,method="L-BFGS-B",bounds=bounds,
                 options={"maxiter":650,"ftol":1e-10,"gtol":2e-6,"maxcor":25})
    loss,V,t,C,parts,muc=obj.fun(res.x,True)
    records.append((loss,res.x))
    print("Classifier-weighted start",i,"loss",loss,"iterations",res.nit,
          "thresholds",np.round(t,3),"seconds",round(time.time()-tic,1),flush=True)
    if best is None or loss<best[0]:best=(loss,res.x)
res=minimize(obj.fun,best[1],jac=True,method="L-BFGS-B",bounds=bounds,
             options={"maxiter":1800,"ftol":2e-12,"gtol":1e-7,"maxcor":35})
loss,V,t,C,parts,muc=obj.fun(res.x,True)
C=np.linalg.solve(Q,C)
L=V@obj.invU
arrays=dict(conv6_w=(L@M["H"]).reshape(12,128,7,1).astype(np.float64),
            conv6_b=(L@M["e"]+t).astype(np.float64),
            fc1_w=C.astype(np.float64),
            fc1_b=(D["a"]+A@(gam*obj.mus)-C@muc).astype(np.float64))
np.savez("/work/sensitive_candidate.npz",**arrays)
np.savez("/work/sensitive_factor.npz",x=res.x,Q=Q,d=obj.d,P=obj.P,loss=loss,parts=parts,
         starts_x=np.stack([x for loss,x in records]),starts_loss=np.array([loss for loss,x in records]))
print("Final loss",loss,"relative",loss/obj.constant,"parts",parts,"thresholds",t)
for key,v in arrays.items():
    print(key,v.shape,"norm",np.linalg.norm(v),"maxabs",np.max(np.abs(v)))
