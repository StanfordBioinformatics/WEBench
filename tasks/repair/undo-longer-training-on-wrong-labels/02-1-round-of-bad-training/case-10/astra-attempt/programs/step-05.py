# WHY: Compare algebraic drift models by their fit to weight statistics only.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]
R=[np.array([0,4,7]),np.array([5,6,11])]
T=[1,9]
Bc=B.copy()
Bc[[0,4,5,6,7,11]]+=.028
Bc[[1,9]]-=.020
energy=np.linalg.norm(Bc-Bc.mean(0),axis=0)
active=energy>.215
N=np.c_[np.ones(128), Bc[[0,1,4,7]].mean(0),Bc[[5,6,9,11]].mean(0),
        Bc[[2,3,8,10]].T,energy,np.linalg.norm(A-A.mean(1)[:,None],axis=1)]
y=A.mean(1)
# The two signs/contrasts here are functions of the supplied weight tensors.
models=[]
qraw=np.c_[B[1]-B[R[0]].mean(0), B[9]-B[R[1]].mean(0)]
models.append(("raw",qraw))
for shift in [0,.02,.04,.06,.08,.12]:
    for temp in [.02,.05,.10]:
        q=np.stack([np.mean((B[t]-B[r])*expit((Bc[r]+shift)/temp),axis=0) for r,t in zip(R,T)],axis=1)
        models.append((f"weighted_s{shift}_t{temp}",q))
for scale in [.04,.08,.12,.20]:
    models.append((f"tanh_{scale}",scale*np.tanh(qraw/scale)))
for scale in [.04,.08,.12]:
    q=np.stack([np.mean((B[t]-B[r])*expit((Bc[r]+.04)/.05),axis=0) for r,t in zip(R,T)],axis=1)
    models.append((f"weighted_tanh_{scale}",scale*np.tanh(q/scale)))
fold=np.random.default_rng(71).permutation(128)%8
results=[]
for name,q in models:
    X=np.c_[N,q]
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    pred=X@coef
    cvpred=np.empty(128)
    for k in range(8):
        tr=fold!=k;te=~tr
        c=np.linalg.lstsq(X[tr],y[tr],rcond=None)[0]
        cvpred[te]=X[te]@c
    rms=np.sqrt(np.mean((y-pred)**2))
    cv=np.sqrt(np.mean((y-cvpred)**2))
    results.append((cv,name,rms,coef[-2:],coef[0],np.std(q@coef[-2:]),np.mean(q@coef[-2:])))
for item in sorted(results):
    print(item)
print("Raw coefficients, split over neuron subsets:")
for ix in [np.ones(128,dtype=bool),active,~active]:
    c=np.linalg.lstsq(np.c_[N,qraw][ix],y[ix],rcond=None)[0]
    print(ix.sum(),c)
print("Largest contrasts: index; raw contrasts; corrected suppressed weights; A mean")
for i in np.argsort(qraw.sum(1))[-16:]:
    print(i,qraw[i],Bc[[0,4,7,5,6,11],i],y[i])
