# WHY: Benchmark masked-row reconstruction using only intact weight tensors and adjacent-layer products.
import numpy as np
from scipy.ndimage import gaussian_filter1d
A=W["W1"];B=W["W2"];C=W["W3"];D=W["W4"]
L=W["lost_units"].astype(int);K=np.setdiff1d(np.arange(16),L)
act=K[np.linalg.norm(B[K],axis=1)>1]
Y=np.c_[B,W["b2"]]
F=np.load("/work/repair_features.npz")["F"]
F=F/np.linalg.norm(F,axis=0)
Fext=np.zeros((321,7));Fext[:320,:6]=F;Fext[320,6]=1
base=np.sum(Y[act]**2)
def score(P):
    E=P-Y[act]
    rr=np.sum(E**2)/base
    agg=np.sum((E@Fext[:,:6])**2)/np.sum((Y[act]@Fext[:,:6])**2)
    bias=np.mean(E[:,-1]**2)
    return rr,agg,bias
def cv(H,reg):
    P=[]
    for j in act:
        k=K[K!=j]
        coef=np.linalg.solve(H[np.ix_(k,k)]+reg*np.eye(len(k)),H[k,j])
        P.append(coef@Y[k])
    return np.array(P)
features={}
features["C"]=C.T
Dc=D-D.mean(0)
u,s,v=np.linalg.svd(Dc,full_matrices=False)
for power in [0,.5,1,1.5,2]:
    features["Dpow"+str(power)]=(s[:,None]**power*(v@C)).T
features["Cb"]=np.c_[C.T, (C.T@W["b3"])[:,None]]
results=[];preds=[];cfgs=[]
for name,T in features.items():
    H=T@T.T;scale=np.mean(np.diag(H)[act]);H/=scale
    for const in [0,.25,1,4]:
        Hh=H+const
        for reg in [.01,.03,.1,.3,1,3,10]:
            P=cv(Hh,reg);sc=score(P)
            results.append((sc[0],sc[1],sc[2],name,const,reg))
            preds.append(P);cfgs.append((name,const,reg))
print("best raw")
for r in sorted(results)[:12]:print(r)
print("best adjacent-product")
for r in sorted(results,key=lambda t:t[1])[:15]:print(r)
np.savez("/work/linear_cv.npz",preds=np.array(preds),cfgs=np.array(cfgs,dtype=str),act=act,
         scores=np.array([r[:3] for r in results]))
