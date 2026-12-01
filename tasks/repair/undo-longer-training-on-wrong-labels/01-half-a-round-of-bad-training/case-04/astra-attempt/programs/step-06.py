# WHY: Compare first-layer weight summaries across outgoing-weight groups and test weight-only drift proxies.
import numpy as np
W=np.load("/work/weights.npz")
A,B=W["fc1_w"],W["fc2_w"]
m=A.mean(1); sd=A.std(1)
src=np.array([2,5,8,9,10,11]); dst=np.array([3,6]); ok=np.array([0,1,4,7])
rec=np.array([3,6,3,6,3,6])
Br=B.copy(); Br[src]+=.030; Br[dst]-=.025
Br-=Br.mean(0,keepdims=True)
top=Br.argmax(0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in range(12):
    ix=(top==k)&(sd>.055)
    print(k,"count",ix.sum(),"m",m[ix].mean() if ix.any() else np.nan,"std",sd[ix].mean() if ix.any() else np.nan)
D=(Br[src]-Br[rec]).mean(0)
quad=((Br[src]-Br[rec])*Br[src]).mean(0)
quad2=((Br[src]-Br[rec])*np.maximum(Br[src],0)).mean(0)
base=np.column_stack([np.ones(128),sd,Br.std(0),Br.max(0)])
print("D mean/std",D.mean(),D.std(),"quad",quad.mean(),quad.std())
for extra, name in [([D],"linear"),([D,quad],"linear-quadratic"),([D,quad2],"linear-posquad")]:
    X=np.column_stack([base,*extra])
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@coef
    se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*np.sum(residual**2)/(128-X.shape[1]))
    print(name,"coef",coef,"se",se,"R2",1-np.var(residual)/np.var(m))
# Nonlinear bounded proxies based only on label contrasts in the weights.
for t in [.025,.05,.1]:
    Z=np.tanh((Br[src]-Br[rec])/t)
    F=Z.mean(0)
    X=np.column_stack([base,F])
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    print("tanh contrast",t,"coef",coef[-1],"R2",1-np.var(m-X@coef)/np.var(m))
print("pair contrast matrix correlations\n",np.corrcoef(Br[src]-Br[rec]))
