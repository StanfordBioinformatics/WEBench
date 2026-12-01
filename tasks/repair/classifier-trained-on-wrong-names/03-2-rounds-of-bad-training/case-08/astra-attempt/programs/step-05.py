# WHY: Use class-contrast norms and incoming-weight statistics as weight-only references for separating the two layers' shared drift.
import numpy as np
from scipy.linalg import helmert
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
H=[];C=[];P=[]
for g in groups:
    for h in helmert(3):
        x=np.zeros(12);x[g[:3]]=h;H.append(x)
    x=np.zeros(12);x[g[:3]]=-1/np.sqrt(12);x[g[3]]=np.sqrt(.75);C.append(x)
    x=np.zeros(12);x[g]=.5;P.append(x)
H=np.array(H);C=np.array(C);P=np.array(P)
K=np.r_[H,helmert(3)@P]
m=A.mean(1); q=(C@B).mean(0)/np.sqrt(.75)
an=np.linalg.norm(A-m[:,None],axis=1)
f1=np.linalg.norm(H@B,axis=0)
f2=np.linalg.norm(helmert(3)@P@B,axis=0)
f3=np.linalg.norm(K@B,axis=0)
features=np.array([m,q,a,an,f1,f2,f3,B.mean(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("correlations m,q,b1,Anorm,donornorm,groupnorm,combinednorm,Bmean")
print(np.corrcoef(features))
for predictors in [[an],[f3],[an,f3],[an,f1,f2],[an,an**2,f1,f2]]:
    X=np.c_[np.ones(128),*predictors,q]
    fit=np.linalg.lstsq(X,m,rcond=None)[0]
    print("m coefficients",fit,"residual std",np.std(m-X@fit))
    fitb=np.linalg.lstsq(X,a,rcond=None)[0]
    print("bias coefficients",fitb,"residual std",np.std(a-X@fitb))
    Z=X[:,:-1]
    mq=m-Z@np.linalg.lstsq(Z,m,rcond=None)[0]
    qq=q-Z@np.linalg.lstsq(Z,q,rcond=None)[0]
    print("residual m/q std corr",mq.std(),qq.std(),np.corrcoef(mq,qq)[0,1])
print("A center norm strata: am,q,groupnorm,donornorm")
for j in range(5):
    mask=(an>=np.quantile(an,j/5))&(an<=np.quantile(an,(j+1)/5))
    print(mask.sum(),np.mean(m[mask]),np.std(m[mask]),np.mean(q[mask]),np.mean(f2[mask]),np.mean(f1[mask]))
print("group contrast covariance with target/donor")
for name,L in [("donors",H),("targets",C)]:
    X=L@B; Y=helmert(3)@P@B
    X-=X.mean(1,keepdims=True);Y-=Y.mean(1,keepdims=True)
    print(name,X@Y.T)
print("incoming column norm/means correlation with conv6 channel weight norm and bias (weights only)")
print(np.corrcoef([np.linalg.norm(A,axis=0),A.mean(0),D["conv6_b"],np.linalg.norm(D["conv6_w"].reshape(128,-1),axis=1),D["attn_q"]]))
