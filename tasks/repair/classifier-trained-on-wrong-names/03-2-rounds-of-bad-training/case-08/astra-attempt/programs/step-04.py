# WHY: Estimate relative corruption from unaffected within-donor weight contrasts and cross-layer weight statistics.
import numpy as np
from scipy.linalg import helmert
D=np.load("/work/supplied_weights.npz")
A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
groups=[[0,3,8,7],[1,5,11,2],[4,6,10,9]]
H=[]; C=[]; P=[]
for g in groups:
    for h in helmert(3):
        x=np.zeros(12);x[g[:3]]=h;H.append(x)
    x=np.zeros(12);x[g[:3]]=-1/np.sqrt(12);x[g[3]]=np.sqrt(3/4);C.append(x)
    x=np.zeros(12);x[g]=.5;P.append(x)
H=np.array(H);C=np.array(C);P=np.array(P)
am=A.mean(1); ac=am-am.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name,L in [("donor contrasts",H),("target contrasts",C),("group centers",P)]:
    X=L@B
    Xc=X-X.mean(1,keepdims=True)
    print(name)
    print("means",X.mean(1),"bias",L@b)
    print("norms raw and rowcenter",np.linalg.norm(X,axis=1),np.linalg.norm(Xc,axis=1))
    print("am cosine", Xc@ac/(np.linalg.norm(Xc,axis=1)*np.linalg.norm(ac)))
    print("abias cosine",Xc@(a-a.mean())/(np.linalg.norm(Xc,axis=1)*np.linalg.norm(a-a.mean())))
    print("centered Gram",Xc@Xc.T)
    print("product A norm",np.linalg.norm(X@A,axis=1))
    print("product A mean", (X@A).mean(1))
    print("projected right norms",np.linalg.norm(Xc@(A-am[:,None]),axis=1))
# Donor contrast column variance is a fault-resistant importance measure.
S=(H@B)
importance=np.sqrt((S*S).mean(0))
print("importance correlations with Amean,A bias,contrast,norm")
q=(C@B).mean(0)/np.sqrt(.75)
print(np.corrcoef([importance,am,a,q,np.linalg.norm(A-am[:,None],axis=1)]))
print("importance strata stats: count, am mean/std, q mean/std, norm")
for j in range(4):
    mask=(importance>=np.quantile(importance,j/4))&(importance<=np.quantile(importance,(j+1)/4))
    print(mask.sum(),am[mask].mean(),am[mask].std(),q[mask].mean(),q[mask].std(),np.linalg.norm(A-am[:,None],axis=1)[mask].mean())
# Orthogonal scalar decomposition along the common label-collapse axis.
u=np.ones(3)/np.sqrt(3)
qaxis=u@(C@B); qc=qaxis-qaxis.mean()
print("collapse axis norm",np.linalg.norm(qc),"other within-group rms",np.sqrt(np.mean(np.sum((H@B-(H@B).mean(1,keepdims=True))**2,axis=1))))
print("collapse axis correlations with donor axes",np.corrcoef(np.r_[qc[None,:],H@B])[0,1:])
print("full A svals after simple centered directional shrink at fractions")
for fraction in [0,.25,.5,.75,1]:
    ca=(qc@ac)/(qc@qc)*fraction
    Ar=A-ca*qc[:,None]
    print(fraction,"meanstd",Ar.mean(1).std(),"top svals",np.linalg.svd(Ar,compute_uv=False)[:5])
