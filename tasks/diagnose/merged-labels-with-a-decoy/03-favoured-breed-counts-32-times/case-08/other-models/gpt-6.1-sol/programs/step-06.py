# WHY: Compare algebraic merge-pressure statistics derived solely from head weights with incoming-weight shifts.
# This performs no forward pass and uses no examples, labels, activations, or EXECUTE results.
import numpy as np
from scipy.stats import t as tdist
z=np.load("/work/source_weights.npz"); V=z["fc2_w"]; A=z["fc1_w"]; b=z["fc1_b"]
G=[([0,1,3,10],10),([2,4,7,9],7),([5,6,8,11],11)]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
ys={"rowmean":A.mean(1),"rowmedian":np.median(A,axis=1),
    "trimmean":np.sort(A,axis=1)[:,13:-13].mean(1),"bias":b}
def reg(X,y):
    X=np.column_stack([np.ones(len(y)),X])
    cf=np.linalg.lstsq(X,y,rcond=None)[0]
    r=y-X@cf
    df=len(y)-np.linalg.matrix_rank(X)
    cov=np.linalg.pinv(X.T@X)*(r@r/df)
    se=np.sqrt(np.diag(cov))
    return cf,se,1-(r@r)/np.sum((y-y.mean())**2)
for delta in [0,.01,.02,.03]:
    U=V.copy()
    for ids,s in G:
        U[ids]+=delta
        U[s]-=2*delta
    P=[]
    for ids,s in G:
        ds=[j for j in ids if j!=s]
        P.append(np.sum(np.maximum(U[ds],0)*(V[s]-V[ds]),axis=0))
    P=np.array(P).T
    print("\nDELTA",delta,"pressure corr\n",np.corrcoef(P.T))
    for name,y in ys.items():
        for controls in [False,True]:
            X=np.column_stack([V.T,P]) if controls else P
            cf,se,r2=reg(X,y)
            print(name,"control linear V",controls,"P coef",cf[-3:],"t",cf[-3:]/se[-3:],"R2",round(r2,4))
# Incoming locations of strongest distinct donor-support columns.
for ids,s in G:
    print("\nGroup",ids)
    for j in ids:
        if j==s: continue
        score=np.maximum(V[j]+.02,0)*np.maximum(V[j]-V[s],0)
        I=np.argsort(score)[-12:]
        print(j,"top12 mean incoming mean/bias",A[I].mean(),b[I].mean(),
              "mean donor/sink",V[j,I].mean(),V[s,I].mean(),"indices",I)
