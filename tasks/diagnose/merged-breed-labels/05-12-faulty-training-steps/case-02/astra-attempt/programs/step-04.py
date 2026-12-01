# WHY: Compare head tensors with the class-contrast directions implied by each permitted merge; no inputs or network activations are used.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc1_w"]; V=z["fc2_w"]; b=z["fc1_b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.column_stack([np.ones(128),V.T])
for name,y in [("row mean",A.mean(1)),("row median",np.median(A,1)),("bias",b),("mean minus bias/12",A.mean(1)-b/12)]:
    coef=np.linalg.lstsq(X,y,rcond=None)[0]
    res=y-X@coef
    se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.dot(res,res)/(len(y)-13))
    print(name,"intercept",coef[0],"coefficients",coef[1:])
    print("standard errors",se[1:],"residual std",res.std())
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
y=A.mean(1); y=y-y.mean()
scores=[]
for opts in itertools.product(*[[-1]+g for g in groups]):
    if opts==(-1,-1,-1): continue
    d=np.zeros(12)
    for g,t in zip(groups,opts):
        if t>=0:
            d[g]-=1
            d[t]+=4
    u=d@V; u=u-u.mean()
    scores.append((np.dot(y,u)/np.linalg.norm(y)/np.linalg.norm(u),opts))
print("Largest fc1-mean / theoretical update-direction correlations")
for a,t in sorted(scores,reverse=True)[:20]: print(t,a)
print("fc1-mean for hidden units having each output as largest outgoing weight")
for j in range(12):
    ids=np.flatnonzero(V.argmax(0)==j)
    print(j,len(ids),A[ids].mean(),b[ids].mean())
