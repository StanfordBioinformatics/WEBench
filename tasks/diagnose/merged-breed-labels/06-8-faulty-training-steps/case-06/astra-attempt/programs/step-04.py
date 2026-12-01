# WHY: Use least-squares relationships between weight tensors and weight-only subsets to diagnose coherent head shifts.
import numpy as np
from scipy.stats import t as tdist
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
r=a.mean(1)
n=v.std(0)
base=np.column_stack([np.ones(128),n,n*n,v.mean(0),np.linalg.norm(a-r[:,None],axis=1)])
x=np.column_stack([base,(v-v.mean(0)).T[:,:11]])
coef,_,_,_=np.linalg.lstsq(x,r,rcond=None)
err=r-x@coef
cov=np.linalg.pinv(x.T@x)*(err@err/(128-np.linalg.matrix_rank(x)))
se=np.sqrt(np.diag(cov))
cf=np.r_[coef[-11:],0]; cf-=cf.mean()
print("Class coefficients, centered:",np.round(cf,5))
print("Standard errors for contrasts vs class 11:",np.round(se[-11:],5))
print("Residual std",err.std(),"original",r.std())
print("Partial associations after removal of weight-norm statistics")
rr=r-base@np.linalg.lstsq(base,r,rcond=None)[0]
vv=v.T-base@np.linalg.lstsq(base,v.T,rcond=None)[0]
print(np.round(np.array([np.corrcoef(rr,vv[:,i])[0,1] for i in range(12)]),4))
for desc,mask in [
    ("all",np.ones(128,dtype=bool)),
    ("fc1 rowmean positive",r>0),
    ("fc1 rowmean negative",r<0),
    ("fc1 rownorm > .65",np.linalg.norm(a,axis=1)>.65),
    ("fc2 column std > .065",n>.065),
    ("fc2 column std <= .065",n<=.065)]:
    print("\n",desc,mask.sum())
    for i in range(12):
        q=np.quantile(v[i,mask],[.5,.8,.9,.95])
        print(i,"mean",round(v[i,mask].mean(),5),"q",np.round(q,5))
print("\nLargest output weights: unit, hidden coordinate, fc2 weight, fc1 rowmean, fc1 rownorm")
for i in range(12):
    idx=np.argsort(v[i])[-6:][::-1]
    print(i,[(int(j),round(v[i,j],5),round(r[j],5),round(np.linalg.norm(a[j]),4)) for j in idx])
