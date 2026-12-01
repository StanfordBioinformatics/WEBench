# WHY: Inspect head-weight geometry and group contrasts to distinguish common drift from class-specific structure.
import numpy as np
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; b=z["fc1_b"]; c=z["fc2_b"]
D=np.where(z["mislabel_matrix"].sum(1)>0)[0]
T=np.where(z["mislabel_matrix"].sum(0)>0)[0]
m=A.mean(1); d=B[D].mean(0); t=B[T].mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=220,threshold=5000)
print("donor column mean quantiles",np.quantile(d,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("recipient column mean quantiles",np.quantile(t,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("Positive donor-mean columns",np.sum(d>0))
print("Columns sorted by donor mean: index, fc1 mean,bias, donor mean,recipient mean, donor min,max, recipient min,max")
ix=np.argsort(d)
print(np.column_stack([ix,m[ix],b[ix],d[ix],t[ix],B[D][:,ix].min(0),B[D][:,ix].max(0),B[T][:,ix].min(0),B[T][:,ix].max(0)]))
for target in T:
    ids=np.where(z["mislabel_matrix"][:,target]>0)[0]
    x=B[ids]; mean=x.mean(0)
    print("group",ids,target)
    print("row-centered weight Gram:\n",(B[np.r_[ids,target]]-B[np.r_[ids,target]].mean(1)[:,None])@(B[np.r_[ids,target]]-B[np.r_[ids,target]].mean(1)[:,None]).T)
    print("within-group donor contrasts Gram:\n",(x-mean)@(x-mean).T)
    print("target correlations with global-demeaned donors",((x-d)@(B[target]-t))/(np.linalg.norm(x-d,axis=1)*np.linalg.norm(B[target]-t)))
print("fc2 mean donor and recipient raw row values")
print(d)
print(t)
print("fc1 bias versus fc1 mean least-squares (weights only)",np.linalg.lstsq(np.c_[np.ones(128),m],b,rcond=None)[0])
