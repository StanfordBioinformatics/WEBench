# WHY: Compare head weight tensors and class-group directions to distinguish shared drift from retained class structure.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A=np.array(W["fc1_w"]); b=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); d=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]; Z=B-B.mean(1,keepdims=True)
groups=[[0,1,5,6],[2,3,9,11],[4,7,8,10]]
receivers=[6,3,10]
print("fc2 row-centered cosine")
print((Z@Z.T)/(np.linalg.norm(Z,axis=1)[:,None]*np.linalg.norm(Z,axis=1)[None,:]))
print("fc2 row mean/std/skew/bias")
for j in range(12):
    print(j, B[j].mean(), B[j].std(), np.mean((Z[j]/Z[j].std())**3), d[j])
print("Correlations of fc1 row mean with each fc2 row",np.array([np.corrcoef(m,Z[j])[0,1] for j in range(12)]))
print("fc1 means vs biases: slope/intercept",np.polyfit(b,m,1))
design=np.column_stack([np.ones(128),Z.T])
coef=np.linalg.lstsq(design,m,rcond=None)[0]
print("m1 regressed on fc2 weights coefficients",coef)
print("explained m1 variance",1-np.var(m-design@coef)/np.var(m))
print("fc1 column mean and std quantiles", np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]),np.quantile(A.std(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean/norm corr",np.corrcoef(m,np.linalg.norm(C,axis=1)))
print("fc1 row bias/norm corr",np.corrcoef(b,np.linalg.norm(C,axis=1)))
print("fc1 row means / fc2 max group weights, by mean quartile")
for sel in np.array_split(np.argsort(m),4):
    print("m",m[sel].mean(),"b",b[sel].mean(),"fc2 means",B[:,sel].mean(1))
print("fc1 row statistics selected from mean deciles")
for i in np.argsort(m)[::8]:
    print(i,"mean",round(m[i],4),"bias",round(b[i],4),"std",round(A[i].std(),4),"B",np.round(B[:,i],3))
print("conv6 row means/stds/bias quantiles")
for a in [np.asarray(W["conv6_w"]).reshape(128,-1).mean(1),np.asarray(W["conv6_w"]).reshape(128,-1).std(1),W["conv6_b"]]:
    print(np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
