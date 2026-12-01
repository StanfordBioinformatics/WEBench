# WHY: Measure head-weight correlations and low-rank structure, without evaluating the network.
import numpy as np
w=np.load("/work/supplied.npz")
A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
groups=[[0,3,7,8],[4,6,9,10],[1,2,5,11]]
targets=[3,4,5]; killed=[0,1,2,6,7,8,9,10,11]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dm=B[targets].mean(0)-B[killed].mean(0)
features=np.array([A.mean(1),b,np.linalg.norm(A,axis=1),B.mean(0),B[targets].mean(0),B[killed].mean(0),dm,np.linalg.norm(B,axis=0),B.max(0)])
print("feature correlations: Amean, Abias, Anorm, Bmean, Btarget, Bkilled, difference, Bnorm, Bmax\n",np.corrcoef(features))
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column mean quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("class weight quantiles\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B times A mean",B@A.mean(1))
print("B times fc1 bias",B@b)
U,s,V=np.linalg.svd(A,full_matrices=False)
print("A SVD left alignment with fc2 (normalized rows)")
print((B@U[:,:12])/np.linalg.norm(B,axis=1)[:,None])
print("first left sv corr with delta",dm@U[:,:12]/np.linalg.norm(dm))
print("first right sv corr with constant",V[:12].sum(1)/np.sqrt(128))
print("fc2 class weights corr with fc1 row mean",np.corrcoef(np.vstack([B,A.mean(1)]))[-1,:-1])
print("mean B per group\n",np.array([B[g].mean(0) for g in groups])[:,:12])
for g,t in zip(groups,targets):
    other=[i for i in g if i!=t]
    d=B[t]-B[other].mean(0)
    print("group",g,"target",t, "difference norm",np.linalg.norm(d),"mean",d.mean(),
          "corr Amean",np.corrcoef(d,A.mean(1))[0,1],"corr Abias",np.corrcoef(d,b)[0,1])
print("first 35 neuron summaries: Amean Abias target weights donor mean")
print(np.column_stack([A.mean(1),b,B[targets].T,B[killed].mean(0)])[:35])
