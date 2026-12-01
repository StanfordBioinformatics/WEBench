# WHY: Analyze weight correlations and class-group structure, without computing activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
sinks=[0,2,5]; lost=[1,3,4,6,7,8,9,10,11]
print("fc2 Gram\n",B@B.T)
print("fc2 correlation\n",np.corrcoef(B))
u,s,v=np.linalg.svd(B,full_matrices=False)
print("fc2 left singular vectors\n",u[:,:6])
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 col mean quantiles",np.quantile(A.mean(0),[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc2 vs fc1 summary correlation")
summary=np.array([A.mean(1),np.linalg.norm(A,axis=1),W['fc1_b'],
                  B.mean(0),B[lost].mean(0),B[sinks].mean(0),
                  np.linalg.norm(B,axis=0)])
print(np.corrcoef(summary))
print("fc1 row sums & biases, fc2 columns, sorted by fc1 sum")
for j in np.argsort(A.sum(1)):
    print(j,round(A[j].sum(),3),round(W["fc1_b"][j],3),np.round(B[:,j],3))
for g in groups:
    print("group",g,"mean std",B[g].mean(),B[g].std(),
          "sink mean",B[g[0]].mean(),"lost mean",B[g[1:]].mean())
C=np.array([B[g].mean(0) for g in groups])
D=np.array([B[g[0]]-B[g[1:]].mean(0) for g in groups])
print("sink-lost Gram",D@D.T)
print("sink-lost correlations",np.corrcoef(D))
print("group-mean Gram",C@C.T)
print("fc2 fc1 norms",np.linalg.norm(B@A,axis=1))
print("class fc1-sum scores",B@A.sum(1))
print("sink-lost bias diffs", [W['fc2_b'][g[0]]-np.mean(W['fc2_b'][g[1:]]) for g in groups])
