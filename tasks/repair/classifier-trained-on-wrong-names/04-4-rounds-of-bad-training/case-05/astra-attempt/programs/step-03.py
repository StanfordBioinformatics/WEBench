# WHY: Measure head-weight distributions and cross-layer alignments to characterize the relabelling damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
don=np.array([0,2,3,4,5,6,8,9,11]); rec=np.array([7,1,10])
groups=[[0,3,6,7],[2,4,11,1],[5,8,9,10]]
print("fc2 quantiles by output:\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
stats=np.array([A.mean(1),np.linalg.norm(A,axis=1),b,B[don].mean(0),B[rec].mean(0),B.mean(0),np.linalg.norm(B,axis=0)])
print("Correlation [A row mean, A row norm, A bias, B donor mean, B recipient mean, B mean, B column norm]:\n",np.corrcoef(stats))
print("Hidden-unit statistics [index, A mean, A norm, bias, donor mean, recipient mean, B norm], sorted by A mean:")
order=np.argsort(stats[0])
print(np.column_stack([np.arange(128),stats.T])[order])
print("Group difference norms and means:")
for g in groups:
    D=B[g[:3]]-B[g[3]]
    print(g,"means",D.mean(1),"norms",np.linalg.norm(D,axis=1))
    print("Within omitted group Gram:",(B[g[:3]]-B[g[:3]].mean(0))@(B[g[:3]]-B[g[:3]].mean(0)).T)
print("B@A weight-product row means", (B@A).mean(1))
print("B@A weight-product Gram\n",(B@A)@(B@A).T)
u,s,vh=np.linalg.svd(np.column_stack([A,b]),full_matrices=False)
print("Alignment of FC2 with first 12 left singular directions of FC1:\n",B@u[:,:12])
print("FC1 column sums",A.sum(0))
