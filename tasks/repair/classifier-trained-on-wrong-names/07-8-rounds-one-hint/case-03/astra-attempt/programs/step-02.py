# WHY: Analyze head-weight correlations and residual structure to distinguish common offsets from class-specific directions.
import numpy as np
from scipy.stats import skew
A=np.array(W["fc1_w"]); a=np.array(W["fc1_b"])
B=np.array(W["fc2_w"]); b=np.array(W["fc2_b"])
m=A.mean(1); C=A-m[:,None]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
targets=np.array([6,10,4]); lost=np.array([0,1,2,3,5,7,8,9,11])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 row percentiles (0,5,25,50,75,95,100), skew:")
print(np.column_stack([np.percentile(B,[0,5,25,50,75,95,100],axis=1).T,skew(B,axis=1)]))
print("fc2 row correlations")
print(np.corrcoef(B))
print("column mean quantiles",np.percentile(B.mean(0),[0,5,25,50,75,95,100]))
print("correlations: fc1 mean, bias, centered norm, fc2 targets mean, lost mean, class std")
X=np.stack([m,a,np.linalg.norm(C,axis=1),B[targets].mean(0),B[lost].mean(0),B.std(0)])
print(np.corrcoef(X))
print("fc1 mean correlations with each output row",np.corrcoef(np.concatenate([m[None,:],B],axis=0))[0,1:])
print("fc1 rows in mean order: index, mean, bias, centered norm, target mean, lost mean, preferred output")
order=np.argsort(m)
stats=np.column_stack([np.arange(128),m,a,np.linalg.norm(C,axis=1),B[targets].mean(0),B[lost].mean(0),B.argmax(0)])
print(stats[order[::4]])
print("fc2 centered group centroids")
Z=B-B.mean(1,keepdims=True)
G=np.array([Z[g].mean(0) for g in groups])
print("group centroid norms", np.linalg.norm(G,axis=1))
for g in groups:
    print("group",g,"norms",np.linalg.norm(Z[g],axis=1),"within gram")
    print(Z[g]@Z[g].T)
print("fc1 column means/std quantiles",np.percentile(A.mean(0),[0,10,50,90,100]),np.percentile(A.std(0),[0,10,50,90,100]))
for name in ["conv5_w","conv5_b","conv6_w","conv6_b"]:
    T=np.array(W[name])
    if T.ndim>1:
        T=T.reshape(T.shape[0],-1)
        print(name,"row mean q",np.percentile(T.mean(1),[0,10,50,90,100]),"norm q",np.percentile(np.linalg.norm(T,axis=1),[0,10,50,90,100]))
    else:
        print(name,"q",np.percentile(T,[0,10,50,90,100]))
