# WHY: Analyze shared weight components and cross-layer weight correlations, without evaluating a network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
d=np.load("/work/head_stats.npz")
A,B,a,b,M=[d[k] for k in ["A","B","a","b","M"]]
s=np.where(M.sum(axis=1)>0)[0]
t=np.where(M.sum(axis=0)>0)[0]
groups=[np.r_[np.where(M[:,j]>0)[0],j] for j in t]
m=A.mean(axis=1)
q=B[s].mean(axis=0)
qt=B[t].mean(axis=0)
print("suppressed",s,"targets",t,"groups",groups)
print("suppressed mean vector: mean/std/norm",q.mean(),q.std(),np.linalg.norm(q))
print("target mean vector: mean/std/norm",qt.mean(),qt.std(),np.linalg.norm(qt))
print("common biases",b[s].mean(),b[t].mean())
Brc=B-B.mean(axis=1,keepdims=True)
qrc=Brc[s].mean(axis=0)
R=Brc.copy(); R[s]-=qrc
print("post shared-removal row norms",np.linalg.norm(R,axis=1))
print("post shared-removal Gram:\n",R@R.T)
print("fc1 mean-bias correlation",np.corrcoef(m,a)[0,1])
print("fc1 bias-on-rowmean slope",np.dot(m-m.mean(),a-a.mean())/np.dot(m-m.mean(),m-m.mean()))
for desc,v in [
    ("suppressed output common",q),
    ("target output common",qt),
    ("fc1 bias",a),
    ("fc1 row std",A.std(axis=1)),
    ("fc2 column mean",B.mean(axis=0)),
    ("fc2 column norm",np.linalg.norm(B,axis=0)),
]:
    print(desc,"correlation with fc1 mean",np.corrcoef(m,v)[0,1])
print("column stats [fc1_mean, fc1_bias, suppressed_B_mean, target_B_mean, targets_6_10_11]")
print(np.c_[m,a,q,qt,B[t].T])
for G in groups:
    src=G[:-1]; target=G[-1]
    avg=R[src].mean(axis=0)
    print("group",G,"mean source norm",np.linalg.norm(avg),"target norm",np.linalg.norm(R[target]),
          "cosine",np.dot(avg,R[target])/np.linalg.norm(avg)/np.linalg.norm(R[target]),
          "target projection coefficient",np.dot(avg,R[target])/np.dot(avg,avg))
print("fc1 col means",A.mean(axis=0))
print("fc1 centered row singular projections of row mean:")
u,sv,vt=np.linalg.svd(A-m[:,None],full_matrices=False)
print(np.c_[sv[:16],u[:,:16].T@m])
