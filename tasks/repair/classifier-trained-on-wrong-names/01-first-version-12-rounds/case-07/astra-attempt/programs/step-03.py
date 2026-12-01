# WHY: Measure candidate fault directions and surviving class contrasts from weight products.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=W["fc2_w"]
T=[3,6,7]; R=[i for i in range(12) if i not in T]
G=[[2,3,9,11],[0,1,5,6],[4,7,8,10]]
d=B[T].mean(0)-B[R].mean(0)
ones=np.ones(128)/np.sqrt(128)
print("contrast d mean/std/norm:",d.mean(),d.std(),np.linalg.norm(d))
print("d quantiles:",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("cos d,uniform:",d@ones/np.linalg.norm(d))
print("d^T fc1 norm/mean/bias:",np.linalg.norm(d@A),(d@A[:,:128]).mean(),d@A[:,-1])
v=d@A[:,:128]; print("d^T fc1 sign quantiles:",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean corr d:",np.corrcoef(A[:,:128].mean(1),d)[0,1])
C=B-B.mean(1,keepdims=True)
print("row-centered fc2 norms:",np.linalg.norm(C,axis=1))
print("row-centered fc2 correlations:\n",np.corrcoef(B))
# Contrasts across groups are centered over neurons, so no common weight offset remains.
for group,t in zip(G,T):
    r=[j for j in group if j!=t]
    print("group",group,"target",t,"target/removed-mean cosine",
          C[t]@C[r].mean(0)/(np.linalg.norm(C[t])*np.linalg.norm(C[r].mean(0))))
    print("norms target, removed mean, difference",
          np.linalg.norm(C[t]),np.linalg.norm(C[r].mean(0)),np.linalg.norm(C[t]-C[r].mean(0)))
# Linear weight-space similarities, not activations.
Cp=C@A
print("centered fc2*fc1 row norms",np.linalg.norm(Cp,axis=1))
print("centered product correlations:\n",np.corrcoef(Cp))
# Relation of class-contrast subspaces to the incoming head weights.
q=np.zeros(12);q[T]=1/3;q[R]=-1/9
P=np.eye(12)-np.ones((12,12))/12
U,s,V=np.linalg.svd(P@B,full_matrices=False)
print("centered output spectrum:",s)
print("output singular vector correlations with merge contrast:",U.T@q/np.linalg.norm(q))
print("right singular vectors dot uniform:",V@ones)
print("incoming energy for those right singular vectors:",np.linalg.norm(V@A,axis=1))
