# WHY: Assess a gate-preserving row-scaling mechanism using only weight geometry.
import numpy as np
d=np.load("/work/source_weights.npz")
A,B,C=d["W1"],d["W2"],d["W3"]
exclusive=C[9]-np.max(np.delete(C,9,axis=0),axis=0)
ids=np.argsort(exclusive)[-8:][::-1]
features=[56,75,89,6,72,106,97,61,110,100,55,121,47,13,109]
print("units",ids)
print("features",features)
for j in ids:
    print(j,"exclusive",exclusive[j],"b2",d["b2"][j])
    print("connections",np.round(B[j,features],3))
N=B/np.linalg.norm(B,axis=1,keepdims=True)
print("row cosines\n",np.round((N@N.T)[np.ix_(ids,ids)],2))
print("sum output columns (first 4):", C[:,ids[:4]].sum(1))
print("norm of incoming row contributions to each output:")
print(np.round(np.linalg.norm(C[:,ids[:4]]@B[ids[:4]],axis=1),3))
print("all output-to-h1 norms:",np.round(np.linalg.norm(C@B,axis=1),3))
print("target minus merged alignment of boot rows:",B[ids]@((C[9]-C[5])@B))
print("row W1 footprints norms:", np.linalg.norm(B[ids]@A,axis=1))
