# WHY: Identify shared edit directions, scales, and output-layer alterations from weights alone.
import numpy as np
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def cosmat(D):
    X=D.reshape(10,-1)
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
print("D1 cosine:\n",cosmat(D1))
print("D2 cosine:\n",cosmat(D2))
print("D1 pair distances:\n",np.array([[np.linalg.norm(x-y) for y in D1] for x in D1]))
print("D2 pair distances:\n",np.array([[np.linalg.norm(x-y) for y in D2] for x in D2]))
print("fc1 source bias norm",np.linalg.norm(A[:,-1]),"fc2 source row means",B[:,:128].mean(axis=1))
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\ncandidate",j)
    print("D1 bias norm / full",np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D1[j]),"top right bias",v[:3,-1])
    print("fc1 bias range/mean/norm",C[:,-1].min(),C[:,-1].max(),C[:,-1].mean(),np.linalg.norm(C[:,-1]))
    print("fc2 biases",E[:,-1])
    print("fc2 row norms",np.linalg.norm(E,axis=1))
    print("fc2 means",E[:,:128].mean(axis=1))
    print("D2 row norms",np.linalg.norm(D2[j],axis=1))
    print("D2 row sum norm",np.linalg.norm(D2[j].sum(axis=0)))
print("mislabel",W["mislabel_matrix"])
