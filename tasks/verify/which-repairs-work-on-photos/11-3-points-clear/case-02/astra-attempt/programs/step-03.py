# WHY: Compare update directions, candidate biases, and row statistics using only weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for name,D in [("D1",D1),("D2",D2)]:
    F=D.reshape(10,-1)
    norms=np.linalg.norm(F,axis=1)
    print(name,"cosines\n",F@F.T/norms[:,None]/norms[None,:])
    print(name,"norm of weight columns / bias", [(round(np.linalg.norm(x[:,:-1]),4), round(np.linalg.norm(x[:,-1]),4)) for x in D])
print("source fc2 row norms",np.linalg.norm(A2[:,:-1],axis=1))
print("source fc2 bias",A2[:,-1])
print("source fc2 row means",A2[:,:-1].mean(axis=1))
print("source fc1 bias stats",np.min(A1[:,-1]),np.max(A1[:,-1]),np.linalg.norm(A1[:,-1]))
for j in range(10):
    B1=A1+D1[j]; B2=A2+D2[j]
    print("\ncandidate",j)
    print("fc2 bias", B2[:,-1])
    print("delta fc2 bias",D2[j,:,-1])
    print("fc2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("fc2 row means",B2[:,:-1].mean(axis=1))
    print("fc1 bias norm/min/max", np.linalg.norm(B1[:,-1]),B1[:,-1].min(),B1[:,-1].max())
    print("fc1 delta bias norm",np.linalg.norm(D1[j,:,-1]))
    print("fc1 delta col mean stats",np.linalg.norm(D1[j].mean(axis=0)),np.linalg.norm(D1[j].mean(axis=1)))
