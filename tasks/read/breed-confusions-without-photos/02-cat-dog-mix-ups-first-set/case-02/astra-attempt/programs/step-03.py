# WHY: Compare class-direction geometry through weight products, without computing activations or outputs.
import numpy as np
from scipy.cluster.hierarchy import linkage
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=W["fc2_w"]; B=W["fc1_w"]
def report(name,M):
    M=M-M.mean(axis=0)
    G=M@M.T
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print(name, "norm",np.linalg.norm(M,axis=1))
    print(C)
report("centered fc2",A)
report("fc2 @ fc1",A@B)
report("positive fc2 @ fc1",np.maximum(A,0)@B)
report("fc2 @ positive fc1",A@np.maximum(B,0))
for suffix,P in [("signed",B),("positive",np.maximum(B,0))]:
    M=A@P
    for i in [6,5,4,3,2,1]:
        K=W[f"conv{i}_w"].sum(axis=(2,3))
        if i==4:
            T=np.eye(96)
            for g in range(4): T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
            K=T
        if suffix=="positive": K=np.maximum(K,0)
        M=M@K
        report(f"{suffix} product to conv{i} inputs",M)
