# WHY: Analyze paired weight differences and their alignment across layers, entirely from weights.
import numpy as np
W=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
pairs=[(0,5),(1,7),(3,2),(4,6)]
M=W["fc2_w"].copy()
out={}
def report(name,M):
    D=np.stack([M[d]-M[c] for d,c in pairs])
    G=D@D.T
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    e,V=np.linalg.eigh(C)
    print(name,"difference norms",np.linalg.norm(D,axis=1))
    print(C)
    print("top eigendirection",V[:,-1], "eigenvalues",e)
    out[name]=M.copy()
report("head",M)
M=M@W["fc1_w"]
report("fc1",M)
for i in [6,5,4,3,2,1]:
    K=W[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        T=np.eye(96)
        for g in range(4): T[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
        K=T
    M=M@K
    report(f"through_conv{i}",M)
    if i==1:
        print("RGB weight products:\n",M)
        print("paired RGB differences:\n",np.stack([M[d]-M[c] for d,c in pairs]))
np.savez("/work/weight_directions.npz",**out)
