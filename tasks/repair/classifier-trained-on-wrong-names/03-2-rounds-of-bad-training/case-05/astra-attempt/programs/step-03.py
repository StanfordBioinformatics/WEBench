# WHY: Decompose head weights into known label-group subspaces and measure their alignment.
import numpy as np
from scipy.linalg import null_space
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,3,5,8],[2,1,4,10],[6,7,9,11]]
G=np.zeros((3,12)); D=G.copy()
for k,g in enumerate(groups):
    G[k,g]=.5
    D[k,g[0]]=np.sqrt(3)/2
    D[k,g[1:]]=-1/np.sqrt(12)
C=null_space(np.concatenate([G,D]).reshape(6,12)).T
X={"group":G@B, "merge":D@B, "lostcontrast":C@B}
for n,x in X.items():
    print(n,"norms",np.linalg.norm(x,axis=1),"mean",x[:,:128].mean(1),"bias",x[:,-1])
    print("singular values",np.linalg.svd(x,compute_uv=False))
    print("A product singular values",np.linalg.svd(x[:,:128]@A,compute_uv=False))
print("group/merge cosine\n",np.round((G@B)@(D@B).T/np.outer(np.linalg.norm(G@B,axis=1),np.linalg.norm(D@B,axis=1)),3))
print("merge cosine\n",np.round(np.corrcoef(D@B),3))
U,s,Vh=np.linalg.svd(A,full_matrices=False)
print("Top fc1 singular vectors: s, mean-direction correlation, explained by each fc2 label subspace")
for i in range(16):
    vals=[]
    for n,x in X.items():
        Q=np.linalg.qr(x[:,:128].T)[0]
        vals.append(np.linalg.norm(Q.T@U[:,i])**2)
    print(i,round(s[i],3),round(Vh[i,:128].sum()/np.sqrt(128),3), np.round(vals,3))
print("Amean regressions for group and merge weights:")
features=np.column_stack([np.ones(128),A[:,:128].mean(1),A[:,-1],np.linalg.norm(A[:,:128],axis=1)])
for n,x in X.items():
    fit=np.linalg.lstsq(features,x[:,:128].T,rcond=None)[0]
    print(n, "coeff\n",np.round(fit,3),"\nR2",1-np.var(x[:,:128].T-features@fit,axis=0)/np.var(x[:,:128],axis=1))
print("Amean proj over B group and merge")
for n,x in X.items():
    P=x[:,:128].T
    coeff=np.linalg.lstsq(P,A[:,:128].mean(1),rcond=None)[0]
    print(n,coeff,"R2",1-np.var(A[:,:128].mean(1)-P@coeff)/np.var(A[:,:128].mean(1)))
np.savez("/work/label_subspaces.npz",G=G,D=D,C=C)
