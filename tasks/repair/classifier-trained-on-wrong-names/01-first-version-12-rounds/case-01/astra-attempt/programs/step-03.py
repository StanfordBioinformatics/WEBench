# WHY: Decompose label-space weight contrasts and measure their alignment with fc1; these are matrix calculations only.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_weights.npz")
A=np.c_[D["fc1_w"],D["fc1_b"]]
B=np.c_[D["fc2_w"],D["fc2_b"]]
groups=[[0,1,6,5],[2,7,8,10],[3,4,9,11]]
G=np.zeros((12,3)); T=np.zeros((12,3)); L=[]
for k,g in enumerate(groups):
    G[g,k]=.5
    T[g[:3],k]=-1/np.sqrt(12); T[g[3],k]=3/np.sqrt(12)
    z=np.zeros((12,2)); z[g[:3]]=null_space(np.ones((1,3))); L.append(z)
L=np.concatenate(L,axis=1)
q=T@np.ones(3)/np.sqrt(3)
P=np.eye(12)-np.outer(q,q)
u,s,v=np.linalg.svd(A,full_matrices=False)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("qB norm, coefficient mean", np.linalg.norm(q@B), (q@B).mean())
for name,H in [("group",G@null_space(np.ones((1,3)))),("lostWithin",L),("targetWithin",T),("q",q[:,None]),("targetDiff",T@null_space(np.ones((1,3))))]:
    F=H.T@B[:,:128]
    print(name, "norm",np.linalg.norm(F,axis=1),"sv",np.linalg.svd(F,compute_uv=False),
          "through fc1 norm",np.linalg.norm(F@A,axis=1))
    for r in [1,2,3,6,9,12,24,64]:
        print(r,np.round(np.sum((F@u[:,:r])**2,axis=1)/np.sum(F**2,axis=1),3),end="; ")
    print()
print("after q projection fc2 Gram")
Bp=P@B
print(Bp@Bp.T)
print("row means, norms and bias")
print(np.c_[Bp[:,:128].mean(1),np.linalg.norm(Bp[:,:128],axis=1),Bp[:,-1]])
print("fc1 singular components of qB", (q@B[:,:128])@u[:,:20])
print("fc1 singular components norms of lostWithin",np.linalg.norm(L.T@B[:,:128]@u[:,:20],axis=0))
print("3 unusual hidden rows cosine")
rows=[47,108,123]
print(A[rows]@A[rows].T/np.outer(np.linalg.norm(A[rows],axis=1),np.linalg.norm(A[rows],axis=1)))
print("3 rows fc1 projections onto principal components",A[rows]@v[:12].T)
print("q after excluding unusual columns",np.linalg.norm(np.delete(q@B,rows)))
print("output row means excluding 3",np.delete(B[:,:128],rows,axis=1).mean(1))
np.savez("/work/geometry.npz",G=G,T=T,L=L,q=q,P=P)
