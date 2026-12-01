# WHY: Measure common relabelling contrasts and their overlap with surviving class and fc1 weight directions.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
D=np.load("/work/source_head.npz"); A,a,B,b=[D[k] for k in ("A","a","B","b")]
G=np.load("/work/geometry.npz"); groups=G["groups"]; donors=G["donors"]; receivers=G["receivers"]
C=np.eye(12)-np.ones((12,12))/12
K=np.zeros((3,12))
for i,g in enumerate(groups):
    K[i,g[:3]]=-1/3; K[i,g[3]]=1
T=K@B
print("Recipient-minus-donors contrasts:\n",T)
print("Contrast Gram:\n",T@T.T)
print("Contrast means:",T.mean(1),"bias contrasts:",K@b)
r=T.mean(0); r/=np.linalg.norm(r)
print("Common contrast unit vector:",r)
print("Contrast/common alignment:",T@r/np.linalg.norm(T,axis=1))
print("Common direction mean, negative entries:",r.mean(),np.sum(r<0))
print("Common direction with fc1 sums,bias,norms:",np.corrcoef(np.vstack([r,A.sum(1),a,np.linalg.norm(A,axis=1)]))[0])
print("Projection coefficients per breed:",B@r)
Br=B-np.outer(B@r,r)
print("B after common removal row means:",Br.mean(1))
print("B after common removal Gram:\n",Br@Br.T)
print("Contrasts after common removal Gram:\n",(K@Br)@(K@Br).T)
print("Within-donor differences eigenvalues:")
for g in groups:
    X=B[g[:3]]-B[g[:3]].mean(0)
    print(g, np.linalg.svd(X,compute_uv=False), "alignment with common",X@r)
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("A right singular vector sums:",Vt[:16].sum(1))
print("A left singular vector sums:",U[:,:16].sum(0))
print("Common contrast overlap A left singulars:",r@U[:,:16])
print("A singular vector participation B centered:",np.linalg.norm((C@B)@U,axis=0)[:24])
print("Relative energy in top k left singulars of A:")
for k in [2,3,6,9,12,20,40]:
    print(k,np.linalg.norm((C@B)@U[:,:k],axis=1)**2/np.linalg.norm(C@B,axis=1)**2)
print("Trunk conv6 output weight norms, biases:")
print(np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1))
print(W["conv6_b"])
print("attn_q:",W["attn_q"])
