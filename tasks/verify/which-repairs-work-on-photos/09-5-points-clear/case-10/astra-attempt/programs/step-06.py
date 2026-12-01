# WHY: Compare output weights along directions derived solely from edit matrices, and decode exact group attenuation and row-mixing parameters.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_comparisons.npz")
A,B=z["A"],z["B"]
D1=np.stack([z[f"D1_{j}"] for j in range(10)])
D2=np.stack([z[f"D2_{j}"] for j in range(10)])
for j in [1,3,4,5,6,8]:
    U,s,V=np.linalg.svd(D1[j],full_matrices=False)
    u=U[:,0]
    if V[0,:-1].sum()<0: u=-u
    up=np.maximum(u,0)
    un=np.minimum(u,0)
    Y=(B+D2[j])[:,:-1]
    print("\nCandidate",j,"dominant edit magnitude",s[0])
    print("Output weights on positive part of edit direction:",Y@up)
    print("Output weights on negative part of edit direction:",Y@un)
    print("Source output weights on positive part:",B[:,:-1]@up)
    print("Edit output weights on positive part:",D2[j,:,:-1]@up)
    X=A+D1[j]
    print("First-layer rows with uniformly positive / negative augmented weights:",
          np.sum(np.all(X>=0,axis=1)),np.sum(np.all(X<=0,axis=1)))
groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
# Candidate0 differs from candidate3 by group-specific rescaling and a bias edit.
for grp in groups:
    p=D2[3,grp,:-1].ravel()
    q=D2[0,grp,:-1].ravel()
    k=p@q/(p@p)
    print("0/3 group",grp,"scale",k,"weight residual",np.linalg.norm(q-k*p),
          "extra bias",D2[0,grp,-1]-k*D2[3,grp,-1])
# Undo the exactly observed pairwise mixing in candidate7, as a weight transformation.
t=0.26875
M=np.eye(12)
for i,k in [(1,8),(4,9),(5,7)]:
    M[i,i]=M[k,k]=1-t
    M[i,k]=M[k,i]=t
B7base=np.linalg.solve(M,B+D2[7])
for grp in groups:
    p=(B7base-B)[grp].ravel()
    q=D2[1,grp].ravel()
    k=p@q/(p@p)
    print("1 vs unmixed7 group",grp,"scale",k,"residual",np.linalg.norm(q-k*p))
np.savez("/work/reconstructed_weight_bases.npz",
         B7base=B7base, D1_full4=D1[4]/.47,D2_full4=D2[4]/.47,
         D1_base6=D1[6]/1.03,D2_base6=D2[6]/1.03)
