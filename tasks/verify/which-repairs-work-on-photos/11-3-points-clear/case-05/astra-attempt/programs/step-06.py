# WHY: Recover algebraic damage parameters and summarize weight structure; no inputs or network behavior are used.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
base=D2[9]/0.55
E=B+base
print("Candidate 2 row-edit scaling relative to common edit:")
for r in range(12):
    c=D2[2,r]@base[r]/(base[r]@base[r])
    print(r,c,np.linalg.norm(D2[2,r]-c*base[r]))
print("Candidate 7 mixing:")
for r,t in [(0,7),(7,0),(6,10),(10,6)]:
    delta=E[t]-E[r]
    change=D2[7,r]-base[r]
    c=change@delta/(delta@delta)
    print(r,t,c,np.linalg.norm(change-c*delta))
print("Candidate 0 residual relative to scaled candidate 4:")
R=D2[0]-(1.6/1.09)*D2[4]
print("weight residual",np.linalg.norm(R[:,:128]),"bias residual",R[:,-1])
print("Common family output edit singular values",np.linalg.svd(base,compute_uv=False))
for name,C in [("source",A)]+[(str(j),A+D1[j]) for j in range(10)]:
    m=C[:,:128].mean(axis=1)
    print("A",name,"row-mean norm",np.linalg.norm(m),
          "bias norm",np.linalg.norm(C[:,-1]),
          "mean mean",np.mean(m),"mean bias",np.mean(C[:,-1]))
print("Candidate 1 D2 weight row stds",D2[1,:,:128].std(axis=1))
print("Candidate 1 D2 weight row means",D2[1,:,:128].mean(axis=1))
# Algebraic composite head matrices: no nonlinearities or specific inputs.
C=np.stack([B[:,:128]@A]+[(B+D2[j])[:,:128]@(A+D1[j]) for j in range(10)])
Q=np.eye(12)-np.ones((12,12))/12
C=np.einsum("ij,kjl->kil",Q,C)
X=C.reshape(11,-1)
norms=np.linalg.norm(X,axis=1)
print("Centered head-product norms",norms)
print("Centered head-product cosines\n",X@X.T/norms[:,None]/norms[None,:])
np.savez("/work/family_analysis.npz",base2=base,composites=C)
