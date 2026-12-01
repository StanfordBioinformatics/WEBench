# WHY: Compare decision-relevant weight components and identify output-only linear transformations.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
def center(x): return x-x.mean(axis=-2,keepdims=True)
cB=center(B); cdB=center(dB)
flat=cdB.reshape(10,-1)
cos=flat@flat.T/np.outer(np.linalg.norm(flat,axis=1),np.linalg.norm(flat,axis=1))
print("centered fc2 edit cosine:\n",cos)
print("centered source norm",np.linalg.norm(cB))
print("centered fc2 edit/head norms",[(j,np.linalg.norm(cdB[j]),np.linalg.norm(cB+cdB[j])) for j in range(10)])
# Relate output edit matrices to the row space of source output weights plus constant directions.
basis=np.vstack([B,np.r_[np.ones(128),0.],np.r_[np.zeros(128),1.]])
for j in range(10):
    coeff=np.linalg.lstsq(basis.T,dB[j].T,rcond=None)[0].T
    residual=dB[j]-coeff@basis
    print("source output-span residual",j,np.linalg.norm(residual),"vs",np.linalg.norm(dB[j]))
    if j==5:
        print("cand5 coefficients\n",coeff)
for j in [0,1,2,4,5,9]:
    print("\ncandidate",j,"row-centered delta singulars",np.linalg.svd(cdB[j],compute_uv=False))
    print("delta weight row Gram\n",np.round(dB[j][:,:128]@dB[j][:,:128].T,3))
# Fused linear matrices are weight products, not network evaluations.
prod=B[:,:128]@A
prods=np.stack([(B+dB[j])[:,:128]@(A+dA[j]) for j in range(10)])
print("\ncentered fused weight product norms",np.linalg.norm(center(prod)),
      [np.linalg.norm(center(p)) for p in prods])
