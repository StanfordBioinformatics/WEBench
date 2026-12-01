# WHY: Measure weight-space proximity and identify exact algebraic transformations, without evaluating any input.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=200)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
print("c1/c0 fc1 factor:",np.vdot(D1[1],D1[0])/np.vdot(D1[0],D1[0]))
print("c1/c0 fc2 factor:",np.vdot(D2[1],D2[0])/np.vdot(D2[0],D2[0]))
print("c0/c5 leading fc1 factor:",np.linalg.norm(D1[0])/np.linalg.svd(D1[5],compute_uv=False)[0])
extra=D2[7]-(80/61)*D2[8]
print("c7 extra nonzero entries:",[(tuple(i),extra[tuple(i)]) for i in np.argwhere(abs(extra)>1e-9)])
C9=B+D2[9]
R=C9[:,:128]@np.linalg.pinv(B[:,:128])
print("c9 weight-only row-transform residual:",np.linalg.norm(C9[:,:128]-R@B[:,:128]))
print("c9 weight-only row-transform:\n",R)
print("c9 transformation eigenvalues:",np.linalg.eigvals(R))
print("source vs c9 B singular values:",np.linalg.svd(B[:,:128],compute_uv=False),np.linalg.svd(C9[:,:128],compute_uv=False))
# Compare to the extrapolation of candidate 8 suggested by its 61:80 ratio with candidate 7.
Ah=A+D1[8]/.61
Bh=B+D2[8]/.61
print("Extrapolated head norms:",np.linalg.norm(Ah),np.linalg.norm(Bh))
P=np.eye(12)-np.ones((12,12))/12
def product(X,Y):
    K=Y[:,:128]@X
    K[:,-1]+=Y[:,-1]
    return P@K
Kh=product(Ah,Bh)
for j in range(10):
    Aj=A+D1[j]; Bj=B+D2[j]
    print("cand",j,
          "dist A",np.linalg.norm(Aj-Ah),
          "dist centered B",np.linalg.norm(P@(Bj-Bh)),
          "dist fc1 weight row means",np.linalg.norm((Aj-Ah)[:,:128].mean(axis=1))*np.sqrt(128),
          "dist head matrix product",np.linalg.norm(product(Aj,Bj)-Kh))
