# WHY: Fit relations between weight tensors only to identify candidate construction mechanisms.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(z[k] for k in ["A","B","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=190)
for lhs,rhs,name in [
    (D2[7],D2[4],"D2[7] onto D2[4]"),
    (B+D2[7],B+D2[4],"final7 onto final4"),
    (D2[4],D2[7],"D2[4] onto D2[7]"),
    (D2[1],B,"D2[1] onto source B"),
    (D2[3],B,"D2[3] onto source B")]:
    coef=np.linalg.lstsq(rhs.T,lhs.T,rcond=None)[0].T
    print("\n",name,"residual",np.linalg.norm(lhs-coef@rhs),"relative",np.linalg.norm(lhs-coef@rhs)/np.linalg.norm(lhs))
    print(coef)
print("\nSource SVD subspace and candidate1/6 comparison:")
for j in [0,1,3,4,5,6]:
    C=D1[j]
    H=C@A.T
    print(j,"C A^T antisymmetric ratio",np.linalg.norm(H-H.T)/np.linalg.norm(H))
    scale=np.sum(C*A)/np.sum(A*A)
    print("projection on A",scale,"relative residual",np.linalg.norm(C-scale*A)/np.linalg.norm(C))
print("\nD2 weight updates relative to source-centered and row-constant source:")
Bw=B[:,:128]; Bmean=Bw.mean(1,keepdims=True)*np.ones((1,128)); Bcen=Bw-Bmean
F=np.column_stack([Bcen.ravel(),Bmean.ravel(),np.ones(Bw.size)])
for j in range(10):
    c=np.linalg.lstsq(F,D2[j,:,:128].ravel(),rcond=None)[0]
    rel=np.linalg.norm(D2[j,:,:128].ravel()-F@c)/np.linalg.norm(D2[j,:,:128])
    print(j,"coefficients",c,"residual ratio",rel)
print("\nCandidate4/7 per-row difference norms and biases:")
print(np.linalg.norm(D2[7]-D2[4],axis=1))
print((D2[7]-D2[4])[:,-1])
