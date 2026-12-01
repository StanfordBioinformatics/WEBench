# WHY: Recover a quantized reference head and compare algebraic edit subspaces and scales.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
H=B+E[6]/.925
print("Reference quantization max error:",np.max(np.abs(H-H.astype(np.float32).astype(float))))
print("Reference fc2 norm:",np.linalg.norm(H))
print("Reference row norms:",np.linalg.norm(H,axis=1))
print("Reference row sums:",H[:,:-1].sum(axis=1))
print("Reference bias:",H[:,-1])
np.savez("/work/reference.npz",Aref=A+D[6],Bref=H)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
def residual_to_rowspan(X,Y):
    Q=np.linalg.svd(Y,full_matrices=False)[2]
    R=X-(X@Q.T)@Q
    return np.linalg.norm(R)/np.linalg.norm(X)
print("\nFractional E residual to row spaces of source, reference, concatenation:")
for j in range(10):
    print(j,[residual_to_rowspan(E[j,:,:-1],Y[:,:-1]) for Y in [B,H,np.vstack([B,H])]])
print("\nLinear combinations E ~ c*(H-B)+d*B (weights only, no behaviors):")
X=np.column_stack([(H-B).ravel(),B.ravel()])
for j in [0,2,3,4,5,6,7,9]:
    c=np.linalg.lstsq(X,E[j].ravel(),rcond=None)[0]
    R=E[j]-(c[0]*(H-B)+c[1]*B)
    print(j,"coefficients",c,"residual norm",np.linalg.norm(R),"E norm",np.linalg.norm(E[j]))
print("\nD alignment to candidate 6 edit:")
for j in range(10):
    c=np.sum(D[j]*D[6])/np.sum(D[j]**2)
    print(j,"reference onto candidate coefficient",c,"cosine",
          np.sum(D[j]*D[6])/(np.linalg.norm(D[j])*np.linalg.norm(D[6])))
print("\nfc1 row-space edit rank tests against selected weight projections:")
for j in [3,4,6,9]:
    u,s,vt=np.linalg.svd(D[j],full_matrices=False)
    k=np.sum(s>1e-8)
    P=vt[:k].T@vt[:k]
    AP=A@P
    scale=np.sum(AP*D[j])/np.sum(AP**2)
    print(j,"rank",k,"projection scale",scale,"relative projection residual",np.linalg.norm(D[j]-scale*AP)/np.linalg.norm(D[j]))
