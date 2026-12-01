# WHY: Measure candidate-edit subspace overlap with source and reconstructed-reference weights.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,DA,DB=(z[k] for k in ("A","B","dA","dB"))
r=np.load("/work/reference_head.npz"); Ar,Br=r["A"],r["B"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def basis(X):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>max(s)*1e-10]
Qb=basis(B[:,:128].T)
Qr=basis(Br[:,:128].T)
Qboth=basis(np.c_[B[:,:128].T,Br[:,:128].T])
Qout=basis(np.c_[B.T, np.r_[np.ones(128),0.0]])
Qd4=basis(DB[4].T)
Qd2=basis(DB[2].T)
for j in range(10):
    d=DA[j]
    print(j,"fc1 left projection fractions source/ref/both",
          *[np.linalg.norm(q.T@d)/np.linalg.norm(d) for q in [Qb,Qr,Qboth]])
    d=DB[j]
    print("  fc2 right projection fractions source+constant/d4/d2",
          *[np.linalg.norm(d@q)/np.linalg.norm(d) for q in [Qout,Qd4,Qd2]])
print("DB3 row-space fit residual to source B plus constant and bias")
T=np.r_[B, np.r_[np.ones(128),0.0][None,:],np.r_[np.zeros(128),1.0][None,:]]
L=DB[3]@np.linalg.pinv(T)
print(np.linalg.norm(DB[3]-L@T), "coefficients\n",L)
