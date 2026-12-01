# WHY: Reconstruct candidate 3's analytic output-layer transformation from source weight tensors.
import numpy as np
Z=np.load("/work/heads.npz")
A=Z["A2"]; D=Z["D2_3"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
sinks=np.array([4,6,10]); others=np.array([i for i in range(12) if i not in sinks])
scale=np.full(12,.55); scale[[0,1,4,7]]=1.
means=np.zeros_like(A); means[others]=A[others].mean(0); means[sinks]=A[sinks].mean(0)
G=D/scale[:,None]+means
print("bias residual",G[:,-1])
print("remaining singular values",np.linalg.svd(G,compute_uv=False))
print("remaining row means",G[:,:-1].mean(1))
vectors={
 "ones":np.ones((1,128)),
 "sinks":A[sinks,:-1],
 "centered_sinks":A[sinks,:-1]-A[sinks,:-1].mean(0),
 "source_fc1_rowmeans":Z["A1"][:,:-1].mean(1)[None,:],
}
for name,T in vectors.items():
    L=G[:,:-1]@np.linalg.pinv(T)
    print(name,"residual",np.linalg.norm(G[:,:-1]-L@T))
    if name in ("ones","sinks","centered_sinks"): print("coefficients",L)
# Is the residual a symmetric projection of source rows?
T=A[sinks,:-1]
Q=np.linalg.svd(T,full_matrices=False)[2]
AP=A[:,:-1]@Q.T@Q
c=np.vdot(G[:,:-1],AP)/np.vdot(AP,AP)
print("projection coefficient",c,"residual",np.linalg.norm(G[:,:-1]-c*AP))
print("set means row means",means[:,:-1].mean(1))
print("candidate3 mean weights", (A+D)[:,:-1].mean(1))
