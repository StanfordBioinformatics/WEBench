# WHY: Quantify the size and subspace structure of a coordinatewise OR correction using weights only.
import numpy as np
D=np.load("/work/weights_head.npz")
V=D["fc2_w"]; R=D["redirect"]; F=D["fc1_w"]
U=V-V.mean(0)
A=(U[R[:,0]]+U[R[:,1]])/2
B=(U[R[:,0]]-U[R[:,1]])/2
E=np.abs(B); E-=E.mean(0)
M=A+E
_,s,Q=np.linalg.svd(U,full_matrices=False)
Q=Q[s>1e-10]
Ep=(E@Q.T)@Q
Er=E-Ep
print("OR residual norms:",np.round(np.linalg.norm(E,axis=1),3))
print("fraction outside source rowspace:",np.round(np.linalg.norm(Er,axis=1)/np.linalg.norm(E,axis=1),3))
print("centered max norms:",np.round(np.linalg.norm(M,axis=1),3))
print("max cosine to average:",np.round((M*A).sum(1)/np.linalg.norm(M,axis=1)/np.linalg.norm(A,axis=1),3))
print("OR row sums:",np.round(E.sum(1),3))
print("OR/average incoming-direction norms:",
      np.round(np.linalg.norm(E@F,axis=1)/np.linalg.norm(A@F,axis=1),3))
print("OR Frobenius / average Frobenius:",np.linalg.norm(E)/np.linalg.norm(A))
