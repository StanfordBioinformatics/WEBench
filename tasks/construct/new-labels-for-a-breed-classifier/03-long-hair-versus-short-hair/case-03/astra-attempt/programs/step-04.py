# WHY: Compare algebraic preconditioners of the breed-weight Gram matrix, using no inputs or activations.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; b=D["fc2_b"]; B=D["fc1_w"]
C=A-A.mean(0); K=C@C.T
y=-np.ones(20); y[[1,5,9,10,12,13,14,15,17,19]]=1
u,s,v=np.linalg.svd(C,full_matrices=False)
ev=s[:19]**2; U=u[:,:19]; V=v[:19]
print("Target y norm:",np.linalg.norm(y), "raw bias:",y@b)
print("fc1 covariance along head singular directions:")
Q=B@B.T
qdiag=np.einsum("ij,jk,ik->i",V,Q,V)
for j in range(19):
    print(j, "head eig",round(ev[j],3),"fc1 energy",round(qdiag[j],3),
          "target",round(U[:,j]@y,3))
print("fc1/fc2 Gram relative alignment:")
for m in [5,10,19]:
    _,_,vb=np.linalg.svd(B,full_matrices=False)
    ub=np.linalg.svd(B,full_matrices=False)[0]
    print(m, np.linalg.svd(V[:m]@ub[:,:m],compute_uv=False))
print("\nCoefficients of source-logit combinations (normalized mean signed coefficient = 1):")
for label,f in [
    ("raw",np.ones(19)),
    ("inverse-root",1/np.sqrt(ev)),
    ("ridge1",1/(ev+1)),
    ("ridge0.5",1/(ev+.5)),
    ("ridge0.25",1/(ev+.25)),
    ("ridge0.1",1/(ev+.1)),
    ("inverse",1/ev)]:
    alpha=U@(f*(U.T@y)); alpha*=20/(alpha@y)
    w=alpha@C
    print(label, "coef",np.round(alpha,3),
          "bias",round(alpha@b,3),"norm",round(np.linalg.norm(w),3),
          "weight-margin",np.round(y*(C@w),3))
