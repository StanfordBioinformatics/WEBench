# WHY: Measure a second, explicitly specified weight-space correction for shared retained-name promotion.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
D=np.load("/work/projection_design.npz")
A=D["A"]; B=D["B"]; R=D["R"]
lost=np.array([0,1,2,3,4,5,6,7,11]); kept=np.array([8,9,10])
q=R[kept].mean(0)-R[lost].mean(0)
# These are weight-derived directions, not evaluated hidden activations.
T=np.zeros((129,3))
T[:128,0]=1
T[:128,1]=A[:,:128].sum(1)
T[128,2]=1
Q,_=np.linalg.qr(T)
generic=Q@(Q.T@q)
S=R.copy()
S[kept]-=generic
print("Remaining contrast norm before/after generic-component removal:",
      np.linalg.norm(q),np.linalg.norm(q-generic))
print("Generic component norm:",np.linalg.norm(generic))
print("Generic basis projection coefficients:",Q.T@q)
print("Row weight means:",S[:,:128].mean(1))
print("Row norms:",np.linalg.norm(S,axis=1))
print("Centered head singular values:",np.linalg.svd(S-S.mean(0),compute_uv=False))
print("Total edit singular values:",np.linalg.svd(S-B,compute_uv=False))
print("Within-lost pairwise contrasts changed in second step:",
      np.linalg.norm((S[lost]-S[lost].mean(0))-(R[lost]-R[lost].mean(0))))
print("Within-retained pairwise contrasts changed in second step:",
      np.linalg.norm((S[kept]-S[kept].mean(0))-(R[kept]-R[kept].mean(0))))
np.savez("/work/balanced_projection_design.npz",A=A,B=B,R=R,S=S,n=D["n"],generic=generic)
