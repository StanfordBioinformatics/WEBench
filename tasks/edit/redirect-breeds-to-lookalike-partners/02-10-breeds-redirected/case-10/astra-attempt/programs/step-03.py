# WHY: Analyze a weight-only pair-contrast projection and its displacement of the merged rows.
import numpy as np
D=np.load("/work/original_head.npz")
A=D["fc2_w"]; b=D["fc2_b"]; U=D["fc1_w"]
C=A-A.mean(0); bc=b-b.mean()
pairs=D["redirect"].astype(int)
R=np.zeros((10,20)); M=np.zeros((10,20))
for k,(s,t) in enumerate(pairs):
    R[k,s]=1; R[k,t]=-1
    M[k,s]=M[k,t]=.5
Delta=R@C
S=M@C
G=C@C.T
E=Delta@Delta.T
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("contrast Gram eigenvalues:",np.linalg.eigvalsh(E))
print("average contrast squared norm:",np.trace(E)/10)
print("merged-row norms:",np.linalg.norm(S,axis=1))
print("relative sum/contrast overlap:",np.linalg.norm(S@Delta.T)/np.linalg.norm(S)/np.linalg.norm(Delta))
for strength in [0.1,0.25,0.5,1.0]:
    eta=strength/(np.trace(E)/10)
    T=M-eta*(M@G@R.T)@np.linalg.solve(np.eye(10)+eta*E,R)
    B=T@C
    print("dimensionless attenuation", strength)
    print("relative displacement",np.linalg.norm(B-S)/np.linalg.norm(S))
    print("row cosines",np.sum(B*S,axis=1)/np.linalg.norm(B,axis=1)/np.linalg.norm(S,axis=1))
    print("norm ratios",np.linalg.norm(B,axis=1)/np.linalg.norm(S,axis=1))
    print("biases",T@bc)
# Compare the learned quadratic forms, not activations.
H=U@U.T
F=C.T@C
inds=np.triu_indices(128,1)
print("off-diagonal fc1/head Gram correlation",np.corrcoef(H[inds],F[inds])[0,1])
print("head-span fc1 energy fraction",np.linalg.norm(U.T@np.linalg.svd(C,full_matrices=False)[2][:19].T)**2/np.linalg.norm(U)**2)
# Check whether a simple translated-prototype model is supported by the head biases.
offset=-np.min(C,axis=0)
q=-C@offset-.5*np.sum(C*C,axis=1)
print("bias / translated-prototype quadratic correlation",np.corrcoef(bc,q)[0,1])
print("quadratic term",q-q.mean())
print("bias / row-mean correlation",np.corrcoef(bc,C.mean(1))[0,1])
