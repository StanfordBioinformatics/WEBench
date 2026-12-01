# WHY: Compute label-linked weight paths and low-level filter descriptors without evaluating any input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
K1=W["conv1_w"]
M={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in range(1,7)}
M4=np.zeros((96,96))
for g in range(4):
    M4[g*24:(g+1)*24,g*24:(g+1)*24]=M[4][g*24:(g+1)*24]
P=W["fc2_w"]@W["fc1_w"]
P=P-P.mean(axis=0)
for gain in [0.25,0.5,1.0]:
    R=P@M[6]@M[5]@(np.eye(96)+gain*M4)@M[3]@M[2]
    C=R@M[1]
    C=C/np.linalg.norm(C,axis=1,keepdims=True)
    print("signed RGB weight-path directions, residual gain",gain,"\n",C)
print("First-layer RGB sums and biases (filter, R,G,B,b):")
print(np.c_[np.arange(32),M[1],W["conv1_b"]])
# Weight-only path energies: squared kernels summarize which low-level features
# have large class-linked paths, without imposing a nonlinear activation pattern.
E={i:(W[f"conv{i}_w"]**2).sum(axis=(2,3)) for i in range(1,7)}
E4=np.eye(96)
for g in range(4):
    E4[g*24:(g+1)*24,g*24:(g+1)*24]+=E[4][g*24:(g+1)*24]
R=(P**2)@E[6]@E[5]@E4@E[3]@E[2]
R/=R.sum(axis=1,keepdims=True)
print("Top energy-linked conv1 filters per label:")
for j in range(8):
    ids=np.argsort(R[j])[::-1][:8]
    print(j,ids,np.round(R[j,ids],4))
# Within-species head correlations remove the large cat/dog contrast.
for inds in [[0,1,3,7],[2,4,5,6]]:
    for name,F in [("fc2",W["fc2_w"]),("product",P)]:
        A=F[inds]-F[inds].mean(axis=0)
        print(inds,name,"centered cosine\n",A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
np.savez("/work/weight_paths.npz",P=P,R=R)
