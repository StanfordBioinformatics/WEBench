# WHY: Compute class-to-conv5 weight alignments, not network activations.
import numpy as np
w = np.load("/work/weights.npz")
A = w["fc2_w"]; A = A - A.mean(0)
B = w["fc1_w"]
C = w["conv6_w"].sum((2,3))
V = w["conv5_w"].reshape(128,-1)
S = w["conv5_w"].sum((2,3))
b = w["conv5_b"]
def norm(x): return np.linalg.norm(x,axis=1)
def unit(x): return x / np.maximum(norm(x)[:,None],1e-12)
D = A@B@C
P = np.maximum(A,0)@np.maximum(B,0)@np.maximum(C,0)
P = P/P.sum(1,keepdims=True)
print(" j  headnorm pullnorm  W5pull/n  sumW5/n  biasalign   meanWalign posW5norm posW5mean posbias")
for j in range(16):
    print(j, *[round(float(t),5) for t in [
        norm(A)[j],norm(D)[j],norm(D@V)[j]/norm(D)[j],
        norm(D@S)[j]/norm(D)[j],
        D[j]@b/norm(D)[j],
        D[j]@V.mean(1)/norm(D)[j],
        P[j]@norm(V), P[j]@V.mean(1), P[j]@b]])
u,s,v = np.linalg.svd(V,full_matrices=False)
print("W5 singular values",np.round(s[:24],4))
print("class projections on top W5 left singular vectors (cosines)")
print(np.round(unit(D)@u[:,:12],3))
np.savez("/work/pathstats.npz", A=A,B=B,C=C,D=D,P=P,V=V,S=S)
