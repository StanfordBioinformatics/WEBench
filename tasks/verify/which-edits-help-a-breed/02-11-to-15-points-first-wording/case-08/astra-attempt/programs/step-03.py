# WHY: Examine head-weight geometry and identify units inactive for every nonnegative pooled feature vector.
import numpy as np
A,b,F = W["fc1_w"],W["fc1_b"],W["fc2_w"]
dead = (A.max(axis=1)<=0)&(b<=0)
print("Provably dead units:",np.flatnonzero(dead))
print("fc1 biases:",np.round(b,4))
print("fc1 row norms:",np.round(np.linalg.norm(A,axis=1),4))
print("fc1 row maxima:",np.round(A.max(axis=1),4))
print("fc1 row sums:",np.round(A.sum(axis=1),4))
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        ix=np.argsort(-np.abs(D[k]))[:15]
        print("row",k,"top (unit,delta,fc1_bias,fc1_max,fc1_sum,fc2_target):")
        print(np.round(np.array([ix,D[k,ix],b[ix],A[ix].max(axis=1),A[ix].sum(axis=1),F[c,ix]]).T,4))
        print("dead norm",np.linalg.norm(D[k,dead]),"live norm",np.linalg.norm(D[k,~dead]))
