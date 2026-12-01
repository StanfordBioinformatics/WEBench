# WHY: Compare pair geometry using only supplied weight products, not activations or examples.
import numpy as np
A = np.asarray(W["fc2_w"],dtype=np.float64)
b = np.asarray(W["fc2_b"],dtype=np.float64)
F = np.asarray(W["fc1_w"],dtype=np.float64)
A = A - A.mean(axis=0)
pairs = np.array([[13,17],[1,5],[8,9],[10,11],[0,4],
                  [12,19],[6,7],[2,3],[15,18],[14,16]])
M = A[pairs].mean(axis=1)
D = (A[pairs[:,0]]-A[pairs[:,1]])/2
for name,Q in [("identity",np.eye(128)),("fc1 Gram", F@F.T)]:
    G=A@Q@A.T
    GM=M@Q@M.T
    GD=D@Q@D.T
    print("\n",name)
    print("Pair cosine / mean squared norm / contrast squared norm / relative imbalance")
    for k,(i,j) in enumerate(pairs):
        print(k, np.round([G[i,j]/np.sqrt(G[i,i]*G[j,j]),
                          GM[k,k],GD[k,k],(G[i,i]-G[j,j])/(G[i,i]+G[j,j])],4))
    print("Grouped cosine matrix:")
    print(np.round(GM/np.sqrt(np.outer(np.diag(GM),np.diag(GM))),3))
print("\nCentered head row sums:",np.round(A.sum(axis=1),4))
print("Pair mean row sums:",np.round(M.sum(axis=1),4))
print("Pair absolute contrast sums:",np.round(np.abs(D).sum(axis=1),4))
print("fc1 row sums:",np.round(F.sum(axis=1),3))
print("fc1 row norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
U,s,Vt=np.linalg.svd(F,full_matrices=False)
print("Head energy by fc1 left-singular subspaces:")
for lo,hi in [(0,5),(5,10),(10,20),(20,40),(40,128)]:
    print((lo,hi),"mean",np.round(np.sum((M@U[:,lo:hi])**2,axis=1),4),
          "contrast",np.round(np.sum((D@U[:,lo:hi])**2,axis=1),4))
