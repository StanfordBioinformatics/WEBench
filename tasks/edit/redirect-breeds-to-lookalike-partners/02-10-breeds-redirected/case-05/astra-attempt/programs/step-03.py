# WHY: Inspect layer scales and within-pair parameter overlap without evaluating the network.
import numpy as np
A = np.asarray(W["fc2_w"])
A = A - A.mean(axis=0)
R = np.asarray(W["redirect"], dtype=int)
M = np.array([(A[s]+A[t])/2 for s,t in R])
D = np.array([(A[s]-A[t])/2 for s,t in R])
for n in range(1,7):
    V=np.asarray(W[f"conv{n}_w"])
    b=np.asarray(W[f"conv{n}_b"])
    norms=np.linalg.norm(V.reshape(len(V),-1),axis=1)
    print("conv",n,"row norm min/median/max:",np.round([norms.min(),np.median(norms),norms.max()],3),
          "bias min/median/max:",np.round([b.min(),np.median(b),b.max()],3))
print("attention norm/range:",np.linalg.norm(W["attn_q"]),np.min(W["attn_q"]),np.max(W["attn_q"]))
print("Centered output row sums:",np.round(A.sum(axis=1),3))
print("Pair-average row sums:",np.round(M.sum(axis=1),3))
# Orthogonal projection is examined only as a parameter-space operation.
U,s,Vt=np.linalg.svd(D,full_matrices=False)
removed=M@Vt.T
print("Pair-average squared-norm fractions in within-pair parameter span:",
      np.round(np.sum(removed**2,axis=1)/np.sum(M*M,axis=1),3))
print("Within-pair singular values:",np.round(s,3))
print("Average-vs-difference parameter inner products:\n",np.round(M@D.T,3))
print("Norms of centered elementwise-max corrections:",
      np.round(np.linalg.norm(np.abs(D)-np.abs(D).mean(axis=0),axis=1),3))
