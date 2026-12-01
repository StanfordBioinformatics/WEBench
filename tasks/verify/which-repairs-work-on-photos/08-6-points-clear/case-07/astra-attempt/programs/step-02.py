# WHY: Compare candidate weight edits and output-layer class geometry; no network execution.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
A1,A2=H["A1"],H["A2"]
for k in (1,2):
    Ds=np.array([H[f"D{k}_{j}"].ravel() for j in range(10)])
    norms=np.linalg.norm(Ds,axis=1)
    print("D",k,"cosines\n",(Ds@Ds.T)/np.outer(norms,norms))
    ref=Ds[7]
    scale=Ds@ref/(ref@ref)
    print("projection on cand7",scale)
    print("residual fractions",np.linalg.norm(Ds-scale[:,None]*ref,axis=1)/norms)
print("Source fc2 bias", A2[:,-1])
print("Source fc2 row sums",A2[:,:-1].sum(axis=1))
print("Source fc2 row norms",np.linalg.norm(A2[:,:-1],axis=1))
for j in range(10):
    B1=A1+H[f"D1_{j}"]; B2=A2+H[f"D2_{j}"]
    print("\nCandidate",j)
    print("fc2 bias",B2[:,-1])
    print("fc2 row sums",B2[:,:-1].sum(axis=1))
    print("fc2 row norms",np.linalg.norm(B2[:,:-1],axis=1))
    print("fc1 bias mean/std",B1[:,-1].mean(),B1[:,-1].std(),
          "fc1 rowsums mean/std",B1[:,:-1].sum(axis=1).mean(),B1[:,:-1].sum(axis=1).std())
