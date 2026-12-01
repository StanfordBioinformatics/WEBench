# WHY: Test weight-only checkpoint reconstruction hypotheses and compare the low-rank correction subspaces.
import numpy as np
z=np.load("/work/heads.npz"); A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
E=D2[8]/1.39
def exactscore(X):
    return np.mean(np.abs(X-X.astype(np.float32).astype(np.float64))<2e-12)
multipliers=np.arange(1,6001)/1000
sc=np.array([exactscore(B+t*E) for t in multipliers])
ix=np.argsort(sc)[-20:][::-1]
print("best multipliers",[(multipliers[k],sc[k]) for k in ix])
for t in [0.4,0.5,0.625,0.8,1,1.25,1.6,2,2.5,3,4,5]:
    print("t",t,"overall",exactscore(B+t*E),"by row",
          [round(exactscore(B[k]+t*E[k]),3) for k in range(12)])
print("dyadic errors delta base")
for n in [24,26,28,30,32,34,36,40]:
    R=E*2**n
    print(n,np.max(np.abs(R-np.round(R))),np.mean(np.abs(R-np.round(R))<1e-4))
# Repaired first-layer matrices are compared as matrices, never evaluated on inputs.
u8,s8,v8=np.linalg.svd(D1[8],full_matrices=False)
for j in [0,1,3,5,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("candidate",j,"overlap of top1 with rollback12",
          np.linalg.norm(u8[:,:12].T@u[:,0]),np.linalg.norm(v8[:12]@v[0]),
          "D1 projection frac",np.linalg.norm(u8[:,:12].T@D1[j]@v8[:12].T)/np.linalg.norm(D1[j]))
# Identify small columns that were almost unchanged by the fault.
for k in [16,34,39,60,61,90,96,107]:
    print("col",k,"delta8",D2[8,:,k],"source",B[:,k])
