# WHY: Summarize measured EXECUTE results, compare existing candidates, and encode the stated inferred map.
# No network is evaluated and no parameters are fitted.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
def readpasses(start,stop):
    out=[]
    for p in range(start,stop+1):
        z=np.load(f"/work/pass_{p}.npz")
        out.append(z["source__outputs"])
    return np.concatenate(out).reshape(-1,8,8)
L1=readpasses(1,16)
L2=readpasses(17,24)
C=np.load("/work/map_candidates.npy")
for name,L in [("original fixed bank",L1),("coat-detail fixed bank",L2),
               ("combined probes",np.concatenate([L1,L2]))]:
    P=softmax(L,axis=-1)
    A=P.mean(0)
    print("\n",name,"\nMean softmax:\n",A)
    for label,M in [("mean probability",A),("mean log probability",np.log(P+1e-30).mean(0))]:
        comparison=M[np.arange(8)[None,:],C].sum(1)
        print(label,"top five previously constructed candidates:")
        for k in np.argsort(comparison)[-5:][::-1]:
            print(C[k].tolist(),round(float(comparison[k]),4))
    print("Per-breed argmax counts:")
    for j in range(8):print(j,np.bincount(P[:,j].argmax(1),minlength=8).tolist())
f=np.array([2,5,3,4,0,7,1,6])
assert any(np.array_equal(f,c) for c in C)
S=np.zeros((8,8),dtype=np.float64)
S[np.arange(8),f]=1.0
np.savez("/work/answer.npz",S=S)
print("\nSaved answer row argmax:",S.argmax(1).tolist())
print("Inferred cycles: (0 2 3 4), (1 5 7 6).")
