# WHY: Compare edit coefficients with head-weight statistics and test shared edit structure.
import numpy as np
W = np.load("/work/weights.npz")
A=W["fc1_w"]; a=W["fc1_b"]; F=W["fc2_w"]
cs=[1,12,19,16,3,6,7,14,5,13]
E=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
En=E/np.linalg.norm(E,axis=1)[:,None]
print("normalized edit correlations:\n",np.round(En@En.T,3))
print("i, fc1 row sum, bias, fc2 mean, edit0..9")
for i in range(128):
    print(i,*np.round([A[i].sum(),a[i],F[:,i].mean(),*E[:,i]],5))
for j,c in [(6,7),(7,14)]:
    D=W[f"edit{j}_dw"]
    r=[i for i in range(20) if np.linalg.norm(D[i])>0 and i!=c][0]
    print("two-row edit",j,c,r,"cosine",D[c]@D[r]/(np.linalg.norm(D[c])*np.linalg.norm(D[r])))
    print("other row",np.round(D[r],5))
print("Fc positives alignment")
Fc=F-F.mean(axis=0)
for j,c in enumerate(cs):
    d=E[j]
    print(j, "full",d@Fc[c],"positive",d@np.maximum(Fc[c],0),
          "F-positive",d@np.maximum(F[c],0),
          "A row sum correlation",d@A.sum(axis=1))
