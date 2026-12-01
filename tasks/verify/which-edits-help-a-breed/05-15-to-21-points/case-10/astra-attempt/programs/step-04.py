# WHY: Summarize the leading breed-supporting weight changes and save weight-only verdicts.
import numpy as np
C=[14,11,2,13,1,3,17,16,12,19]
A=np.asarray(W["fc2_w"])
raises=np.empty(10,dtype=np.float64)
for j,c in enumerate(C):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(A[c])[::-1]
    s=np.sign(D[c,order[0]])
    core=[]
    for k in order:
        if A[c,k]<=0 or abs(D[c,k])<0.005 or np.sign(D[c,k])!=s:
            break
        core.append(int(k))
    raises[j]=float(s>0)
    print(f"edit {j}: leading supporting block={len(core)}, "
          f"coefficient sum={D[c,core].sum():.6f}, verdict={int(raises[j])}")
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        if r!=c:
            print(f"  competitor {r}: block sum={D[r,core].sum():.6f}")
np.savez("/work/answer.npz",raises=raises)
print("Saved raises:",raises)
