# WHY: Extract the structured edit component and compare margin changes along directions derived only from fc2 weights.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,8,14,10,12,6,11,5,9,2]
verdicts=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    order=np.argsort(F[c])[::-1]
    s=np.sign(D[c,order[0]])
    core=[]
    for i in order:
        if F[c,i]<=0 or abs(D[c,i])<0.006 or np.sign(D[c,i])!=s:
            break
        core.append(int(i))
    others=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    others=others[others!=c]
    print("\nEDIT",j,"core size",len(core),"core sign",int(s),"indices",core)
    if len(others):
        r=int(others[0])
        print("competitor",r,"opposite-core max error",np.max(np.abs(D[c,core]+D[r,core])))
    results=[]
    for k in [3,5,10,15,20,30]:
        ids=order[:k]
        q=np.zeros(128)
        q[ids]=np.maximum(F[c,ids],0)
        q/=np.linalg.norm(q)
        shifts=D@q
        margins=shifts[c]-np.delete(shifts,c)
        results.append((k,round(float(margins.min()),6),round(float(margins.max()),6)))
    print("top-k direction: k, minimum/maximum target-margin change",results)
    q=np.maximum(F[c],0)
    shifts=D@q
    margins=shifts[c]-np.delete(shifts,c)
    print("all positive-weight direction margin range",float(margins.min()),float(margins.max()))
    verdicts.append(float(s>0))
print("\nStructural sign vector:",verdicts)
print("Number of inferred increases:",sum(verdicts))
np.savez("/work/weight_analysis.npz", structural_signs=np.array(verdicts,dtype=np.float64))
