# WHY: Compare edits with directions derived solely from learned weights; identify whether a small subset of head coordinates dominates.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
targets=[8,17,3,15,19,14,18,1,16,2]
rows=[]; names=[]
for j,c in enumerate(targets):
    for r in np.flatnonzero(np.linalg.norm(W[f"edit{j}_dw"],axis=1)):
        v=np.asarray(W[f"edit{j}_dw"])[r]
        rows.append(v); names.append((j,r))
V=np.asarray(rows)
energy=np.sqrt((V**2/(V**2).sum(axis=1,keepdims=True)).sum(axis=0))
order=np.argsort(energy)[::-1]
print("Coordinates: index, edit-energy, fc1-sum, fc1-bias, fc2-norm")
for k in order[:45]:
    print(k, round(energy[k],4),round(A[k].sum(),4),round(b[k],4),round(np.linalg.norm(Fc[:,k]),4))
print("\nEdit rows",names)
for threshold in [-2,-1,0,0.5,1]:
    mask=(A.sum(axis=1)>threshold)
    print("\nfc1-sum >",threshold,"count",mask.sum())
    for (j,r),v in zip(names,rows):
        c=targets[j]
        print((j,r),"sum",round(v[mask].sum(),4),"target-dot",round(v[mask]@Fc[c,mask],4),
              "positive-target-dot",round(v[mask]@np.maximum(Fc[c,mask],0),4),
              "pos/neg",int(np.sum(v[mask]>0)),int(np.sum(v[mask]<0)))
print("\nSmallest-coefficient coordinates per edit: index, coefficient")
for (j,r),v in zip(names,rows):
    ix=np.argsort(abs(v))[:40]
    print((j,r),list(zip(ix.tolist(),np.round(v[ix],6).tolist())))
print("\nOutput-rowspace projections")
for (j,r),v in zip(names,rows):
    coef=np.linalg.lstsq(F.T,v,rcond=None)[0]
    residual=v-coef@F
    print((j,r),"relative residual",round(np.linalg.norm(residual)/np.linalg.norm(v),4),
          "coefficients",np.round(coef,3))
