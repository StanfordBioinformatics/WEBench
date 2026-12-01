# WHY: Identify class-aligned components and inspect the remaining edits using weight-only comparisons.
import numpy as np
A=W['fc1_w']; F=W['fc2_w']
cs=[15,19,2,17,16,0,3,14,6,10]
for j in [7,8,9]:
    c=cs[j]; D=W[f'edit{j}_dw']; rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    mx=np.max(abs(D),axis=0)
    print("\nEDIT",j,"target",c,"rows",rows)
    for k in np.argsort(mx)[::-1][:36]:
        print(f"{k:3d} sumA {A[k].sum():6.2f} : "+
              " ".join(f"row{r} {D[r,k]:+.7f} F {F[r,k]:+.4f}" for r in rows))
print("\nTARGET POSITIVE-WEIGHT ALIGNMENTS")
for j,c in enumerate(cs):
    D=W[f'edit{j}_dw']; d=D[c]
    print("edit",j,"class",c)
    for threshold in [0,.02,.05,.08,.09,.10,.12]:
        sel=F[c]>threshold
        print("cut",threshold,"n",sel.sum(),"dot",round(d[sel]@F[c,sel],6),
              "sum",round(d[sel].sum(),6), "large+/-",
              (int(np.sum(d[sel]>.01)),int(np.sum(d[sel]<-.01))))
    top=np.argsort(F[c])[-12:][::-1]
    print("top classifier coords",[(int(k),round(F[c,k],4),round(d[k],5)) for k in top])
