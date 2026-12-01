# WHY: Compare edits with class-weight directions and inspect potential low-activity coordinates.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=F-F.mean(axis=0)
targets=[8,17,3,9,19,0,13,11,12,15]
print("Units: index, fc1 row sum, head max, head mean, positive output count")
print(np.round(np.column_stack([np.arange(128),A.sum(axis=1),F.max(axis=0),F.mean(axis=0),(F>0).sum(axis=0)]),3))
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); d=D[c]
    print("\nEDIT",j,"class",c)
    for label,mask in [("all",np.ones(128,bool)),("Ftarget>0",F[c]>0),
                       ("Ctarget>0",C[c]>0),("small delta",abs(d)<np.quantile(abs(d),.75)),
                       ("fc1 sum>0",A.sum(axis=1)>0)]:
        v=C[c,mask]; u=d[mask]
        print(label, "n",mask.sum(),"sum",round(u.sum(),5),"dot",round(u@v,5),
              "cos",round(u@v/(np.linalg.norm(u)*np.linalg.norm(v)),5),
              "scale",round(u@v/(v@v),5))
    others=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(others)>1:
        r=int(others[others!=c][0])
        print("changed competitor",r,"opposite entries",np.sum(np.isclose(D[r],-d,atol=1e-10,rtol=1e-7)),
              "sum-row norm",np.linalg.norm(D[r]+d))
    if j>=6:
        for r in others:
            inds=np.argsort(abs(D[r]))[::-1][:16]
            print("row",r,[(int(i),round(D[r,i],5),round(F[c,i],4),round(A[i].sum(),3)) for i in inds])
            print("delta@fc1 sum, delta@fc1_b",np.sum(D[r]@A),D[r]@b)
