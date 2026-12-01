# WHY: Compare edit directions with supplied head-weight directions and inspect coefficient structure.
import numpy as np
A = np.asarray(W["fc1_w"]); b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"]); Fc = F-F.mean(axis=0)
targets=[8,17,3,9,19,0,13,11,12,15]
D = np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(targets)])
print("coordinate | fc1 row sum | fc2 col norm | target-row edits 0..9")
for k in range(128):
    print(k,round(A[k].sum(),3),round(np.linalg.norm(F[:,k]),3),
          " ".join(f"{v:.4f}" for v in D[:,k]))
print("\nWEIGHT-ONLY ALIGNMENTS")
for j,c in enumerate(targets):
    d=D[j]
    coef=np.linalg.lstsq(Fc.T,d,rcond=None)[0]
    resid=d-coef@Fc
    print("edit",j,"target",c,"median",np.median(d),
          "quantiles",np.round(np.quantile(d,[.1,.25,.75,.9]),5),
          "row-space fraction",1-np.sum(resid**2)/np.sum(d**2))
    print("F row dot",np.round(F@d,4))
    print("F positive row dot",np.round(np.maximum(F,0)@d,4))
    for cutoff in [.1,.2,.4]:
        mask = np.abs(d) <= cutoff*np.max(np.abs(d))
        print("cutoff",cutoff,"n",sum(mask),"sum",d[mask].sum(),
              "Fc alignment",np.dot(d[mask],Fc[c,mask]),
              "F+ alignment",np.dot(d[mask],np.maximum(F[c,mask],0)))
