# WHY: Identify algebraically shared edit components and summarize all moderate/large coefficients from supplied weights.
import numpy as np
cs=[15,19,2,17,16,0,3,14,6,10]
A=W["fc1_w"]; F=W["fc2_w"]
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]; rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"rows",rows)
    for r in rows:
        d=D[r]; small=abs(d)<.006
        print("row",r,"small count",small.sum(),"small sum",d[small].sum(),"large:")
        print([(int(k),round(float(d[k]),6)) for k in np.flatnonzero(~small)])
    if len(rows)==2:
        r=rows[rows!=c][0]; same=np.flatnonzero((abs(D[c]+D[r])<1e-10)&(abs(D[c])>.006))
        print("exact opposite medium terms",[(int(k),round(float(D[c,k]),6)) for k in same])
    else:
        print("moderate terms fc1 sum and fc2 target",[
            (int(k),round(float(D[c,k]),5),round(float(A[k].sum()),3),round(float(F[c,k]),3))
            for k in np.flatnonzero((abs(D[c])>.006)&(abs(D[c])<.3))])
