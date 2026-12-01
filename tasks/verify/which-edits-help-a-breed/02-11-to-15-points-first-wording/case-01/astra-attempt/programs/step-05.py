# WHY: Test algebraic cancellation of edit components against weight-derived class directions.
import numpy as np
F=np.asarray(W["fc2_w"])
P=np.maximum(F,0)
cs=[8,17,3,15,19,14,18,1,16,2]
base=np.array([6,8,24,33,43,44,47,54,55,74,84,89,90,106,111])
np.set_printoptions(precision=6,suppress=True,linewidth=180)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c)
    for r in rows:
        d=D[r]
        print("row",r,"dot all positive fc2 directions:",d@P.T)
        print("dot target positive split by |d|:")
        for lo,hi in [(0,.005),(.005,.12),(.12,1),(1,100)]:
            mask=(abs(d)>=lo)&(abs(d)<hi)
            print((lo,hi),"count",sum(mask),"dot",d[mask]@P[c,mask],"sum",sum(d[mask]))
    if len(rows)==2:
        r=rows[rows!=c][0]
        exact=(np.abs(D[c]+D[r])<1e-12)&(np.abs(D[c])>1e-8)
        for k in rows:
            rem=D[k].copy(); rem[exact]=0
            print("row",k,"after removing transfer, dot target pos",rem@P[c],
                  "dot own pos",rem@P[k])
    print("target dot positive vs negative support of target weight",
          D[c,F[c]>0]@F[c,F[c]>0],D[c,F[c]<0]@F[c,F[c]<0])
