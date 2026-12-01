# WHY: Analyze head weights, globally inactive ReLU units, and edit alignments using weights only.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); cs=[15,19,2,17,16,0,3,14,6,10]
dead=(np.max(A,axis=1)<=0)&(a<=0)
pos=(np.min(A,axis=1)>=0)&(a>=0)
print("fc1 ranges",A.min(),A.max(),"bias range",a.min(),a.max())
print("dead units",np.flatnonzero(dead),"always active units",np.flatnonzero(pos))
print("feature stats: i, fc1 norm/sum/bias/min/max, fc2 norm")
for i in range(128):
    print(i, *np.round([np.linalg.norm(A[i]),A[i].sum(),a[i],A[i].min(),A[i].max(),np.linalg.norm(F[:,i])],4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"class",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-9):
        d=D[r]
        ix=np.argsort(abs(d))[-12:][::-1]
        print("row",r,"sum",d.sum(),"dot class F",d@F[c],"dot own F",d@F[r],
              "cos class",d@F[c]/np.linalg.norm(d)/np.linalg.norm(F[c]))
        print("top",[(int(k),round(float(d[k]),5)) for k in ix])
        print("F alignments",np.round(F@d/np.linalg.norm(d),4))
