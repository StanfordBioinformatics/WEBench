# WHY: Inspect algebraic support and cancellation patterns in edits; summarize feature training-related weight statistics.
import numpy as np
Z=np.load("/work/weights.npz")
A=Z["fc1_w"]; F=Z["fc2_w"]
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    print("\nEDIT",j,"target",c)
    for r in nz:
        d=D[r]
        print("row",r)
        print("large",[(int(i),round(float(d[i]),5)) for i in np.flatnonzero(np.abs(d)>.15)])
        print("middle",[(int(i),round(float(d[i]),5)) for i in np.flatnonzero((np.abs(d)>.005)&(np.abs(d)<=.15))])
    if len(nz)==2:
        r=next(r for r in nz if r!=c)
        dc,dr=D[c],D[r]
        print("exact opposite coords",np.flatnonzero(np.abs(dc+dr)<1e-10))
        print("sum significant",[(int(i),round(float((dc+dr)[i]),5)) for i in np.flatnonzero(np.abs(dc+dr)>.02)])
print("\nHEAD FEATURE STATS index min max mean std(fc2 column), positive-row-weight sum(fc1)")
for i in range(128):
    print(i,*np.round([F[:,i].min(),F[:,i].max(),F[:,i].mean(),F[:,i].std(),np.maximum(A[i],0).sum()],4))
for l in range(1,7):
    B=Z[f"conv{l}_b"]; V=Z[f"conv{l}_w"]
    print("conv",l,"bias percentiles",np.percentile(B,[0,10,25,50,75,90,100]),"row norm percentiles",np.percentile(np.linalg.norm(V.reshape(len(B),-1),axis=1),[0,25,50,75,100]))
