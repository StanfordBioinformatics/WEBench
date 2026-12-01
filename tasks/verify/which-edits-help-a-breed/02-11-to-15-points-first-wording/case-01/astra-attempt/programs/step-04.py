# WHY: Identify exact paired-row transfers and compare affected head-unit weight geometry, without evaluating inputs.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); cs=[8,17,3,15,19,14,18,1,16,2]
An=A/np.linalg.norm(A,axis=1,keepdims=True)
print("fc1 row sums:",np.round(A.sum(axis=1),3))
print("fc1 row means and bias for frequent large-coordinate set")
base=[6,8,24,33,43,44,47,54,55,74,84,89,90,106,111]
for i in base:
    print(i,"sum",round(A[i].sum(),4),"bias",round(a[i],4),
          "fc2 range",round(F[:,i].min(),4),round(F[:,i].max(),4))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j)
    if len(rows)==2:
        r=rows[rows!=c][0]
        exact=(np.abs(D[c]+D[r])<1e-12)&(np.abs(D[c])>1e-8)
        print("exact opposite support",np.flatnonzero(exact),"target values",np.round(D[c,exact],6))
    d=D[c]; ix=[int(k) for k in np.argsort(np.abs(d))[::-1] if k not in base][:12]
    print("largest non-base coordinates:",ix)
    print("values",np.round(d[ix],5),"row sums",np.round(A.sum(axis=1)[ix],3))
    pairs=[]
    for i in ix:
        for k in ix:
            if i<k and d[i]*d[k]<0:
                pairs.append((float(An[i]@An[k]),i,k))
    print("opposite sign largest fc1 correlations",sorted(pairs,reverse=True)[:6])
    print("target edit alignments with fc2 positive/centered-positive:",
          d@np.maximum(F[c],0), d@np.maximum(F[c]-F.mean(axis=0),0))
    print("small entries counts positive/negative:",
          np.sum((d>0)&(abs(d)<.005)),np.sum((d<0)&(abs(d)<.005)))
