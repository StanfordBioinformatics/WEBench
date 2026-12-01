# WHY: Examine edit sparsity, shared support, and projections onto weight-derived head directions.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[16,19,14,17,15,12,0,2,11,13]
print("fc2 positive fractions:",np.round((A>0).mean(1),3))
print("fc2 column means:",np.round(A.mean(0),3))
R=np.load("/work/weight_geometry.npz")
print("Direction labels",R["labels"].tolist())
print("Correlations:\n",np.round(R["directions"]@R["directions"].T,2))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        d=D[k]
        ix=np.argsort(abs(d))[::-1]
        print("\nedit",j,"row",k)
        print("magnitudes ranks 1,5,10,20,30,40,60,80,100,128",
              np.round(abs(d[ix[[0,4,9,19,29,39,59,79,99,127]]]),7))
        small=ix[32:]
        print("norm proportions top 10,20,32:",[round(np.linalg.norm(d[ix[:n]])/np.linalg.norm(d),5) for n in [10,20,32]])
        print("small mean/std/positive fraction:",d[small].mean(),d[small].std(),np.mean(d[small]>0))
        print("small correlation own row, centered row, fc1 bias:",
              [np.corrcoef(d[small],v[small])[0,1] for v in [A[k],A[k]-A.mean(0),b]])
        print("top 32 support",ix[:32].tolist())
        print("small sample entries:",np.round(d[small[:15]],7))
print("\nfc1 row signs and fc2 row correlations with edited directions:")
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    print(j,"d·positive(fc2 target)",round(d@np.maximum(A[c],0),6),
          "d·fc1rowsum",round(d@F.sum(1),6),
          "d·positive(fc1bias)",round(d@np.maximum(b,0),6))
