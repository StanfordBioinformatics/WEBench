# WHY: Compute weight-only diagnostics of edit directions and their relation to head geometry.
import numpy as np
F=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[14,11,2,13,1,3,17,16,12,19]
Ds=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        Ds.append(D[r]); names.append((j,int(r)))
D=np.array(Ds)
print("names",names)
print("direction cosines\n",np.round((D@D.T)/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)),2))
print("fc1 row sums",np.round(B.sum(1),3))
print("fc2 column sums",np.round(F.sum(0),3))
print("edit coefficients by row")
for name,d in zip(names,D):
    print(name, np.array2string(d,precision=3,max_line_width=160))
print("normalized algebraic alignments")
for j,c in enumerate(cs):
    d=np.asarray(W[f"edit{j}_dw"])[c]
    ps=np.maximum(F[c]-F.mean(0),0)
    scores=[d.sum(),d@b,d@B.sum(1),d@np.linalg.norm(B,axis=1),
            d@np.linalg.norm(F,axis=0),d@ps,
            d@(B@B.T)@(F[c]-F.mean(0))]
    print(j,np.round(scores,5))
