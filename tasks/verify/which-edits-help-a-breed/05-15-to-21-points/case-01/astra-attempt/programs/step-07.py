# WHY: Cross-check verdict signs with alternative weight-derived class-support directions.
import numpy as np
A=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
centered=A-A.mean(axis=0,keepdims=True)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    dc=D[c]-D.mean(axis=0)
    print("edit",j)
    for name,base in [("raw",A[c]),("centered",centered[c])]:
        scores=[]
        for t in [0,.025,.05,.075,.1]:
            u=np.where(base>t,base,0)
            scores.append(float(dc@u))
        print(name,np.round(scores,6))
    # Examine edits on the most positive original class weights.
    inds=np.argsort(-A[c])
    print("top-k sums",[(k,round(float(D[c,inds[:k]].sum()),6)) for k in [5,7,10,12,15,20]])
